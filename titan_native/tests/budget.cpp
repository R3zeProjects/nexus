#include "nexus_next/cap_subtract.hpp"
#include "nexus_next/cap_threshold.hpp"
#include "nexus_next/checked_bounds.hpp"
#include "nexus_next/ledger.hpp"
#include "assertions.hpp"
#include <algorithm>
#include <array>
#include <barrier>
#include <cmath>
#include <limits>
#include <random>
#include <thread>
#include <utility>

namespace {
using namespace nexus::next::v1;
using E = BudgetError;
using U = Count;
using A = CapSubtract;
using B = CapThreshold;
constexpr auto top = std::numeric_limits<Count>::max();
constexpr auto high = Count{1} << 63;
constexpr auto aggressive = Strategy::aggressive;
constexpr auto conservative = Strategy::conservative;
constexpr auto balanced = Strategy::balanced;
constexpr Bytes b(U n) { return Bytes{n}; }
constexpr MiB m(U n) { return MiB{n}; }
constexpr Charge q(U v = 0, U r = 0, U d = 0) { return {b(v), b(r), b(d)}; }
constexpr HostMemory h(U free, U floor, U rss, U limit) {
    return {b(free), b(floor), b(rss), b(limit)};
}
constexpr Sample sample(Charge ceiling, BudgetClock::time_point when) {
    return {ceiling, when, Source::measured};
}
Sample recent(Charge ceiling) { return sample(ceiling, BudgetClock::now()); }
Ledger opened(Charge ceiling) {
    auto book = Ledger::open(ceiling);
    CHECK(book);
    CHECK(book->publish(recent(ceiling)));
    return std::move(*book);
}

template<class T>
void reject(const BudgetResult<T>& result, E error) {
    CHECK(!result && result.error() == error);
}

struct OldVersion {
    static constexpr int version = 2;
    static constexpr auto cap = A::cap;
    static constexpr auto host = A::host;
};
struct WrongUnit {
    static constexpr int version = 1;
    static Bytes cap(MiB, MiB, MiB, MiB) noexcept;
    static Bytes host(HostMemory) noexcept;
};
static_assert(CapV1<A> && CapV1<B> && !CapV1<OldVersion> && !CapV1<WrongUnit>);
static_assert(!std::constructible_from<Bytes, int> && !std::constructible_from<Bytes, bool>);
static_assert(!std::constructible_from<MiB, double> && !std::constructible_from<MiB, Bytes>);
static_assert(!std::constructible_from<Bytes, MiB> && !std::convertible_to<U, Bytes>);
static_assert(!std::is_copy_constructible_v<Lease> && !std::is_copy_assignable_v<Lease>);
static_assert(!std::is_copy_constructible_v<Ledger> && !std::is_copy_assignable_v<Ledger>);
static_assert(std::is_nothrow_move_constructible_v<Lease> && std::is_nothrow_move_assignable_v<Lease>);
static_assert(std::is_nothrow_move_constructible_v<Ledger> && std::is_nothrow_move_assignable_v<Ledger>);

void gpu(U request, U free, U reserve, U scratch, U expected) {
    CHECK(A::cap(m(request), m(free), m(reserve), m(scratch)) == m(expected));
    CHECK(B::cap(m(request), m(free), m(reserve), m(scratch)) == m(expected));
}
void room(HostMemory input, U expected) {
    CHECK(host_room<A>(input) == b(expected));
    CHECK(host_room<B>(input) == b(expected));
}
template<AddV1 K> void alignments() {
    CHECK(align_up<K>(b(0), b(4096)) == b(0));
    CHECK(align_up<K>(b(1), b(4096)) == b(4096));
    CHECK(align_up<K>(b(4095), b(4096)) == b(4096));
    CHECK(align_up<K>(b(4096), b(4096)) == b(4096));
    CHECK(align_up<K>(b(4097), b(4096)) == b(8192));
    CHECK(align_up<K>(b(top), b(1)) == b(top));
    CHECK(align_up<K>(b(top-4095), b(4096)) == b(top-4095));
    CHECK(align_up<K>(b(1), b(high)) == b(high));
    reject(align_up<K>(b(1), b(0)), E::invalid_alignment);
    reject(align_up<K>(b(1), b(3)), E::invalid_alignment);
    reject(align_up<K>(b(high+1), b(high)), E::overflow);
    reject(align_up<K>(b(top), b(4096)), E::overflow);
}
template<CapV1 P> void experts() {
    const auto free = b(9*units_per_mib - 1);
    reject(admit_gpu<P>({m(10), m(2), m(1), m(6)}, free), E::gpu_admission);
    reject(admit_gpu<P>({m(10), m(2), m(1), m(5)}, free), E::gpu_admission);
    reject(admit_gpu<P>({m(0), m(0), m(0), m(0)}, free), E::gpu_admission);
    CHECK(admit_gpu<P>({m(10), m(2), m(1), m(4)}, free) == GpuBudget{m(5), m(1)});
    CHECK(admit_gpu<P>({m(10), m(2), m(1), m(4)}, b(9*units_per_mib)) == GpuBudget{m(6), m(2)});
    CHECK(admit_gpu<P>({m(1), m(0), m(0), m(0)}, b(top)) == GpuBudget{m(1), m(1)});
}

void oracle(U req, U free, U reserve, U scratch) {
    // Малые входы. Прямой независимый расчёт в знаковой арифметике.
    const auto net = static_cast<Signed>(free) - static_cast<Signed>(reserve) - static_cast<Signed>(scratch);
    gpu(req, free, reserve, scratch, net < 0 ? 0 : std::min(req, static_cast<U>(net)));
    const auto consumable = free > reserve ? free - reserve : 0;
    const auto extra = req > scratch && scratch ? req - scratch : 0;
    room(h(free, reserve, scratch, req), req == 0 ? consumable : std::min(consumable, extra));
}

void freshness() {
    const auto hard = q(4,4,4);
    auto book = Ledger::open(hard);
    CHECK(book);
    const auto now = BudgetClock::now();
    const auto stamp = now - std::chrono::seconds{1};
    reject(book->claim(q(1)), E::stale_sample);
    reject(book->publish({hard, stamp, Source::unverified}), E::untrusted_sample);
    reject(book->publish(sample(hard, now + sample_ttl)), E::stale_sample);
    reject(book->publish(sample(hard, now - sample_ttl)), E::stale_sample);
    reject(book->publish(sample(hard, BudgetClock::time_point::min())), E::stale_sample);
    reject(book->publish(sample(hard, BudgetClock::time_point::max())), E::stale_sample);
    CHECK(book->publish(sample(hard, stamp)));
    CHECK(book->claim(q(1)));
    reject(book->publish(sample(hard, stamp)), E::stale_sample);
    reject(book->claim(q(1)), E::stale_sample);
    reject(book->publish(sample(hard, stamp - std::chrono::seconds{1})), E::stale_sample);
    CHECK(book->publish(sample(hard, now)));
    reject(book->publish({hard, now, Source::unverified}), E::untrusted_sample);
    reject(book->claim(q(1)), E::stale_sample);
    CHECK(book->used() == q());
}

void rebase() {
    auto book = Ledger::open(q(10,20));
    CHECK(book);
    CHECK(book->publish(sample(q(top,top,top), BudgetClock::now() - std::chrono::seconds{1})));
    reject(book->claim(q(0,0,1)), E::exhausted);
    reject(book->claim(q(11)), E::exhausted);
    auto item = book->claim(q(10,15));
    CHECK(item);
    CHECK(book->publish(recent(q(5,16))));
    reject(book->claim(q(0,1)), E::exhausted);
    reject(item->replace(q(7,15)), E::exhausted);
    CHECK(book->used() == q(10,15));
    CHECK(item->replace(q(5,15)));
    CHECK(book->claim(q(0,1)));
    CHECK(item->cancel());
    CHECK(book->used() == q());
}

void transaction() {
    auto book = opened(q(8,9,10));
    auto keeper = book.claim(q(1,2,3));
    CHECK(keeper);
    reject(book.claim(q()), E::invalid_request);
    reject(keeper->replace(q()), E::invalid_request);
    for (auto mask : {q(8,7,7), q(7,8,7), q(7,7,8)}) {
        reject(book.claim(mask), E::exhausted);
        CHECK(book.used() == q(1,2,3));
        CHECK(keeper->held() == q(1,2,3));
    }
    auto exact = book.claim(q(7,7,7));
    CHECK(exact && book.used() == q(8,9,10));
    reject(exact->replace(q(6,1,8)), E::exhausted);
    CHECK(exact->held() == q(7,7,7) && book.used() == q(8,9,10));
    CHECK(exact->cancel());
    CHECK(book.used() == keeper->held());
}

void extremes() {
    auto book = opened(q(top,top,top));
    auto owner = book.claim(q(top,top,top));
    CHECK(owner);
    CHECK(owner->replace(q(top,top,top)));
    reject(book.claim(q(0,1,0)), E::exhausted);
    CHECK(owner->replace(q(top-1,top-1,top-1)));
    auto extra = book.claim(q(1,1,1));
    CHECK(extra && book.used() == q(top,top,top));
    reject(owner->replace(q(top,top,top)), E::exhausted);
    CHECK(extra->cancel() && owner->replace(q(top,top,top)));
    CHECK(owner->cancel() && book.used() == q());
}

void cleanup() {
    auto book = opened(q(1,2,3));
    {
        auto a = book.claim(q(1,2,3));
        CHECK(a);
        CHECK(a->cancel() && !a->cancel() && !*a && a->held() == q());
        reject(a->replace(q(1)), E::inactive);
        reject(a->place({b(1), 0.1F, balanced}), E::inactive);
        auto b2 = book.claim(q(1,2,3));
        CHECK(b2);
    }
    CHECK(book.used() == q());
    try {
        auto p = book.claim(q(1,2,3));
        CHECK(p);
        throw 1;
    } catch (int) {
        CHECK(book.used() == q());
    }
    CHECK(book.claim(q(1,2,3)));
}

template<class T> void self_move(T& value) {
    auto* alias = &value;
    value = std::move(*alias);
}
void movement() {
    auto a = opened(q(4));
    auto b2 = opened(q(0,4));
    auto x = a.claim(q(3));
    auto y = b2.claim(q(0,4));
    CHECK(x && y);
    Lease z{std::move(*x)};
    CHECK(!*x && x->held() == q() && z.held() == q(3));
    *y = std::move(z);
    CHECK(!z && y->held() == q(3));
    CHECK(a.used() == q(3) && b2.used() == q());
    self_move(*y);
    CHECK(y->held() == q(3) && a.used() == q(3));
    self_move(a);
    CHECK(a.used() == q(3));
    b2 = std::move(a);
    reject(a.claim(q(1)), E::closed);
    reject(a.place({b(1),0.F,balanced}), E::closed);
    reject(a.publish(recent(q(4))), E::closed);
    reject(a.used(), E::closed);
    CHECK(b2.used() == q(3) && y->cancel() && b2.used() == q());
    Lease late;
    {
        auto c = opened(q(4));
        auto hold = c.claim(q(1));
        CHECK(hold);
        late = std::move(*hold);
    }
    reject(late.replace(q(2)), E::closed);
    CHECK(late.cancel() && !late.cancel());
    auto displaced = b2.claim(q(2));
    CHECK(displaced);
    b2 = opened(q(2));
    reject(displaced->replace(q(1)), E::closed);
    CHECK(displaced->cancel() && b2.used() == q());
}

void policies() {
    auto book = opened(q(1,1,1));
    for (auto s : {aggressive,balanced,conservative}) {
        for (auto d : {0.F,0.5F,std::nextafter(0.5F,1.F),4.F}) {
            auto a = book.place({b(1),d,s});
            auto x = book.place({b(1),d,s});
            auto y = book.place({b(1),d,s});
            CHECK(a && x && y);
            const bool ram = s == conservative || (s == balanced && d <= 0.5F);
            CHECK(a->held() == (ram ? q(0,1) : q(1)));
            CHECK(x->held() == (ram ? q(1) : q(0,1)));
            CHECK(y->held() == q(0,0,1));
            reject(book.place({b(1),d,s}), E::exhausted);
            CHECK(book.used() == q(1,1,1));
        }
    }
    for (auto d : {-1.F,std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::infinity()})
        reject(book.place({b(1),d,aggressive}), E::invalid_request);
    reject(book.place({b(1),0.F,static_cast<Strategy>(255)}), E::invalid_request);
    reject(book.place({b(0),0.F,aggressive}), E::invalid_request);
    CHECK(book.used() == q());
}

void migration() {
    auto book = opened(q(4,8,2));
    auto other = book.claim(q(1));
    auto entry = book.place({b(3),1.F,aggressive});
    CHECK(other && entry && entry->held() == q(3));
    CHECK(entry->place({b(3),1.F,aggressive}) && book.used() == q(4));
    CHECK(entry->place({b(4),1.F,aggressive}) && book.used() == q(1,4));
    CHECK(entry->place({b(8),0.F,balanced}) && book.used() == q(1,8));
    reject(entry->place({b(9),1.F,aggressive}), E::exhausted);
    CHECK(entry->held() == q(0,8) && book.used() == q(1,8));
    CHECK(entry->place({b(2),1.F,aggressive}) && book.used() == q(3));
    CHECK(entry->replace(q(0,0,2)) && book.used() == q(1,0,2));
    reject(entry->replace(q(4)), E::exhausted);
    CHECK(other->held() == q(1) && entry->held() == q(0,0,2));
    CHECK(book.used() == q(1,0,2));
}

void differential() {
    std::array<Lease,16> leases{};
    std::array<Charge,16> expected{};
    auto book = opened(q(200,100,70));
    std::mt19937_64 random{0xCB3806};
    auto total = [&] {
        U v{}, r{}, d{};
        for (const auto& entry : expected) {
            v += entry.vram.count();
            r += entry.ram.count();
            d += entry.nvme.count();
        }
        return q(v,r,d);
    };
    for (int step=0; step<20000; ++step) {
        const auto i = static_cast<std::size_t>(random() % leases.size());
        const auto j = static_cast<std::size_t>(random() % leases.size());
        const auto op = random() % 10;
        if (op < 2) {
            CHECK(leases[i].cancel() == (expected[i] != q()));
            expected[i] = {};
        } else if (op == 2 && i != j) {
            leases[i] = std::move(leases[j]);
            expected[i] = std::exchange(expected[j], {});
        } else {
            const auto prior = expected[i];
            expected[i] = q(random()%61,random()%31,1+random()%20);
            const auto proposed = total();
            const bool fits = proposed.vram <= b(200) && proposed.ram <= b(100) && proposed.nvme <= b(70);
            if (prior != q()) {
                const auto changed = leases[i].replace(expected[i]);
                CHECK(fits ? bool(changed) : (!changed && changed.error() == E::exhausted));
            } else {
                auto fresh = book.claim(expected[i]);
                CHECK(fits ? bool(fresh) : (!fresh && fresh.error() == E::exhausted));
                if (fresh) leases[i] = std::move(*fresh);
            }
            if (!fits) expected[i] = prior;
        }
        CHECK(leases[i].held() == expected[i]);
        CHECK(leases[j].held() == expected[j]);
        CHECK(book.used() == total());
    }
}

void contenders() {
    constexpr std::size_t count = 12;
    constexpr int rounds = 64;
    auto book = opened(q(8,12,16));
    std::barrier<> gate{static_cast<std::ptrdiff_t>(count+1)};
    std::array<int,count> status{};
    std::array<std::jthread,count> threads{};
    for (std::size_t index = 0; index<count; ++index) {
        threads[index] = std::jthread([&,index] {
            for (int phase=0; phase<rounds; ++phase) {
                gate.arrive_and_wait();
                {
                    auto held = book.claim(q(2,3,4));
                    status[index] = held ? 1 : (held.error() == E::exhausted ? 0 : -1);
                    gate.arrive_and_wait();
                    gate.arrive_and_wait();
                }
                gate.arrive_and_wait();
            }
        });
    }
    for (int phase=0; phase<rounds; ++phase) {
        gate.arrive_and_wait();
        gate.arrive_and_wait();
        CHECK(std::count(status.begin(), status.end(), 1) == 4);
        CHECK(std::count(status.begin(), status.end(), 0) == 8);
        CHECK(book.used() == q(8,12,16));
        gate.arrive_and_wait();
        gate.arrive_and_wait();
        CHECK(book.used() == q());
    }
}

void expired() {
    const auto now = BudgetClock::now();
    const auto until = now + std::chrono::milliseconds{250};
    auto book = Ledger::open(q(9));
    CHECK(book && book->publish(sample(q(9), until-sample_ttl)));
    auto owner = book->claim(q(5));
    CHECK(owner);
    std::this_thread::sleep_until(until);
    reject(book->claim(q(1)), E::stale_sample);
    reject(owner->replace(q(2)), E::stale_sample);
    CHECK(book->used() == q(5) && owner->held() == q(5));
    CHECK(book->publish(recent(q(8))));
    CHECK(owner->replace(q(8)));
    reject(book->claim(q(1)), E::exhausted);
    CHECK(owner->cancel() && book->used() == q());
    CHECK(book->claim(q(8)));
}

void run(int id) {
    switch (id) {
    case 1:
        CHECK(b(1).count() == 1 && m(1).count() == 1);
        CHECK(sizeof(Bytes) == sizeof(U) && sizeof(MiB) == sizeof(U));
        break;
    case 2: {
        constexpr U last = top / units_per_mib;
        CHECK(to_bytes(m(0)) == b(0));
        CHECK(to_bytes(m(1)) == b(1048576));
        CHECK(to_bytes(m(last)) == b(top - 1048575));
        reject(to_bytes(m(last+1)), E::overflow);
        reject(to_bytes(m(top)), E::overflow);
        CHECK(floor_mib(b(top)) == m(last));
        CHECK(floor_mib(b(1048575)) == m(0));
        CHECK(floor_mib(b(1048577)) == m(1));
        break;
    }
    case 3: alignments<CheckedBits>(); alignments<CheckedBounds>(); break;
    case 4:
        gpu(999,300,235,65,0); gpu(999,301,235,65,1);
        gpu(3328,9608,2048,1024,3328); gpu(top,0,top,top,0);
        gpu(top,top,top,1,0); gpu(top,top,0,0,top);
        gpu(top,top,high,high,0); gpu(top,top,high,high-2,1);
        gpu(top,top,1,1,top-2);
        break;
    case 5: experts<A>(); experts<B>(); break;
    case 6:
        room(h(19,20,1,0),0); room(h(20,20,3,10),0); room(h(21,20,3,10),1);
        room(h(40,20,0,10),0); room(h(40,20,10,10),0); room(h(40,20,11,10),0);
        room(h(40,20,0,0),20); room(h(40,20,7,10),3);
        room(h(top,0,top-1,top),1); room(h(top,0,1,top),top-1);
        CHECK(check_host(h(20,20,10,10)));
        CHECK(check_host(h(0,0,0,0)));
        reject(check_host(h(19,20,11,10)),E::low_host_memory);
        reject(check_host(h(20,20,0,10)),E::working_set_limit);
        reject(check_host(h(20,20,11,10)),E::working_set_limit);
        break;
    case 7: {
        for (U req=0;req<10;++req)
            for (U free=0;free<10;++free)
                for (U floor=0;floor<10;++floor)
                    for (U scratch=0;scratch<10;++scratch) oracle(req,free,floor,scratch);
        std::mt19937_64 random{0x92AC};
        for (int n=0;n<20000;++n) {
            const U req = random()%1000000, free = random()%1000000;
            const U floor = random()%1000000, scratch = random()%1000000;
            oracle(req,free,floor,scratch);
        }
        break;
    }
    case 8: freshness(); break;
    case 9: rebase(); break;
    case 10: transaction(); break;
    case 11: extremes(); break;
    case 12: cleanup(); break;
    case 13: movement(); break;
    case 14: policies(); break;
    case 15: migration(); break;
    case 16: differential(); break;
    case 17: contenders(); break;
    case 18: expired(); break;
    default: CHECK(false);
    }
}
} // namespace
int main(int argc, char** argv) { return test::run(argc, argv, 18, run); }
