#include "titan/weights.hpp"
#include "../assertions.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <bit>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory_resource>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <vector>

namespace {
using namespace titan::weights::v1;
namespace cc = titan::catalog::v1;
namespace nx = nexus::next::v1;
using B = std::byte;
using Bytes = std::vector<B>;
using U = std::uint64_t;
using W = std::uint32_t;
using V = std::string_view;
using E = cc::Error;
constexpr U high = UINT64_MAX;
static_assert(!std::is_copy_constructible_v<Store> && !std::is_copy_constructible_v<Window>);
static_assert(std::is_nothrow_move_constructible_v<Store> && std::is_nothrow_move_assignable_v<Window>);

struct Writer final {
    Bytes raw;
    template<class T> void put(T v) {
        for (B b : std::bit_cast<std::array<B, sizeof(T)>>(v)) raw.push_back(b);
    }
    void text(V v) {
        put(U(v.size()));
        for (const auto b : std::as_bytes(std::span(v))) raw.push_back(b);
    }
    void descriptor(V name, U n, U offset) {
        text(name); put(W{1}); put(n); put(W{24}); put(offset); // i8
    }
};
Bytes document(U n = 0) {
    Writer w;
    w.put(W{0x46554747}); w.put(W{3}); w.put(n ? U{1} : U{2}); w.put(U{1});
    w.text("general.architecture"); w.put(W{8}); w.text("llama");
    w.descriptor("first", n ? n : 3, 0);
    if (!n) w.descriptor("last", 6, 32);
    w.raw.resize((w.raw.size() + 31) / 32 * 32, B{0xfe});
    if (n) return w.raw;
    const auto start = w.raw.size();
    w.raw.resize(start + 47, B{0xff});
    std::memcpy(w.raw.data() + start, "123", 3);
    std::memcpy(w.raw.data() + start + 32, "456789", 6);
    return w.raw;
}

struct TestSource final : cc::SourceV1 {
    Bytes data;
    U size{}, count{}, end{};
    E fault{E::ok};
    bool changed{}, change_next{};
    std::stop_source* stop{};
    explicit TestSource(Bytes bytes = document()) : data(std::move(bytes)), size(data.size()) {}
    U extent() const noexcept override { return size; }
    E verify() const noexcept override { return changed ? E::model_source_changed : E::ok; }
    E read(U offset, std::span<B> out) noexcept override {
        ++count;
        if (offset > size || out.size() > size - offset) return E::short_read;
        end = offset + out.size();
        if (end <= data.size()) std::copy_n(data.data() + offset, out.size(), out.data());
        else std::ranges::fill(out, B{0xab});
        if (change_next) changed = true;
        if (stop) stop->request_stop();
        return fault;
    }
};

struct Temp final {
    std::array<char,40> path{};
    Temp() {
        constexpr V sample = "/tmp/titan-weights-XXXXXX";
        std::copy(sample.begin(),sample.end(),path.begin());
        const auto fd = ::mkstemp(path.data());
        CHECK(fd >= 0 && !::close(fd));
    }
    Temp(const Temp&) = delete;
    Temp& operator=(const Temp&) = delete;
    ~Temp() { static_cast<void>(::unlink(path.data())); }
    void save(const Bytes& bytes) const {
        auto* f = std::fopen(path.data(),"wb");
        CHECK(f && (bytes.empty() || std::fwrite(bytes.data(),1,bytes.size(),f) == bytes.size()));
        CHECK(!std::fclose(f));
    }
};
Store start(const std::shared_ptr<TestSource>& src, const Options& limits = {}) {
    auto store = Store::attach(src,limits);
    CHECK(store);
    return std::move(*store);
}
template<class R> void bad(const R& r,V why) {
    if (r) std::cerr << "unexpected success: " << why << '\n';
    if (!r && reason(r.error()) != why) std::cerr << "expected " << why << " got " << reason(r.error()) << '\n';
    CHECK(!r && reason(r.error()) == why);
}
void same(const Window& v, V s) {
    CHECK(std::ranges::equal(v.bytes(),std::as_bytes(std::span(s))));
}
void empty(const Store& owner) {
    const auto m = owner.stats();
    CHECK(m.live == 0 && m.slots == 0);
}
void swap_inputs() {
    Temp file;
    const auto b = document();
    file.save(b);
    auto a = Store::open(file.path.data());
    auto bstore = Store::attach(std::make_shared<cc::Memory>(b));
    CHECK(a && bstore);
    for (auto* ptr : {&*a,&*bstore,&*a}) {
        CHECK(ptr->catalog() && ptr->catalog()->entries().size() == 2);
        auto row = ptr->read("first",{0,3});
        auto middle = ptr->read("last",{2,3});
        auto tail = ptr->read("last",{5,1});
        CHECK(row && middle && tail);
        same(*row,"123"); same(*middle,"678"); same(*tail,"9");
        CHECK(ptr->stats().live == 7 && ptr->stats().slots == 3);
    }
    empty(*a); empty(*bstore);
}
void ranges() {
    auto source = std::make_shared<TestSource>();
    const auto store = start(source);
    const auto before = source->count;
    for (const auto slice : {Slice{0,0},Slice{1,3},Slice{3,1},Slice{high,1},Slice{0,high},Slice{high,high}})
        bad(store.read("first",slice),"invalid_range");
    bad(store.read("other",{0,1}),"unknown_tensor");
    bad(store.read(V{"last\0",5},{0,1}),"unknown_tensor");
    CHECK(before == source->count && !store.stats().peak);
    empty(store);
}
void limits() {
    auto src = std::make_shared<TestSource>();
    for (U cap : std::array<U,3>{0,67108865,high}) {
        Options o; o.bytes = cap;
        bad(Store::attach(src,o),"invalid_limits");
    }
    for (U count : std::array<U,3>{0,4097,high}) {
        Options o; o.windows = count;
        bad(Store::attach(src,o),"invalid_limits");
    }
    CHECK(!src->count);
    Options o; o.bytes = 3;
    const auto store = start(src,o);
    bad(store.read("last",{0,4}),"window_too_large");
    bad(scan(store,0),"invalid_limits");
    bad(scan(store,4),"window_too_large");
    CHECK(store.read("first",{0,3}));
    empty(store);
}
void slots() {
    Options o; o.bytes = 6; o.windows = 2;
    auto store = start(std::make_shared<TestSource>(),o);
    auto a = store.read("first",{0,3});
    CHECK(a);
    bad(store.read("last",{0,4}),"budget_exhausted");
    auto b = store.read("last",{0,1});
    CHECK(b);
    bad(store.read("last",{0,1}),"budget_exhausted");
    CHECK(store.stats().live == 4 && store.stats().slots == 2);
    b->reset(); b->reset();
    auto c = store.read("last",{3,3});
    CHECK(c && store.stats().peak == 6);
    a->reset(); c->reset();
    empty(store);
    CHECK(store.read("last",{0,6}));
}
void lifetime() {
    auto src = std::make_shared<TestSource>();
    std::weak_ptr<TestSource> watch = src;
    auto a = start(src);
    src.reset();
    auto b = std::move(a);
    bad(a.read("first",{0,1}),"store_closed");
    CHECK(!a.catalog());
    auto one = b.read("first",{0,2}), two = b.read("last",{1,3});
    CHECK(one && two);
    *one = std::move(*two);
    same(*one,"567");
    CHECK(two->bytes().empty() && b.stats().live == 3 && b.stats().slots == 1);
    a = std::move(b);
    bad(scan(b,2),"store_closed");
    CHECK(!watch.expired()); a.reset(); a.reset();
    CHECK(watch.expired());
    same(*one,"567");
    one->reset(); one->reset();
    CHECK(one->bytes().empty());
}
void interrupted() {
    constexpr U n = 100001;
    auto data = document(n); data.resize(data.size()+n);
    auto source = std::make_shared<TestSource>(std::move(data));
    std::stop_source halted; halted.request_stop();
    bad(Store::attach(source,{},halted.get_token()),"cancelled");
    CHECK(!source->count);
    auto store = start(source);
    const auto before = source->count;
    bad(store.read("first",{0,1},halted.get_token()),"cancelled");
    bad(scan(store,1,halted.get_token()),"cancelled");
    CHECK(before == source->count);
    std::stop_source stop;
    source->stop = &stop;
    bad(store.read("first",{0,n},stop.get_token()),"cancelled");
    CHECK(source->count == before+1);
    empty(store);
    source->stop = nullptr;
    for (const auto e : {E::short_read,E::model_file_io_error}) {
        source->fault = e;
        bad(store.read("first",{1,4}),cc::reason(e));
        empty(store);
    }
    source->fault = E::ok;
    CHECK(store.read("first",{0,n}));
    empty(store);
}
void changed() {
    auto source = std::make_shared<TestSource>();
    auto store = start(source);
    source->change_next = true;
    bad(store.read("first",{0,2}),"model_source_changed");
    empty(store);
    const auto before = source->count;
    bad(store.read("first",{0,2}),"model_source_changed");
    CHECK(before == source->count);
    Temp old, other;
    old.save(document()); other.save(document());
    auto original = Store::open(old.path.data());
    CHECK(original);
    CHECK(::rename(other.path.data(),old.path.data()) == 0);
    old.save({});
    auto part = original->read("last",{0,6});
    CHECK(part); same(*part,"456789");
    bad(Store::open(old.path.data()),"truncated_header");
    old.save(document()); auto next = Store::open(old.path.data());
    CHECK(next); old.save({});
    bad(next->read("first",{0,1}),"model_source_changed");
    empty(*next);
}
struct Alloc final : std::pmr::memory_resource {
    int mode{1};
    U used{};
    void* do_allocate(std::size_t n,std::size_t alignment) override {
        if (mode == 1) throw std::bad_alloc{};
        if (mode == 2) throw std::runtime_error("injected");
        auto* p = std::pmr::new_delete_resource()->allocate(n,alignment);
        used += n;
        return p;
    }
    void do_deallocate(void* ptr,std::size_t n,std::size_t alignment) override {
        std::pmr::new_delete_resource()->deallocate(ptr,n,alignment);
        used -= n;
    }
    bool do_is_equal(const std::pmr::memory_resource& x) const noexcept override { return this == &x; }
};
void allocation() {
    Options o;
    auto resource = std::make_shared<Alloc>(); o.allocator = resource;
    std::weak_ptr<Alloc> watch = resource;
    auto store = start(std::make_shared<TestSource>(),o);
    bad(store.read("first",{0,2}),"allocation_failed");
    empty(store);
    resource->mode = 2;
    bad(store.read("first",{0,2}),"internal_error");
    empty(store);
    resource->mode = 0;
    auto w = store.read("first",{0,2}); CHECK(w && resource->used==2);
    resource.reset(); o.allocator.reset(); store.reset();
    CHECK(watch.lock()->used == 2);
    w->reset(); CHECK(watch.expired());
}
nx::Charge ram(U count) { return {{},nx::Bytes{count},{}}; }
void ledger() {
    auto ledger = nx::Ledger::open(ram(4)); CHECK(ledger);
    auto host = std::make_shared<nx::Ledger>(std::move(*ledger));
    Options o; o.host = host;
    auto store = start(std::make_shared<TestSource>(),o);
    bad(store.read("first",{0,3}),"stale_budget");
    empty(store);
    CHECK(host->publish({ram(4),nx::BudgetClock::now(),nx::Source::measured}));
    bad(store.read("last",{0,6}),"budget_exhausted");
    empty(store);
    auto part = store.read("last",{1,4});
    CHECK(part && host->used().value() == ram(4));
    bad(store.read("first",{0,1}),"budget_exhausted");
    part->reset(); CHECK(host->used().value() == ram(0));
    CHECK(store.read("first",{0,1}));
    auto detached = std::move(*host);
    bad(store.read("last",{0,1}),"closed_budget");
    CHECK(detached.used().value() == ram(0)); empty(store);
}
void crc() {
    auto src = std::make_shared<TestSource>();
    auto store = start(src);
    for (U step=1;step<=10;++step) {
        auto result = scan(store,step);
        CHECK(result && result->crc32==0xCBF43926U && result->tensors==2 && result->bytes==9);
        CHECK(result->windows == (2+step)/step + (5+step)/step);
        empty(store);
    }
    src->fault = E::short_read;
    bad(scan(store,3),"short_read");
    empty(store);
    src->fault = E::ok;
    CHECK(scan(store,2)->crc32==0xCBF43926U);
}
void parallel() {
    Options opts; opts.bytes = 6;
    const auto store = start(std::make_shared<TestSource>(),opts);
    for (int run=0; run<16; ++run) {
        std::barrier ready(5), held(5), release(5);
        std::atomic<int> good{}, denied{};
        std::array<std::jthread,4> clients;
        for (auto& thread:clients) thread = std::jthread([&]{
            ready.arrive_and_wait();
            auto block = store.read("first",{0,3});
            if (block && block->bytes()[0]==B{'1'}) ++good;
            if (!block && reason(block.error())=="budget_exhausted") ++denied;
            held.arrive_and_wait(); release.arrive_and_wait();
        });
        ready.arrive_and_wait(); held.arrive_and_wait();
        CHECK(good==2 && denied==2 && store.stats().live==6 && store.stats().slots==2);
        release.arrive_and_wait();
    }
    empty(store); CHECK(store.stats().peak==6);
}
U count_files() {
    U n{};
    for (const auto& unused:std::filesystem::directory_iterator("/proc/self/fd")) { (void)unused; ++n; }
    return n;
}
void large() {
    Temp tmp;
    const auto before = count_files();
    constexpr U n = 150001;
    auto physical = document(n);
    const auto begin = physical.size();
    physical.resize(begin+n);
    for (U i=0;i<n;++i) physical[begin+i]=B(i%251);
    tmp.save(physical);
    for (int i=0;i<4;++i) {
        auto owner = Store::open(tmp.path.data());
        CHECK(owner);
        auto w = owner->read("first",{0,n});
        CHECK(w && std::ranges::equal(w->bytes(),std::span(physical).subspan(begin)));
        auto tail = owner->read("first",{n-3,3});
        CHECK(tail && std::ranges::equal(tail->bytes(),std::span(physical).last(3)));
    }
    CHECK(before==count_files());
    constexpr U big = U{1}<<35;
    auto fake = std::make_shared<TestSource>(document(big));
    const auto start_at = (fake->size+31)/32*32;
    fake->size = start_at + big;
    const auto owner = start(fake);
    const auto reads = fake->count;
    auto last = owner.read("first",{big-7,7});
    CHECK(last && last->bytes().size()==7 && last->bytes().back()==B{0xab});
    CHECK(fake->count==reads+1 && fake->end==fake->size && owner.stats().peak==7);
}
void errors() {
    const auto before = count_files();
    bad(Store::attach({}),"model_source_closed");
    bad(Store::open(""),"invalid_model_path");
    bad(Store::open("/tmp"),"model_not_regular");
    Temp tmp;
    bad(Store::open(tmp.path.data()),"truncated_header");
    tmp.save({B{0},B{1},B{2},B{3}});
    bad(Store::open(tmp.path.data()),"bad_magic");
    auto data = document(); data.resize(data.size()-10); tmp.save(data);
    bad(Store::open(tmp.path.data()),"truncated_gguf_weights");
    CHECK(!::unlink(tmp.path.data()));
    bad(Store::open(tmp.path.data()),"model_not_found");
    tmp.save(document()); CHECK(Store::open(tmp.path.data()));
    CHECK(before==count_files());
}
void bounded_views() {
    auto owner=start(std::make_shared<TestSource>(),{6,2});
    auto left=owner.bounded_view(3),right=owner.bounded_view(3);
    CHECK(left && right && owner.capacity()==6 && left->capacity()==3);
    CHECK(owner.window_slots()==2 && left->window_slots()==2);
    bad(owner.bounded_view(0),"invalid_limits");
    bad(left->bounded_view(4),"invalid_limits");
    bad(left->read("last",{0,4}),"window_too_large");
    auto a=left->read("first",{0,3}),b=right->read("last",{0,3});
    CHECK(a && b);same(*a,"123");same(*b,"456");
    CHECK(owner.stats().live==6 && left->stats().slots==2 && right->stats().peak==6);
    bad(owner.read("first",{0,1}),"budget_exhausted");
    a->reset();b->reset();
    empty(owner);
    owner.reset();
    CHECK(owner.capacity()==0 && owner.window_slots()==0);
    bad(owner.bounded_view(1),"store_closed");
    CHECK(left->verify() && right->read("last",{0,1}));
}
void run(int i) {
    switch (i) {
    case 1:return swap_inputs(); case 2:return ranges(); case 3:return limits();
    case 4:return slots(); case 5:return lifetime(); case 6:return interrupted();
    case 7:return changed(); case 8:return allocation(); case 9:return ledger();
    case 10:return crc(); case 11:return parallel(); case 12:return large();
    case 13:return errors(); case 14:return bounded_views(); default:std::abort();
    }
}
} // namespace
int main(int argc,char** argv) { return test::run(argc,argv,14,run); }
