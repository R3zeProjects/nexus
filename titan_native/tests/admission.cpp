#include "nexus_next/admission.hpp"
#include "nexus_next/checked_bounds.hpp"
#include "nexus_next/checked_bits.hpp"
#include "assertions.hpp"
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace {
using namespace nexus::next::v1;
using namespace std::string_view_literals;
using I = Signed;
using U = Count;
constexpr U top = std::numeric_limits<U>::max();
constexpr auto limits = std::unexpected(Rejection::invalid_limits);
constexpr auto types = std::unexpected(Rejection::invalid_json_fields);
constexpr auto number = std::unexpected(Rejection::legacy_number);
constexpr auto range = std::unexpected(Rejection::out_of_range);
constexpr auto exceeds = std::unexpected(Rejection::context_exceeded);

template<class T>
concept CanMake = requires(T n) { Field::integer(n); };
static_assert(!CanMake<bool> && !CanMake<double> && !CanMake<std::string_view>);
static_assert(CanMake<I> && CanMake<U>);
constexpr Field s(I n) { return Field::integer(n); }
constexpr Field u(U n) { return Field::integer(n); }

Admission<int> baseline(const std::string& text, int l, int h) {
    try {
        std::size_t n{};
        const auto x = std::stoll(text, &n);
        if (n != text.size() || x < l || x > h) return range;
        return static_cast<int>(x);
    } catch (const std::invalid_argument&) {
        return number;
    } catch (const std::out_of_range&) {
        return number;
    }
}

template<AddV1 K> void edges() {
    CHECK(window<K>(62, 1, 64) == U{63});
    CHECK(window<K>(63, 1, 64) == U{64});
    CHECK(window<K>(64, 1, 64) == exceeds);
    CHECK(window<K>(top, 1, 64) == exceeds);
    CHECK(window<K>(0, 63, 64) == U{63});
    CHECK(window<K>(0, 64, 64) == limits);
    CHECK(window<K>(1, 1, 63) == limits);
    CHECK(window<K>(1, 0, 64) == limits);
}

void compare(U prompt, int reserve, int ctx) {
    Admission<U> expected = limits;
    if (reserve > 0 && reserve < ctx) {
        if (prompt > static_cast<U>(ctx - reserve)) expected = exceeds;
        else expected = prompt + static_cast<U>(reserve);
    }
    CHECK(window<CheckedBounds>(prompt, reserve, ctx) == expected);
    CHECK(window<CheckedBits>(prompt, reserve, ctx) == expected);
}

void run(int group) {
    switch (group) {
    case 1:
        for (auto [l,h] : {std::pair{64,1048576}, std::pair{1,65536}, std::pair{1,512},
                           std::pair{0,100}}) {
            CHECK(cli_number(std::to_string(l),l,h) == l);
            CHECK(cli_number(std::to_string(h),l,h) == h);
            CHECK(cli_number(std::to_string(l-1),l,h) == range);
            CHECK(cli_number(std::to_string(h+1),l,h) == range);
        }
        break;
    case 2:
        for (char c : " \t\n\v\f\r"sv) CHECK(cli_number(std::string(1,c) + "+0064",64,65) == 64);
        CHECK(cli_number("-0",0,10) == 0);
        CHECK(cli_number(std::string(5000,'0') + "42",0,42) == 42);
        CHECK(cli_number("  +0064 ",64,65) == range);
        break;
    case 3:
        for (auto t : {"", " ", "+", "-", "- 7", "++7", "１２", "a", "−1"})
            CHECK(cli_number(t,0,100) == number);
        for (auto t : {"2.0", "0b1", "0x1", "1a"}) CHECK(cli_number(t,0,100) == range);
        CHECK(cli_number("1\0"sv,0,100) == range);
        break;
    case 4:
        CHECK(cli_number("-9223372036854775808",0,1) == range);
        CHECK(cli_number("9223372036854775807",0,1) == range);
        CHECK(cli_number("-9223372036854775809",0,1) == number);
        CHECK(cli_number("9223372036854775808",0,1) == number);
        CHECK(cli_number("-2147483648",std::numeric_limits<int>::min(),-1)
              == std::numeric_limits<int>::min());
        CHECK(cli_number(std::string(5000,'9'),1,3) == number);
        CHECK(cli_number("2",3,1) == limits);
        break;
    case 5:
        CHECK(admit({}, {}, 64) == RequestLimits{32,120000});
        CHECK(admit(s(10), {}, 64) == RequestLimits{10,120000});
        CHECK(admit({}, u(17), 64) == RequestLimits{32,17});
        break;
    case 6:
        for (auto n : {s(0),s(-1),s(64),u(top),u(4294967297ULL)})
            CHECK(admit(n,{},64) == limits);
        CHECK(admit(s(1),{},64) == RequestLimits{1,120000});
        CHECK(admit(u(63),{},64) == RequestLimits{63,120000});
        break;
    case 7:
        for (auto n : {s(0),s(-1),s(86400001),u(top)}) {
            CHECK(timeout_ms(n) == limits);
            CHECK(admit({},n,64) == limits);
        }
        for (auto n : {1,86400000}) {
            CHECK(timeout_ms(s(n)) == n);
            CHECK(admit({},s(n),64) == RequestLimits{32,n});
        }
        CHECK(timeout_ms({}) == 120000);
        break;
    case 8:
        CHECK(admit(Field::invalid(),{},64) == types);
        CHECK(admit({},Field::invalid(),64) == types);
        CHECK(admit(s(-1),Field::invalid(),-1) == types);
        CHECK(timeout_ms(Field::invalid()) == types);
        break;
    case 9:
        for (auto c : {std::numeric_limits<int>::min(),63,1048577,std::numeric_limits<int>::max()})
            CHECK(admit({}, {}, c) == limits);
        CHECK(admit(s(1),s(1),64) == RequestLimits{1,1});
        CHECK(admit(u(1048575),u(86400000),1048576) == RequestLimits{1048575,86400000});
        CHECK(admit(s(std::numeric_limits<I>::min()),{},64) == limits);
        CHECK(admit(s(std::numeric_limits<I>::max()),{},64) == limits);
        break;
    case 10:
        edges<CheckedBounds>();
        edges<CheckedBits>();
        break;
    case 11: {
        for (U a=0; a<=65; ++a)
            for (int b=0; b<=65; ++b) compare(a,b,64);
        std::mt19937_64 rng(110011);
        for (int i=0; i<50000; ++i) {
            const int c = 64 + static_cast<int>(rng() % (1048576-63));
            const U a = rng() % (static_cast<U>(c)+2);
            const auto b = 1 + static_cast<int>(rng() % static_cast<U>(c-1));
            compare(a,b,c);
        }
        break;
    }
    case 12: {
        std::mt19937_64 rng(12);
        for (int i=0; i<20000; ++i) {
            std::string text = (i%2)?" ":"";
            if (i%3 != 0) text += (i%3==1) ? '+' : '-';
            text += std::string(static_cast<std::size_t>(i%200),'0');
            text += std::to_string(i%7 == 0 ? rng() : rng()%100000);
            if (i%11 == 0) text += ".5";
            const int high = static_cast<int>(rng()%100000);
            CHECK(cli_number(text, -high, high) == baseline(text, -high, high));
        }
        break;
    }
    case 13: {
        constexpr auto actual = ContextSource::resolved;
        CHECK(admit(s(2),{},48) == limits);
        CHECK(admit(s(2),{},48,actual) == RequestLimits{2,120000});
        CHECK(window<CheckedBounds>(46,2,48,actual) == U{48});
        CHECK(window<CheckedBits>(46,2,48,actual) == U{48});
        CHECK(window<CheckedBounds>(47,2,48,actual) == exceeds);
        CHECK(window<CheckedBits>(47,2,48,actual) == exceeds);
        CHECK(admit(s(1),{},2,actual) == RequestLimits{1,120000});
        CHECK(admit(s(1),{},1,actual) == limits);
        CHECK(admit(s(2),{},64,static_cast<ContextSource>(255)) == limits);
        CHECK(admit(s(2),{},1048577,actual) == limits);
        break;
    }
    default: CHECK(false);
    }
}
} // namespace
int main(int argc, char** argv) { return test::run(argc, argv, 13, run); }
