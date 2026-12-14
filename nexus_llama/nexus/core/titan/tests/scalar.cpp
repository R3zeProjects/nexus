#include "nexus_next/checked_bounds.hpp"
#include "nexus_next/checked_bits.hpp"
#include "assertions.hpp"
#include <array>
#include <cfenv>
#include <cmath>
#include <limits>
#include <random>
#include <string>

namespace {
using namespace nexus::next::v1;
using namespace std::string_view_literals;
using I = Signed;
using U = Count;
constexpr I lo = std::numeric_limits<I>::min();
constexpr I hi = std::numeric_limits<I>::max();
constexpr U umax = std::numeric_limits<U>::max();
constexpr double dmax = std::numeric_limits<double>::max();
constexpr auto syntax = std::unexpected(Error::invalid_syntax);
constexpr auto outside = std::unexpected(Error::out_of_range);
constexpr auto overflow = std::unexpected(Error::overflow);

struct Old {
    static constexpr int version = 0;
    static Result<I> add_signed(I, I) noexcept;
    static Result<U> add_count(U, U) noexcept;
};
struct Throwing {
    static constexpr int version = 1;
    static Result<I> add_signed(I, I);
    static Result<U> add_count(U, U) noexcept;
};
struct WrongReturn {
    static constexpr int version = 1;
    static I add_signed(I, I) noexcept;
    static Result<U> add_count(U, U) noexcept;
};
static_assert(!AddV1<Old> && !AddV1<Throwing> && !AddV1<WrongReturn>);
struct ImplicitNarrowing {
    static constexpr int version = 1;
    static Result<I> add_signed(double, double) noexcept;
    static Result<U> add_count(U, U) noexcept;
};
struct ImplicitCount {
    static constexpr int version = 1;
    static Result<I> add_signed(I, I) noexcept;
    static Result<U> add_count(std::uint32_t, std::uint32_t) noexcept;
};
static_assert(!AddV1<ImplicitNarrowing> && !AddV1<ImplicitCount>);
static_assert(noexcept(parse_integer("0")) && noexcept(parse_real("0")));
static_assert(noexcept(add<CheckedBits>(Value{}, Value{})));

template<typename T>
bool has(const Result<Value>& result, T value) {
    return result && std::holds_alternative<T>(*result) && std::get<T>(*result) == value;
}

// Независимый оракул: сумма старших и младших половин по 32 бита.
// Знаковая сумма старших половин помещается в i64 без переполнения.
template<class T> Result<T> oracle(T x, T y) {
    constexpr U mask = (U{1} << 32) - 1;
    const U low = (static_cast<U>(x) & mask) + (static_cast<U>(y) & mask);
    const I high = static_cast<I>(x >> 32) + static_cast<I>(y >> 32) + static_cast<I>(low >> 32);
    if constexpr (std::same_as<T, I>) {
        if (high < std::numeric_limits<std::int32_t>::min() ||
            high > std::numeric_limits<std::int32_t>::max()) return overflow;
    } else {
        if (high > static_cast<I>(mask)) return overflow;
    }
    return static_cast<T>((static_cast<U>(high) << 32) | (low & mask));
}

template<AddV1 K> void arithmetic(int group) {
    switch (group) {
    case 10:
        CHECK(K::add_signed(3, 4) == 7);
        CHECK(K::add_signed(-7, 4) == -3);
        CHECK(K::add_signed(-3, -4) == -7);
        CHECK(K::add_signed(lo, hi) == -1);
        CHECK(K::add_signed(hi, 0) == hi);
        CHECK(K::add_signed(lo, 0) == lo);
        break;
    case 11:
        for (auto [x, y] : {std::pair{hi, I{1}}, std::pair{lo, I{-1}},
                            std::pair{hi, hi}, std::pair{lo, lo}}) {
            CHECK(K::add_signed(x, y) == overflow);
            CHECK(K::add_signed(y, x) == overflow);
        }
        break;
    case 12:
        CHECK(K::add_count(0, 0) == U{0});
        CHECK(K::add_count(umax, 0) == umax);
        CHECK(K::add_count(umax, 1) == overflow);
        CHECK(K::add_count(umax, umax) == overflow);
        CHECK(K::add_count(static_cast<U>(hi), 1) == U{1} << 63);
        CHECK(has(add<K>(U{4}, U{8}), U{12}));
        break;
    case 13:
        CHECK(has(add<K>(0.5, 0.25), 0.75));
        CHECK(has(add<K>(-1.5, 1.25), -0.25));
        CHECK(has(add<K>(0.1, 0.2), 0.30000000000000004));
        CHECK(add<K>(dmax, dmax) == overflow);
        CHECK(add<K>(-dmax, -dmax) == overflow);
        break;
    case 14:
        for (double x : {std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::infinity(),
                         -std::numeric_limits<double>::infinity()}) {
            CHECK(add<K>(x, 0.0) == std::unexpected(Error::non_finite));
            CHECK(add<K>(0.0, x) == std::unexpected(Error::non_finite));
        }
        break;
    case 15: {
        constexpr auto unsupported = std::unexpected(Error::unsupported_type);
        constexpr auto mismatch = std::unexpected(Error::type_mismatch);
        CHECK(add<K>("1"sv, "2"sv) == unsupported);
        CHECK(add<K>(true, false) == unsupported);
        CHECK(add<K>(std::byte{1}, std::byte{2}) == unsupported);
        CHECK(add<K>(I{1}, U{2}) == mismatch);
        CHECK(add<K>(I{1}, 2.0) == mismatch);
        CHECK(add<K>("5"sv, I{2}) == mismatch);
        CHECK(add<K>(false, I{0}) == mismatch);
        CHECK(add<K>(2.0, U{1}) == mismatch);
        break;
    }
    case 16: {
        const auto a = parse_integer("0x0f", Format::hexadecimal);
        const auto b = parse_integer("0b1", Format::binary);
        CHECK(a && b);
        CHECK(has(add<K>(*a, *b), I{16}));
        CHECK(add<K>("0x0f"sv, "0b1"sv) == std::unexpected(Error::unsupported_type));
        break;
    }
    default: CHECK(false);
    }
}

template<AddV1 K> auto client() {
    return std::array{add<K>(I{3}, I{-6}), add<K>(lo, I{-1}),
                      add<K>(U{99}, U{1}), add<K>(umax, U{1}), add<K>(0.5, 0.25)};
}

void run(int group) {
    if ((group >= 7 && group <= 9) || group == 13 || group == 14 || group == 18) {
        CHECK(std::fegetround() == FE_TONEAREST);
        const auto tiny = std::numeric_limits<double>::denorm_min();
        const auto twice = add_real(tiny, tiny);
        CHECK(twice && *twice > 0. && *twice == 2 * tiny);
    }
    constexpr auto hex = Format::hexadecimal;
    constexpr auto bin = Format::binary;
    switch (group) {
    case 1:
        for (auto s : {"0", "+0", "-0"}) CHECK(parse_integer(s) == 0);
        CHECK(parse_integer("0007") == 7);
        CHECK(parse_integer("+42") == 42);
        CHECK(parse_integer("-17") == -17);
        break;
    case 2:
        CHECK(parse_integer("-9223372036854775808") == lo);
        CHECK(parse_integer("9223372036854775807") == hi);
        for (auto s : {"9223372036854775808", "-9223372036854775809", "18446744073709551616"})
            CHECK(parse_integer(s) == outside);
        break;
    case 3:
        CHECK(parse_integer("") == std::unexpected(Error::empty));
        CHECK(parse_integer(std::string(128, '0')) == 0);
        CHECK(parse_integer(std::string(129, '0')) == std::unexpected(Error::too_long));
        CHECK(parse_integer("-") == syntax);
        CHECK(parse_integer("+") == syntax);
        CHECK(parse_integer("0", static_cast<Format>(255)) == std::unexpected(Error::invalid_format));
        break;
    case 4:
        for (auto s : {"a", "1a", " 1", "1 ", "\t1", "1\n", "−1", "１２", "1.5",
                       "1_0", "1,5", "++2", "--2", "+-2", "-+2", "1e2"})
            CHECK(parse_integer(s) == syntax);
        CHECK(parse_integer("1\0"sv) == syntax);
        break;
    case 5:
        CHECK(parse_integer("0xff", hex) == 255);
        CHECK(parse_integer("+0X2A", hex) == 42);
        CHECK(parse_integer("-0x8000000000000000", hex) == lo);
        CHECK(parse_integer("0x8000000000000000", hex) == outside);
        for (auto s : {"0xg", "0x", "0x+1", "x1", "ff"}) CHECK(parse_integer(s, hex) == syntax);
        break;
    case 6:
        CHECK(parse_integer("0b0", bin) == 0);
        CHECK(parse_integer("-0B101", bin) == -5);
        CHECK(parse_integer("0b" + std::string(63, '1'), bin) == hi);
        CHECK(parse_integer("0b" + std::string(64, '1'), bin) == outside);
        for (auto s : {"0b2", "0b", "1"}) CHECK(parse_integer(s, bin) == syntax);
        for (auto s : {"0xff", "0b1"}) CHECK(parse_integer(s) == syntax);
        break;
    case 7: {
        CHECK(parse_real("1.25") == 1.25);
        CHECK(parse_real("-2.5e+2") == -250.);
        CHECK(parse_real("+7E-1") == 0.7);
        const auto z = parse_real("-0.0");
        CHECK(z && *z == 0. && std::signbit(*z));
        CHECK(parse_real("0.1") == 0.1);
        break;
    }
    case 8:
        CHECK(parse_real("") == std::unexpected(Error::empty));
        CHECK(parse_real(std::string(129, '0')) == std::unexpected(Error::too_long));
        for (auto s : {".5", "1.", "1e", "1e+", "0x8", "1,5", "NaN", "Inf", " 8", "0 ", "x"})
            CHECK(parse_real(s) == syntax);
        break;
    case 9:
        CHECK(parse_real("1e309") == outside);
        CHECK(parse_real("1e-5000") == outside);
        CHECK(parse_real("1.7976931348623157e308") == dmax);
        CHECK(parse_real("4.9406564584124654e-324") == std::numeric_limits<double>::denorm_min());
        break;
    case 17: {
        for (I a = -128; a < 128; ++a) {
            for (I b = -128; b < 128; ++b) {
                CHECK(CheckedBounds::add_signed(a, b) == a + b);
                CHECK(CheckedBits::add_signed(a, b) == a + b);
            }
        }
        std::mt19937_64 rng(0x4e45585553ULL);
        for (int i = 0; i < 100000; ++i) {
            const U a = rng(), b = rng();
            const auto x = static_cast<I>(a), y = static_cast<I>(b);
            CHECK(CheckedBounds::add_signed(x, y) == oracle(x, y));
            CHECK(CheckedBits::add_signed(x, y) == oracle(x, y));
            CHECK(CheckedBounds::add_count(a, b) == oracle(a, b));
            CHECK(CheckedBits::add_count(a, b) == oracle(a, b));
        }
        break;
    }
    case 18: {
        const auto one = client<CheckedBounds>();
        const auto two = client<CheckedBits>();
        const auto back = client<CheckedBounds>();
        CHECK(one == two && two == back);
        CHECK(has(one[0], I{-3}) && one[1] == overflow);
        CHECK(has(one[2], U{100}) && one[3] == overflow && has(one[4], 0.75));
        break;
    }
    case 19: {
        std::mt19937_64 rng(190019);
        for (int i=0; i<10000; ++i) {
            const auto n = static_cast<I>(rng());
            CHECK(parse_integer(std::to_string(n)) == n);
        }
        for (auto n : {lo, hi}) CHECK(parse_integer(std::to_string(n)) == n);
        CHECK(parse_integer(std::string(100, '9') + "g") == syntax);
        break;
    }
    case 20:
        for (int i=0; i<256; ++i) {
            const char ch = static_cast<char>(i);
            const auto got = parse_integer(std::string_view{&ch,1});
            if (i >= '0' && i <= '9') CHECK(got == i - '0');
            else CHECK(got == syntax);
        }
        CHECK(parse_real("12\0.5"sv) == syntax);
        CHECK(parse_integer("0xff\0"sv,hex) == syntax);
        CHECK(parse_integer("0b0\0"sv,bin) == syntax);
        break;
    default:
        arithmetic<CheckedBounds>(group);
        arithmetic<CheckedBits>(group);
    }
}
} // namespace

int main(int argc, char** argv) { return test::run(argc, argv, 20, run); }
