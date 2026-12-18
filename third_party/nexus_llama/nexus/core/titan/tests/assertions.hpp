#pragma once
#include <charconv>
#include <cstdlib>
#include <iostream>
#include <string_view>

namespace test {
inline std::size_t checks = 0;
inline int group = 0;
inline void check(bool passed, const char* expr, const char* file, int line) {
    ++checks;
    if (!passed) {
        std::cerr << file << ':' << line << " group=" << group << " check=" << checks
                  << " FAILED: " << expr << '\n';
        std::exit(EXIT_FAILURE);
    }
}
inline int run(int argc, char** argv, int last, void (*fn)(int)) {
    if (argc > 2) return 2;
    int first = 1;
    if (argc == 2) {
        const std::string_view arg{argv[1]};
        const auto end = arg.data() + arg.size();
        const auto [pos, ec] = std::from_chars(arg.data(), end, first);
        if (pos != end || ec != std::errc{} || first < 1 || first > last) return 2;
        last = first;
    }
    for (group = first; group <= last; ++group) {
        const auto before = checks;
        fn(group);
        if (before == checks) return 3;
        std::cout << "group=" << group << " checks=" << (checks - before) << " PASS\n";
    }
    std::cout << "checks=" << checks << " PASS\n";
    return 0;
}
} // namespace test
#define CHECK(...) test::check(static_cast<bool>((__VA_ARGS__)), #__VA_ARGS__, __FILE__, __LINE__)
