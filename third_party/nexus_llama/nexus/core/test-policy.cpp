#include "policy.hpp"
#include "greedy.hpp"
#include <limits>
#include <cstdio>

#define TEST(v) do { if (!(v)) { std::fprintf(stderr, "failed: %s\n", #v); return 1; } } while (0)
int main() {
    using namespace nx;
    std::vector<float> logits(1031);
    for (int n=1; n<=1031; ++n) {
        for (int i=0; i<n; ++i) logits[i] = float(((i+19)*29+n*17) % 97);
        if (n>5) { logits[4]=100.0f; logits[n-1]=100.0f; }
        if (n%11 == 0) logits[n/2] = std::numeric_limits<float>::quiet_NaN();
        if (n%19 == 0) logits[0] = std::numeric_limits<float>::quiet_NaN();
        int expected = 0;
        for (int i=1; i<n; ++i) if (logits[i]>logits[expected]) expected=i;
        TEST(greedy_index(logits.data(),n) == expected);
    }
    TEST(!safe_cap(999, 300, 235, 65));
    TEST(safe_cap(999, 301, 235, 65) == 1);
    TEST(safe_cap(3328, 9608, 2048, 1024) == 3328);
    TEST(!safe_cap(UINT64_MAX, 0, UINT64_MAX, UINT64_MAX));
    Answers a(1024);
    a.store({{1,2},{3}, "foo","stop",4});
    TEST(!a.get({1,3},4) && !a.get({1,2},5));
    TEST(a.get({1,2},4)->text == "foo");
    for (int i=0; i<128; ++i) a.store({{i},{i}, "test","length",1});
    TEST(a.bytes() <= 1024 && !a.get({1,2},4));
    Snapshots s(512, 2);
    for (int i = 1; i < 8; ++i) {
        TEST(s.reserve(i, 60));
        TEST(s.commit({Tokens(i, 1), std::vector<uint8_t>(60), 0}));
    }
    TEST(s.size() == 2 && s.bytes() <= 512 && s.best()->ids.size() == 7);
    s.filter({1,2,3});
    TEST(s.size() == 1 && s.best()->ids.size() == 1);
    s.filter({1});
    TEST(!s.best());
    TEST(!s.reserve(1, SIZE_MAX) && !s.reserve(SIZE_MAX, 2));
    return 0;
}
