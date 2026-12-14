// Runtime arithmetic probe for the exact ggml CPU options of titan-graph.
// This is a test target, not a feature detector: admit the host before running.
#include "ggml-cpu.h"
#include <immintrin.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <string_view>
#include <type_traits>

#if defined(_MSC_VER) && !defined(__clang__)
#if !defined(GGML_SSE42) && !defined(__AVX__) && !defined(__AVX2__) && !defined(__AVX512F__)
#error "The Windows x64 CPU baseline requires SSE4.2 or higher"
#endif
#define TITAN_NOINLINE __declspec(noinline)
#else
#if !defined(__SSE4_2__) || !defined(__POPCNT__)
#error "The Linux CPU baseline requires SSE4.2 and POPCNT"
#endif
#define TITAN_NOINLINE [[gnu::noinline]]
#endif
#if defined(__AVX512F__)
#if !defined(_MSC_VER) && (!defined(__AVX512DQ__) || !defined(__AVX512CD__) || !defined(__AVX512BW__) || !defined(__AVX512VL__))
#error "Incomplete AVX512 profile"
#endif
constexpr int rank = 3;
#elif defined(__AVX2__)
constexpr int rank = 2;
#elif defined(__AVX__)
constexpr int rank = 1;
#else
constexpr int rank = 0;
#endif

static bool probe_crc(unsigned seed) {
    unsigned expected = seed;
    for (int i = 0; i < 32; ++i)
        expected = (expected >> 1u) ^ ((expected & 1u) ? 0x82f63b78u : 0u);
    return _mm_crc32_u32(0, seed) == expected;
}

#if defined(__AVX512F__)
TITAN_NOINLINE static void calculate(int *out, const int *a, const int *b) {
    _mm512_storeu_si512(out, _mm512_add_epi32(_mm512_loadu_si512(a), _mm512_loadu_si512(b)));
}
#elif defined(__AVX2__)
TITAN_NOINLINE static void calculate(int *out, const int *a, const int *b) {
    auto x = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a));
    auto y = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(out), _mm256_add_epi32(x, y));
}
#elif defined(__AVX__)
TITAN_NOINLINE static void calculate(float *out, const float *a, const float *b) {
    _mm256_storeu_ps(out, _mm256_add_ps(_mm256_loadu_ps(a), _mm256_loadu_ps(b)));
}
#endif

int main(int argc, char **argv) {
    constexpr std::array names{"sse42", "avx", "avx2", "avx512"};
    if (argc != 2 || std::string_view(argv[1]) != names[rank]) return 1;
#if defined(_MSC_VER) && !defined(__clang__)
    // ggml-cpu-impl.h defines __SSE3__/__SSSE3__ for MSVC only when AVX+ is enabled.
    const bool expect_sse3 = rank >= 1;
#else
    const bool expect_sse3 = true;
#endif
    if ((ggml_cpu_has_sse3() != 0) != expect_sse3 || (ggml_cpu_has_ssse3() != 0) != expect_sse3 ||
        ggml_cpu_has_avx() != (rank >= 1) || ggml_cpu_has_avx2() != (rank >= 2) ||
        ggml_cpu_has_fma() != (rank >= 2) || ggml_cpu_has_f16c() != (rank >= 2) ||
        ggml_cpu_has_bmi2() != (rank >= 2) || ggml_cpu_has_avx512() != (rank == 3) ||
        ggml_cpu_has_avx_vnni() || ggml_cpu_has_avx512_vbmi() ||
        ggml_cpu_has_avx512_vnni() || ggml_cpu_has_avx512_bf16()) return 2;
    const unsigned seed = static_cast<unsigned>(argv[1][0]) * 0x1234567u;
    if (!probe_crc(seed)) return 3;
#if defined(__AVX__)
    constexpr std::size_t lanes = rank == 3 ? 16 : 8;
    using Lane = std::conditional_t<rank == 1, float, int>;
    std::array<Lane, lanes> x{}, y{}, result{};
    for (std::size_t i = 0; i < lanes; ++i) {
        x[i] = static_cast<Lane>(i + seed % 256u);
        y[i] = static_cast<Lane>(i * i);
    }
    calculate(result.data(), x.data(), y.data());
    for (std::size_t i = 0; i < lanes; ++i) if (result[i] != x[i] + y[i]) return 4;
#endif
    std::printf("ISA %s: linked ggml profile and executed arithmetic agree\n", names[rank]);
    return 0;
}
