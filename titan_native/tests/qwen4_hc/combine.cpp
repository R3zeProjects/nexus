#include "../numeric/fixture.hpp"
#include "titan/qwen4_hc_combine.hpp"

#include <bit>
#include <cfenv>
#include <cmath>
#include <limits>
#include <vector>

namespace {
using namespace sample;
namespace hc = titan::qwen4::hc::v1;

void behavior() {
    std::vector<float> residual(hc::hidden_values), block_out(hc::width), inject(hc::streams);
    for (U s = 0; s < hc::streams; ++s) {
        inject[s] = -1.5F + float(s) * 0.875F;
        for (U c = 0; c < hc::width; ++c) {
            residual[s * hc::width + c] = float(int((s * 31 + c * 13) % 97) - 48) * 0.0625F;
        }
    }
    for (U c = 0; c < hc::width; ++c) {
        block_out[c] = float(int((c * 23) % 89) - 44) * 0.125F;
    }
    const auto res = hc::combine(residual, block_out, inject);
    CHECK(res && res->hidden.size() == hc::hidden_values);
    for (U s = 0; s < hc::streams; ++s) {
        const float w = (1.F / (1.F + std::exp(-inject[s]))) * 2.F;
        for (U c = 0; c < hc::width; ++c) {
            const float prod = block_out[c] * w;
            const float expected = residual[s * hc::width + c] + prod;
            CHECK(std::bit_cast<W>(res->hidden[s * hc::width + c]) == std::bit_cast<W>(expected));
        }
    }
    // Zero injection => w = 1.0 exactly => plain residual + block_out.
    std::vector<float> zero_inj(hc::streams, 0.F);
    const auto plain = hc::combine(residual, block_out, zero_inj);
    CHECK(plain);
    for (U s = 0; s < hc::streams; ++s) {
        for (U c = 0; c < hc::width; ++c) {
            const float expected = residual[s * hc::width + c] + block_out[c];
            CHECK(std::bit_cast<W>(plain->hidden[s * hc::width + c]) == std::bit_cast<W>(expected));
        }
    }
}

void rejects() {
    std::vector<float> res(hc::hidden_values, 0.F), blk(hc::width, 0.F), inj(hc::streams, 0.F);
    auto r1 = hc::combine(std::span<const float>(res).first(hc::hidden_values - 1), blk, inj);
    CHECK(!r1 && r1.error() == "invalid_hc_combine_input");
    auto r2 = hc::combine(res, std::span<const float>(blk).first(hc::width - 1), inj);
    CHECK(!r2 && r2.error() == "invalid_hc_combine_input");
    auto r3 = hc::combine(res, blk, std::span<const float>(inj).first(hc::streams - 1));
    CHECK(!r3 && r3.error() == "invalid_hc_combine_input");

    res[5] = std::numeric_limits<float>::quiet_NaN();
    auto r4 = hc::combine(res, blk, inj);
    CHECK(!r4 && r4.error() == "nonfinite_input");
    res[5] = 0.F;

    blk[10] = std::numeric_limits<float>::infinity();
    auto r5 = hc::combine(res, blk, inj);
    CHECK(!r5 && r5.error() == "nonfinite_input");
    blk[10] = 0.F;

    inj[2] = std::numeric_limits<float>::quiet_NaN();
    auto r6 = hc::combine(res, blk, inj);
    CHECK(!r6 && r6.error() == "nonfinite_input");
    inj[2] = 0.F;

    res[0] = std::numeric_limits<float>::max();
    blk[0] = std::numeric_limits<float>::max();
    auto r7 = hc::combine(res, blk, inj);
    CHECK(!r7 && r7.error() == "nonfinite_accumulator");
    res[0] = 0.F; blk[0] = 0.F;

    std::stop_source stop;
    stop.request_stop();
    auto r8 = hc::combine(res, blk, inj, stop.get_token());
    CHECK(!r8 && r8.error() == "cancelled");

    const auto fenv = std::fegetround();
    CHECK(std::fesetround(FE_UPWARD) == 0);
    auto r9 = hc::combine(res, blk, inj);
    CHECK(!r9 && r9.error() == "floating_environment");
    CHECK(std::fesetround(fenv) == 0);
}

void group(int id) {
    switch (id) {
    case 1: behavior(); break;
    case 2: rejects(); break;
    default: CHECK(false);
    }
}
} // namespace

int main(int argc, char** argv) { return test::run(argc, argv, 2, group); }
