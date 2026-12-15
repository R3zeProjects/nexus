#include "../numeric/fixture.hpp"
#include "titan/qwen4_hc_prenorm.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <limits>

namespace {
using namespace sample;
namespace hc = titan::qwen4::hc::v1;

enum class Alter {
    none, wrong_arch, wrong_width_meta, wrong_hc, wrong_eps, no_eps,
    no_gamma, wrong_rank, wrong_extent, wrong_type, extra_tensor
};

float gamma_at(U idx) {
    const U stream = idx / hc::width;
    const U col = idx % hc::width;
    const float base = 0.75F + 0.125F * float(stream) + float((col * 17 + stream * 5) % 31) * 0.03125F;
    return ((col + stream) % 7 == 0) ? -base : base;
}

std::vector<float> make_hidden() {
    std::vector<float> h(hc::hidden_values);
    for (U s = 0; s < hc::streams; ++s) {
        for (U c = 0; c < hc::width; ++c) {
            const float v = float(int((s * 53 + c * 19) % 101) - 50) * 0.0625F * float(s + 1);
            h[s * hc::width + c] = v;
        }
    }
    h[0] = -0.F;
    return h;
}

struct Access final { U at, len; };

class Input final : public cc::SourceV1 {
    Bytes raw_;
    U data_start_{};
public:
    bool armed = false;
    U reads{};
    mutable U verifications{};
    U fault_at{}, cancel_at{}, changed_at_verify{}, cancel_at_verify{}, down_at_verify{};
    std::optional<U> bad_gamma_idx;
    std::array<Access, 128> seen{};
    mutable std::stop_source stop;

    explicit Input(Alter a = Alter::none) {
        const bool extra = a == Alter::extra_tensor;
        const bool has_eps = a != Alter::no_eps;
        Writer w;
        w.put(W{0x46554747}); w.put(W{3}); w.put(U(extra ? 2 : 1)); w.put(U(has_eps ? 4 : 3));
        auto text = [&](V key, V value) { w.text(key); w.put(W{8}); w.text(value); };
        auto word = [&](V key, W value) { w.text(key); w.put(W{4}); w.put(value); };
        text("general.architecture", a == Alter::wrong_arch ? "qwen2" : "qwen4exp");
        word("qwen4exp.embedding_length", W(a == Alter::wrong_width_meta ? hc::width / 2 : hc::width));
        word("qwen4exp.hyper_connection.count", W(a == Alter::wrong_hc ? 2 : hc::streams));
        if (has_eps) {
            w.text("qwen4exp.attention.layer_norm_rms_epsilon");
            w.put(W{6});
            w.put(a == Alter::wrong_eps ? 1.0e-5F : 1.0e-6F);
        }

        const U count = a == Alter::wrong_extent ? hc::hidden_values - 4 : hc::hidden_values;
        const W type = a == Alter::wrong_type ? 1 : 0; // 1=F16, 0=F32
        const U elem_bytes = type == 0 ? 4 : 2;
        const U payload = count * elem_bytes;
        w.text(a == Alter::no_gamma ? "blk.1.hc_attn_norm.weight" : "blk.0.hc_attn_norm.weight");
        w.put(W(a == Alter::wrong_rank ? 2 : 1));
        if (a == Alter::wrong_rank) {
            w.put(U(hc::width));
            w.put(U(hc::streams));
        } else {
            w.put(count);
        }
        w.put(type);
        w.put(U{0});
        if (extra) {
            w.text("blk.0.hc_attn_norm.bias");
            w.put(W{1}); w.put(U{1}); w.put(W{0}); w.put(payload);
        }
        w.align();
        data_start_ = w.raw.size();
        if (type == 0) {
            for (U i = 0; i < count; ++i) w.put(gamma_at(i));
        } else {
            w.raw.resize(data_start_ + payload);
        }
        if (extra) w.put(1.F);
        raw_ = std::move(w.raw);
    }

    U extent() const noexcept override { return raw_.size(); }
    cc::Error verify() const noexcept override {
        if (!armed) return cc::Error::ok;
        const U n = ++verifications;
        if (n == cancel_at_verify) stop.request_stop();
        if (n == down_at_verify) CHECK(std::fesetround(FE_DOWNWARD) == 0);
        return n == changed_at_verify ? cc::Error::model_source_changed : cc::Error::ok;
    }
    cc::Error read(U at, std::span<B> out) noexcept override {
        if (!armed) return cc::Memory(raw_).read(at, out);
        CHECK(at >= data_start_ && reads < seen.size());
        const auto offset = at - data_start_;
        seen[reads++] = {offset, out.size()};
        if (reads == fault_at) return cc::Error::short_read;
        if (reads == cancel_at) stop.request_stop();
        const auto e = cc::Memory(raw_).read(at, out);
        if (bad_gamma_idx) {
            const U byte_pos = (*bad_gamma_idx) * 4;
            if (byte_pos >= offset && byte_pos + 4 <= offset + out.size()) {
                const W nan_bits = 0x7fc00000U;
                const auto p = byte_pos - offset;
                for (U k = 0; k < 4; ++k) out[p + k] = B((nan_bits >> (k * 8)) & 0xffU);
            }
        }
        return e;
    }
};

wt::Store attach(const std::shared_ptr<Input>& in, U window = hc::prenorm_bytes) {
    auto s = wt::Store::attach(in, {window, 1});
    CHECK(s);
    in->armed = true;
    return std::move(*s);
}
void free_store(const wt::Store& s) { CHECK(!s.stats().live && !s.stats().slots); }
void rejected(const hc::PrenormResult& r, V why) { CHECK(!r && r.error() == why); }

void compare(const hc::Prenormed& run, std::span<const float> hidden) {
    CHECK(run.normalized.size() == hc::hidden_values && run.payload_bytes == hc::prenorm_bytes);
    for (U s = 0; s < hc::streams; ++s) {
        double sum = 0.0;
        for (U c = 0; c < hc::width; ++c) {
            const float x = hidden[s * hc::width + c];
            sum += static_cast<double>(x * x);
        }
        const float mean = static_cast<float>(sum / double(hc::width));
        const float sc = 1.F / std::sqrt(mean + 1.0e-6F);
        for (U c = 0; c < hc::width; ++c) {
            const float expected = (hidden[s * hc::width + c] * sc) * gamma_at(s * hc::width + c);
            CHECK(std::bit_cast<W>(run.normalized[s * hc::width + c]) == std::bit_cast<W>(expected));
        }
    }
}

void windows() {
    const auto hidden = make_hidden();
    for (U cap : {4096U, 8192U, 16384U, 32768U, 1048576U}) {
        auto in = std::make_shared<Input>();
        auto store = attach(in, cap);
        const auto res = hc::attn_prenorm(store, hidden);
        CHECK(res);
        compare(*res, hidden);
        const auto step = std::min(hc::prenorm_bytes, cap / 4 * 4);
        const auto need = (hc::prenorm_bytes + step - 1) / step;
        CHECK(res->windows == need && in->reads == need);
        CHECK(store.stats().peak == step);
        free_store(store);
    }
    // Streams must be independent: scaling stream 1 must not change streams 0, 2, 3.
    auto altered = hidden;
    for (U c = 0; c < hc::width; ++c) altered[hc::width + c] *= 0.25F;
    auto in1 = std::make_shared<Input>();
    auto s1 = attach(in1);
    const auto r0 = hc::attn_prenorm(s1, hidden);
    const auto r1 = hc::attn_prenorm(s1, altered);
    CHECK(r0 && r1);
    for (U s : {0U, 2U, 3U}) {
        for (U c = 0; c < hc::width; ++c) {
            const U idx = s * hc::width + c;
            CHECK(std::bit_cast<W>(r0->normalized[idx]) == std::bit_cast<W>(r1->normalized[idx]));
        }
    }
}

void rejects() {
    const auto hidden = make_hidden();
    rejected(hc::attn_prenorm(wt::Store{}, hidden), "store_closed");
    {
        auto in = std::make_shared<Input>();
        auto s = attach(in);
        std::vector<float> bad_size(hc::hidden_values - 1, 0.F);
        rejected(hc::attn_prenorm(s, bad_size), "invalid_hc_hidden");
        auto bad_val = hidden;
        bad_val[17] = std::numeric_limits<float>::quiet_NaN();
        rejected(hc::attn_prenorm(s, bad_val), "nonfinite_input");
        bad_val[17] = std::numeric_limits<float>::infinity();
        rejected(hc::attn_prenorm(s, bad_val), "nonfinite_input");
        auto huge = hidden;
        huge[0] = 1.0e30F;
        rejected(hc::attn_prenorm(s, huge), "nonfinite_accumulator");
        CHECK(!in->reads);
        free_store(s);
    }
    for (auto ch : {Alter::wrong_arch, Alter::wrong_width_meta, Alter::wrong_hc, Alter::wrong_eps, Alter::no_eps}) {
        auto in = std::make_shared<Input>(ch);
        auto s = attach(in);
        rejected(hc::attn_prenorm(s, hidden), "unsupported_qwen4_hc_profile");
        CHECK(!in->reads); free_store(s);
    }
    for (auto ch : {Alter::no_gamma, Alter::wrong_rank, Alter::wrong_extent, Alter::wrong_type, Alter::extra_tensor}) {
        auto in = std::make_shared<Input>(ch);
        auto s = attach(in);
        rejected(hc::attn_prenorm(s, hidden), "invalid_qwen4_hc_norm");
        CHECK(!in->reads); free_store(s);
    }
    {
        auto in = std::make_shared<Input>();
        auto s = attach(in);
        rejected(hc::attn_prenorm(s, hidden, hc::prenorm_bytes - 1), "weight_limit");
        const auto fenv = std::fegetround();
        CHECK(std::fesetround(FE_UPWARD) == 0);
        rejected(hc::attn_prenorm(s, hidden), "floating_environment");
        CHECK(std::fesetround(fenv) == 0);
        CHECK(!in->reads); free_store(s);
    }
    {
        auto in = std::make_shared<Input>();
        auto small = attach(in, 3);
        rejected(hc::attn_prenorm(small, hidden), "window_too_small");
        CHECK(!in->reads); free_store(small);
    }
}

void failures() {
    const auto hidden = make_hidden();
    for (const U where : {1U, 2U, 4U}) {
        auto in = std::make_shared<Input>();
        auto s = attach(in, 8192U);
        in->fault_at = where;
        rejected(hc::attn_prenorm(s, hidden), "short_read");
        CHECK(in->reads == where); free_store(s);
    }
    {
        auto in = std::make_shared<Input>();
        auto s = attach(in, 8192U);
        in->bad_gamma_idx = 6000U;
        rejected(hc::attn_prenorm(s, hidden), "nonfinite_weight");
        free_store(s);
    }
    {
        auto in = std::make_shared<Input>();
        auto s = attach(in, 8192U);
        in->changed_at_verify = 9U;
        rejected(hc::attn_prenorm(s, hidden), "model_source_changed");
        free_store(s);
    }
}

void cancellation() {
    const auto hidden = make_hidden();
    for (const U at : {1U, 4U, 0U}) {
        auto in = std::make_shared<Input>();
        auto s = attach(in, 8192U);
        std::stop_source stopped;
        stopped.request_stop();
        rejected(hc::attn_prenorm(s, hidden, hc::prenorm_bytes, stopped.get_token()), "cancelled");
        CHECK(!in->reads);
        in->cancel_at = at;
        if (!at) in->cancel_at_verify = 9U;
        rejected(hc::attn_prenorm(s, hidden, hc::prenorm_bytes, in->stop.get_token()), "cancelled");
        CHECK(in->reads == (at ? at : 4U)); free_store(s);
    }
}

void group(int id) {
    switch (id) {
    case 1: windows(); break;
    case 2: rejects(); break;
    case 3: failures(); break;
    case 4: cancellation(); break;
    default: CHECK(false);
    }
}
} // namespace

int main(int argc, char** argv) { return test::run(argc, argv, 4, group); }
