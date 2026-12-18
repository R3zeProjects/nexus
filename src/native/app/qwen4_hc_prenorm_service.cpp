#include "titan/qwen4_hc_prenorm_service.hpp"

#include "nexus_next/wire.hpp"
#include "titan/qwen4_hc_prenorm.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cstdint>
#include <new>
#include <optional>
#include <string>
#include <vector>

namespace titan::qwen4::hc::v1 {
namespace {
namespace wire = nexus::next::v1::wire;
using View = std::string_view;

template<class T> bool decimal(View text, T& out) noexcept {
    if (text.empty() || (text.size() > 1 && text.front() == '0')) return false;
    const auto end = text.data() + text.size();
    const auto [p, ec] = std::from_chars(text.data(), end, out);
    return p == end && ec == std::errc{};
}

struct PrenormRequest final {
    Count window{}, weight{};
    bool hidden{}, bits{};
};

std::optional<PrenormRequest> parse_prenorm(int argc, char** argv) noexcept {
    if (argc < 4 || argc > 9 || View(argv[2]).empty()) return {};
    PrenormRequest r;
    for (int i = 3; i < argc; ++i) {
        const View key(argv[i]);
        if (key == "--hidden-f32le" && !r.hidden) {
            r.hidden = true;
            continue;
        }
        if (key == "--bits" && !r.bits) {
            r.bits = true;
            continue;
        }
        if (++i == argc) return {};
        const View value(argv[i]);
        if (key == "--window-bytes" && !r.window) {
            if (!decimal(value, r.window) || !r.window || r.window > wt::max_bytes) return {};
        } else if (key == "--weight-bytes" && !r.weight) {
            if (!decimal(value, r.weight) || !r.weight) return {};
        } else {
            return {};
        }
    }
    if (!r.hidden) return {};
    if (!r.window) r.window = wt::default_bytes;
    if (!r.weight) r.weight = prenorm_bytes;
    return r;
}

bool read_f32le(std::FILE* in, std::span<float> dst) noexcept {
    if (!in) return false;
    std::vector<std::uint8_t> raw(dst.size() * 4);
    if (std::fread(raw.data(), 1, raw.size(), in) != raw.size()) return false;
    if (std::fgetc(in) != EOF || std::ferror(in)) return false;
    for (std::size_t i = 0; i < dst.size(); ++i) {
        const std::uint32_t bits =
            std::uint32_t(raw[i * 4]) |
            (std::uint32_t(raw[i * 4 + 1]) << 8) |
            (std::uint32_t(raw[i * 4 + 2]) << 16) |
            (std::uint32_t(raw[i * 4 + 3]) << 24);
        dst[i] = std::bit_cast<float>(bits);
    }
    return true;
}

void number(std::string& frame, View key, Count n) {
    frame.append(",\"").append(key).append("\":").append(std::to_string(n));
}

int reject(std::streambuf& out, View why) {
    std::string frame{R"({"event":"error","reason":")"};
    frame.append(why).append("\"}");
    wire::publish(out, frame);
    return why == "internal_error" ? 5 : 6;
}
} // namespace

int prenorm_once(std::FILE* in, std::streambuf& out, int argc, char** argv) {
    const auto r = parse_prenorm(argc, argv);
    if (!r) {
        wire::publish(out, R"({"event":"fatal","reason":"invalid_arguments"})");
        return 2;
    }
    try {
        std::vector<float> hidden(hidden_values);
        if (!read_f32le(in, hidden)) return reject(out, "invalid_hc_hidden");
        auto store = wt::Store::open(argv[2], {r->window, 1});
        if (!store) return reject(out, wt::reason(store.error()));
        const auto res = attn_prenorm(*store, hidden, r->weight);
        if (!res) return reject(out, res.error());
        const auto stats = store->stats();
        const auto peak = std::min(prenorm_bytes, r->window / 4 * 4);
        if (stats.live || stats.slots || stats.peak != peak ||
            res->normalized.size() != hidden_values ||
            res->payload_bytes != prenorm_bytes || !res->windows) {
            return reject(out, "internal_error");
        }
        std::string frame{R"({"event":"result","protocol":"titan-qwen4-hc-attn-prenorm/1","generation":false,)"};
        frame.append(R"("backend":"cpu","layer":0,"hidden_scope":"layer_0_attn_prenorm","layout":"stream_major")");
        number(frame, "streams", streams);
        number(frame, "width", width);
        number(frame, "weight_bytes", r->weight);
        number(frame, "window_bytes", r->window);
        number(frame, "payload_bytes", res->payload_bytes);
        number(frame, "windows", res->windows);
        number(frame, "peak_payload_bytes", stats.peak);
        number(frame, "live_payload_bytes", stats.live);
        if (r->bits) {
            frame.append(",\"normalized_u32\":[");
            for (std::size_t i = 0; i < res->normalized.size(); ++i) {
                if (i) frame.push_back(',');
                frame.append(std::to_string(std::bit_cast<std::uint32_t>(res->normalized[i])));
            }
            frame.push_back(']');
        }
        frame.push_back('}');
        if (frame.size() >= wire::max_line) return reject(out, "internal_error");
        if (const auto ok = store->verify(); !ok) return reject(out, wt::reason(ok.error()));
        store->reset();
        wire::publish(out, frame);
        return 0;
    } catch (const std::bad_alloc&) {
        return reject(out, "allocation_failed");
    }
}
} // namespace titan::qwen4::hc::v1
