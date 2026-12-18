#include "titan/qwen4_hc_combine_service.hpp"

#include "nexus_next/wire.hpp"
#include "titan/qwen4_hc_combine.hpp"

#include <bit>
#include <cstdint>
#include <new>
#include <optional>
#include <string>
#include <vector>

namespace titan::qwen4::hc::v1 {
namespace {
namespace wire = nexus::next::v1::wire;
using View = std::string_view;

struct CombineRequest final {
    bool input{}, bits{};
};

std::optional<CombineRequest> parse_combine(int argc, char** argv) noexcept {
    if (argc < 3 || argc > 4) return {};
    CombineRequest r;
    for (int i = 2; i < argc; ++i) {
        const View key(argv[i]);
        if (key == "--input-f32le" && !r.input) r.input = true;
        else if (key == "--bits" && !r.bits) r.bits = true;
        else return {};
    }
    if (!r.input) return {};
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

int reject(std::streambuf& out, View why) {
    std::string frame{R"({"event":"error","reason":")"};
    frame.append(why).append("\"}");
    wire::publish(out, frame);
    return why == "internal_error" ? 5 : 6;
}
} // namespace

int combine_once(std::FILE* in, std::streambuf& out, int argc, char** argv) {
    const auto r = parse_combine(argc, argv);
    if (!r) {
        wire::publish(out, R"({"event":"fatal","reason":"invalid_arguments"})");
        return 2;
    }
    try {
        std::vector<float> buf(combine_input_values);
        if (!read_f32le(in, buf)) return reject(out, "invalid_hc_combine_input");
        const auto span = std::span<const float>(buf);
        const auto res = combine(
            span.first(hidden_values),
            span.subspan(hidden_values, width),
            span.last(streams));
        if (!res) return reject(out, res.error());
        if (res->hidden.size() != hidden_values) return reject(out, "internal_error");
        std::string frame{R"({"event":"result","protocol":"titan-qwen4-hc-combine/1","generation":false,)"};
        frame.append(R"("backend":"cpu","layout":"stream_major","streams":4,"width":2048)");
        if (r->bits) {
            frame.append(",\"hidden_u32\":[");
            for (std::size_t i = 0; i < res->hidden.size(); ++i) {
                if (i) frame.push_back(',');
                frame.append(std::to_string(std::bit_cast<std::uint32_t>(res->hidden[i])));
            }
            frame.push_back(']');
        }
        frame.push_back('}');
        if (frame.size() >= wire::max_line) return reject(out, "internal_error");
        wire::publish(out, frame);
        return 0;
    } catch (const std::bad_alloc&) {
        return reject(out, "allocation_failed");
    }
}
} // namespace titan::qwen4::hc::v1
