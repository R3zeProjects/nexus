#include "titan/catalog_service.hpp"
#include "titan/catalog.hpp"
#include "titan/control.hpp"

#include <optional>
#include <string>

namespace titan::catalog::v1 {
namespace {
namespace api = titan::control::v1;
namespace wire = api::wire;
using Id = std::optional<Count>;

// Only closed-vocabulary, metadata-independent labels are allowed. Never
// serialize arbitrary strings, paths or model-provided exception messages.
void label(std::string& out, View name) {
    constexpr View chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.";
    if (name.find_first_not_of(chars) != View::npos) throw wire::Closed::malformed_output;
    out.push_back('"');
    out.append(name).push_back('"');
}

void property(std::string& out, View key) {
    if (out.back() != '{') out.push_back(',');
    label(out, key);
    out.push_back(':');
}

void text(std::string& out, View key, View value) {
    property(out, key);
    label(out, value);
}

void number(std::string& out, View key, Count value) {
    property(out, key);
    out.append(std::to_string(value));
}

void flag(std::string& out, View key, bool value) {
    property(out, key);
    out.append(value ? "true" : "false");
}

void counts(std::string& out, View key, const std::map<std::string,Count>& items) {
    property(out, key);
    out.push_back('{');
    for (const auto& [name, value] : items) number(out, name, value);
    out.push_back('}');
}

void metadata(std::string& out, const Catalog& catalog) {
    const auto& m = catalog.profile();
    const auto& s = catalog.summary();
    const auto& w = s.weights;
    bool plain = !w.histogram.empty();
    for (const auto& row : w.histogram) plain &= row.first == "f16" || row.first == "f32";

    property(out, "metadata");
    out.push_back('{');
    text(out, "architecture", m.architecture);
    number(out, "block_count", m.blocks);
    counts(out, "bytes_by_type", w.histogram);
    flag(out, "chat_template", m.chat);
    number(out, "context_length", m.context);
    text(out, "dominant_type_by_bytes", w.dominant);
    number(out, "embedding_length", m.width);
    number(out, "excluded_quantized_layouts", s.shapes.excluded);
    number(out, "expert_count", m.experts);
    number(out, "expert_used", m.used);
    number(out, "f16_matrices", s.shapes.f16);
    if (m.file_type == UINT32_MAX) {
        property(out, "file_type");
        out.append("null");
    } else number(out, "file_type", m.file_type);
    flag(out, "fp16_or_fp32_only", plain);
    flag(out, "hybrid", m.hybrid);
    text(out, "kind", "model");
    counts(out, "matvec_candidates", s.shapes.candidates);
    number(out, "output_bytes", w.head.count());
    text(out, "output_type", w.output);
    flag(out, "payload_complete", s.complete);
    flag(out, "quantized", s.shapes.quantized);
    flag(out, "recurrent", m.recurrent);
    flag(out, "rollback_capable", m.rollback);
    number(out, "tensor_bytes", w.total.count());
    out.push_back('}');
}

std::string report(const Catalog& c, Id id) {
    const auto& h = c.header();
    std::string out{"{"};
    text(out, "event", "catalog");
    out.append(R"(,"protocol":"titan-catalog/1")");
    text(out, "variant", c.profile().family);
    text(out, "backend", "none");
    flag(out, "generation", false);
    number(out, "version", h.version);
    number(out, "alignment", h.alignment);
    number(out, "metadata_count", h.fields);
    number(out, "tensor_count", h.tensors);
    number(out, "data_offset", h.data_offset);
    number(out, "file_bytes", h.file_bytes);
    metadata(out, c);
    if (id) number(out, "id", *id);
    out.push_back('}');
    return out;
}

std::string error(View why, Id id, Id offset = {}) {
    std::string out{"{"};
    text(out, "event", "error");
    text(out, "reason", why);
    if (id) number(out, "id", *id);
    if (offset) number(out, "offset", *offset);
    out.push_back('}');
    return out;
}

// Close the source and release the entire snapshot before publishing the frame.
int prepare(std::string& out, View path, Id id) {
    const auto result = inspect(path);
    if (!result) {
        const auto failure = result.error();
        out = error(reason(failure.code), id, failure.offset);
        return failure.code == Error::internal_error ? 5 : 6;
    }
    out = report(**result, id);
    return 0;
}

class Channel final : public wire::PortV1 {
    std::streambuf& target_;
    const View path_;
    api::Request current_{};
    std::string frame_{};

public:
    Channel(std::streambuf& out, View path) : target_(out), path_(path) {}
    wire::Envelope decode(View input) noexcept override {
        current_ = {};
        frame_.clear();
        const auto parsed = api::parse(input);
        if (!parsed) return {parsed.error() == wire::Reject::invalid_id, wire::Id::invalid, false};
        current_ = *parsed;
        return {true, current_.id ? wire::Id::unsigned_integer : wire::Id::missing,
                current_.op == "quit"};
    }
    void reject(wire::Reject bad) override { wire::publish(target_, error(wire::message(bad), {})); }
    void execute(wire::Parts&) override {
        const auto op = current_.op;
        if (op == "inspect") {
            prepare(frame_, path_, current_.id);
        } else if (op == "open_gguf" || op == "load_model" || op == "generate" || op == "audit_snapshots") {
            frame_ = error("not_implemented", current_.id);
        } else {
            frame_ = error("unknown_operation", current_.id);
        }
    }
    void delta(std::span<const std::uint8_t>) override { throw wire::Closed::malformed_output; }
    void terminal() override { wire::publish(target_, frame_); }
};
} // namespace

int once(std::streambuf& out, View path) {
    std::string frame;
    const auto code = prepare(frame, path, {});
    wire::publish(out, frame);
    return code;
}

void serve(std::streambuf& input, std::streambuf& out, View path) {
    Channel channel{out, path};
    wire::publish(out, R"({"event":"service","protocol":"titan-catalog/1","scope":"catalog_only","inspection":true,"generation":false,"backend":"none"})");
    wire::serve<wire::Direct>(input, channel);
}
} // namespace titan::catalog::v1
