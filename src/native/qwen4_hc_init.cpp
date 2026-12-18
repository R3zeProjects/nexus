#include "titan/qwen4_hc_init.hpp"

#include "titan/numeric.hpp"
#include "titan/q5_k.hpp"

#include <algorithm>
#include <new>

namespace titan::qwen4::hc::v1 {
namespace {
namespace cc=titan::catalog::v1;
namespace num=titan::numeric::v1;
using View=std::string_view;

constexpr View embedding="token_embd.weight";
constexpr Count block_values=num::q5_k::values, blocks=width/block_values;
static_assert(width%block_values==0 && blocks==8 && num::q5_k::bytes==block_bytes);
static_assert(embedding_bytes==blocks*block_bytes && hidden_values==8192);

bool scalar_eq(const cc::Catalog& c,View key,cc::Kind kind,cc::Atom value) noexcept {
    const auto* f=c.find(key);
    return f && f->type()==kind && f->at(0)==value;
}
std::expected<Count,View> vocabulary_length(const cc::Catalog& c) noexcept {
    const auto* vocab=c.find("tokenizer.ggml.tokens");
    if (c.profile().architecture!="qwen4exp" ||
        !scalar_eq(c,"qwen4exp.embedding_length",cc::Kind::u32,std::uint32_t(width)) ||
        !scalar_eq(c,"qwen4exp.hyper_connection.count",cc::Kind::u32,std::uint32_t(streams)) ||
        !scalar_eq(c,"tokenizer.ggml.model",cc::Kind::string,View("gpt2")) ||
        !scalar_eq(c,"tokenizer.ggml.pre",cc::Kind::string,View("qwen4")) ||
        !vocab || vocab->type()!=cc::Kind::array || vocab->element()!=cc::Kind::string ||
        !vocab->size() || vocab->size()>num::max_values)
        return std::unexpected("unsupported_qwen4_hc_profile");
    return vocab->size();
}

bool plain_table(const cc::Catalog& c) noexcept {
    // Do not mistake a Hadamard-latent table or a scaled embedding for its primal rows.
    for (const auto& entry:c.fields())
        if (View(entry.first).starts_with("prism.hadamard.")) return false;
    if (const auto* scale=c.find("qwen4exp.embedding_scale");
        scale && (scale->type()!=cc::Kind::f32 || scale->at(0)!=cc::Atom{0.F})) return false;
    for (const auto& t:c.entries())
        if (View(t.name).starts_with("token_embd.") && t.name!=embedding) return false;
    return true;
}
} // namespace

Result initialize(const wt::Store& store,Id token,Count weight_limit,std::stop_token stop) noexcept {
    if (stop.stop_requested()) return std::unexpected("cancelled");
    const auto* c=store.catalog();
    if (!c) return std::unexpected("store_closed");
    if (!num::environment_ok()) return std::unexpected("floating_environment");
    const auto vocab=vocabulary_length(*c);
    if (!vocab) return std::unexpected(vocab.error());
    if (!plain_table(*c)) return std::unexpected("unsupported_qwen4_embedding_transform");
    const auto* d=c->tensor(embedding);
    if (!d || d->rank!=2 || d->code!=13 || d->extent[0]!=width || d->extent[1]!=*vocab ||
        d->bytes!=*vocab*embedding_bytes)
        return std::unexpected("invalid_qwen4_embedding");
    if (token>=*vocab) return std::unexpected("invalid_id");
    if (weight_limit<embedding_bytes) return std::unexpected("weight_limit");
    const Count chunk=std::min(blocks,store.capacity()/block_bytes);
    if (!chunk) return std::unexpected("window_too_small");

    // Existing bounded row reader; never read token neighbors or reinterpret another table.
    const auto row=num::read_row(store,embedding,token,{},stop);
    if (!row) return std::unexpected(num::reason(row.error()));
    if (row->size()!=width) return std::unexpected("internal_error");
    try {
        Initialized result{std::vector<float>(hidden_values),embedding_bytes,(blocks+chunk-1)/chunk};
        auto tail=result.hidden.begin();
        for (Count i=0;i<streams;++i) tail=std::ranges::copy(*row,tail).out;
        if (const auto ok=store.verify(stop);!ok) return std::unexpected(wt::reason(ok.error()));
        if (!num::environment_ok()) return std::unexpected("floating_environment");
        return result;
    } catch (const std::bad_alloc&) {
        return std::unexpected("allocation_failed");
    }
}
} // namespace titan::qwen4::hc::v1
