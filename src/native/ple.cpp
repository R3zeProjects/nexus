#include "titan/ple.hpp"

#include <algorithm>
#include <optional>

namespace titan::ple::v1 {
namespace {
namespace cc=titan::catalog::v1;
using View=std::string_view;
using K=cc::Kind;
using E=Error;
template<class T>
std::optional<T> atom(const cc::Field* field,Count position=0) noexcept {
    if (field) {
        const auto value=field->at(position);
        if (value) if (const auto* p=std::get_if<T>(&*value)) return *p;
    }
    return {};
}
template<class T>
std::optional<T> scalar(const cc::Catalog& c,View key) noexcept {
    const auto* field=c.find(key);
    return field && field->type()!=K::array ? atom<T>(field) : std::nullopt;
}
const cc::Field* array(const cc::Catalog& c,View key,K type,Count n) noexcept {
    const auto* f=c.find(key);
    return f && f->type()==K::array && f->element()==type && f->size()==n ? f : nullptr;
}
} // namespace

Result<Index> Index::bind(const cc::Catalog& c) noexcept {
    if (c.profile().architecture!="qwen4exp" || scalar<View>(c,"tokenizer.ggml.pre")!="qwen4" ||
        scalar<View>(c,"tokenizer.ggml.model")!="gpt2") return std::unexpected(E::unsupported_profile);
    const auto* tokens=c.find("tokenizer.ggml.tokens");
    const auto eos=scalar<Id>(c,"qwen4exp.ple.eos_token_id");
    const auto layer=atom<std::int32_t>(array(c,"qwen4exp.ple.layers",K::i32,1));
    const auto* recurrent=array(c,"qwen4exp.attention.recurrent_layers",K::boolean,c.profile().blocks);
    if (!tokens || tokens->type()!=K::array || tokens->element()!=K::string || tokens->size()>262144 ||
        !eos || *eos>=tokens->size() || atom<View>(tokens,*eos)!="<|endoftext|>" ||
        !layer || *layer<0 || atom<bool>(recurrent,static_cast<Count>(*layer))!=true ||
        scalar<Id>(c,"qwen4exp.ple.ngram_size")!=3U ||
        scalar<Id>(c,"qwen4exp.ple.heads_per_ngram")!=8U ||
        scalar<Id>(c,"qwen4exp.embedding_length_per_layer_input")!=128U)
        return std::unexpected(E::invalid_metadata);
    const auto* table=c.tensor("per_layer_token_embd.weight");
    if (!table || table->rank!=2 || table->code!=7 || table->extent[0]!=128 || table->extent[1]>INT32_MAX)
        return std::unexpected(E::invalid_table);

    Index index;
    index.eos_=*eos;
    index.vocab_=static_cast<Id>(tokens->size());
    const auto* multipliers=array(c,"qwen4exp.ple.layer_multipliers",K::u64,3);
    const auto* offsets=array(c,"qwen4exp.ple.head_offsets",K::u64,16);
    const auto* sizes=array(c,"qwen4exp.ple.head_vocab_sizes",K::u64,16);
    if (!multipliers || !offsets || !sizes) return std::unexpected(E::invalid_metadata);
    for (std::size_t i=0;i<index.multipliers_.size();++i) {
        const auto m=atom<Count>(multipliers,i);
        if (!m || !*m) return std::unexpected(E::invalid_metadata);
        index.multipliers_[i]=*m;
    }
    Count end=0;
    for (std::size_t i=0;i<index.sizes_.size();++i) {
        const auto offset=atom<Count>(offsets,i),size=atom<Count>(sizes,i);
        if (!offset || !size || !*size || *offset<end || *offset>table->extent[1] ||
            *size>table->extent[1]-*offset) return std::unexpected(E::invalid_range);
        index.offsets_[i]=static_cast<Id>(*offset);
        index.sizes_[i]=static_cast<Id>(*size);
        end=*offset+*size;
    }
    return index;
}

Result<Rows> Index::rows(Id token,std::span<const Id> previous) const noexcept {
    if (previous.size()>2) return std::unexpected(E::invalid_history);
    if (token>=vocab_ || std::ranges::any_of(previous,[this](Id id){return id>=vocab_;}))
        return std::unexpected(E::invalid_id);
    const auto last=previous.empty() ? eos_ : previous.back();
    const auto older=previous.size()==2 && last!=eos_ ? previous.front() : eos_;
    // Unsigned multiplication wraps modulo 2^64. Only previous EOS cuts history.
    const auto pair=token*multipliers_[0] ^ last*multipliers_[1];
    const auto triple=pair ^ older*multipliers_[2];
    Rows result{};
    for (std::size_t i=0;i<result.size();++i) {
        const auto mixed=i<8 ? pair : triple;
        result[i]=offsets_[i]+static_cast<Id>(mixed%sizes_[i]);
    }
    return result;
}

View reason(Error code) noexcept {
    switch (code) {
    case E::unsupported_profile:return "unsupported_ple_profile";
    case E::invalid_metadata:return "invalid_ple_metadata";
    case E::invalid_table:return "invalid_ple_table";
    case E::invalid_range:return "invalid_ple_range";
    case E::invalid_history:return "invalid_history";
    case E::invalid_id:return "invalid_id";
    }
    return "internal_error";
}
} // namespace titan::ple::v1
