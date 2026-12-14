#include "tokenizer_detail.hpp"

#include <algorithm>
#include <bit>
#include <new>
#include <utility>

namespace titan::tokenizer::v1 {
namespace {
using namespace detail;
namespace cc=titan::catalog::v1;
using E=Error;
using Kind=cc::Kind;
using Model=cc::Catalog;

template<class T> T value(const cc::Field& field,N i=0) {
    const auto elem=field.at(i);
    require(elem && std::holds_alternative<T>(*elem),E::invalid_dictionary);
    return std::get<T>(*elem);
}
const cc::Field& field(const Model& model,View key) {
    const auto* f=model.find(key);
    require(f!=nullptr,E::invalid_dictionary);
    return *f;
}
const cc::Field& array(const Model& model,View key,Kind kind) {
    const auto& f=field(model,key);
    require(f.type()==Kind::array && f.element()==kind,E::invalid_dictionary);
    return f;
}

void schema(const Model& model) {
    constexpr View keys[]{
        "model","tokens","scores","token_type","bos_token_id","eos_token_id","unknown_token_id",
        "padding_token_id","seperator_token_id","add_space_prefix","add_bos_token","add_eos_token",
        "clean_spaces"
    };
    constexpr View prefix="tokenizer.ggml.";
    for (const auto& f:model.fields()) {
        View name=f.first;
        if (!name.starts_with(prefix)) continue;
        name.remove_prefix(prefix.size());
        require(std::ranges::find(keys,name)!=std::end(keys),E::unsupported_profile);
    }
    const auto* type=model.find("tokenizer.ggml.model");
    require(type && type->type()==Kind::string && value<View>(*type)=="llama",E::unsupported_profile);
    for (View name:{"tokenizer.ggml.padding_token_id","tokenizer.ggml.seperator_token_id"}) {
        const auto* f=model.find(name);
        if (f) require(f->type()==Kind::u32 && value<cc::Word>(*f)==UINT32_MAX,E::unsupported_profile);
    }
}

bool flag(const Model& m,View key,bool fallback) {
    const auto* f=m.find(key);
    if (!f) return fallback;
    require(f->type()==Kind::boolean,E::invalid_dictionary);
    return value<bool>(*f);
}

Id control(const Model& m,View name,N n) {
    const auto& f=field(m,name);
    require(f.type()==Kind::u32,E::invalid_controls);
    auto id=value<cc::Word>(f);
    require(id<n,E::invalid_controls);
    return static_cast<Id>(id);
}

void byte(Index& index,Entry& entry,Id id) {
    const View text=entry.name;
    require(text.size()==6 && text.starts_with("<0x") && text.back()=='>',E::invalid_bytes);
    constexpr View hex="0123456789ABCDEF";
    const auto high=hex.find(text[3]);
    const auto low=hex.find(text[4]);
    require(high<16 && low<16,E::invalid_bytes);
    const auto code=high*16+low;
    require(index.bytes[code]<0,E::invalid_bytes);
    index.bytes[code]=id;
    entry.decoded.push_back(std::bit_cast<char>(static_cast<unsigned char>(code)));
}
void decode_entry(Index& index,Entry& entry,Id id) {
    const auto c=index.control;
    if (id==c.bos || id==c.eos || id==c.unknown) {
        const bool unknown=id==c.unknown;
        const View expected=unknown ? "<unk>" : (id==c.bos ? "<s>" : "</s>");
        require(entry.type==(unknown ? Type::unknown : Type::control) && entry.name==expected,E::invalid_controls);
        return;
    }
    require(entry.type!=Type::unknown && entry.type!=Type::control,E::invalid_controls);
    if (entry.type==Type::byte) return byte(index,entry,id);
    require(entry.type==Type::normal,E::invalid_dictionary);
    View s=entry.name;
    while (!s.empty()) {
        if (s.starts_with(marker)) {
            entry.decoded.push_back(' ');
            s.remove_prefix(marker.size());
        } else {
            entry.decoded.push_back(s.front());
            s.remove_prefix(1);
        }
    }
}

std::unique_ptr<Index> build(const Model& model,std::stop_token stop) {
    checkpoint(stop);
    schema(model);
    const auto& names=array(model,"tokenizer.ggml.tokens",Kind::string);
    const auto& scores=array(model,"tokenizer.ggml.scores",Kind::f32);
    const auto& types=array(model,"tokenizer.ggml.token_type",Kind::i32);
    const N count=names.size();
    require(count>=260 && count<=max_ids && scores.size()==count && types.size()==count,E::invalid_dictionary);
    auto index=std::make_unique<Index>();
    auto& ids=index->control;
    ids={control(model,"tokenizer.ggml.bos_token_id",count),
         control(model,"tokenizer.ggml.eos_token_id",count),
         control(model,"tokenizer.ggml.unknown_token_id",count)};
    require(ids.bos!=ids.eos && ids.bos!=ids.unknown && ids.eos!=ids.unknown,E::invalid_controls);
    index->add={flag(model,"tokenizer.ggml.add_bos_token",true),
                flag(model,"tokenizer.ggml.add_eos_token",false),
                flag(model,"tokenizer.ggml.add_space_prefix",true)};
    require(!flag(model,"tokenizer.ggml.clean_spaces",false),E::unsupported_profile);
    index->bytes.fill(-1);
    index->entries.resize(count);
    N remaining=16U<<20;
    for (N i=0;i<count;++i) {
        if (i%64==0) checkpoint(stop);
        auto& entry=index->entries[i];
        const auto text=value<View>(names,i);
        require(!text.empty() && text.size()<=256 && text.size()<=remaining &&
                text.find('\0')==View::npos && utf8_valid(text),E::invalid_dictionary);
        remaining-=text.size();
        entry.name=text;
        entry.score=value<float>(scores,i);
        require((std::bit_cast<cc::Word>(entry.score)&0x7f800000U)!=0x7f800000U,E::invalid_dictionary);
        entry.type=static_cast<Type>(value<std::int32_t>(types,i));
        const auto id=static_cast<Id>(i);
        require(index->names.emplace(View(entry.name),id).second,E::duplicate_piece);
        decode_entry(*index,entry,id);
    }
    require(std::ranges::all_of(index->bytes,[](Id id){return id>=0;}),E::invalid_bytes);
    checkpoint(stop);
    return index;
}
} // namespace

bool utf8_valid(View text) noexcept {
    const auto at=[&](std::size_t i){return static_cast<unsigned char>(text[i]);};
    while (!text.empty()) {
        const auto c=at(0);
        if (c<0x80U) { text.remove_prefix(1);continue; }
        if (c<0xc2U || c>0xf4U) return false;
        const auto n=detail::length(text.front());
        if (text.size()<n) return false;
        for (std::size_t j=1;j<n;++j) if ((at(j)&0xc0U)!=0x80U) return false;
        if ((c==0xe0U && at(1)<0xa0U) || (c==0xedU && at(1)>0x9fU) ||
            (c==0xf0U && at(1)<0x90U) || (c==0xf4U && at(1)>0x8fU)) return false;
        text.remove_prefix(n);
    }
    return true;
}

Vocabulary::Vocabulary(std::unique_ptr<const detail::Index> index) noexcept : index_(std::move(index)) {}
Vocabulary::~Vocabulary()=default;
Id Vocabulary::size() const noexcept { return static_cast<Id>(index_->entries.size()); }
Id Vocabulary::bos() const noexcept { return index_->control.bos; }
Id Vocabulary::eos() const noexcept { return index_->control.eos; }
Result<Owner> load(const cc::Catalog& model,std::stop_token stop) noexcept {
    try { return Owner(new Vocabulary(build(model,stop))); }
    catch (Error e) { return std::unexpected(e); }
    catch (const std::bad_alloc&) { return std::unexpected(E::allocation_failed); }
    catch (...) { return std::unexpected(E::internal_error); }
}

View reason(Error e) noexcept {
    switch (e) {
    case E::cancelled: return "cancelled";
    case E::unsupported_profile: return "unsupported_tokenizer";
    case E::invalid_dictionary: return "invalid_dictionary";
    case E::duplicate_piece: return "duplicate_piece";
    case E::invalid_controls: return "invalid_controls";
    case E::invalid_bytes: return "invalid_byte_tokens";
    case E::invalid_prompt: return "invalid_prompt";
    case E::invalid_utf8: return "invalid_utf8";
    case E::invalid_id: return "invalid_id";
    case E::input_limit: return "input_limit";
    case E::output_limit: return "output_limit";
    case E::context_exceeded: return "context_exceeded";
    case E::invalid_policy: return "invalid_text_policy";
    case E::allocation_failed: return "allocation_failed";
    case E::internal_error: return "internal_error";
    }
    return "internal_error";
}
} // namespace titan::tokenizer::v1
