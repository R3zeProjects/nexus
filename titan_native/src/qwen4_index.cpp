#include "qwen4_index.hpp"
#include "qwen2_detail.hpp"
#include "titan/tokenizer.hpp"

#include <algorithm>
#include <bit>

namespace titan::qwen4::v1 {
namespace {
using namespace detail;
namespace cc=titan::catalog::v1;
namespace base=titan::qwen2::v1::detail;
using Kind=cc::Kind;
constexpr N max_tokens=262144,max_markers=512,max_piece=256,max_names=16U<<20;

template<class T> T value(const cc::Field& field,N i=0) {
    const auto found=field.at(i);
    require(found && std::holds_alternative<T>(*found),E::invalid_dictionary);
    return std::get<T>(*found);
}
const cc::Field& array(const cc::Catalog& model,View name,Kind element) {
    const auto* field=model.find(name);
    require(field && field->type()==Kind::array && field->element()==element,E::invalid_dictionary);
    return *field;
}
Id control(const cc::Catalog& model,View name) {
    const auto* field=model.find(name);
    require(field && field->type()==Kind::u32,E::invalid_controls);
    return value<cc::Word>(*field);
}
void schema(const cc::Catalog& model) {
    require(model.profile().architecture=="qwen4exp",E::unsupported_profile);
    for (const auto& [key,expected]:{std::pair{"tokenizer.ggml.model","gpt2"},
                                     std::pair{"tokenizer.ggml.pre","qwen4"}}) {
        const auto* field=model.find(key);
        require(field && field->type()==Kind::string && value<View>(*field)==expected,E::unsupported_profile);
    }
    constexpr View properties[]{"model","pre","tokens","token_type","merges","eos_token_id","padding_token_id"};
    constexpr View switches[]{"add_bos_token","add_eos_token","clean_spaces"};
    constexpr View prefix="tokenizer.ggml.";
    N flags=0;
    for (const auto& [key,field]:model.fields()) {
        View suffix=key;
        if (!suffix.starts_with(prefix)) continue;
        suffix.remove_prefix(prefix.size());
        if (std::ranges::find(properties,suffix)!=std::end(properties)) continue;
        require(std::ranges::find(switches,suffix)!=std::end(switches),E::unsupported_profile);
        require(field.type()==Kind::boolean,E::invalid_dictionary);
        require(!value<bool>(field),E::unsupported_profile);
        ++flags;
    }
    require(flags==std::size(switches),E::unsupported_profile);
}
Role role(std::int32_t type) {
    switch (type) {
    case 1:return Role::normal;
    case 3:return Role::control;
    case 5:return Role::unused;
    default:throw E::invalid_dictionary;
    }
}
struct Symbol final { View name;Id id; };
using Symbols=std::pmr::vector<Symbol>;
Id lookup(const Symbols& table,View name) noexcept {
    const auto it=std::ranges::lower_bound(table,name,{},&Symbol::name);
    return it!=table.end() && it->name==name ? it->id : missing;
}
std::string raw_bytes(View name) {
    std::string out;
    out.reserve(name.size());
    while (!name.empty()) {
        const auto byte=base::byte(base::next(name));
        require(byte<=255,E::invalid_bytes);
        out.push_back(std::bit_cast<char>(static_cast<unsigned char>(byte)));
    }
    return out;
}

struct Builder final {
    Index& index;
    Symbols names;
    N remaining=max_names;
    std::stop_token stop;
    Builder(Index& data,std::pmr::memory_resource* scratch,std::stop_token signal)
        :index(data),names(scratch),stop(signal) {}
    void charge(View name,N limit) {
        require(name.size()<=limit && name.size()<=remaining,E::dictionary_limit);
        remaining-=name.size();
    }
    void words(const cc::Field& tokens,const cc::Field& types) {
        require(tokens.size()<=max_tokens,E::dictionary_limit);
        require(tokens.size()!=0 && tokens.size()==types.size(),E::invalid_dictionary);
        index.entries.reserve(tokens.size());names.reserve(tokens.size());index.direct.reserve(tokens.size());
        index.alphabet.fill(missing);
        N marked=0;
        for (Id id=0;id<tokens.size();++id) {
            poll(stop);
            const auto name=value<View>(tokens,id);
            charge(name,max_piece);
            require(!name.empty() && name.find('\0')==View::npos && tokenizer::v1::utf8_valid(name),
                    E::invalid_dictionary);
            const auto type=role(value<std::int32_t>(types,id));
            names.push_back({name,id});
            auto& entry=index.entries.emplace_back(type,type==Role::normal ? raw_bytes(name) : std::string(name));
            if (type==Role::normal) {
                index.direct.push_back(id);
                if (entry.bytes.size()==1)
                    index.alphabet[static_cast<unsigned char>(entry.bytes.front())]=id;
            } else if (type==Role::control) {
                require(++marked<=max_markers,E::dictionary_limit);
                index.markers[static_cast<unsigned char>(name.front())].push_back(id);
            }
        }
        std::ranges::sort(names,{},&Symbol::name);
        for (N i=1;i<names.size();++i) require(names[i-1].name!=names[i].name,E::duplicate_piece);
        require(std::ranges::find(index.alphabet,missing)==index.alphabet.end(),E::invalid_bytes);
        std::ranges::sort(index.direct,[&](Id a,Id b){return index.entries[a].bytes<index.entries[b].bytes;});
        for (auto& group:index.markers)
            std::ranges::sort(group,[&](Id a,Id b){
                return index.entries[a].bytes.size()>index.entries[b].bytes.size();
            });
        poll(stop);
    }
    [[nodiscard]] Id named_control(View label) const {
        const auto id=lookup(names,label);
        require(id<index.entries.size() && index.entries[id].role==Role::control,E::invalid_controls);
        return id;
    }
    void controls(const cc::Catalog& model) {
        const auto pad=named_control("<|endoftext|>"),eos=named_control("<|im_end|>");
        require(pad==control(model,"tokenizer.ggml.padding_token_id") &&
                eos==control(model,"tokenizer.ggml.eos_token_id"),E::invalid_controls);
        index.control={pad,named_control("<|im_start|>"),eos,named_control("<think>"),named_control("</think>")};
    }
    [[nodiscard]] Id ordinary_word(View label) const {
        const auto id=lookup(names,label);
        require(id<index.entries.size() && index.entries[id].role==Role::normal,E::invalid_merges);
        return id;
    }
    void rules(const cc::Field& pairs) {
        require(pairs.size()<=max_tokens,E::dictionary_limit);
        index.merges.reserve(pairs.size());
        std::string joined;
        for (Id rank=0;rank<pairs.size();++rank) {
            poll(stop);
            const auto line=value<View>(pairs,rank);
            charge(line,2*max_piece+1);
            const auto at=line.find(' ');
            require(at!=View::npos && at!=0 && at+1<line.size() && line.find(' ',at+1)==View::npos,
                    E::invalid_merges);
            const auto left=line.substr(0,at),right=line.substr(at+1);
            const auto a=ordinary_word(left),b=ordinary_word(right);
            joined.assign(left).append(right);
            // Do not impose Qwen2's rank reachability: the Qwen4 dictionary
            // also has ordinary entries made available by whole-piece lookup.
            index.merges.push_back({key(a,b),{rank,ordinary_word(joined)}});
        }
        std::ranges::sort(index.merges,{},&Merge::pair);
        for (N i=1;i<index.merges.size();++i)
            require(index.merges[i-1].pair!=index.merges[i].pair,E::invalid_merges);
        poll(stop);
    }
};
} // namespace

std::optional<detail::Rule> detail::Index::find(Id a,Id b) const noexcept {
    const auto pair=key(a,b);
    const auto at=std::ranges::lower_bound(merges,pair,{},&Merge::pair);
    if (at==merges.end() || at->pair!=pair) return std::nullopt;
    return at->result;
}
Id detail::Index::exact(View bytes) const noexcept {
    const auto at=std::ranges::lower_bound(direct,bytes,{},[&](Id id){return View{entries[id].bytes};});
    return at!=direct.end() && entries[*at].bytes==bytes ? *at : missing;
}
Vocabulary::Vocabulary(std::unique_ptr<const detail::Index> index) noexcept:index_(std::move(index)) {}
Vocabulary::~Vocabulary()=default;
Result<Owner> load(const cc::Catalog& model,std::stop_token stop,std::pmr::memory_resource* scratch) noexcept {
    return checked<Owner>([&] {
        poll(stop);
        require(scratch!=nullptr,E::invalid_policy);
        schema(model);
        auto index=std::make_unique<Index>();
        Builder builder{*index,scratch,stop};
        builder.words(array(model,"tokenizer.ggml.tokens",Kind::string),
                      array(model,"tokenizer.ggml.token_type",Kind::i32));
        builder.controls(model);
        builder.rules(array(model,"tokenizer.ggml.merges",Kind::string));
        return Owner{new Vocabulary(std::move(index))};
    });
}
Id Vocabulary::size() const noexcept { return static_cast<Id>(index_->entries.size()); }
Controls Vocabulary::controls() const noexcept { return index_->control; }
Result<View> Vocabulary::piece(Id id,bool show) const & noexcept {
    if (id>=size()) return std::unexpected(Error::invalid_id);
    const auto& entry=index_->entries[id];
    if (entry.role==Role::unused) return std::unexpected(Error::invalid_id);
    if (entry.role==Role::control && !show) return View{};
    return View{entry.bytes};
}
} // namespace titan::qwen4::v1
