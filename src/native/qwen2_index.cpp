#include "qwen2_index.hpp"
#include "titan/tokenizer.hpp"

#include <algorithm>
#include <bit>

namespace titan::qwen2::v1 {
namespace {
using namespace detail;
namespace cc=titan::catalog::v1;
using Kind=cc::Kind;
using Catalog=cc::Catalog;
using Scratch=std::pmr::memory_resource;
constexpr N max_tokens=262144,max_markers=512,max_piece=256,max_names=16U<<20;

template<class T> T value(const cc::Field& field,N i=0) {
    const auto v=field.at(i);
    require(v && std::holds_alternative<T>(*v),E::invalid_dictionary);
    return std::get<T>(*v);
}
const cc::Field& array(const Catalog& model,View name,Kind element) {
    const auto* f=model.find(name);
    require(f && f->type()==Kind::array && f->element()==element,E::invalid_dictionary);
    return *f;
}
Id control(const Catalog& model,View key) {
    const auto* f=model.find(key);
    require(f && f->type()==Kind::u32,E::invalid_controls);
    return value<cc::Word>(*f);
}
void schema(const Catalog& model) {
    require(model.profile().architecture=="qwen2",E::unsupported_profile);
    for (const auto& [key,expected]:{std::pair{"tokenizer.ggml.model","gpt2"},
                                     std::pair{"tokenizer.ggml.pre","qwen2"}}) {
        const auto* f=model.find(key);
        require(f && f->type()==Kind::string && value<View>(*f)==expected,E::unsupported_profile);
    }
    constexpr View properties[]{"model","pre","tokens","token_type","merges","bos_token_id",
                                "eos_token_id","padding_token_id"};
    constexpr View switches[]{"add_bos_token","add_eos_token","add_space_prefix","clean_spaces"};
    constexpr View prefix="tokenizer.ggml.";
    for (const auto& [key,f]:model.fields()) {
        View suffix=key;
        if (!suffix.starts_with(prefix)) continue;
        suffix.remove_prefix(prefix.size());
        if (std::ranges::find(properties,suffix)!=std::end(properties)) continue;
        require(std::ranges::find(switches,suffix)!=std::end(switches),E::unsupported_profile);
        require(f.type()==Kind::boolean,E::invalid_dictionary);
        require(!value<bool>(f),E::unsupported_profile);
    }
}
Role role(std::int32_t n) {
    switch (n) {
    case 1:return Role::normal;
    case 3:return Role::control;
    case 4:return Role::user;
    case 5:return Role::unused;
    default:throw E::invalid_dictionary;
    }
}
struct Symbol { View name; Id id; };
using Symbols=std::pmr::vector<Symbol>;
Id lookup(const Symbols& table,View name) {
    const auto it=std::lower_bound(table.begin(),table.end(),name,
                                   [](const Symbol& item,View s){return item.name<s;});
    return it!=table.end() && it->name==name ? it->id : missing;
}
std::string raw_bytes(View name) {
    std::string out;
    out.reserve(name.size());
    while (!name.empty()) {
        const auto b=byte(next(name));
        require(b<=255,E::invalid_bytes);
        out.push_back(std::bit_cast<char>(static_cast<unsigned char>(b)));
    }
    return out;
}

struct Builder {
    Index& index;
    Symbols names;
    std::pmr::vector<std::uint8_t> reachable;
    N remaining=max_names;
    std::stop_token stop;
    Builder(Index& data,Scratch* temp,std::stop_token signal)
        :index(data),names(temp),reachable(temp),stop(signal) {}
    void charge(View name,N limit) {
        require(name.size()<=limit && name.size()<=remaining,E::dictionary_limit);
        remaining-=name.size();
    }
    void words(const cc::Field& tokens,const cc::Field& types) {
        require(tokens.size()<=max_tokens,E::dictionary_limit);
        require(tokens.size()!=0 && tokens.size()==types.size(),E::invalid_dictionary);
        index.entries.reserve(tokens.size());names.reserve(tokens.size());reachable.resize(tokens.size());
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
            auto& entry=index.entries.emplace_back(type,type==Role::normal?raw_bytes(name):std::string(name));
            if (type==Role::normal && entry.bytes.size()==1) {
                const auto b=static_cast<unsigned char>(entry.bytes.front());
                index.alphabet[b]=id;
                reachable[id]=1;
            } else if (type==Role::control || type==Role::user) {
                require(++marked<=max_markers,E::dictionary_limit);
                index.markers[static_cast<unsigned char>(name.front())].push_back(id);
            }
        }
        std::sort(names.begin(),names.end(),[](const Symbol& a,const Symbol& b){return a.name<b.name;});
        for (N i=1;i<names.size();++i) require(names[i-1].name!=names[i].name,E::duplicate_piece);
        require(std::ranges::find(index.alphabet,missing)==index.alphabet.end(),E::invalid_bytes);
        for (auto& group:index.markers)
            std::sort(group.begin(),group.end(),[&](Id a,Id b){
                return index.entries[a].bytes.size()>index.entries[b].bytes.size();
            });
    }
    void controls(const Catalog& model) {
        const auto bos=control(model,"tokenizer.ggml.bos_token_id");
        const auto eos=control(model,"tokenizer.ggml.eos_token_id");
        require(bos==control(model,"tokenizer.ggml.padding_token_id"),E::invalid_controls);
        const auto start=lookup(names,"<|im_start|>");
        for (const auto id:{bos,eos,start})
            require(id<index.entries.size() && index.entries[id].role==Role::control,E::invalid_controls);
        require(bos==lookup(names,"<|endoftext|>") && eos==lookup(names,"<|im_end|>"),E::invalid_controls);
        index.ids={bos,eos,start};
    }
    void rules(const cc::Field& pairs) {
        require(pairs.size()<=max_tokens,E::dictionary_limit);
        index.merges.reserve(pairs.size());
        std::string joined;
        for (Id rank=0;rank<pairs.size();++rank) {
            poll(stop);
            const auto line=value<View>(pairs,rank);
            charge(line,max_piece+1);
            const auto at=line.find(' ');
            require(at!=View::npos && at!=0 && at+1<line.size() && line.find(' ',at+1)==View::npos,
                    E::invalid_merges);
            const auto left=line.substr(0,at),right=line.substr(at+1);
            const auto a=lookup(names,left),b=lookup(names,right);
            require(a!=missing && b!=missing && reachable[a] && reachable[b],E::invalid_merges);
            joined.assign(left).append(right);
            const auto target=lookup(names,joined);
            require(target!=missing && !reachable[target] && index.entries[target].role==Role::normal,
                    E::invalid_merges);
            index.merges.push_back({key(a,b),{rank,target}});
            reachable[target]=1;
        }
        for (N i=0;i<index.entries.size();++i)
            require(index.entries[i].role!=Role::normal || reachable[i],E::invalid_merges);
        std::ranges::sort(index.merges,{},&Merge::pair);
        poll(stop);
    }
};
} // namespace
std::optional<Rule> detail::Index::find(Id left,Id right) const noexcept {
    const auto pair=key(left,right);
    const auto at=std::ranges::lower_bound(merges,pair,{},&Merge::pair);
    if (at==merges.end() || at->pair!=pair) return std::nullopt;
    return at->result;
}
Vocabulary::Vocabulary(std::unique_ptr<const detail::Index> index) noexcept:index_(std::move(index)) {}
Vocabulary::~Vocabulary()=default;
Result<Owner> load(const cc::Catalog& model,std::stop_token stop,Scratch* scratch) noexcept {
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
Id Vocabulary::bos() const noexcept { return index_->ids.bos; }
Id Vocabulary::eos() const noexcept { return index_->ids.eos; }
Id Vocabulary::turn_start() const noexcept { return index_->ids.start; }
std::optional<Rule> Vocabulary::rule(Id a,Id b) const noexcept { return index_->find(a,b); }
Result<View> Vocabulary::piece(Id id,bool show) const & noexcept {
    if (id>=size()) return std::unexpected(Error::invalid_id);
    const auto& entry=index_->entries[id];
    if (entry.role==Role::unused) return std::unexpected(Error::invalid_id);
    if (entry.role==Role::control && !show) return View{};
    return View{entry.bytes};
}
} // namespace titan::qwen2::v1
