#pragma once
#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace nexus::next::v1::batch {
using Id=std::int32_t;
using Ids=std::span<const Id>;
enum class Outputs {none,last,all};
struct Request {
    Ids ids;
    std::size_t first{};
    Outputs outputs{};
    [[nodiscard]] bool wants(std::size_t i) const noexcept {
        return outputs==Outputs::all || (outputs==Outputs::last && i+1==ids.size());
    }
};
struct Shape {
    std::size_t capacity;
    Id vocabulary,sequences;
};
struct Limits {
    std::size_t context,batch;
    bool sync{};
};

struct Sequential {
    static constexpr int version=1;
    [[nodiscard]] static bool accepts(Ids ids,Id vocabulary) noexcept;
};
struct Grouped {
    static constexpr int version=1;
    [[nodiscard]] static bool accepts(Ids ids,Id vocabulary) noexcept;
};
template<class P>
concept ValidatorV1=requires(Ids ids,Id vocabulary) {
    requires P::version==1;
    {P::accepts(ids,vocabulary)} noexcept -> std::same_as<bool>;
};

[[nodiscard]] bool geometry(const Request& frame,Shape shape) noexcept;
template<ValidatorV1 Rule>
[[nodiscard]] bool valid(const Request& frame,Shape shape) noexcept {
    return geometry(frame,shape) && Rule::accepts(frame.ids,shape.vocabulary);
}

// Structural adapter: only the text-row subset, not an exported binary layout.
template<class T>
concept StorageV1=requires(T& store,typename T::token& row) {
    {store.n_tokens_max} -> std::convertible_to<std::size_t>;
    {store.n_vocab} -> std::convertible_to<Id>;
    {store.n_seq_max} -> std::convertible_to<Id>;
    requires std::same_as<decltype(store.tokens),std::vector<typename T::token>>;
    requires std::same_as<decltype(row.id),Id>;
    requires std::same_as<decltype(row.pos),std::array<Id,4>>;
    {row.seq_ids.size()} -> std::convertible_to<std::size_t>;
    {row.seq_ids.swap(row.seq_ids)} noexcept;
    {row.seq_ids.insert(0)};
    {*row.seq_ids.begin()} -> std::convertible_to<Id>;
    {store.embd.clear()} noexcept;
    {store.state.clear()} noexcept;
    {store.span_types.clear()} noexcept;
    {store.n_embd=0} noexcept;
    {row.has_embd=false} noexcept;
    {row.has_state=false} noexcept;
    {row.state_row=-1} noexcept;
    {row.embd_row=-1} noexcept;
    {row.state_off=0} noexcept;
    {row.embd_off=0} noexcept;
    {row.span=0} noexcept;
    {row.attn_scope=0} noexcept;
    {row.output=false} noexcept;
};

namespace detail {
template<StorageV1 T> [[nodiscard]] Shape properties(const T& target) noexcept {
    return {target.n_tokens_max,target.n_vocab,target.n_seq_max};
}
template<class Row> [[nodiscard]] bool ready(const Row& row) noexcept {
    return row.seq_ids.size()==1 && *row.seq_ids.begin()==0;
}
template<class Row> void write(Row& row,const Request& frame,std::size_t i) noexcept {
    row.id=frame.ids[i];
    row.has_state=false;
    row.has_embd=false;
    row.state_off=0;
    row.embd_off=0;
    row.state_row=-1;
    row.embd_row=-1;
    row.attn_scope=0;
    row.span=0;
    row.output=frame.wants(i);
    row.pos={static_cast<Id>(frame.first+i),0,0,0};
}
} // namespace detail

// Only publish after every potentially throwing allocation has succeeded.
// Rows and input IDs must have independent owners; the caller owns this slot exclusively.
template<ValidatorV1 Rule,StorageV1 Target>
[[nodiscard]] Id fill(Target& target,const Request& frame) {
    if (!valid<Rule>(frame,detail::properties(target))) return -1;
    auto& rows=target.tokens;
    const auto n=frame.ids.size();
    const auto prior=std::min(n,rows.size());
    std::size_t reused=0;
    for (std::size_t i=0;i<prior;++i) reused+=detail::ready(rows[i])?1U:0U;
    if (reused==n) {
        while (rows.size()>n) rows.pop_back();
        for (std::size_t i=0;i<n;++i) detail::write(rows[i],frame,i);
    } else {
        std::vector<typename Target::token> staged(n);
        for (std::size_t i=0;i<n;++i) {
            if (i>=prior || !detail::ready(rows[i])) staged[i].seq_ids.insert(0);
            detail::write(staged[i],frame,i);
        }
        for (std::size_t i=0;i<prior;++i) {
            if (!staged[i].seq_ids.size()) staged[i].seq_ids.swap(rows[i].seq_ids);
        }
        rows.swap(staged);
    }
    target.state.clear();
    target.embd.clear();
    target.span_types.clear();
    target.n_embd=0;
    return static_cast<Id>(reused);
}

// C-compatible count/position entry. Reject counts before constructing a span.
template<ValidatorV1 Rule,StorageV1 Target>
[[nodiscard]] Id pack(Target* target,const Id* ids,Id count,Id first,bool last) noexcept {
    if (!target || !ids || count<1 || first<0 ||
        static_cast<std::size_t>(count)>target->n_tokens_max) return -1;
    try {
        return fill<Rule>(*target,{{ids,static_cast<std::size_t>(count)},static_cast<std::size_t>(first),
                                   last?Outputs::last:Outputs::none});
    } catch (...) {return -1;}
}

// Verify the exact slot about to be consumed, not a cached flag or receipt.
template<ValidatorV1 Rule,StorageV1 Target>
[[nodiscard]] bool matches(const Target& target,const Request& frame) noexcept {
    if (!valid<Rule>(frame,detail::properties(target)) || target.tokens.size()!=frame.ids.size() ||
        target.n_embd || !target.state.empty() || !target.embd.empty() || !target.span_types.empty()) return false;
    for (std::size_t i=0;i<frame.ids.size();++i) {
        const auto& row=target.tokens[i];
        if (row.id!=frame.ids[i] || row.output!=frame.wants(i) || !detail::ready(row) ||
            row.pos!=std::array<Id,4>{static_cast<Id>(frame.first+i),0,0,0} ||
            row.has_embd || row.has_state || row.embd_off || row.state_off ||
            row.embd_row!=-1 || row.state_row!=-1 || row.span || row.attn_scope) return false;
    }
    return true;
}

class ComputeV1 {
protected:
    ComputeV1()=default;
public:
    static constexpr int version=1;
    virtual ~ComputeV1()=default;
    ComputeV1(const ComputeV1&)=delete;
    ComputeV1& operator=(const ComputeV1&)=delete;
    ComputeV1(ComputeV1&&)=delete;
    ComputeV1& operator=(ComputeV1&&)=delete;

    [[nodiscard]] virtual bool prepared(const Request& frame) const noexcept=0;
    virtual void clear_errors() noexcept=0;
    virtual int process()=0;
    [[nodiscard]] virtual std::string dense_error() const=0;
    [[nodiscard]] virtual std::string expert_error() const=0;
    virtual void sync()=0;
    virtual void control()=0;
};

// One call, no automatic retry. An exception after device invocation requires host reset.
void submit(ComputeV1& port,const Request& frame,Limits limits,std::vector<Id>& active);
} // namespace nexus::next::v1::batch
