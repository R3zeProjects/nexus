#include "prefix.hpp"
#include "decoder_detail.hpp"

#include <algorithm>
#include <cstring>
#include <new>

namespace titan::decoder::v1::detail {
static_assert(sizeof(float)==4 && sizeof(Token)==4 && max_budget<(Count{1}<<32));

Count linear(Prompt a,Prompt b) noexcept {
    const Count n=std::min(a.size(),b.size());
    Count i=0;
    while (i<n && a[i]==b[i]) ++i;
    return i;
}
Count blocked(Prompt a,Prompt b) noexcept {
    constexpr Count block=16;
    const Count n=std::min(a.size(),b.size());
    Count i=0;
    while (n-i>=block && !std::memcmp(a.data()+i,b.data()+i,block*sizeof(Token))) i+=block;
    return i+linear(a.subspan(i),b.subspan(i));
}
std::unique_ptr<float[]> allocate_row(Count values) { return std::make_unique<float[]>(values); }

void Prefix::truncate(Count keep) noexcept {
    while (cursor_.size>keep) {
        const auto index=--cursor_.size;
        rows_[index].reset();
        ids_[index]=0;
    }
}
void Prefix::discard() noexcept {
    published_.store({},std::memory_order_release);
    truncate(0);
    cursor_={};
}
Count Prefix::start(Prompt input,Geometry plan,Count budget) {
    try {
        const auto [positions,values,scratch]=plan;
        ensure(!input.empty() && input.size()<=positions && positions<=max_context && values,
               Error::invalid_request);
        ensure(budget && budget<=max_budget && policy_.allocate && policy_.match,Error::invalid_limits);
        ensure(budget>=sizeof(Prefix) && scratch<=budget-sizeof(Prefix) &&
               values<=(budget-sizeof(Prefix)-scratch)/positions/sizeof(float),Error::budget_exhausted);
        ensure(cursor_.size==retained().tokens && (!cursor_.size || cursor_.values==values),
               Error::internal_error);
        const Count cap=std::min(cursor_.size,input.size()-1);
        const auto a=Prompt{ids_}.first(cap);
        const auto b=input.first(cap);
        const auto common=policy_.match(a,b);
        ensure(common<=cap && (common==cap || a[common]!=b[common]) &&
               std::ranges::equal(a.first(common),b.first(common)),Error::internal_error);
        published_.store({},std::memory_order_release);
        truncate(common);
        cursor_={common,values,positions};
        return common;
    } catch (...) {
        discard();
        throw;
    }
}
void Prefix::append(Count position,Token id) {
    ensure(position==cursor_.size && position<cursor_.limit,Error::internal_error);
    try {
        auto values=policy_.allocate(cursor_.values);
        ensure(bool(values),Error::allocation_failed);
        ids_[position]=id;
        rows_[position]=std::move(values);
        ++cursor_.size;
    } catch (const std::bad_alloc&) { throw Failure{Error::allocation_failed}; }
}
std::span<float> Prefix::row(Count position) & {
    ensure(position<cursor_.size,Error::internal_error);
    return {rows_[position].get(),cursor_.values};
}
std::span<const float> Prefix::row(Count position) const & {
    ensure(position<cursor_.size,Error::internal_error);
    return {rows_[position].get(),cursor_.values};
}
void Prefix::publish() noexcept {
    // start() has already bounded both products by max_budget.
    const auto n=static_cast<std::uint32_t>(cursor_.size);
    const auto bytes=static_cast<std::uint32_t>(cursor_.size*cursor_.values*sizeof(float));
    published_.store({n,bytes},std::memory_order_release);
}
} // namespace titan::decoder::v1::detail
