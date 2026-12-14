#include "delta.hpp"
#include "decoder_detail.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <new>
#include <utility>

namespace titan::decoder::v1::detail {
namespace {
using E=Error;
using Values=std::span<const float>;
static_assert(sizeof(float)==4 && sizeof(Token)==4 && max_context==4096);
static_assert(max_budget<(Count{1}<<32) && sizeof(CheckpointState)==8);
constexpr Count block=16384;
constexpr Count seed=14695981039346656037ULL;
constexpr Count prime=1099511628211ULL;
void valid(bool ok) { ensure(ok,E::internal_error); }
void copy(Values src,float* dst,std::stop_token stop) {
    for (Count i=0;i<src.size();i+=block) {
        checkpoint(stop);
        const auto n=std::min(block,src.size()-i);
        std::memcpy(dst+i,src.data()+i,n*sizeof(float));
    }
}
// Word-based rolling integrity check, not authentication or a substitute
// for a byte comparison when linking two successive numeric prefixes.
Count update(Count hash,Token token,Values values,std::stop_token stop) {
    hash=(hash^token)*prime;
    for (Count i=0;i<values.size();i+=block) {
        checkpoint(stop);
        for (const auto& word:values.subspan(i,std::min(block,values.size()-i)))
            hash=(hash^std::bit_cast<Token>(word))*prime;
    }
    return hash;
}
} // namespace

Delta::Delta(Checkpoints config,ArchivePolicy policy):config_(config),policy_(policy) {
    ensure(config.bytes && config.bytes<=max_budget && config.slots &&
           config.slots<=chain_.cuts.size() && config.stride && config.stride<=262144 &&
           policy.copy && policy.victim,E::invalid_limits);
    ensure(config.bytes>=sizeof(Delta),E::budget_exhausted);
}
Count Delta::price(Count length,Count values,Count room) noexcept {
    if (!length || length>max_context || !values || room>max_budget) return 0;
    const Count pages=((length-1)/span+1)*sizeof(Page);
    if (pages>room || values>(room-pages)/length/sizeof(float)) return 0;
    return pages+length*values*sizeof(float);
}
const Delta::Page& Delta::page(Count pos) const {
    valid(pos<max_context && bool(chain_.pages[pos/span]));
    return *chain_.pages[pos/span];
}
std::span<const float> Delta::row(Count pos) const {
    const auto& ptr=page(pos).values[pos%span];
    valid(bool(ptr));
    return {ptr.get(),chain_.width};
}
Count Delta::common(Prompt ids) const {
    const auto cap=std::min(ids.size(),chain_.size());
    Count i=0;
    while (i<cap && page(i).ids[i%span]==ids[i]) ++i;
    return i;
}
bool Delta::extends(const Prefix& live,std::stop_token stop) const {
    if (!chain_.count || live.size()<=chain_.size() || common(live.ids())!=chain_.size()) return false;
    for (Count pos=0;pos<chain_.size();++pos) {
        auto saved=row(pos);
        const auto current=live.row(pos);
        for (Count i=0;i<saved.size();i+=block) {
            checkpoint(stop);
            const Count n=std::min(block,saved.size()-i);
            if (std::memcmp(saved.data()+i,current.data()+i,n*sizeof(float))) return false;
        }
    }
    return true;
}
void Delta::clear() noexcept {
    published_.store({},std::memory_order_release);
    chain_={};
}
void Delta::publish() noexcept {
    published_.store({static_cast<std::uint32_t>(chain_.used),static_cast<std::uint16_t>(chain_.count),
                      static_cast<std::uint16_t>(chain_.size())},std::memory_order_release);
}
void Delta::insert(Cut value) {
    auto& b=chain_;
    if (b.count==config_.slots) {
        std::array<std::uint16_t,64> lengths{};
        for (Count i=0;i<b.count;++i) lengths[i]=static_cast<std::uint16_t>(b.cuts[i].length);
        const auto keys=Lengths{lengths}.first(b.count);
        const auto victim=policy_.victim(keys);
        valid(victim<b.count && victim==oldest_leaf(keys));
        for (Count i=victim+1;i<b.count;++i) b.cuts[i-1]=b.cuts[i];
        --b.count;
    }
    b.cuts[b.count++]=value;
}
bool Delta::capture(const Prefix& live,std::stop_token stop) {
    checkpoint(stop);
    auto& b=chain_;
    const Count n=live.size(),w=live.width();
    const auto cost=price(n,w,config_.bytes-sizeof(Delta));
    if (!cost) return false;
    if (b.count) {
        valid(b.width==w);
        if (common(live.ids())==n) return false;
        (void)audit(stop);
        if (!extends(live,stop)) clear();
    }
    try {
        Count hash=b.count ? b.cuts[b.count-1].digest : seed;
        b.width=w;
        for (Count i=b.size();i<n;++i) {
            checkpoint(stop);
            auto& ptr=b.pages[i/span];
            if (!ptr) ptr=std::make_unique<Page>();
            auto& dst=ptr->values[i%span];
            valid(!dst);
            dst=policy_.copy(w);
            if (!dst) throw std::bad_alloc{};
            ptr->ids[i%span]=live.ids()[i];
            copy(live.row(i),dst.get(),stop);
            hash=update(hash,live.ids()[i],{dst.get(),w},stop);
        }
        checkpoint(stop);
        insert({n,hash});
        b.used=cost;
        return true;
    } catch (const std::bad_alloc&) {
        clear();
        return false;
    } catch (...) {
        clear();
        throw;
    }
}
Verification Delta::audit(std::stop_token stop) const {
    checkpoint(stop);
    const auto& b=chain_;
    valid(b.count<=config_.slots);
    if (!b.count) {
        valid(!b.used && !b.width);
        return {};
    }
    valid(b.used && b.used==price(b.size(),b.width,config_.bytes-sizeof(Delta)));
    const Count unit=sizeof(Token)+b.width*sizeof(float);
    Count pos=0,hash=seed;
    Verification result{};
    for (Count i=0;i<b.count;++i) {
        const auto [end,expected]=b.cuts[i];
        valid(pos<end && end<=b.size());
        if (i) result.increment_bytes=(end-pos)*unit+sizeof(Cut);
        for (;pos<end;++pos) hash=update(hash,page(pos).ids[pos%span],row(pos),stop);
        valid(hash==expected);
        ++result.verified;
        result.latest_bytes=end*unit;
        result.verified_bytes+=result.latest_bytes;
    }
    checkpoint(stop);
    return result;
}
bool Delta::restore(Prompt input,Prefix& live,std::stop_token stop) const {
    checkpoint(stop);
    valid(!input.empty() && !live.size());
    if (!chain_.count) return false;
    valid(live.width()==chain_.width);
    const auto shared=common(input.first(input.size()-1));
    auto k=chain_.count;
    while (k && chain_.cuts[k-1].length>shared) --k;
    if (!k) return false;
    (void)audit(stop);
    const auto end=chain_.cuts[k-1].length;
    try {
        for (Count i=0;i<end;++i) {
            checkpoint(stop);
            live.append(i,page(i).ids[i%span]);
            copy(row(i),live.row(i).data(),stop);
        }
        checkpoint(stop);
        return true;
    } catch (...) {
        live.discard();
        throw;
    }
}
} // namespace titan::decoder::v1::detail
