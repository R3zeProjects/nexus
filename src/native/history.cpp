#include "nexus_next/history.hpp"
#include <cstring>
#include <iterator>

namespace nexus::next::v1::history {
namespace {
constexpr auto id_cost=sizeof(Id);
bool charge(std::size_t& total,std::size_t n,std::size_t scale=1) noexcept {
    if (n>(max_bytes-total)/scale) return false;
    total+=n*scale;
    return true;
}
bool proper(IdsView small,IdsView large) noexcept {
    return small.size()<large.size() && std::equal(small.begin(),small.end(),large.begin());
}
template<class T> T integer(const std::uint8_t* src) noexcept {
    T value;
    std::memcpy(&value,src,sizeof(value));
    return value;
}
std::uint32_t word(const std::uint8_t* src) noexcept {return integer<std::uint32_t>(src);}
bool matches(BytesView cells,std::size_t total,std::size_t stride) noexcept {
    if (total>cells.size()/stride) return false;
    for (std::size_t i=0;i<total;++i) {
        const auto* p=cells.data()+i*stride;
        if (word(p)!=i || word(p+4)!=1 || word(p+stride-4)!=0) return false;
    }
    return true;
}
struct Compare {
    BytesView expected;
    bool operator()(BytesView bytes,std::size_t at) const noexcept {
        return std::memcmp(expected.data()+at,bytes.data(),bytes.size())==0;
    }
};
struct Copy {
    std::span<std::uint8_t> output;
    bool operator()(BytesView bytes,std::size_t at) const noexcept {
        std::memcpy(output.data()+at,bytes.data(),bytes.size());
        return true;
    }
};
template<class Sink>
std::optional<Projection> walk(BytesView source,std::size_t total,std::uint32_t count,
                               std::size_t destination,Sink sink) noexcept {
    if (!count || total<2 || count>total || total>max_tokens || source.size()<32 || destination<32)
        return {};
    const auto* p=source.data();
    if (word(p)!=0xaf143cd8U || word(p+4)!=0 || word(p+8)!=1 || word(p+12)!=total) return {};
    const auto original=source.size();
    std::size_t at=0;
    auto take=[&](std::size_t used,std::size_t kept) {
        if (used>source.size() || kept>used || kept>destination-at || !sink(source.first(kept),at))
            return false;
        source=source.subspan(used);
        at+=kept;
        return true;
    };
    if (!take(12,12) || !sink({reinterpret_cast<const std::uint8_t*>(&count),sizeof(count)},12)) return {};
    source=source.subspan(4); at=16;
    const auto cell=matches(source,total,12)?12U:matches(source,total,24)?24U:0U;
    if (!cell || !take(total*cell,std::size_t(count)*cell) || source.size()<16) return {};
    const auto transpose=word(source.data()),layers=word(source.data()+4);
    if (transpose>1 || !layers || layers>4096 || !take(16,16)) return {};
    for (unsigned side=0;side<2;++side) {
        const bool column=side!=0 && transpose!=0;
        for (std::uint32_t layer=0;layer<layers;++layer) {
            if (source.size()<12) return {};
            const auto* shape=source.data()+4;
            const auto step=column ? word(shape) : integer<std::uint64_t>(shape);
            const auto rows=column ? word(shape+4) : 1U;
            if (!step || !rows || !take(12,12) || step>source.size()/total) return {};
            const auto width=static_cast<std::size_t>(step)*total;
            if (rows>source.size()/width) return {};
            const auto part=static_cast<std::size_t>(step)*count;
            for (std::uint32_t row=0;row<rows;++row) if (!take(width,part)) return {};
        }
    }
    return Projection{original-source.size(),at};
}
} // namespace
std::size_t ScalarPrefix::shared(IdsView a,IdsView b) noexcept {
    const auto n=std::min(a.size(),b.size());
    std::size_t i=0;
    while (i<n && a[i]==b[i]) ++i;
    return i;
}
std::size_t BlockPrefix::shared(IdsView a,IdsView b) noexcept {
    constexpr std::size_t block=16;
    std::size_t pos=0;
    const auto n=std::min(a.size(),b.size());
    while (n-pos>=block && !std::memcmp(a.data()+pos,b.data()+pos,block*id_cost)) pos+=block;
    return pos+ScalarPrefix::shared(a.subspan(pos),b.subspan(pos));
}
std::size_t Response::bytes() const noexcept {
    auto total=sizeof(*this);
    if (!charge(total,input.capacity(),id_cost) || !charge(total,output.capacity(),id_cost) ||
        !charge(total,text.capacity()) || !charge(total,finish.capacity())) return max_bytes;
    return total;
}
const Response* Answers::get(const TextIds& key,int limit) noexcept {
    for (auto it=lru_.begin();it!=lru_.end();++it) {
        if (it->limit!=limit || it->input!=key) continue;
        lru_.splice(lru_.begin(),lru_,it);
        return &lru_.front();
    }
    return nullptr;
}
void Answers::store(Response entry) {
    const auto cost=entry.bytes();
    if (cost==max_bytes || cost>budget_ || entry.limit<=0 || entry.input.empty() || entry.output.empty()) return;
    lru_.push_front(std::move(entry));
    const auto& fresh=lru_.front();
    for (auto it=std::next(lru_.begin());it!=lru_.end();++it) {
        if (it->limit==fresh.limit && it->input==fresh.input) {
            used_-=it->bytes();
            lru_.erase(it);
            break;
        }
    }
    while (lru_.size()>128 || used_>budget_-cost) {
        used_-=lru_.back().bytes();
        lru_.pop_back();
    }
    used_+=cost;
}
void Answers::clear() noexcept {lru_.clear(); used_=0;}
std::size_t Raw::bytes() const noexcept {
    auto total=sizeof(*this);
    if (!charge(total,ids.capacity(),id_cost) || !charge(total,state.capacity())) return max_bytes;
    return total;
}
std::uint64_t Snapshots::stamp() noexcept {
    if (clock_==std::numeric_limits<std::uint64_t>::max()) {
        clock_=0;
        for (auto& item:chain_) item.stamp=++clock_;
    }
    return ++clock_;
}
void Snapshots::drop(std::size_t index) noexcept {
    used_-=chain_[index].bytes();
    chain_.erase(chain_.begin()+static_cast<std::ptrdiff_t>(index));
}
bool Snapshots::reserve(std::size_t n,std::size_t bytes) const noexcept {
    if (!enabled() || slots_>64 || !n || n>max_tokens || !bytes) return false;
    if (!chain_.empty() && n<=chain_.back().ids.size()) return false;
    auto total=sizeof(Raw);
    if (!charge(total,n,id_cost) || !charge(total,bytes) || total>budget_) return false;
    return chain_.empty() || slots_==1 || chain_.front().bytes()<=budget_-total;
}
bool Snapshots::commit(Raw value) {
    if (!reserve(value.ids.size(),value.state.size())) return false;
    const auto cost=value.bytes();
    if (cost==max_bytes || cost>budget_ || (!chain_.empty() && (!proper(chain_.back().ids,value.ids) ||
        (slots_>1 && chain_.front().bytes()>budget_-cost)))) return false;
    if (chain_.capacity()<slots_) chain_.reserve(slots_);
    while (chain_.size()>=slots_ || used_>budget_-cost) drop(slots_>1?1U:0U);
    value.stamp=stamp();
    chain_.push_back(std::move(value)); used_+=cost;
    return true;
}
void Snapshots::filter(const TextIds& prompt) noexcept {
    while (!chain_.empty() && !proper(chain_.back().ids,prompt)) drop(chain_.size()-1);
}
const Raw* Snapshots::best() noexcept {
    if (chain_.empty()) return nullptr;
    chain_.back().stamp=stamp();
    return &chain_.back();
}
void Snapshots::clear() noexcept { std::vector<Raw>{}.swap(chain_); used_=0; clock_=0; }
std::uint64_t Snapshots::full_bytes() const noexcept {
    std::uint64_t n=0;
    for (const auto& cut:chain_) n+=cut.state.size();
    return n;
}
std::optional<Projection> compare_prefix(BytesView source,std::size_t n,std::uint32_t count,
                                         BytesView expected) noexcept {
    return walk(source,n,count,expected.size(),Compare{expected});
}
std::optional<Projection> copy_prefix(BytesView source,std::size_t n,std::uint32_t count,
                                      std::span<std::uint8_t> output) noexcept {
    return walk(source,n,count,output.size(),Copy{output});
}
} // namespace nexus::next::v1::history
