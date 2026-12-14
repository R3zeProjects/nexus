#pragma once
#include "text.hpp"
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <list>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace nexus::next::v1::history {
using Image=std::vector<std::uint8_t>;
using BytesView=std::span<const std::uint8_t>;
using IdsView=std::span<const Id>;
inline constexpr auto max_tokens=std::size_t{1}<<20;
inline constexpr auto max_slots=std::size_t{8192};
inline constexpr auto max_bytes=std::numeric_limits<std::size_t>::max();

template<class P> concept PrefixV1=requires(IdsView a,IdsView b) {
    requires P::version==1;
    { P::shared(a,b) } noexcept -> std::same_as<std::size_t>;
};
struct ScalarPrefix {
    static constexpr int version=1;
    [[nodiscard]] static std::size_t shared(IdsView a,IdsView b) noexcept;
};
struct BlockPrefix {
    static constexpr int version=1;
    [[nodiscard]] static std::size_t shared(IdsView a,IdsView b) noexcept;
};
template<class H> concept HashV1=requires(BytesView bytes) {
    requires H::version==1;
    { H::of(bytes) } -> std::same_as<std::uint64_t>;
};
struct Response {
    TextIds input,output;
    std::string text,finish;
    int limit{};
    [[nodiscard]] std::size_t bytes() const noexcept;
};
class Answers final {
    std::list<Response> lru_;
    std::size_t budget_,used_{};
public:
    explicit Answers(std::size_t budget):budget_(budget) {}
    [[nodiscard]] bool enabled() const noexcept {return budget_!=0;}
    [[nodiscard]] const Response* get(const TextIds& key,int limit) noexcept;
    void store(Response entry);
    void clear() noexcept;
    [[nodiscard]] std::size_t bytes() const noexcept { return used_; }
    [[nodiscard]] std::size_t size() const noexcept { return lru_.size(); }
};

struct Raw {
    TextIds ids;
    Image state;
    std::uint64_t stamp{};
    [[nodiscard]] std::size_t bytes() const noexcept;
};
class Snapshots final {
    std::vector<Raw> chain_;
    std::size_t budget_,slots_,used_{};
    std::uint64_t clock_{};
    void drop(std::size_t index) noexcept;
    [[nodiscard]] std::uint64_t stamp() noexcept;
public:
    Snapshots(std::size_t budget,std::size_t slots):budget_(budget),slots_(slots) {}
    // Enabled is also the host's checkpoint switch for delta. Raw commits use <=64 slots.
    [[nodiscard]] bool enabled() const noexcept { return budget_ && slots_; }
    [[nodiscard]] bool reserve(std::size_t count,std::size_t bytes) const noexcept;
    [[nodiscard]] bool commit(Raw value);
    void filter(const TextIds& prompt) noexcept;
    [[nodiscard]] const Raw* best() noexcept;
    void clear() noexcept;
    [[nodiscard]] std::size_t bytes() const noexcept { return used_; }
    [[nodiscard]] std::size_t size() const noexcept { return chain_.size(); }
    [[nodiscard]] std::uint64_t full_bytes() const noexcept;
};

struct Projection { std::size_t consumed{},written{}; };
// Only for local state_seq_get_data streams. No data are mounted by projection.
// Caller supplies a separate output buffer. On failure it must not be published.
[[nodiscard]] std::optional<Projection> compare_prefix(BytesView src,std::size_t n,
                                                     std::uint32_t count,BytesView expected) noexcept;
[[nodiscard]] std::optional<Projection> copy_prefix(BytesView src,std::size_t n,
                                                  std::uint32_t count,std::span<std::uint8_t> target) noexcept;
struct Cut {
    std::uint32_t count{};
    std::size_t bytes{};
    std::uint64_t hash{};
    Image suffix;
};
template<PrefixV1 Prefix,HashV1 Digest>
class Archive final {
    // Match retained-body accounting of v0.7.4, not a binary ABI.
    Image latest_;
    TextIds ids_;
    std::vector<Cut> cuts_;
    std::size_t quota_,limit_,tails_{};
    std::uint64_t full_{};
    std::size_t end_{};
    void evict() noexcept {
        const auto i=cuts_.size()==1 ? 0 : 1;
        const auto& lost=cuts_[static_cast<std::size_t>(i)];
        full_-=lost.bytes; tails_-=lost.suffix.capacity();
        cuts_.erase(cuts_.begin()+i);
    }
    [[nodiscard]] std::size_t index_charge() const noexcept {
        return sizeof(*this)+cuts_.capacity()*sizeof(Cut);
    }
public:
    Archive(std::size_t budget,std::size_t slots):quota_(budget),limit_(slots) {}
    static constexpr int version=1;
    void clear() noexcept {
        Image{}.swap(latest_); TextIds{}.swap(ids_); std::vector<Cut>{}.swap(cuts_);
        end_=tails_=0; full_=0;
    }
    [[nodiscard]] std::size_t size() const noexcept { return cuts_.size(); }
    [[nodiscard]] std::size_t bytes() const noexcept {
        if (cuts_.empty()) return 0;
        return index_charge()+latest_.capacity()+ids_.capacity()*sizeof(Id)+tails_;
    }
    [[nodiscard]] std::uint64_t full_bytes() const noexcept {return full_;}
    [[nodiscard]] std::size_t latest_bytes() const noexcept {return latest_.size();}
    [[nodiscard]] std::size_t tail_bytes() const noexcept {return tails_;}
    [[nodiscard]] std::size_t metadata_bytes() const noexcept {
        if (limit_>(max_bytes-sizeof(*this))/sizeof(Cut)) return max_bytes;
        return sizeof(*this)+sizeof(Cut)*limit_;
    }
    [[nodiscard]] std::size_t largest_restore() const noexcept {
        std::size_t n=0;
        for (std::size_t i=1;i<cuts_.size();++i) n=std::max(n,cuts_[i-1].bytes);
        return n;
    }
    [[nodiscard]] std::size_t marginal_bytes() const noexcept {
        if (cuts_.size()<2) return 0;
        const auto& prev=cuts_[cuts_.size()-2];
        if (prev.suffix.size()>prev.bytes || prev.bytes-prev.suffix.size()>latest_.size()) return 0;
        return sizeof(Cut)+sizeof(Id)*(ids_.size()-prev.count)+
               (latest_.size()-(prev.bytes-prev.suffix.size()));
    }
    [[nodiscard]] bool fits(std::size_t n,std::size_t bytes) const noexcept {
        if (!n || !bytes || !limit_ || n>max_tokens || limit_>max_slots || bytes>quota_) return false;
        const auto remaining=quota_-bytes;
        return metadata_bytes()<=remaining && n<=(remaining-metadata_bytes())/sizeof(Id);
    }
    [[nodiscard]] bool already_recorded(const TextIds& key) const noexcept {
        return key.size()<=ids_.size() && Prefix::shared(key,ids_)==key.size();
    }
    // A successful exchange recycles the old head in incoming. Otherwise the caller
    // retains its input. The supplied room already excludes the incoming allocation.
    [[nodiscard]] bool append(const TextIds& key,Image&& incoming,std::size_t room) {
        if (incoming.empty() || !fits(key.size(),incoming.capacity()) || already_recorded(key)) return false;
        const auto index=cuts_.capacity() ? 0 : sizeof(Cut)*limit_;
        if (index>room || key.size()>(room-index)/sizeof(Id)) return false;
        if (incoming.size()>std::numeric_limits<std::uint64_t>::max()-full_) return false;
        const auto checksum=Digest::of(incoming);
        auto link=std::optional<Projection>{};
        if (limit_>1 && !cuts_.empty() && key.size()>ids_.size() && Prefix::shared(ids_,key)==ids_.size()) {
            link=compare_prefix(incoming,key.size(),static_cast<std::uint32_t>(ids_.size()),latest_);
        }
        TextIds fresh(key);
        if (fresh.capacity()>(room-index)/sizeof(Id)) return false;
        const auto tokens=sizeof(Id)*fresh.capacity();
        if (!cuts_.capacity()) cuts_.reserve(limit_);
        if (index_charge()>quota_-incoming.capacity() || tokens>quota_-incoming.capacity()-index_charge())
            return false;
        const auto spare=quota_-incoming.capacity()-index_charge()-tokens;
        const auto temporary=room-index-tokens;
        Image tail;
        if (link) {
            const auto need=latest_.size()-link->written;
            if (need>temporary || need>spare) link.reset();
            else if (need) {
                const auto part=BytesView{latest_}.last(need);
                tail=Image(part.begin(),part.end());
                if (tail.capacity()>spare || tail.capacity()>temporary || tail.capacity()>latest_.capacity())
                    link.reset();
            }
        }
        // No allocations or provider calls in this commit zone.
        if (!link) {
            cuts_.clear();
            full_=0; tails_=0;
        } else {
            // Previous latest has no suffix yet. Both head and old tails were charged.
            cuts_.back().suffix=std::move(tail);
            tails_+=cuts_.back().suffix.capacity();
            while (!cuts_.empty() && (cuts_.size()>=limit_ || tails_>spare)) evict();
        }
        latest_.swap(incoming);
        ids_.swap(fresh);
        end_=link ? link->consumed : 0;
        cuts_.push_back({static_cast<std::uint32_t>(ids_.size()),latest_.size(),checksum,{}});
        full_+=latest_.size();
        return true;
    }
    [[nodiscard]] std::size_t find(const TextIds& prompt) const noexcept {
        if (prompt.size()<2) return 0;
        const auto n=Prefix::shared(ids_,IdsView{prompt}.first(prompt.size()-1));
        const auto pos=std::upper_bound(cuts_.begin(),cuts_.end(),n,[](auto x,const Cut& c){return x<c.count;});
        return static_cast<std::size_t>(pos-cuts_.begin());
    }
    [[nodiscard]] std::uint32_t count(std::size_t i) const noexcept {
        return i && i<=size() ? cuts_[i-1].count : 0;
    }
    [[nodiscard]] const Image* read(std::size_t i,Image& scratch,std::size_t room) const {
        if (!i || i>size()) return nullptr;
        const auto& slice=cuts_[i-1];
        if (i==size()) return Digest::of(latest_)==slice.hash ? &latest_ : nullptr;
        if (!end_ || !slice.bytes || slice.bytes>quota_ || slice.bytes>room) return nullptr;
        if (scratch.capacity()<slice.bytes) {
            Image{}.swap(scratch);
            scratch.reserve(slice.bytes);
        }
        scratch.resize(slice.bytes);
        const auto shape=copy_prefix(latest_,ids_.size(),slice.count,scratch);
        if (!shape || shape->consumed!=end_ || slice.suffix.size()!=scratch.size()-shape->written) return nullptr;
        const auto last=std::span<std::uint8_t>{scratch}.last(slice.suffix.size());
        std::copy(slice.suffix.begin(),slice.suffix.end(),last.begin());
        return Digest::of(scratch)==slice.hash ? &scratch : nullptr;
    }
};
} // namespace nexus::next::v1::history
