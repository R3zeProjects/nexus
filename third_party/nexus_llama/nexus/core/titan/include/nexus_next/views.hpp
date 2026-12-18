#pragma once
#include "nexus_next/budget.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <iterator>
#include <limits>
#include <list>
#include <span>
#include <stdexcept>
#include <utility>

namespace nexus::next::v1 {
constexpr std::size_t max_experts=4096, max_views=32768, sketch_cells=65536;
enum class ViewError : std::uint8_t { none, unavailable, layout, range, router, alias, too_small,
                                      map, unmap, allocation, dense_layout };
template<class T> using ViewResult=std::expected<T,ViewError>;
[[nodiscard]] const char* view_reason(ViewError) noexcept;

struct ViewConfig final {
    Bytes file{},capacity{},page{},granularity{};
    bool retain{};
};
struct ViewMatrix final {
    Bytes offset{},row{},stride{};
    Count rows{},slices{};
};
struct IdShape final {
    Count cols{},rows{};
    Bytes along{},down{};
};
struct IdGrid final {
    IdShape shape{};
    std::span<const std::byte> data{};
};
struct Segment final {
    Count start{},length{},charge{},lead{};
    constexpr bool operator==(const Segment&) const noexcept=default;
};
struct ViewPlan final {
    Count length{},required{};
    std::array<std::uint16_t,max_experts> ids{};
    std::size_t used{};
};

[[nodiscard]] bool valid_window(ViewConfig) noexcept;
[[nodiscard]] ViewResult<Segment> aligned_view(ViewConfig,Count key,Count length) noexcept;
[[nodiscard]] ViewResult<std::size_t> id_extent(IdShape) noexcept;
[[nodiscard]] ViewResult<ViewPlan> plan_views(ViewConfig,ViewMatrix,IdGrid,bool dense) noexcept;

struct FileViewSource final {
    static constexpr int version=1;
    std::intptr_t handle=-1;
    [[nodiscard]] static ViewConfig config(Bytes file,Bytes cap,bool retain) noexcept;
    [[nodiscard]] bool ready() const noexcept;
    [[nodiscard]] const std::uint8_t* map(Segment) noexcept;
    [[nodiscard]] bool unmap(const std::uint8_t*,Segment) noexcept;
};
template<class T> concept ViewSourceV1=requires(T& src,const std::uint8_t* p,Segment s) {
    requires T::version==1;
    { src.ready() } noexcept -> std::same_as<bool>;
    { src.map(s) } noexcept -> std::same_as<const std::uint8_t*>;
    { src.unmap(p,s) } noexcept -> std::same_as<bool>;
};
static_assert(ViewSourceV1<FileViewSource>);

namespace view_detail {
inline void increase(Count& target,Count amount=1) noexcept {
    constexpr auto top=std::numeric_limits<Count>::max();
    target=amount>top-target ? top : target+amount;
}
struct Timer final {
    Count& total;
    std::chrono::steady_clock::time_point start=std::chrono::steady_clock::now();
    ~Timer() {
        const auto dt=std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now()-start).count();
        if (dt>0) increase(total,static_cast<Count>(dt));
    }
};
struct Entry final {
    Count key{},bytes{},epoch{};
    Segment area{};
    const std::uint8_t* base{};
};
using Order=std::list<Entry>;
using Link=Order::iterator;
struct Anchor final { Count key{},length{},charge{}; };
class Scores final {
    std::array<std::uint8_t,sketch_cells> cells_{};
    std::uint16_t ticks_{};
    [[nodiscard]] static std::size_t hash(Count key) noexcept {
        return static_cast<std::size_t>(((key>>5U)*UINT64_C(11400714819323198485))>>48U);
    }
public:
    [[nodiscard]] std::uint8_t value(Count key) const noexcept { return cells_[hash(key)]; }
    void touch(Count key) noexcept {
        if (++ticks_==32768) {
            for (auto& x:cells_) x=static_cast<std::uint8_t>(x>>1U);
            ticks_=0;
        }
        auto& cell=cells_[hash(key)];
        if (cell<255) ++cell;
    }
};
} // namespace view_detail
template<class T> concept ViewIndexV1=requires(typename T::Table& table,Count key,view_detail::Link pos) {
    requires T::version==1;
    { table.find(key) } -> std::same_as<typename T::Table::iterator>;
    { table.end() } -> std::same_as<typename T::Table::iterator>;
    { table.emplace(key,pos).second } -> std::convertible_to<bool>;
    { T::remove(table,key) } noexcept -> std::same_as<void>;
};

/// Накопительная телеметрия. live — сумма округлённых отображений, не RSS.
struct ViewReport final {
    Count calls{},selected{},hits{},evicted{},opened{},failures{};
    Count live{},peak{},required_peak{},rejected{},anchor_hits{},anchor_fallbacks{};
    Count requested_bytes{},hit_bytes{},opened_bytes{},evicted_bytes{};
    Count opened_charged{},hit_charged{},evicted_charged{},open_ns{},rescued{};
    Count anchor_bytes{},anchor_charge{},views{};
    constexpr bool operator==(const ViewReport&) const noexcept=default;
};
template<ViewSourceV1 Source,ViewIndexV1 Index>
class FileWindow final {
    using Error=ViewError;
    using Link=view_detail::Link;
    using Pointer=const std::uint8_t*;
    using Table=typename Index::Table;
    using Reply=ViewResult<Pointer const*>;
    ViewConfig config_;
    Source source_;
    view_detail::Order ages_;
    Table index_;
    view_detail::Scores scores_;
    view_detail::Anchor anchor_{};
    ViewReport report_{};
    Count epoch_{};
    std::array<Pointer,max_experts> rows_{};
    ViewError error_=ViewError::none;

    [[nodiscard]] Reply reject(Error e) noexcept {
        error_=e;
        view_detail::increase(report_.failures);
        return std::unexpected(e);
    }
    void begin() noexcept {
        view_detail::increase(report_.calls);
        error_=Error::none;
        if (++epoch_==0) {
            for (auto& entry:ages_) entry.epoch=0;
            epoch_=1;
        }
    }
    void pin(Link it) noexcept {
        it->epoch=epoch_;
        ages_.splice(ages_.begin(),ages_,it);
    }
    void protect(Count key,Count required) {
        if (!anchor_.charge || anchor_.key==key) return;
        auto found=index_.find(anchor_.key);
        if (found==index_.end() || found->second->bytes!=anchor_.length ||
            required>config_.capacity.count()-anchor_.charge) {
            anchor_={};
            view_detail::increase(report_.anchor_fallbacks);
            return;
        }
        pin(found->second);
    }
    [[nodiscard]] Link victim() noexcept {
        if (ages_.empty() || ages_.back().epoch==epoch_) return ages_.end();
        if (config_.retain) return std::find_if(ages_.begin(),ages_.end(),
                                    [this](const auto& entry){return entry.epoch!=epoch_;});
        auto chosen=std::prev(ages_.end());
        auto cursor=chosen;
        for (int n=1;n<32 && cursor!=ages_.begin() && scores_.value(chosen->key)>1;++n) {
            --cursor;
            if (cursor->epoch==epoch_) break;
            if (scores_.value(cursor->key)<scores_.value(chosen->key)) chosen=cursor;
        }
        return chosen;
    }
    [[nodiscard]] ViewResult<void> evict() {
        using view_detail::increase;
        auto target=victim();
        if (target==ages_.end()) return std::unexpected(Error::too_small);
        if (!source_.unmap(target->base,target->area)) return std::unexpected(Error::unmap);
        if (target!=std::prev(ages_.end())) increase(report_.rescued);
        if (anchor_.charge && anchor_.key==target->key) anchor_={};
        report_.live-=target->area.charge;
        increase(report_.evicted);
        increase(report_.evicted_bytes,target->bytes);
        increase(report_.evicted_charged,target->area.charge);
        Index::remove(index_,target->key);
        ages_.erase(target);
        return {};
    }
    [[nodiscard]] ViewResult<Pointer> open(Count key,Count length) {
        using view_detail::increase;
        view_detail::Timer elapsed{report_.open_ns};
        auto area=aligned_view(config_,key,length);
        if (!area) return std::unexpected(area.error());
        const auto cap=config_.capacity.count();
        if (area->charge>cap) return std::unexpected(Error::too_small);
        while (report_.live>cap-area->charge || ages_.size()>=max_views) {
            auto ok=evict();
            if (!ok) return std::unexpected(ok.error());
        }
        ages_.push_front({key,length,epoch_,*area,nullptr});
        try {
            if (!index_.emplace(key,ages_.begin()).second) {
                ages_.pop_front();
                return std::unexpected(Error::alias);
            }
        } catch (...) {
            ages_.pop_front();
            throw;
        }
        auto& entry=ages_.front();
        entry.base=source_.map(*area);
        if (!entry.base) {
            Index::remove(index_,key); ages_.pop_front();
            return std::unexpected(Error::map);
        }
        report_.live+=area->charge;
        report_.peak=std::max(report_.peak,report_.live);
        increase(report_.opened);
        increase(report_.opened_bytes,length);
        increase(report_.opened_charged,area->charge);
        return entry.base+area->lead;
    }
    [[nodiscard]] Reply apply(ViewMatrix w,ViewPlan& p,bool dense) {
        using view_detail::increase;
        const auto key=[&](std::uint16_t id) { return w.offset.count()+id*w.stride.count(); };
        report_.required_peak=std::max(report_.required_peak,p.required);
        if (p.required>config_.capacity.count()) {
            increase(report_.rejected);
            return reject(Error::too_small);
        }
        for (std::size_t i=0;i<p.used;++i) {
            auto hit=index_.find(key(p.ids[i]));
            if (hit!=index_.end() && hit->second->bytes!=p.length) return reject(Error::alias);
        }
        if (dense && config_.retain) protect(w.offset.count(),p.required);
        std::fill_n(rows_.begin(),static_cast<std::size_t>(w.slices),nullptr);
        std::size_t missing=0;
        for (std::size_t i=0;i<p.used;++i) {
            const auto id=p.ids[i];
            const auto k=key(id);
            increase(report_.selected); increase(report_.requested_bytes,p.length);
            scores_.touch(k);
            auto it=index_.find(k);
            if (it==index_.end()) { p.ids[missing++]=id; continue; }
            auto entry=it->second;
            pin(entry);
            rows_[id]=entry->base+entry->area.lead;
            increase(report_.hits); increase(report_.hit_bytes,p.length);
            increase(report_.hit_charged,entry->area.charge);
            if (dense && anchor_.charge && k==anchor_.key) increase(report_.anchor_hits);
        }
        for (std::size_t i=0;i<missing;++i) {
            const auto id=p.ids[i];
            auto result=open(key(id),p.length);
            if (!result) return reject(result.error());
            rows_[id]=*result;
        }
        if (dense && config_.retain && p.required>config_.capacity.count()/2)
            anchor_={w.offset.count(),p.length,p.required};
        return rows_.data();
    }
    [[nodiscard]] Reply lookup(ViewMatrix w,IdGrid ids,bool dense) noexcept {
        begin();
        auto plan=plan_views(config_,w,ids,dense);
        if (!plan) return reject(plan.error());
        try { return apply(w,*plan,dense); }
        catch (...) { return reject(Error::allocation); }
    }
public:
    FileWindow(ViewConfig cfg,Source source) : config_(cfg),source_(std::move(source)) {
        if (!valid_window(cfg) || !source_.ready()) throw std::runtime_error(view_reason(Error::unavailable));
    }
    ~FileWindow() {
        for (const auto& item:ages_) if (item.base) static_cast<void>(source_.unmap(item.base,item.area));
    }
    FileWindow(const FileWindow&)=delete;
    FileWindow& operator=(const FileWindow&)=delete;
    FileWindow(FileWindow&&)=delete;
    FileWindow& operator=(FileWindow&&)=delete;

    /// Строки заимствованы до следующего барьера. Вызов только из управляющей нити.
    [[nodiscard]] Reply routed(ViewMatrix w,IdGrid selection) noexcept { return lookup(w,selection,false); }
    [[nodiscard]] ViewResult<Pointer> dense(ViewMatrix w) noexcept {
        auto result=lookup(w,{},true);
        if (!result) return std::unexpected(result.error());
        return (*result)[0];
    }
    void reject_input(ViewError why,bool started=true) noexcept {
        if (started) begin();
        static_cast<void>(reject(why));
    }
    [[nodiscard]] ViewReport report() const noexcept {
        auto value=report_;
        value.anchor_bytes=anchor_.length;
        value.anchor_charge=anchor_.charge;
        value.views=static_cast<Count>(ages_.size());
        return value;
    }
    [[nodiscard]] ViewConfig config() const noexcept { return config_; }
    [[nodiscard]] Error error() const noexcept { return error_; }
    void clear_error() noexcept { error_=Error::none; }
};
} // namespace nexus::next::v1
