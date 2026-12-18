#pragma once
#include "nexus_next/context.hpp"
#include <bit>
#include <cstddef>
#include <cstring>
#include <limits>
#include <type_traits>

namespace nexus::next::v1 {
enum class PageFault : std::uint8_t {
    inactive, size, alignment, overflow, counts, unavailable, exhausted, bad_pointer, publish
};
template<class T> using PageResult=std::expected<T,PageFault>;
enum class PageKind : std::uint8_t { ordinary, mapped };
struct PageRequest final {
    Bytes extent{};
    std::size_t alignment{};
    PagePolicy policy{};
};
/// Описание, не владелец. Доступно приёмнику до фиксации нового дескриптора.
struct PageBlock final {
    void* data{};
    std::size_t size{},alignment{};
    PageKind kind{};
};
template<class T> concept PageMemoryV1=requires(std::size_t len,std::size_t alignment,PageBlock b) {
    requires T::version==1;
    { T::map(len) } noexcept -> std::same_as<void*>;
    { T::ordinary(len,alignment) } noexcept -> std::same_as<void*>;
    { T::release(b) } noexcept -> std::same_as<void>;
    { T::small(b) } noexcept -> std::same_as<bool>;
    { T::discard(b) } noexcept -> std::same_as<bool>;
};
template<class T> concept PageSinkV1=requires(T& sink,PageBlock block) {
    requires T::version==1;
    requires std::is_object_v<typename T::Handle>;
    { sink.adopt(block) } -> std::same_as<typename T::Handle*>;
};
struct SystemPages final {
    static constexpr int version=1;
    [[nodiscard]] static void* map(std::size_t size) noexcept;
    [[nodiscard]] static void* ordinary(std::size_t size,std::size_t alignment) noexcept;
    static void release(PageBlock) noexcept;
    [[nodiscard]] static bool small(PageBlock) noexcept;
    [[nodiscard]] static bool discard(PageBlock) noexcept;
};
static_assert(PageMemoryV1<SystemPages>);

/// Заимствованный счётчик действует только в границах синхронного запроса.
template<class StateType,class Domain>
struct PageSlot final {
    static constexpr int version=1;
    using State=StateType;
    [[nodiscard]] static State* get() noexcept { return active_; }
    static State* exchange(State* next) noexcept { return std::exchange(active_,next); }
private:
    static inline thread_local State* active_=nullptr;
};

namespace page_detail {
constexpr Count address_limit=static_cast<Count>(std::numeric_limits<std::ptrdiff_t>::max());
static_assert(sizeof(std::size_t)<=sizeof(Count));
[[nodiscard]] constexpr bool aligned_size(std::size_t n) noexcept {
    return n>=sizeof(void*) && n<=1048576 && std::has_single_bit(n);
}
[[nodiscard]] inline bool aligned(PageBlock b) noexcept {
    return b.data && reinterpret_cast<std::uintptr_t>(b.data)%b.alignment==0;
}
template<PageMemoryV1 Memory>
class Region final {
    PageBlock block_{};
public:
    explicit Region(PageBlock b={}) noexcept : block_(b) {}
    ~Region() { reset(); }
    Region(const Region&)=delete;
    Region& operator=(const Region&)=delete;
    Region(Region&& from) noexcept : block_(from.detach()) {}
    Region& operator=(Region&& from) noexcept {
        if (this!=&from) { reset(); block_=from.detach(); }
        return *this;
    }
    void reset() noexcept { if (block_.data) Memory::release(detach()); }
    [[nodiscard]] PageBlock get() const noexcept { return block_; }
    [[nodiscard]] PageBlock detach() noexcept { return std::exchange(block_,{}); }
};
} // namespace page_detail

/// Дополнение каждого тензора до следующей границы. total уже выровнено.
template<AddV1 Add>
[[nodiscard]] constexpr PageResult<Bytes> padded_extent(Bytes total,Bytes next,std::size_t alignment) noexcept {
    using namespace page_detail;
    if (!aligned_size(alignment) || total.count()%alignment!=0) return std::unexpected(PageFault::alignment);
    const Count remainder=next.count()%alignment;
    const auto padded=Add::add_count(next.count(),remainder ? alignment-remainder : 0U);
    if (!padded) return std::unexpected(PageFault::overflow);
    const auto combined=Add::add_count(total.count(),*padded);
    if (!combined || *combined>address_limit) return std::unexpected(PageFault::overflow);
    return Bytes{*combined};
}

/// Только собственное отображение допускает отбрасывание страниц. Иначе явное заполнение.
template<PageMemoryV1 Memory>
void clear_pages(PageBlock block,std::uint8_t value) noexcept {
    if (!block.size || !block.data) return;
    if (block.kind==PageKind::mapped && value==0 && Memory::discard(block)) return;
    std::memset(block.data,value,block.size);
}

/// Операция публикации выполняется один раз. До её успешного завершения ресурс защищён Region.
/// Счётчики относятся к успешно переданным буферам, а не к резидентной памяти процесса.
template<AddV1 Add,PageMemoryV1 Memory,PageSinkV1 Sink>
[[nodiscard]] PageResult<typename Sink::Handle*> publish_pages(PageRequest q,PageStats& stats,Sink& target) noexcept {
    using namespace page_detail;
    using E=PageFault;
    const auto bytes=q.extent.count();
    if (!q.policy.active) return std::unexpected(E::inactive);
    if (!aligned_size(q.alignment)) return std::unexpected(E::alignment);
    if (!bytes || bytes>address_limit-(q.alignment-1)) return std::unexpected(E::size);
    const auto [mapped,ordinary,buffers,small]=stats;
    if (bool(mapped.count())!=bool(buffers) || buffers>mapped.count() || small>buffers ||
        (q.policy.demand && ordinary.count())) return std::unexpected(E::counts);
    const auto old=Add::add_count(mapped.count(),ordinary.count());
    if (!old || !Add::add_count(*old,bytes)) return std::unexpected(E::overflow);
    const auto n=static_cast<std::size_t>(bytes);
    Region<Memory> pending;
    if (q.policy.demand || bytes>=q.policy.minimum.count()) {
        pending=Region<Memory>{{Memory::map(n),n,q.alignment,PageKind::mapped}};
        if (!aligned(pending.get())) pending.reset();
    }
    if (!pending.get().data) {
        if (q.policy.demand) return std::unexpected(E::unavailable);
        pending=Region<Memory>{{Memory::ordinary(n,q.alignment),n,q.alignment,PageKind::ordinary}};
        if (!pending.get().data) return std::unexpected(E::exhausted);
        if (!aligned(pending.get())) return std::unexpected(E::bad_pointer);
        clear_pages<Memory>(pending.get(),0);
    }
    PageStats staged=stats;
    const auto block=pending.get();
    // Все слагаемые ограничены проверенной выше общей суммой: small <= buffers <= mapped.
    if (block.kind==PageKind::mapped) {
        staged.mapped=Bytes{mapped.count()+bytes};
        ++staged.buffers;
        if (Memory::small(block)) ++staged.small_pages;
    } else {
        staged.fallback=Bytes{ordinary.count()+bytes};
    }
    try {
        auto* handle=target.adopt(block);
        if (!handle) return std::unexpected(E::publish);
        static_cast<void>(pending.detach());
        stats=staged;
        return handle;
    } catch (...) {
        return std::unexpected(E::publish);
    }
}
} // namespace nexus::next::v1
