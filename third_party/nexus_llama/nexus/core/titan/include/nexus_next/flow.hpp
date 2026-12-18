#pragma once
#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace nexus::next::v1::flow {
inline constexpr std::size_t capacity_limit=4;
inline constexpr int automatic=-1;
inline constexpr std::uint64_t minimum_room=8U<<20U;

struct Range {
    std::size_t first{},total{},batch{},stride{};
};
struct Span {
    std::size_t first{},count{};
    bool last{};
    bool operator==(const Span&) const=default;
};
struct Stats {
    std::size_t slots{},batches{},high_water{},blocked{},live_ids_peak{};
    bool operator==(const Stats&) const=default;
};
struct Meter {
    std::uint64_t pack_ns{},compute_ns{},wall_ns{};
    std::size_t reused_rows{},submitted{};
};
struct Plan {
    std::size_t slots{};
    const char* reason{};
};
struct Remainder {
    static constexpr int version=1;
    [[nodiscard]] static Span next(Range);
};
struct Quotient {
    static constexpr int version=1;
    [[nodiscard]] static Span next(Range);
};
template<class T>
concept SpanV1=requires(Range r) {
    requires T::version==1;
    {T::next(r)} -> std::same_as<Span>;
};

class History final {
    struct Band {
        std::array<bool,3> costly{};
        std::uint8_t cursor{},staged{};
    };
    std::array<Band,3> windows_{};
    static std::size_t index(std::size_t ids,std::size_t batch) noexcept;
public:
    void record(std::size_t ids,std::size_t batch,std::size_t slots,const Meter& sample) noexcept;
    [[nodiscard]] bool ready(std::size_t ids,std::size_t batch) const noexcept;
};

namespace detail {
using Splitter=Span(*)(Range);
[[nodiscard]] Span next(Splitter rule,Range range);
[[nodiscard]] Plan choose(int requested,Range range,std::uint64_t room,const History&,Splitter);

// Synchronous borrowed ports, never retained by the queue after run() returns.
struct Ports {
    virtual ~Ports()=default;
    virtual void prepare(std::size_t,Span)=0;
    virtual void consume(std::size_t,Span)=0;
    virtual void blocked(std::size_t,std::size_t) noexcept=0;
};
[[nodiscard]] Stats run(Range range,std::size_t slots,Splitter rule,Ports& callbacks);
}
struct NoSignal {
    void operator()(std::size_t,std::size_t) const noexcept {}
};

template<SpanV1 Rule>
class Planner final {
    History history_{};
public:
    static constexpr int version=1;
    [[nodiscard]] Plan decide(int requested,Range range,std::uint64_t room) const {
        return detail::choose(requested,range,room,history_,&Rule::next);
    }
    void record(std::size_t ids,std::size_t batch,std::size_t slots,const Meter& sample) noexcept {
        history_.record(ids,batch,slots,sample);
    }
    void completed(int requested,Range range,bool snapshots,const Stats& stats,const Meter& sample) noexcept {
        if (requested!=automatic || snapshots || range.stride || range.first>=range.total || stats.batches<4)
            return;
        record(range.total-range.first,range.batch,stats.slots,sample);
    }
};

// The hook is a no-throw observation under the lock exclusively for deterministic tests.
template<SpanV1 Rule,class Prepare,class Consume,class Signal=NoSignal>
requires std::invocable<Prepare&,std::size_t,Span> &&
         std::invocable<Consume&,std::size_t,Span> &&
         std::is_nothrow_invocable_v<Signal&,std::size_t,std::size_t>
[[nodiscard]] Stats run(Range range,std::size_t slots,Prepare&& prepare,Consume&& consume,Signal&& hook={}) {
    struct Bound final:detail::Ports {
        Prepare& writer;
        Consume& reader;
        Signal& signal;
        Bound(Prepare& p,Consume& c,Signal& s) noexcept:writer(p),reader(c),signal(s) {}
        void prepare(std::size_t i,Span piece) override {std::invoke(writer,i,piece);}
        void consume(std::size_t i,Span piece) override {std::invoke(reader,i,piece);}
        void blocked(std::size_t end,std::size_t begin) noexcept override {std::invoke(signal,end,begin);}
    };
    Bound ports{prepare,consume,hook};
    return detail::run(range,slots,&Rule::next,ports);
}

template<class T>
concept FactoryV1=requires(T& f,typename T::Context* owner,typename T::Handle& handle) {
    requires T::version==1;
    requires std::is_nothrow_default_constructible_v<typename T::Handle>;
    requires std::is_nothrow_move_assignable_v<typename T::Handle>;
    requires std::is_nothrow_destructible_v<typename T::Handle>;
    requires (!std::is_copy_constructible_v<typename T::Handle>);
    {f.open(owner)} -> std::same_as<typename T::Handle>;
    {handle.get()} noexcept -> std::same_as<typename T::Slot*>;
    {handle.reset()} noexcept -> std::same_as<void>;
};

// Owner-thread only for begin/drop. A live lease outlives the producer and consumer.
template<FactoryV1 Factory>
class Arena final {
    using Context=typename Factory::Context;
    using Handle=typename Factory::Handle;
    using Slot=typename Factory::Slot;
    Factory factory_;
    std::array<Handle,capacity_limit> slots_{};
    Context* context_{};
    std::size_t size_{};
    bool busy_{};

    void trim(std::size_t keep) noexcept {
        while (size_>keep) slots_[--size_].reset();
        if (!size_) context_=nullptr;
    }
public:
    explicit Arena(Factory factory={}):factory_(std::move(factory)) {}
    ~Arena()=default;
    Arena(const Arena&)=delete;
    Arena& operator=(const Arena&)=delete;
    Arena(Arena&&)=delete;
    Arena& operator=(Arena&&)=delete;

    class Lease final {
        friend class Arena;
        Arena* owner_;
        std::size_t made_;
        Lease(Arena& owner,std::size_t created) noexcept:owner_(&owner),made_(created) {}
        void release() noexcept {if (owner_) owner_->busy_=false;}
    public:
        ~Lease() {release();}
        Lease(const Lease&)=delete;
        Lease& operator=(const Lease&)=delete;
        Lease(Lease&& other) noexcept:owner_(std::exchange(other.owner_,nullptr)),made_(other.made_) {}
        Lease& operator=(Lease&& other) noexcept {
            if (this!=&other) {
                release();
                owner_=std::exchange(other.owner_,nullptr);
                made_=other.made_;
            }
            return *this;
        }
        [[nodiscard]] std::size_t size() const noexcept {return owner_?owner_->size_:0;}
        [[nodiscard]] std::size_t created() const noexcept {return owner_?made_:0;}
        [[nodiscard]] Slot* get(std::size_t index) const {
            if (index>=size()) throw std::out_of_range("flow_slot_index");
            return owner_->slots_[index].get();
        }
    };
    [[nodiscard]] Lease begin(Context* context,std::size_t count) & {
        if (busy_) throw std::logic_error("flow_arena_busy");
        if (!count || count>capacity_limit) throw std::invalid_argument("flow_arena_size");
        if (!context) throw std::invalid_argument("flow_context");
        const auto keep=context==context_ ? std::min(count,size_) : 0U;
        std::array<Handle,capacity_limit> additions{};
        for (auto i=keep;i<count;++i) {
            additions[i]=factory_.open(context);
            if (!additions[i].get()) throw std::bad_alloc();
        }
        // The commit only performs noexcept moves and releases.
        trim(keep);
        for (auto i=keep;i<count;++i) slots_[i]=std::move(additions[i]);
        context_=context;
        size_=count;
        busy_=true;
        return Lease(*this,count-keep);
    }
    void drop() {
        if (busy_) throw std::logic_error("flow_arena_busy");
        trim(0);
    }
};
}
