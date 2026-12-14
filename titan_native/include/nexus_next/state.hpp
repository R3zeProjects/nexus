#pragma once
#include "history.hpp"
#include <new>
#include <stdexcept>

namespace nexus::next::v1::history {
class StateV1 {
protected:
    StateV1()=default;
public:
    static constexpr int version=1;
    virtual ~StateV1()=default;
    StateV1(const StateV1&)=delete;
    StateV1& operator=(const StateV1&)=delete;
    StateV1(StateV1&&)=delete;
    StateV1& operator=(StateV1&&)=delete;
    [[nodiscard]] virtual std::size_t length() const=0;
    [[nodiscard]] virtual std::size_t room() const=0;
    virtual std::size_t save(std::span<std::uint8_t>)=0;
    virtual std::size_t restore(BytesView)=0;
    [[nodiscard]] virtual std::int64_t first() const=0;
    [[nodiscard]] virtual std::int64_t last() const=0;
    virtual bool remove_after(std::size_t retained)=0;
    virtual void synchronize_and_clear() noexcept=0;
};
struct Keep {
    std::size_t answers{},states{},slots{};
    bool delta{};
};
struct Reuse {
    bool enabled{},trim{},restore_only{};
};
struct CaptureCounters {
    std::uint64_t captured{},skipped{},fallback{};
};
struct Audit {
    std::size_t verified{},scratch{};
    std::uint64_t bytes{};
};
struct Cadence {
    std::size_t stride{};
    bool on{},decode{};
    [[nodiscard]] bool crossed(std::size_t from,std::size_t to,std::size_t prompt) const noexcept;
    [[nodiscard]] bool step(std::size_t position) const noexcept;
};
[[nodiscard]] constexpr bool trim_safe(bool recurrent,bool hybrid,std::size_t swa) noexcept {
    return !recurrent && !hybrid && !swa;
}
[[nodiscard]] std::size_t reserve_size(std::size_t required,std::size_t available) noexcept;
void bump(std::uint64_t& value) noexcept;

template<PrefixV1 Prefix,HashV1 Digest>
class Controller final {
    struct Stores {
        Answers answers;
        Snapshots raw;
        Archive<Prefix,Digest> delta;
    } store_;
    struct Live {TextIds active;std::string space;} live_;
    CaptureCounters totals_;
    bool delta_;

    [[nodiscard]] bool save_cut(StateV1& state,Image& buffer) {
        const auto& ids=live_.active;
        auto& archive=store_.delta;
        if (!enabled() || ids.empty() || ids.size()>max_tokens ||
            (delta_ && archive.already_recorded(ids))) return false;
        const auto n=state.length(),room=state.room();
        if (!n || n>room || ids.size()>(room-n)/sizeof(Id)) return false;
        if (!delta_) {
            if (!store_.raw.reserve(ids.size(),n)) return false;
            Raw mark{ids,Image(n),0};
            if (mark.state.capacity()>room || mark.ids.capacity()>(room-mark.state.capacity())/sizeof(Id))
                return false;
            return state.save(mark.state)==n && store_.raw.commit(std::move(mark));
        }
        if (!archive.fits(ids.size(),n)) return false;
        const auto remaining=room-ids.size()*sizeof(Id);
        if (buffer.capacity()<n || buffer.capacity()-n>n/8 ||
            !archive.fits(ids.size(),buffer.capacity())) {
            Image{}.swap(buffer);
            const auto grown=reserve_size(n,remaining);
            buffer.reserve(archive.fits(ids.size(),grown)?grown:n);
        }
        if (buffer.capacity()>remaining || !archive.fits(ids.size(),buffer.capacity())) return false;
        buffer.resize(n);
        if (state.save(buffer)!=n) return false;
        return archive.append(ids,std::move(buffer),room-buffer.capacity());
    }
    void discard_cuts() noexcept {store_.raw.clear();store_.delta.clear();}
public:
    static constexpr int version=1;
    explicit Controller(Keep cfg):store_{Answers(cfg.answers),Snapshots(cfg.states,cfg.slots),
                                          Archive<Prefix,Digest>(cfg.states,cfg.slots)},delta_(cfg.delta) {}
    ~Controller()=default;
    Controller(const Controller&)=delete;
    Controller& operator=(const Controller&)=delete;
    Controller(Controller&&)=delete;
    Controller& operator=(Controller&&)=delete;
    [[nodiscard]] bool delta() const noexcept {return delta_;}
    [[nodiscard]] bool enabled() const noexcept {return store_.raw.enabled();}
    [[nodiscard]] const CaptureCounters& counts() const noexcept {return totals_;}
    [[nodiscard]] std::size_t size() const noexcept {return delta_?store_.delta.size():store_.raw.size();}
    [[nodiscard]] std::size_t bytes() const noexcept {return delta_?store_.delta.bytes():store_.raw.bytes();}
    [[nodiscard]] std::uint64_t full_bytes() const noexcept {
        return delta_?store_.delta.full_bytes():store_.raw.full_bytes();
    }
    [[nodiscard]] const Archive<Prefix,Digest>& archive() const noexcept {return store_.delta;}
    [[nodiscard]] Answers& answers() noexcept {return store_.answers;}
    // Writable access is private to the synchronous host that submitted the same tokens to seq 0.
    [[nodiscard]] TextIds& active() noexcept {return live_.active;}
    void clear_active(StateV1& state) noexcept {
        live_.active.clear();
        state.synchronize_and_clear();
    }
    void reset(StateV1& state) noexcept {
        clear_active(state);
        discard_cuts(); store_.answers.clear();
    }
    [[nodiscard]] bool enter(StateV1& state,std::string name,bool reset_requested) {
        if (name.size()>256) throw std::invalid_argument("namespace_too_long");
        const auto changed=name!=live_.space;
        if (changed || reset_requested) {
            reset(state);
            live_.space.swap(name);
        }
        return changed;
    }
    [[nodiscard]] bool can_cache(bool reuse,bool cache) const noexcept {
        return reuse && cache && store_.answers.enabled();
    }
    void finish(bool reuse) noexcept {
        if (!reuse) { live_.active.clear(); discard_cuts(); }
    }
    [[nodiscard]] bool capture(StateV1& state,Image& buffer) {
        try {
            if (save_cut(state,buffer)) {
                bump(totals_.captured);
                return true;
            }
        } catch (const std::bad_alloc&) {
            discard_cuts();
            Image{}.swap(buffer);
        }
        bump(totals_.skipped);
        return false;
    }
    [[nodiscard]] const char* resume(StateV1& state,const TextIds& prompt,Reuse flags) {
        if (!flags.enabled || prompt.empty()) {clear_active(state);return "cold";}
        store_.raw.filter(prompt);
        if (flags.trim && !flags.restore_only && !live_.active.empty()) {
            const auto n=Prefix::shared(live_.active,IdsView{prompt}.first(prompt.size()-1));
            if (n && n<=max_tokens && state.first()==0 && state.remove_after(n) &&
                state.last()==static_cast<std::int64_t>(n-1)) {
                live_.active.resize(n);
                return "kv_prefix";
            }
        }
        clear_active(state);
        try {
            Image scratch;
            const Image* bytes=nullptr;
            std::size_t count=0;
            if (delta_) {
                const auto i=store_.delta.find(prompt);
                if (!i) return "cold";
                count=store_.delta.count(i);
                bytes=store_.delta.read(i,scratch,state.room());
            } else {
                const auto* mark=store_.raw.best();
                if (!mark) return "cold";
                count=mark->ids.size();
                bytes=&mark->state;
            }
            if (bytes && !bytes->empty() && count && count<prompt.size() && count<=max_tokens &&
                state.restore(*bytes)==bytes->size() && state.last()==static_cast<std::int64_t>(count-1)) {
                live_.active.assign(prompt.begin(),prompt.begin()+static_cast<std::ptrdiff_t>(count));
                return "checkpoint";
            }
        } catch (const std::bad_alloc&) {
            // Cache state is dispensable. Only a complete mount can publish a prefix.
        }
        if (delta_) bump(totals_.fallback);
        clear_active(state); discard_cuts();
        return "cold";
    }
    template<class Control>
    [[nodiscard]] Audit audit(std::size_t room,Control&& check) const {
        if (!delta_) throw std::invalid_argument("delta_required");
        const auto& archive=store_.delta;
        const auto required=archive.largest_restore();
        if (required>room) throw std::runtime_error("snapshot_audit_memory");
        Image scratch;
        scratch.reserve(required);
        if (scratch.capacity()>required) throw std::runtime_error("snapshot_audit_memory");
        Audit result{0,scratch.capacity(),0};
        for (std::size_t i=1;i<=archive.size();++i) {
            check();
            const auto* view=archive.read(i,scratch,room);
            if (!view || view->size()>std::numeric_limits<std::uint64_t>::max()-result.bytes)
                throw std::runtime_error("snapshot_audit_failed");
            result.bytes+=view->size();
            ++result.verified;
        }
        return result;
    }
};
} // namespace nexus::next::v1::history
