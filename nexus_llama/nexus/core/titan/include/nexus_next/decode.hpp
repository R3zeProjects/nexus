#pragma once
#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace nexus::next::v1::decode {
using Id=std::int32_t;
using Sequence=std::vector<Id>;
using Ids=std::span<const Id>;
using Scores=std::span<const float>;

enum class Source { raw,stock,graph };
struct Geometry {
    std::size_t context{},batch{},micro{},limit{},vocabulary{};
};
struct Speculation {
    std::size_t window{},minimum{4},depth{};
    bool trimmable{},snapshots{};
};
struct Program {
    Geometry geometry;
    Speculation draft;
    Source source{};
    [[nodiscard]] bool admit(std::size_t prompt) const;
};
struct Candidate {
    std::array<Id,32> ids{};
    std::size_t count{1},match{};
};
struct Attempts {
    std::uint64_t batches{},proposed{},accepted{},discarded{};
    std::size_t cooldown{};
private:
    std::size_t misses_{};
public:
    void record(std::size_t guesses,std::size_t kept);
};
struct Report {
    Attempts draft;
    std::uint64_t replayed{},forward_calls{},rows{};
    bool enabled{},stopped{};
};

// Each candidate is local to one step. The leading ID is always confirmed.
struct Recent {
    static constexpr int version=1;
    [[nodiscard]] static Id pick(Scores);
    [[nodiscard]] static Candidate propose(Ids,Id,std::size_t extra,std::size_t minimum) noexcept;
};
struct Longest {
    static constexpr int version=1;
    [[nodiscard]] static Id pick(Scores);
    [[nodiscard]] static Candidate propose(Ids,Id,std::size_t extra,std::size_t minimum) noexcept;
};
template<class P>
concept PickingV1=requires(Ids prefix,Id token,Scores scores,std::size_t n) {
    requires P::version==1;
    { P::pick(scores) } -> std::same_as<Id>;
    { P::propose(prefix,token,n,n) } noexcept -> std::same_as<Candidate>;
};

// Borrowed for the duration of a request. No span can cross a callback boundary.
// The port owns the device handles. On failure the host must invalidate the session.
class PortV1 {
protected:
    PortV1()=default;
public:
    static constexpr int version=1;
    virtual ~PortV1()=default;
    PortV1(const PortV1&)=delete;
    PortV1& operator=(const PortV1&)=delete;
    PortV1(PortV1&&)=delete;
    PortV1& operator=(PortV1&&)=delete;

    virtual void start()=0;
    virtual void trace()=0;
    virtual void poll()=0;
    [[nodiscard]] virtual Scores logits(int row)=0;
    [[nodiscard]] virtual Id stock(int row)=0;
    [[nodiscard]] virtual Id sampled(int row)=0;
    [[nodiscard]] virtual bool terminal(Id)=0;
    virtual void send(Id)=0;
    // Append exactly ids to the active sequence, or throw.
    virtual void advance(Ids ids,bool replay)=0;
    virtual void checkpoint()=0;
    // Synchronize and trim device memory only. -1 signals failure.
    [[nodiscard]] virtual std::int64_t trim(std::size_t kept)=0;
    // Clear device memory and active IDs before rebuilding confirmed state.
    virtual void clear()=0;
};

namespace detail {
void submit(PortV1& io,Sequence& active,Ids block,bool replay);
void rewind(PortV1& io,Sequence& active,std::size_t valid,std::size_t batch,Report& report);
void validate_id(Id token,std::size_t vocabulary);
}

// No ownership, persistent prompt cache or hidden randomness in this layer.
template<PickingV1 Policy>
class DecoderV1 final {
    [[nodiscard]] static Id choose(const Program& plan,PortV1& io,int row) {
        io.poll();
        Id token=-1;
        switch(plan.source) {
        case Source::raw: {
            const auto view=io.logits(row);
            if (view.size()!=plan.geometry.vocabulary) throw std::invalid_argument("missing_logits");
            token=Policy::pick(view);
            break;
        }
        case Source::stock: token=io.stock(row);break;
        case Source::graph: token=io.sampled(row);break;
        }
        detail::validate_id(token,plan.geometry.vocabulary);
        io.poll();
        return token;
    }

    struct Step {
        Id token;
        std::size_t sent;
    };
    [[nodiscard]] static Candidate forecast(const Program& plan,PortV1& io,Ids active,
                                            Step step,Report& report) {
        Candidate packet;
        packet.ids[0]=step.token;
        if (report.draft.cooldown!=0) {
            --report.draft.cooldown;
        } else if (report.enabled) {
            const auto remaining=plan.geometry.limit-step.sent;
            const auto max_extra=std::min(plan.draft.window,remaining-1);
            packet=Policy::propose(active,step.token,max_extra,plan.draft.minimum);
            if (!packet.count || packet.count>max_extra+1 || packet.ids[0]!=step.token)
                throw std::runtime_error("invalid_draft");
            for (std::size_t i=1;i<packet.count;++i) {
                detail::validate_id(packet.ids[i],plan.geometry.vocabulary);
                if (io.terminal(packet.ids[i])) {packet.count=i;break;}
            }
        }
        return packet;
    }
public:
    static constexpr int version=1;
    [[nodiscard]] static Report run(const Program& plan,Sequence& active,PortV1& io) {
        Report report;
        report.enabled=plan.admit(active.size());
        io.start();
        Step step{choose(plan,io,-1),0};
        io.trace();
        for (;;) {
            if (io.terminal(step.token)) {report.stopped=true;break;}
            io.send(step.token);
            if (++step.sent==plan.geometry.limit) break;

            const auto packet=forecast(plan,io,active,step,report);
            const auto position=active.size();
            detail::submit(io,active,Ids{packet.ids}.first(packet.count),false);
            ++report.forward_calls;
            report.rows+=packet.count;
            if (packet.count==1) {
                if (plan.draft.snapshots) io.checkpoint();
                step.token=choose(plan,io,-1);
                continue;
            }

            std::size_t kept=0;
            for (std::size_t j=0;j<packet.count;++j) {
                const auto row=static_cast<int>(j)-static_cast<int>(packet.count);
                step.token=choose(plan,io,row);
                if (j+1==packet.count || step.token!=packet.ids[j+1]) break;
                ++kept;
            }
            report.draft.record(packet.count-1,kept);
            if (kept<packet.count-1) {
                detail::rewind(io,active,position+1+kept,plan.geometry.batch,report);
            }
            // No draft token leaves the worker before verification and potential rewind.
            for (std::size_t i=1;i<=kept;++i) {
                io.poll();
                io.send(packet.ids[i]);
                ++step.sent;
            }
        }
        return report;
    }
};
} // namespace nexus::next::v1::decode
