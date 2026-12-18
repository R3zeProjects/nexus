#include "nexus_next/decode.hpp"
#include <limits>

namespace nexus::next::v1::decode {
namespace {
constexpr auto max_vocabulary=static_cast<std::size_t>(std::numeric_limits<Id>::max());

void validate_scores(Scores scores) {
    if (scores.empty() || scores.size()>max_vocabulary) throw std::invalid_argument("missing_logits");
}

Candidate expand(Ids prefix,Id token,std::size_t extra,std::size_t match,std::size_t start) noexcept {
    Candidate packet;
    packet.ids[0]=token;
    if (!match) return packet;
    packet.match=match;
    const auto width=std::min(extra,packet.ids.size()-1);
    auto cursor=start;
    for (std::size_t j=0;j<width;++j) {
        if (cursor==prefix.size()) {
            packet.ids[packet.count++]=token;
            cursor=start;
        } else {
            packet.ids[packet.count++]=prefix[cursor++];
        }
    }
    return packet;
}
} // namespace

bool Program::admit(std::size_t prompt) const {
    const auto& g=geometry;
    if (!g.context || g.context>(1U<<20U) || !g.limit || g.limit>=g.context || !prompt)
        throw std::invalid_argument("invalid_limits");
    if (prompt>g.context-g.limit) throw std::invalid_argument("context_exceeded");
    if (!g.micro || g.micro>g.batch || g.batch>g.context || g.batch>65536)
        throw std::invalid_argument("invalid_batch_geometry");
    if (!g.vocabulary || g.vocabulary>max_vocabulary) throw std::invalid_argument("invalid_vocabulary");
    if (source!=Source::raw && source!=Source::stock && source!=Source::graph)
        throw std::invalid_argument("invalid_sampler");
    if (draft.window>31 || draft.minimum<2 || draft.minimum>16)
        throw std::invalid_argument("invalid_draft");
    if (draft.window>=g.micro) throw std::invalid_argument("verify_window_exceeds_ubatch");
    if (draft.window && draft.snapshots)
        throw std::invalid_argument("draft_conflicts_with_decode_checkpoints");
    return draft.window!=0 && (draft.trimmable || draft.depth>=draft.window);
}

void Attempts::record(std::size_t guesses,std::size_t kept) {
    if (!guesses || guesses>31 || kept>guesses) throw std::invalid_argument("invalid_draft");
    constexpr auto max=std::numeric_limits<std::uint64_t>::max();
    if (batches==max || proposed>max-guesses || accepted>max-kept || discarded>max-(guesses-kept))
        throw std::overflow_error("draft_counter_overflow");
    ++batches;
    proposed+=guesses;
    accepted+=kept;
    discarded+=guesses-kept;
    misses_=kept ? 0 : std::min<std::size_t>(16,misses_+1);
    cooldown=2*misses_;
}

Id Recent::pick(Scores scores) {
    validate_scores(scores);
    std::size_t at=0;
    for (std::size_t i=1;i<scores.size();++i) if (scores[i]>scores[at]) at=i;
    return static_cast<Id>(at);
}

Id Longest::pick(Scores scores) {
    validate_scores(scores);
    std::array<float,4> values;
    values.fill(scores.front());
    std::array<std::size_t,4> indices{};
    std::size_t pos=1;
    while (scores.size()-pos>=indices.size()) {
        for (std::size_t k=0;k<indices.size();++k) {
            const auto v=scores[pos+k];
            if (v>values[k]) {values[k]=v;indices[k]=pos+k;}
        }
        pos+=indices.size();
    }
    std::size_t best=0;
    for (auto index:indices) {
        if (scores[index]>scores[best] || (scores[index]==scores[best] && index<best)) best=index;
    }
    for (;pos<scores.size();++pos) if (scores[pos]>scores[best]) best=pos;
    return static_cast<Id>(best);
}

Candidate Recent::propose(Ids prefix,Id anchor,std::size_t extra,std::size_t minimum) noexcept {
    const auto n=prefix.size();
    const auto upper=std::min<std::size_t>(16,n);
    if (!extra || minimum<2 || minimum>upper) return expand(prefix,anchor,0,0,0);
    const auto window=std::min<std::size_t>(4096,n);
    std::size_t best=minimum-1,start=0;
    for (std::size_t distance=1;distance<=window;++distance) {
        const auto end=n-distance;
        if (end<best) break;
        if (prefix[end]!=anchor) continue;
        const auto cap=std::min(upper,end+1);
        std::size_t length=1;
        while (length<cap && prefix[end-length]==prefix[n-length]) ++length;
        if (length>best) {
            best=length;
            start=end+1;
            if (length==upper) break;
        }
    }
    return expand(prefix,anchor,extra,start ? best : 0,start);
}

Candidate Longest::propose(Ids prefix,Id anchor,std::size_t extra,std::size_t minimum) noexcept {
    const auto n=prefix.size();
    const auto floor=n-std::min<std::size_t>(n,4096);
    if (extra && minimum>=2) {
        for (auto length=std::min<std::size_t>(16,n);length>=minimum;--length) {
            const auto tail=prefix.last(length-1);
            const auto lower=std::max(floor,length-1);
            for (std::size_t after=n;after>lower;--after) {
                if (prefix[after-1]!=anchor) continue;
                const auto before=prefix.subspan(after-length,length-1);
                if (std::equal(tail.begin(),tail.end(),before.begin()))
                    return expand(prefix,anchor,extra,length,after);
            }
        }
    }
    return expand(prefix,anchor,0,0,0);
}

namespace detail {
void validate_id(Id token,std::size_t vocabulary) {
    if (token<0 || static_cast<std::size_t>(token)>=vocabulary)
        throw std::runtime_error("invalid_greedy_id");
}

void submit(PortV1& io,Sequence& active,Ids block,bool replay) {
    const auto before=active.size();
    io.advance(block,replay);
    if (active.size()<before || active.size()-before!=block.size() ||
        !std::equal(block.begin(),block.end(),Ids{active}.subspan(before).begin()))
        throw std::runtime_error("invalid_decode_commit");
}

void rewind(PortV1& io,Sequence& active,std::size_t valid,std::size_t batch,Report& report) {
    if (!valid || valid>=active.size() || !batch) throw std::logic_error("invalid_rewind");
    if (io.trim(valid)==static_cast<std::int64_t>(valid-1)) {
        active.resize(valid);
        return;
    }
    const auto prefix=Ids{active}.first(valid);
    const Sequence confirmed(prefix.begin(),prefix.end());
    io.clear();
    if (!active.empty()) throw std::runtime_error("invalid_decode_reset");
    while (active.size()<valid) {
        const auto n=std::min(batch,valid-active.size());
        submit(io,active,Ids{confirmed}.subspan(active.size(),n),true);
        report.replayed+=n;
    }
}
} // namespace detail
} // namespace nexus::next::v1::decode
