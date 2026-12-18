#include "titan/session_frame.hpp"
#include "titan/tokenizer.hpp"
#include "titan/decoder.hpp"
#include "nexus_next/admission.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <charconv>
#include <limits>
#include <new>
#include <utility>

namespace titan::service::v1 {
namespace {
using E=Error;
enum class Grammar : std::uint8_t { basic, live, prefix, snapshots, compact,
                                    answers, answers_raw, answers_delta };
constexpr bool caching(Grammar g) noexcept {
    return g==Grammar::answers || g==Grammar::answers_raw || g==Grammar::answers_delta;
}
namespace wire=nexus::next::v1::wire;
constexpr auto syntax=E::invalid_json;
constexpr auto invalid=E::invalid_json_fields;
constexpr std::array<View,14> keys{
    "op","id","prompt","max_tokens","chat","cache","reuse","restore_only","stream","reset","timeout_ms","namespace",
    "system","reasoning_effort"
};
void expect(bool ok,E error=syntax) {
    if (!ok) throw error;
}
void append(std::string& target,unsigned scalar) {
    const auto byte=[&](unsigned b) {
        target.push_back(std::bit_cast<char>(static_cast<unsigned char>(b)));
    };
    if (scalar<=0x7fU) return byte(scalar);
    if (scalar<0x800U) byte(0xc0U | scalar>>6);
    else {
        if (scalar<0x10000U) byte(0xe0U | scalar>>12);
        else {
            byte(0xf0U | scalar>>18);
            byte(0x80U | ((scalar>>12)&63U));
        }
        byte(0x80U | ((scalar>>6)&63U));
    }
    byte(0x80U | (scalar&63U));
}

class Cursor final {
    View rest_;
    unsigned hex() {
        expect(rest_.size()>=4);
        unsigned result{};
        const auto* begin=rest_.data();
        const auto [p,ec]=std::from_chars(begin,begin+4,result,16);
        expect(ec==std::errc{} && p==begin+4);
        rest_.remove_prefix(4);
        return result;
    }
    void escaped(std::string& value) {
        expect(!rest_.empty());
        const char c=rest_.front();
        rest_.remove_prefix(1);
        if (c!='u') {
            constexpr View names="\"\\/bfnrt";
            constexpr View data="\"\\/\b\f\n\r\t";
            const auto idx=names.find(c);
            expect(idx!=View::npos);
            value.push_back(data[idx]);
            return;
        }
        const auto a=hex();
        if (a<0xd800U || a>0xdfffU) return append(value,a);
        expect(a<=0xdbffU && take("\\u"));
        const auto b=hex();
        expect(b>=0xdc00U && b<=0xdfffU);
        append(value,0x10000U+((a-0xd800U)<<10)+(b-0xdc00U));
    }
    template<class Number> Number integer(E error) {
        Number result{};
        const auto* start=rest_.data();
        const auto [p,ec]=std::from_chars(start,start+rest_.size(),result,10);
        expect(ec==std::errc{},error);
        const auto* first=start+(*start=='-'?1:0);
        expect(*first!='0' || p==first+1,error);
        rest_.remove_prefix(static_cast<std::size_t>(p-start));
        blanks();
        expect(rest_.starts_with(',') || rest_.starts_with('}'),error);
        return result;
    }
    Id identifier() {
        if (rest_.starts_with('"')) {
            auto s=string();
            expect(s.size()<=256 && s.find('\0')==View::npos,E::invalid_id);
            return Id(std::move(s));
        }
        if (rest_.starts_with('-')) return integer<std::int64_t>(E::invalid_id);
        return integer<Count>(E::invalid_id);
    }
public:
    explicit Cursor(View line): rest_(line) {}
    bool take(View s) noexcept {
        if (!rest_.starts_with(s)) return false;
        rest_.remove_prefix(s.size());
        return true;
    }
    void blanks() noexcept {
        while (!rest_.empty() && View{" \r\t"}.find(rest_.front())!=View::npos) rest_.remove_prefix(1);
    }
    bool empty() const noexcept { return rest_.empty(); }
    std::string string() {
        expect(take("\""));
        std::string s;
        while (!rest_.empty()) {
            const char c=rest_.front();
            rest_.remove_prefix(1);
            if (c=='"') return s;
            expect(static_cast<unsigned char>(c)>=0x20U);
            if (c=='\\') escaped(s);
            else s.push_back(c);
        }
        throw syntax;
    }
    void field(Request& request,View key,Grammar grammar,bool turns) {
        const bool live=grammar!=Grammar::basic;
        if (key=="id") request.id=identifier();
        else if (key=="system" || key=="reasoning_effort") {
            expect(turns && rest_.starts_with('"'),invalid);
            request.flags.supplied=true;
            if (key=="system") request.flags.system=string();
            else request.flags.effort=string();
        }
        else if (key=="namespace") {
            expect(caching(grammar) && rest_.starts_with('"'),invalid);
            request.flags.space=string();
            expect(request.flags.space.size()<=256 && request.flags.space.find('\0')==std::string::npos,invalid);
            request.flags.supplied=true;
        }
        else if (key=="prompt" || key=="op") {
            expect(rest_.starts_with('"'),invalid);
            if (key=="op") request.op=string();
            else request.prompt=string();
        } else if (key=="max_tokens") request.steps=integer<Count>(invalid);
        else if (key=="timeout_ms") {
            expect(live,invalid);
            namespace nx=nexus::next::v1;
            auto checked=nx::timeout_ms(nx::Field::integer(integer<Count>(invalid)));
            expect(checked.has_value(),invalid);
            request.flags.timeout_ms=*checked;
            request.flags.supplied=true;
        }
        else {
            const bool enabled=take("true");
            expect(enabled || take("false"),invalid);
            request.flags.supplied=true;
            const bool snapshots=grammar==Grammar::snapshots || grammar==Grammar::compact ||
                                 grammar==Grammar::answers_raw || grammar==Grammar::answers_delta;
            const bool kv=grammar==Grammar::prefix || snapshots || caching(grammar);
            if (key=="chat" && turns) request.flags.chat=enabled;
            else if (key=="stream" && live) request.flags.stream=enabled;
            else if (key=="cache" && caching(grammar)) request.flags.cache=enabled;
            else if (key=="reuse" && kv) request.flags.reuse=enabled;
            else if (key=="reset" && kv) request.flags.reset=enabled;
            else if (key=="restore_only" && snapshots) request.flags.restore_only=enabled;
            else if (enabled && key!="reset") request.flags.unsupported=true;
        }
    }
};

Request decode(View line,Grammar grammar,bool turns) {
    expect(line.size()<=wire::max_line,E::line_too_large);
    expect(titan::tokenizer::v1::utf8_valid(line));
    Cursor input{line};
    Request request;
    std::bitset<keys.size()> seen;
    input.blanks();
    expect(input.take("{"));
    input.blanks();
    if (!input.take("}")) {
        for (;;) {
            input.blanks();
            const auto key=input.string();
            const auto found=std::find(keys.begin(),keys.end(),key);
            expect(found!=keys.end(),invalid);
            const auto index=static_cast<std::size_t>(found-keys.begin());
            expect(!seen.test(index));
            seen.set(index);
            input.blanks();
            expect(input.take(":"));
            input.blanks();
            input.field(request,key,grammar,turns);
            input.blanks();
            if (input.take("}")) break;
            expect(input.take(","));
        }
    }
    input.blanks();
    expect(input.empty());
    if ((grammar==Grammar::compact || grammar==Grammar::answers_delta) && request.op=="audit_snapshots") {
        for (std::size_t k=0;k<keys.size();++k) {
            if (seen[k]) expect(keys[k]=="op" || keys[k]=="id" || keys[k]=="timeout_ms",invalid);
        }
        request.flags.supplied=false;
        request.flags.audit=true;
    }
    if (grammar!=Grammar::basic && !request.flags.timeout_ms) {
        auto fallback=nexus::next::v1::timeout_ms({});
        expect(fallback.has_value(),E::internal_error);
        request.flags.timeout_ms=*fallback;
    }
    return request;
}
Result<Request> checked(View line,Grammar grammar,bool turns=false) noexcept {
    try { return decode(line,grammar,turns); }
    catch (Error error) { return std::unexpected(error); }
    catch (const std::bad_alloc&) { return std::unexpected(E::allocation_failed); }
    catch (...) { return std::unexpected(E::internal_error); }
}
} // namespace

Result<Request> parse(View line) noexcept { return checked(line,Grammar::basic); }
Result<Request> parse_live(View line) noexcept { return checked(line,Grammar::live); }
Result<Request> parse_prefix(View line) noexcept { return checked(line,Grammar::prefix); }
Result<Request> parse_checkpoints(View line) noexcept { return checked(line,Grammar::snapshots); }
Result<Request> parse_delta(View line) noexcept { return checked(line,Grammar::compact); }
Result<Request> parse_answers(View line,bool snapshots,bool delta) noexcept {
    if (delta && !snapshots) return std::unexpected(E::internal_error);
    return checked(line,delta ? Grammar::answers_delta : snapshots ? Grammar::answers_raw : Grammar::answers);
}

Result<Request> parse_turn(View line,Retention r) noexcept {
    if ((r.delta && !r.snapshots) || (!r.prefix && (r.answers || r.snapshots)))
        return std::unexpected(E::internal_error);
    const auto inner=r.answers ? (r.delta ? Grammar::answers_delta :
                                  r.snapshots ? Grammar::answers_raw : Grammar::answers)
                     : r.delta ? Grammar::compact : r.snapshots ? Grammar::snapshots
                     : r.prefix ? Grammar::prefix : Grammar::live;
    return checked(line,inner,true);
}

Result<Action> detail::admit_request(const Request& r,route::Lookup find) noexcept {
    if (!find) return std::unexpected(E::internal_error);
    if (r.op!="generate" && (r.prompt || r.steps || r.flags.supplied))
        return std::unexpected(invalid);
    if (r.op=="quit") return Action::quit;
    switch (find({route::Kind::text,r.op})) {
    case route::Operation::generate:
        if (!r.prompt || !r.steps || !*r.steps || *r.steps>titan::decoder::v1::max_steps)
            return std::unexpected(invalid);
        if (r.flags.unsupported) return std::unexpected(E::not_implemented);
        return Action::generate;
    case route::Operation::status: return Action::status;
    case route::Operation::reset: return Action::reset;
    case route::Operation::audit:
        if (r.flags.audit) return Action::audit;
        return std::unexpected(E::not_implemented);
    case route::Operation::invalid: return std::unexpected(invalid);
    default: return std::unexpected(E::unknown_operation);
    }
}

Result<Counters> advance(Counters before,Action op) noexcept {
    constexpr auto limit=std::numeric_limits<Count>::max();
    switch(op) {
    case Action::quit: case Action::status: case Action::audit: return before;
    case Action::generate:
        if (before.completed<limit) return Counters{before.epoch,before.completed+1};
        break;
    case Action::reset:
        if (before.epoch<limit) return Counters{before.epoch+1,0};
        break;
    default: return std::unexpected(E::internal_error);
    }
    return std::unexpected(E::counter_exhausted);
}

View reason(Error why) noexcept {
    switch (why) {
    case E::invalid_json: return "invalid_json";
    case E::invalid_json_fields: return "invalid_json_fields";
    case E::invalid_id: return "invalid_id";
    case E::line_too_large: return "line_too_large";
    case E::not_implemented: return "not_implemented";
    case E::unknown_operation: return "unknown_operation";
    case E::counter_exhausted: return "counter_exhausted";
    case E::allocation_failed: return "allocation_failed";
    case E::internal_error: return "internal_error";
    }
    return "internal_error";
}
} // namespace titan::service::v1
