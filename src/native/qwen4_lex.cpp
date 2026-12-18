#include "qwen4_detail.hpp"
#include "qwen4_marks.hpp"
#include "qwen2_detail.hpp"
#include "titan/tokenizer.hpp"

#include <algorithm>
#include <span>

namespace titan::qwen4::v1 {
namespace {
using namespace detail;
namespace base=titan::qwen2::v1::detail;
enum class Kind : std::uint8_t { other,letter,number,space,mark };

Kind classify(char32_t cp) noexcept {
    switch (base::classify(cp)) {
    case base::Group::letter:return Kind::letter;
    case base::Group::number:return Kind::number;
    case base::Group::space:return Kind::space;
    case base::Group::other:break;
    }
    const auto at=std::ranges::lower_bound(marks,cp,{},&MarkRange::last);
    return at!=std::end(marks) && cp>=at->first ? Kind::mark : Kind::other;
}
struct Point final {
    char32_t cp;
    Kind kind;
    N end;
    [[nodiscard]] bool line() const noexcept { return cp=='\r' || cp=='\n'; }
    [[nodiscard]] bool letter_run() const noexcept { return kind==Kind::letter || kind==Kind::mark; }
};
using Points=std::span<const Point>;
char32_t ascii_lower(char32_t cp) noexcept {
    return cp>='A' && cp<='Z' ? cp+32U : cp;
}
N contraction(Points in) noexcept {
    if (in.size()<2 || in.front().cp!='\'') return 0;
    const auto a=ascii_lower(in[1].cp);
    if (a=='s' || a=='t' || a=='d' || a=='m') return 2;
    if (in.size()<3) return 0;
    const auto b=ascii_lower(in[2].cp);
    return ((a=='r' || a=='v') && b=='e') || (a=='l' && b=='l') ? 3 : 0;
}
N first(Points in) {
    if (const auto n=contraction(in)) return n;
    const auto top=in.front();
    if (top.kind==Kind::number) return 1;
    const auto start=top.letter_run() ? N{0} : N{1};
    if (!top.line() && start<in.size() && in[start].letter_run()) {
        N n=start+1;
        while (n<in.size() && in[n].letter_run()) ++n;
        return n;
    }
    N k=top.cp==' ' ? 1 : 0;
    if (k<in.size() && in[k].kind==Kind::other) {
        do { ++k; } while (k<in.size() && in[k].kind==Kind::other);
        while (k<in.size() && in[k].line()) ++k;
        return k;
    }
    N spaces=0,last_line=0;
    while (spaces<in.size() && in[spaces].kind==Kind::space) {
        if (in[spaces].line()) last_line=spaces+1;
        ++spaces;
    }
    require(spaces>0,E::internal_error);
    if (last_line) return last_line;
    return spaces>1 && spaces<in.size() ? spaces-1 : spaces;
}
} // namespace

Result<Spans> boundaries(View text,std::stop_token stop) noexcept {
    return checked<Spans>([&] {
        poll(stop);
        require(text.size()<=max_input,E::input_limit);
        require(tokenizer::v1::utf8_valid(text),E::invalid_utf8);
        std::vector<Point> points;
        points.reserve(text.size());
        for (auto rest=text;!rest.empty();) {
            if (points.size()%256==0) poll(stop);
            const auto code=base::next(rest);
            points.push_back({code,classify(code),text.size()-rest.size()});
        }
        Spans ends;
        for (Points rest=points;!rest.empty();) {
            poll(stop);
            const auto n=first(rest);
            ends.push_back(rest[n-1].end);
            rest=rest.subspan(n);
        }
        poll(stop);
        return ends;
    });
}
View reason(Error error) noexcept {
    switch (error) {
    case Error::cancelled:return "cancelled";
    case Error::unsupported_profile:return "unsupported_tokenizer";
    case Error::invalid_dictionary:return "invalid_dictionary";
    case Error::duplicate_piece:return "duplicate_piece";
    case Error::invalid_controls:return "invalid_controls";
    case Error::invalid_bytes:return "invalid_byte_tokens";
    case Error::invalid_merges:return "invalid_merges";
    case Error::dictionary_limit:return "dictionary_limit";
    case Error::invalid_utf8:return "invalid_utf8";
    case Error::input_limit:return "input_limit";
    case Error::output_limit:return "output_limit";
    case Error::invalid_id:return "invalid_id";
    case Error::invalid_policy:return "invalid_text_policy";
    case Error::allocation_failed:return "allocation_failed";
    case Error::internal_error:return "internal_error";
    }
    return "internal_error";
}
} // namespace titan::qwen4::v1
