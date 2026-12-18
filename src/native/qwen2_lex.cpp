#include "qwen2_categories.hpp"
#include "titan/tokenizer.hpp"

#include <algorithm>

namespace titan::qwen2::v1 {
namespace detail {
namespace {
struct Alphabet {
    std::array<char32_t,256> codes{};
    std::array<unsigned,324> bytes{};
    consteval Alphabet() {
        bytes.fill(256);
        char32_t extra=256;
        for (unsigned b=0;b<256;++b) {
            const bool direct=(b>=33 && b<=126) || (b>=161 && b<=172) || b>=174;
            const char32_t cp=direct ? static_cast<char32_t>(b) : extra++;
            codes[b]=cp;
            bytes[cp]=b;
        }
    }
};
inline constexpr Alphabet alphabet{};
} // namespace
char32_t glyph(unsigned char value) noexcept { return alphabet.codes[value]; }
unsigned byte(char32_t cp) noexcept { return cp<alphabet.bytes.size() ? alphabet.bytes[cp] : 256; }
char32_t next(View& text) noexcept {
    const auto initial=static_cast<unsigned char>(text.front());
    const N n=initial<128U ? 1 : initial<224U ? 2 : initial<240U ? 3 : 4;
    char32_t cp=n==1 ? initial : (initial & (127U>>n));
    for (N i=1;i<n;++i) cp=(cp<<6U)|(static_cast<unsigned char>(text[i])&63U);
    text.remove_prefix(n);
    return cp;
}
Group classify(char32_t cp) noexcept {
    const auto it=std::lower_bound(std::begin(categories),std::end(categories),cp,
                                   [](const Interval& item,char32_t n){return item.last<n;});
    return it!=std::end(categories) && it->first<=cp ? it->kind : Group::other;
}
} // namespace detail

namespace {
using namespace detail;
struct Point {
    char32_t code;
    Group kind;
    N end;
    [[nodiscard]] bool line() const noexcept { return code=='\r' || code=='\n'; }
};
using Points=std::span<const Point>;
char32_t lower(char32_t cp) noexcept {
    return cp>='A' && cp<='Z' ? cp+32U : cp;
}
N contraction(Points in) noexcept {
    if (in.size()<2 || in.front().code!='\'') return 0;
    const auto a=lower(in[1].code);
    if (a=='s' || a=='t' || a=='d' || a=='m') return 2;
    if (in.size()<3) return 0;
    const auto b=lower(in[2].code);
    return ((a=='r'||a=='v') && b=='e') || (a=='l' && b=='l') ? 3 : 0;
}
N first_word(Points in) {
    if (const auto n=contraction(in)) return n;
    const auto top=in.front();
    if (top.kind==Group::number) return 1;
    const auto letter_start=top.kind==Group::letter ? N{0} : N{1};
    if (!top.line() && letter_start<in.size() && in[letter_start].kind==Group::letter) {
        N n=letter_start+1;
        while (n<in.size() && in[n].kind==Group::letter) ++n;
        return n;
    }
    N k=top.code==' ' ? 1 : 0;
    if (k<in.size() && in[k].kind==Group::other) {
        do { ++k; } while (k<in.size() && in[k].kind==Group::other);
        while (k<in.size() && in[k].line()) ++k;
        return k;
    }
    N whitespace=0, through_break=0;
    while (whitespace<in.size() && in[whitespace].kind==Group::space) {
        if (in[whitespace].line()) through_break=whitespace+1;
        ++whitespace;
    }
    require(whitespace>0,E::internal_error);
    if (through_break) return through_break;
    return whitespace>1 && whitespace<in.size() ? whitespace-1 : whitespace;
}
} // namespace

Result<Spans> boundaries(View text,std::stop_token stop) noexcept {
    return checked<Spans>([&] {
        poll(stop);
        require(text.size()<=max_input,E::input_limit);
        require(tokenizer::v1::utf8_valid(text),E::invalid_utf8);
        std::vector<Point> points;
        points.reserve(text.size());
        View input=text;
        while (!input.empty()) {
            if (points.size()%256==0) poll(stop);
            const auto code=next(input);
            points.push_back({code,classify(code),text.size()-input.size()});
        }
        Spans ends;
        Points rest=points;
        while (!rest.empty()) {
            poll(stop);
            const auto n=first_word(rest);
            ends.push_back(rest[n-1].end);
            rest=rest.subspan(n);
        }
        poll(stop);
        return ends;
    });
}
View reason(Error e) noexcept {
    switch (e) {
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
} // namespace titan::qwen2::v1
