#include "../numeric/fixture.hpp"
#include "titan/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <string>
#include <thread>

namespace {
using namespace sample;
using namespace titan::tokenizer::v1;
using E=Error;

enum class Change {
    ordinary, flags, wrong_flag, clean, pre, other, missing, too_long, bad_text,
    duplicate, bad_count, bad_score, wrong_kind, no_byte, wrong_byte, bad_bos, bad_unk, control
};
struct Pair { V name; float score; };
constexpr Pair rules[]{
    {"▁",0},{"a",0},{"b",0},{"c",0},{"ab",5},{"bc",5},{"bb",6},{"aab",3},{"aa",4},
    {"▁x",9},{"zz",2},{"xy",8},{"x",0},{"y",0}
};
constexpr Id byte(unsigned char b) { return 258-int(b); }
std::string byte_name(unsigned i) {
    constexpr V hex="0123456789ABCDEF";
    return std::string("<0x")+hex[i>>4]+hex[i&15U]+">";
}
auto make(Change c=Change::ordinary) {
    std::vector<std::string> pieces{"<unk>","<s>","</s>"};
    std::vector<std::int32_t> types{2,3,3};
    std::vector<float> scores(3);
    for (unsigned j=0;j<256;++j) {
        pieces.push_back(byte_name(255-j)); types.push_back(6); scores.push_back(0);
    }
    for (auto r:rules) {
        pieces.emplace_back(r.name); types.push_back(1); scores.push_back(r.score);
    }
    pieces.emplace_back(200,'z'); types.push_back(1); scores.push_back(0);
    switch (c) {
    case Change::too_long: pieces.back()=std::string(257,'q');break;
    case Change::bad_text: pieces.back()="\xff";break;
    case Change::duplicate: pieces.back()="a";break;
    case Change::bad_count: scores.pop_back();break;
    case Change::bad_score: scores[260]=std::numeric_limits<float>::infinity();break;
    case Change::wrong_kind: types[260]=5;break;
    case Change::no_byte: types[3]=1;break;
    case Change::wrong_byte: pieces[3]="<0xff>";break;
    case Change::bad_unk: pieces[0]="?";break;
    case Change::control: types.back()=3;break;
    default: break;
    }
    Writer w;
    U fields=8;
    if (c==Change::missing) --fields;
    if (c==Change::flags) fields+=3;
    if (c==Change::wrong_flag || c==Change::clean || c==Change::pre) ++fields;
    w.head(1,fields);
    auto text=[&](V key,V s) { w.text(key);w.put(W{8});w.text(s); };
    auto number=[&](V key,W n) { w.text(key);w.put(W{4});w.put(n); };
    auto boolean=[&](V key,bool on) { w.text(key);w.put(W{7});w.put(std::uint8_t(on)); };
    text("tokenizer.ggml.model",c==Change::other?"other":"llama");
    if (c!=Change::missing) number("tokenizer.ggml.unknown_token_id",0);
    number("tokenizer.ggml.bos_token_id",c==Change::bad_bos?UINT32_MAX:1);
    number("tokenizer.ggml.eos_token_id",2);
    if (c==Change::pre) text("tokenizer.ggml.pre","other");
    if (c==Change::clean) boolean("tokenizer.ggml.clean_spaces",true);
    if (c==Change::wrong_flag) number("tokenizer.ggml.add_bos_token",1);
    if (c==Change::flags) {
        boolean("tokenizer.ggml.add_bos_token",false);
        boolean("tokenizer.ggml.add_eos_token",true);
        boolean("tokenizer.ggml.add_space_prefix",false);
    }
    auto array=[&](V key,W kind,U n) {w.text(key);w.put(W{9});w.put(kind);w.put(n);};
    array("tokenizer.ggml.tokens",8,pieces.size()); for (auto& p:pieces) w.text(p);
    array("tokenizer.ggml.token_type",5,types.size()); for (auto t:types) w.put(t);
    array("tokenizer.ggml.scores",6,scores.size()); for (auto s:scores) w.put(s);
    w.text("w");w.put(W{1});w.put(U{1});w.put(W{0});w.put(U{0});w.align();w.put(0.F);
    cc::Memory source(w.raw);
    auto catalog=cc::scan(source);
    CHECK(catalog);
    return load(**catalog);
}

template<class T> void fail(const Result<T>& r,E code) {
    CHECK(!r && r.error()==code && !reason(code).empty());
}
Owner standard() {
    auto v=make();
    CHECK(v);
    return std::move(*v);
}
void ownership() {
    auto v=standard();
    CHECK(v->size()==274 && v->eos()==2);
    CHECK(v->piece(1)==V{} && v->piece(1,true)==V{"<s>"});
    CHECK(v->piece(0)==V{} && v->piece(0,true)==V{"<unk>"});
    CHECK(v->piece(2)==V{} && v->piece(2,true)==V{"</s>"});
    CHECK(v->piece(259)==V{" "});
    CHECK(v->piece(268)==V{" x"});
    fail(v->piece(-1),E::invalid_id);
    fail(v->piece(274),E::invalid_id);
    Ids ids;
    std::string oracle;
    for (unsigned i=0;i<256;++i) {
        const auto value=static_cast<unsigned char>(i);
        const auto token=byte(value);
        ids.push_back(token);
        const char ch=std::bit_cast<char>(value);
        oracle.push_back(ch);
        CHECK(v->piece(token)==V(&ch,1) && v->piece(token,true)==V(&ch,1));
    }
    CHECK(v->render(ids)==oracle && v->render(ids,true)==oracle);
    CHECK(v->render(Ids{273})==std::string(200,'z')); // second pass through TextV1::append
    CHECK(v->render(Ids{1,268,0,2},true)==std::string("<s> x<unk></s>"));
}

Ids brute(const std::string& text) {
    std::vector<std::string> chunks{"▁"};
    for (char c:text) chunks.emplace_back(1,c);
    for (;;) {
        float best=-1;
        std::size_t position=0;
        for (std::size_t j=0;j+1<chunks.size();++j) {
            for (auto rule:rules) {
                if (rule.name==chunks[j]+chunks[j+1] && rule.score>best) {
                    best=rule.score;position=j;
                }
            }
        }
        if (best<0) break;
        chunks[position]+=chunks[position+1];
        chunks.erase(chunks.begin()+std::ptrdiff_t(position+1));
    }
    Ids ids;
    for (const auto& s:chunks) {
        const auto* p=std::ranges::find(rules,V(s),&Pair::name);
        CHECK(p!=std::end(rules));
        ids.push_back(259+int(p-rules));
    }
    return ids;
}
void merges() {
    auto v=standard();
    CHECK(v->encode("abc",{})==Ids{259,263,262});
    CHECK(v->encode("aab",{})==Ids{259,266});
    CHECK(v->encode("abb",{})==Ids{259,260,265});
    for (unsigned code=0;code<729;++code) {
        std::string input;
        unsigned n=code;
        for (int j=0;j<6;++j) {input.push_back("abc"[n%3]);n/=3;}
        CHECK(v->encode(input,{})==brute(input));
    }
}
void utf8() {
    auto v=standard();
    CHECK(v->encode(" a ",{})==Ids{259,259,260,259});
    CHECK(v->encode("▁a",{})==v->encode(" a",{}));
    CHECK(v->encode("\t\r\n",{})==Ids{259,byte(9),byte(13),byte(10)});
    for (V text:{"Лёд!", "Привет 🙂","é","é", "中","🙂‍🌫️","  x  ","\tX\r\n"}) {
        auto items=v->encode(text,{});
        CHECK(items && v->render(*items)==std::string(" ")+std::string(text));
    }
    CHECK(*v->encode("é",{})!=*v->encode("é",{}));
    CHECK(v->encode("я",{})==Ids{259,byte(0xd1),byte(0x8f)});
    CHECK(utf8_valid("🙂") && utf8_valid(V("\0",1)));
}
void flags() {
    auto v=standard();
    CHECK(v->encode("",{})==Ids{});
    CHECK(v->encode("",{true,true})==Ids{1});
    CHECK(v->encode("<s>",{true,true})==Ids{1,1});
    CHECK(v->encode("a<s>b</s><unk>",{false,true})==Ids{259,260,1,259,261,2,0});
    CHECK(v->encode("<s>",{})==Ids{259,byte('<'),byte('s'),byte('>')});
    CHECK(v->encode("<s>",{true,false})==Ids{1,259,byte('<'),byte('s'),byte('>')});
    CHECK(v->encode("<0x41>",{true,true})==v->encode("<0x41>",{true,false}));
}
void configuration() {
    auto custom=make(Change::flags);
    CHECK(custom);
    CHECK((*custom)->encode("x",{true,true})==Ids{271,2});
    CHECK((*custom)->encode("a",{})==Ids{260});
    fail(make(Change::wrong_flag),E::invalid_dictionary);
    for (auto c:{Change::pre,Change::clean,Change::other}) fail(make(c),E::unsupported_profile);
}
void bad_index() {
    for (auto c:{Change::missing,Change::too_long,Change::bad_text,Change::bad_count,Change::bad_score,Change::wrong_kind})
        fail(make(c),E::invalid_dictionary);
    fail(make(Change::duplicate),E::duplicate_piece);
    for (auto c:{Change::no_byte,Change::wrong_byte}) fail(make(c),E::invalid_bytes);
    for (auto c:{Change::bad_bos,Change::bad_unk,Change::control}) fail(make(c),E::invalid_controls);
}
void limits() {
    auto v=standard();
    for (V bad:{"\x80","\xc0\x80","\xc2","\xe0\x80\x80","\xf0\x80\x80\x80","\xed\xa0\x80","\xf4\x90\x80\x80","\xff"}) {
        CHECK(!utf8_valid(bad));
        fail(v->encode(bad,{}),E::invalid_utf8);
    }
    CHECK(utf8_valid("\xf4\x8f\xbf\xbf"));
    fail(v->encode(V("a\0b",3),{}),E::invalid_prompt);
    CHECK(v->encode(std::string(65536,'X'),{})->size()==65537);
    fail(v->encode(std::string(65537,'X'),{}),E::input_limit);
    fail(v->render(Ids{260,274}),E::invalid_id);
    fail(v->render(Ids(4097,260)),E::output_limit);
    CHECK(v->render(Ids(4096,273))->size()==4096*200);
}
void adapter() {
    auto v=standard();
    const std::string text(80,'X');
    for (auto policy:{nx::TextBuffer::estimate,nx::TextBuffer::small,nx::TextBuffer::estimate}) {
        CHECK(v->prompt(text,82,policy)==v->encode(text,{true,true}));
        fail(v->prompt(text,81,policy),E::context_exceeded);
        fail(v->prompt("",32,policy),E::invalid_prompt);
    }
    fail(v->prompt("a",32,static_cast<nx::TextBuffer>(42)),E::invalid_policy);
    std::stop_source stop;stop.request_stop();
    fail(v->encode("abc",{},stop.get_token()),E::cancelled);
    fail(v->prompt("abc",32,nx::TextBuffer::estimate,stop.get_token()),E::cancelled);
    fail(v->render(Ids{1},false,stop.get_token()),E::cancelled);
    CHECK(v->prompt("abc",32)==Ids{1,259,263,262});
    CHECK(!v->supports_chat());
}
void concurrency() {
    auto v=standard();
    std::array<std::jthread,4> workers;
    std::array<bool,4> done{};
    for (U i=0;i<4;++i) workers[i]=std::jthread([&,i]{
        for (int j=0;j<100;++j) {
            auto ids=v->prompt("a<s>🙂",32);
            if (!ids || v->render(*ids)!=std::string(" a 🙂")) return;
        }
        done[i]=true;
    });
    for (auto& t:workers) t.join();
    for (bool ok:done) CHECK(ok);
}
void run(int id) {
    switch (id) {
    case 1:ownership();break;
    case 2:merges();break;
    case 3:utf8();break;
    case 4:flags();break;
    case 5:configuration();break;
    case 6:bad_index();break;
    case 7:limits();break;
    case 8:adapter();break;
    case 9:concurrency();break;
    default:CHECK(false);
    }
}
} // namespace
int main(int argc,char** argv) {return test::run(argc,argv,9,run);}
