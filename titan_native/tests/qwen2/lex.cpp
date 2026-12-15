#include "titan/qwen2.hpp"
#include "../../src/qwen2_detail.hpp"

#include <array>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace titan::qwen2::v1;
using namespace std::literals;
unsigned total{};
void check(bool ok) {
    if (!ok) { std::cerr<<"A assertion "<<total<<'\n'; std::exit(1); }
    ++total;
}
void expect(std::initializer_list<View> pieces) {
    std::string input;
    std::vector<std::size_t> ends;
    for (const auto part:pieces) { input+=part; ends.push_back(input.size()); }
    const auto before=input;
    const auto result=boundaries(input);
    check(result && *result==ends && input==before);
}
void alphabet() {
    std::array<bool,324> seen{};
    unsigned next=256;
    for (unsigned b=0;b<256;++b) {
        const bool plain=(b>=33 && b<=126) || (b>=161 && b<=172) || b>=174;
        const auto expected=plain ? b : next++;
        const auto code=detail::glyph(static_cast<unsigned char>(b));
        check(code==expected && code<seen.size() && !seen[code]);
        seen[code]=true;
        check(detail::byte(code)==b);
    }
    for (char32_t i=0;i<seen.size();++i) check((detail::byte(i)<=255)==seen[i]);
    check(detail::byte(U'🙂')>255 && detail::byte(0x10ffff)>255);
}
void contractions() {
    expect({"I","'m"," you","'RE"," we","'Ve"," they","'LL"," it","'s"," can","'T"," he","'d"});
    expect({"we","'re","ady"," '","re","!Yes","!?","Yes"});
    expect({"'x","'","2","'D","o","!'","9"});
    expect({" a","-b","_c","…d","''''","x"});
}
void unicode() {
    expect({"Утро"," 世界あ","１","2","Ⅷ","٣","½","ß","🙂z"});
    expect({"Cafe","\xcc\x81"," ","1","2","3","É"});
    expect({"🦊🐺🚀","7"," ☀️"," мир"});
    expect({"е","\xcc\x88жё"});
    expect({"𐐀","²","漢字","🙂🙂","a"});
    expect({"αβ"});
}
void spaces() {
    expect({" "," hello","   "," world","  "});
    expect({" \r\n","\t","\tWord","!!\r\n\n","  "," next"});
    expect({"\xC2\xA0hi","\xE2\x80\xA8x"," \t ","\t","2"});
    expect({" a"," !\r\n","b"," \n \r\n"," "});
    expect({" ","3"," !!!","\t\t\n"});
}
void validity() {
    expect({});
    expect({"a","\0b"sv,"\0\0"sv});
    expect({"\xf4\x8f\xbf\xbf"});
    for (const View bad:{"\x80","\xc0\x80","\xc1\xbc","\xc2","\xe2\x82","\xe0\x9f\x82","\xed\xa0\x80",
                         "\xff","\xf0\x8f\x80\x80","\xf4\x90\x80\x80","\xf5\x80\x80\x80","x\x80"}) {
        auto got=boundaries(bad);
        check(!got && got.error()==Error::invalid_utf8);
    }
}
void limits() {
    const std::string word(max_input,'a'), nums(max_input,'3');
    auto result=boundaries(word);
    check(result && *result==Spans{max_input});
    result=boundaries(nums);
    check(result && result->size()==max_input && result->back()==max_input);
    result=boundaries(word+"a");
    check(!result && result.error()==Error::input_limit);
    std::stop_source source;
    source.request_stop();
    result=boundaries(word+"\xff",source.get_token());
    check(!result && result.error()==Error::cancelled);
    expect({"after"});
}
} // namespace
int main(int argc,char** argv) {
    if (argc!=2) return 2;
    const View arg=argv[1];
    if (arg=="1") alphabet();
    else if (arg=="2") contractions();
    else if (arg=="3") unicode();
    else if (arg=="4") spaces();
    else if (arg=="5") validity();
    else if (arg=="6") limits();
    else return 2;
    std::cout<<"S22 A"<<arg<<" checks="<<total<<" PASS\n";
}
