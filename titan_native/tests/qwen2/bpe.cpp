#include "fixture.hpp"

#include <array>
#include <atomic>
#include <algorithm>
#include <thread>

namespace {
using namespace qfixture;
using E=Error;
void pair(const Vocabulary& voc,View text,const Ids& expected,Special special=Special::user) {
    for (auto method:{Method::heap,Method::ordered,Method::heap}) {
        const auto got=voc.encode(text,{special,method});
        CHECK(got && *got==expected);
        CHECK(voc.render(*got,true)==text);
    }
}
void ranks() {
    auto v=standard();
    CHECK(v->rule('b','c')->rank==0 && v->rule('b','c')->token==256);
    CHECK(!v->rule('z','x') && !v->rule(UINT32_MAX,UINT32_MAX));
    pair(*v,"abc",{259});
    pair(*v,"abcab",{259,257});
    pair(*v,"aaa",{261});
    pair(*v,"aaaaa",{260,'a'});
    pair(*v,"aaaaaa",{260,258});
    pair(*v,"aabc",{258,256});
    pair(*v,"aab",{97,257});
    pair(*v," h",{263});
}
void binary() {
    auto v=standard();
    pair(*v,"x's",{'x',262});
    pair(*v,"12",{'1','2'});
    pair(*v,"\xc3\xa9",{195,169});
    pair(*v,View("z\0" "abc",5),{'z',0,259});
    CHECK(v->render(Ids{0,195})==std::string("\x00\xc3",2));
    std::string raw;Ids ids;
    for (Id i=0;i<256;++i) {
        ids.push_back(i);
        raw.push_back(std::bit_cast<char>(static_cast<unsigned char>(i)));
    }
    CHECK(v->render(ids)==raw);
    for (View text:{"字🙂💡","abc Привет","1 h 12","é é","\n\n\n \r\n\t","😀🅿︎"}) {
        const auto got=v->encode(text);
        CHECK(got && v->render(*got)==text);
    }
}
void markers() {
    auto v=standard();
    constexpr View tool="<tool_call>";
    constexpr View im="<|im_end|>";
    pair(*v,tool,{269},Special::all);
    pair(*v,tool,{269});
    pair(*v,tool,Ids(tool.begin(),tool.end()),Special::literal);
    pair(*v,im,Ids(im.begin(),im.end()));
    pair(*v,im,{268},Special::all);
    pair(*v,"<t>!",{271,'!'});
    pair(*v,"<t>!",{272},Special::all);
    pair(*v,"<t>!<tool_call><|im_end|>abc",{272,269,268,259},Special::all);
    CHECK(v->render(Ids{272,269,268,259})=="<tool_call>abc");
    pair(*v,"[PAD]",{'[','P','A','D',']'},Special::all);
    pair(*v,"<|im_start|><|im_end|>",{267,268},Special::all);
    CHECK(v->render(Ids{267,268})->empty());
}
Ids slow(View word) {
    std::vector<std::string> tokens;
    for (char c:word) tokens.emplace_back(1,c);
    const std::array<std::string,6> lex{"bc","ab","aa","abc","aaaa","aaa"};
    const std::array<std::pair<View,View>,6> rules{{{"b","c"},{"a","b"},{"a","a"},{"a","bc"},{"aa","aa"},{"aa","a"}}};
    for (;;) {
        bool changed=false;
        for (const auto& [a,b]:rules) {
            for (std::size_t i=0;i+1<tokens.size();++i) {
                if (tokens[i]==a && tokens[i+1]==b) {
                    tokens[i]+=tokens[i+1];
                    tokens.erase(tokens.begin()+static_cast<std::ptrdiff_t>(i+1));
                    changed=true;
                    break;
                }
            }
            if (changed) break;
        }
        if (!changed) break;
    }
    Ids out;
    for (const auto& token:tokens) {
        if (token.size()==1) out.push_back(static_cast<unsigned char>(token.front()));
        else out.push_back(256U+static_cast<Id>(std::ranges::find(lex,token)-lex.begin()));
    }
    return out;
}
void sweep() {
    auto v=standard();
    std::size_t n=1;
    for (std::size_t len=1;len<=8;++len) {
        n*=3;
        for (std::size_t seed=0;seed<n;++seed) {
            std::string w;
            auto s=seed;
            for (std::size_t i=0;i<len;++i) { w.push_back("abc"[s%3]);s/=3; }
            pair(*v,w,slow(w));
        }
    }
}
template<class T> void fail(const Result<T>& r,E e) { CHECK(!r && r.error()==e); }
void limits() {
    auto v=standard();
    pair(*v,"",{});
    CHECK(v->render(Ids{})->empty());
    fail(v->render(Ids{256,270}),E::invalid_id);
    fail(v->render(Ids{UINT32_MAX},true),E::invalid_id);
    fail(v->encode("x",{static_cast<Special>(9)}),E::invalid_policy);
    fail(v->encode("x",{Special::all,static_cast<Method>(9)}),E::invalid_policy);
    fail(v->encode("<|im_end|>\xff",{Special::all}),E::invalid_utf8);
    fail(v->encode(std::string(max_input+1,'a')),E::input_limit);
    fail(v->render(Ids(max_ids+1,0)),E::input_limit);
    pair(*v,std::string(max_input,'a'),Ids(max_input/4,260));
    CHECK(v->encode(std::string(max_input,'3'))->size()==max_ids);
    Fixture f;f.add(std::string(256,'z'),4);
    auto long_marker=load(*f.catalog());CHECK(long_marker);
    CHECK((*long_marker)->render(Ids(4096,273))->size()==max_output);
    fail((*long_marker)->render(Ids(4097,273)),E::output_limit);
    std::stop_source stop;stop.request_stop();
    fail(v->encode("",{},stop.get_token()),E::cancelled);
    fail(v->render(Ids{},false,stop.get_token()),E::cancelled);
    pair(*v,"z",{'z'});
}
void parallel() {
    auto v=standard();std::atomic<bool> ok{true};
    std::vector<std::jthread> work;
    for (unsigned i=0;i<6;++i) work.emplace_back([&,i]{
        const Policy method{Special::all,i%2 ? Method::heap : Method::ordered};
        for (unsigned n=0;n<500;++n) {
            const auto result=v->encode("<t>!abc h",method);
            if (!result || *result!=Ids{272,259,263} || v->render(*result)!="abc h") ok=false;
        }
    });
    work.clear();CHECK(ok.load());
}
void group(int id) {
    switch (id) {
    case 1:ranks();break;case 2:binary();break;case 3:markers();break;
    case 4:sweep();break;case 5:limits();break;case 6:parallel();break;
    default:CHECK(false);
    }
}
} // namespace
int main(int argc,char** argv) {return test::run(argc,argv,6,group);}
