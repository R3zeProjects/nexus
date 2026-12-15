#include "fixture.hpp"

#include <algorithm>
#include <limits>

namespace {
using namespace q4fixture;
using E=Error;
template<class T> void fail(const Result<T>& result,E error) {
    CHECK(!result && result.error()==error);
}

void ranked() {
    const auto v=standard();
    CHECK(v->encode("abc")==Ids{257});
    CHECK(v->encode("abcd")==Ids({257,'d'}));
    // XYZ has no rank from raw bytes; exact lookup is only per pre-token.
    CHECK(v->encode("xyz")==Ids{258});
    CHECK(v->encode("xyzz")==Ids{259});
    CHECK(v->encode("xyzzz")==Ids({'x','y','z','z','z'}));
    CHECK(v->encode("aaaa")==Ids{260});
    CHECK(v->encode("12")==Ids({'1','2'}));
    for (V text:{"café", "नमस्ते दुनिया", "বাংলা ভাষা", "  字🌧\r\n"})
        CHECK(v->render(*v->encode(text))==text);
    CHECK(v->encode(V("a\0",2))==Ids({'a',0}));
}

void markers() {
    const auto v=standard();
    constexpr V text="a<|im_start|><think><!--x--></think><|im_end|><|endoftext|><t>!";
    const auto literal=v->encode(text);
    CHECK(literal && v->render(*literal)==text);
    CHECK(std::ranges::all_of(*literal,[](Id id){return id<262;}));
    const auto all=v->encode(text,Special::all);
    CHECK(all && std::ranges::count(*all,268)==1 && std::ranges::count(*all,267)==0);
    CHECK(std::ranges::count(*all,v->controls().text_eos)==1);
    CHECK(v->render(*all,true)==text && v->render(*all)=="a<!--x-->");
    CHECK(v->encode("[PAD]",Special::all)==Ids({'[','P','A','D',']'}));
    CHECK(v->render(Ids{195,0,255})==std::string("\xc3\0\xff",3));
}

void limits() {
    const auto v=standard();
    fail(v->encode("\xf4\x90\x80\x80"),E::invalid_utf8);
    fail(v->encode("\xc3"),E::invalid_utf8);
    fail(v->encode("Test",static_cast<Special>(255)),E::invalid_policy);
    fail(v->encode(std::string(max_input+1,'9')),E::input_limit);
    CHECK(v->encode(std::string(max_input,'9'))->size()==max_ids);
    fail(v->render(Ids(max_ids+1,'a')),E::input_limit);
    fail(v->render(Ids{269},true),E::invalid_id);
    fail(v->render(Ids{std::numeric_limits<Id>::max()}),E::invalid_id);
    Fixture f; f.add(std::string(256,'z'),3);
    const auto long_vocab=load(*f.catalog()); CHECK(long_vocab);
    CHECK((*long_vocab)->render(Ids(4096,270),true)->size()==max_output);
    fail((*long_vocab)->render(Ids(4097,270),true),E::output_limit);
    std::stop_source stop;stop.request_stop();
    fail(v->encode("Test",Special::literal,stop.get_token()),E::cancelled);
    fail(v->render(Ids{257},false,stop.get_token()),E::cancelled);
    CHECK(v->encode("abc")==Ids{257});
}

void group(int id) {
    switch (id) {
    case 1:ranked();break;
    case 2:markers();break;
    case 3:limits();break;
    default:CHECK(false);
    }
}
} // namespace

int main(int argc,char** argv) { return test::run(argc,argv,3,group); }
