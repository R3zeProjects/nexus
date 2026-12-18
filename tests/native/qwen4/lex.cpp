#include "titan/qwen4.hpp"
#include "../assertions.hpp"

#include <initializer_list>
#include <string>

namespace {
using namespace titan::qwen4::v1;

void split(std::initializer_list<View> words) {
    std::string input;
    Spans ends;
    for (auto word:words) {
        input.append(word);
        ends.push_back(input.size());
    }
    CHECK(boundaries(input)==ends);
}
void groups() {
    split({"café", " नमस्ते", " दुनिया", " বাংলা", " ভাষা"});
    split({"á̈", " b́c", "\r\n", " é"});
    split({"✈️", " a", "\n"});
    split({"a", "'RE", "́a", "'t"});
}
void syntax() {
    split({"We", "'RE", "  \r\n", " a", "!", " ", "1", "2"});
}
void limits() {
    CHECK(boundaries("")==Spans{});
    CHECK(boundaries(View("\0",1))==Spans{1});
    CHECK(boundaries("\xed\xa0\x80").error()==Error::invalid_utf8);
    CHECK(boundaries("\xe2\x80").error()==Error::invalid_utf8);
    CHECK(boundaries(std::string(max_input,'x'))==Spans{max_input});
    CHECK(boundaries(std::string(max_input+1,'x')).error()==Error::input_limit);
    std::stop_source stop; stop.request_stop();
    CHECK(boundaries("x",stop.get_token()).error()==Error::cancelled);
}
void group(int id) {
    switch (id) {
    case 1:groups();break;
    case 2:syntax();break;
    case 3:limits();break;
    default:CHECK(false);
    }
}
} // namespace

int main(int argc,char** argv) { return test::run(argc,argv,3,group); }
