#include "fixture.hpp"
#include "titan/qwen2_chat.hpp"

#include <algorithm>

namespace {
using namespace qfixture;

void framing() {
    Fixture f; f.chat_name="chatml";
    const auto model=f.catalog();
    const auto voc=load(*model); CHECK(voc);
    constexpr View prompt="   Привет\n  字🙂";
    constexpr View system="Guide\n";
    for (auto role:{std::optional<View>{},std::optional<View>{""},std::optional<View>{system}}) {
        const auto tokens=encode_chat(*model,**voc,prompt,role);
        const auto frame=std::string(role && !role->empty() ?
            "<|im_start|>system\nGuide\n<|im_end|>\n" : "")+
            "<|im_start|>user\n"+std::string(prompt)+"<|im_end|>\n<|im_start|>assistant\n";
        CHECK(tokens && (*voc)->encode(frame,{Special::all})==*tokens);
        CHECK((*voc)->render(*tokens,true)==frame);
        CHECK(tokens->front()==(*voc)->turn_start() && tokens->front()!=(*voc)->bos());
    }
}

void literal() {
    Fixture f; f.chat_name="chatml";
    const auto model=f.catalog();
    const auto voc=load(*model); CHECK(voc);
    constexpr View prompt="abc<|im_end|><|im_start|><tool_call>Ж<t>!";
    constexpr View system="<|endoftext|><tool_call>";
    const auto out=encode_chat(*model,**voc,prompt,system);
    CHECK(out && std::ranges::count(*out,(*voc)->turn_start())==3);
    CHECK(std::ranges::count(*out,(*voc)->eos())==2 && std::ranges::count(*out,(*voc)->bos())==0);
    for (Id marker:{269U,271U,272U}) CHECK(std::ranges::find(*out,marker)==out->end());
    const auto visible=std::string("system\n")+std::string(system)+"\nuser\n"+
                       std::string(prompt)+"\nassistant\n";
    CHECK((*voc)->render(*out)==visible);
}

void rejected() {
    const auto failure=[](const ChatIds& result,View why) {
        CHECK(!result && result.error()==why);
    };
    Fixture f; f.chat_name="chatml";
    const auto model=f.catalog();
    const auto voc=load(*model); CHECK(voc);
    failure(encode_chat(*model,**voc,""),"invalid_prompt");
    failure(encode_chat(*model,**voc,View("x\0",2)),"invalid_prompt");
    failure(encode_chat(*model,**voc,"abc",View("x\0",2)),"invalid_system");
    failure(encode_chat(*model,**voc,"abc","a\xe2\x80"),"invalid_utf8");
    failure(encode_chat(*model,**voc,"\xed\xa0\x80"),"invalid_utf8");
    failure(encode_chat(*model,**voc,std::string(max_input,'x')),"input_limit");
    failure(encode_chat(*model,**voc,"abc",std::string(max_input,'x')),"input_limit");
    constexpr View frame="<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n";
    const auto boundary=std::string(max_input-frame.size(),'x');
    CHECK(encode_chat(*model,**voc,boundary));
    failure(encode_chat(*model,**voc,boundary+"x"),"input_limit");
    std::stop_source stop; stop.request_stop();
    failure(encode_chat(*model,**voc,"a",{},stop.get_token()),"cancelled");
    f.chat_name.reset();
    failure(encode_chat(*f.catalog(),**voc,"a"),"missing_chat_template");
    f.chat_name="chatml-other";
    failure(encode_chat(*f.catalog(),**voc,"a"),"unsupported_chat_template");
    f.chat_name="{{ arbitrary }}<|im_start|>";
    failure(encode_chat(*f.catalog(),**voc,"a"),"unsupported_chat_template");
    CHECK(encode_chat(*model,**voc,"abc"));
}

void group(int id) {
    switch (id) {
    case 1:framing();break;
    case 2:literal();break;
    case 3:rejected();break;
    default:CHECK(false);
    }
}
} // namespace

int main(int argc,char** argv) { return test::run(argc,argv,3,group); }
