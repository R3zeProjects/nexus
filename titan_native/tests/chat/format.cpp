#include "titan/chat.hpp"
#include "../assertions.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <type_traits>

namespace {
namespace c=titan::chat::v1;
using namespace std::string_view_literals;
using c::View;
using c::Error;
static_assert(std::is_trivially_copyable_v<c::Plan>);
static_assert(sizeof(c::Plan)<=sizeof(std::uint32_t));
constexpr c::Lookup strategies[]={c::Lookup::ordered,c::Lookup::scan};
struct Example { View system,user; };
constexpr Example examples[]={
    {"","USER"},
    {"SYSTEM","USER"},
    {"","   USER \n "},
    {"  SYSTEM\t","  USER\n\n"},
    {"\r\n "," \t\t\n"},
    {"SYSTEM"," \t "},
    {"\t ","USER"},
    {"код","яблоко ✨"},
    {"<s>","A</s><unk>XX"},
    {"","<s></s><s><unk>"},
    {"S1\n S2","a[[%]] \"{} \\ <|im_end|> >>"},
    {"","X"},
};
// FNV-1a of each admitted formatted UTF-8 result followed by NUL,
// in the order above. External tests also compare every byte and token ID.
struct Golden { View name; std::uint64_t expected; };
constexpr Golden corpus[]={
    {"bailing",0x701a18e1c883739eULL},
    {"bailing-think",0xc03a0e0236c2b4e4ULL},
    {"bailing2",0x8aff89105c7b5518ULL},
    {"chatglm3",0x4228e64f03be7b00ULL},
    {"chatglm4",0xd0d9450b9d130faaULL},
    {"chatml",0x77f4041f888410ULL},
    {"command-r",0x92a33ff46ffc76e0ULL},
    {"deepseek",0x259e519532a203d2ULL},
    {"deepseek-ocr",0xf0db60537b851cbeULL},
    {"deepseek2",0xc5ee63f7f980d5dcULL},
    {"deepseek3",0x30f079efec22ccd6ULL},
    {"exaone-moe",0x7e25ab56c712054ULL},
    {"exaone3",0xdb38cb7673fcc2eaULL},
    {"exaone4",0xdb38cb7673fcc2eaULL},
    {"falcon3",0xe50522a9e5b4c78ULL},
    {"gemma",0xbe328bc1fdd7db88ULL},
    {"gigachat",0x2d94c567cd14e7eaULL},
    {"glmedge",0x2ca8a5b2190ab2f0ULL},
    {"gpt-oss",0x87c92716799a3828ULL},
    {"granite",0x2cabda1007fd6eccULL},
    {"granite-4.0",0x2cabda1007fd6eccULL},
    {"granite-4.1",0x2cabda1007fd6eccULL},
    {"grok-2",0x4dee33d784340250ULL},
    {"hunyuan-dense",0x7068ef09531c4b38ULL},
    {"hunyuan-moe",0xd47afd17e465a240ULL},
    {"hunyuan-vl",0xfce3f1f9e29b591cULL},
    {"kimi-k2",0x45d6a48afb8f56aaULL},
    {"llama2",0xa4917a595f265356ULL},
    {"llama2-sys",0x889c5f27730a81d0ULL},
    {"llama2-sys-bos",0x889c5f27730a81d0ULL},
    {"llama2-sys-strip",0x53df9a684f4193a6ULL},
    {"llama3",0x51beb09775ec1336ULL},
    {"llama4",0x63059be246ea8d5eULL},
    {"megrez",0x30081f10c330f9f4ULL},
    {"minicpm",0x1b05cb207be3284ULL},
    {"mistral-v1",0xc66e5ed9017191f6ULL},
    {"mistral-v3",0x6c83b422fe22bb1cULL},
    {"mistral-v3-tekken",0xa5e006e1e49066b0ULL},
    {"mistral-v7",0x869b0cfdff23e1f0ULL},
    {"mistral-v7-tekken",0x919ad58019e79ff0ULL},
    {"monarch",0xfafe18640e1f1c4eULL},
    {"openchat",0xdf37d05e2ec4cbc6ULL},
    {"orion",0xe4df0d553b116a30ULL},
    {"pangu-embedded",0x4f1e10b1458f8428ULL},
    {"phi3",0x45d0460000997eceULL},
    {"phi4",0xd2853a60b0c1d8d4ULL},
    {"rwkv-world",0xb7b593f18246ae6cULL},
    {"seed_oss",0xf7c4ceea0d0b601aULL},
    {"smolvlm",0x2584d214f84905caULL},
    {"solar-open",0x9503f44fd81e3944ULL},
    {"vicuna",0x407e757a88095aaeULL},
    {"vicuna-orca",0xb9eba8231fe1531cULL},
    {"yandex",0xf621e05b3cab599fULL},
    {"zephyr",0xf1a8e3228b827a4eULL},
};

void references(c::Lookup how) {
    CHECK(c::count()==54 && c::count()==std::size(corpus));
    View previous;
    std::size_t admitted=0,rejected=0;
    for (const auto& [alias,digest]:corpus) {
        CHECK(alias>previous);
        previous=alias;
        auto plan=c::identify(alias,how);
        CHECK(plan.name()==alias);
        CHECK(plan.status()==c::Status::ready);
        std::uint64_t observed=14695981039346656037ULL;
        for (const auto& [system,user]:examples) {
            auto text=c::render(plan,user,system);
            if (alias=="yandex" && !system.empty()) {
                CHECK(!text && text.error()==Error::unsupported_system_role);
                ++rejected;
                continue;
            }
            CHECK(text && !text->empty());
            for (const char ch:*text) {
                observed^=static_cast<unsigned char>(ch);
                observed*=1099511628211ULL;
            }
            observed*=1099511628211ULL;
            ++admitted;
        }
        CHECK(observed==digest);
    }
    CHECK(admitted==640 && rejected==8);
}
void selection(c::Lookup how) {
    const auto none=c::identify(std::nullopt,how);
    CHECK(none.name().empty() && none.status()==c::Status::missing);
    CHECK(c::render(none,"X")==std::unexpected(Error::missing_chat_template));
    const View invalid[]={"","ChatML","chatML","chatml "," chatml","chatml/","chatml\0"sv,
        "other","qwen4","<|im_start|>","{{ messages }}","{% chatml %}","{{'chatml'}}",
        "\xff","mistral-v7-tekken\n","chatml:default"};
    for (const auto name:invalid) {
        const auto rejected=c::identify(name,how);
        CHECK(rejected.name().empty() && rejected.status()==c::Status::unsupported);
        CHECK(c::render(rejected,"X")==std::unexpected(Error::unsupported_chat_template));
    }
    const auto plan=c::identify(std::string{"chatml"},how);
    CHECK(plan.name()=="chatml");
    CHECK(c::render(plan,"{{.}}","X")==std::string_view{
        "<|im_start|>system\nX<|im_end|>\n<|im_start|>user\n{{.}}<|im_end|>\n<|im_start|>assistant\n"});
    CHECK(c::render(plan,"U","")==c::render(plan,"U"));
    CHECK(c::render(plan,"U","  ")!=c::render(plan,"U"));
    CHECK(c::render(c::identify("gemma",how),"\r\v \fU\t\n"," \r\t")==c::render(c::identify("gemma",how),"U"));
    CHECK(c::render(c::identify("llama3",how)," U "," ")!=c::render(c::identify("llama3",how),"U"));
    CHECK(c::render(c::identify("llama3",how),"\xc2\xa0U")!=c::render(c::identify("llama3",how),"U"));
}
void bounds(c::Lookup how) {
    const auto plan=c::identify("chatml",how);
    CHECK(c::render(plan,"")==std::unexpected(Error::invalid_prompt));
    CHECK(c::render(plan,"a\0b"sv)==std::unexpected(Error::invalid_prompt));
    CHECK(c::render(plan,"a","a\0b"sv)==std::unexpected(Error::invalid_system));
    CHECK(c::render(plan,"\xed\xa0\x80")==std::unexpected(Error::invalid_utf8));
    CHECK(c::render(plan,"a","\x80")==std::unexpected(Error::invalid_utf8));
    std::stop_source stop;
    stop.request_stop();
    CHECK(c::render(plan,"a","",stop.get_token())==std::unexpected(Error::cancelled));
    const auto one=c::render(plan,"a");
    CHECK(one && one->size()>1);
    std::string prompt(65537-one->size(),'U');
    const auto exact=c::render(plan,prompt);
    CHECK(exact && exact->size()==65536);
    prompt+='a';
    CHECK(c::render(plan,prompt)==std::unexpected(Error::input_limit));
    CHECK(c::render(plan,"U",prompt)==std::unexpected(Error::input_limit));
    const auto trim=c::identify("gemma",how);
    CHECK(c::render(trim,std::string(65536,' ')));
    CHECK(c::render(trim,std::string(65537,' '))==std::unexpected(Error::input_limit));
    CHECK(c::render(trim,"X",std::string(65537,' '))==std::unexpected(Error::input_limit));
    CHECK(c::render(plan,"a")==one);
}
void run(int group) {
    for (auto how:strategies) {
        switch (group) {
            case 1:references(how);break;
            case 2:selection(how);break;
            case 3:bounds(how);break;
        }
    }
}
}
int main(int argc,char** argv) { return test::run(argc,argv,3,run); }
