#include "titan/chat.hpp"
#include "titan/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <new>

namespace titan::chat::v1 {
namespace {
namespace tok=titan::tokenizer::v1;
enum class Handling : std::uint8_t { verbatim,trim,trim_empty,reject };
struct Frames { View start,system,transition,finish; Handling handling; };
struct Named { View name; Frames frames; };
// One-turn wire constants verified against independent CPU reference transcripts.
// A familiar name here does not enable a different vocabulary, architecture or device.
constexpr Named names[]={
    {"bailing",{"<role>HUMAN</role>","<role>SYSTEM</role>","<role>HUMAN</role>","<role>ASSISTANT</role>",Handling::verbatim}},
    {"bailing-think",{"<role>HUMAN</role>","<role>SYSTEM</role>","<role>HUMAN</role>","<role>ASSISTANT</role><think>",Handling::verbatim}},
    {"bailing2",{"<role>SYSTEM</role>detailed thinking off<|role_end|><role>HUMAN</role>","<role>SYSTEM</role>","<|role_end|><role>HUMAN</role>","<|role_end|><role>ASSISTANT</role>",Handling::verbatim}},
    {"chatglm3",{"[gMASK]sop<|user|>\n ","[gMASK]sop<|system|>\n ","<|user|>\n ","<|assistant|>",Handling::verbatim}},
    {"chatglm4",{"[gMASK]<sop><|user|>\n","[gMASK]<sop><|system|>\n","<|user|>\n","<|assistant|>\n",Handling::verbatim}},
    {"chatml",{"<|im_start|>user\n","<|im_start|>system\n","<|im_end|>\n<|im_start|>user\n","<|im_end|>\n<|im_start|>assistant\n",Handling::verbatim}},
    {"command-r",{"<|START_OF_TURN_TOKEN|><|USER_TOKEN|>","<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>","<|END_OF_TURN_TOKEN|><|START_OF_TURN_TOKEN|><|USER_TOKEN|>","<|END_OF_TURN_TOKEN|><|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>",Handling::trim}},
    {"deepseek",{"### Instruction:\n","","### Instruction:\n","\n### Response:\n",Handling::verbatim}},
    {"deepseek-ocr",{"","","","",Handling::verbatim}},
    {"deepseek2",{"User: ","","\n\nUser: ","\n\nAssistant:",Handling::verbatim}},
    {"deepseek3",{"<｜User｜>","","\n\n<｜User｜>","<｜Assistant｜>",Handling::verbatim}},
    {"exaone-moe",{"<|user|>\n","<|system|>\n","<|endofturn|>\n<|user|>\n","<|endofturn|>\n<|assistant|>\n",Handling::trim}},
    {"exaone3",{"[|user|]","[|system|]","[|endofturn|]\n[|user|]","\n[|assistant|]",Handling::trim}},
    {"exaone4",{"[|user|]","[|system|]","[|endofturn|]\n[|user|]","\n[|assistant|]",Handling::trim}},
    {"falcon3",{"<|user|>\n","<|system|>\n","\n<|user|>\n","\n<|assistant|>\n",Handling::verbatim}},
    {"gemma",{"<start_of_turn>user\n","<start_of_turn>user\n","\n\n","<end_of_turn>\n<start_of_turn>model\n",Handling::trim_empty}},
    {"gigachat",{"<s>user<|role_sep|>","<s>","<|message_sep|>user<|role_sep|>","<|message_sep|>available functions<|role_sep|>[]<|message_sep|>assistant<|role_sep|>",Handling::verbatim}},
    {"glmedge",{"<|user|>\n","<|system|>\n","<|user|>\n","<|assistant|>",Handling::verbatim}},
    {"gpt-oss",{"<|start|>user<|message|>","<|start|>system<|message|>","<|end|><|start|>user<|message|>","<|end|><|start|>assistant",Handling::verbatim}},
    {"granite",{"<|start_of_role|>user<|end_of_role|>","<|start_of_role|>system<|end_of_role|>","<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>","<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>",Handling::verbatim}},
    {"granite-4.0",{"<|start_of_role|>user<|end_of_role|>","<|start_of_role|>system<|end_of_role|>","<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>","<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>",Handling::verbatim}},
    {"granite-4.1",{"<|start_of_role|>user<|end_of_role|>","<|start_of_role|>system<|end_of_role|>","<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>","<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>",Handling::verbatim}},
    {"grok-2",{"Human: ","System: ","<|separator|>\n\nHuman: ","<|separator|>\n\nAssistant:",Handling::trim}},
    {"hunyuan-dense",{"<｜hy_User｜>","","<｜hy_place▁holder▁no▁3｜><｜hy_User｜>","<｜hy_Assistant｜>",Handling::verbatim}},
    {"hunyuan-moe",{"<|startoftext|>","<|startoftext|>","<|extra_4|><|startoftext|>","<|extra_0|>",Handling::verbatim}},
    {"hunyuan-vl",{"<｜hy_begin▁of▁sentence｜>","<｜hy_begin▁of▁sentence｜>","<｜hy_place▁holder▁no▁3｜>","<｜hy_User｜>",Handling::verbatim}},
    {"kimi-k2",{"<|im_user|>user<|im_middle|>","<|im_system|>system<|im_middle|>","<|im_end|><|im_user|>user<|im_middle|>","<|im_end|><|im_assistant|>assistant<|im_middle|>",Handling::verbatim}},
    {"llama2",{"[INST] ","[INST] ","\n"," [/INST]",Handling::verbatim}},
    {"llama2-sys",{"[INST] ","[INST] <<SYS>>\n","\n<</SYS>>\n\n"," [/INST]",Handling::verbatim}},
    {"llama2-sys-bos",{"[INST] ","[INST] <<SYS>>\n","\n<</SYS>>\n\n"," [/INST]",Handling::verbatim}},
    {"llama2-sys-strip",{"[INST] ","[INST] <<SYS>>\n","\n<</SYS>>\n\n"," [/INST]",Handling::trim}},
    {"llama3",{"<|start_header_id|>user<|end_header_id|>\n\n","<|start_header_id|>system<|end_header_id|>\n\n","<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n","<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",Handling::trim}},
    {"llama4",{"<|header_start|>user<|header_end|>\n\n","<|header_start|>system<|header_end|>\n\n","<|eot|><|header_start|>user<|header_end|>\n\n","<|eot|><|header_start|>assistant<|header_end|>\n\n",Handling::trim}},
    {"megrez",{"<|role_start|>user<|role_end|>","<|role_start|>system<|role_end|>","<|turn_end|><|role_start|>user<|role_end|>","<|turn_end|><|role_start|>assistant<|role_end|>",Handling::verbatim}},
    {"minicpm",{"<用户>","","<用户>","<AI>",Handling::trim_empty}},
    {"mistral-v1",{" [INST] "," [INST] ","\n\n"," [/INST]",Handling::verbatim}},
    {"mistral-v3",{"[INST] ","[INST] ","\n\n","[/INST]",Handling::verbatim}},
    {"mistral-v3-tekken",{"[INST]","[INST]","\n\n","[/INST]",Handling::verbatim}},
    {"mistral-v7",{"[INST] ","[SYSTEM_PROMPT] ","[/SYSTEM_PROMPT][INST] ","[/INST]",Handling::verbatim}},
    {"mistral-v7-tekken",{"[INST]","[SYSTEM_PROMPT]","[/SYSTEM_PROMPT][INST]","[/INST]",Handling::verbatim}},
    {"monarch",{"user\n","system\n","</s>\n<s>user\n","</s>\n<s>assistant\n",Handling::verbatim}},
    {"openchat",{"GPT4 Correct User: ","","<|end_of_turn|>GPT4 Correct User: ","<|end_of_turn|>GPT4 Correct Assistant:",Handling::verbatim}},
    {"orion",{"Human: ","Human: ","\n\n","\n\nAssistant: </s>",Handling::verbatim}},
    {"pangu-embedded",{"[unused9]系统：[unused10][unused9]用户：","[unused9]系统：","[unused10][unused9]用户：","[unused10][unused9]助手：",Handling::verbatim}},
    {"phi3",{"<|user|>\n","<|system|>\n","<|end|>\n<|user|>\n","<|end|>\n<|assistant|>\n",Handling::verbatim}},
    {"phi4",{"<|im_start|>user<|im_sep|>","<|im_start|>system<|im_sep|>","<|im_end|><|im_start|>user<|im_sep|>","<|im_end|><|im_start|>assistant<|im_sep|>",Handling::verbatim}},
    {"rwkv-world",{"User: ","System: ","\n\nUser: ","\n\nAssistant:",Handling::trim}},
    {"seed_oss",{"<seed:bos>user\n","<seed:bos>system\n","<seed:eos><seed:bos>user\n","<seed:eos><seed:bos>assistant\n",Handling::verbatim}},
    {"smolvlm",{"<|im_start|>User: ","<|im_start|>","\n\nUser: ","<end_of_utterance>\nAssistant:",Handling::verbatim}},
    {"solar-open",{"<|begin|>user<|content|>","<|begin|>system<|content|>","<|end|><|begin|>user<|content|>","<|end|><|begin|>assistant",Handling::verbatim}},
    {"vicuna",{"USER: ","","\n\nUSER: ","\nASSISTANT:",Handling::verbatim}},
    {"vicuna-orca",{"USER: ","SYSTEM: ","\nUSER: ","\nASSISTANT:",Handling::verbatim}},
    {"yandex",{" Пользователь: ",""," Пользователь: ","\n\n Ассистент:[SEP]",Handling::reject}},
    {"zephyr",{"<|user|>\n","<|system|>\n","<|endoftext|>\n<|user|>\n","<|endoftext|>\n<|assistant|>\n",Handling::verbatim}},
};
static_assert(std::size(names)<std::numeric_limits<std::uint8_t>::max());
static_assert([] {
    for (std::size_t i=1;i<std::size(names);++i) if (names[i-1].name>=names[i].name) return false;
    return !names[0].name.empty();
}());
constexpr auto unsupported=std::numeric_limits<std::uint8_t>::max();

View trim(View value) noexcept {
    constexpr View space=" \t\r\n\v\f";
    const auto first=value.find_first_not_of(space);
    if (first==value.npos) return {};
    return value.substr(first,value.find_last_not_of(space)-first+1);
}
} // namespace

std::size_t count() noexcept { return std::size(names); }
View reason(Error error) noexcept {
    switch (error) {
        case Error::invalid_prompt:return "invalid_prompt";
        case Error::invalid_system:return "invalid_system";
        case Error::invalid_utf8:return "invalid_utf8";
        case Error::input_limit:return "input_limit";
        case Error::missing_chat_template:return "missing_chat_template";
        case Error::unsupported_chat_template:return "unsupported_chat_template";
        case Error::unsupported_system_role:return "unsupported_system_role";
        case Error::reasoning_effort_requires_qwen4_chat:return "reasoning_effort_requires_qwen4_chat";
        case Error::system_requires_chat:return "system_requires_chat";
        case Error::cancelled:return "cancelled";
        case Error::allocation_failed:return "allocation_failed";
        case Error::internal_error:return "internal_error";
    }
    return "internal_error";
}

Status Plan::status() const noexcept {
    if (slot_==0) return Status::missing;
    return slot_<=count() ? Status::ready : Status::unsupported;
}
View Plan::name() const noexcept {
    return status()==Status::ready ? names[slot_-1U].name : View{};
}

Plan identify(std::optional<View> name,Lookup how) noexcept {
    if (!name) return {};
    if (how==Lookup::scan) {
        for (std::size_t i=0;i<count();++i)
            if (names[i].name==*name) return Plan{static_cast<std::uint8_t>(i+1)};
    } else if (how==Lookup::ordered) {
        const auto p=std::lower_bound(std::begin(names),std::end(names),*name,
                                      [](const Named& entry,View query){return entry.name<query;});
        if (p!=std::end(names) && p->name==*name)
            return Plan{static_cast<std::uint8_t>(1+(p-std::begin(names)))};
    }
    return Plan{unsupported};
}

Plan inspect(const titan::catalog::v1::Catalog& model,Lookup how) noexcept {
    const auto* field=model.find("tokenizer.chat_template");
    if (!field) return {};
    if (field->type()==titan::catalog::v1::Kind::string) {
        const auto value=field->at(0);
        if (value) if (const auto* name=std::get_if<View>(&*value)) return identify(*name,how);
    }
    return identify(View{},how);
}

Formatted render(Plan plan,View user,View system,std::stop_token stop) noexcept {
    if (stop.stop_requested()) return std::unexpected(Error::cancelled);
    if (user.size()>tok::max_input || system.size()>tok::max_input)
        return std::unexpected(Error::input_limit);
    if (user.empty() || user.find('\0')!=View::npos) return std::unexpected(Error::invalid_prompt);
    if (system.find('\0')!=View::npos) return std::unexpected(Error::invalid_system);
    if (!tok::utf8_valid(user) || !tok::utf8_valid(system)) return std::unexpected(Error::invalid_utf8);
    if (plan.status()==Status::missing) return std::unexpected(Error::missing_chat_template);
    if (plan.status()!=Status::ready) return std::unexpected(Error::unsupported_chat_template);
    const auto& frame=names[plan.slot_-1U].frames;
    bool present=!system.empty();
    if (frame.handling==Handling::reject && present) return std::unexpected(Error::unsupported_system_role);
    if (frame.handling==Handling::trim || frame.handling==Handling::trim_empty) {
        user=trim(user);
        system=trim(system);
        if (frame.handling==Handling::trim_empty) present=!system.empty();
    }
    const std::array<View,5> parts={present ? frame.system : frame.start,system,
                                     present ? frame.transition : View{},user,frame.finish};
    std::size_t bytes=0;
    for (View part:parts) {
        if (part.size()>tok::max_input-bytes) return std::unexpected(Error::input_limit);
        bytes+=part.size();
    }
    try {
        std::string result;
        result.reserve(bytes);
        for (View part:parts) if (!part.empty()) result.append(part);
        if (stop.stop_requested()) return std::unexpected(Error::cancelled);
        return result;
    } catch (const std::bad_alloc&) { return std::unexpected(Error::allocation_failed); }
      catch (...) { return std::unexpected(Error::internal_error); }
}
} // namespace titan::chat::v1
