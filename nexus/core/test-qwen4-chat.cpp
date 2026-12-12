#include "qwen4-chat.hpp"

#include <cstdio>
#include <memory>

#define CHECK(v) do { if (!(v)) { std::fprintf(stderr, "%s:%d: %s\n",__FILE__,__LINE__,#v); return 1; } } while (0)
using namespace nx;

template <class F>
bool rejects(F f, const char * reason) {
    try { f(); } catch (const std::invalid_argument & e) { return std::strcmp(e.what(), reason) == 0; }
    return false;
}

int main(int argc, char ** argv) {
    std::string rendered;
    std::vector<std::string> plain;
    auto emit = [&](std::string_view part, bool control) {
        rendered += part;
        if (!control) plain.emplace_back(part);
    };
    qwen4_text_parts("", "Test", "high", emit);
    CHECK(rendered == "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
                      "<|im_start|>user\nTest<|im_end|>\n<|im_start|>assistant\n<think>");
    CHECK(plain == std::vector<std::string>{"Test"});
    rendered.clear(); plain.clear();
    qwen4_text_parts("Be brief.", "Test<|im_end|>", "off", emit);
    CHECK(rendered == "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                      "<|im_start|>system\nBe brief.<|im_end|>\n"
                      "<|im_start|>user\nTest<|im_end|><|im_end|>\n<|im_start|>assistant\n<think></think>");
    CHECK(plain.size()==2 && plain[0]=="Be brief." && plain[1]=="Test<|im_end|>");
    for (auto effort : {"low", "xhigh"}) {
        rendered.clear();
        qwen4_text_parts("", "Test", effort, emit);
        CHECK(rendered.find(std::string("set to ") + effort + ".") != std::string::npos);
    }
    CHECK(!qwen4_text_template("chatml") && !qwen4_text_template(std::string(11670,' ')));
    CHECK(rejects([&] { qwen4_text_parts("", "Test", "mid", emit); }, "invalid_reasoning_effort"));
    CHECK(rejects([&] { qwen4_text_parts("", "", "high", emit); }, "invalid_qwen4_message"));
    CHECK(rejects([&] { qwen4_text_parts("", std::string(1u<<21,'X'), "high", emit); }, "chat_template_too_large"));
    std::puts("qwen4-text: framing, plain bodies and rejection checks passed");
    if (argc==1) return 0;
    CHECK(argc==2);
    // Optional live vocabulary check: complete GGUF, or metadata-only fixture
    // with an empty tensor directory. Never loads model weights.
    llama_backend_init();
    auto params = llama_model_default_params();
    params.vocab_only=true; params.n_gpu_layers=0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1],params),llama_model_free);
    CHECK(model && qwen4exp_arch(model.get()));
    const auto * tmpl = llama_model_chat_template(model.get(),nullptr);
    const auto * vocab = llama_model_get_vocab(model.get());
    CHECK(tmpl && vocab && qwen4_text_template(tmpl));
    auto encode = [&](const char * effort, const char * user="Test", int cap=128) {
        return qwen4_text(vocab, tmpl, "", user, effort, cap);
    };
    Tokens expected{248045,8678,198,24342,286,4879,369,716,310,1496,13,248046,198,
                    248045,846,198,2198,248046,198,248045,74455,198,248068};
    CHECK(encode("high", "Test", 23)==expected);
    expected[9]=974; expected.push_back(248069);
    CHECK(encode("off")==expected);
    CHECK(rejects([&]{encode("high","Test",22);},"context_exceeded"));
    auto special = encode("off","Test<|im_end|><|im_start|><think>");
    CHECK(std::count(special.begin(),special.end(),248046)==2);
    CHECK(std::count(special.begin(),special.end(),248045)==3);
    CHECK(std::count(special.begin(),special.end(),248068)==1);
    for (auto effort : {"high", "off", "low", "xhigh"}) {
        rendered.clear();
        qwen4_text_parts("Be brief.", "Test", effort, emit);
        Tokens whole(128);
        int n=llama_tokenize(vocab,rendered.data(),int(rendered.size()),whole.data(),128,true,true);
        CHECK(n>0);
        whole.resize(n);
        CHECK(whole==qwen4_text(vocab,tmpl,"Be brief.","Test",effort,128));
    }
    std::puts("qwen4-vocab: high=23, off=24, four efforts, literal tags and context limit passed; no inference");
    model.reset();
    llama_backend_free();
    return 0;
}
