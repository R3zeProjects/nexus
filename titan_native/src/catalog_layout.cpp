#include "titan/catalog_layout.hpp"
#include <algorithm>
#include <array>
#include <string_view>

namespace titan::catalog::v1 {
namespace {
using namespace std::literals;
using nexus::next::v1::Storage;
using enum Storage;

// Wire geometry only. There are deliberately no pointers to numeric kernels here.
constexpr detail::Block blocks[] = {
    {"f32",1,4,ordinary}, {"f16",1,2,f16}, {"q4_0",32,18,small}, {"q4_1",32,20,other_quantized},
    {}, {}, {"q5_0",32,22,small}, {"q5_1",32,24,other_quantized},
    {"q8_0",32,34,small}, {"q8_1",32,36,other_quantized},
    {"q2_K",256,84,other_quantized}, {"q3_K",256,110,other_quantized},
    {"q4_K",256,144,k_block}, {"q5_K",256,176,k_block}, {"q6_K",256,210,k_block},
    {"q8_K",256,292,other_quantized}, {"iq2_xxs",256,66,other_quantized},
    {"iq2_xs",256,74,other_quantized}, {"iq3_xxs",256,98,other_quantized},
    {"iq1_s",256,50,other_quantized}, {"iq4_nl",32,18,other_quantized},
    {"iq3_s",256,110,other_quantized}, {"iq2_s",256,82,other_quantized},
    {"iq4_xs",256,136,other_quantized}, {"i8",1,1,ordinary}, {"i16",1,2,ordinary},
    {"i32",1,4,ordinary}, {"i64",1,8,ordinary}, {"f64",1,8,ordinary},
    {"iq1_m",256,56,other_quantized}, {"bf16",1,2,ordinary}, {}, {}, {},
    {"tq1_0",256,54,other_quantized}, {"tq2_0",256,66,other_quantized}, {}, {}, {},
    {"mxfp4",32,17,other_quantized}, {"nvfp4",64,36,other_quantized},
    {"q1_0",128,18,other_quantized}, {"q2_0",64,18,other_quantized},
    {"f8_e4m3",1,1,ordinary}
};
static_assert(std::size(blocks)==44);

// Compatibility IDs, grouped by the properties recorded in v0.7.4 diagnostics.
// Checking names against this closed set prevents an arbitrary key being routed as generic.
constexpr View ids[]{
    "afmoe","apertus","arcee","arctic","baichuan","bailingmoe","bailingmoe2","beam",
    "bienenelfe1","bitnet","bloom","chameleon","chatglm","clef","clef-omni","codeshell",
    "cogvlm","cohere2","cohere2moe","command-r","dbrx","deci","deepseek","deepseek2",
    "deepseek2-ocr","deepseek32","dflash","domynedge","dots1","dots3note","eagle3",
    "ergo","ernie4_5","ernie4_5-moe","exaone","exaone-moe","exaone4","falcon","flint",
    "gemma","gemma2","gemma3","gemma3n","gemma4","glm-dsa","glm4","glm4moe","gpt-oss",
    "gpt2","gptj","gptneox","granite","granite_swa","granitemoe","graniteswitch","grok",
    "grovemoe","hrm_text","hunyuan-dense","hunyuan-moe","hunyuan_vl","hy_v3","hy_v4",
    "hy_v4_flash","internlm2","jais","jais2","k2-horizon","kokoro","kolibri1","laguna",
    "limite","llama","llama4","maincoder","maion-coder","maple","mellum","mimo2",
    "minicpm","minicpm3","minicpm5_moe","minimax-m2","minimax-m3","mistral-large4",
    "mistral3","mistral4","moshi","mpt","muse-glimmer","muse-spark","nanbeige","nemotron",
    "olmo","olmo2","olmoe","openelm","orion","phi2","phi3","phimoe","plamo","plamo3",
    "plm","pockettts","qwen","qwen2","qwen2moe","qwen2vl","qwen3","qwen3moe","qwen3tts",
    "qwen3vl","qwen3vlmoe","refact","ricursive","seed_oss","sensenova_u1","smallthinker",
    "smollm3","spark2_5","stablelm","starcoder","starcoder2","step35","talkie","tiny-voca",
    "vllm-decision2","wavtokenizer-dec","xing4_0","xverse",
    // recurrent
    "arwkv7","mamba","mamba2","rwkv6","rwkv6qwen2","rwkv7",
    // hybrid, no rollback
    "falcon-h1","granitehybrid","jamba","kimi-linear","metis16","minimax-01","plamo2",
    "qwen3next","zaya1","zonos3",
    // hybrid, rollback flag set by the reference
    "bailingmoe3","clover_moe","deepseek4","deepseek41","glm5-next","inkling2",
    "inkling2_loop","kimi-k3","kimi-k31","lfm2","lfm2moe","lfm3","nemotron_h",
    "nemotron_h_moe","qwen35","qwen35moe","qwen4exp","raon1"
};
constexpr std::size_t recurrent=131, hybrid=137, rollback=147;
static_assert(std::size(ids)==165 && ids[recurrent]=="arwkv7" && ids[hybrid]=="falcon-h1"
              && ids[rollback]=="bailingmoe3");
} // namespace

std::span<const View> architectures() noexcept { return ids; }

namespace detail {
Block block(Word code) noexcept { return code<std::size(blocks) ? blocks[code] : Block{}; }

bool classify(Profile& profile) noexcept {
    const auto position = std::ranges::find(ids,profile.architecture);
    if (position==std::end(ids)) return false;
    const auto i = static_cast<std::size_t>(position-std::begin(ids));
    profile.recurrent = i>=recurrent && i<hybrid;
    profile.hybrid = i>=hybrid;
    profile.rollback = i>=rollback;
    return true;
}
} // namespace detail
} // namespace titan::catalog::v1
