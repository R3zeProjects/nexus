#include "llama.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

// The same one-position-at-a-time, fixed-length reference driver is built
// against the pinned Nexus 0.7.4 and unmodified upstream llama.cpp. No chat,
// EOS stopping, sampler randomness, repacking, prefix reuse or GPU.
namespace {
using Clock=std::chrono::steady_clock;
using Tokens=std::vector<llama_token>;
double ms(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
int fail(std::string_view reason) {
    std::cerr << "reference_error: " << reason << '\n';
    return 6;
}
bool positive(std::string_view arg,int& result) {
    const auto [end,code]=std::from_chars(arg.data(),arg.data()+arg.size(),result);
    return code==std::errc{} && end==arg.data()+arg.size() && result>=1 && result<=8;
}
void ids(const Tokens& out) {
    std::cout << '[';
    for (std::size_t i=0;i<out.size();++i) {
        if (i) std::cout << ',';
        std::cout << out[i];
    }
    std::cout << ']';
}
void hex(const std::string& value) {
    constexpr std::string_view digits="0123456789abcdef";
    std::cout << '"';
    for (char c:value) {
        const auto v=static_cast<unsigned char>(c);
        std::cout << digits[v>>4] << digits[v&15U];
    }
    std::cout << '"';
}
bool append(const llama_vocab* vocab,llama_token token,std::string& out) {
    std::array<char,4096> piece{};
    const auto n=llama_token_to_piece(vocab,token,piece.data(),static_cast<int>(piece.size()),0,false);
    if (n<0 || static_cast<std::size_t>(n)>piece.size()) return false;
    out.append(piece.data(),static_cast<std::size_t>(n));
    return true;
}
Tokens tokenize(const llama_vocab* vocab,std::string_view input,bool special) {
    Tokens ids(128);
    const auto size=llama_tokenize(vocab,input.data(),static_cast<int>(input.size()),ids.data(),
                                   static_cast<int>(ids.size()),special,special);
    if (size<1 || static_cast<std::size_t>(size)>ids.size()) return {};
    ids.resize(static_cast<std::size_t>(size));
    return ids;
}
llama_token choose(llama_context* ctx,int32_t count) {
    const auto* x=llama_get_logits_ith(ctx,-1);
    if (!x || count<1) return -1;
    llama_token best=-1;
    float largest=0.F;
    for (llama_token i=0;i<count;++i) {
        const float candidate=x[i];
        if (!std::isfinite(candidate)) return -1;
        if (best<0 || candidate>largest) {largest=candidate;best=i;}
    }
    return best;
}
struct Scope final {
    Scope() {llama_backend_init();}
    ~Scope() {llama_backend_free();}
};
struct Batch final {
    llama_batch value=llama_batch_init(1,0,1);
    ~Batch() {llama_batch_free(value);}
    bool feed(llama_context* ctx,llama_token token,int position,bool logits) {
        auto& b=value;
        b.n_tokens=1;
        b.token[0]=token;
        b.pos[0]=position;
        b.n_seq_id[0]=1;
        b.seq_id[0][0]=0;
        b.logits[0]=logits;
        return llama_decode(ctx,b)==0;
    }
};
}

int main(int argc,char** argv) {
    int steps=0;
    if (argc!=3 || !positive(argv[2],steps)) return fail("invalid_arguments");
    std::array<char,4097> prompt{};
    const auto bytes=std::fread(prompt.data(),1,prompt.size(),stdin);
    if (!bytes || bytes==prompt.size() || std::ferror(stdin)) return fail("invalid_prompt_size");
    const auto start=Clock::now();
    const Scope backend;
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;mp.use_extra_bufts=false;
    const std::unique_ptr<llama_model,decltype(&llama_model_free)>
        model(llama_model_load_from_file(argv[1],mp),llama_model_free);
    if (!model) return fail("model_open_failed");
    const auto* vocab=llama_model_get_vocab(model.get());
    if (!vocab) return fail("missing_vocabulary");
    const auto prefix=tokenize(vocab,{prompt.data(),bytes},false);
    const auto public_prefix=tokenize(vocab,{prompt.data(),bytes},true);
    if (prefix.empty() || prefix.size()+static_cast<unsigned>(steps)>128) return fail("invalid_prefix");
    auto cp=llama_context_default_params();
    cp.n_ctx=128;cp.n_batch=1;cp.n_ubatch=1;cp.n_seq_max=1;cp.n_threads=1;cp.n_threads_batch=1;
    cp.type_k=GGML_TYPE_F32;cp.type_v=GGML_TYPE_F32;
    cp.offload_kqv=false;cp.op_offload=false;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
    const std::unique_ptr<llama_context,decltype(&llama_free)>
        ctx(llama_init_from_model(model.get(),cp),llama_free);
    if (!ctx) return fail("context_failed");
    const double startup=ms(start);
    Batch batch;
    Tokens generated,eog;
    const auto begin_prefill=Clock::now();
    int position=0;
    for (const auto token:prefix) {
        if (!batch.feed(ctx.get(),token,position,std::size_t(position+1)==prefix.size()))
            return fail("prefill_decode_failed");
        ++position;
    }
    llama_synchronize(ctx.get());
    const auto first=choose(ctx.get(),llama_vocab_n_tokens(vocab));
    if (first<0) return fail("invalid_logits");
    const double prefill=ms(begin_prefill);
    generated.push_back(first);
    const auto begin_decode=Clock::now();
    for (int i=1;i<steps;++i) {
        if (!batch.feed(ctx.get(),generated.back(),position++,true)) return fail("token_decode_failed");
        llama_synchronize(ctx.get());
        const auto t=choose(ctx.get(),llama_vocab_n_tokens(vocab));
        if (t<0) return fail("invalid_logits");
        generated.push_back(t);
    }
    const double decode=ms(begin_decode);
    std::string rendered;
    for (const auto token:generated) {
        if (llama_vocab_is_eog(vocab,token)) eog.push_back(token);
        if (!append(vocab,token,rendered)) return fail("render_failed");
    }
    std::cout << "{\"event\":\"result\",\"backend\":\"cpu\",\"kv\":\"f32\",\"mode\":\"raw_fixed_length\","
                 "\"threads\":1,\"requested_context\":128,\"context\":"
              << llama_n_ctx(ctx.get()) << ",\"prefill_positions\":" << prefix.size()
              << ",\"decode_positions\":" << steps-1 << ",\"startup_ms\":" << startup
              << ",\"prefill_select_ms\":" << prefill << ",\"decode_select_ms\":" << decode
              << ",\"input_ids\":";
    ids(prefix);
    std::cout << ",\"public_input_ids\":";
    ids(public_prefix);
    std::cout << ",\"ids\":";
    ids(generated);
    std::cout << ",\"eog_ids\":";
    ids(eog);
    std::cout << ",\"bytes_hex\":";
    hex(rendered);
    std::cout << "}\n";
}
