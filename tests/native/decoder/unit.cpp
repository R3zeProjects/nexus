#include "../numeric/fixture.hpp"
#include "titan/decoder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <thread>

namespace {
using namespace sample;
using namespace titan::decoder::v1;
using E=Error;
using IDs=std::vector<W>;
using Floats=std::vector<float>;

enum class Case {
    ordinary, alternate, extension, odd_heads, bad_groups, incorrect_rope, bad_epsilon,
    bad_base, wrong_type, missing_field, missing_tensor, extra_tensor, shape, unsupported,
    tie, nonfinite, bad_tokens, high_layers, overflow
};

std::shared_ptr<Source> image(Case example=Case::ordinary) {
    Writer w,data;
    const auto flag=[&](Case which){ return W(example==which); };
    const U fields=11+flag(Case::extension)-flag(Case::missing_field);
    const U tensors=12+flag(Case::extra_tensor)-flag(Case::missing_tensor);
    w.head(tensors,fields);
    if (example==Case::alternate) {
        w.raw.resize(w.raw.size()-13);
        w.text("gpt2");
    }
    auto integer=[&](V name,W v) {
        w.text(name); w.put(W{4}); w.put(v);
    };
    auto decimal=[&](V name,float v){
        w.text(name); w.put(W{6}); w.put(v);
    };
    integer("llama.context_length",8);
    integer("llama.embedding_length",4);
    integer("llama.block_count",example==Case::high_layers?129:1);
    integer("llama.attention.head_count",example==Case::odd_heads?3:2);
    integer("llama.attention.head_count_kv",example==Case::bad_groups?3:1);
    integer("llama.rope.dimension_count",example==Case::incorrect_rope?1:2);
    if (example==Case::wrong_type) decimal("llama.feed_forward_length",8);
    else if (example!=Case::missing_field) integer("llama.feed_forward_length",8);
    decimal("llama.attention.layer_norm_rms_epsilon",example==Case::bad_epsilon?0.F:1.e-5F);
    decimal("llama.rope.freq_base",example==Case::bad_base?std::numeric_limits<float>::infinity():10000.F);
    w.text("tokenizer.ggml.tokens"); w.put(W{9});
    if (example==Case::bad_tokens) {
        w.put(W{4}); w.put(U{5}); for (W i=0;i<5;++i) w.put(i);
    } else {
        w.put(W{8}); w.put(U{5});
        for (V piece:{"a","b","c","d","e"}) w.text(piece);
    }
    if (example==Case::extension) integer("llama.rope.scaling.factor",2);
    W index=0;
    auto tensor=[&](V name,U cols,U rows){
        data.align();
        w.text(name);
        w.put(W(rows==1?1:2)); w.put(cols);
        if (rows>1) w.put(rows);
        w.put(W(example==Case::unsupported && index==2?24:0)); w.put(U(data.raw.size()));
        for (U j=0;j<cols*rows;++j) {
            float v=rows==1 ? 1.F : float(int((j*7+index*3)%13)-6)/8;
            if (index==2) {
                if (example==Case::tie) v=0;
                if (example==Case::nonfinite) v=std::numeric_limits<float>::infinity();
            }
            if (index==1 && example==Case::overflow) v=std::numeric_limits<float>::max();
            if (example==Case::unsupported && index==2) data.put(std::int8_t{0});
            else data.put(v);
        }
        ++index;
    };
    tensor("token_embd.weight",4,5); tensor("output_norm.weight",4,1); tensor("output.weight",4,5);
    tensor("blk.0.attn_norm.weight",4,1); tensor("blk.0.attn_q.weight",4,4);
    tensor("blk.0.attn_k.weight",4,example==Case::shape?3:2); tensor("blk.0.attn_v.weight",4,2);
    tensor("blk.0.attn_output.weight",4,4); tensor("blk.0.ffn_norm.weight",4,1);
    tensor("blk.0.ffn_gate.weight",4,8); tensor("blk.0.ffn_up.weight",4,8);
    if (example!=Case::missing_tensor) tensor("blk.0.ffn_down.weight",8,4);
    if (example==Case::extra_tensor) tensor("blk.0.attn_k.bias",2,1);
    w.align();
    for (auto b:data.raw) w.raw.push_back(b);
    return std::make_shared<Source>(std::move(w.raw));
}

void fail(const Result& result,E why) {
    CHECK(!result && result.error().code==why && !reason(result.error()).empty());
}
void close(const Result& r, const IDs& ids, const Floats& logits) {
    CHECK(r && r->ids==ids && r->logits.size()==logits.size());
    for (U i=0;i<logits.size();++i)
        CHECK(std::abs(r->logits[i]-logits[i])<=5.e-5F+1.e-5F*std::abs(logits[i]));
}

void reference() {
    auto s=open(image(),257);
    auto r=run(s,IDs{1,4},3);
    close(r,{0,3,0},{1.819400072F,1.273614168F,.727828383F,-1.124064565F,-.853441894F});
    CHECK(r->kv_bytes==64 && r->workspace_bound_bytes==4*(64+48+10+256)+8*4);
    CHECK(s.stats().live==0 && s.stats().slots==0);
    close(run(s,IDs{0},1),{0},{.697895885F,.053090937F,-.591714025F,-.299167156F,.171026632F});
}

void replace() {
    Floats prev;
    for (U cap:{4U,17U,257U,1048576U}) {
        auto s=open(image(),cap);
        Options opts;
        auto call=[&]{return run(s,IDs{0,2,3},4,opts);};
        for (auto step:{num::ordered,num::fused,num::ordered}) {
            opts.reduce=step;
            auto r=call();
            close(r,{0,3,0,3},{-.637996912F,-.695845366F,-.753693819F,1.663598299F,.785239041F});
            CHECK(prev.empty() || prev==r->logits);
            prev=r->logits;
            CHECK(!s.stats().live && s.stats().peak<=cap);
        }
    }
}

void arguments() {
    auto s=open(image(),128);
    fail(run(wt::Store{},IDs{1},1),E::store_closed);
    fail(run(s,{},1),E::invalid_request);
    fail(run(s,IDs{1},0),E::invalid_request);
    fail(run(s,IDs{1},257),E::invalid_request);
    fail(run(s,IDs(4097),1),E::invalid_request);
    fail(run(s,IDs{5},1),E::invalid_id);
    fail(run(s,IDs{0,4,UINT32_MAX},1),E::invalid_id);
    CHECK(!s.stats().peak && run(s,IDs{0,4},1));
}

void budget() {
    auto s=open(image(),257);
    const IDs ids{4,4};
    fail(run(s,ids,7),E::context_exceeded);
    fail(run(s,ids,6,{0}),E::invalid_limits);
    fail(run(s,ids,6,{max_budget+1}),E::invalid_limits);
    fail(run(s,ids,6,{max_budget,nullptr}),E::invalid_limits);
    constexpr U bytes=8*7*2+4*(64+48+10+256)+8*7;
    fail(run(s,ids,6,{bytes-1}),E::budget_exhausted);
    CHECK(!s.stats().peak);
    auto r=run(s,ids,6,{bytes});
    close(r,{4,4,4,4,4,4},{.464303017F,.161338955F,-.141625136F,-.906753540F,.549154818F});
    CHECK(r->kv_bytes+r->workspace_bound_bytes==bytes);
}

void schema() {
    auto check=[](Case which,E error){
        auto s=open(image(which),128);
        fail(run(s,IDs{0},1),error);
        CHECK(!s.stats().peak);
    };
    check(Case::alternate,E::unsupported_architecture);
    check(Case::extension,E::unsupported_feature);
    for (auto c:{Case::odd_heads,Case::bad_groups,Case::incorrect_rope,Case::bad_epsilon,Case::bad_base,
                 Case::wrong_type,Case::missing_field,Case::bad_tokens,Case::high_layers})
        check(c,E::invalid_metadata);
}

void geometry() {
    for (auto c:{Case::missing_tensor,Case::extra_tensor,Case::shape,Case::unsupported}) {
        auto s=open(image(c),128);
        fail(run(s,IDs{0},1),c==Case::unsupported ? E::unsupported_layout : E::invalid_tensor);
        CHECK(!s.stats().peak);
    }
    auto s=open(image(),3);
    auto r=run(s,IDs{0},1);
    fail(r,E::numeric);
    CHECK(reason(r.error())=="window_too_small");
}

void numbers() {
    auto s=open(image(Case::tie),128);
    close(run(s,IDs{2,2},3),{0,0,0},Floats(5));
    auto bad=open(image(Case::nonfinite),128);
    auto r=run(bad,IDs{0},1);
    fail(r,E::numeric);
    CHECK(reason(r.error())=="nonfinite_weight" && !bad.stats().live);
    fail(run(open(image(Case::overflow),128),IDs{0},1),E::arithmetic);
}

void recovery() {
    auto src=image();
    auto s=open(src,1024);
    std::stop_source stop;
    src->stop=&stop;
    fail(run(s,IDs{1},1,{},stop.get_token()),E::cancelled);
    src->stop=nullptr;
    fail(run(s,IDs{1},1,{},stop.get_token()),E::cancelled);
    src->fault=cc::Error::short_read;
    auto r=run(s,IDs{0},2);
    fail(r,E::numeric);
    CHECK(reason(r.error())=="short_read" && !s.stats().live);
    src->fault=cc::Error::ok;
    auto after=run(s,IDs{1,4},3);
    CHECK(after && after->ids==IDs{0,3,0} && !s.stats().live && !s.stats().slots);
}

void threads() {
    auto s=open(image(),65536);
    std::array<IDs,4> answers;
    std::array<std::jthread,4> workers;
    for (U i=0;i<4;++i) workers[i]=std::jthread([&,i] {
        for (int n=0;n<8;++n) {
            auto r=run(s,IDs{1,4},3);
            if (!r || r->ids!=IDs{0,3,0}) return;
        }
        answers[i]={0,3,0};
    });
    for (auto& t:workers) t.join();
    for (auto& answer:answers) CHECK(answer==IDs{0,3,0});
    CHECK(!s.stats().live && !s.stats().slots);
}

void stop_token_id() {
    auto s=open(image(),257);
    Options opt;
    opt.stop_id=5;
    fail(run(s,IDs{1,4},3,opt),E::invalid_id);
    CHECK(!s.stats().peak);
    opt.stop_id=0;
    auto first=run(s,IDs{1,4},3,opt);
    CHECK(first && first->stopped && first->ids.empty() && first->logits.size()==5);
    opt.stop_id=3;
    auto second=run(s,IDs{1,4},3,opt);
    CHECK(second && second->stopped && second->ids==IDs{0} && second->logits.size()==5);
    auto regular=run(s,IDs{1,4},3);
    CHECK(regular && !regular->stopped && regular->ids==IDs{0,3,0} && !s.stats().live);
}

void execute(int id) {
    switch (id) {
    case 1: reference(); break;
    case 2: replace(); break;
    case 3: arguments(); break;
    case 4: budget(); break;
    case 5: schema(); break;
    case 6: geometry(); break;
    case 7: numbers(); break;
    case 8: recovery(); break;
    case 9: threads(); break;
    case 10: stop_token_id(); break;
    default: CHECK(false);
    }
}
} // namespace
int main(int argc,char** argv) { return test::run(argc,argv,10,execute); }
