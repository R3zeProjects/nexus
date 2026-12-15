#include "../numeric/fixture.hpp"
#include "titan/qwen4_hc_init.hpp"

#include <algorithm>
#include <cfenv>
#include <string>

namespace {
using namespace sample;
namespace hc=titan::qwen4::hc::v1;
constexpr U rows=5, block_values=256, blocks=hc::width/block_values;
enum class Alter {
    none, wrong_arch, wrong_hc, wrong_pre, wrong_vocab_type, wrong_vocab_count,
    no_embedding, wrong_rank, wrong_width, wrong_type, folded, scaled, zero_scale, extra_tensor
};

std::array<W,2> group_factors(U row,U block,U group) {
    return {W(1+(row*13+block*7+group*9)%63),W((row*11+block*31+group*5)%64)};
}
W code(U row,U block,U group,U i) {
    return W((row*3+block*5+group*7+i*13)%32);
}
struct Number final {std::uint16_t bits;float value;};
Number step(U row,U block) {
    if (row==0 && block==0) return {0x8000,-0.F};
    if (row==4 && block==7) return {0x0001,0x1p-24F};
    return {0x3800,0.5F};
}
Number offset(U row,U block) {
    if (row==0 && block==0) return {0,0.F};
    return {0x3400,0.25F};
}
void packed_row(Writer& w,U row) {
    for (U block=0;block<blocks;++block) {
        w.put(step(row,block).bits);
        w.put(offset(row,block).bits);
        std::array<B,12> params{};
        std::array<B,32> high{};
        std::array<B,128> low{};
        for (U g=0;g<8;++g) {
            const auto [s,m]=group_factors(row,block,g);
            if (g<4) {
                params[g]|=B(s);
                params[g+4]|=B(m);
            } else {
                params[g+4]=B((s&15)|(m&15)<<4);
                params[g-4]|=B((s>>4)<<6);
                params[g]|=B((m>>4)<<6);
            }
            for (U i=0;i<32;++i) {
                const auto q=code(row,block,g,i);
                high[i]|=B((q>>4)<<g);
                low[(g/2)*32+i]|=B((q&15)<<(4*(g%2)));
            }
        }
        for (auto fields:{std::span<const B>(params),std::span<const B>(high),std::span<const B>(low)})
            w.raw.insert(w.raw.end(),fields.begin(),fields.end());
    }
}

struct Access final {U at,len;};
class Input final : public cc::SourceV1 {
    Bytes raw_;
    U data_start_{};
public:
    bool armed=false;
    U reads{};
    mutable U verifications{};
    U fault_at{}, cancel_at{}, changed_at_verify{}, cancel_at_verify{},
      down_at_verify{}, bad_byte{};
    std::array<Access,64> seen{};
    mutable std::stop_source stop;

    explicit Input(Alter a=Alter::none) {
        const bool extra=a==Alter::extra_tensor;
        const bool folded=a==Alter::folded;
        const bool scale=a==Alter::scaled || a==Alter::zero_scale;
        Writer w;
        w.put(W{0x46554747}); w.put(W{3}); w.put(U(extra ? 2 : 1)); w.put(U{6}+U(folded || scale));
        auto text=[&](V key,V value) {w.text(key);w.put(W{8});w.text(value);};
        auto word=[&](V key,W value) {w.text(key);w.put(W{4});w.put(value);};
        text("general.architecture",a==Alter::wrong_arch?"qwen2":"qwen4exp");
        word("qwen4exp.embedding_length",W(hc::width));
        word("qwen4exp.hyper_connection.count",a==Alter::wrong_hc ? 2 : 4);
        text("tokenizer.ggml.model","gpt2");
        text("tokenizer.ggml.pre",a==Alter::wrong_pre?"qwen2":"qwen4");
        w.text("tokenizer.ggml.tokens");w.put(W{9});w.put(W(a==Alter::wrong_vocab_type ? 4 : 8));
        const auto vocab=rows+U(a==Alter::wrong_vocab_count);
        w.put(vocab);
        for (U i=0;i<vocab;++i) {
            if (a==Alter::wrong_vocab_type) w.put(W(i));
            else w.text(std::to_string(i));
        }
        if (folded) word("prism.hadamard.version",1);
        if (scale) {
            w.text("qwen4exp.embedding_scale");w.put(W{6});w.put(a==Alter::scaled ? 2.F : 0.F);
        }

        const U width=a==Alter::wrong_width ? hc::width-block_values : hc::width;
        const W type=a==Alter::wrong_type ? 0 : 13;
        const U payload=rows*(type==0 ? 4*width : width/block_values*hc::block_bytes);
        w.text(a==Alter::no_embedding?"output.weight":"token_embd.weight");
        w.put(W(a==Alter::wrong_rank ? 3 : 2));w.put(width);w.put(rows);
        if (a==Alter::wrong_rank) w.put(U{1});
        w.put(type);w.put(U{0});
        if (extra) {
            w.text("token_embd.scale");w.put(W{1});w.put(U{1});w.put(W{0});w.put(payload);
        }
        w.align();
        data_start_=w.raw.size();
        if (width==hc::width && type==13) {
            for (U i=0;i<rows;++i) packed_row(w,i);
        } else {
            w.raw.resize(data_start_+payload);
        }
        if (extra) w.put(1.F);
        raw_=std::move(w.raw);
    }
    U extent() const noexcept override {return raw_.size();}
    cc::Error verify() const noexcept override {
        if (!armed) return cc::Error::ok;
        const U n=++verifications;
        if (n==cancel_at_verify) stop.request_stop();
        if (n==down_at_verify) CHECK(std::fesetround(FE_DOWNWARD)==0);
        return n==changed_at_verify?cc::Error::model_source_changed:cc::Error::ok;
    }
    cc::Error read(U at,std::span<B> out) noexcept override {
        if (!armed) return cc::Memory(raw_).read(at,out);
        CHECK(at>=data_start_ && reads<seen.size());
        const auto offset=at-data_start_;
        seen[reads++]={offset,out.size()};
        if (reads==fault_at) return cc::Error::short_read;
        if (reads==cancel_at) stop.request_stop();
        const auto e=cc::Memory(raw_).read(at,out);
        if (bad_byte && offset<=bad_byte && bad_byte-offset<out.size()) out[bad_byte-offset]=B{0x7c};
        return e;
    }
};

wt::Store attach(const std::shared_ptr<Input>& in,U window=hc::embedding_bytes) {
    auto s=wt::Store::attach(in,{window,1});
    CHECK(s);
    in->armed=true;
    return std::move(*s);
}
void free(const wt::Store& s) {CHECK(!s.stats().live && !s.stats().slots);}
void rejected(const hc::Result& r,V why) {CHECK(!r && r.error()==why);}
void compare(const hc::Initialized& run,U row) {
    CHECK(run.hidden.size()==hc::hidden_values && run.payload_bytes==hc::embedding_bytes);
    for (U c=0;c<hc::width;++c) {
        const U block=c/block_values, group=c%block_values/32;
        const auto [s,m]=group_factors(row,block,group);
        const float y=step(row,block).value*float(s)*float(code(row,block,group,c%32))-
            offset(row,block).value*float(m);
        for (U i=0;i<hc::streams;++i) CHECK(std::bit_cast<W>(run.hidden[i*hc::width+c])==std::bit_cast<W>(y));
    }
}
void windows() {
    for (U cap:{176U,351U,352U,527U,528U,1407U,1408U,1048576U}) {
        for (hc::Id id:{0U,2U,4U}) {
            auto in=std::make_shared<Input>();
            auto store=attach(in,cap);
            const auto result=hc::initialize(store,id);
            CHECK(result);
            compare(*result,id);
            const auto step=std::min(hc::embedding_bytes,cap/hc::block_bytes*hc::block_bytes);
            const auto need=(hc::embedding_bytes+step-1)/step;
            CHECK(result->windows==need && in->reads==need);
            for (U i=0;i<need;++i) {
                const auto a=in->seen[i];
                CHECK(a.at==id*hc::embedding_bytes+i*step && a.len==std::min(step,hc::embedding_bytes-i*step));
            }
            CHECK(store.stats().peak==step);
            free(store);
            store.reset();
            compare(*result,id);
        }
    }
}
void rejects() {
    rejected(hc::initialize(wt::Store{},1),"store_closed");
    for (auto change:{Alter::wrong_arch,Alter::wrong_pre,Alter::wrong_hc,Alter::wrong_vocab_type}) {
        auto input=std::make_shared<Input>(change);
        auto s=attach(input);
        rejected(hc::initialize(s,1),"unsupported_qwen4_hc_profile");
        CHECK(!input->reads);free(s);
    }
    for (auto change:{Alter::no_embedding,Alter::wrong_width,Alter::wrong_rank,Alter::wrong_type,Alter::wrong_vocab_count}) {
        auto input=std::make_shared<Input>(change);
        auto s=attach(input);
        rejected(hc::initialize(s,1),"invalid_qwen4_embedding");
        CHECK(!input->reads);free(s);
    }
    for (auto change:{Alter::folded,Alter::scaled,Alter::extra_tensor}) {
        auto input=std::make_shared<Input>(change);
        auto s=attach(input);
        rejected(hc::initialize(s,1),"unsupported_qwen4_embedding_transform");
        CHECK(!input->reads);free(s);
    }
    auto input=std::make_shared<Input>(Alter::zero_scale);
    auto s=attach(input);
    rejected(hc::initialize(s,5),"invalid_id");
    rejected(hc::initialize(s,UINT32_MAX),"invalid_id");
    rejected(hc::initialize(s,0,hc::embedding_bytes-1),"weight_limit");
    rejected(hc::initialize(s,0,0),"weight_limit");
    const auto fenv=std::fegetround();
    CHECK(std::fesetround(FE_UPWARD)==0);
    rejected(hc::initialize(s,0),"floating_environment");
    CHECK(std::fesetround(fenv)==0);
    CHECK(!input->reads);
    const auto ok=hc::initialize(s,0,hc::embedding_bytes);
    CHECK(ok && input->reads==1);compare(*ok,0);free(s);
    input=std::make_shared<Input>();
    auto small=attach(input,hc::block_bytes-1);
    rejected(hc::initialize(small,1),"window_too_small");
    CHECK(!input->reads);free(small);
}
void failures() {
    for (const U where:{1U,5U,8U}) {
        auto input=std::make_shared<Input>();
        auto s=attach(input,hc::block_bytes);
        input->fault_at=where;
        rejected(hc::initialize(s,4),"short_read");
        CHECK(input->reads==where);free(s);
    }
    auto input=std::make_shared<Input>();
    auto s=attach(input,hc::block_bytes);
    input->bad_byte=3*hc::embedding_bytes+7*hc::block_bytes+1;
    const auto earlier=hc::initialize(s,2);
    CHECK(earlier);compare(*earlier,2);
    rejected(hc::initialize(s,3),"nonfinite_weight");free(s);
    // Verify failure after the final row window, not a failure of the last read.
    input->changed_at_verify=input->verifications+2*blocks+1;
    rejected(hc::initialize(s,4),"model_source_changed");free(s);
    const auto fenv=std::fegetround();
    input->down_at_verify=input->verifications+2*blocks+1;
    rejected(hc::initialize(s,4),"floating_environment");
    CHECK(std::fesetround(fenv)==0);free(s);
}
void cancellation() {
    for (const U at:{1U,8U,0U}) {
        auto input=std::make_shared<Input>();
        auto s=attach(input,hc::block_bytes);
        std::stop_source stopped;
        stopped.request_stop();
        rejected(hc::initialize(s,0,hc::embedding_bytes,stopped.get_token()),"cancelled");
        CHECK(!input->reads);
        input->cancel_at=at;
        if (!at) input->cancel_at_verify=2*blocks+1;
        rejected(hc::initialize(s,4,hc::embedding_bytes,input->stop.get_token()),"cancelled");
        CHECK(input->reads==(at ? at : blocks));free(s);
    }
    auto input=std::make_shared<Input>();
    auto s=attach(input,hc::block_bytes);
    auto held=s.read("token_embd.weight",{0,hc::block_bytes});
    CHECK(held);
    rejected(hc::initialize(s,4),"budget_exhausted");
    CHECK(s.stats().live==hc::block_bytes && input->reads==1);
    held->reset();free(s);
    const auto own=hc::initialize(s,4);
    CHECK(own);compare(*own,4);
}
void group(int id) {
    switch (id) {
    case 1:windows();break;case 2:rejects();break;case 3:failures();break;case 4:cancellation();break;
    default:CHECK(false);
    }
}
} // namespace
int main(int argc,char** argv) {return test::run(argc,argv,4,group);}
