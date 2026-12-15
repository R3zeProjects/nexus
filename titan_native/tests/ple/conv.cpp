#include "../numeric/fixture.hpp"
#include "titan/ple_conv.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace {
using namespace sample;
namespace p=titan::ple::v1;
constexpr auto channels=p::conv_channels,steps=p::conv_steps;

float weight(U c,U k) {
    constexpr std::array<float,4> pattern={0.25F,-0.5F,1.F,2.F};
    return (c%2 ? -1.F:1.F)*pattern[k];
}
std::shared_ptr<Source> fixture(V change={}) {
    Writer w;
    w.put(W{0x46554747});w.put(W{3});
    w.put(change=="bias"?U{2}:U{1});w.put(U{7});
    w.text("general.architecture");w.put(W{8});w.text(change=="arch"?"qwen2":"qwen4exp");
    auto number=[&](V k,W x){w.text(k);w.put(W{4});w.put(x);};
    number("qwen4exp.block_count",2);
    number("qwen4exp.embedding_length",change=="width"?1024:2048);
    number("qwen4exp.hyper_connection.count",change=="streams"?3:4);
    number("qwen4exp.ple.conv_kernel",change=="taps"?5:4);
    number("qwen4exp.ple.ngram_size",change=="dilation"?2:3);
    w.text("qwen4exp.ple.layers");w.put(W{9});w.put(W{5});w.put(U{1});w.put(std::int32_t(change=="layer"?0:1));
    w.text(change=="name"?"blk.1.other.weight":"blk.1.ple_conv1d.weight");w.put(W{2});
    w.put(change=="transpose"?U{8192}:U{4});w.put(change=="transpose"?U{4}:U{8192});
    w.put(change=="type"?W{1}:W{0});w.put(U{0});
    if (change=="bias") {
        w.text("blk.1.ple_conv1d.bias");w.put(W{1});w.put(U{1});w.put(W{0});w.put(U{p::conv_weight_bytes});
    }
    w.align();
    for (U c=0;c<channels;++c) {
        for (U k=0;k<4;++k) {
            if (c+1==channels && k==3 && change=="nan") w.put(std::numeric_limits<float>::quiet_NaN());
            else if (c+1==channels && k==3 && change=="overflow") w.put(std::numeric_limits<float>::max());
            else w.put(weight(c,k));
        }
    }
    if (change=="bias") w.put(0.F);
    return std::make_shared<Source>(std::move(w.raw));
}

void reject(const p::ConvResult& result,V why) { CHECK(!result && result.error()==why); }
void values() {
    const auto time=[](U t,U c){return float(std::int32_t((t*5+c)%19)-9)/8.F;};
    std::vector<float> input(channels),history(steps*channels);
    for (U c=0;c<channels;++c) {
        for (U t=0;t<steps;++t) history[t*channels+c]=time(t,c);
        input[c]=time(steps,c);
    }
    input[33]=-0.F;
    const auto old=history;
    for (const U cap:{U{37},U{p::conv_weight_bytes}}) {
        auto store=open(fixture(),cap);
        const auto r=p::convolve(store,input,history);
        CHECK(r && r->payload_bytes==p::conv_weight_bytes);
        CHECK(r->activated.size()==channels && r->history.size()==steps*channels);
        const auto per_window=cap/16;
        CHECK(r->windows==(channels+per_window-1)/per_window);
        CHECK(store.stats().peak==per_window*16 && !store.stats().live && !store.stats().slots);
        CHECK(history==old);
        CHECK(std::equal(old.begin()+channels,old.end(),r->history.begin()));
        CHECK(std::equal(input.begin(),input.end(),r->history.end()-channels));
        CHECK(std::signbit(r->history[(steps-1)*channels+33]));
        for (U c=0;c<channels;++c) {
            // Different weights and known history values isolate delayed taps and channels.
            const double sum=(c%2?-1.:1.)*
                (time(0,c)/4.-time(3,c)/2.+time(6,c)+input[c]*2.);
            const double expected=sum/(1.+std::exp(-sum));
            CHECK(std::abs(r->activated[c]-expected)<3.0e-7);
        }
    }
}

void admission() {
    std::vector<float> input(channels),history(steps*channels);
    auto store=open(fixture(),16);
    reject(p::convolve(store,{},history),"invalid_ple_normalized");
    reject(p::convolve(store,input,{}),"invalid_ple_conv_history");
    reject(p::convolve(store,input,std::span(history).subspan(1)),"invalid_ple_conv_history");
    reject(p::convolve(store,input,history,p::conv_weight_bytes-1),"weight_limit");
    input[0]=std::numeric_limits<float>::infinity();
    reject(p::convolve(store,input,history),"nonfinite_input");
    input[0]=0.F; history[channels]=std::numeric_limits<float>::quiet_NaN(); // non-tap slot
    reject(p::convolve(store,input,history),"nonfinite_input");
    history[channels]=0.F;
    CHECK(!store.stats().peak);
    for (V change:{"arch","width","streams","taps","dilation","layer","name","transpose","type","bias"}) {
        auto incompatible=open(fixture(change),16);
        reject(p::convolve(incompatible,input,history),"invalid_ple_conv");
        CHECK(!incompatible.stats().peak);
    }
    auto small=open(fixture(),15);
    reject(p::convolve(small,input,history),"window_too_small");
    CHECK(!small.stats().peak);
}

void failures() {
    std::vector<float> input(channels,2.F),history(steps*channels);
    for (const auto &[defect,why]:std::array<std::pair<V,V>,2>{{{"nan","nonfinite_weight"},
                                                               {"overflow","nonfinite_accumulator"}}}) {
        auto store=open(fixture(defect),2048);
        reject(p::convolve(store,input,history),why);
        CHECK(store.stats().peak==2048 && !store.stats().live && !store.stats().slots);
    }
    auto source=fixture();
    auto store=open(source,2048);
    std::stop_source stop;source->stop=&stop;
    reject(p::convolve(store,input,history,p::conv_weight_bytes,stop.get_token()),"cancelled");
    CHECK(!store.stats().live && !store.stats().slots);
    source->stop=nullptr;
    source->fault=cc::Error::model_file_io_error;
    reject(p::convolve(store,input,history),"model_file_io_error");
    CHECK(!store.stats().live && !store.stats().slots);
    source->fault=cc::Error::ok;
    const auto r=p::convolve(store,input,history);
    store.reset();
    CHECK(r && r->activated.size()==channels && r->history.back()==2.F);
    reject(p::convolve(store,input,history),"store_closed");
}

void group(int id) {
    switch (id) {
    case 1:values();break;case 2:admission();break;case 3:failures();break;default:CHECK(false);
    }
}
} // namespace
int main(int argc,char** argv) { return test::run(argc,argv,3,group); }
