#include "titan/completion.hpp"
#include "../assertions.hpp"

#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

namespace api=titan::completion::v1;
namespace nx=nexus::next::v1;
namespace wt=titan::weights::v1;
namespace numbers=titan::numeric::v1;

int main(int argc,char** argv) {
    if (argc!=2) return 2;
    auto store=wt::Store::open(argv[1],wt::Options{257});
    CHECK(store);
    api::Options options;
    auto call=[&](std::stop_token stop={}){return api::generate(*store,"X",3,options,stop);};
    const auto failed=[&](const api::Result& r,std::string_view why) {
        CHECK(!r && api::reason(r.error())==why && !store->stats().live);
    };
    failed(api::generate(wt::Store{},"X",3),"store_closed");
    failed(api::generate(*store,"X",0),"invalid_request");
    failed(api::generate(*store,"X",257),"invalid_request");
    failed(api::generate(*store,"",3),"invalid_prompt");
    failed(api::generate(*store,"\xff",3),"invalid_utf8");
    failed(api::generate(*store,std::string_view("x\0x",3),3),"invalid_prompt");
    failed(api::generate(*store,"XXXX",5),"context_exceeded");
    options.bytes=1;
    failed(call(),"budget_exhausted");
    options.bytes=1024*1024;
    std::stop_source stop;
    stop.request_stop();
    failed(call(stop.get_token()),"cancelled");
    CHECK(!store->stats().peak);
    for (auto policy:{nx::TextBuffer::estimate,nx::TextBuffer::small,nx::TextBuffer::estimate}) {
        options.policy=policy;
        for (auto step:{numbers::ordered,numbers::fused,numbers::ordered}) {
            options.reduce=step;
            auto r=call();
            CHECK(r && r->output=="AAA" && !r->stopped && r->input_tokens==3);
            CHECK(r->ids==std::vector<std::uint32_t>{260,260,260});
            CHECK(r->kv_bytes==8*5*2 && r->workspace_bound_bytes>0);
            CHECK(!store->stats().slots && !store->stats().live && store->stats().peak<=257);
        }
    }
    std::cout<<"S4 C01 checks="<<test::checks<<" PASS\n";
}
