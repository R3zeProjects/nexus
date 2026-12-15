#include "titan/qwen4_hc_init_service.hpp"

#include "nexus_next/wire.hpp"
#include "titan/qwen4_hc_init.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <new>
#include <optional>
#include <string>

namespace titan::qwen4::hc::v1 {
namespace {
namespace wire=nexus::next::v1::wire;
using View=std::string_view;

template<class T> bool decimal(View text,T& out) noexcept {
    if (text.empty() || (text.size()>1 && text.front()=='0')) return false;
    const auto end=text.data()+text.size();
    const auto [p,ec]=std::from_chars(text.data(),end,out);
    return p==end && ec==std::errc{};
}
struct Request final {
    std::optional<Id> token;
    Count window{},weight{};
    bool bits{};
};
std::optional<Request> parse(int argc,char** argv) noexcept {
    if (argc<5 || argc>10 || View(argv[2]).empty()) return {};
    Request r;
    for (int i=3;i<argc;++i) {
        const View key(argv[i]);
        if (key=="--bits" && !r.bits) {
            r.bits=true;
            continue;
        }
        if (++i==argc) return {};
        const View value(argv[i]);
        if (key=="--id" && !r.token) {
            Id token{};
            if (!decimal(value,token)) return {};
            r.token=token;
        } else if (key=="--window-bytes" && !r.window) {
            if (!decimal(value,r.window) || !r.window || r.window>wt::max_bytes) return {};
        } else if (key=="--weight-bytes" && !r.weight) {
            if (!decimal(value,r.weight) || !r.weight) return {};
        } else return {};
    }
    if (!r.token) return {};
    if (!r.window) r.window=wt::default_bytes;
    if (!r.weight) r.weight=embedding_bytes;
    return r;
}
void number(std::string& frame,View key,Count n) {
    frame.append(",\"").append(key).append("\":").append(std::to_string(n));
}
int reject(std::streambuf& out,View why) {
    std::string frame{R"({"event":"error","reason":")"};
    frame.append(why).append("\"}");
    wire::publish(out,frame);
    return why=="internal_error"?5:6;
}
} // namespace

int once(std::streambuf& out,int argc,char** argv) {
    const auto r=parse(argc,argv);
    if (!r) {
        wire::publish(out,R"({"event":"fatal","reason":"invalid_arguments"})");
        return 2;
    }
    try {
        auto store=wt::Store::open(argv[2],{r->window,1});
        if (!store) return reject(out,wt::reason(store.error()));
        const auto seed=initialize(*store,*r->token,r->weight);
        if (!seed) return reject(out,seed.error());
        const auto stats=store->stats();
        const auto peak=std::min(embedding_bytes,r->window/block_bytes*block_bytes);
        if (stats.live || stats.slots || stats.peak!=peak || seed->hidden.size()!=hidden_values ||
            seed->payload_bytes!=embedding_bytes || !seed->windows)
            return reject(out,"internal_error");
        std::string frame{R"({"event":"result","protocol":"titan-qwen4-hc-init/1","generation":false,)"};
        frame.append(R"("backend":"cpu","hidden_scope":"before_layer_0","layout":"stream_major")");
        number(frame,"id",*r->token);
        number(frame,"streams",streams);
        number(frame,"width",width);
        number(frame,"weight_bytes",r->weight);
        number(frame,"window_bytes",r->window);
        number(frame,"payload_bytes",seed->payload_bytes);
        number(frame,"windows",seed->windows);
        number(frame,"peak_payload_bytes",stats.peak);
        number(frame,"live_payload_bytes",stats.live);
        if (r->bits) {
            frame.append(",\"hidden_u32\":[");
            for (std::size_t i=0;i<seed->hidden.size();++i) {
                if (i) frame.push_back(',');
                frame.append(std::to_string(std::bit_cast<std::uint32_t>(seed->hidden[i])));
            }
            frame.push_back(']');
        }
        frame.push_back('}');
        if (frame.size()>=wire::max_line) return reject(out,"internal_error");
        if (const auto ok=store->verify();!ok) return reject(out,wt::reason(ok.error()));
        store->reset();
        wire::publish(out,frame);
        return 0;
    } catch (const std::bad_alloc&) {
        return reject(out,"allocation_failed");
    }
}
} // namespace titan::qwen4::hc::v1
