#pragma once

#include "nexus_next/wire.hpp"
#include <nlohmann/json.hpp>
#include <vector>

namespace nexus::next::bridge {
namespace wire=::nexus::next::v1::wire;
using WireJson=nlohmann::json;
#ifdef NEXT_BITS
using WireReader=wire::Staged;
#else
using WireReader=wire::Direct;
#endif
static_assert(wire::ReaderV1<WireReader>);

inline void write_json(std::streambuf& target,const WireJson& value) {
    wire::publish(target,value.dump(-1,' ',false,WireJson::error_handler_t::replace));
}

template<class Service>
class JsonLines final:public wire::PortV1 {
    Service& service_;
    std::streambuf& out_;
    WireJson request_,response_;

    void send(WireJson& body) {
        if (const auto id=request_.find("id");id!=request_.end()) body["id"]=*id;
        write_json(out_,body);
    }
    void clear() {
        request_=nullptr;
        response_=nullptr;
    }
public:
    JsonLines(Service& service,std::streambuf& target):service_(service),out_(target) {}
    wire::Envelope decode(std::string_view line) override {
        request_=WireJson::parse(line.begin(),line.end(),nullptr,false);
        if (!request_.is_object()) return {};
        auto kind=wire::Id::missing;
        if (const auto id=request_.find("id");id!=request_.end()) {
            if (id->is_string()) kind=wire::Id::text;
            else if (id->is_number_unsigned()) kind=wire::Id::unsigned_integer;
            else if (id->is_number_integer()) kind=wire::Id::integer;
            else kind=wire::Id::invalid;
        }
        const auto op=request_.find("op");
        return {true,kind,op!=request_.end() && *op=="quit"};
    }
    void reject(wire::Reject error) override {
        clear();
        write_json(out_,{{"event","error"},{"reason",wire::message(error)}});
    }
    void execute(wire::Parts& stream) override {response_=service_.handle(request_,stream);}
    void delta(std::span<const std::uint8_t> bytes) override {
        WireJson body{{"event","delta"},{"bytes",std::vector<std::uint8_t>(bytes.begin(),bytes.end())}};
        send(body);
    }
    void terminal() override {
        send(response_);
        clear();
    }
};

template<class Service>
void native_worker(std::streambuf& input,std::streambuf& output,Service& service) {
    JsonLines<Service> channel{service,output};
    wire::serve<WireReader>(input,channel);
}
} // namespace nexus::next::bridge
