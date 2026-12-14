// Public control contract, before implementation. Never exercises an old worker.
#include "titan/control.hpp"
#include <array>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/wait.h>

namespace {
namespace api=titan::control::v1;
namespace wire=nexus::next::v1::wire;
using Op=nexus::next::v1::session::Operation;
using namespace std::string_view_literals;

int checks=0;
void check(bool value,int line) {
    ++checks;
    if (!value) throw std::runtime_error("control contract at line "+std::to_string(line));
}
#define EXPECT(...) check(static_cast<bool>((__VA_ARGS__)),__LINE__)

void rejects(std::string_view input,wire::Reject expected=wire::Reject::invalid_json) {
    const auto request=api::parse(input);
    EXPECT(!request && request.error()==expected);
}

void ids() {
    auto first=api::parse(R"({"op":"status","id":0})");
    EXPECT(first && first->id && *first->id==0 && first->op=="status");
    auto last=api::parse(" \t{\"id\":18446744073709551615, \"op\" : \"reset\"}\r");
    EXPECT(last && last->id && *last->id==std::numeric_limits<std::uint64_t>::max());
    auto absent=api::parse(R"({"op":"quit"})");
    EXPECT(absent && !absent->id);
    for (auto v:{"-1","-0","+1","01","0.1","1e2","0xff","null","false","\"42\"","[]","{}","18446744073709551616"})
        rejects(std::string{"{\"op\":\"status\",\"id\":"}+v+"}",wire::Reject::invalid_id);
}

void strings() {
    EXPECT(api::parse(R"({"op":"generate","prompt":"вопрос 你好 \n\r\t\b\f\/\\\" \uD834\uDD1E"})"));
    EXPECT(api::parse(R"({"model":"folder name/model.gguf","op":"load_model"})"));
    EXPECT(api::parse(R"({"model":"","op":"open_gguf"})"));
    for (auto bytes:{"\x01","\x7f\x80","\xc0\x80","\xc1\xbf","\xe0\x80\x80","\xed\xa0\x80",
                     "\xf0\x80\x80\x80","\xf4\x90\x80\x80","\xf5\x80\x80\x80","\xf0\x90",
                     "\xc2","\xe2\x82",R"(\uD800)",R"(\uDC00)",R"(\uD800\u0041)",R"(\uHi00)",R"(\x01)","\\"})
        rejects(std::string{"{\"op\":\"generate\",\"prompt\":\""}+bytes+"\"}");
    for (auto bytes:{"\x7f","\xc2\x80","\xdf\xbf","\xe0\xa0\x80","\xed\x9f\xbf","\xee\x80\x80",
                     "\xef\xbf\xbf","\xf0\x90\x80\x80","\xf4\x8f\xbf\xbf",R"(\u0000)",R"(\uDBFF\uDFFF)"})
        EXPECT(api::parse(std::string{"{\"op\":\"generate\",\"prompt\":\""}+bytes+"\"}"));
}

void shapes() {
    for (auto line:{""," ", "{}", "[]", "true", "{", R"({"op":"quit","prompt":"x"})",
                   R"({"op":"bad op"})",R"({"op":"Status"})",R"({"op":"_status"})",R"({"op":0})",
                   R"({"id":0})",R"({"op":"status"}null)",R"({"op":"status",})",R"({"op":"status","op":"quit"})",
                   R"({"op":"quit","id":1,"id":2})",R"({"op":"reset","ignored":true})",
                   R"({"op":"generate","prompt":[]})",R"({"op":"generate","model":"x"})",
                   R"({"op":"open_gguf","prompt":"x"})",R"({"op":"audit_snapshots","model":"x"})",
                   R"({"op":"generate","prompt":"x","prompt":"y"})",R"({"op":"st\u0061tus"})",
                   R"({"op":"status"}{"op":"reset"})"})
        rejects(line);
    EXPECT(api::parse("{\"op\":\""+std::string(48,'x')+"\"}"));
    rejects("{\"op\":\""+std::string(49,'x')+"\"}");
}

void limits() {
    constexpr auto max=std::numeric_limits<std::uint64_t>::max();
    constexpr api::Counters full{max,max};
    constexpr api::Counters edge{max-1,max-1};
    EXPECT(api::advance(Op::status,edge)==api::Counters{max-1,max});
    EXPECT(api::advance(Op::reset,edge)==api::Counters{max,0});
    for (auto action:{Op::status,Op::reset}) {
        auto updated=api::advance(action,full);
        EXPECT(!updated && updated.error()==api::Failure::counter_exhausted && full==api::Counters{max,max});
    }
    for (auto action:{Op::generate,Op::audit}) {
        auto updated=api::advance(action,edge);
        EXPECT(!updated && updated.error()==api::Failure::not_implemented);
    }
    EXPECT(!api::advance(Op::unknown,edge));
    EXPECT(!api::advance(Op::invalid,edge));
}

void routes() {
    const std::string input="{\"op\":\"status\"}\n{\"op\":\"reset\",\"id\":1}\n{\"op\":\"status\"}\n";
    std::string previous;
    for (auto mode:{api::Profile::direct,api::Profile::staged,api::Profile::direct}) {
        std::stringbuf in{input},out;
        api::serve(in,out,mode);
        const auto text=out.str();
        EXPECT(text.find("\"event\":\"service\"")!=std::string::npos);
        EXPECT(text.find("\"epoch\":1,\"statuses\":0")!=std::string::npos);
        EXPECT(text.find("\"epoch\":1,\"statuses\":1")!=std::string::npos);
        const auto replies=text.substr(text.find('\n')+1);
        EXPECT(previous.empty() || previous==replies);
        previous=replies;
    }
}

class Fault final:public std::streambuf {
public:
    int attempts=0;
protected:
    int_type underflow() override {++attempts;throw std::runtime_error("not-public");}
    std::streamsize xsputn(const char *,std::streamsize) override {++attempts;return 0;}
};
// At every publish there must be no live or unreaped child of this test process.
// This does not depend on optional CONFIG_PROC_CHILDREN or tracing privileges.
class Observed final : public std::stringbuf {
public:
    int calls{};
    int sync() override {
        int status{};
        ++calls;
        if (::waitpid(-1, &status, WNOHANG) != -1 || errno != ECHILD) return -1;
        return std::stringbuf::sync();
    }
};
void channels() {
    for (auto mode:{api::Profile::direct,api::Profile::staged}) {
        Observed observed;
        std::stringbuf messages{"{\"op\":\"status\"}\n{\"op\":\"generate\"}\n{\"op\":\"open_gguf\"}\n{\"op\":\"reset\"}\n"};
        api::serve(messages,observed,mode);
        EXPECT(observed.calls==5);
        Fault no_write;
        std::stringbuf good_in{"{\"op\":\"status\"}\n"};
        try {api::serve(good_in,no_write,mode);EXPECT(false);}
        catch(wire::Closed why) {EXPECT(why==wire::Closed::output && no_write.attempts==1);}
        Fault no_read;
        std::stringbuf good_out;
        try {api::serve(no_read,good_out,mode);EXPECT(false);}
        catch(wire::Closed why) {EXPECT(why==wire::Closed::input && no_read.attempts==1);}
        EXPECT(good_out.str().find("not-public")==std::string::npos);
    }
}
} // namespace

int main(int argc,char** argv) {
    if (argc!=2) return 2;
    constexpr std::array groups{&ids,&strings,&shapes,&limits,&routes,&channels};
    const std::string_view n=argv[1];
    if(n.size()!=1 || n.front()<'1' || n.front()>'6') return 2;
    try {
        groups[static_cast<std::size_t>(n.front()-'1')]();
        std::cout<<"control group="<<n<<" checks="<<checks<<" PASS\n";
        return checks>0 ? 0 : 1;
    } catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
