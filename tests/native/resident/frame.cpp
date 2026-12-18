#include "titan/session_frame.hpp"
#include "../assertions.hpp"

#include <array>
#include <limits>
#include <string>
#include <string_view>

namespace {
namespace api=titan::service::v1;
namespace nx=nexus::next::v1;
using E=api::Error;
using A=api::Action;
using V=std::string_view;
using namespace std::literals;

void deny(V line,E why) {
    const auto result=api::parse(line);
    CHECK(!result && result.error()==why);
}
void admits(V line,std::expected<A,E> expected) {
    const auto req=api::parse(line);
    CHECK(req);
    CHECK(api::admit<nx::session::Scan>(*req)==expected);
    CHECK(api::admit<nx::session::ByLength>(*req)==expected);
}

void contents() {
    std::string text=R"( { "prompt" : "X\u0410\u2603\ud83d\ude42\/\\\b\t\n\f\r\"","op":"gen\u0065rate", "id" : 8, "max_tokens":1 } )";
    auto q=api::parse(text);
    text.clear();
    CHECK(q && std::get<std::uint64_t>(q->id)==8 && q->op=="generate");
    CHECK(q->prompt && *q->prompt=="XА☃🙂/\\\b\t\n\f\r\"");
    CHECK(q->steps==1);
    auto r=api::parse("{\"\\u0070rompt\":\"é🙂\", \"max_tokens\":256}\t\r");
    CHECK(r && r->op=="generate" && std::holds_alternative<std::monostate>(r->id));
    CHECK(r->steps==256 && r->prompt=="é🙂");
    auto controls=api::parse(R"({"prompt":"\u0000,\u007f,\u0080,\u07ff,\u0800,\ud7ff,\ue000,\uffff,\ud800\udc00,\udbff\udfff"})");
    CHECK(controls && controls->prompt && *controls->prompt=="\0,\x7f,\xc2\x80,\xdf\xbf,\xe0\xa0\x80,\xed\x9f\xbf,\xee\x80\x80,\xef\xbf\xbf,\xf0\x90\x80\x80,\xf4\x8f\xbf\xbf"sv);
    auto nested=api::parse(R"({"prompt":"\"op\":\"quit\"","max_tokens":2})");
    CHECK(nested && nested->op=="generate" && nested->prompt=="\"op\":\"quit\"");
    for (unsigned i=0;i<128;++i) {
        constexpr V hex="0123456789abcdef";
        std::string line=R"({"prompt":"\u00)";
        line+=hex[i/16];line+=hex[i%16];line+="\"}";
        auto single=api::parse(line);
        CHECK(single && single->prompt==std::string(1,static_cast<char>(i)));
    }
}
void identifiers() {
    auto id=[](std::string_view raw) {
        auto request=api::parse("{\"id\":"+std::string(raw)+"}");
        CHECK(request);
        return request->id;
    };
    CHECK(std::get<std::int64_t>(id("-9223372036854775808"))==INT64_MIN);
    CHECK(std::get<std::uint64_t>(id("18446744073709551615"))==UINT64_MAX);
    CHECK(std::get<std::uint64_t>(id("0"))==0);
    CHECK(std::get<std::int64_t>(id("-0"))==0);
    CHECK(std::get<std::string>(id(R"("")")).empty());
    CHECK(std::get<std::string>(id(R"("\u0410 \t\n\"")"))=="А \t\n\"");
    const std::string limit(256,'a');
    CHECK(std::get<std::string>(id("\""+limit+"\""))==limit);
    deny("{\"id\":\""+limit+"x\"}",E::invalid_id);
    for (std::string p:{"1.0","1e3","+1","01","--9","-","true","null","[]","{}","-9223372036854775809",
                        "18446744073709551616","123456789012345678901234567890","\"\\u0000\""}) {
        deny("{\"id\":"+p+"}",E::invalid_id);
    }
}
void bad_frames() {
    for (V raw:{""," ","[]","null","{","{1}","{,}","{}x","{\"op\" \"quit\"}",
                R"({"id":1,"id":1})",R"({"prompt":"","\u0070rompt":""})",
                R"({"op":"status",})",R"({"max_tokens":2,"max_tokens":2})",
                R"({"prompt":"\q"})",R"({"prompt":"\u0"})",R"({"prompt":"\uZZZZ"})",
                R"({"prompt":"\ud800"})",R"({"prompt":"\uDC00"})",
                R"({"prompt":"\uD800\ud800"})",R"({"prompt":"\uD800x"})",
                "{\"prompt\":\"\xff\"}","{\"prompt\":\"\t\"}","{\"prompt\":\"\xed\xa0\x80\"}"})
        deny(raw,E::invalid_json);
    deny("{\"prompt\":\"x\0y\"}"sv,E::invalid_json);
    for (V raw:{R"({"prompt":123})",R"({"cache":"false"})",R"({"chat":0})",R"({"op":[]})",
                R"({"timeout_ms":5})",R"({"system":"X"})",R"({"model":"x"})",R"({"namespace":"b"})",
                R"({"max_tokens":-1})",R"({"max_tokens":1.0})",R"({"max_tokens":true})",
                R"({"max_tokens":1e0})",R"({"max_tokens":18446744073709551616})"})
        deny(raw,E::invalid_json_fields);
    std::string valid="{}"+std::string(nx::wire::max_line-2,' ');
    CHECK(api::parse(valid));
    deny(valid+" ",E::line_too_large);
}
void semantics() {
    const auto invalid=std::unexpected(E::invalid_json_fields);
    admits("{}",invalid);
    admits(R"({"op":"generate","max_tokens":1})",invalid);
    admits(R"({"prompt":"X","max_tokens":0})",invalid);
    admits(R"({"prompt":"X","max_tokens":257})",invalid);
    admits(R"({"prompt":"X","max_tokens":18446744073709551615})",invalid);
    admits(R"({"prompt":"X","max_tokens":256})",A::generate);
    admits(R"({"prompt":"X","max_tokens":1,"reset":true,"cache":false,"reuse":false,"restore_only":false,"chat":false,"stream":false})",A::generate);
    for (const std::string key:{"cache","reuse","restore_only","chat","stream"}) {
        const auto prefix="{\"prompt\":\"X\",\"max_tokens\":1,\""+key+"\":";
        admits(prefix+"true}",std::unexpected(E::not_implemented));
        admits(prefix+"false}",A::generate);
    }
    admits(R"({"op":"quit","id":1})",A::quit);
    admits(R"({"op":"quit","stream":false})",invalid);
    admits(R"({"op":"reset","prompt":""})",invalid);
    admits(R"({"op":"status","max_tokens":1})",invalid);
    admits(R"({"op":"reset"})",A::reset);
    admits(R"({"op":"status"})",A::status);
    admits(R"({"op":"audit_snapshots"})",std::unexpected(E::not_implemented));
    admits(R"({"op":"oops"})",std::unexpected(E::unknown_operation));
    constexpr auto high=std::numeric_limits<std::uint64_t>::max();
    const api::Counters full{high,high};
    CHECK(api::advance(full,A::status)==full);
    CHECK(api::advance(full,A::quit)==full);
    CHECK(api::advance(full,A::reset)==std::unexpected(E::counter_exhausted));
    CHECK(api::advance(full,A::generate)==std::unexpected(E::counter_exhausted));
    CHECK(api::advance({high-1,high},A::reset)==api::Counters{high,0});
    CHECK(api::advance({high,high-1},A::generate)==full);
    CHECK(api::advance({0,0},A::generate)==api::Counters{0,1});
    CHECK(api::advance({0,1},A::reset)==api::Counters{1,0});
}
void group(int n) {
    switch(n) {
    case 1:contents();break;
    case 2:identifiers();break;
    case 3:bad_frames();break;
    case 4:semantics();break;
    default:CHECK(false);
    }
}
} // namespace
int main(int argc,char** argv) { return test::run(argc,argv,4,group); }
