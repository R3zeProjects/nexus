#include "nexus_next/wire.hpp"
#include "assertions.hpp"
#include <algorithm>
#include <array>
#include <sstream>
#include <thread>
#include <vector>

namespace {
using namespace nexus::next::v1::wire;
using namespace std::string_literals;
struct Wrong {static constexpr int version=2; static Frame next(std::streambuf&,std::string&);};
struct Bad {static constexpr int version=1; static Frame next(std::streambuf&,std::string_view);};
static_assert(ReaderV1<Direct> && ReaderV1<Staged> && !ReaderV1<Wrong> && !ReaderV1<Bad>);
static_assert(!std::is_copy_constructible_v<Parts> && !std::is_move_constructible_v<Parts>);

struct Channel final:PortV1 {
    std::vector<std::string> log;
    std::string value;
    std::stringbuf* cursor{};
    std::size_t parsed{},executed{},finished{};
    bool good_cursor{true};
    Envelope decode(std::string_view token) override {
        value=token;
        ++parsed;
        if (value=="parse_fail") throw 11;
        if (value=="bad_json" || value.empty()) return {false,Id::invalid,true};
        if (value=="bad_id") return {true,Id::invalid,true};
        if (value=="unknown_class") return {true,static_cast<Id>(55),true};
        auto id=Id::missing;
        if (value=="text") id=Id::text;
        if (value=="signed") id=Id::integer;
        if (value=="unsigned") id=Id::unsigned_integer;
        return {true,id,value=="quit"};
    }
    void reject(Reject code) override {log.emplace_back(message(code));}
    void execute(Parts& sink) override {
        ++executed;
        if (cursor && cursor->sgetc()!='q') good_cursor=false;
        if (value=="exec_fail") throw 12;
        if (value=="stream") {
            sink.append(false,"hidden");
            sink.append(true,"");
            sink.append(true,"\xF0\x9F");
            sink.append(true,"\x90\xBE");
            sink.append(true,"a\0b"s);
        } else if (value=="partial") {
            sink.append(true,"X");
            value="error";
        } else if (value=="writer_fail") sink.append(true,"fail");
        else if (value=="suppressed") {
            try {sink.append(true,"fail");}
            catch (Closed) {}
        }
    }
    void delta(std::span<const std::uint8_t> bytes) override {
        if (value=="writer_fail" || value=="suppressed") throw 34;
        log.emplace_back(bytes.begin(),bytes.end());
    }
    void terminal() override {
        ++finished;
        if (value=="terminal_fail") throw 35;
        log.emplace_back("t:"+value);
    }
};
struct BrokenIn final:std::streambuf {
    int_type uflow() override {throw 6;}
};
struct Sink final:std::streambuf {
    std::string bytes;
    int writes{},emptied{},fault{};
    std::streamsize xsputn(const char* p,std::streamsize n) override {
        ++writes;
        if (fault==1) throw 8;
        if (fault==2) --n;
        bytes.append(p,static_cast<std::size_t>(n));
        return n;
    }
    int_type overflow(int_type value) override {
        if (fault==3) return traits_type::eof();
        bytes.push_back(traits_type::to_char_type(value));
        return value;
    }
    int sync() override {++emptied;return fault==4?-1:0;}
};
template<class F>
void closed(F&& fn,Closed expected) {
    try {fn(); CHECK(false);}
    catch (Closed status) {CHECK(status==expected);}
}

template<ReaderV1 T>
void cases(int n) {
    std::string line{"prior"};
    const auto run=[](std::string payload) {
        Channel port;
        std::stringbuf input{std::move(payload)};
        serve<T>(input,port);
        return port;
    };
    switch(n) {
    case 1:
        CHECK(T::version==1 && PortV1::version==1 && max_line==1'048'576);
        CHECK(run("alpha\nbeta\n").log==std::vector<std::string>{"t:alpha","t:beta"});
        break;
    case 2: {
        std::stringbuf empty;
        CHECK(T::next(empty,line)==Frame::end && line.empty());
        std::stringbuf in{"\n\nabc\r\nxyz"};
        CHECK(T::next(in,line)==Frame::line && line.empty());
        CHECK(T::next(in,line)==Frame::line && line.empty());
        CHECK(T::next(in,line)==Frame::line && line=="abc\r");
        CHECK(T::next(in,line)==Frame::line && line=="xyz");
        CHECK(T::next(in,line)==Frame::end && line.empty());
        CHECK(run("\n").log==std::vector<std::string>{"invalid_json"});
        break;
    }
    case 3:
        for (auto size:std::array<std::size_t,7>{1,255,256,257,max_line-1,max_line,max_line+1}) {
            for (const bool lf:{true,false}) {
                std::string bytes(size,'x');
                std::stringbuf src{bytes+(lf?"\n":"")};
                CHECK(T::next(src,line)==(size>max_line?Frame::oversized:Frame::line));
                CHECK(line.size()==std::min(size,max_line));
                CHECK(line==std::string_view{bytes}.substr(0,max_line));
                CHECK(T::next(src,line)==Frame::end);
            }
        }
        break;
    case 4: {
        const auto port=run(std::string(2*max_line+777,'x')+"\nok\n"+std::string(max_line+1,'b'));
        CHECK(port.parsed==1 && port.executed==1 && port.finished==1);
        CHECK(port.log==std::vector<std::string>{"line_too_large","t:ok","line_too_large"});
        break;
    }
    case 5: {
        std::stringbuf input{"start\nquit\nignored\n"};
        Channel port;
        port.cursor=&input;
        serve<T>(input,port);
        CHECK(port.good_cursor && port.parsed==2 && port.executed==1 && port.finished==1);
        CHECK(input.sgetc()=='i');
        CHECK(port.log==std::vector<std::string>{"t:start"});
        break;
    }
    case 6: {
        std::string seq;
        for (unsigned i=0;i<256;++i) {
            if (i!=10) seq.push_back(static_cast<char>(i));
        }
        std::stringbuf in{seq};
        CHECK(T::next(in,line)==Frame::line && line==seq);
        const auto port=run(seq+"\ntext");
        CHECK(port.parsed==1 && port.executed==1);
        CHECK(port.log==std::vector<std::string>{"invalid_json","t:text"});
        break;
    }
    case 7: {
        const auto port=run("bad_json\nbad_id\nunknown_class\ntext");
        CHECK(port.parsed==4 && port.executed==1 && port.finished==1);
        CHECK(port.log==std::vector<std::string>{"invalid_json","invalid_id","invalid_id","t:text"});
        break;
    }
    case 8: {
        const auto port=run("missing\ntext\nsigned\nunsigned\nquit");
        CHECK(port.parsed==5 && port.executed==4 && port.finished==4);
        CHECK(port.log==std::vector<std::string>{"t:missing","t:text","t:signed","t:unsigned"});
        break;
    }
    case 9: {
        const auto port=run("stream");
        CHECK(port.log==std::vector<std::string>{"\xF0\x9F","\x90\xBE","a\0b"s,"t:stream"});
        CHECK(port.log[0]+port.log[1]=="\xF0\x9F\x90\xBE");
        break;
    }
    case 10: {
        const auto port=run("partial\ncache\nnew");
        CHECK(port.log==std::vector<std::string>{"X","t:error","t:cache","t:new"});
        CHECK(port.finished==3 && port.executed==3);
        break;
    }
    case 11: {
        BrokenIn broken;
        Channel port;
        closed([&]{serve<T>(broken,port);},Closed::input);
        CHECK(port.parsed==0 && port.finished==0);
        for (const auto& test:{"parse_fail","exec_fail"}) {
            Channel svc;
            std::stringbuf src{std::string{test}+"\nnext"};
            try {serve<T>(src,svc);CHECK(false);}
            catch (int code) {CHECK(code==(svc.executed?12:11));}
            CHECK(svc.parsed==1 && svc.finished==0 && svc.log.empty());
        }
        break;
    }
    case 12:
        for (int i=1;i<=4;++i) {
            Sink sink;
            sink.fault=i;
            closed([&]{publish(sink,"{}");},Closed::output);
            CHECK(sink.writes==1 && sink.emptied==(i==4?1:0));
            CHECK(sink.bytes==std::array<std::string,4>{"","{","{}","{}\n"}[static_cast<std::size_t>(i-1)]);
        }
        break;
    case 13: {
        Sink sink;
        publish(sink,"{}");
        publish(sink,"{\"n\":1}");
        CHECK(sink.bytes=="{}\n{\"n\":1}\n" && sink.emptied==2 && sink.writes==2);
        for (const auto& bad:{""s,"a\rb"s,"a\nb"s,"a\0b"s})
            closed([&]{publish(sink,bad);},Closed::malformed_output);
        CHECK(sink.emptied==2 && sink.writes==2);
        break;
    }
    case 14:
        for (const auto& name:{"suppressed"s,"writer_fail"s,"terminal_fail"s}) {
            Channel port;
            std::stringbuf src{name+"\ntext"};
            closed([&]{serve<T>(src,port);},Closed::output);
            CHECK(port.executed==1 && port.parsed==1 && port.finished==(name=="terminal_fail"?1U:0U));
            CHECK(port.log.empty() && src.sgetc()=='t');
        }
        break;
    case 15: {
        std::string sample;
        std::uint64_t seed=17;
        for (int i=0;i<300000;++i) {
            seed=seed*6364136223846793005ULL+1;
            sample.push_back(static_cast<char>(seed>>56));
            if (i%67==0) sample.push_back('\n');
        }
        std::stringbuf src{sample};
        std::size_t first=0;
        while (first<sample.size()) {
            const auto stop=sample.find('\n',first);
            CHECK(T::next(src,line)==Frame::line);
            CHECK(line==std::string_view{sample}.substr(first,stop-first));
            if (stop==std::string::npos) break;
            first=stop+1;
        }
        CHECK(T::next(src,line)==Frame::end);
        break;
    }
    case 16: {
        std::array<int,10> scores{};
        std::vector<std::jthread> pool;
        for (std::size_t i=0;i<scores.size();++i) pool.emplace_back([&,i]{
            const std::string tag(252+i,static_cast<char>('A'+i));
            for (int j=0;j<125;++j) {
                const auto port=run(tag+"\npartial\nquit\nbad_id");
                if (port.finished==2 && port.log==std::vector<std::string>{"t:"+tag,"X","t:error"}) ++scores[i];
            }
        });
        pool.clear();
        for (const auto score:scores) CHECK(score==125);
        break;
    }
    default:break;
    }
}
void group(int n) {cases<Direct>(n); cases<Staged>(n);}
}
int main(int argc,char** argv) {return test::run(argc,argv,16,group);}
