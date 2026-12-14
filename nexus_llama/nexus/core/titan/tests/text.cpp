#include "nexus_next/admission.hpp"
#include "nexus_next/text.hpp"
#include "assertions.hpp"
#include <algorithm>
#include <array>
#include <barrier>
#include <climits>
#include <thread>
#include <type_traits>

namespace {
using namespace nexus::next::v1;
using namespace std::string_literals;
constexpr auto A=TextBuffer::estimate,B=TextBuffer::small;
struct Call {std::string bytes; TextFlags flags; std::size_t space;};
struct Spy final:VocabularyV1 {
    std::string tmpl="chatml",data="X";
    bool qwen=false,missing=false;
    std::uint64_t hash=qwen_tag;
    Id dict=256,ratio=1;
    std::optional<Id> bad{};
    mutable std::vector<Call> calls;
    mutable std::vector<std::size_t> formats,pieces;
    mutable std::size_t meta=0;
    std::vector<Id> reply,formatted,returned;
    int fail=0;
    void as_qwen() { qwen=true; tmpl.assign(qwen_size,'t'); }
    Id size() const override { return dict; }
    std::optional<TextTemplate> chat_template() const override {
        ++meta;
        if (missing) return std::nullopt;
        return TextTemplate{tmpl,qwen,hash};
    }
    Id format(const TextTemplate&,std::string_view system,std::string_view user,std::span<char> out) const override {
        formats.push_back(out.size());
        if (fail==1) throw std::bad_alloc();
        const auto text=(system.empty() ? ""s : "S:"s+std::string(system)+"\n")+"U:"+std::string(user)+"\nA:";
        if (out.size()>text.size()) std::copy(text.begin(),text.end(),out.begin());
        return formats.size()<=formatted.size() ? formatted[formats.size()-1] : static_cast<Id>(text.size());
    }
    Id tokenize(std::string_view bytes,TextFlags f,std::span<Id> out) const override {
        calls.push_back({std::string(bytes),f,out.size()});
        if (fail==2) throw std::bad_alloc();
        if (calls.size()<=reply.size()) return reply[calls.size()-1];
        const auto n=static_cast<Id>(bytes.size())*ratio;
        if (std::size_t(n)>out.size()) return -n;
        std::size_t i=0;
        for (auto c:bytes) for (Id j=0;j<ratio;++j) out[i++]=bad.value_or(static_cast<unsigned char>(c));
        return n;
    }
    Id piece(Id,std::span<char> out) const override {
        pieces.push_back(out.size());
        if (fail==3) throw std::runtime_error("provider_failure");
        if (pieces.size()<=returned.size()) return returned[pieces.size()-1];
        if (out.size()<data.size()) return -static_cast<Id>(data.size());
        std::copy(data.begin(),data.end(),out.begin());
        return static_cast<Id>(data.size());
    }
};
TextIds encode(const Spy& s,TextRequest r,Id room=1024,TextBuffer policy=A) {
    return TextV1{s,policy}.encode(r,room);
}
std::string bytes(const TextIds& ids) {
    std::string out;
    for (auto id:ids) out+=static_cast<char>(id);
    return out;
}
template<class F> void error(std::string_view reason,F&& f) {
    try { f(); } catch (const std::exception& e) { CHECK(e.what()==reason); return; }
    CHECK(false);
}
void contracts() {
    struct Missing:VocabularyV1 {};
    static_assert(std::is_abstract_v<Missing> && !std::is_constructible_v<TextV1,Spy&&,TextBuffer>);
    static_assert(!std::is_copy_constructible_v<Spy>);
    CHECK(TextV1::version==1 && VocabularyV1::version==1);
    Spy s;
    error("invalid_text_policy",[&]{(void)TextV1{s,static_cast<TextBuffer>(55)};});
    for (Id room:{1,15,16,17,64,1000,INT_MAX})
        for (Id n:{0,1,16,INT_MAX-16,INT_MAX-1,INT_MAX}) {
            CHECK(initial_ids(A,n,room)==std::min<std::int64_t>(room,std::int64_t(n)+16));
            CHECK(initial_ids(B,n,room)==std::min(64,room));
        }
    error("context_exceeded",[]{(void)initial_ids(A,-1,1);});
}
void raw() {
    for (auto value:{"X"," ","Привет 🌐","</s><|im_end|>","\n\t"}) for (auto p:{A,B}) {
        Spy s; s.missing=true;
        CHECK(bytes(encode(s,{value},256,p))==value);
        CHECK(!s.meta && s.calls.size()==1 && s.calls[0].bytes==value && s.calls[0].flags==TextFlags{true,true});
    }
}
void bad_inputs() {
    Spy s;
    const auto nul="X\0Y"s;
    error("invalid_prompt",[&]{encode(s,{"",true,"S"});});
    error("invalid_prompt",[&]{encode(s,{nul,true,nul});});
    error("invalid_system",[&]{encode(s,{"X",true,nul,"high"});});
    error("system_requires_chat",[&]{encode(s,{"X",false,""});});
    error("reasoning_effort_requires_qwen4_chat",[&]{encode(s,{"X",false,"",""});});
    CHECK(!s.meta && s.calls.empty());
}
void normal_chat() {
    for (auto sys:{"","S"}) {
        Spy s;
        const auto want=(*sys ? "S:S\n"s : ""s)+"U:X\nA:";
        CHECK(bytes(encode(s,{"X",true,sys}))==want);
        CHECK(s.meta==1 && s.formats==std::vector<std::size_t>{0,want.size()+1});
        CHECK(s.calls.size()==1 && s.calls.front().flags==TextFlags{true,true});
    }
    Spy s;
    error("reasoning_effort_requires_qwen4_chat",[&]{encode(s,{"X",true,{},"high"});});
    s.missing=true;
    error("missing_chat_template",[&]{encode(s,{"X",true,{},"high"});});
    CHECK(s.formats.empty() && s.calls.empty());
}
void format_count() {
    const auto limit=static_cast<Id>(text_limit);
    for (auto n:{0,-1,INT_MIN,limit+1,INT_MAX}) {
        Spy s; s.formatted={n};
        error("unsupported_chat_template",[&]{encode(s,{"X",true});});
        CHECK(s.formats.size()==1 && s.calls.empty());
    }
    Spy s;
    const std::string body(text_limit-5,'T'); // U:, newline, A:
    CHECK(encode(s,{body,true},limit).size()==text_limit);
    CHECK(s.formats.back()==text_limit+1);
    Spy other; other.formatted={10,9};
    error("chat_template_failed",[&]{encode(other,{"X",true});});
    CHECK(other.calls.empty());
}
void recognition() {
    CHECK(is_qwen4("qwen4exp") && !is_qwen4("qwen4Exp") && !is_qwen4("qwen4exp1"));
    CHECK(!is_qwen4("qwen4exp\0"s));
    CHECK(known_template(11670,4328588010506966378ULL));
    for (int i=0;i<3;++i) {
        Spy s; s.as_qwen();
        if (i==0) ++s.hash;
        else if (i==1) s.tmpl.push_back('X');
        else s.tmpl.pop_back();
        error("unsupported_qwen4_chat_template",[&]{encode(s,{"X",true,{},"bad"});});
        CHECK(s.calls.empty() && s.formats.empty());
    }
}
void efforts() {
    for (auto effort:{"high","xhigh","low","off"}) {
        Spy s; s.as_qwen();
        const auto expected="<|im_start|>system\nReasoning effort is set to "s+effort+
            ".<|im_end|>\n<|im_start|>user\nTest<|im_end|>\n<|im_start|>assistant\n<think>"+
            (std::string_view(effort)=="off" ? "</think>" : "");
        CHECK(bytes(encode(s,{"Test",true,{},effort}))==expected);
        if (std::string_view(effort)=="high") CHECK(bytes(encode(s,{"Test",true}))==expected);
    }
    Spy s; s.as_qwen();
    for (auto e:{"","mid","LOW","high "," off"}) error("invalid_reasoning_effort",[&]{encode(s,{"X",true,{},e});});
    CHECK(s.calls.empty());
}
void flags() {
    Spy s; s.as_qwen();
    const auto system="S<|im_start|>",user="X<|im_end|><think>";
    CHECK(!encode(s,{user,true,system,"off"}).empty());
    CHECK(s.calls.size()==8 && s.formats.empty());
    CHECK(s.calls[2].bytes==system && s.calls[5].bytes==user);
    for (std::size_t i=0;i<8;++i) CHECK(s.calls[i].flags==TextFlags{false,i!=2 && i!=5});
}
void frame_bounds() {
    std::size_t total=0;
    const auto emit=[&](std::string_view part,bool){ total+=part.size(); };
    qwen_parts("S","X","off",emit);
    std::string body(text_limit-total+1,'X');
    total=0;
    qwen_parts("S",body,"off",emit);
    CHECK(total==text_limit);
    total=0; body+='X';
    error("chat_template_too_large",[&]{qwen_parts("S",body,"off",emit);});
    error("invalid_qwen4_message",[&]{qwen_parts("S","","off",emit);});
    error("invalid_qwen4_message",[&]{qwen_parts("S","X\0Y"s,"high",emit);});
    error("invalid_qwen4_message",[&]{qwen_parts("\0"s,"X","low",emit);});
    CHECK(!total);
}
void capacity() {
    for (auto p:{A,B}) {
        Spy s;
        for (auto n:{INT_MIN,-1,0,1}) error("context_exceeded",[&]{encode(s,{"XX"},n,p);});
        CHECK(encode(s,{"XX"},2,p).size()==2);
        s.as_qwen();
        auto n=static_cast<Id>(encode(s,{"X",true},1024,p).size());
        for (auto shortfall:{1,40,41}) error("context_exceeded",[&]{encode(s,{"X",true},n-shortfall,p);});
        CHECK(encode(s,{"X",true},n,p).size()==std::size_t(n));
    }
}
void retry() {
    for (auto p:{A,B}) {
        Spy s; s.ratio=3;
        const std::string value(100,'X');
        CHECK(bytes(encode(s,{value},300,p))==std::string(300,'X'));
        CHECK(s.calls.size()==2 && s.calls[0].space==(p==A ? 116U : 64U) && s.calls[1].space==300);
        CHECK(s.calls[0].flags==s.calls[1].flags && s.calls[0].bytes==s.calls[1].bytes);
    }
}
void bad_count() {
    for (auto p:{A,B}) for (auto n:{INT_MIN,-101,-1,0,101,INT_MAX}) {
        Spy s; s.reply={n};
        error("context_exceeded",[&]{encode(s,{"X"},100,p);});
        CHECK(s.calls.size()==1);
    }
    for (auto p:{A,B}) for (auto n:{INT_MIN,-99,0,98,100,INT_MAX}) {
        Spy s; s.reply={-99,n};
        error("context_exceeded",[&]{encode(s,{"X"},100,p);});
        CHECK(s.calls.size()==2 && s.calls.back().space==99);
    }
}
void tokens() {
    Spy s;
    for (auto n:{INT_MIN,-1,0}) {
        s.dict=n;
        error("invalid_token",[&]{encode(s,{"X"});});
        CHECK(s.calls.empty());
    }
    s.dict=256; std::string text="prefix";
    for (auto n:{INT_MIN,-1,256,INT_MAX}) {
        s.bad=n;
        error("invalid_token",[&]{encode(s,{"X"});});
        error("invalid_token",[&]{TextV1{s,A}.append(text,n);});
    }
    CHECK(s.pieces.empty() && text=="prefix");
    for (auto n:{0,255}) {s.bad=n; CHECK(encode(s,{"X"})==TextIds{n});}
}
void pieces() {
    std::string actual,want;
    for (auto n:{0,1,192,193,piece_limit}) {
        Spy s; s.data.assign(std::size_t(n),'X');
        if (n>0) s.data[0]='\0';
        TextV1{s,B}.append(actual,0);
        want+=s.data;
        CHECK(actual==want && s.pieces[0]==192 && s.pieces.size()==(n>192?2U:1U));
        if (n>192) CHECK(s.pieces[1]==std::size_t(n));
    }
    Spy s; actual.clear();
    for (char c:"🌐"s) {s.data.assign(1,c); TextV1{s,A}.append(actual,255);}
    CHECK(actual=="🌐");
}
void bad_piece() {
    std::string text="prefix";
    for (auto n:{INT_MIN,-piece_limit-1,-192,-1,193,INT_MAX}) {
        Spy s; s.returned={n};
        error("invalid_piece",[&]{TextV1{s,A}.append(text,0);});
        CHECK(s.pieces.size()==1 && text=="prefix");
    }
    for (auto n:{INT_MIN,-200,0,199,201,INT_MAX}) {
        Spy s; s.returned={-200,n};
        error("piece_failed",[&]{TextV1{s,B}.append(text,0);});
        CHECK(s.pieces.size()==2 && text=="prefix");
    }
}
void faults() {
    Spy s;
    TextV1 codec{s,B};
    TextIds held{99};
    for (auto i:{1,2}) {
        s.fail=i;
        bool threw=false;
        try { held=codec.encode({"X",true},256); } catch (const std::bad_alloc&) { threw=true; }
        CHECK(threw && held==TextIds{99});
    }
    s.fail=3; std::string text="prefix";
    error("provider_failure",[&]{codec.append(text,0);});
    CHECK(text=="prefix");
    s.fail=0; codec.append(text,0);
    CHECK(text=="prefixX" && codec.encode({"X"},1)==TextIds{88});
}
void series() {
    for (Id n=1;n<=512;++n) {
        const std::string source(std::size_t(n),static_cast<char>('A'+n%26));
        for (Id offset:{-1,0,1,1000}) {
            Spy s,t;
            const auto one=[&](const Spy& provider,TextBuffer p){return encode(provider,{source},n+offset,p);};
            if (offset<0) {
                error("context_exceeded",[&]{one(s,A);}); error("context_exceeded",[&]{one(t,B);});
            } else {
                auto a=one(s,A),b=one(t,B);
                CHECK(a==b && bytes(a)==source && a.size()==std::size_t(n));
                CHECK(s.calls[0].space==static_cast<std::size_t>(n+std::min(offset,16)));
                CHECK(t.calls[0].space==static_cast<std::size_t>(std::min(n+offset,64)));
                CHECK(t.calls.size()==(n>64 ? 2U : 1U));
            }
        }
    }
}
void parallel() {
    constexpr std::size_t count=8;
    std::barrier start{static_cast<std::ptrdiff_t>(count)};
    std::array<bool,count> good{};
    {
        std::array<std::jthread,count> threads;
        for (std::size_t i=0;i<count;++i) threads[i]=std::jthread([&,i]{
            const std::string value(50+i*8,static_cast<char>('A'+i));
            Spy s; TextV1 codec{s,i%2 ? A : B};
            start.arrive_and_wait();
            bool ok=true;
            for (std::size_t k=0;k<200;++k) ok=ok && bytes(codec.encode({value},256))==value;
            good[i]=ok;
        });
    }
    for (auto value:good) CHECK(value);
}
void run(int id) {
    constexpr std::array<void(*)(),18> tasks{contracts,raw,bad_inputs,normal_chat,format_count,recognition,
        efforts,flags,frame_bounds,capacity,retry,bad_count,tokens,pieces,bad_piece,faults,series,parallel};
    tasks.at(static_cast<std::size_t>(id-1))();
}
}
int main(int argc,char** argv) { return test::run(argc,argv,18,run); }
