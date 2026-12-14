#include "nexus_next/session.hpp"
#include "nexus_next/wire.hpp"
#include "assertions.hpp"
#include <array>
#include <functional>
#include <latch>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace nexus::next::v1::session;
using enum Operation;
constexpr Name name(std::string_view text) {return {Kind::text,text};}
constexpr Name invalid_name{Kind::other,"generate"};
constexpr auto marker=name("generate");
constexpr std::array<Name,4> good{marker,name("status"),name("audit_snapshots"),name("reset")};
struct Wrong {static constexpr int version=2; static Operation find(Name) noexcept;};
struct Throwing {static constexpr int version=1;static Operation find(Name);};
static_assert(RouteV1<Scan> && RouteV1<ByLength> && !RouteV1<Wrong> && !RouteV1<Throwing>);
static_assert(!std::is_copy_constructible_v<Coordinator> && !std::is_move_constructible_v<Coordinator>);
static_assert(!std::is_copy_assignable_v<Coordinator> && !std::is_move_assignable_v<Coordinator>);

struct Host final:PortV1 {
    std::string log,reason;
    int calls{},planner{5},slots{2},saved{9},observed{},reported{};
    char fail{},later{};
    int fault{};
    std::function<void(char)> hook;
    void step(char code) {
        log+=code;
        if (hook) hook(code);
        if (code==later) throw std::logic_error("cleanup");
        if (code!=fail) return;
        if (fault==1) throw std::bad_alloc();
        if (fault==2) throw InvalidFields{};
        if (fault==3) throw 9;
        if (fault==4) throw nexus::next::v1::wire::Closed::output;
        throw std::runtime_error(std::string{"interrupted:"}+code);
    }
    void synchronize() override {step('S');}
    void disarm() override {step('D');}
    void drop_slots() override {step('P');slots=0;}
    void clear_policy() override {step('L');planner=0;}
    void clear_history() override {step('H');saved=0;}
    void run(Operation op) override {
        switch(op) {
        case generate: ++calls;step('G');return;
        case audit: step('A');return;
        case status: step('T');return;
        case reset: step('R');return;
        default:throw 55;
        }
    }
    void observe() override {++observed;step('O');}
    void reject(std::string_view why) override {++reported;step('E');reason=why;}
};

template<class T>
void cases(int n) {
    Coordinator c;
    Host h;
    const auto request=[&](Name action=marker){return c.process<T>(action,h);};
    switch(n) {
    case 1:
        CHECK(T::version==1 && PortV1::version==1 && Coordinator::version==1);
        CHECK(c.phase()==Phase::idle && request({})==Result::success);
        CHECK(h.calls==1 && h.log=="GO" && c.phase()==Phase::idle);
        break;
    case 2:
        CHECK(T::find({})==generate && T::find(invalid_name)==invalid);
        CHECK(T::find(good[0])==generate && T::find(good[1])==status);
        CHECK(T::find(good[2])==audit && T::find(good[3])==reset);
        for (auto s:{"","resET","123456","Generate","audit_snapshoTs","status ","quit","missing"})
            CHECK(T::find(name(s))==unknown);
        CHECK(T::find(name(std::string_view{"status\0",7}))==unknown);
        break;
    case 3: {
        const auto reference=[](std::string_view item) {
            if (item=="reset") return reset;
            if (item=="generate") return generate;
            if (item=="audit_snapshots") return audit;
            if (item=="status") return status;
            return unknown;
        };
        for (const auto op:good) {
            std::string copy{op.value};
            for (std::size_t i=0;i<copy.size();++i) {
                for (int j=0;j<256;++j) {
                    copy[i]=static_cast<char>(j);
                    CHECK(T::find(name(copy))==reference(copy));
                }
                copy[i]=op.value[i];
            }
        }
        break;
    }
    case 4:
        for (int configured=-1;configured<=4;++configured) {
            CHECK(select_flow(configured,true,{})==configured);
            CHECK(select_flow(configured,false,{})==configured);
            CHECK(select_flow(configured,true,{Form::automatic})==-1);
            for (std::uint64_t i=0;i<=4;++i) {
                CHECK(select_flow(configured,true,{Form::integer,i})==static_cast<int>(i));
                const auto no=select_flow(configured,false,{Form::integer,i});
                CHECK(!no && no.error()=="flow_requires_strict_cpu");
            }
        }
        for (auto kind:{Form::invalid,Form::automatic}) {
            const auto no=select_flow(0,false,{kind});
            CHECK(!no && no.error()=="flow_requires_strict_cpu");
        }
        break;
    case 5:
        for (auto x:std::array<Override,6>{{{Form::integer,5},{Form::integer,1,true},
                 {Form::integer,std::uint64_t{1}<<63,true},{Form::integer,(std::uint64_t{1}<<63)-1},
                 {Form::integer,std::numeric_limits<std::uint64_t>::max()},{Form::invalid}}}) {
            const auto result=select_flow(2,true,x);
            CHECK(!result && result.error()=="invalid_flow_policy");
        }
        for (int x:{-2,5,std::numeric_limits<int>::max(),std::numeric_limits<int>::min()})
            CHECK(!select_flow(x,true,{}));
        break;
    case 6:
        CHECK(request()==Result::success && request(good[2])==Result::success);
        CHECK(request(good[1])==Result::success);
        CHECK(h.log=="GOAOSTO" && h.calls==1 && h.observed==3 && !h.reported);
        CHECK(h.saved==9 && h.slots==2 && h.planner==5);
        break;
    case 7:
        CHECK(request()==Result::success && request(good[3])==Result::success);
        CHECK(h.log=="GOSPLHRO" && h.calls==1 && h.observed==2);
        CHECK(!h.slots && !h.saved && !h.planner && !h.reported);
        break;
    case 8:
        CHECK(request(name("other"))==Result::rejected && h.reason=="unknown_operation");
        CHECK(request(invalid_name)==Result::rejected && h.reason=="invalid_json_fields");
        CHECK(h.log=="SDPHESDPHE" && !h.calls && !h.observed && h.reported==2);
        CHECK(h.planner==5 && !h.saved && !h.slots && c.phase()==Phase::idle);
        break;
    case 9:
        h.fail='G';
        h.hook=[&](char code){if (code=='G') h.log+='x';};
        CHECK(request()==Result::rejected && h.reason=="interrupted:G");
        CHECK(h.log=="GxSDPHE" && h.calls==1 && h.reported==1 && !h.observed);
        CHECK(!h.slots && !h.saved && h.planner==5);
        h.fail=0;
        CHECK(request()==Result::success && h.log=="GxSDPHEGxO" && h.calls==2);
        break;
    case 10:
        for (std::size_t i=0;i<good.size();++i) {
            for (char code:std::array<char,2>{"GTAR"[i],'O'}) {
                for (int fault=0;fault<3;++fault) {
                    Host stub;
                    stub.fail=code; stub.fault=fault;
                    CHECK(c.process<T>(good[i],stub)==Result::rejected);
                    CHECK(stub.reported==1 && !stub.saved && !stub.slots && c.phase()==Phase::idle);
                    const std::string expected=fault==1?"allocation_failed":fault==2?"invalid_json_fields":
                                               std::string{"interrupted:"}+code;
                    CHECK(stub.reason==expected);
                }
            }
        }
        break;
    case 11:
        for (const auto action:{marker,good[3]}) {
            const std::string steps=action.value=="reset"?"SPLH":"SDPH";
            for (const auto stage:steps) {
                Host stub;
                Coordinator owner;
                stub.fail='G';
                stub.later=stage;
                try { (void)owner.process<T>(action,stub); CHECK(false); }
                catch (const std::logic_error& error) {CHECK(std::string_view{error.what()}=="cleanup");}
                const auto before=stub.log;
                CHECK(owner.phase()==Phase::retired && owner.process<T>(marker,stub)==Result::retired);
                CHECK(stub.log==before && !stub.reported && stub.log.back()==stage);
                CHECK(stub.log.find(stage)==stub.log.rfind(stage));
                CHECK(stub.log==(action.value=="reset"?"":"G")+steps.substr(0,steps.find(stage)+1));
            }
        }
        break;
    case 12:
        for (auto fault:{0,3,4}) {
            Coordinator owner;
            Host stub;
            stub.fail='G'; stub.fault=fault;
            if (!fault) stub.later='E';
            try {(void)owner.process<T>(marker,stub);CHECK(false);}
            catch (int code) {CHECK(fault==3 && code==9);}
            catch (nexus::next::v1::wire::Closed) {CHECK(fault==4);}
            catch (const std::logic_error&) {CHECK(!fault);}
            CHECK(owner.phase()==Phase::retired && owner.process<T>(marker,stub)==Result::retired);
            CHECK(stub.calls==1 && stub.reported==(fault?0:1));
        }
        break;
    case 13:
        h.fail='O';
        CHECK(request(good[3])==Result::rejected && h.log=="SPLHRODE");
        h.log.clear();
        CHECK(request(good[1])==Result::rejected && h.log=="STODPHE");
        break;
    case 14: {
        Host nested;
        int visits=0;
        h.hook=[&](char point) {
            if (point=='G' || point=='D') {
                ++visits;
                CHECK(c.phase()==(point=='G'?Phase::active:Phase::recovering));
                CHECK(c.process<T>(marker,nested)==Result::busy);
            }
        };
        h.fail='G';
        CHECK(request()==Result::rejected && h.log=="GSDPHE");
        CHECK(nested.log.empty() && visits==2 && c.phase()==Phase::idle);
        break;
    }
    case 15: {
        std::latch started{1},release{1};
        h.hook=[&](char point){if (point=='G') {started.count_down();release.wait();}};
        Result outer=Result::retired;
        std::jthread owner([&]{outer=request();});
        started.wait();
        std::array<int,12> hits{};
        std::vector<std::jthread> workers;
        for (std::size_t i=0;i<hits.size();++i) workers.emplace_back([&,i]{
            Host local;
            if (c.process<T>(good[i%4],local)==Result::busy && local.log.empty()) ++hits[i];
        });
        workers.clear();
        release.count_down();
        owner.join();
        for (auto score:hits) CHECK(score==1);
        CHECK(outer==Result::success && h.calls==1 && request(good[1])==Result::success);
        break;
    }
    case 16: {
        std::array<int,8> counts{};
        std::vector<std::jthread> workers;
        for (std::size_t i=0;i<counts.size();++i) workers.emplace_back([&,i]{
            Host local;
            Coordinator owner;
            for (std::size_t j=0;j<500;++j) {
                const bool bad=(i+j)%3==0;
                local.fail=bad?'G':0;
                if (owner.process<T>(marker,local)==(bad?Result::rejected:Result::success) &&
                    owner.phase()==Phase::idle && local.reported+local.observed==local.calls) ++counts[i];
            }
        });
        workers.clear();
        for (auto count:counts) CHECK(count==500);
        CHECK(h.log.empty() && c.phase()==Phase::idle);
        break;
    }
    default:break;
    }
}
void group(int n) {cases<Scan>(n);cases<ByLength>(n);}
}
int main(int argc,char** argv) {return test::run(argc,argv,16,group);}
