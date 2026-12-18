#include "../../src/answers.hpp"
#include "../assertions.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <limits>
#include <list>
#include <type_traits>
#include <vector>

namespace {
using namespace titan::completion::v1;
using Cache=detail::Answers;
using IDs=std::vector<Token>;
using Mark=Disposition;
constexpr Count index=sizeof(Cache);
constexpr auto max=std::numeric_limits<Count>::max();
static_assert(Cache::version==1 && detail::AnswerPolicy::version==1 &&
              !std::is_copy_constructible_v<Cache> && !std::is_move_constructible_v<Cache>);
Count tick{};
bool fail{};
Count clock_ms() noexcept { return tick; }
void* reserve(void* p,std::size_t n) noexcept {
    return fail ? nullptr : std::realloc(p,n);
}
detail::AnswerPolicy policy(bool scalar) {
    return {scalar ? detail::compare_ids : detail::compare_block,clock_ms,reserve};
}
Reply sample(std::string text="X",bool eos=false,Token id=87) {
    return Reply{std::move(text),{id},1,17,21,eos,2,3};
}
void reject(AnswerOptions config,cpu::Error code) {
    try { Cache instance(config); }
    catch (cpu::Failure f) { CHECK(f.code==code);return; }
    CHECK(false);
}
void limits() {
    reject({0},cpu::Error::invalid_limits);
    reject({index-1},cpu::Error::budget_exhausted);
    reject({cpu::max_budget+1},cpu::Error::invalid_limits);
    reject({max,max},cpu::Error::invalid_limits);
    reject({index,86400001},cpu::Error::invalid_limits);
    Cache empty({index,86400000});
    const IDs input{42};
    CHECK(empty.put(input,1,sample())==Mark::no_space && !empty.get(input,1));
    CHECK(Cache::cost(1,1,1)==9 && Cache::cost(4096,256,0)==17408);
    CHECK(!Cache::cost(max,1,0) && !Cache::cost(1,max,0) && !Cache::cost(1,1,max));
    CHECK(!Cache::cost(0,1,0) && !Cache::cost(1,0,0) && !Cache::cost(4097,1,0));
    CHECK(!Cache::cost(1,257,0) && !Cache::cost(1,1,cpu::max_budget));
    CHECK(!Cache::valid_space(std::string(257,'x')) && Cache::valid_space(std::string(256,'x')));
    CHECK(!Cache::valid_space(View("a\0",2)) && !Cache::valid_space("\xFF"));
    CHECK(Cache::valid_space("") && Cache::valid_space("\xD0\xAF"));
    Cache exact({index+9});
    CHECK(exact.put(input,1,sample())==Mark::stored);
    exact.publish();
    CHECK(exact.retained()==AnswerState{1,9,9});
    CHECK(exact.put(IDs{1,2},1,sample())==Mark::no_space);
    CHECK(exact.get(input,1));
    CHECK(exact.put(IDs{7},1,Reply{})==Mark::empty);
    exact.clear();exact.clear();
    CHECK(exact.retained()==AnswerState{});
}
void copies() {
    for (const bool scalar:{false,true}) {
        Cache table({index+2048},policy(scalar));
        IDs input{1,2,345,1024};
        const auto original=input;
        auto answer=sample(std::string("X\0\xE2\x98\x80",5),true);
        const auto saved=answer.output;
        CHECK(table.activate("n"));
        CHECK(table.put(input,2,answer)==Mark::stored);
        answer.output="Y";answer.ids.clear();
        CHECK(!table.activate("n"));
        CHECK(!table.get(input,3));
        CHECK(!table.get(IDs{1,2,345},2));
        CHECK(!table.get(IDs{1,2,345,1024,0},2));
        for (auto& token:input) {
            token+=1;
            CHECK(!table.get(input,2));
            token-=1;
        }
        input.clear();
        auto hit=table.get(original,2);
        CHECK(hit && hit->output==saved && hit->ids==IDs{87} && hit->stopped && hit->input_tokens==4);
        CHECK(hit->answer_state==Mark::hit && !hit->kv_bytes && !hit->workspace_bound_bytes);
        CHECK(!hit->forwarded_tokens && !hit->reused_tokens && !hit->checkpoints.captured);
        hit->output.clear();hit->ids.clear();
        CHECK(table.get(original,2)->output==saved && table.get(original,2)->ids==IDs{87});
        CHECK(table.put(original,1,sample("",false,63))==Mark::stored);
        hit=table.get(original,1);
        CHECK(hit && !hit->stopped && hit->ids==IDs{63} && hit->output.empty());
        CHECK(table.activate("N") && table.activate("n") && !table.get(original,2));
        CHECK(table.activate("") && !table.activate(""));
    }
}
void lru() {
    for (const bool scalar:{false,true}) {
        Cache table({index+8192},policy(scalar));
        for (Token i=0;i<128;++i) CHECK(table.put(IDs{i},1,sample())==Mark::stored);
        CHECK(table.get(IDs{0},1));
        CHECK(table.put(IDs{128},1,sample())==Mark::stored);
        CHECK(!table.get(IDs{1},1) && table.get(IDs{0},1));
        for (Token i=2;i<=128;++i) CHECK(table.get(IDs{i},1));
        table.publish();
        CHECK(table.retained()==AnswerState{128,1152,1152});
        Cache small({index+27},policy(scalar));
        for (Token i=0;i<3;++i) CHECK(small.put(IDs{i},1,sample())==Mark::stored);
        CHECK(small.get(IDs{1},1));
        CHECK(small.put(IDs{3},1,sample("xx"))==Mark::stored);
        CHECK(!small.get(IDs{0},1) && !small.get(IDs{2},1));
        CHECK(small.get(IDs{1},1)->output=="X" && small.get(IDs{3},1)->output=="xx");
        small.publish();
        CHECK(small.retained()==AnswerState{2,19,27});
    }
}
void expiration() {
    for (const bool scalar:{false,true}) {
        fail=false;tick=100;
        Cache table({index+40,10},policy(scalar));
        CHECK(table.put(IDs{1},1,sample())==Mark::stored);
        tick=105;
        CHECK(table.put(IDs{2},1,sample())==Mark::stored);
        tick=109;
        CHECK(table.get(IDs{1},1));
        tick=110;
        CHECK(!table.get(IDs{1},1) && table.get(IDs{2},1));
        tick=1;
        CHECK(!table.get(IDs{2},1));
        tick=max-3;
        CHECK(table.put(IDs{3},1,sample())==Mark::stored);
        tick=max;
        CHECK(table.get(IDs{3},1));
        tick=0;
        CHECK(!table.get(IDs{3},1));
        Cache unlimited({index+30},policy(scalar));
        CHECK(unlimited.put(IDs{1},1,sample())==Mark::stored);
        tick=max;CHECK(unlimited.get(IDs{1},1));
        CHECK(unlimited.put(IDs{2},1,sample())==Mark::stored);
        unlimited.publish();
        fail=true;
        CHECK(unlimited.put(IDs{3},1,sample(std::string(12,'x')))==Mark::no_memory);
        unlimited.publish();
        CHECK(unlimited.retained()==AnswerState{2,18,18});
        CHECK(unlimited.get(IDs{1},1) && unlimited.get(IDs{2},1) && !unlimited.get(IDs{3},1));
        fail=false;
        CHECK(unlimited.put(IDs{3},1,sample(std::string(12,'x')))==Mark::stored);
        CHECK(!unlimited.get(IDs{1},1) && unlimited.get(IDs{2},1) && unlimited.get(IDs{3},1));
    }
}
void model() {
    struct Entry {Token id,limit;std::string text;Count born;};
    for (const bool scalar:{false,true}) {
        tick=0;fail=false;
        Cache table({index+177,77},policy(scalar));
        std::list<Entry> expected;
        Count used=0,cap=0;
        Token seed=17;
        auto next=[&seed](){ return seed=seed*1664525U+1013904223U; };
        for (Token i=0;i<15000;++i) {
            if (i%371==0) {table.clear();expected.clear();used=cap=0;}
            tick+=next()%4;
            const auto id=next()%11,n=next()%3+1;
            for (auto it=expected.begin();it!=expected.end();) {
                if (tick-it->born<77) ++it;
                else {used-=it->text.size()+8;it=expected.erase(it);}
            }
            const auto it=std::find_if(expected.begin(),expected.end(),[&](const auto& e){
                return e.id==id && e.limit==n;
            });
            auto hit=table.get(IDs{id},n);
            CHECK(hit.has_value()==(it!=expected.end()));
            if (hit) {
                CHECK(hit->output==it->text && hit->ids==IDs{id});
                expected.splice(expected.begin(),expected,it);
            } else {
                const auto len=next()%31;
                std::string s(len,static_cast<char>('a'+id));
                CHECK(table.put(IDs{id},n,sample(s,n>1,id))==Mark::stored);
                while (used+len+8>177) {
                    used-=expected.back().text.size()+8;
                    expected.pop_back();
                }
                expected.push_front({id,n,s,tick});used+=len+8;cap=std::max(cap,used);
            }
            table.publish();
            CHECK(table.retained()==AnswerState{expected.size(),used,cap});
        }
    }
}
void run(int n) {
    switch(n){case 1:limits();break;case 2:copies();break;case 3:lru();break;
              case 4:expiration();break;case 5:model();break;}
}
} // namespace
int main(int argc,char** argv){return test::run(argc,argv,5,run);}
