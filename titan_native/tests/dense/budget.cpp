#include "fixture.hpp"
namespace {
using namespace dense_test;
U payload(const Image& f) {
    U n=0;
    for (const auto& t:f.tensors) n+=t.bytes();
    return n;
}
void exact() {
    Image f;
    const auto m=f.schema();
    for (U p:{1U,2U,17U,4096U,32768U}) {
        const auto kv=256*p;
        const auto scratch=6920+8*p;
        const auto b=q::budget(*m,{p,kv+scratch,payload(f)},128);
        CHECK(b && b->kv_bytes==kv && b->scratch_bytes==scratch);
        CHECK(b->work_bytes==kv+scratch && b->max_row_bytes==128);
        CHECK(b->payload_bytes==payload(f));
    }
}
void deficits() {
    for (bool separate:{true,false}) {
        Image f(2,separate);
        const auto m=f.schema();
        q::Request r{1,7184,payload(f)};
        CHECK(q::budget(*m,r,128));
        failure(q::budget(*m,r,127),E::window_too_small);
        --r.work_bytes;
        failure(q::budget(*m,r,128),E::budget_exhausted);
        ++r.work_bytes;--r.weight_bytes;
        failure(q::budget(*m,r,128),E::weight_limit);
        ++r.weight_bytes;
        CHECK(q::budget(*m,r,128)->payload_bytes==payload(f));
    }
}
void limits() {
    const auto m=Image().schema();
    const U window=64ULL<<20, work=1ULL<<30, weights=1ULL<<40;
    const q::Request r{1,work,weights,q::Rows::single};
    CHECK(q::budget(*m,r,window));
    for (U n:{U{0},UINT64_MAX}) {
        failure(q::budget(*m,{1,n,weights},window),E::invalid_limits);
        failure(q::budget(*m,{1,work,n},window),E::invalid_limits);
        failure(q::budget(*m,r,n),E::invalid_limits);
    }
    failure(q::budget(*m,{1,work+1,weights},window),E::invalid_limits);
    failure(q::budget(*m,{1,work,weights+1},window),E::invalid_limits);
    failure(q::budget(*m,r,window+1),E::invalid_limits);
    failure(q::budget(*m,{1,work,weights,static_cast<q::Rows>(2)},window),E::invalid_limits);
}
void positions() {
    for (W c:{17U,32768U,1048576U}) {
        Image f;f.dims.c=c;
        for (auto& t:f.tensors) t.type=0;
        const auto m=f.schema();
        const U end=std::min(c,32768U);
        CHECK(q::budget(*m,{end},256)->scratch_bytes==6792+8*end);
        CHECK(q::budget(*m,{end},256)->max_row_bytes==256);
        failure(q::budget(*m,{end+1},256),E::context_exceeded);
        failure(q::budget(*m,{UINT64_MAX},256),E::context_exceeded);
        failure(q::budget(*m,{0},256),E::invalid_limits);
    }
}
void group(int n) {
    switch (n) {
    case 1:exact();break;case 2:deficits();break;case 3:limits();break;case 4:positions();break;
    default:CHECK(false);
    }
}
}
int main(int n,char** v) {return test::run(n,v,4,group);}
