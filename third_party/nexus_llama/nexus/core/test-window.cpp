#include "verify-window.hpp"
#include <cstdio>
#define CHECK(v) do { if (!(v)) { std::fprintf(stderr, "failed: %s\n", #v); return 1; } } while (0)
int main() {
    using namespace nx;
    const auto empty=propose({},2,12,2);
    CHECK(empty.count==1 && empty.ids[0]==2);
    const auto phrase=propose({1,2,3,7,9,1,2},3,2,3);
    CHECK(phrase.match==3 && phrase.count==3 && phrase.ids[1]==7 && phrase.ids[2]==9);
    const auto none=propose({1,2,3,7,9,1,2},3,2,4);
    CHECK(!none.match && none.count==1);
    const auto repeat=propose({4,4,4},4,128,2);
    CHECK(repeat.count==32);
    for (auto v:repeat.ids) CHECK(v==4);
    const auto periodic=propose({1,2,3,1,2},3,7,3);
    CHECK(periodic.count==8 && periodic.match==3);
    for (int i=1;i<8;i++) CHECK(periodic.ids[i]==1+(i-1)%3);
    VerifyStats s;
    s.record(7,0);
    CHECK(s.cooldown && s.discarded==7);
    s.record(7,3);
    CHECK(!s.cooldown && s.proposed==14 && s.discarded==11 && s.accepted==3);
    return 0;
}
