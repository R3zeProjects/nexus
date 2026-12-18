#include "titan/ple.hpp"
#include "fixture.hpp"

namespace {
using namespace sample;
namespace p=titan::ple::v1;
using E=p::Error;

p::Result<p::Index> build(V change={}) {
    auto w=ple_fixture::header(change);
    w.raw.resize(w.raw.size()+176*96);
    cc::Memory source(w.raw);
    auto catalog=cc::scan(source);CHECK(catalog);
    return p::Index::bind(**catalog); // returned Index outlives catalog and fixture bytes
}
template<class T> void rejected(const p::Result<T>& result,E error) {
    CHECK(!result && result.error()==error);
}
void group(int id) {
    if (id==1) {
        for (auto k:{"pre","arch"}) rejected(build(k),E::unsupported_profile);
        for (auto k:{"gram","layer","eos","short","zero"}) rejected(build(k),E::invalid_metadata);
        for (auto k:{"empty","overflow","overlap"}) rejected(build(k),E::invalid_range);
        rejected(build("table"),E::invalid_table);
    } else if (id==2) {
        const auto index=build();CHECK(index);
        const auto start=index->rows(4);CHECK(start);
        CHECK(start==index->rows(4,std::array<W,2>{1,2}));
        CHECK(start!=index->rows(4,std::array<W,2>{1,3}));
        CHECK(index->rows(2)!=index->rows(2,std::array<W,2>{1,3}));
        CHECK(index->rows(4,std::array<W,1>{1})==index->rows(4,std::array<W,2>{2,1}));
        rejected(index->rows(5),E::invalid_id);
        rejected(index->rows(4,std::array<W,2>{5,2}),E::invalid_id);
        rejected(index->rows(4,std::array<W,3>{1,1,1}),E::invalid_history);
    } else {
        const auto index=build();CHECK(index);
        for (W older=0;older<5;++older) for (W last=0;last<5;++last) for (W token=0;token<5;++token) {
            const auto result=index->rows(token,std::array{older,last});CHECK(result);
            for (std::size_t i=0;i<16;++i) {
                U expected=U{0}-token;
                expected^=U{17}*last;
                if (i>=8) expected^=U{37}*(last==2?2U:older);
                CHECK((*result)[i]==i*11+expected%11);
            }
        }
    }
}
} // namespace
int main(int argc,char** argv) { return test::run(argc,argv,3,group); }
