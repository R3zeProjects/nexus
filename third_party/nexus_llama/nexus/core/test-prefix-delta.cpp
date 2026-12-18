#include "prefix-delta.hpp"
#include <cstdio>
#include <limits>

using namespace nx;

#define CHECK(v) do { if (!(v)) { std::fprintf(stderr, "%s:%d: %s\n",__FILE__,__LINE__,#v); return 1; } } while (0)

// These are fixtures for the pinned serialization layout, not a model benchmark.
static Image image(uint32_t n, bool ext, bool transposed, size_t suffix) {
    Image b;
    auto put = [&](auto value) {
        const auto * p = reinterpret_cast<const uint8_t *>(&value);
        b.insert(b.end(),p,p+sizeof(value));
    };
    put(0xaf143cd8u); put(0u); put(1u); put(n);
    for (uint32_t i=0;i<n;++i) {
        put(i); put(1u);
        if (ext) { put(0u); put(0u); put(97u+i); }
        put(0u);
    }
    put(uint32_t(transposed)); put(3u); put(0u); put(0u);
    for (uint32_t type=0;type<2;++type) {
        for (uint32_t l=0;l<3;++l) {
            const uint32_t width = 8+2*l;
            const bool column = transposed && type;
            put(1u);
            if (column) { put(2u); put(width/2); }
            else put(uint64_t(width));
            const uint32_t height=column?width/2:1, step=column?2:width;
            for (uint32_t r=0;r<height;++r)
                for (uint32_t i=0;i<n*step;++i) put(uint8_t(i*133+l*43+r*17+type));
        }
    }
    // A deliberately different opaque suffix, e.g. recurrence / indexer state.
    for (size_t i=0;i<suffix;++i) put(uint8_t(i*17+n*53));
    return b;
}

int main() {
    for (bool ext : {false,true}) for (bool transposed : {false,true}) {
        for (size_t tail : {size_t(0),size_t(137)}) {
            PrefixDelta archive(2*MiB,128);
            Tokens ids;
            std::vector<Image> original;
            uint64_t logical=0;
            for (uint32_t i=1;i<=128;++i) {
                ids.push_back(142+i);
                original.push_back(image(i,ext,transposed,tail?tail+i:0));
                logical+=original.back().size();
                CHECK(archive.append(ids,Image(original.back()),2*MiB));
                CHECK(archive.size()==i && archive.bytes()<=2*MiB);
                CHECK(archive.latest_bytes()==original.back().size());
                CHECK(archive.full_bytes()==logical);
                CHECK(archive.find(ids)==i-1);
                CHECK(!archive.append(ids,Image(original.back()),2*MiB));
                CHECK(i==1 || archive.marginal_bytes()>0);
            }
            Image scratch;
            CHECK(archive.read(0,scratch,SIZE_MAX)==nullptr && !archive.read(129,scratch,SIZE_MAX));
            CHECK(!archive.read(1,scratch,original.front().size()-1));
            for (size_t i=0;i<original.size();++i) {
                const auto * view=archive.read(i+1,scratch,original[i].size());
                CHECK(view && *view==original[i]);
            }
            Tokens branch(ids.begin(),ids.begin()+25);
            branch.push_back(-1);
            CHECK(archive.find(branch)==25);
            CHECK(!archive.find({}) && !archive.find({6}));
            // Corrupt the retained base in this unit only. Both dependent and
            // latest reads must fail before any state can reach a model.
            auto * raw=const_cast<Image *>(archive.read(128,scratch,0));
            CHECK(raw);
            (*raw)[0]^=1;
            CHECK(!archive.read(1,scratch,2*MiB) && !archive.read(128,scratch,2*MiB));
            archive.clear();
            CHECK(!archive.bytes() && !archive.full_bytes() && !archive.size());
        }
    }
    for (size_t cap : {size_t(1),size_t(2),size_t(5)}) {
        PrefixDelta archive(8192,cap);
        for (uint32_t n=1;n<80;++n) {
            const auto data=image(n,true,true,250);
            const bool added=archive.append(Tokens(n,4),Image(data),8192);
            CHECK(added && archive.bytes()<=8192 && archive.size()<=cap);
            Image scratch;
            uint64_t total=0;
            for (size_t i=1;i<=archive.size();++i) {
                const auto * p=archive.read(i,scratch,8192);
                CHECK(p && *p==image(archive.count(i),true,true,250));
                total+=p->size();
            }
            CHECK(total==archive.full_bytes());
        }
    }
    PrefixDelta malformed(2*MiB,8);
    CHECK(!malformed.fits(SIZE_MAX,1) && !malformed.fits(1,SIZE_MAX));
    CHECK(!malformed.append({1},image(1,false,false,0),0));
    CHECK(!malformed.size());
    CHECK(malformed.append({1},image(1,false,false,0),2*MiB));
    auto bad=image(2,false,false,0);
    const uint64_t huge=UINT64_MAX;
    std::memcpy(bad.data()+16+2*12+16+4,&huge,sizeof(huge));
    CHECK(malformed.append({1,2},Image(bad),2*MiB));
    CHECK(malformed.size()==1);
    Image out;
    CHECK(*malformed.read(1,out,0)==bad);
    // Unsupported/truncated formats must remain standalone and byte-exact.
    for (uint32_t i=1;i<=512;++i) {
        PrefixDelta a(2*MiB,4);
        CHECK(a.append({3},image(1,false,true,0),2*MiB));
        Image damaged=image(2,false,true,0);
        damaged.resize(std::min<size_t>(i,damaged.size()));
        CHECK(a.append({3,4},Image(damaged),2*MiB));
        CHECK(*a.read(a.size(),out,2*MiB)==damaged);
        if (a.size()==2) CHECK(*a.read(1,out,2*MiB)==image(1,false,true,0));
    }
    std::puts("prefix-delta: byte equality, opaque tails, eviction, corruption and caps passed");
    return 0;
}
