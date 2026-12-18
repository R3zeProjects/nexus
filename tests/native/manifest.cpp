#include "nexus_next/manifest.hpp"
#include "nexus_next/checked_bounds.hpp"
#include "nexus_next/checked_bits.hpp"
#include "assertions.hpp"
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>

namespace {
using namespace nexus::next::v1;
using E = ManifestError;
using A = CheckedBounds;
using B = CheckedBits;
constexpr Count top = std::numeric_limits<Count>::max();
constexpr auto max32 = std::numeric_limits<std::uint32_t>::max();
constexpr Bytes b(Count n) { return Bytes{n}; }
constexpr Layout f32{"f32",Storage::ordinary,{256,16,1,1}};
constexpr Layout bf16{"bf16",Storage::ordinary,{256,16,1,1}};
constexpr Payload full{b(top),b(0)};
Tensor block(Count offset, Count size, Layout layout=f32, bool output=false) {
    return {layout,b(offset),b(size),output};
}

struct Memory final {
    static constexpr int version = 1;
    std::vector<Tensor> entries;
    [[nodiscard]] Count size() const noexcept { return entries.size(); }
    [[nodiscard]] Tensor at(Count i) const {
        return entries.at(static_cast<std::size_t>(i));
    }
};
struct Broken final {
    static constexpr int version = 1;
    [[nodiscard]] Count size() const noexcept { return 2; }
    [[nodiscard]] Tensor at(Count i) const {
        if (i) throw std::runtime_error("source_ended");
        return block(0,32);
    }
};
struct Wrong final {
    static constexpr int version = 2;
    Count size() const noexcept;
    Tensor at(Count) const;
};
static_assert(TensorSourceV1<Memory> && TensorSourceV1<Broken> && !TensorSourceV1<Wrong>);
template<class T> void reject(const ManifestResult<T>& result, E expected) {
    CHECK(!result && result.error() == expected);
}

template<AddV1 K> void spans() {
    reject(inspect_weights<K>(full,Memory{}),E::missing_gguf_weights);
    const auto exact = inspect_weights<K>({b(120),b(40)},Memory{{block(20,60)}});
    CHECK(exact && exact->complete && exact->weights.total == b(60));
    for (const auto& file : {Payload{b(119),b(40)},Payload{b(40),b(41)},Payload{b(59),b(40)}}) {
        const auto result = inspect_weights<K>(file,Memory{{block(20,60),block(0,1)}});
        CHECK(result && !result->complete && result->weights.total == b(61));
    }
}
template<AddV1 K> void large() {
    const auto exact = inspect_weights<K>(full,Memory{{block(0,top-5),block(top-5,5)}});
    CHECK(exact && exact->complete && exact->weights.histogram.at("f32") == top);
    reject(inspect_weights<K>(full,Memory{{block(0,top),block(top,1)}}),E::gguf_tensor_size_overflow);
    const auto zero = inspect_weights<K>(full,Memory{{block(top,0)}});
    CHECK(zero && zero->complete && zero->weights.dominant.empty());
    const auto offset = inspect_weights<K>({b(top),b(top)},Memory{{block(1,0)}});
    CHECK(offset && !offset->complete);
    const auto crosses = inspect_weights<K>({b(top),b(1)},Memory{{block(top-1,2)}});
    CHECK(crosses && !crosses->complete);
}
template<AddV1 K> void floats() {
    Memory input;
    for (auto dims : std::array<std::array<Signed,4>,10>{{
             {256,16,1,1},{32768,1048576,1,1},{320,64,1,1},{255,16,1,1},{288,16,1,1},
             {32832,16,1,1},{256,15,1,1},{256,1048577,1,1},{256,16,2,1},{256,16,1,2}}}) {
        input.entries.push_back(block(0,2,{"f16",Storage::f16,dims}));
    }
    const auto r = inspect_weights<K>(full,input);
    CHECK(r && r->shapes.f16 == 3 && !r->shapes.quantized);
    CHECK(r->shapes.rows.empty() && r->shapes.excluded == 0);
    CHECK(r->weights.total == b(20));
}
template<AddV1 K> void quants() {
    Memory input;
    for (const auto name : {"q4_0","q5_0","q8_0"}) {
        input.entries.push_back(block(0,8,{name,Storage::small,{288,16,1,1}}));
        input.entries.push_back(block(0,8,{name,Storage::small,{257,16,1,1}}));
    }
    for (const auto name : {"q4_K","q5_K","q6_K"}) {
        input.entries.push_back(block(0,4,{name,Storage::k_block,{4096,262144,1,1}}));
        input.entries.push_back(block(0,4,{name,Storage::k_block,{288,16,1,1}}));
    }
    for (auto dims : std::array<std::array<Signed,4>,6>{{
              {224,16,1,1},{4352,16,1,1},{256,15,1,1},{256,262145,1,1},
              {256,16,2,1},{256,16,1,2}}}) {
        input.entries.push_back(block(0,3,{"q4_K",Storage::k_block,dims}));
    }
    input.entries.push_back(block(0,1,{"iq2_xxs",Storage::other_quantized,{256,16,1,1}}));
    const auto r = inspect_weights<K>(full,input);
    CHECK(r && r->shapes.quantized && r->shapes.excluded == 13 && r->shapes.f16 == 0);
    CHECK(r->shapes.rows == std::vector<Signed>{16,16,16,262144,262144,262144});
    CHECK(r->shapes.candidates.size() == 6);
    for (const auto name : {"q4_0","q5_0","q8_0","q4_K","q5_K","q6_K"})
        CHECK(r->shapes.candidates.at(name) == 1);
}

void oracle() {
    std::mt19937_64 random{404};
    for (int n=0; n<10000; ++n) {
        const Count file = random()%8000, data = random()%2000;
        const Count offset = random()%4000, size = random()%2000;
        const Count tail = random()%200;
        const Memory source{{block(offset,size),block(0,tail,bf16,true)}};
        const auto a = inspect_weights<A>({b(file),b(data)},source);
        const auto c = inspect_weights<B>({b(file),b(data)},source);
        CHECK(a && c);
        CHECK(a->complete == (data+offset+size <= file && data+tail <= file));
        CHECK(a->complete == c->complete);
        CHECK(a->weights.total == b(size+tail) && a->weights.total == c->weights.total);
        CHECK(a->weights.histogram == c->weights.histogram && a->weights.head == b(tail));
        CHECK(a->weights.dominant == (size > tail ? "f32" : tail ? "bf16" : ""));
    }
}
void geometry() {
    constexpr Geometry request{2048,128,64,4};
    CHECK(shape(request,0) == request);
    CHECK(shape(request,max32) == request);
    CHECK(shape(request,512) == Geometry{512,128,64,4});
    CHECK(shape(request,96) == Geometry{96,96,64,4});
    CHECK(shape(request,48) == Geometry{48,48,48,4});
    CHECK(shape({64,64,32,0},1) == Geometry{1,1,1,0});
    CHECK(shape(request,5) == Geometry{5,5,5,4});
    reject(shape(request,4),E::window_exceeds_selected_context);
    for (Geometry g : {Geometry{63,8,8,0},Geometry{1048577,8,8,0},Geometry{64,65,16,0},
         Geometry{64,0,1,0},Geometry{70000,66000,8,0},Geometry{64,4,8,0},Geometry{64,4,0,0},
         Geometry{64,32,1,-1},Geometry{64,32,32,32}})
        reject(shape(g,128),E::invalid_batch_geometry);
}
void run(int id) {
    switch (id) {
    case 1:
        CHECK(check_identity({std::string(96,'a'),"model",true,1}));
        reject(check_identity({"","model",true,1}),E::unsupported_gguf_architecture);
        reject(check_identity({"test","model",false,1}),E::unsupported_gguf_architecture);
        reject(check_identity({std::string(97,'a'),"model",true,1}),E::unsupported_gguf_architecture);
        reject(check_identity({"a","adapter",true,2}),E::unsupported_gguf_kind);
        reject(check_identity({"a","model",true,2}),E::selection_requires_single_gguf);
        CHECK(check_experts({0,0}) && check_experts({32,32}));
        reject(check_experts({32,33}),E::invalid_expert_geometry);
        break;
    case 2: {
        constexpr std::array<std::uint32_t,4> values{8,max32,0,52};
        const auto bytes = std::as_bytes(std::span{values});
        std::array<std::byte,sizeof(values)+1> unaligned{};
        std::memcpy(unaligned.data()+1,bytes.data(),bytes.size());
        CHECK(array_max(bytes) == max32);
        CHECK(array_max(std::span{unaligned}.subspan(1)) == max32);
        reject(array_max({}),E::invalid_gguf_integer);
        reject(array_max(std::span{unaligned}),E::invalid_gguf_integer);
        break;
    }
    case 3: spans<A>(); spans<B>(); break;
    case 4: large<A>(); large<B>(); break;
    case 5: {
        auto r = inspect_weights<A>(full,Memory{{block(0,10),block(10,8,bf16,true),block(18,2,bf16)}});
        CHECK(r && r->weights.dominant == "bf16" && r->weights.total == b(20));
        CHECK(r->weights.histogram.at("f32") == 10 && r->weights.histogram.at("bf16") == 10);
        CHECK(r->weights.output == "bf16" && r->weights.head == b(8));
        CHECK(!r->shapes.quantized && !r->shapes.f16);
        break;
    }
    case 6: floats<A>(); floats<B>(); break;
    case 7: quants<A>(); quants<B>(); break;
    case 8: oracle(); break;
    case 9: geometry(); break;
    case 10: {
        CHECK(check_payload(true,false) && check_payload(true,true) && check_payload(false,true));
        reject(check_payload(false,false),E::truncated_gguf_weights);
        bool caught = false;
        try { (void)inspect_weights<A>(full,Broken{}); }
        catch (const std::runtime_error& ex) { caught = std::string_view{ex.what()} == "source_ended"; }
        CHECK(caught);
        break;
    }
    default: CHECK(false);
    }
}
} // namespace
int main(int argc, char** argv) { return test::run(argc,argv,10,run); }
