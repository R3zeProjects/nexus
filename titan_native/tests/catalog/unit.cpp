#include "titan/catalog.hpp"
#include "nexus_next/model_source.hpp"
#include "../assertions.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory_resource>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {
using namespace titan::catalog::v1;
using U = std::uint64_t;
using W = std::uint32_t;
using E = Error;
using K = Kind;
using B = std::vector<std::byte>;
using V = std::string_view;
using namespace std::literals;
constexpr U top = std::numeric_limits<U>::max();

struct Stream {
    B bytes;
    template<class T> void put(T value) {
        const auto array = std::bit_cast<std::array<std::byte,sizeof(T)>>(value);
        for (auto v:array) bytes.push_back(v);
    }
    void append(std::span<const std::byte> data) {
        for (auto v:data) bytes.push_back(v);
    }
    void text(V value) {
        put(U(value.size()));
        append(std::as_bytes(std::span(value)));
    }
};
static_assert(std::endian::native == std::endian::little);
template<class T> B word(T v) { Stream s; s.put(v); return s.bytes; }
B string(V v) { Stream s; s.text(v); return s.bytes; }
B array(W type, U count, const B& raw={}) {
    Stream s; s.put(type); s.put(count); s.append(raw); return s.bytes;
}

struct Kv { std::string name; W kind; B value; };
struct Tn {
    std::string name{"output.weight"};
    std::vector<U> shape{2,2};
    W format{};
    U offset{};
};
struct Fixture {
    std::vector<Kv> keys{{"general.architecture",8,string("llama")}};
    std::vector<Tn> tensors{Tn{}};
    W version{3};
    U alignment{32};
    B prefix() const {
        Stream s;
        s.put(W{0x46554747}); s.put(version); s.put(U(tensors.size())); s.put(U(keys.size()));
        for (const auto& k : keys) { s.text(k.name); s.put(k.kind); s.append(k.value); }
        for (const auto& t : tensors) {
            s.text(t.name); s.put(W(t.shape.size()));
            for (auto n:t.shape) s.put(n);
            s.put(t.format); s.put(t.offset);
        }
        return s.bytes;
    }
    B make(U payload=16) const {
        B data=prefix();
        data.resize((data.size()+alignment-1)/alignment*alignment+payload);
        return data;
    }
    Fixture& set(V name,W kind,B value) {
        keys.push_back({std::string(name),kind,std::move(value)});
        return *this;
    }
};

struct Temporary {
    std::array<char,39> path{};
    Temporary() {
        constexpr V pattern="/tmp/nexus-catalog-test-XXXXXX";
        std::copy(pattern.begin(),pattern.end(),path.begin());
        const int file=mkstemp(path.data());
        CHECK(file>=0); CHECK(::close(file)==0);
    }
    Temporary(const Temporary&)=delete;
    Temporary& operator=(const Temporary&)=delete;
    ~Temporary() { static_cast<void>(::unlink(path.data())); }
    void write(std::span<const std::byte> data) const {
        auto* file=std::fopen(path.data(),"wb");
        CHECK(file && (data.empty() || std::fwrite(data.data(),1,data.size(),file)==data.size()));
        CHECK(std::fclose(file)==0);
    }
};

Owner good(const B& data, Options options={}) {
    Memory input{data};
    auto received=scan(input,options);
    if (!received) std::cerr << reason(received.error().code) << " @" << received.error().offset << '\n';
    CHECK(received);
    return std::move(*received);
}
void reject(const B& data, E why,Options options={}) {
    Memory input{data};
    auto got=scan(input,options);
    if (!got && got.error().code!=why)
        std::cerr << reason(why) << " expected, got " << reason(got.error().code) << '\n';
    CHECK(!got && got.error().code==why);
}
struct Instrument final:SourceV1 {
    Memory actual;
    U declared{},calls{},read_to{};
    E fail=E::ok;
    mutable U verifies{};
    std::stop_source* stop{};
    bool changed=false;
    explicit Instrument(const B& data):actual(data),declared(data.size()){}
    U extent() const noexcept override {return declared;}
    E read(U from, std::span<std::byte> data) noexcept override {
        ++calls; read_to=std::max(read_to,from+data.size());
        if (stop && calls==4) stop->request_stop();
        if (calls==4 && fail!=E::ok) return fail;
        return actual.read(from,data);
    }
    E verify() const noexcept override {
        ++verifies;return changed && verifies>1 ? E::model_source_changed : E::ok;
    }
};
struct Broken final:std::pmr::memory_resource {
    void* do_allocate(std::size_t,std::size_t) override { throw std::bad_alloc(); }
    void do_deallocate(void*,std::size_t,std::size_t) override {}
    bool do_is_equal(const std::pmr::memory_resource& o) const noexcept override {return this==&o;}
};

void read_back() {
    static_assert(!std::is_copy_constructible_v<Catalog> && !std::is_copy_constructible_v<Owner>);
    for (W v:{2U,3U}) {
        Fixture f; f.version=v;
        auto b=f.make();
        Temporary t; t.write(b);
        auto file=nexus::next::v1::ModelSource::open(t.path.data());
        CHECK(file);
        File disk{*file};
        Memory mem{b};
        for (SourceV1* s:std::array<SourceV1*,3>{&mem,&disk,&mem}) {
            auto result=scan(*s);CHECK(result);Owner moved=std::move(*result);
            CHECK(!*result && moved->header().version==v && moved->header().alignment==32);
            CHECK(moved->header().data_offset+16==b.size() && moved->entries().size()==1);
            CHECK(moved->summary().weights.total.count()==16 && moved->profile().family=="llama");
            CHECK(moved->profile().architecture=="llama" && moved->header().fields==1);
        }
        CHECK(std::ftell(file->borrow())==0);
        auto catalog=good(b);
        std::fill(b.begin(),b.end(),std::byte{0});
        CHECK(catalog->profile().architecture=="llama" && catalog->tensor("output.weight"));
        std::array<std::byte,4> end{};
        CHECK(mem.read(b.size()-4,end)==E::ok && mem.read(b.size()-3,end)==E::short_read);
        CHECK(disk.read(top,end)==E::short_read);
    }
}

template<class T> void check_value(const Catalog& c, V name,T expected,bool repeated) {
    const auto* f=c.find(name); CHECK(f);
    CHECK(f->size()==(repeated?2U:1U));
    CHECK((f->type()==K::array)==repeated);
    for (U i=0;i<f->size();++i) {
        const auto item=f->at(i); CHECK(item && std::holds_alternative<T>(*item));
        CHECK(std::get<T>(*item)==expected);
    }
    CHECK(!f->at(f->size()) && f->at(top).error()==E::invalid_index);
}
void atoms(bool repeated) {
    Fixture f;
    auto put=[&](V name,W k,const B& data) {
        if (!repeated) { f.set(name,k,data);return; }
        Stream both;both.append(data);both.append(data); f.set(name,9,array(k,2,both.bytes));
    };
    put("a",0,word(std::uint8_t{255})); put("b",1,word(std::int8_t{-128}));
    put("c",2,word(std::uint16_t{65535}));put("d",3,word(std::int16_t{-32768}));
    put("e",4,word(std::uint32_t{4294967295U}));put("f",5,word(INT32_MIN));
    put("g",6,word(-2.75F));put("h",7,word(std::uint8_t{1}));put("i",8,string("a\0b"sv));
    put("j",10,word(top));put("k",11,word(INT64_MIN));put("l",12,word(-0.25));
    put("ieee",6,word(W{0x7fc00100}));
    f.set("empty",9,array(1,0));
    const auto c=good(f.make());
    CHECK(c->fields().size()==f.keys.size());
    for (const auto& [key,field]:c->fields()) CHECK(c->find(key)==&field);
    check_value(*c,"a",std::uint8_t{255},repeated);check_value(*c,"b",std::int8_t{-128},repeated);
    check_value(*c,"c",std::uint16_t{65535},repeated);check_value(*c,"d",std::int16_t{-32768},repeated);
    check_value(*c,"e",std::uint32_t{4294967295U},repeated);check_value(*c,"f",INT32_MIN,repeated);
    check_value(*c,"g",-2.75F,repeated);check_value(*c,"h",true,repeated);check_value(*c,"i","a\0b"sv,repeated);
    check_value(*c,"j",top,repeated);check_value(*c,"k",INT64_MIN,repeated);check_value(*c,"l",-0.25,repeated);
    const auto floating=c->find("ieee")->at(0);
    CHECK(floating && std::bit_cast<W>(std::get<float>(*floating))==0x7fc00100U);
    CHECK(c->find("empty")->size()==0 && c->find("empty")->element()==K::i8);
    CHECK(c->find("empty")->at(0).error()==E::invalid_index && c->find("other")==nullptr);
    if (!repeated) return;
    reject(Fixture{}.set("x",7,word(std::uint8_t{2})).make(),E::invalid_boolean);
    reject(Fixture{}.set("x",9,array(7,1,word(std::uint8_t{255}))).make(),E::invalid_boolean);
    reject(Fixture{}.set("x",13,{}).make(),E::unsupported_metadata_type);
    reject(Fixture{}.set("x",9,array(100,0)).make(),E::unsupported_metadata_type);
    reject(Fixture{}.set("x",9,array(9,0)).make(),E::unsupported_array);
}

void truncation() {
    Fixture f;const auto b=f.make();const auto end=f.prefix().size();
    for (std::size_t i=0;i<b.size();++i) {
        Memory input{std::span<const std::byte>(b).first(i)};
        auto result=scan(input);CHECK(!result);
        CHECK(result.error().code==(i<end?E::truncated_header:E::truncated_gguf_weights));
    }
    B magic=b;magic[1]=std::byte{1};reject(magic,E::bad_magic);
    for (W v:{0U,1U,4U,0xffffffffU}) {f.version=v;reject(f.make(),E::unsupported_version);}
    for (W v:{0x02000000U,0x03000000U}) {f.version=v;reject(f.make(),E::unsupported_endian);}
}
void limits() {
    Fixture f;auto b=f.make();
    Options o;o.header_bytes=f.prefix().size();CHECK(good(b,o));--o.header_bytes;reject(b,E::limit_exceeded,o);
    o={};o.tensors=65537;reject(b,E::invalid_limits,o);o={};o.header_bytes=0;reject(b,E::invalid_limits,o);
    o={};o.string_bytes=4;reject(b,E::limit_exceeded,o);
    o={};o.fields=1;reject(Fixture{}.set("x",0,word(std::uint8_t{})).make(),E::limit_exceeded,o);
    o={};o.array_items=2;reject(Fixture{}.set("x",9,array(0,3,B(3))).make(),E::limit_exceeded,o);
    for (const auto at:{8U,16U}) {auto bad=b;std::memset(bad.data()+at,255,8);reject(bad,E::limit_exceeded);}
    reject(Fixture{}.set("x",9,array(0,top)).make(),E::limit_exceeded);
    reject(Fixture{}.set("x",8,word(top)).make(),E::limit_exceeded);
    o={};Broken broken;o.upstream=&broken;reject(b,E::allocation_failed,o);
    o.upstream=nullptr;reject(b,E::invalid_limits,o);
    const std::string long_text((1U<<16)+19U,'x');
    auto wide=Fixture{}.set("payload",8,string(long_text)).make();
    o={};o.string_bytes=long_text.size();
    const auto c=good(wide,o);
    CHECK(std::get<V>(*c->find("payload")->at(0))==long_text);
    --o.string_bytes;reject(wide,E::limit_exceeded,o);
}
void names() {
    for (V name:std::array<V,4>{"","a\0b"sv,"к",std::string_view("\1")})
        reject(Fixture{}.set(name,4,word(W{})).make(),E::invalid_key);
    reject(Fixture{}.set(std::string(65536,'x'),4,word(W{})).make(),E::invalid_key);
    CHECK(good(Fixture{}.set(std::string(65535,'k'),4,word(W{})).make()));
    reject(Fixture{}.set("general.architecture",8,string("llama")).make(),E::duplicate_key);
    Fixture f;
    for (const auto& name:std::array<std::string,3>{"",std::string("x\0b",3),std::string(64,'x')}) {
        f.tensors[0].name=name;reject(f.make(),E::invalid_tensor_name);
    }
    f.tensors[0].name=std::string(63,'x'); CHECK(good(f.make()));
    f.tensors.push_back(f.tensors[0]);f.tensors.back().offset=32;reject(f.make(48),E::duplicate_tensor);
}
void geometry() {
    for (W n:{0U,2U,4U,24U,131072U})reject(Fixture{}.set("general.alignment",4,word(n)).make(),E::invalid_alignment);
    reject(Fixture{}.set("general.alignment",10,word(U{32})).make(),E::invalid_alignment);
    for (W n:{8U,32U,64U,65536U}) {
        Fixture f; f.alignment=n;f.set("general.alignment",4,word(n));CHECK(good(f.make())->header().alignment==n);
    }
    Fixture f;auto& t=f.tensors[0];
    t.shape={};reject(f.make(),E::invalid_rank);t.shape={1,1,1,1,1};reject(f.make(),E::invalid_rank);
    t.shape={2,0};reject(f.make(),E::invalid_extent);t.shape={top};reject(f.make(),E::invalid_extent);
    t.shape={U{1}<<62,2};reject(f.make(),E::arithmetic_overflow);
    t.shape={U{1}<<62};reject(f.make(),E::arithmetic_overflow);
    t.shape={1};t.offset=top-31;reject(f.make(),E::arithmetic_overflow);
}

void layouts() {
    // Measured independently on the reference. Zero marks removed storage tags.
    constexpr std::array<unsigned,44> bytes{
        4,2,18,20,0,0,22,24,34,36,84,110,144,176,210,292,66,74,98,50,18,110,82,136,
        1,2,4,8,8,56,2,0,0,0,54,66,0,0,0,17,36,18,18,1};
    constexpr std::array<unsigned,44> widths{
        1,1,32,32,0,0,32,32,32,32,256,256,256,256,256,256,256,256,256,256,32,256,256,256,
        1,1,1,1,1,256,1,0,0,0,256,256,0,0,0,32,64,128,64,1};
    unsigned accepted{};
    for (W i=0;i<bytes.size();++i) {
        Fixture f;auto& t=f.tensors[0];t.format=i;t.shape={widths[i]?widths[i]:1,2,3,4};
        if (!widths[i]) {reject(f.make(),E::unsupported_tensor_type);continue;}
        ++accepted;
        const auto n=bytes[i]*24;
        auto c=good(f.make(n));const auto& d=c->entries().front();
        CHECK(d.rank==4 && d.extent[0]==widths[i] && d.extent[3]==4);
        CHECK(d.code==i && d.bytes==n && d.start==c->header().data_offset && d.offset==0);
        if (widths[i]>1) {t.shape[0]--;reject(f.make(n),E::invalid_block);}
    }
    CHECK(accepted==36);
    Fixture f;f.tensors[0].format=0xffffffffU;reject(f.make(),E::unsupported_tensor_type);
    f.tensors[0].format=44;reject(f.make(),E::unsupported_tensor_type);
    f.tensors[0]={"line",{1},0,0};
    CHECK(good(f.make(4))->entries()[0].extent==std::array<U,4>{1,1,1,1});
    f.tensors[0]={"volume",{2,3,4},0,0};
    CHECK(good(f.make(96))->entries()[0].extent==std::array<U,4>{2,3,4,1});
}
void offsets() {
    Fixture f;f.tensors.clear();reject(f.make(0),E::missing_gguf_weights);
    f.tensors={{"A",{4},0,0},{"B",{1},0,32}};
    auto c=good(f.make(36));
    CHECK(c->tensor("B") && c->tensor("B")->offset==32);
    CHECK(c->tensor("A")->start+32==c->tensor("B")->start);
    CHECK(c->tensor("B")->bytes==4 && !c->tensor("b"));
    CHECK(c->entries()[0].name=="A" && c->entries()[1].name=="B");
    reject(f.make(35),E::truncated_gguf_weights);
    f.tensors[1].offset=16;reject(f.make(64),E::misaligned_offset);
    f.tensors[1].offset=0;reject(f.make(64),E::overlapping_tensor);
    f.tensors[1].offset=64;reject(f.make(100),E::invalid_offset);
}
void profile() {
    Fixture f;f.keys.clear();reject(f.make(),E::unsupported_gguf_architecture);
    for (V s:{"","unknown","llama5-development","clip","bert","llada","qwen3-other"}) {
        Fixture invalid;invalid.keys[0].value=string(s);reject(invalid.make(),E::unsupported_gguf_architecture);
    }
    reject(Fixture{}.set("general.type",8,string("adapter")).make(),E::unsupported_gguf_kind);
    reject(Fixture{}.set("llama.attention.causal",7,word(std::uint8_t{})).make(),E::unsupported_noncausal_model);
    reject(Fixture{}.set("llama.context_length",5,word(std::int32_t{-1})).make(),E::invalid_gguf_integer);
    reject(Fixture{}.set("llama.block_count",10,word(top)).make(),E::invalid_gguf_integer);
    reject(Fixture{}.set("llama.embedding_length",9,array(4,0)).make(),E::invalid_gguf_integer);
    reject(Fixture{}.set("llama.expert_used_count",4,word(W{1})).make(),E::invalid_expert_geometry);
}
void split() {
    reject(Fixture{}.set("split.count",2,word(std::uint16_t{2})).make(),E::selection_requires_single_gguf);
    reject(Fixture{}.set("split.count",4,word(W{0})).make(),E::invalid_split);
    reject(Fixture{}.set("split.no",2,word(std::uint16_t{4})).make(),E::invalid_split);
    reject(Fixture{}.set("split.tensors.count",5,word(std::int32_t{2})).make(),E::invalid_split);
    reject(Fixture{}.set("split.tensors.count",5,word(std::int32_t{-1})).make(),E::invalid_split);
    reject(Fixture{}.set("general.type",4,word(W{0})).make(),E::invalid_gguf_type);
    reject(Fixture{}.set("llama.attention.causal",0,word(std::uint8_t{1})).make(),E::invalid_gguf_type);
    Fixture f;Stream values;
    for (W i:{4U,9U,1U}) values.put(i);
    f.set("split.count",2,word(std::uint16_t{1})).set("split.no",2,word(std::uint16_t{}))
     .set("split.tensors.count",5,word(std::int32_t{1})).set("llama.expert_count",9,array(4,3,values.bytes))
     .set("llama.expert_used_count",0,word(std::uint8_t{4})).set("tokenizer.chat_template",8,string("chat"))
     .set("llama.context_length",10,word(U{2048})).set("general.file_type",4,word(W{17}));
    auto c=good(f.make());const auto& m=c->profile();
    CHECK(m.context==2048 && m.experts==9 && m.used==4 && m.chat && m.file_type==17);
}
void faults() {
    const auto b=Fixture{}.make();Instrument input{b};
    std::stop_source stop;stop.request_stop();
    Options rule;rule.stop=stop.get_token();
    CHECK(scan(input,rule).error().code==E::cancelled && input.calls==0);
    stop=std::stop_source{};rule.stop=stop.get_token();input.stop=&stop;
    CHECK(scan(input,rule).error().code==E::cancelled && input.calls==4);
    for (auto e:{E::short_read,E::model_file_io_error}) {
        Instrument broken{b};broken.fail=e;
        auto result=scan(broken);CHECK(!result && result.error().code==e && result.error().offset==16);
    }
    Instrument unstable{b};unstable.changed=true;
    CHECK(scan(unstable).error().code==E::model_source_changed);
    for (int i=0;i<=static_cast<int>(E::internal_error);++i) {
        const auto id=static_cast<E>(i);
        CHECK(!reason(id).empty() && (reason(id)=="internal_error")== (id==E::internal_error));
    }
    CHECK(good(b));
}
void files() {
    auto count=[](){auto d=std::filesystem::directory_iterator("/proc/self/fd");
        return std::distance(d,std::filesystem::directory_iterator{});};
    CHECK(inspect("").error().code==E::invalid_model_path);
    CHECK(inspect("a\0b"sv).error().code==E::invalid_model_path);
    CHECK(inspect(".").error().code==E::model_not_regular);
    nexus::next::v1::ModelSource empty;
    File closed{empty};CHECK(scan(closed).error().code==E::model_source_closed);
    std::string former;
    const auto before=count();
    {
        Temporary t;former=t.path.data();t.write(Fixture{}.make());
        for (int i=0;i<32;++i)CHECK(inspect(former));
        auto binding=nexus::next::v1::ModelSource::open(former);CHECK(binding);
        File file{*binding};t.write({});
        CHECK(scan(file).error().code==E::model_source_changed);
        for (int i=0;i<32;++i)CHECK(inspect(former).error().code==E::truncated_header);
    }
    CHECK(inspect(former).error().code==E::model_not_found);
    CHECK(count()==before);
}
void families() {
    const auto names=architectures();CHECK(names.size()==165);
    std::vector<V> seen;
    for (auto name:names) {
        CHECK(std::find(seen.begin(),seen.end(),name)==seen.end());seen.push_back(name);
        Fixture f;f.keys[0].value=string(name);
        auto c=good(f.make());CHECK(c->profile().architecture==name);
        CHECK(c->summary().weights.output=="f32" && c->summary().weights.head.count()==16);
        CHECK(c->summary().complete && !c->summary().shapes.quantized);
    }
    for (const auto& pair:std::array<std::pair<V,V>,8>{
           {{"llama","llama"},{"qwen3","qwen"},{"qwen4exp","qwen4"},{"phi3","phi"},
            {"gemma3","gemma"},{"gpt-oss","gpt"},{"mamba","state"},{"bloom","generic"}}}) {
        Fixture f;f.keys[0].value=string(pair.first);CHECK(good(f.make())->profile().family==pair.second);
    }
    Fixture f; f.tensors={{"output.weight",{256,16},12,0}};
    auto c=good(f.make(144*16));CHECK(c->summary().shapes.candidates.at("q4_K")==1);
}
void resources() {
    Fixture f;const auto b=f.make();auto c=good(b);
    const auto peak=c->reserved_peak();CHECK(peak>1 && peak<(1U<<20));
    Options o;o.storage_bytes=peak;CHECK(good(b,o));--o.storage_bytes;reject(b,E::limit_exceeded,o);
    f.tensors[0].shape={U{1}<<33};
    const auto description=f.prefix();Instrument source{description};
    source.declared=(U{1}<<35)+f.make(0).size();
    auto result=scan(source);CHECK(result && (*result)->entries().front().bytes==(U{1}<<35));
    CHECK(source.read_to==description.size());
    std::atomic<int> done{};
    {
        std::array<std::jthread,4> readers;
        for (auto& th:readers) th=std::jthread([&]{
            for (int i=0;i<32;++i) {
                Memory input{b};auto found=scan(input);
                if (found && (*found)->summary().weights.head.count()==16) ++done;
            }
        });
    }
    CHECK(done==128);
    std::cout << "small_catalog_peak="<<peak<<" bytes; virtual_body="<<(U{1}<<35)
              <<" bytes; requested_prefix="<<source.read_to<<" bytes\n";
}

void run(int n) {
    switch (n) {
    case 1:return read_back(); case 2:return atoms(false);case 3:return atoms(true);
    case 4:return truncation();case 5:return limits();case 6:return names();case 7:return geometry();
    case 8:return layouts();case 9:return offsets();case 10:return profile();case 11:return split();
    case 12:return faults();case 13:return files();case 14:return families();case 15:return resources();
    default:std::abort();
    }
}
} // namespace
int main(int argc,char** argv) { return test::run(argc,argv,15,run); }
