#include "titan/catalog_layout.hpp"

#include "nexus_next/checked_bounds.hpp"
#include "nexus_next/routing.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <new>
#include <type_traits>

namespace titan::catalog::v1 {
namespace nx = nexus::next::v1;
namespace {
static_assert(std::endian::native==std::endian::little);
static_assert(sizeof(std::size_t)==8 && sizeof(float)==4 && sizeof(double)==8);
static_assert(std::numeric_limits<float>::is_iec559 && std::numeric_limits<double>::is_iec559);

using E=Error;
constexpr std::array<std::size_t,13> widths{1,1,2,2,4,4,4,1,0,0,8,8,8};
constexpr auto largest = std::numeric_limits<Count>::max();
constexpr auto signed_limit = static_cast<Count>(std::numeric_limits<std::int64_t>::max());
struct QuotaExceeded final {};
[[noreturn]] void reject(E code) { throw code; }
void ensure(bool expected,E code) { if (!expected) reject(code); }

Count add(Count left,Count right) {
    auto total=nx::CheckedBounds::add_count(left,right);
    if (!total) reject(E::arithmetic_overflow);
    return *total;
}
Count product(Count left,Count right,Count ceiling=largest) {
    if (left && right>ceiling/left) reject(E::arithmetic_overflow);
    return left*right;
}
Count rounded(Count position,Word alignment) {
    auto result=nx::align_up<nx::CheckedBounds>(nx::Bytes{position},nx::Bytes{Count(alignment)});
    if (!result) reject(E::arithmetic_overflow);
    return result->count();
}
template<class T>
T unpack(const std::byte* ptr) noexcept {
    T value{};
    std::memcpy(&value,ptr,sizeof(T));
    return value;
}

bool valid(const Options& o) noexcept {
    const Options d;
    return o.header_bytes && o.header_bytes<=d.header_bytes &&
           o.storage_bytes && o.storage_bytes<=d.storage_bytes &&
           o.string_bytes && o.string_bytes<=d.string_bytes &&
           o.array_items && o.array_items<=d.array_items &&
           o.fields && o.fields<=d.fields && o.tensors && o.tensors<=d.tensors &&
           o.upstream!=nullptr;
}
class Cursor final {
    SourceV1& source_;
    const Options& options_;
    Count size_,pos_{};
public:
    Cursor(SourceV1& source,const Options& options) noexcept :
        source_(source), options_(options), size_(source.extent()) {}
    [[nodiscard]] Count position() const noexcept { return pos_; }
    [[nodiscard]] Count size() const noexcept { return size_; }
    void check_cancel() const { ensure(!options_.stop.stop_requested(),E::cancelled); }
    void check(Count bytes) const {
        check_cancel();
        ensure(bytes<=options_.header_bytes-pos_,E::limit_exceeded);
        ensure(bytes<=size_-pos_,E::truncated_header);
    }
    void read(std::span<std::byte> destination) {
        check(destination.size());
        while (!destination.empty()) {
            check_cancel();
            const auto part=destination.first(std::min<std::size_t>(destination.size(),64U<<10));
            const auto result=source_.read(pos_,part);
            if (result!=E::ok) reject(result);
            destination=destination.subspan(part.size());
            pos_+=part.size();
        }
    }
    template<class T>
    T raw() {
        static_assert(std::is_unsigned_v<T>);
        T value{};
        read(std::as_writable_bytes(std::span{&value,1}));
        return value;
    }
    Kind type() {
        const auto index=raw<Word>();
        ensure(index<widths.size(),E::unsupported_metadata_type);
        return static_cast<Kind>(index);
    }
    void text(std::pmr::string& value,Count limit,E bad) {
        const auto length=raw<Count>();
        ensure(length<=limit,bad);
        check(length);
        value.resize(length);
        read(std::as_writable_bytes(std::span(value)));
    }
};

// The caller has already checked each name, extent, type and offset.
class Geometry final {
    std::span<const Descriptor> entries_;
public:
    static constexpr int version=1;
    explicit Geometry(std::span<const Descriptor> entries) noexcept : entries_(entries) {}
    [[nodiscard]] Count size() const noexcept { return entries_.size(); }
    [[nodiscard]] nx::Tensor at(Count i) const {
        ensure(i<size(),E::invalid_index);
        const auto& d=entries_[i];
        const auto data=detail::block(d.code);
        nx::Layout dims{data.label,data.storage,{}};
        for (std::size_t j=0;j<4;++j) dims.extent[j]=static_cast<nx::Signed>(d.extent[j]);
        return {dims,nx::Bytes{d.offset},nx::Bytes{d.bytes},d.name=="output.weight"};
    }
};
static_assert(nx::TensorSourceV1<Geometry>);
} // namespace

View reason(Error code) noexcept {
    switch (code) {
#define TITAN_REASON(name) case Error::name: return #name
    TITAN_REASON(ok); TITAN_REASON(invalid_limits); TITAN_REASON(limit_exceeded);
    TITAN_REASON(allocation_failed); TITAN_REASON(cancelled);
    TITAN_REASON(invalid_model_path); TITAN_REASON(model_not_found);
    TITAN_REASON(model_not_regular); TITAN_REASON(model_source_closed);
    TITAN_REASON(model_file_io_error); TITAN_REASON(model_source_changed);
    TITAN_REASON(short_read); TITAN_REASON(bad_magic); TITAN_REASON(unsupported_version);
    TITAN_REASON(unsupported_endian); TITAN_REASON(truncated_header); TITAN_REASON(invalid_key);
    TITAN_REASON(duplicate_key); TITAN_REASON(invalid_boolean); TITAN_REASON(unsupported_metadata_type);
    TITAN_REASON(unsupported_array); TITAN_REASON(invalid_index); TITAN_REASON(invalid_gguf_type);
    TITAN_REASON(invalid_gguf_integer); TITAN_REASON(invalid_alignment);
    TITAN_REASON(unsupported_gguf_architecture); TITAN_REASON(unsupported_gguf_kind);
    TITAN_REASON(unsupported_noncausal_model); TITAN_REASON(selection_requires_single_gguf);
    TITAN_REASON(invalid_split); TITAN_REASON(invalid_expert_geometry);
    TITAN_REASON(missing_gguf_weights); TITAN_REASON(invalid_tensor_name);
    TITAN_REASON(duplicate_tensor); TITAN_REASON(invalid_rank); TITAN_REASON(invalid_extent);
    TITAN_REASON(unsupported_tensor_type); TITAN_REASON(invalid_block);
    TITAN_REASON(misaligned_offset); TITAN_REASON(overlapping_tensor); TITAN_REASON(invalid_offset);
    TITAN_REASON(arithmetic_overflow); TITAN_REASON(truncated_gguf_weights); TITAN_REASON(internal_error);
#undef TITAN_REASON
    }
    return "internal_error";
}

void* detail::Quota::do_allocate(std::size_t amount,std::size_t alignment) {
    if (amount>limit_-live_) throw QuotaExceeded{};
    void* memory=origin_->allocate(amount,alignment);
    live_+=amount;
    peak_=std::max(peak_,live_);
    return memory;
}
void detail::Quota::do_deallocate(void* pointer,std::size_t amount,std::size_t alignment) {
    origin_->deallocate(pointer,amount,alignment);
    live_-=amount;
}

std::expected<Atom,Error> Field::at(Count index) const noexcept {
    if (index>=count_) return std::unexpected(Error::invalid_index);
    if (element_==Kind::string) return Atom{View{strings_[index]}};
    const auto* p=packed_.data()+index*widths[static_cast<Word>(element_)];
    switch (element_) {
    case Kind::u8: return Atom{unpack<std::uint8_t>(p)};
    case Kind::i8: return Atom{unpack<std::int8_t>(p)};
    case Kind::u16: return Atom{unpack<std::uint16_t>(p)};
    case Kind::i16: return Atom{unpack<std::int16_t>(p)};
    case Kind::u32: return Atom{unpack<Word>(p)};
    case Kind::i32: return Atom{unpack<std::int32_t>(p)};
    case Kind::f32: return Atom{unpack<float>(p)};
    case Kind::boolean: return Atom{*p!=std::byte{}};
    case Kind::u64: return Atom{unpack<Count>(p)};
    case Kind::i64: return Atom{unpack<std::int64_t>(p)};
    case Kind::f64: return Atom{unpack<double>(p)};
    default: return std::unexpected(Error::unsupported_metadata_type);
    }
}
const Field* Catalog::find(View key) const noexcept {
    const auto it=fields_.find(key);
    return it==fields_.end()?nullptr:&it->second;
}
const Descriptor* Catalog::tensor(View name) const noexcept {
    const auto it=names_.find(name);
    return it==names_.end()?nullptr:&tensors_[it->second];
}

namespace {
template<class T>
T get(const Field& f, Count index=0) {
    const auto cell=f.at(index);
    if (cell) if (const auto* p=std::get_if<T>(&*cell)) return *p;
    reject(E::invalid_gguf_type);
}
View text(const Catalog& c,View key,View fallback={}) {
    const auto* f=c.find(key);
    if (!f) return fallback;
    ensure(f->type()==Kind::string,E::invalid_gguf_type);
    return get<View>(*f);
}
Word integer(const Catalog& c,View name, Word fallback=0,bool array=true) {
    const auto* f=c.find(name);
    if (!f) return fallback;
    switch (f->type()) {
    case Kind::u8: return get<std::uint8_t>(*f);
    case Kind::u16: return get<std::uint16_t>(*f);
    case Kind::u32: return get<Word>(*f);
    case Kind::u64: {
        const auto n=get<Count>(*f);
        ensure(n<=UINT32_MAX,E::invalid_gguf_integer);
        return static_cast<Word>(n);
    }
    case Kind::array: {
        ensure(array && f->element()==Kind::u32 && f->size(),E::invalid_gguf_integer);
        Word result{};
        for (Count i=0;i<f->size();++i) result=std::max(result,get<Word>(*f,i));
        return result;
    }
    default: reject(E::invalid_gguf_integer);
    }
}

void single(const Catalog& c) {
    const Word parts=integer(c,"split.count",1,false);
    ensure(parts<=1,E::selection_requires_single_gguf);
    ensure(parts && integer(c,"split.no",0,false)==0,E::invalid_split);
    constexpr View key="split.tensors.count";
    if (const auto* total=c.find(key)) {
        if (total->type()==Kind::i32) {
            const auto signed_count=get<std::int32_t>(*total);
            ensure(signed_count>=0 && static_cast<Count>(signed_count)==c.header().tensors,E::invalid_split);
        } else {
            ensure(integer(c,key,0,false)==c.header().tensors,E::invalid_split);
        }
    }
}
Word alignment(const Catalog& c) {
    const auto* f=c.find("general.alignment");
    if (!f) return 32;
    ensure(f->type()==Kind::u32,E::invalid_alignment);
    const auto n=get<Word>(*f);
    ensure(n>=8 && n<=65536 && std::has_single_bit(n),E::invalid_alignment);
    return n;
}
Profile describe(const Catalog& c) {
    Profile m;
    m.architecture=text(c,"general.architecture");
    ensure(detail::classify(m),E::unsupported_gguf_architecture);
    ensure(text(c,"general.type","model")=="model",E::unsupported_gguf_kind);
    single(c);
    const auto prefix=std::string{m.architecture}+".";
    if (const auto* causal=c.find(prefix+"attention.causal")) {
        ensure(causal->type()==Kind::boolean,E::invalid_gguf_type);
        ensure(get<bool>(*causal),E::unsupported_noncausal_model);
    }
    m.context=integer(c,prefix+"context_length");
    m.blocks=integer(c,prefix+"block_count");
    m.width=integer(c,prefix+"embedding_length");
    m.experts=integer(c,prefix+"expert_count");
    m.used=integer(c,prefix+"expert_used_count");
    m.file_type=integer(c,"general.file_type",UINT32_MAX);
    m.chat=c.find("tokenizer.chat_template")!=nullptr;
    ensure(nx::check_experts({m.experts,m.used}).has_value(),E::invalid_expert_geometry);
    nx::Features features;
    features.stateful=m.recurrent || m.hybrid;
    features.experts=m.experts>0;
    const auto rule=nx::Families::standard().choose({m.architecture,"model",features},"auto");
    ensure(rule.has_value(),E::unsupported_gguf_architecture);
    m.family=rule->name;
    return m;
}
} // namespace

class Reader final {
    Cursor cursor_;
    const Options& options_;
    std::unique_ptr<Catalog> draft_;

    void header() {
        auto& h=draft_->header_;
        ensure(cursor_.raw<Word>()==0x46554747U,E::bad_magic);
        h.version=cursor_.raw<Word>();
        ensure(h.version!=0x02000000U && h.version!=0x03000000U,E::unsupported_endian);
        ensure(h.version==2 || h.version==3,E::unsupported_version);
        h.tensors=cursor_.raw<Count>();
        h.fields=cursor_.raw<Count>();
        ensure(h.fields<=options_.fields && h.tensors<=options_.tensors,E::limit_exceeded);
        ensure(h.tensors!=0,E::missing_gguf_weights);
        h.file_bytes=cursor_.size();
    }
    void value(Field& field) {
        field.element_=field.type_=cursor_.type();
        field.count_=1;
        if (field.type_==Kind::array) {
            field.element_=cursor_.type();
            ensure(field.element_!=Kind::array,E::unsupported_array);
            field.count_=cursor_.raw<Count>();
            ensure(field.count_<=options_.array_items,E::limit_exceeded);
        }
        if (field.element_==Kind::string) {
            cursor_.check(product(field.count_,sizeof(Count)));
            field.strings_.reserve(field.count_);
            for (Count i=0;i<field.count_;++i) {
                auto& cell=field.strings_.emplace_back();
                cursor_.text(cell,options_.string_bytes,E::limit_exceeded);
            }
            return;
        }
        const Count bytes=product(field.count_,widths[static_cast<Word>(field.element_)]);
        cursor_.check(bytes);
        field.packed_.resize(bytes);
        cursor_.read(field.packed_);
        if (field.element_==Kind::boolean) {
            ensure(std::ranges::all_of(field.packed_,[](std::byte b){return b<=std::byte{1};}),E::invalid_boolean);
        }
    }
    void metadata() {
        auto& c=*draft_;
        for (Count i=0;i<c.header_.fields;++i) {
            std::pmr::string key{&c.quota_};
            cursor_.text(key,65535,E::invalid_key);
            ensure(!key.empty() && std::ranges::all_of(key,[](char ch){
                return ch>=32 && ch<=126;
            }),E::invalid_key);
            auto [entry,added]=c.fields_.try_emplace(std::move(key),&c.quota_);
            ensure(added,E::duplicate_key);
            value(entry->second);
        }
        c.header_.alignment=alignment(c);
        c.profile_=describe(c);
    }

    void dimensions(Descriptor& d) {
        d.rank=cursor_.raw<Word>();
        ensure(d.rank>0 && d.rank<=4,E::invalid_rank);
        Count elements=1;
        for (Word i=0;i<d.rank;++i) {
            const auto n=cursor_.raw<Count>();
            ensure(n && n<=signed_limit,E::invalid_extent);
            d.extent[i]=n;
            elements=product(elements,n,signed_limit);
        }
        d.code=cursor_.raw<Word>();
        const auto block=detail::block(d.code);
        ensure(block.values!=0,E::unsupported_tensor_type);
        ensure(d.extent[0]%block.values==0,E::invalid_block);
        d.bytes=product(elements/block.values,block.bytes);
    }
    void descriptors() {
        auto& c=*draft_;
        const auto count=c.header_.tensors;
        const auto step=c.header_.alignment;
        // Minimum bytes for one descriptor: sized nonempty name, rank, one axis, tag and offset.
        cursor_.check(product(count,33));
        c.tensors_.reserve(count); // keeps all string views in names_ stable, including short names
        Count expected{};
        for (Count i=0;i<count;++i) {
            auto& descriptor=c.tensors_.emplace_back(&c.quota_);
            cursor_.text(descriptor.name,63,E::invalid_tensor_name);
            ensure(!descriptor.name.empty() && descriptor.name.find('\0')==View::npos,E::invalid_tensor_name);
            ensure(c.names_.emplace(View{descriptor.name},i).second,E::duplicate_tensor);
            dimensions(descriptor);
            descriptor.offset=cursor_.raw<Count>();
            // An offset too large even for the prefix already consumed is not representable.
            static_cast<void>(add(cursor_.position(),descriptor.offset));
            ensure(descriptor.offset%step==0,E::misaligned_offset);
            ensure(descriptor.offset>=expected,E::overlapping_tensor);
            ensure(descriptor.offset==expected,E::invalid_offset);
            const auto end=add(descriptor.offset,descriptor.bytes);
            if (i+1<count) expected=rounded(end,step);
        }
        const auto start=rounded(cursor_.position(),step);
        c.header_.data_offset=start;
        for (auto& d:c.tensors_) {
            cursor_.check_cancel();
            d.start=add(start,d.offset);
            const auto end=add(d.start,d.bytes);
            ensure(end<=c.header_.file_bytes,E::truncated_gguf_weights);
        }
    }
    void finish() {
        auto& c=*draft_;
        const nx::Payload physical{nx::Bytes{c.header_.file_bytes},nx::Bytes{c.header_.data_offset}};
        auto totals=nx::inspect_weights<nx::CheckedBounds>(physical,Geometry{c.entries()});
        ensure(totals.has_value(),E::arithmetic_overflow);
        ensure(totals->complete,E::truncated_gguf_weights);
        c.summary_=std::move(*totals);
    }
public:
    Reader(SourceV1& source,const Options& options) noexcept :
        cursor_(source,options), options_(options) {}

    [[nodiscard]] Result build() noexcept {
        Error failure{};
        try {
            cursor_.check_cancel();
            draft_.reset(new Catalog(options_));
            header();
            metadata();
            descriptors();
            finish();
            cursor_.check_cancel();
            return Owner{std::move(draft_)};
        } catch (Error why) {
            failure=why;
        } catch (const QuotaExceeded&) {
            failure=E::limit_exceeded;
        } catch (const std::bad_alloc&) {
            failure=E::allocation_failed;
        } catch (...) {
            failure=E::internal_error;
        }
        return std::unexpected(Failure{failure,cursor_.position()});
    }
};

Result scan(SourceV1& source,const Options& options) noexcept {
    if (!valid(options)) return std::unexpected(Failure{E::invalid_limits});
    if (options.stop.stop_requested()) return std::unexpected(Failure{E::cancelled});
    if (const auto code=source.verify();code!=E::ok) return std::unexpected(Failure{code});
    auto pending=Reader{source,options}.build();
    if (const auto code=source.verify();code!=E::ok) return std::unexpected(Failure{code});
    if (options.stop.stop_requested()) return std::unexpected(Failure{E::cancelled});
    return pending;
}
} // namespace titan::catalog::v1
