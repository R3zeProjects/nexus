#pragma once

#include "nexus_next/manifest.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <map>
#include <memory>
#include <memory_resource>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace nexus::next::v1 { class ModelSource; }

namespace titan::catalog::v1 {
using Word = std::uint32_t;
using Count = std::uint64_t;
using View = std::string_view;

enum class Error : std::uint8_t {
    ok, invalid_limits, limit_exceeded, allocation_failed, cancelled,
    invalid_model_path, model_not_found, model_not_regular, model_source_closed,
    model_file_io_error, model_source_changed, short_read,
    bad_magic, unsupported_version, unsupported_endian, truncated_header,
    invalid_key, duplicate_key, invalid_boolean, unsupported_metadata_type,
    unsupported_array, invalid_index, invalid_gguf_type, invalid_gguf_integer,
    invalid_alignment, unsupported_gguf_architecture, unsupported_gguf_kind,
    unsupported_noncausal_model, selection_requires_single_gguf, invalid_split,
    invalid_expert_geometry, missing_gguf_weights, invalid_tensor_name,
    duplicate_tensor, invalid_rank, invalid_extent, unsupported_tensor_type,
    invalid_block, misaligned_offset, overlapping_tensor, invalid_offset,
    arithmetic_overflow, truncated_gguf_weights, internal_error
};
[[nodiscard]] View reason(Error code) noexcept;

/// Offset is the parser position at detection, not a byte to repair.
struct Failure final { Error code{}; Count offset{}; };

struct Options final {
    Count header_bytes = 64ULL << 20;
    Count storage_bytes = 128ULL << 20;
    Count string_bytes = 16ULL << 20;
    Count array_items = 1ULL << 22;
    Count fields = 1ULL << 14;
    Count tensors = 1ULL << 16;
    std::stop_token stop{};
    /// The caller providing an allocator must keep it alive until the catalog is destroyed.
    std::pmr::memory_resource* upstream = std::pmr::new_delete_resource();
};

/// Borrowed for one synchronous scan. read() succeeds only for the entire requested region.
class SourceV1 {
public:
    static constexpr int version = 1;
    [[nodiscard]] virtual Count extent() const noexcept = 0;
    [[nodiscard]] virtual Error read(Count start, std::span<std::byte> destination) noexcept = 0;
    [[nodiscard]] virtual Error verify() const noexcept = 0;
protected:
    ~SourceV1() = default;
};

class Memory final : public SourceV1 {
    std::span<const std::byte> data_;
public:
    explicit Memory(std::span<const std::byte> bytes) noexcept : data_(bytes) {}
    Memory(std::vector<std::byte>&&) = delete;
    [[nodiscard]] Count extent() const noexcept override { return data_.size(); }
    [[nodiscard]] Error read(Count, std::span<std::byte>) noexcept override;
    [[nodiscard]] Error verify() const noexcept override { return Error::ok; }
};

/// Positional IO leaves the owner's sequential FILE cursor unchanged.
class File final : public SourceV1 {
    nexus::next::v1::ModelSource& source_;
public:
    explicit File(nexus::next::v1::ModelSource& source) noexcept : source_(source) {}
    [[nodiscard]] Count extent() const noexcept override;
    [[nodiscard]] Error read(Count, std::span<std::byte>) noexcept override;
    [[nodiscard]] Error verify() const noexcept override;
};

enum class Kind : Word {
    u8, i8, u16, i16, u32, i32, f32, boolean, string, array, u64, i64, f64
};
using Atom = std::variant<std::uint8_t, std::int8_t, std::uint16_t, std::int16_t, Word,
                          std::int32_t, float, bool, View, Count, std::int64_t, double>;

class Reader;

/// Strings are byte-preserving views into the owning catalog, never C strings.
class Field final {
    friend class Reader;
    Kind type_{}, element_{};
    Count count_{};
    std::pmr::vector<std::byte> packed_;
    std::pmr::vector<std::pmr::string> strings_;
public:
    explicit Field(std::pmr::memory_resource* resource) : packed_(resource), strings_(resource) {}
    Field(const Field&) = delete;
    Field(Field&&) = delete;
    Field& operator=(const Field&) = delete;
    Field& operator=(Field&&) = delete;
    ~Field() = default;
    [[nodiscard]] Kind type() const noexcept { return type_; }
    [[nodiscard]] Kind element() const noexcept { return element_; }
    [[nodiscard]] Count size() const noexcept { return count_; }
    [[nodiscard]] std::expected<Atom,Error> at(Count index) const noexcept;
};

struct Header final {
    Word version{}, alignment{};
    Count fields{}, tensors{}, data_offset{}, file_bytes{};
};
struct Descriptor final {
    std::pmr::string name;
    Word rank{}, code{};
    std::array<Count,4> extent{1,1,1,1};
    Count offset{}, start{}, bytes{};
    explicit Descriptor(std::pmr::memory_resource* resource) : name(resource) {}
};
/// These traits describe the historical architecture, not execution ability.
struct Profile final {
    View architecture{};
    std::string family{};
    Word context{}, blocks{}, width{}, experts{}, used{}, file_type{UINT32_MAX};
    bool chat{}, recurrent{}, hybrid{}, rollback{};
};

namespace detail {
class Quota final : public std::pmr::memory_resource {
    std::pmr::memory_resource* origin_;
    Count limit_, live_{}, peak_{};
    void* do_allocate(std::size_t amount, std::size_t alignment) override;
    void do_deallocate(void*,std::size_t amount,std::size_t alignment) override;
    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override {
        return this == &other;
    }
public:
    explicit Quota(const Options& o) noexcept : origin_(o.upstream), limit_(o.storage_bytes) {}
    [[nodiscard]] Count peak() const noexcept { return peak_; }
};
} // namespace detail

/// All views stay valid until the immutable owner is destroyed.
/// The storage quota covers the descriptor and metadata containers, not RSS.
class Catalog final {
    friend class Reader;
    detail::Quota quota_;
    std::pmr::map<std::pmr::string,Field,std::less<>> fields_;
    std::pmr::vector<Descriptor> tensors_;
    std::pmr::map<View,Count,std::less<>> names_;
    Header header_{};
    Profile profile_{};
    nexus::next::v1::Manifest summary_{};
    explicit Catalog(const Options& o) : quota_(o), fields_(&quota_), tensors_(&quota_), names_(&quota_) {}
public:
    Catalog(const Catalog&) = delete;
    Catalog(Catalog&&) = delete;
    Catalog& operator=(const Catalog&) = delete;
    Catalog& operator=(Catalog&&) = delete;
    ~Catalog() = default;
    [[nodiscard]] const Header& header() const noexcept { return header_; }
    [[nodiscard]] const Profile& profile() const noexcept { return profile_; }
    [[nodiscard]] const nexus::next::v1::Manifest& summary() const noexcept { return summary_; }
    /// Ordered byte keys and typed fields, including records not projected into a profile.
    [[nodiscard]] const auto& fields() const noexcept { return fields_; }
    [[nodiscard]] const Field* find(View key) const noexcept;
    [[nodiscard]] const Descriptor* tensor(View name) const noexcept;
    [[nodiscard]] std::span<const Descriptor> entries() const noexcept { return tensors_; }
    [[nodiscard]] Count reserved_peak() const noexcept { return quota_.peak(); }
};

using Owner = std::unique_ptr<const Catalog>;
using Result = std::expected<Owner,Failure>;
[[nodiscard]] std::span<const View> architectures() noexcept;
[[nodiscard]] Result scan(SourceV1&, const Options& = {}) noexcept;
[[nodiscard]] Result inspect(View path, const Options& = {}) noexcept;
} // namespace titan::catalog::v1
