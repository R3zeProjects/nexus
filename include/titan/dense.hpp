#pragma once
#include "titan/qwen2.hpp"
#include "titan/weights.hpp"

namespace titan::dense::v1 {
namespace cc=titan::catalog::v1;
namespace wt=titan::weights::v1;
namespace tok=titan::qwen2::v1;
using Word=std::uint32_t;
using Count=std::uint64_t;
using View=std::string_view;
inline constexpr Word global=UINT32_MAX;

enum class Error : std::uint8_t {
    cancelled,unsupported_architecture,unsupported_feature,invalid_metadata,dictionary,
    invalid_tensor,unsupported_layout,invalid_limits,context_exceeded,weight_limit,
    window_too_small,budget_exhausted,storage,allocation_failed,internal_error
};
struct Failure final { Error code; wt::Failure storage{}; tok::Error token{}; };
template<class T> using Result=std::expected<T,Failure>;
[[nodiscard]] View reason(Failure) noexcept;

struct Axes final { Word model,hidden,vocab,layers,context; };
struct Heads final { Word count,groups,depth,kv; };
struct Shape final { Axes axes; Heads heads; float epsilon,base; };
enum class Role : std::uint8_t {
    embedding,final_norm,logits,attn_norm,query,query_bias,key,key_bias,value,value_bias,
    attention_output,ffn_norm,gate,up,down
};
struct Data final { Count start,bytes,row_bytes,columns,rows; };
struct Entry final { std::string name; Role role; Word layer,code; Data data; };

class Schema;
using Owner=std::unique_ptr<const Schema>;
[[nodiscard]] Result<Owner> bind(const cc::Catalog&,std::stop_token = {}) noexcept;

/// Immutable index and dictionary; owns no reader, windows or numerical state.
class Schema final {
    friend Result<Owner> bind(const cc::Catalog&,std::stop_token) noexcept;
    Shape shape_{};
    tok::Owner vocab_;
    std::vector<Entry> files_;
    std::vector<Word> routes_;
    Schema()=default;
public:
    ~Schema()=default;
    Schema(const Schema&)=delete;
    Schema(Schema&&)=delete;
    Schema& operator=(const Schema&)=delete;
    Schema& operator=(Schema&&)=delete;
    [[nodiscard]] const Shape& shape() const & noexcept {return shape_;}
    const Shape& shape() const && =delete;
    [[nodiscard]] const tok::Vocabulary& vocabulary() const & noexcept {return *vocab_;}
    const tok::Vocabulary& vocabulary() const && =delete;
    /// Physical descriptor order. A tied embedding appears only once.
    [[nodiscard]] std::span<const Entry> entries() const & noexcept {return files_;}
    std::span<const Entry> entries() const && =delete;
    /// Resolve a logical role to its physical descriptor, including tied heads.
    [[nodiscard]] std::optional<Word> slot(Role,Word layer=global) const noexcept;
};

enum class Rows : std::uint8_t { grouped,single };
inline constexpr Count max_work=1ULL<<30,max_weight=1ULL<<40,max_positions=32768;
struct Request final {
    Count positions,work_bytes=128ULL<<20,weight_bytes=max_weight;
    Rows rows=Rows::grouped;
};
struct Budget final { Count payload_bytes,max_row_bytes,kv_bytes,scratch_bytes,work_bytes; };
/// Numerical working-set bound only, not RSS or a reservation of future KV.
[[nodiscard]] Result<Budget> budget(const Schema&,Request,Count window) noexcept;

struct Scan final {
    std::vector<Word> checksum;
    Word crc32{};
    Count bytes{},windows{},peak{};
};
struct Report final { Owner model; Budget budget; std::optional<Scan> scan; };
/// Validate the current provider and, only when requested, read its payload.
/// CRC values are diagnostics, never an authentication of the model.
[[nodiscard]] Result<Report> evaluate(const wt::Store&,Request,bool scan,std::stop_token = {}) noexcept;
} // namespace titan::dense::v1
