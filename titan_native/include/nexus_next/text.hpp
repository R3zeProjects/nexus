#pragma once
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace nexus::next::v1 {
using Id = std::int32_t;
using TextIds = std::vector<Id>;
struct TextRequest {
    std::string_view user;
    bool chat{};
    std::optional<std::string_view> system{},effort{};
};
struct TextFlags {
    bool add_special{},parse_special{};
    bool operator==(const TextFlags&) const = default;
};
struct TextTemplate {
    std::string_view text;
    bool qwen4{};
    std::uint64_t fingerprint{};
};

// Synchronous borrowed views. Providers must respect output bounds even on failure.
// Every model access (including template lookup) is conditional on the selected mode.
class VocabularyV1 {
protected:
    VocabularyV1()=default;
public:
    static constexpr int version=1;
    virtual ~VocabularyV1()=default;
    VocabularyV1(const VocabularyV1&)=delete;
    VocabularyV1& operator=(const VocabularyV1&)=delete;
    VocabularyV1(VocabularyV1&&)=delete;
    VocabularyV1& operator=(VocabularyV1&&)=delete;
    virtual Id size() const=0;
    virtual std::optional<TextTemplate> chat_template() const=0;
    virtual Id format(const TextTemplate&,std::string_view system,std::string_view user,
                      std::span<char> out) const=0;
    virtual Id tokenize(std::string_view text,TextFlags flags,std::span<Id> out) const=0;
    virtual Id piece(Id id,std::span<char> out) const=0;
};

inline constexpr std::size_t text_limit=1U<<21;
inline constexpr Id piece_limit=1<<20;
inline constexpr std::size_t qwen_size=11670;
inline constexpr std::uint64_t qwen_tag=UINT64_C(4328588010506966378);
[[nodiscard]] constexpr bool is_qwen4(std::string_view name) noexcept {
    return name=="qwen4exp";
}
[[nodiscard]] constexpr bool known_template(std::size_t n,std::uint64_t hash) noexcept {
    return n==qwen_size && hash==qwen_tag;
}

// A and B implement the same contract. The call site only chooses a sizing policy.
enum class TextBuffer : std::uint8_t { estimate, small };
[[nodiscard]] Id initial_ids(TextBuffer,Id bytes,Id room);
[[nodiscard]] std::string qwen_header(std::string_view effort);
template<class Emit>
void qwen_parts(std::string_view system,std::string_view user,std::string_view effort,Emit&& emit);

class TextV1 final {
    const VocabularyV1& vocab_;
    TextBuffer policy_;
    void append_ids(TextIds&,std::string_view,TextFlags,Id limit,Id dict) const;
public:
    static constexpr int version=1;
    explicit TextV1(const VocabularyV1& vocab,TextBuffer policy);
    TextV1(VocabularyV1&&,TextBuffer)=delete;
    [[nodiscard]] TextIds encode(const TextRequest&,Id context) const;
    void append(std::string& text,Id id) const;
};
} // namespace nexus::next::v1

#include "text_frame.hpp"
