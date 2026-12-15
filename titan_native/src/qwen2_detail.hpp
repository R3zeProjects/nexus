#pragma once
#include "titan/qwen2.hpp"
#include <array>
#include <new>
#include <utility>

namespace titan::qwen2::v1::detail {
using N=std::size_t;
using E=Error;
inline void require(bool condition,E e) {
    if (!condition) throw e;
}
inline void poll(std::stop_token stop) { require(!stop.stop_requested(),E::cancelled); }
template<class T,class Work> Result<T> checked(Work work) noexcept {
    try { return work(); }
    catch (E e) { return std::unexpected(e); }
    catch (const std::bad_alloc&) { return std::unexpected(E::allocation_failed); }
    catch (...) { return std::unexpected(E::internal_error); }
}
enum class Group : std::uint8_t { other, letter, number, space };
[[nodiscard]] Group classify(char32_t cp) noexcept;
[[nodiscard]] char32_t glyph(unsigned char value) noexcept;
/// Values above 255 are not part of the reversible alphabet.
[[nodiscard]] unsigned byte(char32_t cp) noexcept;
/// Consume one code point, only on a previously validated, nonempty string.
[[nodiscard]] char32_t next(View& valid) noexcept;
} // namespace titan::qwen2::v1::detail
