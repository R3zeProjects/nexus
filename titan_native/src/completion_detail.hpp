#pragma once
#include "titan/completion.hpp"
#include "prefix.hpp"

namespace titan::completion::v1::detail {
class Answers;
struct Binding final {
    const cpu::wt::Store& store;
    const tok::Vocabulary& vocab;
    Options options;
    ByteSinkV1* sink{};
    cpu::detail::Prefix* rows{};
    cpu::detail::Recovery recovery{};
    Answers* answers{};
};
[[nodiscard]] std::expected<void,Failure> check(View,Token,std::stop_token) noexcept;
/// Internal only: the vocabulary must have been built from the given store.
[[nodiscard]] Result complete(Binding,View,Token,std::stop_token) noexcept;
} // namespace titan::completion::v1::detail
