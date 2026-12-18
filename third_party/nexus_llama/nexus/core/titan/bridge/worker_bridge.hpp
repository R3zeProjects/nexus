#pragma once

#include "nexus_next/admission.hpp"
#include <nlohmann/json.hpp>
#include <stdexcept>
#ifdef NEXT_BITS
#include "nexus_next/checked_bits.hpp"
#else
#include "nexus_next/checked_bounds.hpp"
#endif

namespace nexus::next::bridge {
namespace contract = ::nexus::next::v1;
using Json = nlohmann::json;

#ifdef NEXT_BITS
using Kernel = contract::CheckedBits;
#else
using Kernel = contract::CheckedBounds;
#endif
static_assert(contract::AddV1<Kernel>);

[[nodiscard]] inline contract::Field field(const Json& request, const char* key) {
    const auto it = request.find(key);
    if (it == request.end()) return {};
    // is_number_integer() вернёт true и для unsigned: сначала различаем знак.
    if (it->is_number_unsigned()) return contract::Field::integer(it->get<contract::Count>());
    if (it->is_number_integer()) return contract::Field::integer(it->get<contract::Signed>());
    return contract::Field::invalid();
}

template<class T> [[nodiscard]] T require(contract::Admission<T> item) {
    if (item) return *item;
    using R = contract::Rejection;
    switch (item.error()) {
    case R::legacy_number: throw std::invalid_argument("stoll");
    case R::out_of_range: throw std::invalid_argument("out_of_range");
    case R::invalid_json_fields: throw std::invalid_argument("invalid_json_fields");
    case R::invalid_limits: throw std::invalid_argument("invalid_limits");
    case R::context_exceeded: throw std::invalid_argument("context_exceeded");
    }
    throw std::logic_error("unknown_admission_rejection");
}

[[nodiscard]] inline int number(std::string_view text, int low, int high) {
    return require(contract::cli_number(text, low, high));
}
[[nodiscard]] inline contract::RequestLimits limits(const Json& request, int context) {
    return require(contract::admit(field(request, "max_tokens"), field(request, "timeout_ms"),
                                   context, contract::ContextSource::resolved));
}
[[nodiscard]] inline int audit_timeout(const Json& request) {
    return require(contract::timeout_ms(field(request, "timeout_ms")));
}
inline void check_window(std::size_t n, int reserve, int context) {
    static_assert(sizeof(std::size_t) <= sizeof(contract::Count));
    (void)require(contract::window<Kernel>(static_cast<contract::Count>(n), reserve,
                                           context, contract::ContextSource::resolved));
}
} // namespace nexus::next::bridge
