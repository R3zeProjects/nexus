#pragma once

#include "titan/qwen4.hpp"

#include <new>
#include <utility>

namespace titan::qwen4::v1::detail {
using N=std::size_t;
using E=Error;
inline void require(bool ok,E error) {
    if (!ok) throw error;
}
inline void poll(std::stop_token stop) { require(!stop.stop_requested(),E::cancelled); }
template<class T,class Work> Result<T> checked(Work work) noexcept {
    try { return work(); }
    catch (E error) { return std::unexpected(error); }
    catch (const std::bad_alloc&) { return std::unexpected(E::allocation_failed); }
    catch (...) { return std::unexpected(E::internal_error); }
}
} // namespace titan::qwen4::v1::detail
