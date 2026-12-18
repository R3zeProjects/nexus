#pragma once
#include "titan/dense.hpp"

#include <new>

namespace titan::dense::v1::detail {
using E=Error;
inline void require(bool condition,E error) {
    if (!condition) throw Failure{error};
}
inline void poll(std::stop_token stop) {
    require(!stop.stop_requested(),E::cancelled);
}
template<class T,class Work> Result<T> checked(Work work) noexcept {
    try { return work(); }
    catch (const Failure& failure) { return std::unexpected(failure); }
    catch (const std::bad_alloc&) { return std::unexpected(Failure{E::allocation_failed}); }
    catch (...) { return std::unexpected(Failure{E::internal_error}); }
}
} // namespace titan::dense::v1::detail
