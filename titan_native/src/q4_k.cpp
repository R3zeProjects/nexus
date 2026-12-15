#include "titan/q4_k.hpp"

#include "affine_k.hpp"

namespace titan::numeric::v1::q4_k {
Result<Block> decode(std::span<const std::byte> raw,Count segment,Method method,
                     std::stop_token stop) noexcept {
    return affine_k::decode<4>(raw,segment,method,stop);
}
} // namespace titan::numeric::v1::q4_k
