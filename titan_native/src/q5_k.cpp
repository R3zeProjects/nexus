#include "titan/q5_k.hpp"

#include "affine_k.hpp"

namespace titan::numeric::v1::q5_k {
Result<Block> decode(std::span<const std::byte> raw,Count segment,Method method,
                     std::stop_token stop) noexcept {
    return affine_k::decode<5>(raw,segment,method,stop);
}
} // namespace titan::numeric::v1::q5_k
