#include "nexus_next/state.hpp"

namespace nexus::next::v1::history {
bool Cadence::crossed(std::size_t from,std::size_t to,std::size_t prompt) const noexcept {
    return on && stride && (to<prompt || decode) && to/stride>from/stride;
}
bool Cadence::step(std::size_t position) const noexcept {
    return on && decode && stride && position && position%stride==0;
}
std::size_t reserve_size(std::size_t required,std::size_t available) noexcept {
    if (required>available) return 0;
    const auto extra=std::min<std::size_t>(required/32,256U*1024U);
    return extra<=available-required ? required+extra : required;
}
void bump(std::uint64_t& value) noexcept {
    if (value!=std::numeric_limits<std::uint64_t>::max()) ++value;
}
} // namespace nexus::next::v1::history
