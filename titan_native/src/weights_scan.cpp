#include "titan/weights.hpp"
#include <algorithm>
#include "weight_crc.hpp"

namespace titan::weights::v1 {
Result<Report> scan(const Store& store, Count chunk, std::stop_token stop) noexcept {
    const auto* catalog=store.catalog();
    if (!catalog) return std::unexpected(Failure{Error::store_closed});
    if (!chunk) return std::unexpected(Failure{Error::invalid_limits});
    if (chunk>store.capacity()) return std::unexpected(Failure{Error::window_too_large});
    Report report;
    auto crc=std::uint32_t{0xffffffffU};
    for (const auto& descriptor:catalog->entries()) {
        for (Count at=0;at<descriptor.bytes;) {
            const auto n=std::min(chunk,descriptor.bytes-at);
            auto window=store.read(descriptor.name,{at,n},stop);
            if (!window) return std::unexpected(window.error());
            auto bytes=window->bytes();
            while (!bytes.empty()) {
                if (stop.stop_requested()) return std::unexpected(Failure{Error::cancelled});
                const auto part=bytes.first(std::min<std::size_t>(bytes.size(),64U<<10));
                crc=detail::update(crc,part);
                bytes=bytes.subspan(part.size());
            }
            // All ranges are disjoint and within one file. Windows consume >= 1 byte.
            at+=n;
            report.bytes+=n;
            ++report.windows;
        }
        ++report.tensors;
    }
    if (stop.stop_requested()) return std::unexpected(Failure{Error::cancelled});
    if (report.bytes!=catalog->summary().weights.total.count())
        return std::unexpected(Failure{Error::internal_error});
    report.crc32=~crc;
    return report;
}
} // namespace titan::weights::v1
