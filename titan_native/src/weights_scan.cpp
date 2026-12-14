#include "titan/weights.hpp"
#include <algorithm>
#include <array>

namespace titan::weights::v1 {
namespace {
constexpr auto table = [] {
    std::array<std::uint32_t,256> values{};
    for (std::uint32_t i=0;i<values.size();++i) {
        std::uint32_t r=i;
        for (int j=0;j<8;++j) r = (r >> 1) ^ ((r & 1U) ? 0xedb88320U : 0U);
        values[i]=r;
    }
    return values;
}();
} // namespace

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
                for (auto b:part) crc=(crc >> 8) ^ table[(crc ^ std::to_integer<unsigned>(b)) & 0xffU];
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
