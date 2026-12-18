#include "titan/ple_read.hpp"
#include "titan/q5_1.hpp"

#include <algorithm>

namespace titan::ple::v1 {
namespace num=titan::numeric::v1;
namespace q=num::q5_1;
namespace wt=titan::weights::v1;

ReadResult read(const wt::Store& store,Id token,std::span<const Id> previous,std::stop_token stop) noexcept {
    constexpr Count width=128,blocks=width/q::values,row_bytes=blocks*q::bytes;
    static_assert(blocks==4 && row_bytes==96);
    if (stop.stop_requested()) return std::unexpected("cancelled");
    const auto* catalog=store.catalog();
    if (!catalog) return std::unexpected("store_closed");
    if (!num::environment_ok()) return std::unexpected("floating_environment");
    const auto index=Index::bind(*catalog);
    if (!index) return std::unexpected(reason(index.error()));
    const auto rows=index->rows(token,previous);
    if (!rows) return std::unexpected(reason(rows.error()));
    const Count batch=std::min(blocks,store.capacity()/q::bytes);
    if (!batch) return std::unexpected("window_too_small");

    ReadResult result(std::in_place);
    result->rows=*rows;
    for (std::size_t h=0;h<rows->size();++h) {
        // bind() bounds row IDs below INT32_MAX. Keep byte offsets in 64 bits.
        const Count base=Count{(*rows)[h]}*row_bytes;
        for (Count first=0;first<blocks;first+=batch) {
            const Count n=std::min(batch,blocks-first);
            const wt::Slice slice{base+first*q::bytes,n*q::bytes};
            auto part=store.read("per_layer_token_embd.weight",slice,stop);
            if (!part) return std::unexpected(wt::reason(part.error()));
            ++result->windows;
            result->payload_bytes+=slice.length;
            for (Count b=0;b<n;++b) {
                const auto raw=part->bytes().subspan(b*q::bytes,q::bytes);
                const auto decoded=q::decode(raw,q::Method::paired,stop);
                if (!decoded) return std::unexpected(num::reason(decoded.error()));
                const auto start=h*width+(first+b)*q::values;
                std::copy(decoded->begin(),decoded->end(),result->values.data()+start);
            }
        }
    }
    if (const auto ok=store.verify(stop);!ok) return std::unexpected(wt::reason(ok.error()));
    return result;
}
} // namespace titan::ple::v1
