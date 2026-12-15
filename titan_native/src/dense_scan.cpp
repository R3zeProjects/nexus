#include "dense_detail.hpp"
#include "weight_crc.hpp"
#include <algorithm>

namespace titan::dense::v1 {
namespace {
using namespace detail;
[[noreturn]] void storage(wt::Failure cause) {
    if (cause.code==wt::Error::cancelled) throw Failure{E::cancelled};
    throw Failure{E::storage,cause};
}
void verify(const wt::Store& s,std::stop_token stop) {
    poll(stop);
    if (auto valid=s.verify(stop);!valid) storage(valid.error());
}
Scan inspect(const wt::Store& store,const Schema& m,Rows rows,std::stop_token stop) {
    Scan out;
    out.checksum.reserve(m.entries().size());
    Word total=UINT32_MAX;
    for (const auto& t:m.entries()) {
        const auto& data=t.data;
        // Budget admission has checked that at least one entire row fits.
        const auto group=rows==Rows::single ? 1 : store.capacity()/data.row_bytes;
        require(group>0,E::window_too_small);
        Word local=UINT32_MAX;
        for (Count row=0;row<data.rows;) {
            poll(stop);
            const auto count=std::min(group,data.rows-row);
            const auto n=count*data.row_bytes;
            auto block=store.read(t.name,{row*data.row_bytes,n},stop);
            if (!block) storage(block.error());
            auto bytes=block->bytes();
            require(bytes.size()==n,E::internal_error);
            while (!bytes.empty()) {
                poll(stop);
                const auto part=bytes.first(std::min<std::size_t>(bytes.size(),64U<<10));
                total=wt::detail::update(total,part);
                local=wt::detail::update(local,part);
                bytes=bytes.subspan(part.size());
            }
            row+=count;
            out.peak=std::max(out.peak,n);
            out.bytes+=n;
            ++out.windows;
        }
        out.checksum.push_back(~local);
    }
    out.crc32=~total;
    return out;
}
} // namespace
Result<Report> evaluate(const wt::Store& store,Request r,bool scan,std::stop_token stop) noexcept {
    return detail::checked<Report>([&] {
        verify(store,stop);
        const auto* c=store.catalog();
        require(c!=nullptr,E::internal_error);
        auto m=titan::dense::v1::bind(*c,stop);
        if (!m) throw m.error();
        auto plan=budget(**m,r,store.capacity());
        if (!plan) throw plan.error();
        std::optional<Scan> result;
        if (scan) {
            result=inspect(store,**m,r.rows,stop);
            require(result->bytes==plan->payload_bytes,E::internal_error);
        }
        verify(store,stop);
        return Report{std::move(*m),*plan,std::move(result)};
    });
}
} // namespace titan::dense::v1
