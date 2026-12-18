#include "dense_detail.hpp"
#include <algorithm>

namespace titan::dense::v1 {
Result<Budget> budget(const Schema& m,Request r,Count window) noexcept {
    using namespace detail;
    return checked<Budget>([&] {
        require(window && window<=wt::max_bytes && r.work_bytes && r.work_bytes<=max_work &&
                r.weight_bytes && r.weight_bytes<=max_weight && r.positions &&
                (r.rows==Rows::grouped || r.rows==Rows::single),E::invalid_limits);
        const auto& a=m.shape().axes;
        require(r.positions<=a.context && r.positions<=max_positions,E::context_exceeded);
        Budget b{};
        bool packed=false;
        for (const auto& t:m.entries()) {
            require(t.data.bytes<=r.weight_bytes-b.payload_bytes,E::weight_limit);
            b.payload_bytes+=t.data.bytes;
            b.max_row_bytes=std::max(b.max_row_bytes,t.data.row_bytes);
            packed|=t.code==2 || t.code==3 || t.code==8;
        }
        require(b.max_row_bytes<=window,E::window_too_small);
        // Validated bounds L<=128, P<=32768, K<=D<=8192, F<=32768, V<=262144:
        // KV <= 2^38; scratch <= 4 MiB. Products are formed in 64 bits.
        b.kv_bytes=Count{8}*a.layers*r.positions*m.shape().heads.kv;
        b.scratch_bytes=4*(Count{16}*a.model+6*a.hidden+2*a.vocab+256)
                        +8*r.positions+(packed?128U:0U);
        b.work_bytes=b.kv_bytes+b.scratch_bytes;
        require(b.work_bytes<=r.work_bytes,E::budget_exhausted);
        return b;
    });
}
} // namespace titan::dense::v1
