#include "titan/dense_service.hpp"
#include "titan/dense.hpp"
#include "nexus_next/wire.hpp"

#include <charconv>

namespace titan::dense::v1 {
namespace {
namespace wire=nexus::next::v1::wire;
struct Options {
    Request request{};
    Count window=wt::default_bytes;
    bool scan=false;
};
bool positive(View text,std::optional<Count>& target) noexcept {
    if (text.empty() || text.front()=='0' || target.has_value()) return false;
    Count n{};
    const auto end=text.data()+text.size();
    const auto [p,ec]=std::from_chars(text.data(),end,n);
    if (p!=end || ec!=std::errc{} || !n) return false;
    target=n;
    return true;
}
std::optional<Options> parse(int argc,char** argv) noexcept {
    if (argc<5 || argc>12 || View(argv[2]).empty()) return std::nullopt;
    std::optional<Count> positions,work,weights,window;
    Options opts;
    for (int i=3;i<argc;++i) {
        const View key(argv[i]);
        if (key=="--scan" && !opts.scan) {
            opts.scan=true;
            continue;
        }
        if (++i==argc) return std::nullopt;
        std::optional<Count>* field=nullptr;
        if (key=="--positions") field=&positions;
        if (key=="--window-bytes") field=&window;
        if (key=="--work-bytes") field=&work;
        if (key=="--weight-bytes") field=&weights;
        if (!field || !positive(argv[i],*field)) return std::nullopt;
    }
    if (!positions) return std::nullopt;
    opts.request.positions=*positions;
    if (work) opts.request.work_bytes=*work;
    if (weights) opts.request.weight_bytes=*weights;
    if (window) opts.window=*window;
    return opts;
}
int reject(std::streambuf& out,View why) {
    std::string frame{R"({"event":"error","reason":")"};
    frame.append(why).append("\"}");
    wire::publish(out,frame);
    return why=="internal_error" ? 5 : 6;
}
void number(std::string& out,View key,Count value) {
    out.append(",\"").append(key).append("\":").append(std::to_string(value));
}
void checksum(std::string& out,const std::optional<Scan>& scan,std::optional<std::size_t> index={}) {
    if (scan) number(out,"crc32",index ? scan->checksum[*index] : scan->crc32);
    else out.append(",\"crc32\":null");
}
void entries(std::string& frame,const Report& r) {
    frame.append(",\"tensors\":[");
    std::size_t i=0;
    for (const auto& t:r.model->entries()) {
        if (i) frame.push_back(',');
        // Names come from the closed ASCII role table, not arbitrary metadata.
        frame.append("{\"name\":\"").append(t.name).push_back('"');
        number(frame,"code",t.code);
        number(frame,"start",t.data.start);
        number(frame,"bytes",t.data.bytes);
        number(frame,"columns",t.data.columns);
        number(frame,"rows",t.data.rows);
        number(frame,"row_bytes",t.data.row_bytes);
        checksum(frame,r.scan,i++);
        frame.push_back('}');
    }
    frame.push_back(']');
}
std::string result(const Options& o,const Report& r,const cc::Catalog& c,wt::Stats stats) {
    std::string frame{R"({"event":"result","protocol":"titan-qwen2-layout/1","profile":"qwen2-dense-cpu/1","generation":false)"};
    const auto& m=*r.model;
    const auto& a=m.shape().axes;
    const auto& h=m.shape().heads;
    frame.append(",\"shared_output\":").append(m.slot(Role::logits)==m.slot(Role::embedding)?"true":"false");
    number(frame,"model",a.model);
    number(frame,"hidden",a.hidden);
    number(frame,"vocab",a.vocab);
    number(frame,"layers",a.layers);
    number(frame,"context",a.context);
    number(frame,"heads",h.count);
    number(frame,"groups",h.groups);
    number(frame,"depth",h.depth);
    number(frame,"kv_width",h.kv);
    number(frame,"positions",o.request.positions);
    number(frame,"window_bytes",o.window);
    number(frame,"weight_limit",o.request.weight_bytes);
    number(frame,"work_limit",o.request.work_bytes);
    number(frame,"file_bytes",c.header().file_bytes);
    number(frame,"data_offset",c.header().data_offset);
    number(frame,"metadata_peak_bytes",c.reserved_peak());
    number(frame,"payload_bytes",r.budget.payload_bytes);
    number(frame,"max_row_bytes",r.budget.max_row_bytes);
    number(frame,"kv_bytes",r.budget.kv_bytes);
    number(frame,"scratch_bytes",r.budget.scratch_bytes);
    number(frame,"work_bytes",r.budget.work_bytes);
    number(frame,"planned_bytes",r.budget.work_bytes+o.window);
    number(frame,"peak_payload_bytes",stats.peak);
    number(frame,"live_payload_bytes",stats.live);
    number(frame,"scanned_bytes",r.scan ? r.scan->bytes : 0);
    number(frame,"windows",r.scan ? r.scan->windows : 0);
    checksum(frame,r.scan);
    entries(frame,r);
    frame.push_back('}');
    return frame;
}
} // namespace

int layout(std::streambuf& out,int argc,char** argv) {
    const auto options=parse(argc,argv);
    if (!options) {
        wire::publish(out,R"({"event":"fatal","reason":"invalid_arguments"})");
        return 2;
    }
    const auto& o=*options;
    auto store=wt::Store::open(argv[2],{o.window,1});
    if (!store) return reject(out,wt::reason(store.error()));
    const auto r=evaluate(*store,o.request,o.scan);
    if (!r) return reject(out,reason(r.error()));
    const auto stats=store->stats();
    if (stats.live || stats.slots || stats.peak>o.window || stats.peak!=(r->scan?r->scan->peak:0))
        return reject(out,"internal_error");
    const auto frame=result(o,*r,*store->catalog(),stats);
    if (auto valid=store->verify();!valid) return reject(out,wt::reason(valid.error()));
    store->reset();
    wire::publish(out,frame);
    return 0;
}
} // namespace titan::dense::v1
