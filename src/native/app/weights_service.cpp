#include "titan/weights_service.hpp"
#include "titan/weights.hpp"
#include "nexus_next/wire.hpp"

#include <string>

namespace titan::weights::v1 {
namespace {
namespace wire = nexus::next::v1::wire;

void number(std::string& target, View key, Count value) {
    target.append(",\"").append(key).append("\":").append(std::to_string(value));
}

int reject(std::streambuf& out, Failure problem) {
    const auto why = reason(problem);  // closed vocabulary, never a path or exception message
    std::string frame{R"({"event":"error","reason":")"};
    frame.append(why).push_back('"');
    number(frame,"offset",problem.offset);
    frame.push_back('}');
    wire::publish(out,frame);
    return why=="internal_error" ? 5 : 6;
}
} // namespace

std::optional<Count> window_arg(View v) noexcept {
    if (v.empty() || v.front()=='0' || v.find_first_not_of("0123456789")!=View::npos)
        return std::nullopt;
    const auto n = nexus::next::v1::parse_integer(v);
    if (!n || *n<=0 || static_cast<Count>(*n)>max_bytes) return std::nullopt;
    return static_cast<Count>(*n);
}

int once(std::streambuf& out, View path, Count size) {
    Options options;
    options.bytes = size;
    options.windows = 1;
    auto store = Store::open(path,options);
    if (!store) return reject(out,store.error());
    auto result = scan(*store,size);
    if (!result) return reject(out,result.error());
    const auto metrics = store->stats();
    store->reset();
    if (metrics.live || metrics.slots || metrics.peak>size)
        return reject(out,Failure{Error::internal_error});
    std::string frame{R"({"event":"weights","protocol":"titan-weights/1","scope":"weights_only","backend":"none","generation":false)"};
    number(frame,"tensor_count",result->tensors);
    number(frame,"tensor_bytes",result->bytes);
    number(frame,"windows",result->windows);
    number(frame,"window_bytes",size);
    number(frame,"peak_payload_bytes",metrics.peak);
    number(frame,"live_payload_bytes",metrics.live);
    number(frame,"crc32",result->crc32);
    frame.push_back('}');
    wire::publish(out,frame);
    return 0;
}
} // namespace titan::weights::v1
