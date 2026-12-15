#include "titan/ple_service.hpp"
#include "titan/ple.hpp"
#include "nexus_next/model_source.hpp"
#include "nexus_next/wire.hpp"

#include <algorithm>
#include <charconv>
#include <optional>

namespace titan::ple::v1 {
namespace {
namespace nx=nexus::next::v1;
namespace cc=titan::catalog::v1;
using View=std::string_view;

template<class Number>
bool decimal(View text,Number& target) noexcept {
    if (text.empty() || (text.size()>1 && text.front()=='0')) return false;
    const auto end=text.data()+text.size();
    const auto [p,ec]=std::from_chars(text.data(),end,target);
    return p==end && ec==std::errc{};
}

struct Request final {
    // At most two predecessors followed by at most 256 requested positions.
    std::array<Id,258> tokens{};
    std::size_t count{},history{};
    Count extent{};
};
bool ids(View value,std::span<Id> output,std::size_t& count) noexcept {
    if (count) return false;
    for (;;) {
        const auto comma=value.find(',');
        if (count==output.size() || !decimal(value.substr(0,comma),output[count])) return false;
        ++count;
        if (comma==View::npos) return true;
        value.remove_prefix(comma+1);
    }
}
std::optional<Request> parse(int argc,char** argv) noexcept {
    if (argc<5 || argc>9 || argc%2==0 || View(argv[2]).empty()) return {};
    Request r;
    const std::span<Id> tokens(r.tokens);
    for (int i=3;i<argc;i+=2) {
        const View key(argv[i]),value(argv[i+1]);
        if (key=="--ids") {
            if (!ids(value,tokens.subspan(2),r.count)) return {};
        } else if (key=="--history") {
            if (!ids(value,tokens.first(2),r.history)) return {};
        } else if (key=="--prefix-file-bytes") {
            if (r.extent || !decimal(value,r.extent) || !r.extent || r.extent>INT64_MAX) return {};
        } else return {};
    }
    if (!r.count) return {};
    if (r.history==1) r.tokens[1]=r.tokens[0];
    return r;
}

// The original extent is used only to validate descriptors, never to extend readable bytes.
// File verifies the opened source and enforces the real on-disk length on every read.
class Metadata final : public cc::SourceV1 {
    cc::File file_;
    Count extent_;
public:
    Metadata(nx::ModelSource& source,Count extent) noexcept
        : file_(source),extent_(extent?extent:file_.extent()) {}
    Count extent() const noexcept override {return extent_;}
    cc::Error read(Count start,std::span<std::byte> bytes) noexcept override {
        return file_.read(start,bytes);
    }
    cc::Error verify() const noexcept override {return file_.verify();}
};
int reject(std::streambuf& out,View why) {
    std::string frame{R"({"event":"error","reason":")"};
    frame.append(why).append("\"}");
    nx::wire::publish(out,frame);
    return why=="internal_error"?5:6;
}
} // namespace

int once(std::streambuf& out,int argc,char** argv) {
    const auto r=parse(argc,argv);
    if (!r) {
        nx::wire::publish(out,R"({"event":"fatal","reason":"invalid_arguments"})");
        return 2;
    }
    try {
        auto opened=nx::ModelSource::open(argv[2]);
        if (!opened) return reject(out,nx::load_reason(opened.error()));
        const auto bytes=opened->size().count();
        if (r->extent && (bytes>=r->extent || bytes>cc::Options{}.header_bytes))
            return reject(out,"invalid_prefix_extent");
        Metadata source(*opened,r->extent);
        const auto parsed=cc::scan(source);
        if (!parsed) return reject(out,cc::reason(parsed.error().code));
        const auto& catalog=**parsed;
        if (r->extent) {
            Count end=0;
            for (const auto& t:catalog.entries()) end=std::max(end,t.start+t.bytes);
            if (bytes!=catalog.header().data_offset || r->extent-end>=catalog.header().alignment)
                return reject(out,"invalid_prefix_extent");
        }
        const auto index=Index::bind(catalog);
        if (!index) return reject(out,reason(index.error()));
        std::string frame{R"({"event":"result","protocol":"titan-qwen4-ple/1","generation":false,)"};
        frame.append(R"("backend":"none","source":")").append(r->extent?"prefix":"file");
        frame.append(R"(","heads":16,"positions":)").append(std::to_string(r->count)).append(",\"rows\":[");
        const std::span<const Id> tokens(r->tokens);
        for (std::size_t i=0;i<r->count;++i) {
            const auto prior=std::min<std::size_t>(2,i+r->history);
            const auto row=index->rows(tokens[i+2],tokens.subspan(i+2-prior,prior));
            if (!row) return reject(out,reason(row.error()));
            if (i) frame.push_back(',');
            frame.push_back('[');
            for (std::size_t j=0;j<row->size();++j) {
                if (j) frame.push_back(',');
                frame.append(std::to_string((*row)[j]));
            }
            frame.push_back(']');
        }
        frame.append("]}");
        if (const auto error=source.verify();error!=cc::Error::ok) return reject(out,cc::reason(error));
        nx::wire::publish(out,frame);
        return 0;
    } catch (const std::bad_alloc&) {
        return reject(out,"allocation_failed");
    }
}
} // namespace titan::ple::v1
