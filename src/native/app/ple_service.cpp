#include "titan/ple_service.hpp"
#include "titan/ple_gate.hpp"
#include "titan/ple_conv.hpp"
#include "titan/ple_step.hpp"
#include "nexus_next/model_source.hpp"
#include "nexus_next/wire.hpp"

#include <algorithm>
#include <bit>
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

struct ReadRequest final {
    Id token{};
    std::array<Id,2> previous{};
    std::size_t history{};
    Count window{},weight{};
    std::optional<Arithmetic> arithmetic;
    bool bits{};
};
enum class Mode { read,project,gate };
std::optional<ReadRequest> parse_read(int argc,char** argv,Mode mode) noexcept {
    const bool projection=mode!=Mode::read;
    if (argc<5 || argc>(mode==Mode::gate?15:projection?14:10) || View(argv[2]).empty()) return {};
    ReadRequest r;
    bool token=false,hidden=false;
    for (int i=3;i<argc;++i) {
        const View key(argv[i]);
        if (key=="--bits" && !r.bits) {
            r.bits=true;
            continue;
        }
        if (mode==Mode::gate && key=="--hidden-f32le" && !hidden) {
            hidden=true;
            continue;
        }
        if (++i==argc) return {};
        const View value(argv[i]);
        if (key=="--id" && !token) {
            if (!decimal(value,r.token)) return {};
            token=true;
        } else if (key=="--history") {
            if (!ids(value,r.previous,r.history)) return {};
        } else if (projection && key=="--arithmetic" && !r.arithmetic) {
            if (value=="ordered64") r.arithmetic=Arithmetic::ordered64;
            else if (value=="scalar074") r.arithmetic=Arithmetic::scalar074;
            else return {};
        } else if (projection && key=="--weight-bytes" && !r.weight) {
            if (!decimal(value,r.weight) || !r.weight) return {};
        } else if (key=="--window-bytes" && !r.window) {
            if (!decimal(value,r.window) || !r.window || r.window>weights::v1::max_bytes) return {};
        } else return {};
    }
    if (!token || (mode==Mode::gate && !hidden)) return {};
    if (!r.window) r.window=projection?weights::v1::default_bytes:96;
    if (!r.weight) r.weight=mode==Mode::gate?gate_bytes:projection_bytes;
    return r;
}

enum class ConvInput { start,resume };
struct ConvRequest final {
    std::optional<ConvInput> input;
    Count window{},weight{};
    bool bits{};
};
std::optional<ConvRequest> parse_conv(int argc,char** argv) noexcept {
    if (argc<5 || argc>10 || View(argv[2]).empty()) return {};
    ConvRequest r;
    for (int i=3;i<argc;++i) {
        const View key(argv[i]);
        if (key=="--bits" && !r.bits) {
            r.bits=true;
            continue;
        }
        if (++i==argc) return {};
        const View value(argv[i]);
        if (key=="--input-f32le" && !r.input) {
            if (value=="zero-history") r.input=ConvInput::start;
            else if (value=="history") r.input=ConvInput::resume;
            else return {};
        } else if (key=="--window-bytes" && !r.window) {
            if (!decimal(value,r.window) || !r.window || r.window>weights::v1::max_bytes) return {};
        } else if (key=="--weight-bytes" && !r.weight) {
            if (!decimal(value,r.weight) || !r.weight) return {};
        } else return {};
    }
    if (!r.input) return {};
    if (!r.window) r.window=weights::v1::default_bytes;
    if (!r.weight) r.weight=conv_weight_bytes;
    return r;
}

struct StepRequest final {
    Id token{};
    std::array<Id,2> previous{};
    std::size_t history{};
    std::optional<ConvInput> input;
    std::optional<Arithmetic> arithmetic;
    Count window{},weight{};
    bool bits{};
};
std::optional<StepRequest> parse_step(int argc,char** argv) noexcept {
    if (argc<7 || argc>16 || View(argv[2]).empty()) return {};
    StepRequest r;
    bool token=false;
    for (int i=3;i<argc;++i) {
        const View key(argv[i]);
        if (key=="--bits" && !r.bits) {
            r.bits=true;
            continue;
        }
        if (++i==argc) return {};
        const View value(argv[i]);
        if (key=="--id" && !token) {
            if (!decimal(value,r.token)) return {};
            token=true;
        } else if (key=="--history-ids") {
            if (!ids(value,r.previous,r.history)) return {};
        } else if (key=="--input-f32le" && !r.input) {
            if (value=="zero-history") r.input=ConvInput::start;
            else if (value=="history") r.input=ConvInput::resume;
            else return {};
        } else if (key=="--arithmetic" && !r.arithmetic) {
            if (value=="ordered64") r.arithmetic=Arithmetic::ordered64;
            else if (value=="scalar074") r.arithmetic=Arithmetic::scalar074;
            else return {};
        } else if (key=="--window-bytes" && !r.window) {
            if (!decimal(value,r.window) || !r.window || r.window>weights::v1::max_bytes) return {};
        } else if (key=="--weight-bytes" && !r.weight) {
            if (!decimal(value,r.weight) || !r.weight) return {};
        } else return {};
    }
    if (!token || !r.input) return {};
    if (!r.window) r.window=weights::v1::default_bytes;
    if (!r.weight) r.weight=step_bytes;
    return r;
}

void number(std::string& frame,View key,Count n) {
    frame.append(",\"").append(key).append("\":").append(std::to_string(n));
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

namespace {
void words(std::string& frame,View key,std::span<const float> values) {
    frame.append(",\"").append(key).append("\":[");
    for (std::size_t i=0;i<values.size();++i) {
        if (i) frame.push_back(',');
        frame.append(std::to_string(std::bit_cast<Id>(values[i])));
    }
    frame.push_back(']');
}

bool read_f32le(std::FILE* in,std::span<float> output) noexcept {
    static_assert(sizeof(float)==4);
    const auto bytes=std::as_writable_bytes(output);
    if (!in || std::fread(bytes.data(),1,bytes.size(),in)!=bytes.size() ||
        std::fgetc(in)!=EOF || std::ferror(in)) return false;
    if constexpr (std::endian::native==std::endian::big)
        for (auto& f:output) f=std::bit_cast<float>(std::byteswap(std::bit_cast<Id>(f)));
    return true;
}

GateResult from_hidden(std::FILE* in,const weights::v1::Store& store,const ReadRequest& r,
                       std::span<const Id> previous) noexcept {
    std::array<float,8192> hidden;
    if (!read_f32le(in,hidden)) return std::unexpected("invalid_ple_hidden");
    return gate(store,r.token,hidden,previous,r.arithmetic.value_or(Arithmetic::ordered64),r.weight);
}

template<Mode mode>
int evaluate_once(std::streambuf& out,int argc,char** argv,std::FILE* in=nullptr) {
    constexpr bool projection=mode!=Mode::read;
    constexpr Count expected=mode==Mode::gate?gate_bytes:projection?projection_bytes:16*96;
    const auto r=parse_read(argc,argv,mode);
    if (!r) {
        nx::wire::publish(out,R"({"event":"fatal","reason":"invalid_arguments"})");
        return 2;
    }
    try {
        namespace wt=titan::weights::v1;
        auto store=wt::Store::open(argv[2],{r->window,1});
        if (!store) return reject(out,wt::reason(store.error()));
        const auto previous=std::span(r->previous).first(r->history);
        const auto result=[&] {
            if constexpr (mode==Mode::gate) return from_hidden(in,*store,*r,previous);
            else if constexpr (projection)
                return project(r->arithmetic.value_or(Arithmetic::ordered64),*store,r->token,previous,r->weight);
            else return read(*store,r->token,previous);
        }();
        if (!result) return reject(out,result.error());
        const auto stats=store->stats();
        if (stats.live || stats.slots || !stats.peak || stats.peak>r->window ||
            result->payload_bytes!=expected) return reject(out,"internal_error");
        std::string frame;
        if constexpr (projection) {
            if constexpr (mode==Mode::gate) {
                frame=R"({"event":"result","protocol":"titan-qwen4-ple-gate/1","generation":false,)";
                frame.append(R"("backend":"cpu","hidden":"f32le","streams":4,"width":2048)");
            } else {
                frame=R"({"event":"result","protocol":"titan-qwen4-ple-project/1","generation":false,)";
                frame.append(R"("backend":"cpu","type":"q5_k","streams":4,"key_width":8192,"value_width":2048)");
            }
            if (result->arithmetic!=r->arithmetic.value_or(Arithmetic::ordered64))
                return reject(out,"internal_error");
            frame.append(result->arithmetic==Arithmetic::scalar074
                ? R"(,"arithmetic":"scalar074")":R"(,"arithmetic":"ordered64")");
            number(frame,"weight_bytes",r->weight);
        } else {
            frame=R"({"event":"result","protocol":"titan-qwen4-ple-read/1","generation":false,)";
            frame.append(R"("backend":"cpu","type":"q5_1","heads":16,"width":128)");
        }
        number(frame,"window_bytes",r->window);
        if constexpr (!projection) number(frame,"windows",result->windows);
        number(frame,"payload_bytes",result->payload_bytes);
        number(frame,"peak_payload_bytes",stats.peak);
        number(frame,"live_payload_bytes",stats.live);
        frame.append(",\"rows\":[");
        for (std::size_t i=0;i<result->rows.size();++i) {
            if (i) frame.push_back(',');
            frame.append(std::to_string(result->rows[i]));
        }
        frame.push_back(']');
        if (r->bits) {
            if constexpr (mode==Mode::gate) {
                words(frame,"gates_u32",result->gates);
                words(frame,"gated_u32",result->gated);
                words(frame,"normalized_u32",result->normalized);
            } else if constexpr (projection) {
                words(frame,"key_u32",result->key);
                words(frame,"value_u32",result->value);
            } else words(frame,"values_u32",result->values);
        }
        frame.push_back('}');
        if (const auto ok=store->verify();!ok) return reject(out,wt::reason(ok.error()));
        store->reset();
        nx::wire::publish(out,frame);
        return 0;
    } catch (const std::bad_alloc&) {
        return reject(out,"allocation_failed");
    }
}
} // namespace

int read_once(std::streambuf& out,int argc,char** argv) {
    return evaluate_once<Mode::read>(out,argc,argv);
}
int project_once(std::streambuf& out,int argc,char** argv) {
    return evaluate_once<Mode::project>(out,argc,argv);
}
int gate_once(std::FILE* in,std::streambuf& out,int argc,char** argv) {
    return evaluate_once<Mode::gate>(out,argc,argv,in);
}
int conv_once(std::FILE* in,std::streambuf& out,int argc,char** argv) {
    const auto r=parse_conv(argc,argv);
    if (!r) {
        nx::wire::publish(out,R"({"event":"fatal","reason":"invalid_arguments"})");
        return 2;
    }
    try {
        namespace wt=titan::weights::v1;
        auto store=wt::Store::open(argv[2],{r->window,1});
        if (!store) return reject(out,wt::reason(store.error()));
        const bool start=r->input==ConvInput::start;
        const auto result=[&]() -> ConvResult {
            numeric::v1::Vector input(conv_state_values+conv_channels);
            const auto buffer=std::span(input);
            const auto to_read=start ? buffer.last(conv_channels):buffer;
            if (!read_f32le(in,to_read)) return std::unexpected("invalid_ple_conv_input");
            return convolve(*store,buffer.last(conv_channels),buffer.first(conv_state_values),r->weight);
        }();
        if (!result) return reject(out,result.error());
        const auto stats=store->stats();
        if (stats.live || stats.slots || !stats.peak || stats.peak>r->window ||
            result->payload_bytes!=conv_weight_bytes || result->history.size()!=conv_state_values ||
            result->activated.size()!=conv_channels) return reject(out,"internal_error");
        std::string frame{R"({"event":"result","protocol":"titan-qwen4-ple-conv/1","generation":false,)"};
        frame.append(R"("backend":"cpu","arithmetic":"direct-f32","activation":"silu",)");
        frame.append(R"("history_order":"oldest_first","input_f32le":")").append(start?"zero-history":"history");
        frame.push_back('"');
        number(frame,"streams",conv_streams);
        number(frame,"width",conv_width);
        number(frame,"taps",conv_taps);
        number(frame,"dilation",conv_dilation);
        number(frame,"history_positions",conv_steps);
        number(frame,"weight_bytes",r->weight);
        number(frame,"window_bytes",r->window);
        number(frame,"windows",result->windows);
        number(frame,"payload_bytes",result->payload_bytes);
        number(frame,"peak_payload_bytes",stats.peak);
        number(frame,"live_payload_bytes",stats.live);
        if (r->bits) {
            words(frame,"activated_u32",result->activated);
            words(frame,"history_u32",result->history);
        }
        frame.push_back('}');
        if (frame.size()>=nx::wire::max_line) return reject(out,"internal_error");
        if (const auto ok=store->verify();!ok) return reject(out,wt::reason(ok.error()));
        store->reset();
        nx::wire::publish(out,frame);
        return 0;
    } catch (const std::bad_alloc&) {
        return reject(out,"allocation_failed");
    }
}
int step_once(std::FILE* in,std::streambuf& out,int argc,char** argv) {
    const auto r=parse_step(argc,argv);
    if (!r) {
        nx::wire::publish(out,R"({"event":"fatal","reason":"invalid_arguments"})");
        return 2;
    }
    try {
        namespace wt=titan::weights::v1;
        auto store=wt::Store::open(argv[2],{r->window,1});
        if (!store) return reject(out,wt::reason(store.error()));
        const bool start=r->input==ConvInput::start;
        const auto arithmetic=r->arithmetic.value_or(Arithmetic::ordered64);
        const auto result=[&]() -> StepResult {
            numeric::v1::Vector input(conv_state_values+conv_channels);
            const auto buffer=std::span(input);
            if (!read_f32le(in,start ? buffer.last(conv_channels):buffer))
                return std::unexpected("invalid_ple_step_input");
            return step(*store,r->token,buffer.last(conv_channels),std::span(r->previous).first(r->history),
                        buffer.first(conv_state_values),{arithmetic,r->weight});
        }();
        if (!result) return reject(out,result.error());
        const auto stats=store->stats();
        if (stats.live || stats.slots || !stats.peak || stats.peak>r->window ||
            result->payload_bytes!=step_bytes || result->arithmetic!=arithmetic)
            return reject(out,"internal_error");
        std::string frame{R"({"event":"result","protocol":"titan-qwen4-ple-step/1","generation":false,)"};
        frame.append(R"("backend":"cpu","hidden_scope":"current_position","history_order":"oldest_first",)");
        frame.append(R"("input_f32le":")").append(start?"zero-history":"history");
        frame.append(result->arithmetic==Arithmetic::scalar074
            ? R"(","arithmetic":"scalar074")":R"(","arithmetic":"ordered64")");
        number(frame,"streams",conv_streams);
        number(frame,"width",conv_width);
        number(frame,"history_positions",conv_steps);
        number(frame,"weight_bytes",r->weight);
        number(frame,"window_bytes",r->window);
        number(frame,"payload_bytes",result->payload_bytes);
        number(frame,"peak_payload_bytes",stats.peak);
        number(frame,"live_payload_bytes",stats.live);
        frame.append(",\"rows\":[");
        for (std::size_t i=0;i<result->rows.size();++i) {
            if (i) frame.push_back(',');
            frame.append(std::to_string(result->rows[i]));
        }
        frame.push_back(']');
        if (r->bits) {
            words(frame,"gates_u32",result->gates);
            words(frame,"updated_hidden_u32",result->updated_hidden);
            words(frame,"conv_history_u32",result->conv_history);
        }
        frame.push_back('}');
        if (frame.size()>=nx::wire::max_line) return reject(out,"internal_error");
        if (const auto ok=store->verify();!ok) return reject(out,wt::reason(ok.error()));
        store->reset();
        nx::wire::publish(out,frame);
        return 0;
    } catch (const std::bad_alloc&) {
        return reject(out,"allocation_failed");
    }
}
} // namespace titan::ple::v1
