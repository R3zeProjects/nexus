#include "titan/qwen4_service.hpp"
#include "nexus_next/wire.hpp"

#include <bit>
#include <charconv>
#include <new>
#include <utility>

namespace titan::qwen4::v1 {
namespace {
namespace wire=nexus::next::v1::wire;
namespace cc=titan::catalog::v1;
constexpr std::size_t max_csv=11*max_ids;

int reject(std::streambuf& out,View why) {
    std::string frame{R"({"event":"error","reason":")"};
    frame.append(why).append("\"}");
    wire::publish(out,frame);
    return why=="internal_error" ? 5 : 6;
}
Result<Ids> parse_list(View text) {
    if (text.ends_with('\n')) text.remove_suffix(1);
    Ids ids;
    if (text.empty()) return ids;
    for (;;) {
        if (ids.size()==max_ids) return std::unexpected(Error::input_limit);
        const auto split=text.find(',');
        const auto field=text.substr(0,split);
        if (field.empty() || field.size()>10 || (field.size()>1 && field.front()=='0'))
            return std::unexpected(Error::invalid_id);
        Id value{};
        const auto* end=field.data()+field.size();
        const auto [p,ec]=std::from_chars(field.data(),end,value);
        if (p!=end || ec!=std::errc{}) return std::unexpected(Error::invalid_id);
        ids.push_back(value);
        if (split==View::npos) return ids;
        text.remove_prefix(split+1);
    }
}
Result<std::string> response(const Vocabulary& vocab,Mode mode,View data) {
    std::string frame{R"({"event":"result","protocol":"titan-qwen4-tokenizer/1","generation":false,"text_eos":)"};
    const auto control=vocab.controls();
    frame.append(std::to_string(control.text_eos))
         .append(",\"padding_id\":").append(std::to_string(control.padding));
    if (mode.render) {
        const auto ids=parse_list(data);
        if (!ids) return std::unexpected(ids.error());
        const auto bytes=vocab.render(*ids,mode.show);
        if (!bytes) return std::unexpected(bytes.error());
        frame.append(",\"show_special\":").append(mode.show?"true":"false").append(",\"bytes_hex\":\"");
        constexpr View hex="0123456789abcdef";
        for (char c:*bytes) {
            const auto v=static_cast<unsigned char>(c);
            frame.push_back(hex[v>>4]);
            frame.push_back(hex[v&15]);
        }
        frame.push_back('"');
    } else {
        const auto ids=vocab.encode(data,mode.special);
        if (!ids) return std::unexpected(ids.error());
        frame.append(",\"special\":\"").append(mode.special==Special::all ? "all" : "literal")
             .append("\",\"token_ids\":[");
        bool comma=false;
        for (Id id:*ids) {
            if (comma) frame.push_back(',');
            frame.append(std::to_string(id));
            comma=true;
        }
        frame.push_back(']');
    }
    frame.push_back('}');
    return frame;
}
} // namespace

int once(std::FILE* in,std::streambuf& out,View path,Mode mode) {
    if (!in) throw wire::Closed::input;
    std::string result;
    try {
        std::string data;
        const auto limit=mode.render ? max_csv : max_input;
        for (;;) {
            const auto c=std::fgetc(in);
            if (c==EOF) {
                if (std::ferror(in)) throw wire::Closed::input;
                break;
            }
            if (data.size()==limit) return reject(out,"input_limit");
            data.push_back(std::bit_cast<char>(static_cast<unsigned char>(c)));
        }
        auto catalog=cc::inspect(path);
        if (!catalog) return reject(out,cc::reason(catalog.error().code));
        const auto vocab=load(**catalog);
        catalog->reset();
        if (!vocab) return reject(out,reason(vocab.error()));
        auto frame=response(**vocab,mode,data);
        if (!frame) return reject(out,reason(frame.error()));
        result=std::move(*frame);
    } catch (const std::bad_alloc&) {
        return reject(out,"allocation_failed");
    }
    wire::publish(out,result);
    return 0;
}
} // namespace titan::qwen4::v1
