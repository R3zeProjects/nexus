#include "titan/qwen2_service.hpp"
#include "nexus_next/wire.hpp"

#include <bit>
#include <charconv>
#include <new>

namespace titan::qwen2::v1 {
namespace {
namespace wire=nexus::next::v1::wire;
namespace cc=titan::catalog::v1;
constexpr std::size_t max_csv=11*max_ids; // 10 digits, then comma or LF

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
    std::string frame{R"({"event":"result","protocol":"titan-qwen2-tokenizer/1","generation":false)"};
    if (mode.render) {
        const auto ids=parse_list(data);
        if (!ids) return std::unexpected(ids.error());
        const auto raw=vocab.render(*ids,mode.show);
        if (!raw) return std::unexpected(raw.error());
        frame.append(",\"show_special\":").append(mode.show?"true":"false").append(",\"bytes_hex\":\"");
        constexpr View hex="0123456789abcdef";
        for (char c:*raw) {
            const auto b=static_cast<unsigned char>(c);
            frame.push_back(hex[b>>4]);
            frame.push_back(hex[b&15]);
        }
        frame.append("\"}");
    } else {
        const auto ids=vocab.encode(data,{mode.special});
        if (!ids) return std::unexpected(ids.error());
        const View name=mode.special==Special::all ? "all" : mode.special==Special::literal ? "literal" : "user";
        frame.append(",\"special\":\"").append(name).append("\",\"token_ids\":[");
        for (auto id:*ids) {
            if (frame.back()!='[') frame.push_back(',');
            frame.append(std::to_string(id));
        }
        frame.append("]}");
    }
    return frame;
}
} // namespace

int once(std::FILE* in,std::streambuf& out,View path,Mode mode) {
    if (!in) throw wire::Closed::input;
    std::string frame;
    try {
        std::string data;
        const auto max=mode.render ? max_csv : max_input;
        for (;;) {
            const int c=std::fgetc(in);
            if (c==EOF) {
                if (std::ferror(in)) throw wire::Closed::input;
                break;
            }
            if (data.size()==max) return reject(out,"input_limit");
            data.push_back(std::bit_cast<char>(static_cast<unsigned char>(c)));
        }
        auto catalog=cc::inspect(path);
        if (!catalog) return reject(out,cc::reason(catalog.error().code));
        const auto vocab=load(**catalog);
        catalog->reset();
        if (!vocab) return reject(out,reason(vocab.error()));
        auto reply=response(**vocab,mode,data);
        if (!reply) return reject(out,reason(reply.error()));
        frame=std::move(*reply);
    } catch (const std::bad_alloc&) {
        return reject(out,"allocation_failed");
    }
    wire::publish(out,frame);
    return 0;
}
} // namespace titan::qwen2::v1
