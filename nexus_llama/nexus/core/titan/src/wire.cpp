#include "nexus_next/wire.hpp"
#include <array>
#include <limits>
#include <utility>

namespace nexus::next::v1::wire {
namespace {
using Traits=std::char_traits<char>;

int take(std::streambuf& input) {
    try {return input.sbumpc();}
    catch (...) {throw Closed::input;}
}

Frame end_of(std::string_view line,bool oversized,int c) noexcept {
    if (oversized) return Frame::oversized;
    return Traits::eq_int_type(c,Traits::eof()) && line.empty() ? Frame::end : Frame::line;
}

template<class Fn>
void deliver(Fn&& output) {
    try {std::forward<Fn>(output)();}
    catch (Closed) {throw;}
    catch (...) {throw Closed::output;}
}

bool valid(Id id) noexcept {
    return id==Id::missing || id==Id::text || id==Id::integer || id==Id::unsigned_integer;
}
}

std::string_view message(Reject r) noexcept {
    switch (r) {
    case Reject::line_too_large: return "line_too_large";
    case Reject::invalid_json: return "invalid_json";
    case Reject::invalid_id: return "invalid_id";
    }
    return "invalid_json";
}

void publish(std::streambuf& target,std::string_view serialized) {
    if (serialized.empty() || serialized.find_first_of("\r\n")!=std::string_view::npos ||
        serialized.find('\0')!=std::string_view::npos ||
        !std::in_range<std::streamsize>(serialized.size())) throw Closed::malformed_output;
    const auto n=static_cast<std::streamsize>(serialized.size());
    deliver([&]{
        if (target.sputn(serialized.data(),n)!=n ||
            Traits::eq_int_type(target.sputc('\n'),Traits::eof()) ||
            target.pubsync()!=0) throw Closed::output;
    });
}

Frame Direct::next(std::streambuf& in,std::string& line) {
    line.clear();
    bool oversized=false;
    for (;;) {
        const auto c=take(in);
        if (Traits::eq_int_type(c,Traits::eof()) || c=='\n') return end_of(line,oversized,c);
        if (line.size()<max_line) line.push_back(Traits::to_char_type(c));
        else oversized=true;
    }
}

Frame Staged::next(std::streambuf& in,std::string& line) {
    line.clear();
    std::array<char,256> block;
    std::size_t used=0;
    bool oversized=false;
    for (;;) {
        const auto c=take(in);
        if (Traits::eq_int_type(c,Traits::eof()) || c=='\n') {
            if (used) line.append(block.data(),used);
            return end_of(line,oversized,c);
        }
        if (line.size()==max_line) {
            oversized=true;
            continue;
        }
        block[used++]=Traits::to_char_type(c);
        if (used==block.size() || used==max_line-line.size()) {
            line.append(block.data(),used);
            used=0;
        }
    }
}

void Parts::append(bool stream,std::string_view bytes) {
    if (!alive_) throw Closed::output;
    if (!stream || bytes.empty()) return;
    // Раскрываем только добавленную часть. Кодирование Unicode на этом уровне не требуется.
    alive_=false;
    deliver([&]{
        port_.delta({reinterpret_cast<const std::uint8_t*>(bytes.data()),bytes.size()});
    });
    alive_=true;
}
void Parts::finish() {
    if (!std::exchange(alive_,false)) throw Closed::output;
    deliver([&]{port_.terminal();});
}

void detail::drive(std::streambuf& in,PortV1& port,Read read) {
    std::string line;
    const auto reject=[&](Reject r) {deliver([&]{port.reject(r);});};
    for (;;) {
        const auto frame=read(in,line);
        if (frame==Frame::end) return;
        if (frame==Frame::oversized) {reject(Reject::line_too_large); continue;}
        if (line.find('\0')!=std::string::npos) {reject(Reject::invalid_json); continue;}
        const auto header=port.decode(line);
        if (!header.object) {reject(Reject::invalid_json); continue;}
        if (!valid(header.id)) {reject(Reject::invalid_id); continue;}
        if (header.quit) return;
        Parts out{port};
        port.execute(out);
        out.finish();
    }
}
} // namespace nexus::next::v1::wire
