#pragma once
#include "titan/prepared.hpp"

#include <fstream>
#include <iterator>

namespace observed {
namespace api=titan::completion::v1;
namespace cpu=api::cpu;
namespace in=cpu::wt::input;
using Count=cpu::Count;
inline thread_local Count reductions{};
inline double counted(double sum,float a,float b) noexcept {
    ++reductions;
    return cpu::num::ordered(sum,a,b);
}
class Source final : public in::SourceV1 {
    std::vector<char> bytes_;
public:
    Count read_calls{},total_bytes{};
    mutable Count checks{};
    bool changed{};
    explicit Source(const std::string& path) {
        std::ifstream data(path,std::ios::binary);
        bytes_.assign(std::istreambuf_iterator<char>{data},{});
    }
    Count extent() const noexcept override {return bytes_.size();}
    in::Error read(Count at,std::span<std::byte> out) noexcept override {
        ++read_calls;total_bytes+=out.size();
        return in::Memory(std::as_bytes(std::span{bytes_})).read(at,out);
    }
    in::Error verify() const noexcept override {
        ++checks;
        return changed ? in::Error::model_source_changed : in::Error::ok;
    }
    void reset() noexcept {reductions=read_calls=total_bytes=checks=0;}
};
struct Sink final : api::ByteSinkV1 {
    Count parts{};
    bool accept=true;
    bool append(std::string_view) noexcept override {++parts;return accept;}
};
} // namespace observed
