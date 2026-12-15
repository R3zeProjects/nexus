#pragma once

#include "nexus_next/model_source.hpp"
#include "titan/decoder.hpp"

#include <chrono>

namespace bench {
namespace cpu=titan::decoder::v1;
namespace input=titan::catalog::v1;
namespace nx=nexus::next::v1;
using Clock=std::chrono::steady_clock;
using Count=cpu::Count;

// Same positional reader as Store::open. Count only successful model reads.
// One synchronous decoder on one thread; never shared between samples.
class Observation final : public input::SourceV1, public cpu::TokenSinkV1 {
    input::File file_;
public:
    explicit Observation(nx::ModelSource& source) noexcept : file_(source) {}
    Count bytes{},calls{},first_bytes{},tokens{};
    Clock::time_point first{},last{};

    Count extent() const noexcept override { return file_.extent(); }
    input::Error verify() const noexcept override { return file_.verify(); }
    input::Error read(Count offset,std::span<std::byte> destination) noexcept override {
        const auto status=file_.read(offset,destination);
        if (status==input::Error::ok) {
            bytes+=destination.size();
            ++calls;
        }
        return status;
    }

    bool write(cpu::Token) noexcept override {
        last=Clock::now();
        if (!tokens++) {
            first=last;
            first_bytes=bytes;
        }
        return true;
    }
};
} // namespace bench
