#pragma once
#include "nexus_next/transport.hpp"
#include <chrono>

namespace nexus::next::bridge {
namespace cpu=::nexus::next::v1::transport;
#ifdef NEXT_BITS
using CpuMedian=cpu::Network;
#else
using CpuMedian=cpu::Sorted;
#endif
using TransportControl=cpu::Controller<CpuMedian>;

// All closures are borrowed for one call in the private worker.
template<class Room,class Sync,class Select,class Submit>
class TransportPort final {
    using Clock=std::chrono::steady_clock;
    Room& room_;
    Sync& sync_;
    Select& select_;
    Submit& submit_;
    Clock::time_point begin_;
public:
    static constexpr int version=1;
    TransportPort(Room& room,Sync& sync,Select& select,Submit& submit)
        :room_(room),sync_(sync),select_(select),submit_(submit) {}
    [[nodiscard]] std::uint64_t room() {return room_();}
    void sync() {sync_();}
    void bands(bool enabled) {select_(enabled);}
    void start() {begin_=Clock::now();}
    void submit() {submit_();}
    [[nodiscard]] double elapsed() {
        return std::chrono::duration<double,std::milli>(Clock::now()-begin_).count()*1000.0;
    }
};
}

namespace nx {
// Only for the original test-dispatch.cpp and the independent trace reader.
// Engine uses TransportControl directly, with no mutable copy of public fields.
struct Transport final : ::nexus::next::v1::transport::Report {
private:
    ::nexus::next::bridge::TransportControl controller_;
public:
    bool check_pressure() const noexcept {return controller_.check_pressure();}
    bool choose(bool pressure=false) {return controller_.choose(pressure);}
    void observe(double us) {
        controller_.observe(us);
        static_cast<Report&>(*this)=controller_.stats();
    }
};
}
