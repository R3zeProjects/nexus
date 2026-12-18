#pragma once

#include "nexus_next/guard.hpp"

#include <expected>
#include <memory>
#include <optional>
#include <stop_token>
#include <string>
#include <thread>

namespace titan::live::v1 {
namespace g=nexus::next::v1::guard;
using View=std::string_view;
template<class T>
using Open=std::expected<std::unique_ptr<T>,g::Reason>;

/// Linux path adapter. Borrows no string, opens only the parent directory.
/// The client owns the marker and must keep its parent stable for the session.
class Channel final : public g::ProbeV1 {
    int parent_=-1;
    std::string directory_,leaf_;
    Channel()=default;
    g::Host host() override;
    nexus::next::v1::Bytes gpu_free() override;
public:
    ~Channel();
    Channel(const Channel&)=delete;
    Channel(Channel&&)=delete;
    Channel& operator=(const Channel&)=delete;
    Channel& operator=(Channel&&)=delete;

    [[nodiscard]] static Open<Channel> open(std::optional<View>) noexcept;
    [[nodiscard]] bool has_marker() const noexcept { return parent_>=0; }
    [[nodiscard]] g::Tick now() noexcept override;
    [[nodiscard]] g::Marker marker() noexcept override;
};

/// One owner, one generation. The probe must outlive the watch. The monitor
/// never touches the model or transport. Finish on the owner before committing.
class Watch final {
    struct Port final {g::ProbeV1& input; bool marker;};
    Port port_;
    g::Gate gate_;
    std::stop_source stop_;
    std::optional<g::Reason> outcome_;
    std::jthread observer_; // destroyed first, including on an early return
    Watch(g::ProbeV1&,bool);
    void observe(std::stop_token) noexcept;
public:
    ~Watch()=default;
    Watch(const Watch&)=delete;
    Watch(Watch&&)=delete;
    Watch& operator=(const Watch&)=delete;
    Watch& operator=(Watch&&)=delete;

    [[nodiscard]] static Open<Watch> start(g::ProbeV1&,bool has_marker,int timeout_ms) noexcept;
    [[nodiscard]] std::stop_token token() const noexcept { return stop_.get_token(); }
    [[nodiscard]] g::Reason finish() noexcept;
};
} // namespace titan::live::v1
