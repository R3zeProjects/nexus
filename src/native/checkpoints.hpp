#pragma once
#include "prefix.hpp"
#include "titan/checkpoints.hpp"

namespace titan::decoder::v1::detail {
using Lengths=std::span<const std::uint16_t>;
[[nodiscard]] Count oldest_leaf(Lengths) noexcept;
[[nodiscard]] Count scan_leaf(Lengths) noexcept;
struct ArchivePolicy final {
    static constexpr int version=1;
    using Select=Count (*)(Lengths) noexcept;
    Select victim=oldest_leaf;
    Policy::Allocate copy=allocate_row;
};

/// One strict chain of processed token prefixes. No public import/export.
class Journal final {
    struct Entry final {
        std::unique_ptr<Token[]> ids;
        std::unique_ptr<float[]> data;
        Count size{},width{},cost{};
        [[nodiscard]] Prompt key() const noexcept { return {ids.get(),size}; }
    };
    struct Chain final {
        std::array<Entry,64> list{};
        Count count{},used{};
    };
    const Checkpoints config_;
    const ArchivePolicy policy_;
    Chain chain_{};
    std::atomic<CheckpointState> published_{CheckpointState{}};
    void drop(Count) noexcept;
    [[nodiscard]] bool make_room(Count);
public:
    static constexpr int version=1;
    explicit Journal(Checkpoints,ArchivePolicy = {});
    Journal(const Journal&)=delete;
    Journal& operator=(const Journal&)=delete;
    Journal(Journal&&)=delete;
    Journal& operator=(Journal&&)=delete;
    ~Journal()=default;
    [[nodiscard]] const Checkpoints& config() const noexcept {return config_;}
    [[nodiscard]] static Count price(Count length,Count values,Count room) noexcept;
    /// All writers are serialized by Prepared. Read only from retained() concurrently.
    void filter(Prompt) noexcept;
    [[nodiscard]] bool capture(const Prefix&,std::stop_token);
    [[nodiscard]] bool restore(Prompt,Prefix&,std::stop_token) const;
    void clear() noexcept;
    void publish() noexcept;
    [[nodiscard]] CheckpointState retained() const noexcept {
        return published_.load(std::memory_order_acquire);
    }
};
} // namespace titan::decoder::v1::detail
