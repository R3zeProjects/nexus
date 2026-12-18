#pragma once
#include "checkpoints.hpp"
#include "titan/verification.hpp"

namespace titan::decoder::v1::detail {
/// One private, bounded chain. A cut owns only a length and a checksum;
/// all earlier position rows are shared until the entire chain is cleared.
class Delta final {
    static constexpr Count span=64;
    struct Page final {
        std::array<std::unique_ptr<float[]>,span> values{};
        std::array<Token,span> ids{};
    };
    struct Cut final { Count length{},digest{}; };
    struct Chain final {
        std::array<std::unique_ptr<Page>,max_context/span> pages{};
        std::array<Cut,64> cuts{};
        Count count{},width{},used{};
        [[nodiscard]] Count size() const noexcept {return count ? cuts[count-1].length : 0;}
    };
    const Checkpoints config_;
    const ArchivePolicy policy_;
    Chain chain_{};
    std::atomic<CheckpointState> published_{CheckpointState{}};
    [[nodiscard]] const Page& page(Count) const;
    [[nodiscard]] std::span<const float> row(Count) const;
    [[nodiscard]] Count common(Prompt) const;
    [[nodiscard]] bool extends(const Prefix&,std::stop_token) const;
    void insert(Cut);
public:
    static constexpr int version=1;
    explicit Delta(Checkpoints,ArchivePolicy = {});
    ~Delta()=default;
    Delta(const Delta&)=delete;
    Delta(Delta&&)=delete;
    Delta& operator=(const Delta&)=delete;
    Delta& operator=(Delta&&)=delete;
    [[nodiscard]] static constexpr Count page_bytes() noexcept {return sizeof(Page);}
    [[nodiscard]] static constexpr Count cut_bytes() noexcept {return sizeof(Cut);}
    [[nodiscard]] static Count price(Count length,Count values,Count room) noexcept;
    [[nodiscard]] const Checkpoints& config() const noexcept {return config_;}
    [[nodiscard]] bool capture(const Prefix&,std::stop_token);
    [[nodiscard]] bool restore(Prompt,Prefix&,std::stop_token) const;
    [[nodiscard]] Verification audit(std::stop_token) const;
    void clear() noexcept;
    void publish() noexcept;
    /// Only this accessor may race a writer. No borrowed pointers escape.
    [[nodiscard]] CheckpointState retained() const noexcept {
        return published_.load(std::memory_order_acquire);
    }
};
} // namespace titan::decoder::v1::detail
