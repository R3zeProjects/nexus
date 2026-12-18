#pragma once
#include "nexus_next/execution.hpp"
#include <cstdio>
#include <memory>
#include <utility>

namespace nexus::next::v1 {
enum class LoadError : std::uint8_t {
    invalid_path, unavailable, not_regular, io_error, source_changed, source_closed,
    source_mismatch, invalid_mapping, invalid_budget, invalid_layers, provider_failed,
    cancelled, resource_check, accounting_overflow, gpu_placement_missing, unexpected_gpu
};
template<class T> using LoadResult=std::expected<T,LoadError>;
[[nodiscard]] std::string_view load_reason(LoadError) noexcept;

/// Единственный владелец, без одновременного использования курсора из разных потоков.
class ModelSource final {
    struct Close { void operator()(std::FILE* fp) const noexcept { std::fclose(fp); } };
    using File=std::unique_ptr<std::FILE,Close>;
    struct Stamp {
        Count device{},identity{},size{};
        Signed modified{},fraction{};
        constexpr bool operator==(const Stamp&) const noexcept=default;
    };
    File file_;
    Stamp baseline_{};
    [[nodiscard]] static LoadResult<Stamp> stamp(std::FILE*) noexcept;
    ModelSource(File file,Stamp mark) noexcept : file_(std::move(file)),baseline_(mark) {}
public:
    ModelSource()=default;
    ModelSource(const ModelSource&)=delete;
    ModelSource& operator=(const ModelSource&)=delete;
    ModelSource(ModelSource&&) noexcept=default;
    ModelSource& operator=(ModelSource&&) noexcept=default;
    ~ModelSource()=default;
    [[nodiscard]] static LoadResult<ModelSource> open(std::string_view path);
    [[nodiscard]] std::FILE* borrow() const & noexcept { return file_.get(); }
    std::FILE* borrow() const &&=delete;
    [[nodiscard]] Bytes size() const noexcept { return Bytes{file_ ? baseline_.size : Count{0}}; }
    [[nodiscard]] LoadResult<void> check() const noexcept;
    [[nodiscard]] LoadResult<void> restart() noexcept;
};

enum class Entry : std::uint8_t { inspected, manual_path };
enum class Mapping : std::uint8_t { mmap, demand, views };
struct Destination final {
    bool gpu=false, split=false;
    int layers=-1;
    MiB actual{},experts{};
};
struct ModelRequest final {
    Entry entry=Entry::inspected;
    MapPolicy mapping=MapPolicy::legacy;
    Destination target{};
    bool repack=true;
    struct Access final { bool strict=false, windows=false; } access{};
};
struct LoadPlan final {
    Entry entry;
    Mapping mapping;
    int layers;
    MiB weights;
    struct Controls final { bool repack,split; constexpr bool operator==(const Controls&) const noexcept=default; } control;
    constexpr bool operator==(const LoadPlan&) const noexcept=default;
};
[[nodiscard]] LoadResult<LoadPlan> prepare_model(ModelRequest) noexcept;

template<class P>
concept LoaderV1=requires(P& loader, std::FILE* fp, const LoadPlan& plan, typename P::Resource* resource) {
    requires P::version==1;
    { loader.acquire(fp,plan) } -> std::same_as<LoadResult<typename P::Resource*>>;
    { loader.verify(resource) } -> std::same_as<LoadResult<void>>;
    { P::release(resource) } noexcept -> std::same_as<void>;
};

/// В обратном порядке разрушения сначала модель, затем её источник.
template<LoaderV1 Provider>
class ModelLease final {
    using Resource=typename Provider::Resource;
    struct Destroy {
        void operator()(Resource* value) const noexcept { Provider::release(value); }
    };
    ModelSource source_;
    std::unique_ptr<Resource,Destroy> resource_;
public:
    ModelLease()=default;
    ModelLease(const ModelLease&)=delete;
    ModelLease& operator=(const ModelLease&)=delete;
    ModelLease(ModelLease&&) noexcept=default;
    ModelLease& operator=(ModelLease&& from) noexcept {
        if (this!=&from) {
            reset();
            source_=std::move(from.source_);
            resource_=std::move(from.resource_);
        }
        return *this;
    }
    ~ModelLease()=default;
    void reset() noexcept {
        resource_.reset();
        source_={};
    }
    [[nodiscard]] Resource* get() const & noexcept { return resource_.get(); }
    Resource* get() const &&=delete;
    [[nodiscard]] explicit operator bool() const noexcept { return resource_!=nullptr; }

    /// Принять владение может только полностью проверенный результат.
    [[nodiscard]] static LoadResult<ModelLease> begin(ModelSource input, ModelRequest request, Provider& provider) {
        const auto plan=prepare_model(request);
        if (!plan) return std::unexpected(plan.error());
        const bool profiled=plan->entry==Entry::inspected;
        if (profiled != (input.borrow()!=nullptr)) return std::unexpected(LoadError::source_mismatch);
        if (profiled) {
            auto checked=input.restart();
            if (!checked) return std::unexpected(checked.error());
        }
        ModelLease pending;
        pending.source_=std::move(input);
        auto resource=provider.acquire(pending.source_.borrow(),*plan);
        if (!resource) return std::unexpected(resource.error());
        if (!*resource) return std::unexpected(LoadError::provider_failed);
        pending.resource_.reset(*resource);
        if (profiled) {
            auto checked=pending.source_.check();
            if (!checked) return std::unexpected(checked.error());
        }
        auto post=provider.verify(*resource);
        if (!post) return std::unexpected(post.error());
        return pending;
    }
};
} // namespace nexus::next::v1
