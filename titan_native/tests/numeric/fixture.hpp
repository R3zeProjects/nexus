#pragma once
#include "titan/weights.hpp"
#include "../assertions.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <memory>
#include <span>
#include <vector>

namespace sample {
using U = std::uint64_t;
using W = std::uint32_t;
using B = std::byte;
using Bytes = std::vector<B>;
using V = std::string_view;
namespace cc = titan::catalog::v1;
namespace wt = titan::weights::v1;

struct Writer final {
    Bytes raw;
    template<class T> void put(T v) {
        for (B b : std::bit_cast<std::array<B,sizeof(T)>>(v)) raw.push_back(b);
    }
    void text(V v) {
        put(U(v.size()));
        for (B b : std::as_bytes(std::span(v))) raw.push_back(b);
    }
    void align() { raw.resize((raw.size()+31)/32*32, B{0}); }
    void head(U tensors=1, U fields=1) {
        put(W{0x46554747}); put(W{3}); put(tensors); put(fields);
        text("general.architecture"); put(W{8}); text("llama");
    }
};

class Source final : public cc::SourceV1 {
    Bytes data_;
public:
    cc::Error fault{};
    std::stop_source* stop{};
    explicit Source(Bytes bytes) : data_(std::move(bytes)) {}
    U extent() const noexcept override { return data_.size(); }
    cc::Error verify() const noexcept override { return cc::Error::ok; }
    cc::Error read(U at, std::span<B> out) noexcept override {
        if (stop) stop->request_stop();
        if (fault!=cc::Error::ok) return fault;
        return cc::Memory(data_).read(at,out);
    }
};

inline wt::Store open(std::shared_ptr<Source> data, U capacity) {
    wt::Options opt{};
    opt.bytes=capacity;
    auto store=wt::Store::attach(std::move(data),opt);
    CHECK(store);
    return std::move(*store);
}

template<class T>
std::shared_ptr<Source> matrix(W kind, std::initializer_list<U> dims, const std::vector<T>& data) {
    Writer w;
    w.head();
    w.text("w");
    w.put(W(dims.size()));
    for (U d:dims) w.put(d);
    w.put(kind); w.put(U{0}); w.align();
    for (T v:data) w.put(v);
    return std::make_shared<Source>(std::move(w.raw));
}
} // namespace sample
