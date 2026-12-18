#pragma once
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <span>
#include <vector>
namespace acsoe {
struct KvShape { std::size_t rows, key_dim, value_dim; };
class KvReader {
public:
    virtual ~KvReader() = default;
    [[nodiscard]] virtual KvShape shape() const noexcept = 0;
    // Read exactly the requested consecutive rows; throw on any failure.
    virtual void read(std::size_t first, std::size_t count, std::span<float> keys, std::span<float> values) = 0;
};
// Experimental local binary format: native-endian IEEE float32, row-major,
// separate immutable K and V files, no header or model metadata.
class FileKvReader final : public KvReader {
public:
    FileKvReader(KvShape shape, const std::filesystem::path& keys, const std::filesystem::path& values);
    [[nodiscard]] KvShape shape() const noexcept override {return shape_;}
    void read(std::size_t first, std::size_t count, std::span<float> keys, std::span<float> values) override;
private:
    KvShape shape_;
    std::ifstream keys_, values_;
};
// Single-head, single-query dense attention with a causal prefix.
// Keys are assumed to already include position encoding. All visible rows are used.
// Memory: O(page_rows * (key_dim + value_dim) + value_dim).
[[nodiscard]] std::vector<double> paged_attention(KvReader& reader, std::span<const float> query, std::size_t visible_rows, std::size_t page_rows);
}
