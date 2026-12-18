#pragma once
#include <compare>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace acsoe {
namespace fs = std::filesystem;
struct ChunkId {
    std::uint64_t document{}, part{};
    auto operator<=>(const ChunkId&) const = default;
};
std::string to_string(ChunkId id);
struct ChunkInfo { ChunkId id; std::uintmax_t bytes; };
struct RankedChunk { ChunkInfo info; std::size_t score; };
// Single writer; immutable committed documents. No cross-process locking.
class Archive final {
public:
    explicit Archive(fs::path root);
    Archive(const Archive&) = delete;
    Archive& operator=(const Archive&) = delete;
    Archive(Archive&&) = delete;
    Archive& operator=(Archive&&) = delete;
    ~Archive() = default;
    std::uint64_t add_file(const fs::path& source, std::size_t chunk_bytes);
    [[nodiscard]] std::vector<ChunkInfo> list() const;
    [[nodiscard]] std::string read(ChunkId id) const;
    [[nodiscard]] std::vector<RankedChunk> rank(std::string_view query, const std::vector<ChunkInfo>& corpus) const;
    [[nodiscard]] fs::path new_run() const;
private:
    fs::path root_;
};
// Returns a strict UTF-8 prefix ending at a code-point boundary; rejects invalid UTF-8.
// A valid incomplete trailing sequence is allowed only if eof == false.
std::size_t utf8_complete_prefix(std::string_view bytes, bool eof);
std::size_t utf8_split(std::string_view text);
void write_file(const fs::path& path, std::string_view text);
}
