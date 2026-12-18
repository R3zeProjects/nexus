#include "acsoe/archive.hpp"
#include <algorithm>
#include <charconv>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace acsoe {
namespace {
constexpr std::size_t max_chunk = 16 * 1024 * 1024;
std::uint64_t numeric(std::string_view s) {
    std::uint64_t n{};
    const auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (ec != std::errc{} || p != s.data() + s.size() || n == 0 || std::to_string(n) != s) return 0;
    return n;
}
std::uint64_t next_id(const fs::path& dir) {
    std::uint64_t max{};
    for (const auto& entry : fs::directory_iterator(dir)) {
        max = std::max(max, numeric(entry.path().filename().string()));
    }
    if (max == std::numeric_limits<std::uint64_t>::max()) throw std::runtime_error("archive id exhausted");
    return max + 1;
}
std::string read_file(const fs::path& p) {
    const auto n = fs::file_size(p);
    if (n > max_chunk) throw std::runtime_error("oversized chunk");
    std::ifstream in(p, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open chunk");
    std::string out(static_cast<std::size_t>(n), '\0');
    if (!in.read(out.data(), static_cast<std::streamsize>(out.size()))) throw std::runtime_error("chunk read failed");
    if (in.peek() != std::char_traits<char>::eof()) throw std::runtime_error("chunk changed during read");
    utf8_complete_prefix(out, true);
    return out;
}
std::unordered_set<std::u32string> terms(std::string_view text) {
    utf8_complete_prefix(text, true);
    std::unordered_set<std::u32string> result;
    std::u32string word;
    const auto flush = [&] { if (!word.empty()) result.insert(word); word.clear(); };
    for (std::size_t i = 0; i < text.size();) {
        unsigned c = static_cast<unsigned char>(text[i++]);
        char32_t u = c;
        int n = 0;
        if (c >= 0xF0) { u = c & 7; n = 3; }
        else if (c >= 0xE0) { u = c & 15; n = 2; }
        else if (c >= 0xC0) { u = c & 31; n = 1; }
        while (n--) u = (u << 6) | (static_cast<unsigned char>(text[i++]) & 63);
        if (u >= U'A' && u <= U'Z') u += 32;
        if (u >= 0x410 && u <= 0x42F) u += 32;
        if (u == 0x401) u = 0x451;
        if ((u >= U'a' && u <= U'z') || (u >= U'0' && u <= U'9') || (u >= 0x430 && u <= 0x44f) || u == 0x451 || u == U'_') word += u;
        else flush();
    }
    flush();
    return result;
}
}
std::string to_string(ChunkId id) { return std::to_string(id.document) + ":" + std::to_string(id.part); }
std::size_t utf8_complete_prefix(std::string_view s, bool eof) {
    for (std::size_t i = 0; i < s.size();) {
        const auto first = static_cast<unsigned char>(s[i]);
        std::size_t n = 0;
        if (first < 0x80) n = 1;
        else if (first >= 0xC2 && first <= 0xDF) n = 2;
        else if (first >= 0xE0 && first <= 0xEF) n = 3;
        else if (first >= 0xF0 && first <= 0xF4) n = 4;
        else throw std::runtime_error("invalid UTF-8 leading byte");
        for (std::size_t j = 1; j < n && j < s.size() - i; ++j) {
            const auto v = static_cast<unsigned char>(s[i+j]);
            if ((v & 0xC0) != 0x80 || (j == 1 && ((first == 0xE0 && v < 0xA0) || (first == 0xED && v >= 0xA0) || (first == 0xF0 && v < 0x90) || (first == 0xF4 && v >= 0x90)))) throw std::runtime_error("invalid UTF-8 continuation");
        }
        if (n > s.size() - i) {
            if (eof) throw std::runtime_error("incomplete UTF-8 at end of file");
            return i;
        }
        i += n;
    }
    return s.size();
}
std::size_t utf8_split(std::string_view text) {
    std::size_t mid = text.size() / 2;
    while (mid && (static_cast<unsigned char>(text[mid]) & 0xC0) == 0x80) --mid;
    if (!mid) {
        mid = text.size() / 2;
        while (mid < text.size() && (static_cast<unsigned char>(text[mid]) & 0xC0) == 0x80) ++mid;
    }
    return mid;
}
void write_file(const fs::path& path, std::string_view text) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out || !out.write(text.data(), static_cast<std::streamsize>(text.size()))) throw std::runtime_error("file write failed");
    out.close();
    if (!out) throw std::runtime_error("file close failed");
}
Archive::Archive(fs::path root) : root_(std::move(root)) {
    fs::create_directories(root_ / "documents");
    fs::create_directories(root_ / "runs");
}
std::uint64_t Archive::add_file(const fs::path& source, std::size_t chunk_bytes) {
    if (chunk_bytes < 4 || chunk_bytes > max_chunk) throw std::invalid_argument("chunk_bytes must be 4..16777216");
    std::ifstream in(source, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open source");
    const auto docs = root_ / "documents";
    const auto id = next_id(docs);
    const auto stage = docs / ("stage-" + std::to_string(id));
    if (!fs::create_directory(stage)) throw std::runtime_error("staging directory exists; inspect and remove manually");
    try {
        std::vector<char> buf(chunk_bytes);
        std::string carry;
        std::uint64_t part = 0;
        for (;;) {
            const auto requested = chunk_bytes - carry.size();
            in.read(buf.data(), static_cast<std::streamsize>(requested));
            if (in.bad() || (in.fail() && !in.eof())) throw std::runtime_error("source read failed");
            carry.append(buf.data(), static_cast<std::size_t>(in.gcount()));
            const auto n = utf8_complete_prefix(carry, in.eof());
            if (n) {
                if (part == std::numeric_limits<std::uint64_t>::max()) throw std::runtime_error("part id exhausted");
                write_file(stage / (std::to_string(++part) + ".txt"), std::string_view(carry).substr(0,n));
                carry.erase(0,n);
            }
            if (in.eof()) break;
        }
        if (!part) throw std::runtime_error("empty document");
        auto name = source.filename().u8string();
        write_file(stage / "source.name", std::string_view(reinterpret_cast<const char*>(name.data()),name.size()));
        const auto dest = docs / std::to_string(id);
        if (fs::exists(dest)) throw std::runtime_error("document already exists");
        fs::rename(stage, dest);
    } catch (...) {
        std::error_code ec;
        fs::remove_all(stage, ec);
        throw;
    }
    return id;
}
std::vector<ChunkInfo> Archive::list() const {
    std::vector<ChunkInfo> out;
    for (const auto& doc : fs::directory_iterator(root_ / "documents")) {
        const auto id = numeric(doc.path().filename().string());
        if (!id) continue;
        if (!doc.is_directory() || doc.is_symlink()) throw std::runtime_error("invalid document directory");
        std::vector<ChunkInfo> parts;
        for (const auto& f : fs::directory_iterator(doc.path())) {
            if (f.path().extension() != ".txt") continue;
            const auto p = numeric(f.path().stem().string());
            if (!p || !f.is_regular_file() || f.is_symlink()) throw std::runtime_error("invalid chunk file");
            const auto n = f.file_size();
            if (!n || n > max_chunk) throw std::runtime_error("invalid chunk size");
            parts.push_back({{id,p},n});
        }
        std::ranges::sort(parts, {}, &ChunkInfo::id);
        if (parts.empty()) throw std::runtime_error("document has no chunks");
        for (std::size_t i=0;i<parts.size();++i) if (parts[i].id.part != i+1) throw std::runtime_error("missing chunk");
        out.insert(out.end(),parts.begin(),parts.end());
    }
    std::ranges::sort(out, {}, &ChunkInfo::id);
    return out;
}
std::string Archive::read(ChunkId id) const {
    if (!id.document || !id.part) throw std::invalid_argument("zero chunk id");
    const auto dir = root_ / "documents" / std::to_string(id.document);
    const auto p = dir / (std::to_string(id.part) + ".txt");
    if (fs::is_symlink(dir) || fs::is_symlink(p) || !fs::is_regular_file(p)) throw std::runtime_error("chunk unavailable");
    return read_file(p);
}
std::vector<RankedChunk> Archive::rank(std::string_view q, const std::vector<ChunkInfo>& corpus) const {
    const auto query = terms(q);
    std::vector<RankedChunk> ranked;
    for (const auto& info : corpus) {
        const auto words = terms(read(info.id));
        std::size_t score = 0;
        for (const auto& w : query) score += words.contains(w);
        ranked.push_back({info,score});
    }
    std::ranges::sort(ranked, [](const auto& a, const auto& b) { return a.score != b.score ? a.score > b.score : a.info.id < b.info.id; });
    return ranked;
}
fs::path Archive::new_run() const {
    const auto dir = root_ / "runs";
    const auto path = dir / std::to_string(next_id(dir));
    if (!fs::create_directory(path)) throw std::runtime_error("run directory exists");
    return path;
}
}
