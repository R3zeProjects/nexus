#include "nexus_next/model_source.hpp"
#include <filesystem>
#include <string>
#include <sys/stat.h>
#ifdef _WIN32
#include <io.h>
#include <share.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace nexus::next::v1 {
namespace { using E=LoadError; }

LoadResult<ModelSource::Stamp> ModelSource::stamp(std::FILE* fp) noexcept {
    if (!fp) return std::unexpected(E::source_closed);
    Signed fraction{};
#ifdef _WIN32
    struct _stat64 data{};
    if (_fstat64(_fileno(fp),&data)!=0) return std::unexpected(E::io_error);
    if ((data.st_mode&_S_IFMT)!=_S_IFREG) return std::unexpected(E::not_regular);
#else
    struct stat data{};
    if (::fstat(::fileno(fp),&data)!=0) return std::unexpected(E::io_error);
    if (!S_ISREG(data.st_mode)) return std::unexpected(E::not_regular);
#ifdef __APPLE__
    fraction=static_cast<Signed>(data.st_mtimespec.tv_nsec);
#else
    fraction=static_cast<Signed>(data.st_mtim.tv_nsec);
#endif
#endif
    if (data.st_size<0) return std::unexpected(E::io_error);
    return Stamp{static_cast<Count>(data.st_dev),static_cast<Count>(data.st_ino),static_cast<Count>(data.st_size),
                 static_cast<Signed>(data.st_mtime),fraction};
}

LoadResult<ModelSource> ModelSource::open(std::string_view path) {
    if (path.empty() || path.find('\0')!=std::string_view::npos) return std::unexpected(E::invalid_path);
#ifdef _WIN32
    File file;
    try {
        const std::u8string utf8{path.begin(),path.end()};
        const std::filesystem::path native{utf8};
        std::error_code ec;
        if (std::filesystem::is_directory(native,ec)) return std::unexpected(E::not_regular);
        file.reset(_wfsopen(native.c_str(),L"rb",_SH_DENYNO));
    } catch (const std::filesystem::filesystem_error&) {
        return std::unexpected(E::invalid_path);
    }
    if (!file) return std::unexpected(E::unavailable);
#else
    const std::string native{path};
    const int fd=::open(native.c_str(),O_RDONLY|O_CLOEXEC|O_NONBLOCK);
    if (fd<0) return std::unexpected(E::unavailable);
    File file{::fdopen(fd,"rb")};
    if (!file) {
        ::close(fd);
        return std::unexpected(E::io_error);
    }
#endif
    auto mark=stamp(file.get());
    if (!mark) return std::unexpected(mark.error());
    return ModelSource{std::move(file),*mark};
}
LoadResult<void> ModelSource::check() const noexcept {
    auto mark=stamp(file_.get());
    if (!mark) return std::unexpected(mark.error());
    if (*mark!=baseline_) return std::unexpected(E::source_changed);
    return {};
}
LoadResult<void> ModelSource::restart() noexcept {
    auto state=check();
    if (!state) return state;
    if (std::fseek(file_.get(),0,SEEK_SET)!=0) return std::unexpected(E::io_error);
    std::clearerr(file_.get());
    return {};
}

LoadResult<LoadPlan> prepare_model(ModelRequest request) noexcept {
    const auto& target=request.target;
    if (request.entry>Entry::manual_path || request.mapping>MapPolicy::demand)
        return std::unexpected(E::invalid_mapping);
    if (target.layers < -1 || target.layers>4096) return std::unexpected(E::invalid_layers);
    if (target.gpu) {
        if (target.actual.count()>1048576 || target.experts>=target.actual || request.access.strict ||
            (target.experts.count() && !target.split))
            return std::unexpected(E::invalid_budget);
    } else if (target.actual.count() || target.experts.count() || target.split) {
        return std::unexpected(E::invalid_budget);
    }
    if (request.access.strict && request.repack) return std::unexpected(E::invalid_mapping);
    auto strategy=request.mapping==MapPolicy::demand ? Mapping::demand : Mapping::mmap;
    if (request.access.windows) {
        if (strategy!=Mapping::demand || !request.access.strict || request.entry!=Entry::inspected)
            return std::unexpected(E::invalid_mapping);
        strategy=Mapping::views;
    }
    return LoadPlan{request.entry,strategy,target.gpu ? target.layers : 0,
                    MiB{target.actual.count()-target.experts.count()},{request.repack,target.split}};
}
std::string_view load_reason(LoadError code) noexcept {
    switch (code) {
    case E::invalid_path: return "invalid_model_path";
    case E::unavailable: return "model_not_found";
    case E::not_regular: return "model_not_regular";
    case E::io_error: return "model_file_io_error";
    case E::source_changed: return "model_source_changed";
    case E::source_closed: return "model_source_closed";
    case E::source_mismatch: return "model_source_mismatch";
    case E::invalid_mapping: return "invalid_model_mapping";
    case E::invalid_budget: return "gpu_admission";
    case E::invalid_layers: return "invalid_gpu_layers";
    case E::provider_failed: return "model_load_failed";
    case E::cancelled: return "cancelled";
    case E::resource_check: return "model_resource_check_failed";
    case E::accounting_overflow: return "model_accounting_overflow";
    case E::gpu_placement_missing: return "gpu_placement_missing";
    case E::unexpected_gpu: return "unexpected_gpu_placement";
    }
    return "unknown_model_load_error";
}
} // namespace nexus::next::v1
