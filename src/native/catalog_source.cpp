#include "titan/catalog.hpp"
#include "nexus_next/model_source.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>
#include <unistd.h>

namespace titan::catalog::v1 {
namespace {
Error translate(nexus::next::v1::LoadError why) noexcept {
    using enum nexus::next::v1::LoadError;
    switch (why) {
    case invalid_path:   return Error::invalid_model_path;
    case unavailable:    return Error::model_not_found;
    case not_regular:    return Error::model_not_regular;
    case source_closed:  return Error::model_source_closed;
    case source_changed: return Error::model_source_changed;
    default:             return Error::model_file_io_error;
    }
}
} // namespace

Error Memory::read(Count start, std::span<std::byte> destination) noexcept {
    if (start>extent() || destination.size()>extent()-start) return Error::short_read;
    if (!destination.empty()) std::memmove(destination.data(),data_.data()+start,destination.size());
    return Error::ok;
}

Count File::extent() const noexcept { return source_.size().count(); }
Error File::verify() const noexcept {
    auto state=source_.check();
    return state ? Error::ok : translate(state.error());
}

Error File::read(Count start, std::span<std::byte> destination) noexcept {
    static_assert(sizeof(off_t)>=8);
    auto* stream=source_.borrow();
    if (!stream) return Error::model_source_closed;
    if (start>extent() || destination.size()>extent()-start) return Error::short_read;
    const int fd=::fileno(stream);
    if (fd<0) return Error::model_file_io_error;
    while (!destination.empty()) {
        // The entire range already fits the signed size reported by fstat.
        const auto batch=std::min<std::size_t>(destination.size(),1U<<20);
        const auto n=::pread(fd,destination.data(),batch,static_cast<off_t>(start));
        if (n<0) {
            if (errno==EINTR) continue;
            return Error::model_file_io_error;
        }
        if (n==0) return Error::short_read;
        const auto bytes=static_cast<std::size_t>(n);
        start+=bytes;
        destination=destination.subspan(bytes);
    }
    return Error::ok;
}

Result inspect(View path,const Options& options) noexcept {
    if (options.stop.stop_requested()) return std::unexpected(Failure{Error::cancelled});
    try {
        auto opened=nexus::next::v1::ModelSource::open(path);
        if (!opened) return std::unexpected(Failure{translate(opened.error())});
        File input{*opened};
        return scan(input,options);
    } catch (const std::bad_alloc&) {
        return std::unexpected(Failure{Error::allocation_failed});
    } catch (...) {
        return std::unexpected(Failure{Error::internal_error});
    }
}
} // namespace titan::catalog::v1
