#include "nexus_next/pages.hpp"
#include <new>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sys/mman.h>
#endif

namespace nexus::next::v1 {
void* SystemPages::map(std::size_t size) noexcept {
#if defined(_WIN32)
    return VirtualAlloc(nullptr,size,MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE);
#elif defined(__linux__)
    void* raw=mmap(nullptr,size,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    if (raw==MAP_FAILED) return nullptr;
    if (!raw) { static_cast<void>(munmap(raw,size)); return nullptr; }
    return raw;
#else
    static_cast<void>(size);
    return nullptr;
#endif
}
void* SystemPages::ordinary(std::size_t size,std::size_t alignment) noexcept {
    return ::operator new(size,std::align_val_t{alignment},std::nothrow);
}
void SystemPages::release(PageBlock b) noexcept {
    if (!b.data) return;
    if (b.kind==PageKind::ordinary) {
        ::operator delete(b.data,std::align_val_t{b.alignment});
        return;
    }
#if defined(_WIN32)
    static_cast<void>(VirtualFree(b.data,0,MEM_RELEASE));
#elif defined(__linux__)
    static_cast<void>(munmap(b.data,b.size));
#endif
}
bool SystemPages::small(PageBlock b) noexcept {
#if defined(__linux__) && defined(MADV_NOHUGEPAGE)
    return b.kind==PageKind::mapped && madvise(b.data,b.size,MADV_NOHUGEPAGE)==0;
#else
    static_cast<void>(b);
    return false;
#endif
}
bool SystemPages::discard(PageBlock b) noexcept {
#if defined(__linux__) && defined(MADV_DONTNEED)
    return b.kind==PageKind::mapped && madvise(b.data,b.size,MADV_DONTNEED)==0;
#else
    static_cast<void>(b);
    return false;
#endif
}
} // namespace nexus::next::v1
