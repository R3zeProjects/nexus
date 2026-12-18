#pragma once

// Request-scoped SPSC pipeline. No detached tasks or borrowed pointers across
// requests. N is one *synchronous* slot or 2..4 producer/consumer slots.
#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace nx {
struct InputSpan {
    size_t first, count;
    bool last;
};
struct InputFlowStats {
    size_t slots = 0, batches = 0, high_water = 0, blocked = 0;
    size_t live_ids_peak = 0;
};
constexpr size_t max_input_slots = 4;
inline InputSpan next_span(size_t first, size_t total, size_t batch, size_t stride) {
    if (first >= total || !batch) throw std::invalid_argument("invalid_input_span");
    size_t n = std::min(batch, total - first);
    if (stride) n = std::min(n, stride - first%stride);
    return {first,n,first+n == total};
}

// prepare() writes only slot[i] using immutable token IDs and static positions;
// consume() owns all context access, including KV, routing and checkpoints.
// The read position stays fixed until consume() returns. A producer can never
// overwrite an active batch. Blocking waits do not spin or discard requests.
template<class Prepare, class Consume>
InputFlowStats input_flow(size_t first, size_t total, size_t batch, size_t stride,
                          size_t capacity, Prepare prepare, Consume consume) {
    if (!capacity || capacity > max_input_slots || first > total || !batch)
        throw std::invalid_argument("invalid_input_flow");
    InputFlowStats stats;
    if (first == total) return stats;
    if (capacity == 1 || next_span(first,total,batch,stride).last) {
        stats.slots = stats.high_water = 1;
        while (first < total) {
            const auto part = next_span(first,total,batch,stride);
            prepare(0,part);
            consume(0,part);
            stats.live_ids_peak = std::max(stats.live_ids_peak,part.count);
            ++stats.batches;
            first += part.count;
        }
        return stats;
    }

    stats.slots = capacity;
    std::array<InputSpan,max_input_slots> spans{};
    std::mutex lock;
    std::condition_variable changed;
    size_t read = 0, written = 0, live = 0;
    bool stop = false, done = false;
    std::exception_ptr failure;
    auto produce = [&] {
        try {
            for (size_t pos=first; pos<total;) {
                std::unique_lock<std::mutex> guard(lock);
                if (written-read == capacity && !stop) {
                    ++stats.blocked;
#ifdef NX_PREFILL_TEST_FULL
                    NX_PREFILL_TEST_FULL(written, read); // under queue lock, just before blocking
#endif
                }
                changed.wait(guard,[&]{ return stop || written-read < capacity; });
                if (stop) return;
                const auto slot = written % capacity;
                guard.unlock();
                const auto part = next_span(pos,total,batch,stride);
                prepare(slot,part);
                guard.lock();
                if (stop) return;
                spans[slot] = part;
                ++written;
                live += part.count;
                stats.high_water = std::max(stats.high_water,written-read);
                stats.live_ids_peak = std::max(stats.live_ids_peak,live);
                pos += part.count;
                guard.unlock();
                changed.notify_one();
            }
        } catch (...) {
            std::lock_guard<std::mutex> guard(lock);
            failure = std::current_exception();
        }
        {
            std::lock_guard<std::mutex> guard(lock);
            done = true;
        }
        changed.notify_one();
    };
    std::thread producer(produce);
    try {
        for (;;) {
            std::unique_lock<std::mutex> guard(lock);
            changed.wait(guard,[&]{ return read != written || done; });
            if (failure) std::rethrow_exception(failure);
            if (read == written) break;
            const size_t slot = read % capacity;
            const InputSpan part = spans[slot];
            guard.unlock();
            consume(slot,part);
            guard.lock();
            live -= part.count;
            ++read;
            guard.unlock();
            changed.notify_one();
        }
    } catch (...) {
        {
            std::lock_guard<std::mutex> guard(lock);
            stop = true;
        }
        changed.notify_all();
        producer.join();
        throw;
    }
    producer.join();
    stats.batches = read;
    return stats;
}
} // namespace nx
