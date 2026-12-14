# Titan CPU: an opt-in static C provider

This directory builds a second implementation of the **existing** Nexus C API.
It does not replace the default archive or change the six public headers.
The supported profile is Linux x86-64 LP64, GNU C11, CMake 3.20+ and a static CPU build.
The standalone C client does not require C++, Python, model weights or a GPU.

## Build and switch the same C client

Run from the repository root in a fresh build directory:

```sh
set -eu
src=nexus_llama/nexus
out=build-nexus-c
cmake -S "$src" -B "$out" -DCMAKE_BUILD_TYPE=Release -DNEXUS_TITAN_C=ON
cmake --build "$out" --parallel 4
ctest --test-dir "$out" --output-on-failure --no-tests=error
cc -std=c11 -O2 -Wall -Wextra -Wpedantic -Werror -fno-fast-math \
   -I"$src/include" -c "$src/titan/tests/consumer.c" -o "$out/client.o"
cc "$out/client.o" "$out/libnexus.a" -lm -o "$out/stock"
cc "$out/client.o" "$out/titan/libnexus-titan.a" -lm -o "$out/alternate"
"$out/stock" > "$out/stock.txt"
"$out/alternate" > "$out/alternate.txt"
"$out/stock" > "$out/rollback.txt"
cmp "$out/stock.txt" "$out/alternate.txt"
cmp "$out/stock.txt" "$out/rollback.txt"
cat "$out/alternate.txt"
```

The expected result is
`C ABI decisions=12288 callbacks=4654 suffixes=257 cache_modes=4 ledger=4d5e6fab195a76ab`.
CTest also checks the fixed Linux ABI layout and export list, failed allocations,
thread-local ownership, boundary conditions and the unchanged stock test cases.
The two binaries use the **same caller object**. For an existing application, relink
that object against **one** provider and start a fresh process. To roll back, use the
original binary or relink with `libnexus.a`. Do not pass live pointers between binaries.

## With the model loader

The [opt-in worker build](../core/titan/README.md) also builds both C archives:

```sh
python3 start.py build --build-dir build-titan --isa sse42 --titan-cpu
ctest --test-dir build-titan -V -R '^titan-c-load-paths$' --no-tests=error
```

This full build additionally needs Python 3.10+, GCC 13+ with C++23, SSE4.2 and
OpenMP. The callback test runs actual CPU loads of a small generated GGUF:
stock control and loader, Titan control and stock loader, Titan control and
Titan loader, then stock again. It checks which archive members were extracted,
the block and output sizes, and the actual CPU route. The logical GPU/RAM/NVMe
placement decisions **do not** allocate GPU memory or perform NVMe I/O.

For a C++ loader client that uses the C control API, put the caller object first,
then the selected C archive (`build-titan/nexus/titan/libnexus-titan.a` or
`build-titan/nexus/libnexus.a`), then the static llama and ggml dependencies.
See [the three test links](tests/placement.cmake). The original llama archive
already embeds stock objects; order matters. Do not use multiple-definition
overrides. Choosing the Titan worker alone does not redirect an application's
C calls: that worker has its own typed CPU planner.

## Contract and limits

* 30 existing C symbols remain linkable. 25 implement placement, budgeting,
  context ownership, callbacks and a CPU device profile here. The other
  five `nexus_kv_cache_*` entries provide a standalone two-plane cache.
  Four `nexus_inference_*` declarations in `nexus-api.h` were not exported
  by the original library and are not implemented by this target.
* Budget names ending in `_gb` mean GiB. Integer charges are authoritative.
  Invalid or unrepresentable creation parameters and allocation failures
  return null. An unfunded assignment or move returns -1 without charging
  a partial request or notifying observers.
* Context and manager pointers have a single owner. A layer pointer and
  callback data are borrowed. Keep the owner alive through each call and
  synchronize access to shared state externally. Callbacks run synchronously
  after commit; do not mutate or free the manager inside a callback.
  For thread-local integration, call `nexus_integration_free` on the owner
  thread before exit. A successful reinitialization invalidates prior
  callback data; a failed replacement leaves it intact.
* Not a shared-library ABI guarantee, a Windows or GPU build, a speed claim,
  or a replacement for the model's internal KV implementation.

## Standalone key/value cache

The alternate archive supplies its own C11 cache, not the stock KV object.
CTest checks both archive members and the link maps of the same caller.
The [surface test](tests/cache-surface.c) exercises all five functions.
The [rounding oracle](tests/cache-oracle.c) checks BF16 nearest-even,
scaled FP8 E4M3FN and INT8 midpoints, exact FP32 copies and batch prefixes.
Run `ctest --test-dir build-nexus-c -R '^titan-cache-' --no-tests=error`
after the standalone build above. Eight cache tests must run.

* Each owner holds a fixed capacity, separate K and V arrays and optional
  per-batch scales. Inputs and outputs are dense in batch, sequence, head,
  component order. A successful write replaces the entire valid rectangle.
  A shorter read selects a prefix **of each batch**. It cannot reach a
  suffix left by a previous, larger write.
* Supply correctly sized, non-overlapping buffers. Treat the public fields
  as read-only. Serialize use of a shared owner and free it once.
  Invalid dimensions, a nonfinite input or an unfilled prefix return -1
  without altering the last committed data or any output. Creation returns
  null for an unsupported mode, a size overflow or allocation failure.
* Reported byte counts describe both payloads and scales at capacity,
  excluding allocator overhead and the control structure. Tiny scaled
  payloads can exceed the original size. The supported numerical profile
  uses IEEE binary32/64, nearest rounding and gradual underflow.
* This C API does not change llama's internal KV state, accelerator kernels,
  disk-backed KV or worker selection. To roll back, relink with `libnexus.a`
  and start with a fresh owner.
