# Strict weight-only tiles and the Vulkan admission probe

The current rectangle and coefficient schedule is documented in
[FACTORS.md](FACTORS.md). The CPU section below describes its predecessor.

**Release scope.** --keep-weights is still CPU-only, including on a Vulkan
build. Model weights stay in the original GGUF. No new quantization of
weights, input activations or attention K/V. No whole-model repack or new
persistent tensor copy. See WEIGHT_ONLY.md for accepted types and bounds,
QWEN4_TEXT.md for the model-specific chat contract.

## CPU path

In ggml/src/ggml-cpu/nexus-weight-only.h, paired low/high nibbles (or
adjacent groups in Q6_K) now have compile-time accumulator destinations.
This avoids data-dependent indexing of vector registers and keeps the
ggml F32 reduction tree within the current ISA. check-object.py is a
static objdump comparison of nx_weight_product for one compiler, not a
claim that all stack traffic disappeared. The test target
test-nexus-weight-only independently validates encoded dense/routed
matrices, -1 masks, invalid IDs, scales and recovery with GGML to_float
and ggml_vec_dot_f32.

For a multi-column prompt, one decoded row goes into the existing bounded
F32 scratch. The tiled inner loop reuses its weight vector across activation
columns. Final partial groups retain F32 dot; eligible single-column
decode streams the original weights directly. Use status.weight_usage
to check observed paths and status.observed_cache for actual attention
cache dtypes. A separate --profile-cpu run provides prefill and decode
spans in status.cpu_profile: dense elapsed across workers, not summed
worker time. The span can include waiting inside the operation, not the
following end-of-node barrier. Do not equate logical weight bytes to DRAM
reads or extrapolate a dense trace to expert-routed models.

## Why GPU admission remains closed

The pinned ggml-vulkan.cpp has independent dense and routed dispatch
decisions for matrix and vector inputs. See ggml_vk_src1_prec_allows_q8,
can_quantize_y, prefer_f16_b, and each call of ggml_vk_quantize_q8_1.
Device selection and a request for FP32 accumulation alone do not ensure
that B stays F32. There is not yet a full-network F32-only backend covering
the supported dense, routed and hybrid operators.

NEXUS_Q5_VK_PROBE=ON adds an opt-in standalone experiment, NOT an
alternative worker. Build target nexus-q5-probe-assets (Vulkan SDK,
glslc) and use only the two matching SPIR-V files built from q5-f32.comp:

    nexus-q5-vk-probe model.gguf nexus-q5-f32.spv 0
    nexus-q5-vk-probe model.gguf nexus-q5-wide.spv 0 --wide

The last integer is the Vulkan physical-device ordinal. The probe opens
the file read-only, chooses the first eligible Q5_K matrix, gathers 96
distinct rows out of its first 256, and uses three deterministic
synthetic F32 columns. It controls device, compute queue, coherent
host-visible buffer type, binding, submission, barriers, fence and
lifetime. No inference, speed estimates or model-wide memory claims.
A non-coherent-only device is not supported. The CPU reduction control is
a fixed tree of 64 lanes plus an independent local GGML F32 dot. The two
CPU controls can differ on other ISAs (e.g. AVX2); inspect
ggml_vs_fixed_fma_mismatch before assigning any fault to the device.
Exit 0 = expanded elements and dots match both CPU controls, 2 = arithmetic
mismatch with JSON evidence, 1 = setup, capability or input error.

The native variant requests GLSL fma. A separate CPU split multiply/add
control helps identify an unfused result. The wide variant requires
shaderFloat64, widens only the intermediate multiply and add, rounds back
to the F32 accumulator each step, and uses F32 inputs, reduction and
outputs. It is a diagnostic: double rounding may exist outside the test
set and performance is unknown. A passing result for selected rows is
not proof for a whole model or another driver. The extra output containing
all expanded weights is only for this check, not an inference buffer.


## Bounded Q5 window

For one fixed set of input rows, compare like for like:

    nexus-q5-vk-probe model.gguf nexus-q5-wide.spv 0 --wide --compact --tile-rows 96
    nexus-q5-vk-probe model.gguf nexus-q5-wide.spv 0 --wide --compact --tile-rows 8
    nexus-q5-vk-probe model.gguf nexus-q5-f32.spv 0 --tile-rows 96 --budget-bytes 262144
    python check-q5-window.py path/to/nexus-q5-vk-probe model.gguf --device 0

Readback is on by default. --compact specializes it away; the program
rejects stale pre-window shader builds in this mode. Only use the matching
shader pair trusted from your build. A null expanded_bit_mismatch means no
expanded elements were returned; all dots and input bytes are still checked.
The supplied Python comparison also tests 7-row tails, both readback modes,
automatic budget fit, impossible budgets and exact output hashes. Its
successful execution verifies the *window*, not arithmetic parity: inspect
each run's exit and mismatch counters. The wide control requires shaderFloat64.

--rows N (1..1048576) switches from scattered selection to N contiguous
rows, choosing the first eligible tensor with enough rows. --tile-rows N
(1..65535, default 96) caps a dispatch. Three F32 activations stay resident;
only Q5_K rows change. The same coherent storage is recycled after each
fence. --require-local requires a device-local heap as well as a coherent
host mapping. This does not imply discrete VRAM. --budget-bytes is a
positive limit on this one VkDeviceMemory allocation, not all driver
memory. The row planner bounds the descriptor and then checks padded
VkMemoryRequirements before allocation. No payload is truncated to fit.

heap_live_bytes, heap_peak_bytes and heap_released_live_bytes are exact
charges for this allocation. VK_EXT_memory_budget values, when available,
are estimates from the driver, **not** per-buffer physical VRAM or WDDM
residency. CPU Vulkan is not a GPU benchmark. first_tile_ms includes model
metadata, Vulkan setup and the first fence, not token generation; smaller
tiles typically trade memory for submissions. The output hash is FNV-1a
over little-endian F32 result words in row-major logical order, a quick
cross-run check in addition to the per-dot bit tests.

For the native shader compiled by glslc -O --target-env=vulkan1.1,
inspect glslc -S with the same options: GLSL.std.450 Fma is distinct from
OpFmaKHR. NoContraction on expansion and pairwise reduction does not make
the former a correctly rounded FMA. The 64-lane tree combines halves with
strides 32, 16, 8, 4, 2, 1. Device float-controls capabilities in the JSON
are not SPIR-V execution modes. This build requests no specific flush or
rounding mode and does not request VK_KHR_shader_fma.

- [Khronos, FMA rounding guarantees](https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_shader_fma.html)
- [SPIR-V environment and floating-point rules](https://docs.vulkan.org/spec/latest/appendices/spirvenv.html)
- [Khronos, memory budget estimates](https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceMemoryBudgetPropertiesEXT.html)

## Production ggml-vulkan transfer staging (not strict GPU admission)

For a **nonzero** --vk-local-mib or --vk-host-mib the staging fallbacks of
ggml-vulkan's blocking tensor set/get and async set/get APIs now slice
unpinned transfers. The blocking path includes the mapped-file upload
used by the loader when the target buffer is not itself mapped.
A contiguous range is divided into chunks, pitched copies into groups of
complete rows or, for a very wide row, strips. The small-copy path waits
for completion before reuse. Host and device padding are left untouched.
The scratch target is 1/8 of the smaller nonzero budget rounded down to
4 KiB, clamped to 4 KiB..8 MiB. This heuristic does not reserve memory or
weaken the hard per-heap checks: driver padding and the existing live
allocations still count. A failed allocation is not retried as another
precision or silently admitted on the same heap. With no policy or both
limits zero the original transfer sizes apply. Direct mappings and pinned
copies are not split. The async fallback retains bounded backend scratch;
a newly grown blocking scratch buffer is released after the final fence of
a split transfer, rather than held for the rest of the logical device's life.
Larger copies trade fewer live bytes for more submissions and possible
reallocation. The separate batched-region and cross-device APIs are not
covered. This does **not** shrink the resident tensor itself.

With NEXUS_BUILD_TESTS=ON, GGML_VULKAN=ON and GGML_BACKEND_DL=OFF,
explicitly build the optional nexus-vk-staging-check target. Run each
case in a fresh process, selecting an index from ggml's Vulkan list:

    nexus-vk-staging-check 0 observe
    nexus-vk-staging-check 0 64
    nexus-vk-staging-check 0 32
    nexus-vk-staging-check 0 observe sync
    nexus-vk-staging-check 0 64 sync
    nexus-vk-staging-check 0 32 sync

The finite cases set both heap limits (MiB). The checker uses 24 MiB +
32 KiB of payload, verifies bytes in both directions, including distinct
strides, offsets, wide rows, short tails and canary gaps. A finite-limit
case returns 2 with JSON evidence if live charges after tensor/backend
release exceed the device's initial charges, even if the transfer was
bit-exact. The device may retain scratch for the unbounded sync case.
Use the same driver/device, queue and cap when comparing to a pre-patch
build. On a discrete GPU the staging and payload may use different heaps;
compare each separately, never add independent peaks as if simultaneous.
The command neither loads a GGUF nor measures TTFT, inference speed, GPU
physical residency or WDDM. --keep-weights remains CPU-only.
