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
the file read-only, chooses the first eligible Q5_K matrix, reads 256
stored rows, selects 96 distinct rows, and uses three deterministic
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
