# Verification report — ACSOE 0.1.0

Environment: Linux, GCC 14.2.0, CMake 3.31.6, libcurl 8.10.1, json-c 0.18, Python 3.13.5. Release build with ACSOE_HTTP=ON. Debug ASan+UBSan build of the dependency-free core. No actual model or GPU benchmark was available.

## Executed tests

| Test | Result |
|---|---|
| UTF-8 archive exact roundtrip, invalid/truncated UTF-8 rejection and staging rollback | PASS |
| Sequential context transfer, bounded explicit retrieval, budget and journal | PASS (deterministic mock) |
| Adaptive subdivision, limit flags, generation call limit | PASS (deterministic mock) |
| Selected mode reports partial coverage, invalid configuration rejected | PASS |
| 15 numerical comparisons of full and paged attention, 8193 rows maximum | PASS |
| Extreme logits, causal prefix, nonfinite query and damaged K/V file | PASS |
| HTTP token/response contract and transfer through actual loopback socket | PASS (mock server) |
| AddressSanitizer + UndefinedBehaviorSanitizer for core and attention | PASS (2 CTest targets) |

Release: 3/3 CTest targets passed. Native llama.cpp probe: not compiled or run. CUDA, Windows, live inference: not tested.

## Measured output

```
PASS 15 dense vs paged comparisons, max_abs_error=4.44089e-15
PASS extreme logits, causal prefix, invalid input, damaged file
DETERMINISTIC MOCK, not a neural model
ALPHA=17; BETA=23; total=40
coverage=13/13; bytes=3218; peak budget=997/1024; calls=15; revisits=1
```

The mock maps each UTF-8 byte to a synthetic token and deterministically copies the two sample facts. This checks orchestration only. The peak budget is input length plus the reserved output budget, not the measured native model memory or its real tokenizer throughput.

The paged attention test uses separate full-attention reference code with stable softmax, random float32 K/V and query (seed 42), double arithmetic for accumulation, 1/127/8193 visible rows and 1/7/64/1024/8193 page sizes. The tolerance is 1e-10. The result says nothing about multi-layer transformer inference, real model quality or latency.

## Commands used

```
cmake -S . -B /tmp/acsoe-build -DACSOE_HTTP=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/acsoe-build -j4
ctest --test-dir /tmp/acsoe-build -V
cmake -S . -B /tmp/acsoe-sanitize -DACSOE_HTTP=OFF -DCMAKE_BUILD_TYPE=Debug '-DCMAKE_CXX_FLAGS=-fsanitize=address,undefined -fno-omit-frame-pointer' '-DCMAKE_EXE_LINKER_FLAGS=-fsanitize=address,undefined'
cmake --build /tmp/acsoe-sanitize -j4
ctest --test-dir /tmp/acsoe-sanitize --output-on-failure
```
