# ACSOE 0.1.0 — Adaptive Context Selection & Optimization Engine

Historical research prototype for local LLM context virtualization. C++23, CMake >= 3.21. This version is not a finished inference engine and does not demonstrate 97% quality retention.

## Goal and scope

Process a corpus sequentially, revisit original fragments when needed, and reduce the working state held at once. Two independent research tracks:

1. **Adaptive track:** text working memory, an archive of original data, sequential processing, window limits, repeated retrieval, and logging. It can communicate with a local llama-server over HTTP. Semantic notes may lose information; original fragments remain in the archive.
2. **Exact track (research):** compute a single dense attention head for a single query by reading all visible K/V rows sequentially. Mathematically this is ordinary softmax attention without discarding rows. The CPU reference was implemented and tested independently of a model. It is not a drop-in replacement for llama.cpp attention, a GPU optimization, or the algorithm of the similarly named vLLM system.

An optional native llama.cpp probe compares full and chunked prefill logits and checkpoint restoration. It was not built or run for this historical version: the llama.cpp sources and GGUF weights were unavailable, and external GitHub access was blocked in the test environment.

## Structure

```
include/acsoe/
  archive.hpp       # immutable fragments, archive, and simple ranking
  engine.hpp        # sequential processing controller
  model.hpp         # model adapter interface
  llama_http.hpp    # local HTTP adapter
  attention.hpp     # K/V reader and reference paged attention
src/
  archive.cpp
  engine.cpp
  llama_http.cpp
  attention.cpp
apps/
  demo.cpp          # deterministic demonstration, NOT a neural model
  cli.cpp           # local llama-server connection
  native_probe.cpp  # experimental llama.cpp C API probe, build unverified
examples/
  context_sample.txt
  PROTOCOL.md
tests/
  core.cpp
  attention.cpp
  mock.hpp
  http_contract.py
CMakeLists.txt
VERIFICATION.md
```

## 1. Build without dependencies

Run from the project root on Linux or Windows with CMake and a C++23 compiler installed:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Linux: `./build/acsoe_demo demo_store`.
Windows with Visual Studio (multi-config): `.\build\Release\acsoe_demo.exe demo_store`.

The demonstration uses a simulated model to test state transfer, repeated reads, and budget compliance. It does not measure real LLM quality. Use a new archive directory for repeated runs.

## 2. Build the local LLM adapter

Linux requires libcurl and json-c development packages, pkg-config, and Python for the HTTP test. For Debian/Ubuntu, for example: `sudo apt install build-essential cmake pkg-config libcurl4-openssl-dev libjson-c-dev python3`.

```sh
cmake -S . -B build-http -DACSOE_HTTP=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-http --config Release
ctest --test-dir build-http -C Release --output-on-failure
```

Windows (vcpkg and Visual Studio example, not verified in the historical environment): install the Visual Studio C++ compiler and CMake, then use an existing vcpkg installation:

```powershell
vcpkg install curl:x64-windows json-c:x64-windows
cmake -S . -B build-http -DACSOE_HTTP=ON -DCMAKE_TOOLCHAIN_FILE=C:/vcpkg/scripts/buildsystems/vcpkg.cmake -DVCPKG_TARGET_TRIPLET=x64-windows
cmake --build build-http --config Release
ctest --test-dir build-http -C Release --output-on-failure
```

Adjust the vcpkg path. Exported json-c CMake targets may differ across builds. The 0.1.0 Windows CLI was not tested with non-ASCII arguments; use ASCII paths and queries for the first run. The archive itself validates input file UTF-8.

## 3. Connect a GGUF model

A compatible llama-server from llama.cpp and a GGUF file are required. In a separate terminal, for example:

```sh
llama-server -m model.gguf -c 4096 -np 1 --host 127.0.0.1 --port 8080 --no-context-shift
```

CUDA/offload may be enabled using the options appropriate to your server build. Choose the context size and GPU layers according to available VRAM; this is not an automatic ACSOE 0.1.0 feature. Use a dedicated test server without unauthorized clients or API-key requirements (the adapter does not support keys). Do not expose the port externally.

Linux:

```sh
./build-http/acsoe_cli add store examples/context_sample.txt 1024
./build-http/acsoe_cli list store
./build-http/acsoe_cli read store 1 1
./build-http/acsoe_cli ask store 8080 4096 "What is the final total according to all records?" all 512 512
```

On Windows, replace `./build-http/acsoe_cli` with `.\build-http\Release\acsoe_cli.exe` for a multi-config build. Example paths are relative.

Syntax:
- `add ARCHIVE FILE CHUNK_BYTES` — split a UTF-8 source file into on-disk fragments without deleting bytes. Boundaries may split words or sentences, but not UTF-8 code points. Minimum 4 bytes, maximum 16 MiB. Start with 512–2048 bytes.
- `list ARCHIVE` — list identifiers and sizes.
- `read ARCHIVE DOC PART` — return exact source contents of one fragment.
- `ask ARCHIVE PORT CONTEXT QUESTION [all|selected] [NOTE_TOKENS] [ANSWER_TOKENS]` — run processing. CONTEXT must not exceed the actual size of one server context. Defaults: all, 512 tokens for notes, and 512 for the answer. Selected mode uses simple lexical ranking (8 original fragments by default); the model may request additional sources.

The adapter transfers exact tokens from `/tokenize` to `/completion`, checks the actual token count processed by the server, generation limit, and truncation flag. It uses raw completion without a model-specific instruct template. Models may require their own prompt format (planned for a later version). A real llama-server was not run in this historical environment. The API was checked against public documentation, but no upstream commit was pinned.

## 4. External processing track

1. Original fragments are written to `store/documents/<doc>/<part>.txt`, with the original filename in `source.name`. The `doc:part` identifier is stable during normal operation.
2. The query and metadata determine processing order: all fragments or a limited lexical selection. Ranking reads the full corpus from disk without loading the entire corpus into the LLM.
3. Each call receives the question, compact notes from the preceding call, and the current fragment. Budget: actual input tokens + reserved generation limit <= context_tokens. If a fragment does not fit, it is recursively split at UTF-8 boundaries. If even the minimum fragment cannot fit, processing stops with a diagnostic instead of silently truncating data.
4. Model output becomes the new notes. Each step is recorded in `store/runs/<run>/step-*.notes.txt` and `step-*.meta.txt`. A saved file establishes that an answer was recorded, not that it is true.
5. The model may emit a separate line `NEED: 1:2,3:4`. The controller accepts only identifiers in the current corpus, limits repeated loads, and removes duplicate requests. It cannot execute commands or arbitrary filesystem accesses on model instructions.
6. The answer receives additional original fragments that are lexically relevant and have already been visited, if they fit the budget. Final metadata, limits, coverage, and result are recorded. `all_chunks_reviewed` indicates that every original byte was transferred across one or more steps; it does not establish full comprehension, proven recall, or inclusion of all bytes in the final prompt.

`Config::max_calls` limits generation calls, not tokenizer calls. An error log is saved when the limit is exhausted. Automatic resumption from an old log is not implemented. The archive persists across new requests, but active notes from the previous request do not. For stable results, do not modify the source archive during processing; one archive owner and one writer process are supported.

## 5. Exact experimental track

For one query q, a K/V sequence, and a visible prefix of length N, ordinary attention is:

```
s_i = dot(q, k_i) / sqrt(key_dim)
out = sum(exp(s_i) * v_i) / sum(exp(s_i))
```

Incremental updates use stable normalization. Given the previous maximum `m` and new score `s`:

```
m_new = max(m, s)
a = exp(m - m_new)
b = exp(s - m_new)
l_new = a*l + b
z_new = a*z + b*v
out = z/l
```

The mathematical result does not depend on page boundaries; floating-point roundoff remains. Keys and queries must already contain the correct positional transformations. Only a single head, one query, ordinary scaled dot-product attention, and a visible causal prefix are supported. There is no multi-head/GQA support, arbitrary attention masks, RoPE, CUDA, K/V quantization, or integration with model tensors. `KvReader` abstracts the page source; `FileKvReader` reads K and V from two headerless native-endian float32 files with explicit `KvShape`. This format is neither stable nor compatible with llama.cpp KV files.

For `page_rows=P` and dimensions `d_k`, `d_v`, the two K/V buffers occupy `4*min(P,N)*(d_k+d_v)` bytes. At N=8193, P=64, d_k=16, d_v=8, this is 6144 bytes compared with 786528 bytes for all raw K/V rows held simultaneously. This excludes OS memory, file cache, other buffers, and model weights. All N rows are still read and processed: computation and full K/V storage requirements do not disappear. Disk paging may be slow. Numerical equivalence of the kernel is not equivalence of an entire neural network.

## 6. Optional native llama.cpp probe

A local llama.cpp source checkout with a compatible C API is required (the public `include/llama.h` was consulted; the probe was not built against it). For initial tests, use a small decoder-only Transformer GGUF model with standard causal attention on CPU. The probe is limited to 2048 tokens and the trained context. It creates an ordinary full context window and does not perform actual KV offload.

```sh
cmake -S . -B build-native -DACSOE_LLAMA_DIR=/path/to/llama.cpp -DCMAKE_BUILD_TYPE=Release
cmake --build build-native --config Release --target acsoe_native_probe
./build-native/acsoe_native_probe model.gguf examples/context_sample.txt 64 checkpoint.bin
```

On Windows, the executable may be in `build-native/Release/`. Use a new path for checkpoint.bin. The probe compares final-token logits for full prefill, sequential chunks, and checkpoint restoration in a new context followed by continuation. Preliminary criterion: identical argmax and maximum absolute deviation <=0.01; otherwise metrics and a nonzero exit code are emitted. This provisional threshold must be calibrated for the particular model and backend. The checkpoint uses llama.cpp's private state format: do not use untrusted files or transfer checkpoints between versions/configurations without compatibility checks.

## 7. Unverified or unimplemented capabilities

- Real local LLM quality, long answers, 97% quality retention, and 10x speedup were not measured.
- No integration of reference attention into every llama.cpp layer, automatic GPU/CPU/RAM/SSD management, or exact extension beyond the model architecture/trained context.
- No semantic index, global graph, long-term memory between tasks, universal prompt-injection protection, independent fact verification, encryption, user access control, checksums, or guaranteed crash consistency in this historical prototype.
- Text notes are potentially erroneous lossy representations. Limits on model calls and tokens do not bound every system expense; tokenization count, I/O, and time depend on corpus size. Archives and logs may contain sensitive plaintext. Use a trusted local directory.
- Windows, CUDA, real models, and the native C API were not tested in this historical environment. The Linux source build and mock HTTP server were verified, not a real LLM.

## 8. Next research milestone

Pin a llama.cpp revision and GGUF model; run native_probe on a short sequence. Compare full attention and exact paged K/V access for every layer of one selected model. Keep positions and K/V format fixed, compare logits and generation quality, and measure VRAM, RAM, I/O, and latency separately. Only then introduce page eviction and adaptive information removal with verifiable quality evaluation.

## External technical sources

- https://github.com/ggml-org/llama.cpp/blob/master/include/llama.h — decoding and state persistence interfaces.
- https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md — local `/tokenize` and `/completion` APIs and server options.

These are moving upstream references; pin a specific commit for reproducible integration.
