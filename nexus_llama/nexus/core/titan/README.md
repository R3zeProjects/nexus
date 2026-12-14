# Titan CPU: an opt-in second native worker

Build the original `nexus-engine` and the separate `nexus-engine-titan` in one tree.
There is no automatic switch. Existing commands without an explicit worker still select
`nexus-engine`. This is a local CPU integration, **not** release acceptance for large
models, Windows, other instruction sets, accelerators, or stored application data.

## Reproduce from a checkout

Use a fresh build directory. Required profile: Linux x86-64, SSE4.2, GCC/G++ >= 13
with C++23, CMake >= 3.20, single-config Release, static in-tree CPU backend with
OpenMP. The tested toolchain was GCC 14.2, CMake 3.31.6, GNU Make and Python 3.12.
The CLI and tests need the normal Nexus Python dependencies and pytest. No source
rewriter, external build include, model download or extra inference package is used.

```sh
# From the repository root. Start without inherited CMake or extra ISA flags.
b="$(mktemp -d)"
python3 start.py build --build-dir "$b" --isa sse42 --titan-cpu --jobs 4
export TITAN_CPU_BUILD="$b"
python3 -m pytest -q tests/test_titan_cpu.py
for worker in nexus-engine nexus-engine-titan nexus-engine; do
    TITAN_SESSION_ENGINE="$b/bin/$worker" python3 -m pytest -q tests/test_titan_session.py
done
```

The build includes the original CTest suite, 338 domain groups and a CPU device
probe. The first pytest suite checks build/selection errors, the static link, a tiny
generated GGUF and effective selection: `doctor`, `ask` and `verify` across four
Flow modes with a single process per verification. The second runs the same client
against each selection, including a consumer error, no silent replay, an explicit
successful next request, chat, injected providers and a borrowed rewrite session.
Missing environment variables skip the corresponding live tests; this is **not**
a passing integration check. For a short repeat use
`tests/test_titan_session.py::test_tiny_failure_and_next`. The two executable
paths must be distinct. Do not compare PID, RSS and latency as constants.

For an existing, trusted local GGUF, explicitly pass the second executable:

```sh
python3 start.py doctor --build-dir "$b" --worker "$b/bin/nexus-engine-titan" --model "$model"
python3 start.py ask --build-dir "$b" --worker "$b/bin/nexus-engine-titan" --model "$model" --raw --prompt "Hello" --max-tokens 8
# If using the installed CLI instead:
nexus native --engine "$b/bin/nexus-engine-titan" --model "$model" --max-tokens 8 "Hello"
```

In Python pass that absolute binary path to `NativeConfig.for_model` before
creating `NexusSession`. To switch back, close the session and open a **new**
one with `$b/bin/nexus-engine`. There is no live hot-swap, session-state conversion
or replay after failure. Missing explicit paths are errors. A subsequent default
`start.py build` disables the new target but does not erase old build outputs.
Use a fresh directory to prevent manually selecting a stale binary.

## Source boundaries

* `include/nexus_next` and `src`: typed, independently tested domain modules.
  `modules.cmake` describes their dependencies; tests are not linked to the worker.
* `host`: driver, JSONL protocol and profile entry points.
  `bridge`: compile-time bindings for the selected provider family. The public
  worker protocol is unchanged, and there is no public plugin ABI.
* Only four translation units get the private `NEXUS_TITAN_CPU_HOST` definition:
  layer planning in `llama-model.cpp`, text packing in `llama-batch.cpp`,
  CPU KV page ownership in `ggml-backend.cpp`, and the tagged top-1 operation
  in `ggml-cpu/ops.cpp`. A separate object is linked before the static archives
  in the Titan executable. The ordinary libraries and the original driver are
  still built without the definition. The link-map test guards this assumption.
* The existing llama/ggml reader, vocabulary, graph and matrix kernels, shared
  implementation outside the guarded blocks, and remaining C helpers are still
  dependencies. No GPU execution, new kernel throughput or quality improvement
  is inferred from this profile. Ordinary GPU/ISA builds continue via the
  original target without the opt-in flag.
