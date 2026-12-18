# ACSOE 0.2.0

C++23 experimental virtual-context library and standalone CPU reference inference backend. Unlike the external text adapter, NativeSession retains the actual per-layer K/V history on disk and performs causal attention over every page, without dropping old tokens. The native backend supports a restricted dense Llama GGUF v3 architecture and F32, F16, BF16, Q4_0, Q8_0, Q4_K and Q6_K tensor layouts. Weights are streamed from the model file. RAM page-cache size and context length are configurable. Checkpoints retain all committed K/V rows and last logits; integrity checks detect accidental corruption, not malicious tampering.

## Build and tests

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Python 3 and NumPy enable the independent native-transformer reference test. The optional `-DACSOE_HTTP=ON` requires libcurl and json-c and enables the HTTP adapter tests. For a multi-config Windows build, executables are normally in `build/Release/`. Windows has not been tested here.

## Native usage

```sh
acsoe_native --help
acsoe_native --model model.gguf --work session1 --tokens prompt_ids.txt --page 64 --cache 8 --chunk 128 --checkpoint checkpoint1 --generate 16
acsoe_native --model model.gguf --work session2 --restore checkpoint1 --tokens next_ids.txt --page 32 --cache 4 --generate 16
```

Provide a compatible GGUF model and whitespace-separated token IDs produced by its own tokenizer. A restricted SentencePiece BPE text mode is available via `--text`, but use externally generated token IDs for exact tokenization. Work and checkpoint directories must be new; their parent directories must exist. `--max-context` defaults to the trained context length. `--allow-extended` explicitly permits unscaled RoPE extrapolation beyond that limit; it does not guarantee language-model quality. Checkpoints save after the requested generation. Output metrics report application-level KV file I/O and page buffers, not measured physical SSD traffic or total process memory.

## Verification and limitations

See `VERIFICATION_0_2_0.log` for the latest Linux build's 5/5 passing CTest groups. Native inference has been compared with an independent NumPy dense transformer on synthetic GGUF weights, including 241-token sequences, page sizes 1/7/64/256, checkpoint restore, and distant-token influence. Maximum reported error for the long sequence is 1.1920928955078125e-6 in logits. This is not a benchmark of language quality on trained models.

This is an experimental CPU reference release, not production-ready or a finished GPU implementation. No CUDA backend or native llama.cpp attention patch is included. Real trained-model compatibility, Windows, throughput, full-memory measurements, automatic VRAM/RAM/SSD tiering, adaptive lossy KV compression and quality beyond the trained context remain unverified or unimplemented. Attention still scans the complete history, so cumulative computation grows quadratically with sequence length; small RAM buffers do not reduce total KV storage. The optional llama.cpp probe is not a full integration. Historical v0.1.0 documents are retained separately.
