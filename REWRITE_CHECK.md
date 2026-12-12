# Rewriting: real measurements and reproducible acceptance

Use the matching Nexus fork of llama-server, not llama-cli. Install psutil for host
telemetry. From the installed package, run:

    python -m nexus_simple.verify_rewrite --server PATH_TO_SERVER --model PATH_TO_GGUF --profile target --output quick.json
    python -m nexus_simple.verify_rewrite --server PATH_TO_SERVER --model PATH_TO_GGUF --profile target --seconds 3600 --require-target --output long.json

The target checkpoint is Abiray/Qwen4-35B-A3B-Uncensored-abliterated-i1-GGUF,
Qwen4-35B-A3B-Uncensored-i1-Q5_K_M.gguf, revision f9ebb3e9b658c49927a4b7b45891cf0bc307ef2c,
40,877,348,704 bytes. The target and reference profiles verify the full SHA-256
(f1fc07294c87a4e72da469a3f390960d71e7425824d47249b3b1ac007c4e9319)
before launching a private loopback server. Hashing reads the file and can warm
the OS cache: startup time is not a cold-disk measurement.

- target: RTX 4060 Ti 16 GiB, Ryzen 7 1700X, 32 GiB host, single GPU #0.
  Defaults: 8 threads, one request at a time, context 2048. The layer budget is
  min(12288 MiB, free VRAM - 3584 MiB), optionally reduced via --vram-mib.
  This is a weight budget, not a hard cap on all allocations.
- reference: limit to 6144 MiB, 512 context, no warmup. This mirrors selected
  old settings with the NEW planner. It does not reproduce an older binary.
- 3gb: separate original whole-GPU criterion (<3072 MiB used); choose a GGUF
  suitable for those resources. Use --seconds 3600 --require-3gb. No implication
  that the 40.9 GB target fits on a 3 GB machine.
- cpu: arbitrary local GGUF, no GPU placement, for integration tests only.

Exit 1 denotes runtime failure; 2 means a requested strict gate was not met.
Without a strict flag, exit 0 only means the probe completed. Responses are
uncached in Python; server-side prefix reuse remains enabled. Throughput divides
reported completion tokens by total wall time including prompt processing and
transport. Startup is separate. TTFT measures first visible streamed text, not
the first HTTP packet. Device-wide nvidia-smi and available RAM are sampled at
~0.5 s plus probe time; brief peaks may be missed. Do not equate allocator
figures, planned weights and device-wide occupancy.

The target gate checks identity, placement, absence of errors, full usage records,
>=10 output tokens/s, every measured TTFT <1s, one hour of sustained requests,
and observed minima of 2 GiB free GPU and 4 GiB available host. Text checks
cover changed wording, preservation of a weekday and stream consistency only.
Review meaning, names and quality manually; no fabricated quality scores.
The gate cannot verify the storage technology. Keep the model on the local SSD.

Run generate_final_report.py quick.json long.json to recompute checks. The old
preset analyzer and guessed max-token results are intentionally superseded.
Qwen4ManagerCLI now uses a resident server endpoint; no hardcoded machine paths.
run_benchmarks.py and benchmark_qwen4_llama.py forward to the same probe.
RewritingEngine still returns a string via await engine.rewrite(text, style).
Use rewrite_result for per-request metrics. Use a context manager, or close()
after all jobs return. A cancelled request will not populate the cache; a blocking
HTTP operation may run until server completion or timeout in its worker.
