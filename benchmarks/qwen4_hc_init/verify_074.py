"""Bitwise HC-init A/B: one synthetic Q5_K table and exact Hero v0.7.4 CPU graph."""

import argparse
import hashlib
import json
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURE = HERE.parents[1] / "titan_native" / "tests" / "qwen4_hc" / "process.py"
HERO = "ca8ba5dcb3c320b23a0d600673d9ead735b5af7b"
BLOBS = {
    "nexus_llama/ggml": "b3229973caff32cc0d5a093643de7935cfc68316",
    "nexus_llama/src/models/qwen4exp.cpp": "29950e3ae7bd54c6a16f44547bfdf9ba15f8907b",
    "nexus_llama/src/llama-graph.cpp": "b40761a0db56547f4954f665e7914c0783300091",
}
ARCHIVES = ("libggml.a", "libggml-cpu.a", "libggml-base.a")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def exec_out(args, *, where=None, data=None, limit=90):
    p = subprocess.run(args, cwd=where, input=data, capture_output=True, timeout=limit, check=False)
    require(p.returncode == 0 and not p.stderr, (p.returncode, p.stdout[:256], p.stderr[-3000:]))
    return p.stdout


def reference(official, build, directory):
    git = ["/usr/bin/git", "-C", official]
    require(exec_out([*git, "rev-parse", "HEAD"]).decode().strip() == HERO, "reference HEAD must be exact v0.7.4")
    exec_out([*git, "diff", "--exit-code", HERO, "--", *BLOBS])
    for key, value in BLOBS.items():
        seen = exec_out([*git, "rev-parse", f"{HERO}:{key}"]).decode().strip()
        require(seen == value, f"reference source identity: {key}")
    cache = (build / "CMakeCache.txt").read_text(encoding="utf-8").splitlines()
    require(f"CMAKE_HOME_DIRECTORY:INTERNAL={official / 'nexus_llama'}" in cache, "not a build of this Hero checkout")
    for item in (
        "CMAKE_BUILD_TYPE:STRING=Release", "GGML_CPU:BOOL=ON",
        "GGML_CPU_ALL_VARIANTS:BOOL=OFF", "GGML_OPENMP:BOOL=OFF",
        "GGML_CUDA:BOOL=OFF", "GGML_BLAS:BOOL=OFF", "BUILD_SHARED_LIBS:BOOL=OFF",
    ):
        require(item in cache, f"required Hero build: {item}")
    libs = [build / "ggml" / "src" / a for a in ARCHIVES]
    ref = directory / "hc_init_074"
    exec_out([
        "/usr/bin/g++", "-std=c++23", "-O2", "-fno-fast-math", "-ffp-contract=off",
        "-I", official / "nexus_llama" / "ggml" / "include", HERE / "reference_074.cpp",
        "-Wl,--start-group", *libs, "-Wl,--end-group", "-pthread", "-ldl", "-lm", "-o", ref,
    ])
    return ref, {p.name: file_sha(p) for p in libs}, "GGML_NATIVE:BOOL=ON" in cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hero-root", "hero-build", "worker"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--worker-sha256", required=True)
    args = parser.parse_args()
    require(sys.byteorder == "little", "requires Linux x86-64 little endian")
    worker = args.worker.resolve(strict=True)
    require(file_sha(worker) == args.worker_sha256, "installed worker pin mismatch")
    old_root = args.hero_root.resolve(strict=True)
    old_build = args.hero_build.resolve(strict=True)
    fixture = runpy.run_path(str(FIXTURE))
    data, formula = fixture["table"]()
    document = fixture["document"](data)
    cases, windows = fixture["IDS"], fixture["WINDOWS"]
    counters = {str(w): 0 for w in windows}
    states = {}
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        ref, archive_sha, native = reference(old_root, old_build, path)
        ref_sha = file_sha(ref)
        model = path / "synthetic-hc.gguf"
        model.write_bytes(document)
        for t in cases:
            answer = exec_out([ref, str(fixture["ROWS"]), str(t)], data=data, limit=15)
            require(answer == formula[t], f"Hero CPU not equal to packed-table oracle, ID {t}")
            states[str(t)] = digest(answer)
            for w in windows:
                got = fixture["frame_bits"](worker, model, t, w)
                require(got == answer, f"Hero CPU != installed worker, ID {t} window {w}")
                counters[str(w)] += len(got) // 4
    require(len(set(states.values())) == len(cases), "the ID cases do not distinguish rows")
    require(file_sha(worker) == args.worker_sha256, "installed worker changed")
    print(json.dumps({
        "reference_commit": HERO, "reference_tree_and_blobs": BLOBS, "reference_harness_sha256": ref_sha,
        "reference_archives_sha256": archive_sha, "reference_ggml_native": native,
        "worker_sha256": args.worker_sha256, "graph": "CPU ggml GET_ROWS + reshape + REPEAT_4D, 1 thread",
        "synthetic_gguf_sha256": digest(document), "q5k_payload_sha256": digest(data), "ids": list(cases),
        "exact_f32_words_per_window": counters, "state_sha256_by_id": states,
        "scope": "one explicit token, initial HC only", "trained_weights": "NOT RUN", "hero_end_to_end_cli": "N/A",
        "timing_rss_vram_physical_io": "NOT RUN",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
