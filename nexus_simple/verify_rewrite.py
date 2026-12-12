"""Launch a private local llama-server; measure real (not cached) end-to-end rewrites."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import platform
import shutil
import socket
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from urllib.request import urlopen

from .engine_rewriting import RewritingEngine, RewritingEngineConfig

TARGET = "Qwen4-35B-A3B-Uncensored-i1-Q5_K_M.gguf"
BYTES = 40_877_348_704
SHA256 = "f1fc07294c87a4e72da469a3f390960d71e7425824d47249b3b1ac007c4e9319"
TESTS = [
    ("Please be advised that the meeting has been postponed until Friday.", "Friday"),
    ("We would like to inform you that the workshop is scheduled for Tuesday.", "Tuesday"),
    ("I am writing to let you know that the report is due on Monday.", "Monday"),
    ("This is a reminder that the office will be closed on Sunday.", "Sunday"),
    ("Please take note of the fact that our train arrives on Thursday.", "Thursday"),
]


def sha256(file):
    digest = hashlib.sha256()
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def processor():
    if platform.system() == "Windows":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            ) as cpu:
                return winreg.QueryValueEx(cpu, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    if platform.system() == "Linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as cpus:
                for line in cpus:
                    if line.startswith("model name"):
                        return line.partition(":")[2].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def gpu():
    """Device-wide MiB on the first display GPU, not just allocator usage."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        x = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    "0",
                    "--query-gpu=name,memory.total,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=4,
                stderr=subprocess.DEVNULL,
            )
            .strip()
            .rsplit(",", 2)
        )
        return {"name": x[0].strip(), "total_mib": int(x[1]), "free_mib": int(x[2])}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def ram():
    try:
        import psutil

        x = psutil.virtual_memory()
        return x.total >> 20, x.available >> 20
    except ImportError:
        return None, None


def budget(profile, device, requested=None):
    if profile == "cpu":
        return 0
    if not device:
        raise RuntimeError("nvidia-smi is required to establish free VRAM for this profile")
    # The 3 GiB experiment has a separate whole-device usage criterion.
    if profile == "3gb":
        in_use = device["total_mib"] - device["free_mib"]
        cap = min(2048, min(device["total_mib"], 3072) - in_use - 768)
    else:
        # Keep a 2 GiB reserve and a 1.5 GiB allowance for non-weight allocations.
        cap = min({"target": 12288, "reference": 6144}[profile], device["free_mib"] - 2048 - 1536)
    if requested is not None:
        cap = min(cap, requested)
    if cap < 512:
        raise RuntimeError("insufficient free VRAM after reserves; close other GPU workloads")
    return cap


class Samples:
    def __init__(self, measure_gpu):
        self.measure_gpu = measure_gpu
        self.min_free_gpu_mib = self.min_free_ram_mib = self.peak_used_gpu_mib = None
        self.errors = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._collect, daemon=True)

    def sample(self):
        _, available = ram()
        if available is not None:
            self.min_free_ram_mib = min(
                available, self.min_free_ram_mib if self.min_free_ram_mib is not None else available
            )
        else:
            self.errors += 1
        if self.measure_gpu:
            dev = gpu()
            if not dev:
                self.errors += 1
            else:
                free = dev["free_mib"]
                self.min_free_gpu_mib = min(
                    free, self.min_free_gpu_mib if self.min_free_gpu_mib is not None else free
                )
                self.peak_used_gpu_mib = max(dev["total_mib"] - free, self.peak_used_gpu_mib or 0)

    def _collect(self):
        while not self.stop.is_set():
            self.sample()
            self.stop.wait(0.5)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.sample()

    def data(self):
        return {k: v for k, v in vars(self).items() if k not in ("stop", "thread")}


@contextmanager
def server(args, mib, report):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    ctx = 512 if args.profile == "reference" else args.context
    flags = [
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--alias",
        "nexus-check",
        "--no-ui",
        "-np",
        "1",
        "-t",
        str(args.threads),
        "-c",
        str(ctx),
        "-b",
        "64",
        "-ub",
        "32",
        "--fit",
        "off",
        "--load-mode",
        "mmap",
        "--lazy-mode",
        "on",
        "--reasoning",
        "off",
        "-ngl",
        "all" if mib else "0",
        "--nexus-vram",
        str(mib),
    ]
    if mib:
        # The default verbosity can omit the layer placement records used by the GPU gate.
        flags.extend(["--log-verbosity", "4"])
    if args.profile == "reference":
        flags.append("--no-warmup")
    report["server_args_without_paths"] = flags
    log_file = args.output.with_suffix(".server.log")
    endpoint = f"http://127.0.0.1:{port}"
    t0 = time.perf_counter()
    with log_file.open("wb") as log:
        proc = subprocess.Popen(
            [str(args.server.resolve()), "-m", str(args.model.resolve()), *flags],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            while time.perf_counter() - t0 < args.startup_timeout:
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited ({proc.returncode}); see the local .server.log")
                try:
                    with urlopen(endpoint + "/health", timeout=1) as resp:
                        if json.load(resp).get("status") == "ok":
                            break
                except (OSError, ValueError):
                    pass
                time.sleep(0.2)
            else:
                raise TimeoutError("llama-server did not become ready")
            report["startup_s"] = time.perf_counter() - t0
            yield endpoint
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            # Preserve placement evidence without including local file locations.
            log.flush()
            with log_file.open(encoding="utf-8", errors="replace") as events:
                report["placement"] = [
                    s.strip()
                    for s in events
                    if "Nexus assigned" in s or "layers to GPU" in s or "Nexus is mapping" in s
                ][:30]


async def probe(args, endpoint, report):
    cfg = RewritingEngineConfig(
        model_endpoint=endpoint,
        model_name="nexus-check",
        ctx_tokens=512 if args.profile == "reference" else args.context,
        max_tokens=48,
        temperature=0,
        seed=42,
        enable_streaming=True,
        use_nexus_memory=False,
        cache_similar_rewrites=False,
        max_retries=0,
        timeout_s=180,
    )
    with RewritingEngine(cfg) as engine:
        samples = report["samples"] = []
        start = time.perf_counter()
        i = 0
        while i < args.runs or time.perf_counter() - start < args.seconds:
            text, required = TESTS[i % len(TESTS)]
            if i >= len(TESTS):
                # Prevent a one-hour run from repeatedly evaluating an identical prefix.
                text = f"Memo {i}: " + text
            pieces = []
            result = await engine.rewrite_result(text, "concise", on_token=pieces.append)
            out = result.output
            checks = {
                "changed": out.casefold() != text.casefold(),
                "preserves_day": required.casefold() in out.casefold(),
                "stream_matches": "".join(pieces).strip() == out,
            }
            samples.append({"input": text, "output": out, **asdict(result.metrics), "checks": checks})
            i += 1
        report["wall_s"] = time.perf_counter() - start
        report["summary"] = engine.get_metrics_summary()


def assess(report):
    records = report.get("samples", [])
    wall = report.get("wall_s", 0)
    observed = report.get("observed", {})
    complete = bool(records) and all(t["usage_reported"] and not t["cache_hit"] for t in records)
    tps = sum(t["tokens_out"] for t in records) / wall if complete and wall > 0 else None
    report["wall_output_tokens_s"] = tps
    report["checks"] = {
        "no_errors": "error" not in report and bool(records),
        "changed_and_preserves_day_and_stream": bool(records)
        and all(all(t["checks"].values()) for t in records),
        "metered_10_output_tokens_s": tps is not None and tps >= 10,
        "all_ttft_below_1s": bool(records)
        and all(t["ttft_ms"] is not None and 0 < t["ttft_ms"] < 1000 for t in records),
        "one_hour": wall >= 3600,
        "reserve_4gib_ram": (observed.get("min_free_ram_mib") or 0) >= 4096,
        "reserve_2gib_vram": (observed.get("min_free_gpu_mib") or 0) >= 2048,
        "complete_telemetry": observed.get("errors") == 0,
        "offload_observed": any(
            "Nexus assigned" in line and "assigned 0 MiB" not in line for line in report.get("placement", [])
        ),
        "verified_target_model": report.get("sha256") == SHA256,
        "target_profile": report["profile"] == "target",
        "target_cpu": "1700x" in report.get("processor", "").casefold(),
        "target_gpu_and_ram": "4060 Ti" in (report.get("gpu") or {}).get("name", "")
        and (report.get("gpu") or {}).get("total_mib", 0) >= 15000
        and (report.get("ram_total_mib") or 0) >= 30000,
    }
    peak = observed.get("peak_used_gpu_mib")
    report["separate_3gib_device_limit"] = None if peak is None else peak < 3072
    report["target_technical_checks_passed"] = all(report["checks"].values())
    common = (
        "no_errors",
        "changed_and_preserves_day_and_stream",
        "metered_10_output_tokens_s",
        "all_ttft_below_1s",
        "one_hour",
        "complete_telemetry",
    )
    report["small_profile_passed"] = (
        report["profile"] == "3gb"
        and report["separate_3gib_device_limit"] is True
        and all(report["checks"][k] for k in common)
    )
    report["quality_review_required"] = True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--profile", choices=["cpu", "3gb", "reference", "target"], default="target")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--seconds", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--vram-mib", type=int)
    parser.add_argument("--startup-timeout", type=int, default=600)
    parser.add_argument("--output", type=Path, default=Path("nexus-check.json"))
    parser.add_argument(
        "--require-target", action="store_true", help="exit 2 unless all technical target checks pass"
    )
    parser.add_argument("--require-3gb", action="store_true", help="exit 2 unless 3GB criteria pass")
    args = parser.parse_args(argv)
    if args.runs < 1 or args.seconds < 0 or args.threads < 1 or args.context < 256:
        parser.error("invalid workload or resource settings")
    if args.output.suffix.lower() != ".json":
        parser.error("--output must be a JSON report")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    report = {
        "profile": args.profile,
        "model": args.model.name,
        "platform": platform.system(),
        "processor": processor(),
        "ram_total_mib": ram()[0],
        "gpu": gpu(),
    }
    observed = Samples(args.profile != "cpu")
    try:
        if not args.server.is_file():
            raise ValueError("server executable not found")
        report["bytes"] = args.model.stat().st_size
        if args.profile in ("reference", "target") and report["bytes"] != BYTES:
            raise ValueError(f"expected {TARGET} ({BYTES} bytes)")
        report["sha256"] = sha256(args.model)
        if args.profile in ("reference", "target") and report["sha256"] != SHA256:
            raise ValueError("checkpoint SHA-256 differs from target")
        mib = report["weight_budget_mib"] = budget(args.profile, report["gpu"], args.vram_mib)
        with observed, server(args, mib, report) as endpoint:
            asyncio.run(probe(args, endpoint, report))
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - write the failed report before exit
        report["error"] = f"{type(exc).__name__}: {exc}"
    report["observed"] = observed.data()
    assess(report)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                k: report.get(k)
                for k in (
                    "error",
                    "wall_output_tokens_s",
                    "checks",
                    "separate_3gib_device_limit",
                    "target_technical_checks_passed",
                )
            },
            indent=2,
        )
    )
    if "error" in report:
        return 1
    if args.require_3gb and not report["small_profile_passed"]:
        return 2
    if args.require_target and not report["target_technical_checks_passed"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
