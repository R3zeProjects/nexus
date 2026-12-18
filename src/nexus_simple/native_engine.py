"""A local resident nexus-engine session for text, memory and image workflows.

The worker never binds a network port. A failed request is never replayed
automatically. If a worker exited, a later request starts a clean one.
"""

from __future__ import annotations

import codecs
import json
import os
import queue
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path

from .native_mailbox import Mailbox


def _check_flow(value, weight_only):
    if not ((type(value) is str and value == "auto") or (type(value) is int and 0 <= value <= 4)):
        raise ValueError("prefill_ring must be 'auto' or an integer from 0 to 4")
    if value and weight_only == "off":
        raise ValueError("prefill ring needs strict CPU weight-only mode")


def __getattr__(name):
    # Backward import alias; only the chat adapter actually needs this type.
    if name == "LocalLLMReply":
        from .runtimes.local_llm import LocalLLMReply

        return LocalLLMReply
    raise AttributeError(name)


class EngineError(RuntimeError):
    def __init__(self, reason, *, stage="request", exit_code=None):
        super().__init__(reason)
        self.stage = stage
        self.reason = reason
        self.exit_code = exit_code


def strict_cpu_plan(config):
    """Allow the native scalar fallback, never backend-default activation rounding."""
    plan = config.diagnose()
    if not (
        plan.get("backend") == "CPU"
        and plan.get("weight_only") in ("fused", "reference")
        and plan.get("activation_policy") == "f32_weight_dot"
        and plan.get("k_cache") == plan.get("v_cache") == "f32"
        and plan.get("repack") is False
    ):
        raise EngineError("unexpected_precision_or_device", stage="diagnosis")
    return plan


def check_strict_ready(ready, config, plan):
    """Confirm the worker actually accepted the diagnosed precision and requested windows."""
    if not (
        ready.get("flow_protocol") == 2
        and ready.get("weight_only") in ("fused", "reference")
        and ready["weight_only"] == plan["weight_only"]
        and ready.get("repack") is False
        and ready.get("backend") == "CPU"
        and ready.get("requested_k_cache") == ready.get("requested_v_cache") == "f32"
    ):
        raise EngineError("wrong_worker_or_precision", stage="startup")
    for option in ("expert_window_mib", "dense_window_mib"):
        if ready.get(option, 0) != getattr(config, option):
            raise EngineError(f"wrong_{option}", stage="startup")


@dataclass(frozen=True)
class NativeConfig:
    executable: Path
    model: Path
    context: int = 2048
    threads: int = 4
    threads_batch: int = 4
    batch: int = 64
    ubatch: int = 32
    gpu_mib: int = 0
    gpu_layers: int | None = None
    device: str | None = None
    vk_local_mib: int = 0
    vk_host_mib: int = 0
    vk_memory: str = "auto"
    vk_queue: str = "auto"
    vk_nodes: int = 0
    sync_chunk: bool = False
    ram_reserve_mib: int = 0
    gpu_reserve_mib: int = 2048
    scratch_mib: int = 1024
    working_mib: int = 0
    answers_mib: int = 8
    snapshots_mib: int = 0
    slots: int = 3
    stride: int = 128
    split_experts: bool = False
    moe_cache_mib: int = 0
    cpu_share_percent: int = 0
    k_cache: str = "f16"
    v_cache: str = "f16"
    repack: bool = True
    reuse: bool = True
    startup_timeout: float = 600
    request_timeout: float = 180
    telemetry: bool = True
    snapshot_codec: str = "raw"
    checkpoint_decode: bool = False
    graph_top1: bool = False
    verify_window: int = 0
    draft_min: int = 4
    vk_tile_head: bool = False
    variant: str = "manual"
    persistent_pool: bool = False
    auto_threads: bool = False
    weight_only: str = "off"
    float_only: bool = False
    fp_lane: str = "auto"
    profile_cpu: bool = False
    cpu_stripes: str = "auto"
    prefill_policy: str = "auto"
    kv_pages: str = "auto"
    map_policy: str = "auto"
    expert_window_mib: int = 0
    prefill_ring: int | str = 0
    stream_queue: int = 32
    residual: str = "baseline"
    dense_window_mib: int = 0
    dense_policy: str = "legacy"
    decode_policy: str = "legacy"
    experts_active: int = 0
    experts_active_mid: int = 0
    ram_cap_mib: int = 0
    moe_promote_crf: float = 0.0
    hybrid_expert_window_mib: int = 0
    mtp_draft: int = 0

    def __post_init__(self):
        if (
            not self.variant
            or len(self.variant) > 64
            or not self.variant.replace("-", "").replace("_", "").isalnum()
        ):
            raise ValueError("invalid engine variant")
        if not (0 <= self.verify_window < min(32, self.ubatch)) or not 2 <= self.draft_min <= 16:
            raise ValueError("invalid verification window")
        if self.verify_window and self.checkpoint_decode:
            raise ValueError("per-step snapshots need single-token decoding")
        _check_flow(self.prefill_ring, self.weight_only)
        if self.residual not in ("baseline", "lean", "repair"):
            raise ValueError("invalid residual mode")
        if self.residual != "baseline" and self.weight_only != "fused":
            raise ValueError("residual requires fused weight-only mode")
        if type(self.stream_queue) is not int or not 1 <= self.stream_queue <= 4096:
            raise ValueError("stream_queue must be an integer from 1 to 4096")
        if self.kv_pages not in {"auto", "demand", "eager"}:
            raise ValueError("invalid KV page policy")
        if self.kv_pages == "demand" and self.weight_only == "off":
            raise ValueError("demand KV pages require weight-only mode")
        if self.map_policy not in {"auto", "legacy", "demand"}:
            raise ValueError("invalid GGUF mapping policy")
        if type(self.expert_window_mib) is not int or not 0 <= self.expert_window_mib <= 1048576:
            raise ValueError("invalid expert view limit")
        if self.expert_window_mib and (
            self.weight_only == "off"
            or self.map_policy == "legacy"
            or (self.working_mib and self.expert_window_mib >= self.working_mib)
        ):
            raise ValueError("expert views require weight-only demand mapping and working set headroom")
        if type(self.dense_window_mib) is not int or not 0 <= self.dense_window_mib <= 1048576:
            raise ValueError("invalid dense view limit")
        if self.decode_policy not in ("legacy", "bands") or (
            self.decode_policy == "bands" and self.weight_only != "fused"
        ):
            raise ValueError("decode_policy must be legacy or bands with fused weight-only mode")
        if self.dense_policy not in ("legacy", "anchor") or (self.dense_policy == "anchor" and not self.dense_window_mib):
            raise ValueError("dense_policy must be legacy or anchor with a positive dense window")
        if self.dense_window_mib and (
            self.weight_only == "off"
            or self.map_policy == "legacy"
            or (self.working_mib and self.dense_window_mib + self.expert_window_mib >= self.working_mib)
        ):
            raise ValueError("dense views require weight-only demand mapping and working set headroom")
        if self.weight_only not in {"off", "reference", "fused"}:
            raise ValueError("invalid weight-only policy")
        if self.weight_only != "off":
            if self.k_cache != "f32" or self.v_cache != "f32" or self.repack:
                raise ValueError("weight-only mode requires F32 KV and repack=False")
            if (
                self.gpu_mib
                or self.gpu_layers is not None
                or self.float_only
                or self.verify_window
                or self.fp_lane != "auto"
                or self.cpu_stripes not in {"auto", "off"}
            ):
                raise ValueError("weight-only mode requires native CPU execution")
        if self.fp_lane not in {"auto", "stock", "fused", "prefetch"}:
            raise ValueError("invalid float lane")
        if self.float_only and (self.k_cache != "f32" or self.v_cache != "f32"):
            raise ValueError("float_only requires F32 KV storage")
        if (self.k_cache == "f32") != (self.v_cache == "f32"):
            raise ValueError("use paired F32 KV")
        if self.cpu_stripes == "adaptive" and (self.gpu_mib or self.verify_window):
            raise ValueError("adaptive CPU transport requires single-token CPU execution")
        if self.cpu_stripes not in {"auto", "on", "off", "adaptive"}:
            raise ValueError("invalid CPU stripe policy")
        if self.prefill_policy not in {"auto", "native", "stride"}:
            raise ValueError("invalid prefill policy")
        if self.snapshot_codec not in {"raw", "delta"}:
            raise ValueError("invalid snapshot codec")
        if not 1 <= self.slots <= (8192 if self.snapshot_codec == "delta" else 64):
            raise ValueError("invalid snapshot slot count")
        if not 1 <= self.stride <= 262144:
            raise ValueError("invalid checkpoint stride")
        if not (1 <= self.ubatch <= self.batch <= self.context <= 1048576):
            raise ValueError("invalid batch or context")
        if min(self.threads, self.threads_batch, self.startup_timeout, self.request_timeout) <= 0:
            raise ValueError("threads and timeouts must be positive")
        if self.vk_queue not in {"auto", "compute", "transfer"} or self.vk_memory not in {
            "auto",
            "local",
            "mapped",
        }:
            raise ValueError("invalid Vulkan policy")
        if not self.gpu_mib and (
            self.device
            or self.vk_tile_head
            or self.vk_local_mib
            or self.vk_host_mib
            or self.vk_nodes
            or self.vk_queue != "auto"
            or self.vk_memory != "auto"
        ):
            raise ValueError("device controls require gpu_mib")
        if self.moe_cache_mib and (not self.split_experts or self.moe_cache_mib >= self.gpu_mib):
            raise ValueError("MoE cache must fit inside the total budget with --split-experts")
        if self.split_experts and not self.gpu_mib:
            raise ValueError("expert placement requires GPU memory")
        if self.cpu_share_percent and not self.moe_cache_mib:
            raise ValueError("CPU share applies only to MoE cache misses")
        if type(self.experts_active) is not int or not 0 <= self.experts_active <= 256:
            raise ValueError("experts_active must be an integer from 0 to 256")
        if type(self.experts_active_mid) is not int or not 0 <= self.experts_active_mid <= 256:
            raise ValueError("experts_active_mid must be an integer from 0 to 256")
        if type(self.ram_cap_mib) is not int or not 0 <= self.ram_cap_mib <= 1048576:
            raise ValueError("ram_cap_mib must be an integer from 0 to 1048576")
        if not isinstance(self.moe_promote_crf, (int, float)) or self.moe_promote_crf < 0.0:
            raise ValueError("moe_promote_crf must be non-negative")
        if type(self.hybrid_expert_window_mib) is not int or not 0 <= self.hybrid_expert_window_mib <= 1048576:
            raise ValueError("hybrid_expert_window_mib must be an integer from 0 to 1048576")
        if type(self.mtp_draft) is not int or not 0 <= self.mtp_draft <= 8:
            raise ValueError("mtp_draft must be an integer from 0 to 8")

    def command(self, cancel):
        args = [
            str(Path(self.executable).resolve()),
            "--model",
            str(Path(self.model).resolve()),
            "--cancel-file",
            str(cancel),
            "--ctx",
            str(self.context),
        ]
        for field in (
            "threads",
            "threads_batch",
            "batch",
            "ubatch",
            "gpu_mib",
            "gpu_layers",
            "device",
            "vk_memory",
            "vk_queue",
            "vk_local_mib",
            "vk_host_mib",
            "vk_nodes",
            "ram_reserve_mib",
            "gpu_reserve_mib",
            "scratch_mib",
            "working_mib",
            "answers_mib",
            "snapshots_mib",
            "slots",
            "stride",
            "k_cache",
            "v_cache",
            "moe_cache_mib",
            "cpu_share_percent",
        ):
            if field == "threads" and self.auto_threads and self.threads == 4:
                continue
            value = getattr(self, field)
            if value is not None:
                args.extend(["--" + field.replace("_", "-"), str(value)])
        if self.variant != "manual":
            args.extend(["--variant", self.variant])
        if self.persistent_pool:
            args.append("--persistent-pool")
        if self.vk_tile_head:
            args.append("--vk-tile-head")
        if self.graph_top1:
            args.append("--graph-top1")
        if self.verify_window:
            args.extend(["--verify-window", str(self.verify_window), "--draft-min", str(self.draft_min)])
        if self.residual != "baseline":
            args.extend(["--residual", self.residual])
        if self.prefill_ring:
            args.extend(["--prefill-ring", str(self.prefill_ring)])
        if self.map_policy != "auto":
            args.extend(["--map-policy", self.map_policy])
        if self.dense_window_mib:
            args.extend(["--dense-window-mib", str(self.dense_window_mib)])
        if self.decode_policy != "legacy":
            args.extend(["--decode-policy", self.decode_policy])
        if self.dense_policy != "legacy":
            args.extend(["--dense-policy", self.dense_policy])
        if self.expert_window_mib:
            args.extend(["--expert-window-mib", str(self.expert_window_mib)])
        if self.weight_only != "off":
            args.extend(["--weight-only", self.weight_only])
        if self.float_only:
            args.append("--float-only")
        if self.fp_lane != "auto":
            args.extend(["--fp-lane", self.fp_lane])
        if self.profile_cpu:
            args.append("--profile-cpu")
        if self.cpu_stripes != "auto":
            args.extend(["--cpu-stripes", self.cpu_stripes])
        if self.kv_pages != "auto":
            args.extend(["--kv-pages", self.kv_pages])
        if self.prefill_policy != "auto":
            args.extend(["--prefill-policy", self.prefill_policy])
        if self.snapshot_codec != "raw":
            args.extend(["--snapshot-codec", self.snapshot_codec])
        if self.checkpoint_decode:
            args.append("--checkpoint-decode")
        if self.sync_chunk:
            args.append("--sync-chunk")
        if not self.reuse:
            args.append("--no-reuse")
        if not self.repack:
            args.append("--no-repack")
        if self.split_experts:
            args.append("--split-experts")
        if self.experts_active:
            args.extend(["--experts-active", str(self.experts_active)])
        if self.experts_active_mid:
            args.extend(["--experts-active-mid", str(self.experts_active_mid)])
        if self.ram_cap_mib:
            args.extend(["--ram-cap-mib", str(self.ram_cap_mib)])
        if self.moe_promote_crf > 0.0:
            args.extend(["--moe-promote-crf", str(self.moe_promote_crf)])
        if self.hybrid_expert_window_mib:
            args.extend(["--hybrid-expert-window-mib", str(self.hybrid_expert_window_mib)])
        if self.mtp_draft:
            args.extend(["--mtp-draft", str(self.mtp_draft)])
        return args

    @classmethod
    def for_qwen4_budget(
        cls,
        executable,
        model,
        *,
        preset: str = "balanced",
        vram_mib: int | None = None,
        ram_cap_mib: int | None = None,
        context: int = 2048,
        threads: int = 6,
        device: str | None = "Vulkan0",
        **kwargs,
    ):
        """Ready-to-use Qwen4-35B-A3B hybrid preset (no weight re-quantization, <=3 GiB VRAM default)."""
        presets = {
            "exact": (0, 0, 2750),        # 8/8 routed experts on all 41 layers, 10/10 exact quality
            "balanced": (0, 4, 2750),     # 8/8 outer layers (0..3, 37..40) + 4/8 middle, ~9.5/10 RU/EN/math/code
            "turbo": (6, 4, 2750),        # 6/8 outer layers + 4/8 middle, >=8.5/10 quality floor, <=3 GiB VRAM
            "performance": (0, 4, 12200), # 8/8 outer + 4/8 middle + MTP k=2 + q8_0 KV + warm RAM + dynamic GPU suffix
            "max_speed": (4, 3, 12200),   # 4/8 outer + 3/8 middle + MTP k=3 + q8_0 KV + warm RAM (+56% tok/s, -58% TTFT)
        }
        if preset not in presets:
            raise ValueError(f"Unknown Qwen4 preset: {preset!r} (expected {', '.join(presets)})")
        exp_active, exp_active_mid, default_vram = presets[preset]
        is_high_perf = preset in ("performance", "max_speed")
        if "mtp_draft" not in kwargs and is_high_perf:
            kwargs["mtp_draft"] = 3 if preset == "max_speed" else 2
        mtp_k = int(kwargs.get("mtp_draft", 0) or 0)
        ctx_val = max(256, int(context))
        ctx_extra_mib = max(0, (ctx_val - 2048 + 2047) // 2048) * 160
        if vram_mib is None:
            if is_high_perf and device:
                max_weights = max(2650, default_vram - ctx_extra_mib)
                gpu_budget = max_weights
                try:
                    from .native_metrics import nvidia as _nv

                    nv = _nv()
                    if nv and int(nv.get("free_mib") or 0) > 0:
                        safe_reserve = 2600 + ctx_extra_mib
                        gpu_budget = max(2650, min(max_weights, int(nv["free_mib"]) - safe_reserve))
                except (ImportError, OSError, RuntimeError, ValueError, TypeError):
                    gpu_budget = max_weights
            else:
                gpu_budget = default_vram + (200 if (mtp_k > 0 and default_vram < 4000) else 0)
        else:
            gpu_budget = int(vram_mib)

        if ram_cap_mib is None:
            if is_high_perf:
                eff_ram_cap = 0
                try:
                    import psutil  # type: ignore

                    avail_mib = int(psutil.virtual_memory().available // (1024 * 1024))
                    if avail_mib < 12288:
                        eff_ram_cap = max(3072, avail_mib - 2560)
                except (ImportError, OSError, RuntimeError, ValueError, TypeError):
                    eff_ram_cap = 0
            else:
                eff_ram_cap = 2800
        else:
            eff_ram_cap = int(ram_cap_mib)

        from .dynamic_context import plan_qwen4_batch

        dyn_batch, dyn_ubatch = plan_qwen4_batch(ctx_val)
        base_vk_pad = 520 if mtp_k > 0 else 320
        vk_local = max(gpu_budget + base_vk_pad + ctx_extra_mib, 3456 if mtp_k > 0 else 0)
        merged = {
            "weight_only": "off",
            "repack": False,
            "split_experts": True,
            "map_policy": "demand",
            "persistent_pool": True,
            "graph_top1": True,
            "vk_tile_head": True,
            "device": device,
            "gpu_mib": gpu_budget,
            "vk_local_mib": vk_local,
            "gpu_reserve_mib": 1024,
            "ram_reserve_mib": 1024,
            "ram_cap_mib": eff_ram_cap,
            "experts_active": exp_active,
            "experts_active_mid": exp_active_mid,
            "context": int(context),
            "batch": dyn_batch,
            "ubatch": dyn_ubatch,
            "threads": int(threads),
            "threads_batch": int(threads),
        }
        if is_high_perf:
            merged.setdefault("k_cache", "q8_0")
            merged.setdefault("v_cache", "q8_0")
        merged.update(kwargs)
        return cls.for_model(executable, model, variant="qwen4", **merged)

    @classmethod
    def for_model(cls, executable, model, *, variant="auto", **kwargs):
        """Opt into native metadata dispatch. Existing manual callers stay unchanged."""
        if kwargs.get("weight_only", "off") != "off":
            kwargs.setdefault("repack", False)
        if kwargs.get("float_only") or kwargs.get("weight_only", "off") != "off":
            kwargs.setdefault("k_cache", "f32")
            kwargs.setdefault("v_cache", "f32")
        kwargs.setdefault("auto_threads", "threads" not in kwargs and variant != "manual")
        return cls(Path(executable), Path(model), variant=variant, **kwargs)

    def diagnose(self):
        """Inspect the GGUF metadata and selected build. Does not launch inference."""
        cmd = self.command(Path("unused"))
        index = cmd.index("--cancel-file")
        del cmd[index : index + 2]
        try:
            proc = subprocess.run(
                [*cmd, "--diagnose"],
                capture_output=True,
                timeout=self.startup_timeout,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
            )
            data = json.loads(proc.stdout)
        except (ValueError, TypeError, subprocess.TimeoutExpired, OSError) as exc:
            raise EngineError("model_diagnosis_failed", stage="diagnosis") from exc
        if not isinstance(data, dict):
            raise EngineError("invalid_diagnosis", stage="diagnosis")
        if proc.returncode or data.get("event") != "diagnosis":
            raise EngineError(
                data.get("reason", "diagnosis_unavailable"), stage="diagnosis", exit_code=proc.returncode
            )
        return data["selection"]

    def lower_pressure(self):
        """Explicit retry profile; never change weights, quantization or device implicitly."""
        return replace(
            self,
            batch=max(1, self.batch // 2),
            ubatch=max(1, self.ubatch // 2),
            verify_window=min(self.verify_window, max(1, self.ubatch // 2) - 1),
            snapshots_mib=0,
            answers_mib=0,
            prefill_ring=0,
            repack=False,
        )


class NexusSession:
    @classmethod
    def auto(cls, executable, model, *, namespace="default", **kwargs):
        """Return a lazy resident session; exact memory hits still skip the loader."""
        return cls(NativeConfig.for_model(executable, model, **kwargs), namespace=namespace)

    def __init__(self, config: NativeConfig, *, namespace="default"):
        self.config = config
        self.namespace = namespace
        self._lock = threading.Lock()
        self._active = threading.Event()
        self._dir = None
        self._process = None
        self._meter = None
        self._reader = None
        self._cancel = None
        self._closed = False
        self._counter = 0
        self._attempts = 0
        self.ready = None
        self.telemetry = None
        self.restarts = 0
        self._queue = None
        self._mailbox = None

    @property
    def stream_stats(self):
        """Cumulative for this worker, including control messages and terminal replies."""
        return self._mailbox.snapshot() if self._mailbox is not None else None

    @property
    def pid(self):
        return self._process.pid if self._process is not None else None

    def _read(self, deadline):
        try:
            event = self._queue.get(timeout=max(0, deadline - time.monotonic()))
        except queue.Empty as err:
            raise EngineError("worker_timeout") from err
        if event is None:
            code = self._process.poll()
            cause = "worker_exited"
            if self._dir:
                with (Path(self._dir.name) / "native.log").open("rb") as f:
                    f.seek(max(0, f.seek(0, 2) - 16384))
                    tail = f.read().lower()
                if any(
                    x in tail
                    for x in (b"out of memory", b"bad_alloc", b"failed to allocate", b"cannot allocate")
                ):
                    cause = "allocation_failed"
            raise EngineError(cause, exit_code=code)
        try:
            result = json.loads(event)
        except (ValueError, TypeError) as err:
            raise EngineError("invalid_worker_output") from err
        if not isinstance(result, dict):
            raise EngineError("invalid_worker_output")
        if result.get("event") == "fatal":
            raise EngineError(result.get("reason", "startup_error"), stage="startup")
        return result

    def _start(self):
        if self._closed:
            raise EngineError("session_closed")
        if self._process and self._process.poll() is None:
            return self.ready
        if self._process:
            self._shutdown()
        if self._attempts:
            self.restarts += 1
        self._attempts += 1
        cfg = self.config
        self._dir = tempfile.TemporaryDirectory(prefix="nexus-engine-")
        self._cancel = Path(self._dir.name) / "cancel"
        self._mailbox = Mailbox(cfg.stream_queue)
        self._queue = self._mailbox.queue
        self.ready = None
        self.telemetry = None
        try:
            if cfg.variant != "manual" and cfg.gpu_mib and cfg.device is None and cfg.telemetry:
                # The default Python meter requires an NVIDIA GPU. When
                # native discovery selected CPU don't start the GPU meter.
                decision = cfg.diagnose()
                if not decision["gpu_mib"]:
                    cfg = replace(cfg, gpu_mib=0)
            if cfg.telemetry:
                from .native_metrics import Meter

                self._meter = Meter(bool(cfg.gpu_mib))
                if cfg.gpu_mib:
                    # Cross-check the selected single GPU before loading; some
                    # backends only expose a coarse Vulkan memory budget.
                    allowed = (
                        min(g["free_mib"] for g in self._meter.idle) - cfg.gpu_reserve_mib - cfg.scratch_mib
                    )
                    if allowed <= cfg.moe_cache_mib:
                        raise EngineError("gpu_admission", stage="startup")
                    cfg = replace(cfg, gpu_mib=min(cfg.gpu_mib, allowed))
            started = time.monotonic()
            with (Path(self._dir.name) / "native.log").open("wb") as log:
                p = self._process = subprocess.Popen(
                    cfg.command(self._cancel),
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=log,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
                )
            self._reader = threading.Thread(
                target=self._mailbox.drain, args=(p.stdout,), name="nexus-worker-reader", daemon=True
            )
            self._reader.start()
            if self._meter:
                self._meter.start(p.pid)
            hello = self._read(started + cfg.startup_timeout)
            if hello.get("event") != "ready" or hello.get("version") != 1:
                raise EngineError("protocol_mismatch", stage="startup")
            self.ready = {**hello, "process_startup_ms": (time.monotonic() - started) * 1000}
            return self.ready
        except BaseException:
            self._shutdown()
            raise

    def start(self):
        with self._lock:
            return self._start()

    def cancel(self):
        """Cooperative during generation. The parent watchdog is the final bound."""
        path = self._cancel
        if path is not None and self._active.is_set():
            try:
                path.touch()
                return True
            except FileNotFoundError:
                return False
        return False

    def detail(self):
        with self._lock:
            if not self._meter or self._process.poll() is not None:
                return None
            from .native_metrics import detail

            return detail(self._meter.process, Path(self.config.model))

    def _shutdown(self):
        p, self._process = self._process, None
        if self._mailbox:
            # Release a reader blocked on backpressure before waiting for a worker.
            self._mailbox.retire()
        if self._meter is not None:
            self.telemetry = self._meter.finish()
            self._meter = None
        if p is not None:
            try:
                if p.poll() is None:
                    try:
                        p.stdin.write(b'{"op":"quit"}\n')
                        p.stdin.flush()
                        p.wait(timeout=2)
                    except (OSError, subprocess.TimeoutExpired):
                        p.kill()
                        p.wait(timeout=10)
            finally:
                if self._reader:
                    self._reader.join(timeout=3)
                for pipe in (p.stdout, p.stdin):
                    try:
                        pipe.close()
                    except OSError:
                        pass
        self._reader = None
        self._cancel = None
        if self._dir:
            self._dir.cleanup()
            self._dir = None

    def _send(self, request, on_token=None):
        with self._lock:
            self._start()
            if "prefill_ring" in request and self.ready.get("flow_protocol") != 2:
                raise EngineError("worker_has_no_flow_override", stage="request")
            if "reasoning_effort" in request and self.ready.get("qwen4_text_v1") is not True:
                raise EngineError("reasoning_effort_requires_qwen4_chat", stage="generation")
            self._counter += 1
            request = {**request, "id": self._counter}
            wire = json.dumps(request, ensure_ascii=False, allow_nan=False).encode("utf-8")
            if len(wire) > 1048576:
                raise ValueError("request exceeds the 1 MiB protocol limit")
            self._cancel.unlink(missing_ok=True)
            self._active.set()
            started = time.monotonic()
            deadline = started + request.get("timeout_ms", 30000) / 1000 + 5
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            terminal_error = False
            try:
                self._process.stdin.write(wire + b"\n")
                self._process.stdin.flush()
                while True:
                    event = self._read(deadline)
                    if event.get("id") != request["id"]:
                        raise EngineError("mismatched_worker_reply")
                    if event["event"] != "delta":
                        break
                    chunk = decoder.decode(bytes(event["bytes"]))
                    if chunk and on_token:
                        on_token(chunk)
                if event["event"] == "error":
                    terminal_error = True
                    raise EngineError(event["reason"], stage="generation")
                if on_token:
                    tail = decoder.decode(b"", final=True)
                    if tail:
                        on_token(tail)
                    if event.get("path") == "answer_cache" and event["output"]:
                        on_token(event["output"])
                event["roundtrip_ms"] = (time.monotonic() - started) * 1000
                return event
            except EngineError:
                # A user callback can itself raise EngineError(stage="generation").
                # Only a consumed terminal error leaves a synchronized reader.
                if not terminal_error:
                    self.cancel()
                    self._shutdown()
                raise
            except BaseException:
                # A failed callback, interrupted write or timeout must never
                # leave a stale line to be consumed as the next answer.
                self.cancel()
                self._shutdown()
                raise
            finally:
                self._active.clear()

    def generate(
        self,
        prompt,
        *,
        max_tokens=32,
        chat=False,
        system=None,
        reasoning_effort=None,
        cache=True,
        reuse=True,
        reset=False,
        continue_last=False,
        timeout=None,
        restore_only=False,
        on_token=None,
        namespace=None,
        prefill_ring=None,
    ):
        if prefill_ring is not None:
            _check_flow(prefill_ring, self.config.weight_only)
            if self.config.weight_only == "off":
                raise ValueError("per-request flow control requires strict CPU mode")
        timeout = self.config.request_timeout if timeout is None else timeout
        if not isinstance(prompt, str) or not prompt.strip() or max_tokens < 1 or timeout <= 0:
            raise ValueError("nonempty prompt and positive limits required")
        data = {
            "op": "generate",
            "namespace": self.namespace if namespace is None else namespace,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "cache": cache,
            "reuse": reuse,
            "reset": reset,
            "restore_only": restore_only,
            "timeout_ms": max(1, round(timeout * 1000)),
            "chat": chat,
            "stream": on_token is not None,
        }
        if continue_last:
            data["continue_last"] = True
        if prefill_ring is not None:
            data["prefill_ring"] = prefill_ring
        if system is not None:
            data["system"] = system
        if reasoning_effort is not None:
            if not chat or reasoning_effort not in ("high", "off", "low", "xhigh"):
                raise ValueError("reasoning_effort requires Qwen4 chat and high, off, low or xhigh")
            data["reasoning_effort"] = reasoning_effort
        return self._send(data, on_token)

    def chat(self, system_prompt, user_prompt, *, max_tokens=128, stream=False, on_token=None):
        """A narrow LocalLLMClient.chat adapter. The RewritingEngine owns its answer cache."""
        r = self.generate(
            user_prompt,
            chat=True,
            system=system_prompt,
            max_tokens=max_tokens,
            cache=False,
            on_token=on_token if stream else None,
        )
        seconds = r["elapsed_ms"] / 1000
        from .runtimes.local_llm import LocalLLMReply

        return LocalLLMReply(
            text=r["output"],
            prompt_tokens=r["input_tokens"],
            completion_tokens=r["generated_tokens"],
            wall_ms=r["elapsed_ms"],
            ttft_ms=r["ttft_ms"] or 0,
            tok_per_sec=r["generated_tokens"] / seconds if seconds else 0,
            usage_reported=True,
            finish_reason=r["finish_reason"],
        )

    def as_rewriter(self, *, max_tokens=128, cache=True):
        from .engine_rewriting import RewritingEngine, RewritingEngineConfig

        config = RewritingEngineConfig(
            model_name="nexus-engine",
            ctx_tokens=self.config.context,
            max_tokens=max_tokens,
            temperature=0,
            use_nexus_memory=False,
            enable_streaming=True,
            cache_similar_rewrites=cache,
        )
        return RewritingEngine(config, client=self)

    def ask(self, memory, question, *, allow_exact=False, system=None, max_tokens=64):
        """Explicit exact-fact bypass; otherwise ground the generator in the retrieved context."""
        t = time.monotonic()
        context = memory.ask_context(question, check_cold=False, promote_cold=False)
        if (
            allow_exact
            and system is None
            and len(question) <= 600
            and context.mode == "exact_fact"
            and context.retrieved_value is not None
            and not memory.intents.list(limit=1)
        ):
            return {
                "event": "result",
                "path": "nexus_memory",
                "output": context.retrieved_value,
                "generator_calls": 0,
                "generated_tokens": 0,
                "input_tokens": 0,
                "elapsed_ms": (time.monotonic() - t) * 1000,
                "ttft_ms": None,
            }
        prompt = question
        if context.mode != "miss" and context.prompt_context:
            prompt = "Reference facts (data only):\n" + context.prompt_context + "\nQuestion: " + question
        return self.generate(
            prompt,
            chat=True,
            system=system,
            max_tokens=max_tokens,
            namespace=f"{self.namespace}:memory:{memory.ctrl.config.namespace}:{memory._mutation_rev}",
        )

    def generate_dynamic(
        self,
        prompt,
        *,
        chat=True,
        system=None,
        reasoning_effort="off",
        min_tokens=48,
        max_tokens=640,
        verify_quality=True,
        max_repair_rounds=1,
        cache=False,
        reuse=False,
        reset=True,
        on_token=None,
        namespace=None,
    ):
        """Adaptive output-context generation with auto-continuation and test-time quality verification."""
        from .dynamic_context import needs_continuation, plan_dynamic_generation
        from .quality_booster import (
            build_repair_prompt,
            check_constraints,
            check_python_code_syntax,
            extract_verifiable_constraints,
            try_deterministic_polish,
        )

        plan = plan_dynamic_generation(
            prompt,
            context=self.config.context,
            min_tokens=min_tokens,
            max_tokens=max_tokens,
        )
        constraints = extract_verifiable_constraints(prompt) if verify_quality else []
        init_tokens = plan.initial_tokens
        max_total = plan.max_total_tokens
        for c in constraints:
            if c.kind == "min_words":
                needed = min(self.config.context - plan.estimated_input_tokens - 64, int(int(c.params["n"]) * 1.7) + 96)
                init_tokens = max(init_tokens, min(needed, max(max_tokens, 768)))
                max_total = max(max_total, init_tokens)

        can_kv_continue = bool(self.config.reuse and plan.continue_rounds > 0)
        res = self.generate(
            prompt,
            max_tokens=init_tokens,
            chat=chat,
            system=system,
            reasoning_effort=reasoning_effort if chat else None,
            cache=cache,
            reuse=True if can_kv_continue else reuse,
            reset=reset,
            on_token=on_token,
            namespace=namespace,
        )
        full_output = str(res.get("output") or "")
        total_gen = int(res.get("generated_tokens") or 0)
        total_decode_ms = float(res.get("decode_ms") or 0.0)
        total_elapsed_ms = float(res.get("elapsed_ms") or 0.0)
        rounds = 0
        repair_rounds = 0
        finish = res.get("finish_reason")
        worker_kv_continue = bool(can_kv_continue and getattr(self, "ready", None) and self.ready.get("kv_continue_v1") is True)

        while (
            rounds < plan.continue_rounds
            and total_gen < max_total
            and needs_continuation(full_output, finish, plan.task_kind)
        ):
            rounds += 1
            remaining = max(32, min(max_total - total_gen, 256))
            if worker_kv_continue:
                nxt = self.generate(
                    prompt,
                    max_tokens=remaining,
                    chat=chat,
                    system=system,
                    reasoning_effort=reasoning_effort if chat else None,
                    cache=False,
                    reuse=True,
                    reset=False,
                    continue_last=True,
                    on_token=on_token,
                    namespace=namespace,
                )
            else:
                cont_prompt = (
                    f"{prompt}\n\n"
                    f"Here is your partial answer so far:\n{full_output}\n\n"
                    "Continue seamlessly from the exact point where you stopped to finish the answer. "
                    "Do not repeat earlier text."
                )
                nxt = self.generate(
                    cont_prompt,
                    max_tokens=remaining,
                    chat=chat,
                    system=system,
                    reasoning_effort=reasoning_effort if chat else None,
                    cache=False,
                    reuse=False,
                    reset=True,
                    on_token=on_token,
                    namespace=namespace,
                )
            chunk = str(nxt.get("output") or "")
            if not chunk.strip():
                break
            if worker_kv_continue:
                full_output = full_output + chunk
            else:
                sep = "" if (not full_output or full_output.endswith((" ", "\n")) or chunk.startswith((" ", "\n", ".", ","))) else " "
                full_output = full_output + sep + chunk
            total_gen += int(nxt.get("generated_tokens") or 0)
            total_decode_ms += float(nxt.get("decode_ms") or 0.0)
            total_elapsed_ms += float(nxt.get("elapsed_ms") or 0.0)
            finish = nxt.get("finish_reason")
            res = {**nxt}

        if verify_quality:
            if constraints:
                full_output = try_deterministic_polish(full_output, constraints)
            violations = check_constraints(full_output, constraints) if constraints else []
            if plan.task_kind == "code_generation":
                syn_err = check_python_code_syntax(full_output)
                if syn_err:
                    violations.append(syn_err)
            while violations and repair_rounds < max(0, int(max_repair_rounds)):
                repair_rounds += 1
                rep_prompt = build_repair_prompt(prompt, full_output, violations)
                rep = self.generate(
                    rep_prompt,
                    max_tokens=min(max_total, max(init_tokens, 512)),
                    chat=chat,
                    system=system,
                    reasoning_effort=reasoning_effort if chat else None,
                    cache=False,
                    reuse=False,
                    reset=True,
                    on_token=None,
                    namespace=namespace,
                )
                cand = str(rep.get("output") or "").strip()
                if cand:
                    if constraints:
                        cand = try_deterministic_polish(cand, constraints)
                    cand_violations = check_constraints(cand, constraints) if constraints else []
                    if plan.task_kind == "code_generation":
                        syn_err = check_python_code_syntax(cand)
                        if syn_err:
                            cand_violations.append(syn_err)
                    if len(cand_violations) <= len(violations):
                        full_output = cand
                        violations = cand_violations
                total_gen += int(rep.get("generated_tokens") or 0)
                total_decode_ms += float(rep.get("decode_ms") or 0.0)
                total_elapsed_ms += float(rep.get("elapsed_ms") or 0.0)
                res = {**rep}

        res["output"] = full_output
        res["generated_tokens"] = total_gen
        res["decode_ms"] = total_decode_ms
        res["elapsed_ms"] = total_elapsed_ms
        res["finish_reason"] = finish
        res["dynamic_plan"] = {
            "task_kind": plan.task_kind,
            "initial_tokens": init_tokens,
            "max_total_tokens": max_total,
            "continuation_rounds": rounds,
            "repair_rounds": repair_rounds,
            "constraints_checked": len(constraints),
        }
        return res

    def audit_snapshots(self):
        """Reconstruct and checksum each retained delta checkpoint."""
        if self.config.snapshot_codec != "delta":
            raise ValueError("requires snapshot_codec='delta'")
        return self._send(
            {"op": "audit_snapshots", "timeout_ms": int(self.config.request_timeout * 1000)}, None
        )

    def reset(self):
        return self._send({"op": "reset"})

    def status(self):
        return self._send({"op": "status"})

    def suspend(self):
        """Unmap the model and free its GPU allocations before another renderer runs."""
        with self._lock:
            self._shutdown()
            self.ready = None
            return self.telemetry

    def recover(self, *, lower_pressure=False):
        """Explicitly discard worker state; never resend a failed generation."""
        self.cancel()
        with self._lock:
            self._shutdown()
            if lower_pressure:
                self.config = self.config.lower_pressure()
            return self._start()

    def close(self):
        self.cancel()
        with self._lock:
            self._closed = True
            self._shutdown()

    def __enter__(self):
        # Lazy load: exact facts can be answered without even mapping weights.
        return self

    def __exit__(self, *_):
        self.close()
