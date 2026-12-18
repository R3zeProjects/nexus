"""NexusSession: локальный клиент JSONL v1 с явным владением и без скрытой переотправки."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from . import _titan_policy as _policy
from ._titan_application import ApplicationV1
from ._titan_exchange import ExchangeV1
from ._titan_lifecycle import LifecycleV1
from .native_mailbox import IngressV1, Mailbox


class EngineError(RuntimeError):
    """Машиночитаемая причина не зависит от текста обёртки."""

    def __init__(self, reason, *, stage="request", exit_code=None):
        self.reason, self.stage, self.exit_code = reason, stage, exit_code
        super().__init__(reason)


def _check_flow(value, weight_only):
    _policy.flow(value, weight_only)


def strict_cpu_plan(config):
    planned = config.diagnose()
    if not _policy.strict(planned):
        raise EngineError("unexpected_precision_or_device", stage="diagnosis")
    return planned


def check_strict_ready(ready, config, plan):
    problem = _policy.mismatch(ready, config, plan)
    if problem is not None:
        raise EngineError(problem, stage="startup")


@dataclass(frozen=True)
class NativeConfig:
    """Снимок входных параметров, не владеет процессом, моделью или кэшем."""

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

    _runner = _policy.ProcessV1()

    def __post_init__(self):
        _policy.validate(self)

    @classmethod
    def for_model(cls, executable, model, *, variant="auto", **kwargs):
        _policy.defaults(kwargs, variant)
        return cls(_policy.path(executable), _policy.path(model), variant=variant, **kwargs)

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
        """Ready-to-use Qwen4-35B-A3B preset (no weight re-quantization, <=3 GiB VRAM default)."""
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

        # Enable native lossless Qwen4Exp blk.40 MTP speculation automatically in high-performance presets
        if "mtp_draft" not in kwargs and is_high_perf:
            kwargs["mtp_draft"] = 3 if preset == "max_speed" else 2
        mtp_k = int(kwargs.get("mtp_draft", 0) or 0)

        ctx_val = max(256, int(context))
        ctx_extra_mib = max(0, (ctx_val - 2048 + 2047) // 2048) * 160

        if vram_mib is None:
            if is_high_perf and device:
                # Dynamically fit maximum safe GPU MoE suffix into live free VRAM (strictly preserving >=2.6 GiB + ctx headroom)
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
                # Native MTP adds blk.40 dense weights (~65 MiB) + h_nextn_dev (~16 MiB): keep all 41 dense layers on GPU!
                gpu_budget = default_vram + (200 if (mtp_k > 0 and default_vram < 4000) else 0)
        else:
            gpu_budget = int(vram_mib)

        # High-perf presets avoid 2800 MiB VirtualUnlock thrashing when ample host RAM is available (>=2 GiB floor kept)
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

    def command(self, cancel):
        return _policy.argv(self, _policy.path_text(cancel))

    def diagnose(self):
        return _policy.diagnosis(self, type(self)._runner, EngineError)

    def lower_pressure(self):
        small = max(1, self.ubatch // 2)
        return replace(
            self,
            batch=max(1, self.batch // 2),
            ubatch=small,
            verify_window=min(small - 1, self.verify_window),
            repack=False,
            snapshots_mib=0,
            answers_mib=0,
            prefill_ring=0,
        )

    @classmethod
    def using_runner(cls, runner: _policy.RunnerV1):
        """Выбрать реализацию при сборке клиента, не затрагивая другие классы."""
        _policy.require_v1(runner)

        class BoundConfig(cls):
            _runner = runner

        return BoundConfig


def __getattr__(name):
    if name != "LocalLLMReply":
        raise AttributeError(name)
    from .runtimes.local_llm import LocalLLMReply

    return LocalLLMReply


class NexusSession(LifecycleV1, IngressV1, ExchangeV1, ApplicationV1):
    """Отложенный запуск локального worker. Новый запрос не повторяет предыдущий."""

    _config_type = NativeConfig
    _error_type = EngineError
    _mailbox_factory = Mailbox

    def __init__(self, config: NativeConfig, *, namespace="default"):
        super().__init__(config, namespace=namespace)
