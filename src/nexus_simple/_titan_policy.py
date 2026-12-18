"""N07a. Чистые проверки и кодирование профиля; отдельный порт для --diagnose."""

from __future__ import annotations

import json
import math
import os
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def path_text(value):
    try:
        text = os.fspath(value)
    except TypeError as exc:
        raise ValueError("invalid path") from exc
    require(isinstance(text, str) and text and "\0" not in text, "invalid path")
    return text


def path(value):
    return Path(path_text(value))


def defaults(options, variant):
    """Работаем только с локальной копией **kwargs, явное значение имеет приоритет."""
    strict_cpu = options.get("weight_only", "off") != "off"
    if strict_cpu:
        options.setdefault("repack", False)
    if strict_cpu or options.get("float_only"):
        for side in ("k_cache", "v_cache"):
            options.setdefault(side, "f32")
    options.setdefault("auto_threads", variant != "manual" and "threads" not in options)


_FLAGS = (
    "sync_chunk",
    "split_experts",
    "repack",
    "reuse",
    "telemetry",
    "checkpoint_decode",
    "graph_top1",
    "vk_tile_head",
    "persistent_pool",
    "auto_threads",
    "float_only",
    "profile_cpu",
)
_BOUNDS = (
    (("context",), 64, 1048576, "invalid batch or context"),
    (("threads", "threads_batch"), 1, 512, "invalid thread count"),
    (("batch", "ubatch"), 1, 65536, "invalid batch or context"),
    (("verify_window",), 0, 31, "invalid verification window"),
    (("draft_min",), 2, 16, "invalid verification window"),
    (("slots",), 1, 8192, "invalid snapshot slot count"),
    (("stride",), 1, 262144, "invalid checkpoint stride"),
    (("stream_queue",), 1, 4096, "stream_queue must be an integer from 1 to 4096"),
    (("cpu_share_percent",), 0, 100, "invalid CPU share"),
    (("vk_nodes",), 0, 65536, "invalid Vulkan node count"),
    (
        (
            "gpu_mib",
            "vk_local_mib",
            "vk_host_mib",
            "ram_reserve_mib",
            "gpu_reserve_mib",
            "scratch_mib",
            "working_mib",
            "moe_cache_mib",
        ),
        0,
        1048576,
        "invalid MiB limit",
    ),
    (("answers_mib", "snapshots_mib"), 0, 4096, "invalid cache limit"),
    (("expert_window_mib",), 0, 1048576, "invalid expert view limit"),
    (("dense_window_mib",), 0, 1048576, "invalid dense view limit"),
    (("experts_active", "experts_active_mid"), 0, 256, "invalid active expert count"),
    (("ram_cap_mib",), 0, 1048576, "invalid RAM cap limit"),
    (("hybrid_expert_window_mib",), 0, 1048576, "invalid hybrid expert view limit"),
    (("mtp_draft",), 0, 8, "invalid MTP draft depth"),
)
_CHOICES = (
    ("residual", ("baseline", "lean", "repair"), "invalid residual mode"),
    ("kv_pages", ("auto", "demand", "eager"), "invalid KV page policy"),
    ("map_policy", ("auto", "legacy", "demand"), "invalid GGUF mapping policy"),
    ("weight_only", ("off", "reference", "fused"), "invalid weight-only policy"),
    ("fp_lane", ("auto", "stock", "fused", "prefetch"), "invalid float lane"),
    ("cpu_stripes", ("auto", "on", "off", "adaptive"), "invalid CPU stripe policy"),
    ("prefill_policy", ("auto", "native", "stride"), "invalid prefill policy"),
    ("snapshot_codec", ("raw", "delta"), "invalid snapshot codec"),
    ("vk_memory", ("auto", "local", "mapped"), "invalid Vulkan policy"),
    ("vk_queue", ("auto", "compute", "transfer"), "invalid Vulkan policy"),
    ("k_cache", ("f32", "f16", "q8_0", "q4_0"), "invalid KV type"),
    ("v_cache", ("f32", "f16", "q8_0", "q4_0"), "invalid KV type"),
)


def flow(value, weight_only):
    require(
        (type(value) is str and value == "auto") or (type(value) is int and 0 <= value <= 4),
        "prefill_ring must be 'auto' or an integer from 0 to 4",
    )
    require(not value or weight_only != "off", "prefill ring needs strict CPU weight-only mode")


def _types(c):
    path_text(c.executable)
    path_text(c.model)
    name = c.variant
    require(
        type(name) is str and 0 < len(name) <= 64 and name.translate({45: None, 95: None}).isalnum(),
        "invalid engine variant",
    )
    require(c.device is None or (type(c.device) is str and "\0" not in c.device), "invalid device")
    for key in _FLAGS:
        require(type(getattr(c, key)) is bool, "invalid flag: " + key)
    for keys, low, high, reason in _BOUNDS:
        for key in keys:
            number = getattr(c, key)
            require(type(number) is int and low <= number <= high, reason)
    n = c.gpu_layers
    require(n is None or (type(n) is int and 0 <= n <= 4096), "invalid GPU layer count")
    for n in (c.startup_timeout, c.request_timeout):
        # Сначала граница ОС: float(целое с тысячами разрядов) переполняется.
        require(
            type(n) in (float, int) and 0 < n <= min(threading.TIMEOUT_MAX, 2147483) and math.isfinite(n),
            "threads and timeouts must be positive",
        )
    require(
        type(c.moe_promote_crf) in (float, int) and 0.0 <= float(c.moe_promote_crf) <= 1000.0 and math.isfinite(c.moe_promote_crf),
        "invalid MoE promote CRF threshold",
    )
    for key, choices, reason in _CHOICES:
        value = getattr(c, key)
        require(type(value) is str and value in choices, reason)
    flow(c.prefill_ring, c.weight_only)


def _geometry(c):
    require(c.ubatch <= c.batch <= c.context, "invalid batch or context")
    require(c.verify_window < c.ubatch, "invalid verification window")
    require(not (c.verify_window and c.checkpoint_decode), "per-step snapshots need single-token decoding")
    require(c.snapshot_codec == "delta" or c.slots <= 64, "invalid snapshot slot count")


def _views(c):
    require(
        type(c.decode_policy) is str
        and (c.decode_policy == "legacy" or (c.decode_policy == "bands" and c.weight_only == "fused")),
        "decode_policy must be legacy or bands with fused weight-only mode",
    )
    require(
        type(c.dense_policy) is str
        and (c.dense_policy == "legacy" or (c.dense_policy == "anchor" and c.dense_window_mib)),
        "dense_policy must be legacy or anchor with a positive dense window",
    )
    permitted = c.weight_only != "off" and c.map_policy != "legacy"
    total = 0
    for label, amount in (("expert", c.expert_window_mib), ("dense", c.dense_window_mib)):
        total += amount
        if amount:
            require(
                permitted and (not c.working_mib or total < c.working_mib),
                label + " views require weight-only demand mapping and working set headroom",
            )


def _precision(c):
    strict_cpu = c.weight_only != "off"
    wide = (c.k_cache == "f32", c.v_cache == "f32")
    require(c.residual == "baseline" or c.weight_only == "fused", "residual requires fused weight-only mode")
    require(c.kv_pages != "demand" or strict_cpu, "demand KV pages require weight-only mode")
    if strict_cpu:
        require(all(wide) and not c.repack, "weight-only mode requires F32 KV and repack=False")
        permitted = (
            c.gpu_layers is None
            and not c.gpu_mib
            and not c.float_only
            and not c.verify_window
            and c.fp_lane == "auto"
            and c.cpu_stripes in ("auto", "off")
        )
        require(permitted, "weight-only mode requires native CPU execution")
    require(not c.float_only or all(wide), "float_only requires F32 KV storage")
    require(wide[0] == wide[1], "use paired F32 KV")
    require(
        c.cpu_stripes != "adaptive" or not (c.gpu_mib or c.verify_window),
        "adaptive CPU transport requires single-token CPU execution",
    )


def _devices(c):
    requested = (
        c.device,
        c.vk_tile_head,
        c.vk_local_mib,
        c.vk_host_mib,
        c.vk_nodes,
        c.vk_queue != "auto",
        c.vk_memory != "auto",
    )
    require(c.gpu_mib or not any(requested), "device controls require gpu_mib")
    require(
        not c.moe_cache_mib or (c.split_experts and c.moe_cache_mib < c.gpu_mib),
        "MoE cache must fit inside the total budget with --split-experts",
    )
    require(not c.split_experts or c.gpu_mib, "expert placement requires GPU memory")
    require(not c.cpu_share_percent or c.moe_cache_mib, "CPU share applies only to MoE cache misses")


def validate(c):
    _types(c)
    _geometry(c)
    _views(c)
    _precision(c)
    _devices(c)


# Порядок стабильный, не восстанавливается из порядка полей датакласса.
_BASE = (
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
)
# Значение по умолчанию означает пропуск. Для флагов направление задано bool.
_EXTRA = (
    ("variant", "manual"),
    ("persistent_pool", False),
    ("vk_tile_head", False),
    ("graph_top1", False),
    ("verify_window", 0),
    ("residual", "baseline"),
    ("prefill_ring", 0),
    ("map_policy", "auto"),
    ("dense_window_mib", 0),
    ("decode_policy", "legacy"),
    ("dense_policy", "legacy"),
    ("expert_window_mib", 0),
    ("weight_only", "off"),
    ("float_only", False),
    ("fp_lane", "auto"),
    ("profile_cpu", False),
    ("cpu_stripes", "auto"),
    ("kv_pages", "auto"),
    ("prefill_policy", "auto"),
    ("snapshot_codec", "raw"),
    ("checkpoint_decode", False),
    ("sync_chunk", False),
    ("reuse", True),
    ("repack", True),
    ("split_experts", False),
    ("experts_active", 0),
    ("experts_active_mid", 0),
    ("ram_cap_mib", 0),
    ("moe_promote_crf", 0.0),
    ("hybrid_expert_window_mib", 0),
    ("mtp_draft", 0),
)


def argv(c, marker):
    words = [str(path(c.executable).resolve()), "--model", str(path(c.model).resolve())]
    if marker is not None:
        words.extend(("--cancel-file", marker))
    words.extend(("--ctx", str(c.context)))
    for key in _BASE:
        value = getattr(c, key)
        if value is not None and not (key == "threads" and c.auto_threads and value == 4):
            words.extend(("--" + key.replace("_", "-"), str(value)))
    for key, default in _EXTRA:
        value = getattr(c, key)
        if value == default:
            continue
        name = key.replace("_", "-")
        if type(default) is bool:
            words.append(("--no-" if default else "--") + name)
        else:
            words.extend(("--" + name, str(value)))
            if key == "verify_window":
                words.extend(("--draft-min", str(c.draft_min)))
    if marker is None:
        words.append("--diagnose")
    return words


@dataclass(frozen=True)
class ReplyV1:
    code: int
    payload: bytes


class RunnerV1(Protocol):
    version: int

    def execute(self, args: tuple[str, ...], timeout: float) -> ReplyV1: ...


class ProcessV1:
    version = 1

    def execute(self, args: tuple[str, ...], timeout: float) -> ReplyV1:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        result = subprocess.run(
            args, timeout=timeout, capture_output=True, check=False, shell=False, creationflags=flags
        )
        return ReplyV1(result.returncode, result.stdout)


def require_v1(runner):
    version = getattr(runner, "version", None)
    require(
        type(version) is int and version == 1 and callable(getattr(runner, "execute", None)),
        "unsupported diagnosis runner",
    )


def diagnosis(c, runner, error):
    require_v1(runner)
    try:
        response = runner.execute(tuple(argv(c, None)), c.startup_timeout)
        if not (
            isinstance(response, ReplyV1) and type(response.code) is int and type(response.payload) is bytes
        ):
            raise error("invalid_diagnosis", stage="diagnosis")
        data = json.loads(response.payload)
    except (ValueError, TypeError, RecursionError, OverflowError, OSError, subprocess.TimeoutExpired) as exc:
        raise error("model_diagnosis_failed", stage="diagnosis") from exc
    if not isinstance(data, dict):
        raise error("invalid_diagnosis", stage="diagnosis")
    if response.code or data.get("event") != "diagnosis":
        reason = data.get("reason")
        if not isinstance(reason, str) or not reason:
            reason = "diagnosis_unavailable"
        raise error(reason, stage="diagnosis", exit_code=response.code)
    selected = data.get("selection")
    if not isinstance(selected, dict):
        raise error("invalid_diagnosis", stage="diagnosis")
    return selected


def _cpu(row):
    return (
        isinstance(row, dict)
        and row.get("backend") == "CPU"
        and row.get("repack") is False
        and row.get("weight_only") in ("fused", "reference")
    )


def strict(plan):
    return (
        _cpu(plan)
        and plan.get("activation_policy") == "f32_weight_dot"
        and plan.get("k_cache") == plan.get("v_cache") == "f32"
    )


def mismatch(row, c, plan):
    if not (
        _cpu(row)
        and isinstance(plan, dict)
        and type(row.get("flow_protocol")) is int
        and row["flow_protocol"] == 2
        and row["weight_only"] == plan.get("weight_only")
        and row.get("requested_k_cache") == row.get("requested_v_cache") == "f32"
    ):
        return "wrong_worker_or_precision"
    for key in ("expert_window_mib", "dense_window_mib"):
        amount = row.get(key, 0)
        if type(amount) is not int or amount != getattr(c, key):
            return "wrong_" + key
    return None
