"""Multi-instance Department Mode: DAG workflow orchestrator, shared memory & resource-gated pool.

Allows running sequential and parallel hierarchies of specialized model roles sharing a single
O(1)-VRAM ``NexusMemory`` + blackboard while automatically capping concurrent model instances to
what live host RAM and GPU VRAM can safely hold without crashing the machine.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable
import uuid


MIN_SAFE_RAM_RESERVE_MIB = 2048
MIN_SAFE_VRAM_RESERVE_MIB = 1024

CLOUD_PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "openai": {"label": "OpenAI", "base_url": "https://api.openai.com/v1", "default_model": "gpt-4o-mini"},
    "deepseek": {"label": "DeepSeek", "base_url": "https://api.deepseek.com/v1", "default_model": "deepseek-chat"},
    "openrouter": {"label": "OpenRouter", "base_url": "https://openrouter.ai/api/v1", "default_model": "openai/gpt-4o-mini"},
    "groq": {"label": "Groq", "base_url": "https://api.groq.com/openai/v1", "default_model": "llama-3.3-70b-versatile"},
    "gemini": {"label": "Google Gemini (OpenAI API)", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai", "default_model": "gemini-2.5-flash"},
    "custom": {"label": "Свой OpenAI-совместимый API", "base_url": "", "default_model": ""},
}


@dataclass
class DepartmentNode:
    """Single role/agent unit inside a Department execution graph."""

    id: str
    name: str
    role: str = ""
    instructions: str = ""
    model_scope: str = "local"  # "local" | "cloud"
    model_key: str = "default"
    cloud_provider: str = ""
    cloud_base_url: str = ""
    cloud_model_id: str = ""
    cloud_api_key: str = ""
    use_shared_memory: bool = True
    write_shared_memory: bool = True
    allow_tools: bool = False
    max_tokens: int = 512
    temperature: float = 0.2
    x: int = 80
    y: int = 80
    auto_continue: bool = True
    max_continuations: int = 2

    @property
    def is_cloud(self) -> bool:
        return self.model_scope == "cloud" or self.model_key.startswith("cloud:")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DepartmentNode":
        nid = str(raw.get("id") or f"node_{uuid.uuid4().hex[:6]}").strip()
        scope = str(raw.get("model_scope") or "local").strip().lower()
        if scope not in ("local", "cloud"):
            scope = "local"
        return cls(
            id=nid,
            name=str(raw.get("name") or nid),
            role=str(raw.get("role") or ""),
            instructions=str(raw.get("instructions") or ""),
            model_scope=scope,
            model_key=str(raw.get("model_key") or ("cloud:direct" if scope == "cloud" else "default")),
            cloud_provider=str(raw.get("cloud_provider") or ""),
            cloud_base_url=str(raw.get("cloud_base_url") or ""),
            cloud_model_id=str(raw.get("cloud_model_id") or ""),
            cloud_api_key=str(raw.get("cloud_api_key") or ""),
            use_shared_memory=bool(raw.get("use_shared_memory", True)),
            write_shared_memory=bool(raw.get("write_shared_memory", True)),
            allow_tools=bool(raw.get("allow_tools", False)),
            max_tokens=max(32, int(raw.get("max_tokens", 512) or 512)),
            temperature=max(0.0, min(2.0, float(raw.get("temperature", 0.2)))),
            x=int(raw.get("x", 80) or 80),
            y=int(raw.get("y", 80) or 80),
            auto_continue=bool(raw.get("auto_continue", True)),
            max_continuations=max(
                0,
                min(6, int(raw.get("max_continuations", 2) if raw.get("max_continuations") is not None else 2)),
            ),
        )


@dataclass
class DepartmentEdge:
    """Directed dependency edge ``source -> target`` inside a Department DAG."""

    source: str
    target: str
    label: str = ""
    condition: str = "always"  # "always" | "on_success"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DepartmentEdge":
        cond = str(raw.get("condition") or "always").strip().lower()
        if cond not in ("always", "on_success"):
            cond = "always"
        return cls(
            source=str(raw.get("source") or "").strip(),
            target=str(raw.get("target") or "").strip(),
            label=str(raw.get("label") or ""),
            condition=cond,
        )


@dataclass
class DepartmentGraph:
    """Directed acyclic graph (DAG) defining sequential & parallel Department hierarchy."""

    id: str
    name: str
    description: str = ""
    nodes: list[DepartmentNode] = field(default_factory=list)
    edges: list[DepartmentEdge] = field(default_factory=list)
    max_parallel_instances: int = 2
    shared_memory_enabled: bool = True

    def node_map(self) -> dict[str, DepartmentNode]:
        return {n.id: n for n in self.nodes}

    def validate(self) -> None:
        if not self.nodes:
            raise ValueError("DepartmentGraph must contain at least one node")
        seen: set[str] = set()
        for n in self.nodes:
            if not n.id:
                raise ValueError("DepartmentNode id must be non-empty")
            if n.id in seen:
                raise ValueError(f"Duplicate node id: {n.id}")
            seen.add(n.id)
        for e in self.edges:
            if e.source not in seen or e.target not in seen:
                raise ValueError(f"Edge references unknown node: {e.source} -> {e.target}")
            if e.source == e.target:
                raise ValueError(f"Self-loop is not allowed on node: {e.source}")
        # Cycle check via Kahn's algorithm
        self.execution_waves()

    def execution_waves(self) -> list[list[str]]:
        """Return topological waves: nodes inside a wave have no mutual dependencies (parallelizable)."""
        ids = [n.id for n in self.nodes]
        indeg: dict[str, int] = {nid: 0 for nid in ids}
        adj: dict[str, list[str]] = {nid: [] for nid in ids}
        seen_edges: set[tuple[str, str]] = set()
        for e in self.edges:
            pair = (e.source, e.target)
            if pair in seen_edges:
                continue
            seen_edges.add(pair)
            if e.source in adj and e.target in indeg:
                adj[e.source].append(e.target)
                indeg[e.target] += 1

        waves: list[list[str]] = []
        ready = [nid for nid in ids if indeg[nid] == 0]
        visited = 0
        while ready:
            waves.append(ready)
            visited += len(ready)
            nxt: list[str] = []
            for u in ready:
                for v in adj[u]:
                    indeg[v] -= 1
                    if indeg[v] == 0:
                        nxt.append(v)
            ready = nxt

        if visited != len(ids):
            cyc = [nid for nid, d in indeg.items() if d > 0]
            raise ValueError(f"Cycle detected in DepartmentGraph involving nodes: {', '.join(cyc)}")
        return waves

    def terminal_nodes(self) -> list[str]:
        has_out = {e.source for e in self.edges}
        return [n.id for n in self.nodes if n.id not in has_out]

    def to_dict(self) -> dict[str, Any]:
        waves: list[list[str]] = []
        valid = True
        error = ""
        try:
            self.validate()
            waves = self.execution_waves()
        except ValueError as exc:
            valid = False
            error = str(exc)
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "max_parallel_instances": max(1, int(self.max_parallel_instances)),
            "shared_memory_enabled": bool(self.shared_memory_enabled),
            "waves": waves,
            "valid": valid,
            "error": error,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DepartmentGraph":
        gid = str(raw.get("id") or f"dept_{uuid.uuid4().hex[:6]}").strip()
        return cls(
            id=gid,
            name=str(raw.get("name") or "Новый отдел"),
            description=str(raw.get("description") or ""),
            nodes=[DepartmentNode.from_dict(n) for n in (raw.get("nodes") or [])],
            edges=[DepartmentEdge.from_dict(e) for e in (raw.get("edges") or [])],
            max_parallel_instances=max(1, min(8, int(raw.get("max_parallel_instances", 2) or 2))),
            shared_memory_enabled=bool(raw.get("shared_memory_enabled", True)),
        )


@dataclass(frozen=True)
class ResourceBudget:
    """Live hardware capacity assessment for safe multi-instance execution."""

    total_ram_mib: int
    avail_ram_mib: int
    total_vram_mib: int
    free_vram_mib: int
    instance_ram_mib: int
    instance_vram_mib: int
    ram_reserve_mib: int
    vram_reserve_mib: int
    ram_slots: int
    vram_slots: int
    requested_max: int
    safe_instances: int
    is_remote: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _probe_host_memory() -> tuple[int, int, int, int]:
    """Return ``(total_ram_mib, avail_ram_mib, total_vram_mib, free_vram_mib)`` without crashing."""
    total_ram = 16384
    avail_ram = 8192
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        total_ram = int(vm.total // (1024 * 1024))
        avail_ram = int(vm.available // (1024 * 1024))
    except Exception:
        pass

    total_vram = 0
    free_vram = 0
    try:
        from ..native_metrics import nvidia as _nv

        nv = _nv()
        if nv:
            total_vram = int(nv.get("total_mib") or 0)
            free_vram = int(nv.get("free_mib") or 0)
    except Exception:
        pass
    return total_ram, avail_ram, total_vram, free_vram


def estimate_safe_instances(
    *,
    requested_max: int = 2,
    instance_ram_mib: int = 3584,
    instance_vram_mib: int = 3072,
    ram_reserve_mib: int = MIN_SAFE_RAM_RESERVE_MIB,
    vram_reserve_mib: int = MIN_SAFE_VRAM_RESERVE_MIB,
    is_remote: bool = False,
    avail_ram_mib: int | None = None,
    total_ram_mib: int | None = None,
    free_vram_mib: int | None = None,
    total_vram_mib: int | None = None,
) -> ResourceBudget:
    """Compute safe parallel local instances while ALWAYS preserving >= 2 GiB RAM and >= 1 GiB VRAM free."""
    req = max(1, min(8, int(requested_max)))
    eff_ram_res = max(MIN_SAFE_RAM_RESERVE_MIB, int(ram_reserve_mib))
    eff_vram_res = max(MIN_SAFE_VRAM_RESERVE_MIB, int(vram_reserve_mib))
    t_ram, a_ram, t_vram, f_vram = _probe_host_memory()
    if total_ram_mib is not None:
        t_ram = int(total_ram_mib)
    if avail_ram_mib is not None:
        a_ram = int(avail_ram_mib)
    if total_vram_mib is not None:
        t_vram = int(total_vram_mib)
    if free_vram_mib is not None:
        f_vram = int(free_vram_mib)

    if is_remote:
        return ResourceBudget(
            total_ram_mib=t_ram,
            avail_ram_mib=a_ram,
            total_vram_mib=t_vram,
            free_vram_mib=f_vram,
            instance_ram_mib=0,
            instance_vram_mib=0,
            ram_reserve_mib=eff_ram_res,
            vram_reserve_mib=eff_vram_res,
            ram_slots=req,
            vram_slots=req,
            requested_max=req,
            safe_instances=req,
            is_remote=True,
            reason=f"Глобальный/облачный API: локальная RAM/VRAM не расходуется, доступно до {req} паралл. слотов.",
        )

    per_ram = max(512, int(instance_ram_mib))
    per_vram = max(0, int(instance_vram_mib))
    ram_slots = max(0, (a_ram - eff_ram_res) // per_ram)
    if per_vram > 0:
        vram_slots = max(0, (f_vram - eff_vram_res) // per_vram) if t_vram > 0 else 0
    else:
        vram_slots = req

    # Always allow at least 1 active instance; scale up to 2..req ONLY when >= 2 GiB RAM & >= 1 GiB VRAM remain free.
    safe = max(1, min(req, ram_slots, vram_slots))
    if safe >= req:
        reason = (
            f"Ресурсов достаточно для {safe} параллельных локальных экземпляров "
            f"(свободно {a_ram / 1024:.1f} GiB RAM, {f_vram / 1024:.1f} GiB VRAM; "
            f"защитный резерв ≥{eff_ram_res / 1024:.1f} GiB RAM / ≥{eff_vram_res / 1024:.1f} GiB VRAM)."
        )
    else:
        bottleneck = "VRAM" if (per_vram > 0 and vram_slots < ram_slots) else "RAM"
        reason = (
            f"Защита по {bottleneck}: безопасно {safe} из {req} лок. слотов "
            f"(свободно {a_ram / 1024:.1f} GiB RAM / {f_vram / 1024:.1f} GiB VRAM; "
            f"неснижаемый резерв ≥{eff_ram_res / 1024:.1f} GiB RAM и ≥{eff_vram_res / 1024:.1f} GiB VRAM)."
        )
    return ResourceBudget(
        total_ram_mib=t_ram,
        avail_ram_mib=a_ram,
        total_vram_mib=t_vram,
        free_vram_mib=f_vram,
        instance_ram_mib=per_ram,
        instance_vram_mib=per_vram,
        ram_reserve_mib=eff_ram_res,
        vram_reserve_mib=eff_vram_res,
        ram_slots=ram_slots,
        vram_slots=vram_slots,
        requested_max=req,
        safe_instances=safe,
        is_remote=False,
        reason=reason,
    )


def check_runtime_headroom(
    *,
    need_ram_mib: int = 3584,
    need_vram_mib: int = 3072,
    ram_reserve_mib: int = MIN_SAFE_RAM_RESERVE_MIB,
    vram_reserve_mib: int = MIN_SAFE_VRAM_RESERVE_MIB,
    probe_fn: Callable[[], tuple[int, int, int, int]] | None = None,
) -> tuple[bool, str]:
    """Live runtime check before spawning an extra local model worker (guarantees >=2 GiB RAM & >=1 GiB VRAM)."""
    eff_ram_res = max(MIN_SAFE_RAM_RESERVE_MIB, int(ram_reserve_mib))
    eff_vram_res = max(MIN_SAFE_VRAM_RESERVE_MIB, int(vram_reserve_mib))
    _, a_ram, t_vram, f_vram = (probe_fn or _probe_host_memory)()
    if a_ram - int(need_ram_mib) < eff_ram_res:
        return (
            False,
            f"RAM guard: свободно {a_ram / 1024:.1f} GiB, требуется {need_ram_mib / 1024:.1f} GiB + резерв {eff_ram_res / 1024:.1f} GiB",
        )
    if int(need_vram_mib) > 0 and t_vram > 0 and (f_vram - int(need_vram_mib) < eff_vram_res):
        return (
            False,
            f"VRAM guard: свободно {f_vram / 1024:.1f} GiB, требуется {need_vram_mib / 1024:.1f} GiB + резерв {eff_vram_res / 1024:.1f} GiB",
        )
    return True, "ok"


def compute_slot_ram_cap_mib(
    avail_ram_mib: int | None = None,
    effective_workers: int = 1,
    *,
    ram_reserve_mib: int = MIN_SAFE_RAM_RESERVE_MIB,
    min_cap_mib: int = 2560,
    max_cap_mib: int = 6144,
    overhead_per_slot_mib: int = 512,
) -> int:
    """Choose a per-slot RAM cap that avoids VirtualUnlock thrashing while preserving >=2 GiB RAM free."""
    eff_res = max(MIN_SAFE_RAM_RESERVE_MIB, int(ram_reserve_mib))
    workers = max(1, int(effective_workers))
    if avail_ram_mib is None:
        _, avail, _, _ = _probe_host_memory()
    else:
        avail = int(avail_ram_mib)
    usable = max(0, avail - eff_res - workers * max(0, int(overhead_per_slot_mib)))
    per_slot = usable // workers
    aligned = (per_slot // 256) * 256
    lo = max(1536, int(min_cap_mib))
    hi = max(lo, int(max_cap_mib))
    if aligned >= lo:
        return min(hi, aligned)
    return max(1536, aligned)


def recommended_department_timeout(max_tokens: int, max_continuations: int = 2) -> float:
    """Return safe request timeout (seconds) for long / auto-continued Department code-gen turns."""
    total_budget = max(64, int(max_tokens)) * (1 + max(0, int(max_continuations)))
    return float(max(420.0, min(1800.0, round(120.0 + total_budget * 0.16, 1))))


def _trim_continuation_overlap(existing: str, addition: str, *, max_check: int = 160) -> str:
    """Strip accidental duplicate prefix at a text-fallback continuation seam."""
    if not existing or not addition:
        return addition
    tail = existing[-max_check:]
    lim = min(len(tail), len(addition))
    for k in range(lim, 7, -1):
        if tail.endswith(addition[:k]):
            return addition[k:]
    return addition


def generate_with_auto_continue(
    session: Any,
    user_prompt: str,
    *,
    system_prompt: str = "",
    max_tokens: int = 1024,
    reasoning_effort: str = "off",
    auto_continue: bool = True,
    max_continuations: int = 2,
    cache: bool = True,
    on_token: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Run native session.generate with context-fit guard & zero-prefill KV/SSM auto-continuation."""
    chunk_tokens = max(32, int(max_tokens))
    cfg = getattr(session, "config", None)
    ctx_limit = int(getattr(cfg, "context", 0) or 0)
    eff_user_prompt = user_prompt

    # Proactive context-fit guard: prevent context_exceeded on multi-parent DAG waves while preserving contracts
    if ctx_limit >= 512:
        min_out_reserve = min(chunk_tokens, max(256, ctx_limit // 3))
        max_prompt_tokens = max(256, ctx_limit - min_out_reserve - 64)
        # Conservative ~2.05 chars/token budget for mixed Cyrillic + code punctuation
        max_total_chars = int(max_prompt_tokens * 2.05)
        avail_user_chars = max(512, max_total_chars - len(system_prompt))
        if len(eff_user_prompt) > avail_user_chars:
            eff_user_prompt = _compact_upstream_output(eff_user_prompt, max_chars=avail_user_chars)

    try:
        res = session.generate(
            eff_user_prompt,
            max_tokens=chunk_tokens,
            chat=True,
            system=system_prompt,
            reasoning_effort=reasoning_effort,
            reset=True,
            reuse=True,
            cache=cache,
            on_token=on_token,
        )
    except Exception as exc:
        if "context_exceeded" not in str(exc).lower() or len(eff_user_prompt) <= 600:
            raise
        # One-shot compaction fallback if dense code punctuation still crossed context window
        eff_user_prompt = _compact_upstream_output(eff_user_prompt, max_chars=max(512, int(len(eff_user_prompt) * 0.62)))
        res = session.generate(
            eff_user_prompt,
            max_tokens=chunk_tokens,
            chat=True,
            system=system_prompt,
            reasoning_effort=reasoning_effort,
            reset=True,
            reuse=True,
            cache=False,
            on_token=on_token,
        )

    parts: list[str] = [str(res.get("output") or "")]
    input_tokens = int(res.get("input_tokens") or 0)
    total_gen = int(res.get("generated_tokens") or 0)
    total_decode_ms = float(res.get("decode_ms") or 0.0)
    first_ttft_ms = float(res.get("ttft_ms") or 0.0)
    peak_ws = int(res.get("host_peak_ws_bytes") or 0)
    finish = str(res.get("finish_reason") or "stop")
    rounds = 0
    kv_continue_used = False

    ready = getattr(session, "ready", None)
    can_kv_continue = bool(
        getattr(cfg, "reuse", True)
        and isinstance(ready, dict)
        and ready.get("kv_continue_v1") is True
    )
    max_cont = max(0, int(max_continuations)) if auto_continue else 0

    while finish == "length" and rounds < max_cont:
        if cancel_event is not None and cancel_event.is_set():
            break
        next_max = chunk_tokens
        if ctx_limit > 0:
            ctx_rem = ctx_limit - (input_tokens + total_gen) - 24
            if ctx_rem < 32:
                break
            next_max = min(chunk_tokens, ctx_rem)
        rounds += 1
        if can_kv_continue:
            nxt = session.generate(
                eff_user_prompt,
                max_tokens=next_max,
                chat=True,
                system=system_prompt,
                reasoning_effort=reasoning_effort,
                reset=False,
                reuse=True,
                cache=False,
                continue_last=True,
                on_token=on_token,
            )
            kv_continue_used = True
            add = str(nxt.get("output") or "")
        else:
            so_far = "".join(parts)
            cont_prompt = (
                f"{eff_user_prompt}\n\n"
                f"### Уже написанный фрагмент (НЕ повторяй его!)\n{so_far[-1800:]}\n\n"
                "Продолжи строго с места обрыва до логического завершения. Ничего не повторяй заново."
            )
            nxt = session.generate(
                cont_prompt,
                max_tokens=next_max,
                chat=True,
                system=system_prompt,
                reasoning_effort=reasoning_effort,
                reset=True,
                reuse=False,
                cache=False,
                on_token=on_token,
            )
            add = _trim_continuation_overlap(so_far, str(nxt.get("output") or ""))

        if add:
            parts.append(add)
        gen_delta = int(nxt.get("generated_tokens") or 0)
        total_gen += gen_delta
        total_decode_ms += float(nxt.get("decode_ms") or 0.0)
        peak_ws = max(peak_ws, int(nxt.get("host_peak_ws_bytes") or 0))
        finish = str(nxt.get("finish_reason") or "stop")
        if gen_delta == 0:
            break

    tps = round((total_gen - 1) / (total_decode_ms / 1000.0), 2) if (total_gen >= 2 and total_decode_ms > 0) else 0.0
    return {
        "output": "".join(parts),
        "metrics": {
            "tps": tps,
            "ttft_ms": round(first_ttft_ms, 1),
            "generated_tokens": total_gen,
            "input_tokens": input_tokens,
            "peak_ws_gib": round(peak_ws / (1024**3), 2),
            "finish_reason": finish,
            "continuations_used": rounds,
            "kv_continue_used": kv_continue_used,
            "backend": "nexus-native",
            "model_scope": "local",
        },
    }


_RE_HTML_ID = re.compile(r"""\bid\s*=\s*["']([A-Za-z_][\w-]*)["']""")
_RE_HTML_CLASS = re.compile(r"""\bclass\s*=\s*["']([^"']+)["']""")
_RE_VALID_CLASS = re.compile(r"^[A-Za-z_][\w-]*$")
_RE_JS_GLOBAL = re.compile(r"""\b(?:window|globalThis)\.([A-Za-z_$][\w$]*)\s*=""")
_RE_JS_FUNC = re.compile(r"""^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_$][\w$]*)""", re.MULTILINE)
_RE_JS_CONST = re.compile(r"""^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=""", re.MULTILINE)
_RE_DATA_KEY = re.compile(r"""(?:^|[\{,\s])["']?([A-Za-z_][\w]{1,28})["']?\s*:\s*(?:["'\[\{0-9]|true\b|false\b|null\b)""")
_RE_CSS_SEL = re.compile(r"""(?:^|[\s,}])([#.][A-Za-z_][\w-]*)(?=[\s,:{.#\[])""", re.MULTILINE)
_RE_HEX_COLOR = re.compile(r"^#[0-9a-fA-F]{3,8}$")
_RE_PY_SYM = re.compile(r"""^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)""", re.MULTILINE)

_CONTRACT_NOISE_KEYS = frozenset(
    {
        "http",
        "https",
        "color",
        "background",
        "display",
        "padding",
        "margin",
        "border",
        "width",
        "height",
        "position",
        "font",
        "flex",
        "grid",
        "gap",
        "top",
        "left",
        "right",
        "bottom",
        "opacity",
        "cursor",
        "overflow",
        "transition",
        "transform",
        "content",
        "outline",
        "inset",
        "align",
        "justify",
        "stroke",
        "fill",
    }
)


def _dedupe_cap(items: list[str], limit: int) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for it in items:
        if it not in seen:
            seen.add(it)
            out.append(it)
            if len(out) >= limit:
                break
    return out


def extract_artifact_contract(text: str) -> dict[str, list[str]]:
    """Extract cross-node interface contract (HTML #ids/.classes, JS globals/fields, CSS selectors, Python defs)."""
    src = (text or "").strip()
    if not src:
        return {}
    # Bound regex scan window to 32 KiB (head 24 KiB + tail 8 KiB) for strict O(1) latency on huge outputs
    if len(src) > 32768:
        src = src[:24576] + "\n" + src[-8192:]
    contract: dict[str, list[str]] = {}

    html_ids = _dedupe_cap([f"#{m}" for m in _RE_HTML_ID.findall(src)], 36)
    if html_ids:
        contract["html_ids"] = html_ids

    raw_classes: list[str] = []
    for grp in _RE_HTML_CLASS.findall(src):
        for tok in grp.split():
            if _RE_VALID_CLASS.match(tok):
                raw_classes.append(f".{tok}")
    html_classes = _dedupe_cap(raw_classes, 44)
    if html_classes:
        contract["html_classes"] = html_classes

    js_syms: list[str] = []
    for m in _RE_JS_GLOBAL.findall(src):
        js_syms.append(f"window.{m}")
    for m in _RE_JS_FUNC.findall(src):
        js_syms.append(f"{m}()")
    for m in _RE_JS_CONST.findall(src):
        if m.isupper() or len(m) >= 4:
            js_syms.append(m)
    js_symbols = _dedupe_cap(js_syms, 28)
    if js_symbols:
        contract["js_symbols"] = js_symbols

    # Only collect data keys when JS/JSON object structure is present (avoids false positives on plain CSS/prose)
    if "{" in src and (":" in src) and (
        bool(js_symbols) or ("[" in src and "]" in src) or ('":' in src) or ("':" in src)
    ):
        dkeys = [k for k in _RE_DATA_KEY.findall(src) if k.lower() not in _CONTRACT_NOISE_KEYS]
        data_keys = _dedupe_cap(dkeys, 28)
        if data_keys:
            contract["data_keys"] = data_keys

    if "{" in src and (":" in src) and (";" in src):
        css_sels = [s for s in _RE_CSS_SEL.findall(src) if not _RE_HEX_COLOR.match(s)]
        css_selectors = _dedupe_cap(css_sels, 36)
        if css_selectors and not (html_ids and "<style" not in src.lower()):
            contract["css_selectors"] = css_selectors

    py_symbols = _dedupe_cap(_RE_PY_SYM.findall(src), 28)
    if py_symbols:
        contract["py_symbols"] = py_symbols

    return contract


def format_artifact_contract(contract: dict[str, list[str]], *, max_chars: int = 900) -> str:
    """Format an extracted artifact contract into a compact prompt header for downstream nodes."""
    if not contract:
        return ""
    labels = (
        ("html_ids", "HTML #id"),
        ("html_classes", "HTML .class"),
        ("js_symbols", "JS символы"),
        ("data_keys", "Поля данных"),
        ("css_selectors", "CSS селекторы"),
        ("py_symbols", "Python символы"),
    )
    lines: list[str] = []
    used = 0
    for key, label in labels:
        vals = contract.get(key)
        if not vals:
            continue
        line = f"- {label}: {', '.join(vals)}"
        if used + len(line) > max_chars and lines:
            rem = max(0, max_chars - used - 4)
            if rem > len(label) + 12:
                lines.append(line[:rem].rstrip(", ") + "...")
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines)


def _compact_upstream_output(text: str, *, max_chars: int = 3600) -> str:
    """Bound large upstream artifacts while keeping both opening declarations and closing structure."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    head_len = int(max_chars * 0.62)
    tail_len = max(200, max_chars - head_len - 80)
    omitted = max(0, len(text) - head_len - tail_len)
    return f"{text[:head_len].rstrip()}\n\n... [сжато {omitted} символов; точные имена см. в Авто-контракте выше] ...\n\n{text[-tail_len:].lstrip()}"


class SharedDepartmentMemory:
    """Thread-safe shared blackboard + persistent O(1)-VRAM ``NexusMemory`` for all agents in a Department."""

    def __init__(
        self,
        save_dir: str | Path | None = None,
        *,
        namespace: str = "department",
        use_nexus_memory: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self.save_dir = Path(save_dir).resolve() if save_dir is not None else None
        self.namespace = namespace
        self.blackboard: dict[str, Any] = {}
        self.outputs: dict[str, str] = {}
        self._notes: list[dict[str, Any]] = []
        self._mem = None
        if use_nexus_memory:
            from ..memory import NexusMemory

            self._mem = NexusMemory(
                save_dir=self.save_dir,
                namespace=namespace,
                embed_provider="hash_offline",
                use_bpcn=False,
                hot_memory_limit=48,
                chunk_chars=900,
                chunk_overlap=120,
            )

    def put_fact(self, key: str, value: Any) -> None:
        with self._lock:
            self.blackboard[str(key)] = value

    def get_fact(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self.blackboard.get(str(key), default)

    def record(
        self,
        node_id: str,
        node_name: str,
        role: str,
        text: str,
        *,
        run_id: str = "",
    ) -> None:
        cleaned = (text or "").strip()
        if not cleaned:
            return
        with self._lock:
            self.outputs[node_id] = cleaned
            contract = extract_artifact_contract(cleaned)
            if contract:
                self.blackboard[f"contract:{node_id}"] = contract
            entry = {
                "run_id": run_id,
                "node_id": node_id,
                "name": node_name,
                "role": role,
                "snippet": cleaned[:320],
                "ts": time.time(),
            }
            self._notes.append(entry)
            if len(self._notes) > 64:
                self._notes = self._notes[-64:]
            if self._mem is not None:
                header = f"[dept:{run_id or 'live'} | node:{node_id} | {node_name} ({role or node_id})]"
                c_txt = format_artifact_contract(contract, max_chars=500)
                body = f"{c_txt}\n{cleaned[:2300]}" if c_txt else cleaned[:2800]
                self._mem.ingest(f"{header} {body}")

    def recall(
        self,
        query: str,
        *,
        top_k: int = 4,
        max_chars: int = 1600,
        exclude_node_ids: set[str] | None = None,
    ) -> str:
        skip = {str(x) for x in (exclude_node_ids or ()) if x}
        with self._lock:
            parts: list[str] = []
            used = 0
            if self._mem is not None and (query or "").strip():
                hits = self._mem.search_cold(query, top_k=top_k + len(skip), max_chars=max_chars * 2)
                for h in hits:
                    ex = str(h.get("excerpt") or "").strip()
                    if not ex:
                        continue
                    if skip and any(f"| node:{nid} |" in ex for nid in skip):
                        continue
                    line = f"- {ex}"
                    if used + len(line) > max_chars and parts:
                        break
                    parts.append(line)
                    used += len(line) + 1
                    if len(parts) >= top_k:
                        break
            if not parts and self._notes:
                candidates = [n for n in self._notes if n.get("node_id") not in skip]
                for n in candidates[-min(top_k, 4) :]:
                    line = f"- [{n['name']}] {n['snippet']}"
                    if used + len(line) > max_chars and parts:
                        break
                    parts.append(line)
                    used += len(line) + 1
            return "\n".join(parts)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            cold_records = 0
            if self._mem is not None:
                try:
                    st = self._mem.stats()
                    cold_records = int((st.get("tiered_context") or {}).get("cold_records", 0))
                except Exception:
                    cold_records = 0
            return {
                "namespace": self.namespace,
                "save_dir": str(self.save_dir) if self.save_dir else ":memory:",
                "cold_records": cold_records,
                "blackboard_keys": len(self.blackboard),
                "recent_notes": len(self._notes),
            }

    def clear(self) -> None:
        with self._lock:
            self.blackboard.clear()
            self.outputs.clear()
            self._notes.clear()
            if self._mem is not None:
                try:
                    self._mem.tiered.clear()
                except Exception:
                    pass

    def close(self) -> None:
        with self._lock:
            if self._mem is not None:
                try:
                    self._mem.close()
                except Exception:
                    pass
                self._mem = None


class ModelInstancePool:
    """Bounded multi-instance worker pool reusing warm model workers with live RAM/VRAM guard."""

    def __init__(
        self,
        *,
        max_instances: int,
        factory: Callable[[int, str], Any],
        closer: Callable[[Any], None] | None = None,
        can_spawn_fn: Callable[[str], tuple[bool, str]] | None = None,
    ) -> None:
        self.max_instances = max(1, int(max_instances))
        self._factory = factory
        self._closer = closer
        self._can_spawn_fn = can_spawn_fn
        self._sem = threading.Semaphore(self.max_instances)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._idle_by_key: dict[str, deque[tuple[int, Any]]] = {}
        self._next_slot_id = 1
        self._active_count = 0
        self._spawning_count = 0
        self._closed = False

    def _total_idle_locked(self) -> int:
        return sum(len(q) for q in self._idle_by_key.values())

    def _evict_one_idle_locked(self) -> Any | None:
        for key, q in list(self._idle_by_key.items()):
            if q:
                _, worker = q.popleft()
                if not q:
                    self._idle_by_key.pop(key, None)
                return worker
        return None

    def _close_quietly(self, worker: Any) -> None:
        if worker is not None and self._closer is not None:
            try:
                self._closer(worker)
            except Exception:
                pass

    def acquire(self, model_key: str) -> tuple[int, Any]:
        self._sem.acquire()
        try:
            while True:
                evicted = None
                with self._cond:
                    if self._closed:
                        raise RuntimeError("ModelInstancePool is closed")
                    q = self._idle_by_key.get(model_key)
                    if q:
                        slot_id, worker = q.popleft()
                        if not q:
                            self._idle_by_key.pop(model_key, None)
                        self._active_count += 1
                        return slot_id, worker

                    # Check live RAM/VRAM safety headroom before spawning an additional local worker
                    total_slots = self._active_count + self._total_idle_locked() + self._spawning_count
                    need_evict = total_slots >= self.max_instances
                    if need_evict and self._total_idle_locked() == 0 and self._spawning_count > 0:
                        # A background prewarm slot is finishing right now — wait briefly to reuse it!
                        self._cond.wait(timeout=0.5)
                        continue
                    if not need_evict and self._can_spawn_fn is not None and total_slots >= 1:
                        ok_spawn, _ = self._can_spawn_fn(model_key)
                        if not ok_spawn:
                            if self._total_idle_locked() > 0:
                                need_evict = True
                            elif self._active_count > 0 or self._spawning_count > 0:
                                # Wait for an active local instance to finish instead of violating the 2 GiB RAM / 1 GiB VRAM floor!
                                self._cond.wait(timeout=1.5)
                                continue

                    if need_evict:
                        evicted = self._evict_one_idle_locked()

                    slot_id = self._next_slot_id
                    self._next_slot_id += 1
                    self._active_count += 1
                    break

            self._close_quietly(evicted)
            try:
                worker = self._factory(slot_id, model_key)
                return slot_id, worker
            except Exception:
                with self._cond:
                    self._active_count = max(0, self._active_count - 1)
                    self._cond.notify_all()
                raise
        except Exception:
            self._sem.release()
            raise

    def release(self, model_key: str, slot_id: int, worker: Any, *, healthy: bool = True) -> None:
        should_close = False
        with self._cond:
            self._active_count = max(0, self._active_count - 1)
            if self._closed or not healthy:
                should_close = True
            else:
                self._idle_by_key.setdefault(model_key, deque()).append((slot_id, worker))
            self._cond.notify_all()
        self._sem.release()
        if should_close:
            self._close_quietly(worker)

    def prewarm_async(self, model_key: str, target_slots: int = 2) -> list[threading.Thread]:
        """Pre-warm additional idle worker slots in background (strictly gated by RAM/VRAM guard)."""
        goal = min(max(1, int(target_slots)), self.max_instances)
        threads: list[threading.Thread] = []

        def _warm_one(slot_id: int) -> None:
            worker = None
            try:
                worker = self._factory(slot_id, model_key)
            except Exception:
                worker = None
            should_close = False
            with self._cond:
                self._spawning_count = max(0, self._spawning_count - 1)
                if worker is not None:
                    if self._closed or (self._active_count + self._total_idle_locked()) >= self.max_instances:
                        should_close = True
                    else:
                        self._idle_by_key.setdefault(model_key, deque()).append((slot_id, worker))
                self._cond.notify_all()
            if should_close:
                self._close_quietly(worker)

        with self._cond:
            if self._closed:
                return threads
            while (self._active_count + self._total_idle_locked() + self._spawning_count) < goal:
                total_now = self._active_count + self._total_idle_locked() + self._spawning_count
                if self._can_spawn_fn is not None and total_now >= 1:
                    ok_spawn, _ = self._can_spawn_fn(model_key)
                    if not ok_spawn:
                        break
                slot_id = self._next_slot_id
                self._next_slot_id += 1
                self._spawning_count += 1
                t = threading.Thread(target=_warm_one, args=(slot_id,), daemon=True, name=f"nexus-prewarm-{slot_id}")
                t.start()
                threads.append(t)
        return threads

    def close_all(self) -> None:
        to_close: list[Any] = []
        with self._cond:
            self._closed = True
            for q in self._idle_by_key.values():
                while q:
                    _, w = q.popleft()
                    to_close.append(w)
            self._idle_by_key.clear()
            self._cond.notify_all()
        for w in to_close:
            self._close_quietly(w)


@dataclass
class NodeExecutionResult:
    """Outcome of a single node inside a Department run."""

    node_id: str
    name: str
    role: str
    status: str  # "done" | "error" | "skipped" | "cancelled"
    output: str = ""
    error: str = ""
    slot_id: int = 0
    wave: int = 0
    duration_ms: float = 0.0
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DepartmentRunResult:
    """Complete result of a Department DAG execution."""

    run_id: str
    graph_id: str
    graph_name: str
    task: str
    status: str  # "done" | "partial" | "error" | "cancelled"
    effective_workers: int
    waves: list[list[str]]
    node_results: dict[str, NodeExecutionResult]
    final_output: str
    duration_ms: float
    memory_stats: dict[str, Any] = field(default_factory=dict)
    resource_budget: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "graph_id": self.graph_id,
            "graph_name": self.graph_name,
            "task": self.task,
            "status": self.status,
            "effective_workers": self.effective_workers,
            "waves": self.waves,
            "node_results": {k: v.to_dict() for k, v in self.node_results.items()},
            "final_output": self.final_output,
            "duration_ms": self.duration_ms,
            "memory_stats": self.memory_stats,
            "resource_budget": self.resource_budget,
        }


def _build_node_prompts(
    node: DepartmentNode,
    task: str,
    upstream_results: list[tuple[DepartmentNode, NodeExecutionResult]],
    shared_recall: str,
    *,
    upstream_contracts: dict[str, dict[str, list[str]]] | None = None,
    max_total_upstream_chars: int = 2800,
) -> tuple[str, str]:
    """Assemble focused system & user prompts with upstream contracts, bounded total budget & shared memory."""
    role_hdr = f" ({node.role})" if node.role else ""
    instructions = (node.instructions or "").strip()
    # Support explicit {{node_id}} interpolation inside node instructions
    for parent_node, parent_res in upstream_results:
        instructions = instructions.replace(f"{{{{{parent_node.id}}}}}", parent_res.output)

    sys_parts = [
        f"Ты участник отдела Nexus: **{node.name}**{role_hdr}.",
        "Выполни строго свою часть работы чётко, конкретно и без воды, опираясь на задачу, контракты предыдущих этапов и общую память отдела.",
    ]
    if instructions:
        sys_parts.append(f"Инструкции роли:\n{instructions}")
    system_prompt = "\n\n".join(sys_parts)

    user_parts = [f"### Общая задача отдела\n{task.strip()}"]
    if upstream_results:
        blocks = []
        contracts_map = upstream_contracts or {}
        per_parent_cap = max(650, int(max_total_upstream_chars) // max(1, len(upstream_results)))
        for parent_node, parent_res in upstream_results:
            p_role = f" ({parent_node.role})" if parent_node.role else ""
            contract = contracts_map.get(parent_node.id)
            if contract is None:
                contract = extract_artifact_contract(parent_res.output)
            contract_txt = format_artifact_contract(contract, max_chars=650)
            body = _compact_upstream_output(parent_res.output, max_chars=per_parent_cap)
            if contract_txt:
                blocks.append(
                    f"#### От «{parent_node.name}»{p_role} [{parent_node.id}]\n"
                    f"[Авто-контракт артефакта — используй строго эти ID, классы, ключи и имена]\n{contract_txt}\n\n"
                    f"{body}"
                )
            else:
                blocks.append(f"#### От «{parent_node.name}»{p_role} [{parent_node.id}]\n{body}")
        user_parts.append("### Входные результаты предыдущих узлов\n" + "\n\n".join(blocks))
    if shared_recall:
        user_parts.append(f"### Общая память отдела (NexusMemory)\n{shared_recall}")
    user_parts.append(f"### Твой вклад ({node.name})\nВыполни инструкции своей роли и выдай структурированный результат.")
    return system_prompt, "\n\n".join(user_parts)


class DepartmentRunner:
    """Event-driven DAG scheduler running parallel & sequential Department nodes with shared memory."""

    def run(
        self,
        graph: DepartmentGraph,
        task: str,
        *,
        executor_fn: Callable[[DepartmentNode, str, str, int, dict[str, Any]], dict[str, Any] | str],
        shared_memory: SharedDepartmentMemory | None = None,
        max_workers: int | None = None,
        resource_budget: ResourceBudget | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> DepartmentRunResult:
        graph.validate()
        waves = graph.execution_waves()
        wave_of = {nid: w_idx for w_idx, wave in enumerate(waves) for nid in wave}
        nodes_by_id = graph.node_map()

        in_edges: dict[str, list[DepartmentEdge]] = {n.id: [] for n in graph.nodes}
        out_edges: dict[str, list[DepartmentEdge]] = {n.id: [] for n in graph.nodes}
        for e in graph.edges:
            in_edges[e.target].append(e)
            out_edges[e.source].append(e)

        max_wave_width = max((len(w) for w in waves), default=1)
        cap = max_workers if max_workers is not None else graph.max_parallel_instances
        if resource_budget is not None:
            cap = min(cap, resource_budget.safe_instances)
        local_limit = max(1, min(int(cap), max_wave_width))
        cloud_nodes_count = sum(1 for n in graph.nodes if n.is_cloud)
        cloud_limit = min(6, max(1, cloud_nodes_count)) if cloud_nodes_count else 0
        # Cloud employees run concurrently alongside local slots without consuming local RAM/VRAM!
        effective_workers = max(1, min(max_wave_width, local_limit + cloud_limit))

        run_id = uuid.uuid4().hex[:8]
        t_start = time.perf_counter()
        owns_mem = shared_memory is None and graph.shared_memory_enabled
        mem = SharedDepartmentMemory(save_dir=None, namespace=f"dept_{graph.id}") if owns_mem else shared_memory

        def emit(ev: dict[str, Any]) -> None:
            if on_event is not None:
                try:
                    on_event(ev)
                except Exception:
                    pass

        emit(
            {
                "type": "dept_start",
                "run_id": run_id,
                "graph_id": graph.id,
                "graph_name": graph.name,
                "waves": waves,
                "effective_workers": effective_workers,
                "local_workers": local_limit,
                "cloud_workers": cloud_limit,
                "nodes_total": len(graph.nodes),
                "resource_budget": resource_budget.to_dict() if resource_budget else {},
            }
        )

        local_slots: deque[int] = deque(range(1, local_limit + 1))
        cloud_slots: deque[int] = deque(range(101, 101 + max(1, cloud_limit)))
        slot_lock = threading.Lock()
        results: dict[str, NodeExecutionResult] = {}
        remaining_deps = {nid: len({e.source for e in in_edges[nid]}) for nid in nodes_by_id}
        ready_queue: deque[str] = deque(nid for nid in (n.id for n in graph.nodes) if remaining_deps[nid] == 0)

        def _should_skip(nid: str) -> str:
            for e in in_edges[nid]:
                pr = results.get(e.source)
                if pr is None:
                    continue
                if e.condition == "on_success" and pr.status != "done":
                    return f"Узел-источник '{e.source}' завершился со статусом {pr.status}"
                if pr.status == "cancelled":
                    return "Выполнение остановлено"
            return ""

        def _exec_one(nid: str, slot_id: int) -> NodeExecutionResult:
            node = nodes_by_id[nid]
            t0 = time.perf_counter()
            emit(
                {
                    "type": "node_start",
                    "run_id": run_id,
                    "node_id": nid,
                    "name": node.name,
                    "role": node.role,
                    "model_scope": "cloud" if node.is_cloud else "local",
                    "model_key": node.model_key,
                    "slot_id": slot_id,
                    "wave": wave_of[nid],
                }
            )
            try:
                if cancel_event is not None and cancel_event.is_set():
                    return NodeExecutionResult(nid, node.name, node.role, "cancelled", slot_id=slot_id, wave=wave_of[nid])

                upstream_pairs = [
                    (nodes_by_id[e.source], results[e.source])
                    for e in in_edges[nid]
                    if e.source in results and results[e.source].status == "done"
                ]
                shared_recall = ""
                if mem is not None and graph.shared_memory_enabled and node.use_shared_memory:
                    q_text = f"{task} {node.role} {node.instructions[:200]}".strip()
                    direct_ids = {p_node.id for p_node, _ in upstream_pairs}
                    shared_recall = mem.recall(q_text, top_k=3, max_chars=900, exclude_node_ids=direct_ids)

                upstream_contracts: dict[str, dict[str, list[str]]] = {}
                if mem is not None:
                    for p_node, _ in upstream_pairs:
                        c = mem.get_fact(f"contract:{p_node.id}")
                        if isinstance(c, dict) and c:
                            upstream_contracts[p_node.id] = c

                sys_p, usr_p = _build_node_prompts(
                    node,
                    task,
                    upstream_pairs,
                    shared_recall,
                    upstream_contracts=upstream_contracts,
                )
                ctx_info = {
                    "run_id": run_id,
                    "graph_id": graph.id,
                    "wave": wave_of[nid],
                    "upstream": {p.id: r.output for p, r in upstream_pairs},
                    "shared_memory": mem,
                    "cancel_event": cancel_event,
                    "on_delta": lambda tok: emit({"type": "node_delta", "node_id": nid, "content": tok}) if tok else None,
                }
                raw = executor_fn(node, usr_p, sys_p, slot_id, ctx_info)
                if isinstance(raw, dict):
                    out_text = str(raw.get("output") or "")
                    metrics = dict(raw.get("metrics") or {})
                else:
                    out_text = str(raw or "")
                    metrics = {}
                metrics.setdefault("model_scope", "cloud" if node.is_cloud else "local")

                dur_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                if mem is not None and graph.shared_memory_enabled and node.write_shared_memory and out_text.strip():
                    mem.record(nid, node.name, node.role, out_text, run_id=run_id)
                res = NodeExecutionResult(
                    node_id=nid,
                    name=node.name,
                    role=node.role,
                    status="done",
                    output=out_text,
                    slot_id=slot_id,
                    wave=wave_of[nid],
                    duration_ms=dur_ms,
                    metrics=metrics,
                )
                emit({"type": "node_done", "run_id": run_id, **res.to_dict()})
                return res
            except Exception as exc:
                dur_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                res = NodeExecutionResult(
                    node_id=nid,
                    name=node.name,
                    role=node.role,
                    status="error",
                    error=f"{type(exc).__name__}: {exc}",
                    slot_id=slot_id,
                    wave=wave_of[nid],
                    duration_ms=dur_ms,
                )
                emit({"type": "node_error", "run_id": run_id, **res.to_dict()})
                return res
            finally:
                with slot_lock:
                    if node.is_cloud:
                        cloud_slots.append(slot_id)
                    else:
                        local_slots.append(slot_id)

        try:
            with ThreadPoolExecutor(max_workers=effective_workers, thread_name_prefix="nexus-dept") as pool:
                in_flight: dict[Future[NodeExecutionResult], str] = {}

                while ready_queue or in_flight:
                    deferred: list[str] = []
                    while ready_queue and len(in_flight) < effective_workers:
                        nid = ready_queue.popleft()
                        node = nodes_by_id[nid]
                        skip_reason = "Выполнение остановлено" if (cancel_event and cancel_event.is_set()) else _should_skip(nid)
                        if skip_reason:
                            st = "cancelled" if (cancel_event and cancel_event.is_set()) else "skipped"
                            res = NodeExecutionResult(nid, node.name, node.role, st, error=skip_reason, wave=wave_of[nid])
                            results[nid] = res
                            emit({"type": "node_skipped", "run_id": run_id, **res.to_dict()})
                            for oe in out_edges[nid]:
                                remaining_deps[oe.target] -= 1
                                if remaining_deps[oe.target] == 0:
                                    ready_queue.append(oe.target)
                            continue
                        with slot_lock:
                            q_slots = cloud_slots if node.is_cloud else local_slots
                            if not q_slots:
                                deferred.append(nid)
                                continue
                            slot_id = q_slots.popleft()
                        fut = pool.submit(_exec_one, nid, slot_id)
                        in_flight[fut] = nid
                    for d_nid in deferred:
                        ready_queue.append(d_nid)

                    if not in_flight:
                        break
                    done_futs, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                    for fut in done_futs:
                        nid = in_flight.pop(fut)
                        res = fut.result()
                        results[nid] = res
                        for oe in out_edges[nid]:
                            remaining_deps[oe.target] -= 1
                            if remaining_deps[oe.target] == 0:
                                ready_queue.append(oe.target)

            term_ids = graph.terminal_nodes()
            final_parts = [
                results[tid].output
                for tid in term_ids
                if tid in results and results[tid].status == "done" and results[tid].output.strip()
            ]
            if not final_parts:
                final_parts = [r.output for r in results.values() if r.status == "done" and r.output.strip()]
            final_output = "\n\n---\n\n".join(final_parts).strip()

            statuses = {r.status for r in results.values()}
            if cancel_event is not None and cancel_event.is_set():
                overall = "cancelled"
            elif statuses == {"done"}:
                overall = "done"
            elif "done" in statuses:
                overall = "partial"
            else:
                overall = "error"

            total_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
            mem_stats = mem.stats() if mem is not None else {}
            out = DepartmentRunResult(
                run_id=run_id,
                graph_id=graph.id,
                graph_name=graph.name,
                task=task,
                status=overall,
                effective_workers=effective_workers,
                waves=waves,
                node_results=results,
                final_output=final_output,
                duration_ms=total_ms,
                memory_stats=mem_stats,
                resource_budget=resource_budget.to_dict() if resource_budget else {},
            )
            emit({"type": "dept_done", **out.to_dict()})
            return out
        finally:
            if owns_mem and mem is not None:
                mem.close()


def builtin_department_templates() -> list[DepartmentGraph]:
    """Return ready-to-use Department DAG templates (sequential + parallel hierarchies)."""
    return [
        DepartmentGraph(
            id="dev-hierarchy",
            name="Отдел разработки (Иерархия)",
            description="Руководитель делит задачу → 2 исполнителя и аудитор работают параллельно → Ревьюер собирает финал.",
            max_parallel_instances=2,
            shared_memory_enabled=True,
            nodes=[
                DepartmentNode(
                    id="lead",
                    name="Архитектор-тимлид",
                    role="Планирование и декомпозиция",
                    instructions="Разбей задачу на конкретные подзадачи, интерфейсы и критерии приёмки. Зафиксируй ключевые решения для команды.",
                    x=40,
                    y=150,
                ),
                DepartmentNode(
                    id="impl_a",
                    name="Инженер A (Ядро)",
                    role="Реализация логики",
                    instructions="Спроектируй и напиши основную реализацию по плану {{lead}}. Фокус на скорости и чистоте кода.",
                    x=300,
                    y=40,
                ),
                DepartmentNode(
                    id="impl_b",
                    name="Инженер B (Тесты и риски)",
                    role="Граничные случаи и проверка",
                    instructions="Опираясь на план {{lead}}, выяви граничные случаи, узкие места памяти/скорости и составь тест-план.",
                    x=300,
                    y=250,
                ),
                DepartmentNode(
                    id="reviewer",
                    name="Главный ревьюер",
                    role="Синтез и финальное решение",
                    instructions="Объедини результаты Инженера A и Инженера B, устрани противоречия и дай финальный готовый ответ пользователю.",
                    x=570,
                    y=150,
                ),
            ],
            edges=[
                DepartmentEdge(source="lead", target="impl_a", label="ТЗ ядра"),
                DepartmentEdge(source="lead", target="impl_b", label="ТЗ рисков"),
                DepartmentEdge(source="impl_a", target="reviewer", label="код"),
                DepartmentEdge(source="impl_b", target="reviewer", label="аудит"),
            ],
        ),
        DepartmentGraph(
            id="research-council",
            name="Исследовательский совет (Параллельно → Синтез)",
            description="Два независимых аналитика исследуют задачу с разных сторон параллельно, затем критик проверяет факты и руководитель пишет итог.",
            max_parallel_instances=2,
            shared_memory_enabled=True,
            nodes=[
                DepartmentNode(
                    id="analyst_1",
                    name="Аналитик 1 (Практик)",
                    role="Практическое решение",
                    instructions="Предложи максимально быстрый, практичный и проверяемый подход к задаче с конкретными шагами.",
                    x=50,
                    y=60,
                ),
                DepartmentNode(
                    id="analyst_2",
                    name="Аналитик 2 (Системщик)",
                    role="Альтернатива и масштаб",
                    instructions="Предложи альтернативный архитектурный взгляд, сравни компромиссы по ресурсам, надёжности и масштабированию.",
                    x=50,
                    y=240,
                ),
                DepartmentNode(
                    id="critic",
                    name="Критик-верификатор",
                    role="Проверка противоречий",
                    instructions="Сравни выводы Аналитика 1 и Аналитика 2, отсей слабые гипотезы и оставь только обоснованные факты.",
                    x=330,
                    y=150,
                ),
                DepartmentNode(
                    id="director",
                    name="Директор отдела",
                    role="Итоговый отчёт",
                    instructions="Сформируй чёткий финальный ответ и план действий на основе проверенных выводов критика.",
                    x=590,
                    y=150,
                ),
            ],
            edges=[
                DepartmentEdge(source="analyst_1", target="critic", label="вариант 1"),
                DepartmentEdge(source="analyst_2", target="critic", label="вариант 2"),
                DepartmentEdge(source="critic", target="director", label="проверено"),
            ],
        ),
        DepartmentGraph(
            id="sequential-pipeline",
            name="Конвейер качества (Последовательно)",
            description="Строгая цепочка на одном или нескольких слотах: Черновик → Улучшение → Финальный контроль.",
            max_parallel_instances=1,
            shared_memory_enabled=True,
            nodes=[
                DepartmentNode(
                    id="draft",
                    name="Исполнитель",
                    role="Первое решение",
                    instructions="Подготовь полное первичное решение задачи.",
                    x=50,
                    y=150,
                ),
                DepartmentNode(
                    id="refine",
                    name="Оптимизатор",
                    role="Улучшение и ускорение",
                    instructions="Улучши решение из предыдущего шага: убери лишнее, усиль точность и эффективность.",
                    x=310,
                    y=150,
                ),
                DepartmentNode(
                    id="qa",
                    name="Финальный контроль",
                    role="Проверка и оформление",
                    instructions="Проверь корректность, полноту и выдай чистый финальный результат.",
                    x=570,
                    y=150,
                ),
            ],
            edges=[
                DepartmentEdge(source="draft", target="refine", label="черновик"),
                DepartmentEdge(source="refine", target="qa", label="улучшено"),
            ],
        ),
        DepartmentGraph(
            id="hybrid-cloud-local",
            name="Гибридный отдел (Локальная + Облако)",
            description="Локальный руководитель ставит задачу → локальный инженер и облачный эксперт работают параллельно → локальный ревьюер собирает финал в общей памяти.",
            max_parallel_instances=2,
            shared_memory_enabled=True,
            nodes=[
                DepartmentNode(
                    id="local_lead",
                    name="Локальный Архитектор",
                    role="План и приватный контекст",
                    model_scope="local",
                    model_key="default",
                    instructions="Сформируй план и ключевые требования проекта для локального и облачного сотрудников.",
                    x=40,
                    y=150,
                ),
                DepartmentNode(
                    id="local_dev",
                    name="Локальный Инженер",
                    role="Приватная реализация",
                    model_scope="local",
                    model_key="default",
                    instructions="Разработай основную реализацию локально по плану {{local_lead}}.",
                    x=310,
                    y=45,
                ),
                DepartmentNode(
                    id="cloud_expert",
                    name="Облачный Эксперт",
                    role="Глобальный анализ (API)",
                    model_scope="cloud",
                    model_key="cloud:direct",
                    cloud_provider="openai",
                    cloud_base_url="https://api.openai.com/v1",
                    cloud_model_id="gpt-4o-mini",
                    instructions="Проведи независимый анализ, предложи оптимизации и лучшие практики по плану {{local_lead}}.",
                    x=310,
                    y=250,
                ),
                DepartmentNode(
                    id="local_final",
                    name="Локальный Итог",
                    role="Синтез в общую память",
                    model_scope="local",
                    model_key="default",
                    instructions="Объедини результаты локального инженера и облачного эксперта в итоговое решение.",
                    x=580,
                    y=150,
                ),
            ],
            edges=[
                DepartmentEdge(source="local_lead", target="local_dev", label="локально"),
                DepartmentEdge(source="local_lead", target="cloud_expert", label="в облако"),
                DepartmentEdge(source="local_dev", target="local_final", label="код"),
                DepartmentEdge(source="cloud_expert", target="local_final", label="аудит"),
            ],
        ),
    ]
