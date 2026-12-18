"""Agentic execution modes: Tool Calling, Plan Mode, and autonomous Goal Mode with live observability."""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
import json
import operator
import queue
import re
import threading
import time
from typing import Any, Callable, Iterator, Sequence

from ..context.intent_buffer import find_response_issues
from ..context.tiered_store import extract_focus_terms
from .local_llm import ThinkingEvent, resolve_reasoning_mode

_SINGLE_ARTIFACT_RE = re.compile(
    r"\b(?:"
    r"module|script|component|game|widget|app|application|library|cli|"
    r"python|typescript|javascript|react|vue|svelte|rust|golang|cpp|c\+\+|java|kotlin|csharp|c#|php|ruby|sqlite|html5|"
    r"class\s+[A-Z]|interface\s+[A-Z]|struct\s+[A-Z]|public\s+class|def\s+[a-z_]+|fn\s+[a-z_]+|func\s+[A-Za-z_]+|export\s+(?:default|function|class|const|type|interface)|"
    r"<!doctype|single[- ]file|self[- ]contained|implement|create\s+[a-z0-9_.-]+\.[a-z0-9]{1,5}|"
    r"\.(?:py|ts|tsx|js|jsx|mjs|rs|go|cpp|cc|c|hpp|h|java|kt|cs|rb|php|sql|html|css|vue|svelte|json)\b|"
    r"скрипт|модуль|компонент|игру|приложение|страницу|напиши|создай|реализуй"
    r")\b",
    re.IGNORECASE | re.UNICODE,
)
_ERR_LINE_REF_RE = re.compile(r"(?:\.(?:py|ts|tsx|js|jsx|rs|go|cpp|cc|c|h|hpp|java|kt|cs|rb|php)\((\d+)|:(\d+)(?::\d+)?\b|line\s+(\d+))", re.IGNORECASE)
_CODE_FENCE_STRIP_RE = re.compile(r"```[A-Za-z0-9_+-]*\s*(.*?)```", re.DOTALL)


def _is_single_artifact_goal(goal: str) -> bool:
    """Return True when a goal asks for a single cohesive code/markup artifact rather than multi-phase steps."""
    return bool(_SINGLE_ARTIFACT_RE.search(goal or ""))


def _extract_error_line_focus(answer_text: str, feedback: str, *, radius: int = 6) -> str:
    """Extract numbered lines from the candidate artifact around any line numbers named in ``feedback``."""
    m_code = _CODE_FENCE_STRIP_RE.search(answer_text or "")
    body = (m_code.group(1) if m_code else (answer_text or "")).strip()
    if not body or not feedback:
        return ""
    lines = body.splitlines()
    if not lines:
        return ""
    hit_lines: list[int] = []
    for m in _ERR_LINE_REF_RE.finditer(feedback):
        raw_num = m.group(1) or m.group(2) or m.group(3)
        if raw_num:
            ln = int(raw_num)
            if 1 <= ln <= len(lines) and ln not in hit_lines:
                hit_lines.append(ln)
        if len(hit_lines) >= 3:
            break
    if not hit_lines:
        return ""
    snippets: list[str] = []
    for target_ln in hit_lines:
        lo = max(1, target_ln - radius)
        hi = min(len(lines), target_ln + radius)
        block = "\n".join(f"{'>' if i == target_ln else ' '} {i:3d} | {lines[i - 1]}" for i in range(lo, hi + 1))
        snippets.append(block)
    return "[FAILING LINE CONTEXT]\n" + "\n...\n".join(snippets)

_STREAM_DONE = object()
_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL | re.IGNORECASE)
_TOOL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_NUMBERED_STEP_RE = re.compile(r"^\s*(?:\d+[.)]|[-*])\s+(.+?)\s*$")

_BIN_OPS: dict[type[ast.AST], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.AST], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_CMP_OPS: dict[type[ast.AST], Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


def safe_math_eval(expression: str) -> Any:
    """Safely evaluate basic arithmetic or numeric comparison expressions using Python AST."""
    tree = ast.parse((expression or "").strip(), mode="eval")

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and isinstance(right, (int, float)) and abs(right) > 1000:
                raise ValueError("exponent too large")
            return _BIN_OPS[type(node.op)](_eval(node.left), right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.Compare):
            left = _eval(node.left)
            for op, comp in zip(node.ops, node.comparators):
                if type(op) not in _CMP_OPS:
                    raise ValueError(f"Unsupported comparison operator: {type(op).__name__}")
                right = _eval(comp)
                if not _CMP_OPS[type(op)](left, right):
                    return False
                left = right
            return True
        raise ValueError(f"Unsupported expression node: {type(node).__name__}")

    return _eval(tree)


def _emit(
    on_event: Callable[[ThinkingEvent], None] | None,
    stage: str,
    kind: str,
    text: str,
    t0: float,
    mode: str,
    meta: dict[str, Any] | None = None,
) -> None:
    if on_event is None:
        return
    on_event(
        ThinkingEvent(
            stage=stage,
            kind=kind,
            text=text,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            reasoning_mode=mode,
            meta=meta or {},
        )
    )


def _forward_inner_events(on_event: Callable[[ThinkingEvent], None] | None) -> Callable[[ThinkingEvent], None] | None:
    """Forward inner ask() stream deltas while suppressing redundant inner 'done' markers."""
    if on_event is None:
        return None

    def _cb(ev: ThinkingEvent) -> None:
        if ev.stage != "done":
            on_event(ev)

    return _cb


def _extract_json_obj(text: str) -> dict[str, Any] | None:
    raw = (text or "").strip()
    if not raw:
        return None
    for candidate in ([m.group(1) for m in _JSON_BLOCK_RE.finditer(raw)] + [raw]):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(raw[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    return None


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Registered callable tool exposed to agent loops and tool-enabled queries."""

    name: str
    description: str
    fn: Callable[..., Any]
    parameters: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})


class ToolRegistry:
    """Safe registry and prompt/execution bridge for model-invoked Python tools."""

    def __init__(self, specs: Sequence[ToolSpec] = ()) -> None:
        self._tools: dict[str, ToolSpec] = {spec.name: spec for spec in specs}

    def register(
        self,
        name: str,
        description: str,
        fn: Callable[..., Any],
        *,
        parameters: dict[str, Any] | None = None,
    ) -> None:
        self._tools[name] = ToolSpec(
            name=name,
            description=description,
            fn=fn,
            parameters=parameters or {"type": "object", "properties": {}},
        )

    def names(self) -> list[str]:
        return list(self._tools)

    def render_prompt_block(self) -> str:
        if not self._tools:
            return ""
        lines = [
            "[AVAILABLE TOOLS]",
            (
                "If you need external/memory operations, output ONLY a JSON tool call like "
                '{"tool": "<name>", "arguments": {...}} before finishing. Otherwise write your normal response.'
            ),
        ]
        for spec in self._tools.values():
            params = json.dumps(spec.parameters.get("properties", {}), ensure_ascii=False)
            lines.append(f"- {spec.name}: {spec.description} | args={params}")
        return "\n".join(lines)

    def execute(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        spec = self._tools.get(name)
        if spec is None:
            return f"Error: unknown tool '{name}'"
        args = arguments if isinstance(arguments, dict) else {}
        try:
            res = spec.fn(**args)
        except Exception as exc:
            return f"Error executing tool '{name}': {exc}"
        if isinstance(res, str):
            return res
        return json.dumps(res, ensure_ascii=False)


def default_memory_tools(memory) -> ToolRegistry:
    """Build a safe default toolset connected to the host NexusMemory instance."""
    reg = ToolRegistry()
    reg.register(
        "memory_search",
        "Retrieve verified facts and conversation context for a query.",
        lambda query: memory.ask_context(str(query)).prompt_context,
        parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    )
    reg.register(
        "memory_save",
        "Store a concise factual statement into persistent memory.",
        lambda fact: memory.ingest(str(fact), trusted=True),
        parameters={"type": "object", "properties": {"fact": {"type": "string"}}, "required": ["fact"]},
    )
    reg.register(
        "list_intents",
        "List active standing user wishes and constraints.",
        lambda: memory.list_intents(),
    )
    reg.register(
        "calculator",
        "Evaluate an arithmetic or comparison expression safely (e.g. '91 < 100' or '(12 + 8) / 2').",
        lambda expression: str(safe_math_eval(str(expression))),
        parameters={"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
    )
    return reg


@dataclass(slots=True)
class PlanStep:
    """Single executable checklist item inside a TaskPlan."""

    step_id: int
    title: str
    action: str
    verify: str = ""
    status: str = "pending"  # pending | in_progress | done | failed | skipped
    result: str = ""
    wall_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.step_id,
            "title": self.title,
            "action": self.action,
            "verify": self.verify,
            "status": self.status,
            "result": self.result,
            "wall_ms": self.wall_ms,
        }


@dataclass(slots=True)
class TaskPlan:
    """Structured task plan produced by Plan Mode."""

    goal: str
    steps: list[PlanStep] = field(default_factory=list)
    status: str = "planned"  # planned | completed | failed

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal": self.goal,
            "status": self.status,
            "steps": [s.to_dict() for s in self.steps],
        }


def _resolve_tools(memory, tools: ToolRegistry | Sequence[ToolSpec] | bool | None) -> ToolRegistry | None:
    if tools is None or tools is False:
        return None
    if tools is True:
        reg = default_memory_tools(memory)
        ext_fn = getattr(memory, "extension_tools", None)
        if callable(ext_fn):
            for spec in ext_fn():
                reg.register(spec.name, spec.description, spec.fn, parameters=spec.parameters)
        return reg
    if isinstance(tools, (list, tuple)):
        return ToolRegistry(tools)
    return tools


def _extract_tool_call(text: str) -> tuple[str, dict[str, Any]] | None:
    for m in _TOOL_TAG_RE.finditer(text or ""):
        obj = _extract_json_obj(m.group(1))
        if obj and isinstance(obj.get("tool"), str):
            return obj["tool"], obj.get("arguments") or {}
    obj = _extract_json_obj(text)
    if obj and isinstance(obj.get("tool"), str):
        return obj["tool"], obj.get("arguments") or {}
    return None


class AgentRunner:
    """Implements Tool-Calling QA, Plan Mode, and autonomous Goal Mode over NexusMemory."""

    def __init__(self, memory) -> None:
        self.memory = memory

    def ask_with_tools(
        self,
        question: str,
        *,
        tools: ToolRegistry | bool = True,
        max_tool_rounds: int = 3,
        reasoning_mode: str | None = None,
        stream: bool | None = None,
        system_prompt: str | None = None,
        on_event: Callable[[ThinkingEvent], None] | None = None,
        on_think: Callable[[str], None] | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        registry = _resolve_tools(self.memory, tools)
        if registry is None or not registry.names():
            return self.memory.ask(
                question,
                reasoning_mode=reasoning_mode,
                stream=stream,
                system_prompt=system_prompt,
                on_event=on_event,
                on_think=on_think,
                on_token=on_token,
            )

        t0 = time.perf_counter()
        mode = resolve_reasoning_mode(
            reasoning_mode if reasoning_mode is not None else getattr(self.memory.llm.cfg, "reasoning_mode", None),
            question=question,
            disable_thinking=getattr(self.memory.llm.cfg, "disable_thinking", True),
        )
        tool_block = registry.render_prompt_block()
        scratchpad: list[str] = []
        total_prompt = 0
        total_completion = 0
        total_reasoning = 0
        thinks: list[str] = []
        tool_history: list[dict[str, Any]] = []
        last_res: dict[str, Any] = {}

        for round_idx in range(max_tool_rounds + 1):
            extra = "\n\n[TOOL OBSERVATIONS]\n" + "\n".join(scratchpad) if scratchpad else ""
            prompt = f"{tool_block}\n\nTask: {question}{extra}"
            res = self.memory.ask(
                prompt,
                reasoning_mode=reasoning_mode,
                stream=stream if round_idx > 0 else False,
                system_prompt=system_prompt,
                use_cache=False,
                on_event=on_event if round_idx == max_tool_rounds else None,
                on_think=on_think,
                on_token=on_token if round_idx == max_tool_rounds else None,
            )
            last_res = res
            total_prompt += res["prompt_tokens"]
            total_completion += res["completion_tokens"]
            total_reasoning += res.get("reasoning_tokens", 0)
            if res.get("thinking"):
                thinks.append(res["thinking"])

            call = _extract_tool_call(res["answer"])
            if call is None or round_idx >= max_tool_rounds:
                break
            tool_name, tool_args = call
            _emit(on_event, "tool", "tool_call", f"calling {tool_name}({json.dumps(tool_args, ensure_ascii=False)})", t0, mode)
            obs = registry.execute(tool_name, tool_args)
            _emit(on_event, "tool", "tool_result", f"{tool_name} -> {obs[:240]}", t0, mode)
            tool_history.append({"tool": tool_name, "arguments": tool_args, "output": obs})
            scratchpad.append(f"- {tool_name}({json.dumps(tool_args, ensure_ascii=False)}) => {obs}")

        return {
            **last_res,
            "thinking": "\n\n---\n\n".join(thinks),
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "reasoning_tokens": total_reasoning,
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "tool_calls": tool_history,
        }

    def _parse_plan_steps(self, goal: str, raw_text: str, max_steps: int) -> list[PlanStep]:
        obj = _extract_json_obj(raw_text)
        steps: list[PlanStep] = []
        if obj and isinstance(obj.get("steps"), list):
            for idx, item in enumerate(obj["steps"][:max_steps], 1):
                if isinstance(item, dict):
                    title = str(item.get("title") or item.get("step") or f"Step {idx}").strip()
                    action = str(item.get("action") or title).strip()
                    verify = str(item.get("verify") or "").strip()
                    steps.append(PlanStep(idx, title, action, verify))
                elif isinstance(item, str) and item.strip():
                    steps.append(PlanStep(idx, item.strip()[:80], item.strip()))
        if not steps:
            for ln in (raw_text or "").splitlines():
                m = _NUMBERED_STEP_RE.match(ln)
                if m:
                    idx = len(steps) + 1
                    txt = m.group(1).strip()
                    steps.append(PlanStep(idx, txt[:80], txt))
                    if len(steps) >= max_steps:
                        break
        if not steps:
            steps.append(PlanStep(1, goal[:80], goal))
        return steps

    def plan(
        self,
        goal: str,
        *,
        execute: bool = False,
        reasoning_mode: str = "thinking",
        step_reasoning_mode: str | None = None,
        max_steps: int = 5,
        tools: ToolRegistry | bool | None = None,
        stream: bool | None = None,
        on_event: Callable[[ThinkingEvent], None] | None = None,
        on_think: Callable[[str], None] | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Plan Mode: build a structured step-by-step plan and optionally execute it with live progress."""
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        t0 = time.perf_counter()
        mode = resolve_reasoning_mode(reasoning_mode, question=goal, disable_thinking=False)
        # Dual-tier optimization: strategic planner uses `mode`, inner step workers default to 'fast' unless overridden.
        step_mode = (
            resolve_reasoning_mode(step_reasoning_mode, question=goal, disable_thinking=True)
            if step_reasoning_mode is not None
            else ("thinking" if mode == "extended" else "fast")
        )
        registry = _resolve_tools(self.memory, tools)
        inner_cb = _forward_inner_events(on_event)

        total_prompt = 0
        total_completion = 0
        total_reasoning = 0
        thinks: list[str] = []

        is_artifact = _is_single_artifact_goal(goal)
        if is_artifact:
            plan_sys = (
                "You are in PLAN MODE. Using ONLY constraints in [USER INTENT BUFFER], [HOT MEMORY], and [MEMORY], "
                "produce a cohesive plan (prefer 1 complete implementation step for single-file modules/scripts/pages, "
                "or 2 steps: 1 implement full code, 2 verify edge cases). "
                'Return JSON: {"steps": [{"title": "...", "action": "...", "verify": "..."}]}.'
            )
        else:
            plan_sys = (
                "You are in PLAN MODE. Using ONLY constraints in [USER INTENT BUFFER], [HOT MEMORY], and [MEMORY], "
                f"decompose the task into at most {max_steps} concrete, ordered steps. "
                'Return JSON: {"steps": [{"title": "...", "action": "...", "verify": "..."}]}.'
            )
        plan_res = self.memory.ask(
            f"Create an execution plan for: {goal}",
            reasoning_mode=mode,
            system_prompt=plan_sys,
            stream=stream,
            use_cache=False,
            on_event=inner_cb,
            on_think=on_think,
        )
        total_prompt += plan_res["prompt_tokens"]
        total_completion += plan_res["completion_tokens"]
        total_reasoning += plan_res.get("reasoning_tokens", 0)
        if plan_res.get("thinking"):
            thinks.append(plan_res["thinking"])

        steps = self._parse_plan_steps(goal, plan_res["answer"], max_steps=max_steps)
        task_plan = TaskPlan(goal=goal, steps=steps, status="planned")
        plan_summary = " | ".join(f"{s.step_id}. {s.title}" for s in task_plan.steps)
        _emit(on_event, "plan", "status", f"{len(steps)} step(s): {plan_summary}", t0, mode, {"plan": task_plan.to_dict()})

        if not execute:
            out = {
                "goal": goal,
                "status": "planned",
                "plan": task_plan.to_dict(),
                "answer": plan_summary,
                "thinking": "\n\n---\n\n".join(thinks),
                "reasoning_mode": mode,
                "prompt_tokens": total_prompt,
                "completion_tokens": total_completion,
                "reasoning_tokens": total_reasoning,
                "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            _emit(on_event, "done", "metrics", f"plan_ready steps={len(steps)}", t0, mode, {"result": out})
            return out

        prior_results: list[str] = []
        for step in task_plan.steps:
            step.status = "in_progress"
            _emit(on_event, "step", "status", f"[{step.step_id}/{len(steps)}] START: {step.title}", t0, mode)
            st0 = time.perf_counter()
            prior_block = "\n".join(prior_results[-3:])
            if len(prior_block) > 4800:
                prior_block = prior_block[-4800:]
            exec_guidance = (
                "Produce complete, self-contained output grounded in [MEMORY], [HOT MEMORY], [COLD ARCHIVE RECALL], "
                "and [USER INTENT BUFFER]. Preserve exact exported names, types/interfaces, signatures, immutability/error guards, "
                "edge cases, and resource/state lifecycle."
                if is_artifact
                else "Execute this step accurately grounded in [MEMORY], [HOT MEMORY], and [USER INTENT BUFFER]."
            )
            step_prompt = (
                f"Overall goal: {goal}\n"
                f"Current step ({step.step_id}/{len(steps)}): {step.title}\n"
                f"Action: {step.action}\n"
                + (f"Previous step outputs:\n{prior_block}\n" if prior_block else "")
                + exec_guidance
            )
            if registry is not None:
                step_res = self.ask_with_tools(
                    step_prompt,
                    tools=registry,
                    reasoning_mode=step_mode,
                    stream=stream,
                    on_event=inner_cb,
                    on_think=on_think,
                )
            else:
                step_res = self.memory.ask(
                    step_prompt,
                    reasoning_mode=step_mode,
                    stream=stream,
                    use_cache=False,
                    on_event=inner_cb,
                    on_think=on_think,
                )
            step.wall_ms = round((time.perf_counter() - st0) * 1000.0, 2)
            step.result = step_res["answer"]
            step.status = "done" if step.result else "failed"
            total_prompt += step_res["prompt_tokens"]
            total_completion += step_res["completion_tokens"]
            total_reasoning += step_res.get("reasoning_tokens", 0)
            if step_res.get("thinking"):
                thinks.append(step_res["thinking"])
            prior_results.append(f"- Step {step.step_id} ({step.title}): {step.result}")
            tiered = getattr(self.memory, "tiered", None)
            if tiered is not None and step.result:
                tiered.record_cold(
                    f"[Plan Step {step.step_id}: {step.title}] {step.result[:1200]}",
                    source=f"plan_step_{step.step_id}",
                    doc_id="plan_trace",
                )
            _emit(on_event, "step", "status", f"[{step.step_id}/{len(steps)}] DONE ({step.wall_ms:.0f}ms): {step.result[:160]}", t0, mode)

        if len(task_plan.steps) == 1:
            final_answer = task_plan.steps[0].result
        else:
            synth_instruction = (
                "Merge into ONE complete, compilable/runnable, self-contained output. Keep every required export, type/interface, "
                "signature, error guard, edge-case check, and cleanup lifecycle intact."
                if is_artifact
                else "Provide the final unified answer preserving all verified facts and user constraints."
            )
            synth_res = self.memory.ask(
                f"Goal: {goal}\n\nCompleted steps:\n" + "\n".join(prior_results) + f"\n\n{synth_instruction}",
                reasoning_mode=step_mode,
                stream=stream,
                use_cache=False,
                on_event=inner_cb,
                on_think=on_think,
                on_token=on_token,
            )
            final_answer = synth_res["answer"]
            total_prompt += synth_res["prompt_tokens"]
            total_completion += synth_res["completion_tokens"]
            total_reasoning += synth_res.get("reasoning_tokens", 0)
            if synth_res.get("thinking"):
                thinks.append(synth_res["thinking"])

        task_plan.status = "completed"
        out = {
            "goal": goal,
            "status": "completed",
            "plan": task_plan.to_dict(),
            "answer": final_answer,
            "thinking": "\n\n---\n\n".join(thinks),
            "reasoning_mode": mode,
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "reasoning_tokens": total_reasoning,
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        _emit(on_event, "done", "metrics", f"plan_completed steps={len(steps)}", t0, mode, {"result": out})
        return out

    def run_goal(
        self,
        goal: str,
        *,
        success_criteria: Sequence[str] | None = None,
        max_iterations: int = 4,
        reasoning_mode: str = "thinking",
        step_reasoning_mode: str | None = None,
        execution_mode: str = "plan",  # 'plan' | 'direct' | 'auto'
        tools: ToolRegistry | bool | None = None,
        verifier_fn: Callable[[str, dict[str, Any]], tuple[bool, str]] | None = None,
        stream: bool | None = None,
        on_event: Callable[[ThinkingEvent], None] | None = None,
        on_think: Callable[[str], None] | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Goal Mode: iterative execute-verify loop with Cold Context repair until goal criteria pass."""
        if max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")
        req_exec = (execution_mode or "plan").strip().lower()
        if req_exec not in ("plan", "direct", "auto"):
            raise ValueError(f"Unsupported execution_mode {execution_mode!r}")
        is_artifact = _is_single_artifact_goal(goal)
        eff_exec = ("direct" if is_artifact else "plan") if req_exec == "auto" else req_exec

        t0 = time.perf_counter()
        mode = resolve_reasoning_mode(reasoning_mode, question=goal, disable_thinking=False)
        criteria = [c.strip() for c in (success_criteria or ()) if c and c.strip()]
        registry = _resolve_tools(self.memory, tools)
        inner_cb = _forward_inner_events(on_event)
        tiered = getattr(self.memory, "tiered", None)

        total_prompt = 0
        total_completion = 0
        total_reasoning = 0
        thinks: list[str] = []
        iterations: list[dict[str, Any]] = []
        feedback = ""
        prev_feedback_sig = ""
        best_answer = ""
        last_plan: dict[str, Any] = {}
        achieved = False
        crit_block = ("Success criteria:\n" + "\n".join(f"- {c}" for c in criteria) + "\n") if criteria else ""

        for it in range(1, max_iterations + 1):
            _emit(on_event, "goal", "status", f"Iteration {it}/{max_iterations} ({eff_exec}): {goal}", t0, mode)
            cold_feedback_block = ""
            if feedback and tiered is not None:
                esc = tiered.escalate_and_memorize(
                    f"{goal}\n{feedback}",
                    best_answer[:2000],
                    missing_terms=extract_focus_terms(feedback, max_terms=10),
                    top_k=3,
                    max_chars=1800,
                    promote=True,
                )
                if esc["used"]:
                    cold_feedback_block = f"\n{esc['block']}\n"
                    _emit(
                        on_event,
                        "memory",
                        "status",
                        f"Goal repair cold escalation -> promoted {esc['promoted']} item(s) to hot memory",
                        t0,
                        mode,
                    )

            cur_sig = re.sub(r"\s+", " ", feedback.strip())[:160]
            repeated_stall = bool(feedback and cur_sig and cur_sig == prev_feedback_sig)
            line_focus = _extract_error_line_focus(best_answer, feedback) if feedback else ""
            stall_note = (
                "\nCRITICAL STALL WARNING: Your previous repair repeated the EXACT same error. "
                "Do NOT keep the failing pattern — rewrite the failing block from scratch with a simpler, type-safe design.\n"
                if repeated_stall
                else ""
            )

            iter_prompt = goal if not feedback else (
                f"Goal: {goal}\n"
                + crit_block
                + f"Previous attempt had unresolved gaps/errors:\n{feedback}\n"
                + (f"{line_focus}\n" if line_focus else "")
                + stall_note
                + cold_feedback_block
                + (f"Previous candidate answer:\n{best_answer[:6000]}\n\n" if best_answer.strip() else "")
                + "Fix ALL failing errors and missing requirements cleanly while keeping all passing functionality intact."
            )

            if eff_exec == "direct":
                # For cohesive artifact tasks under 'auto', write full output in 'fast' on Iteration 1 to avoid
                # burning token budget inside <think>, and escalate to 'thinking' on repeated identical failure.
                if req_exec == "auto" and is_artifact and step_reasoning_mode is None:
                    iter_mode = "thinking" if repeated_stall else "fast"
                elif it >= 2 and not best_answer.strip():
                    iter_mode = "fast"
                else:
                    iter_mode = mode if it == 1 else (step_reasoning_mode or mode)
                cfg_max_tok = getattr(self.memory.llm.cfg, "max_tokens", 512)
                direct_max_tok = max(cfg_max_tok, 1800) if is_artifact else cfg_max_tok
                if registry is not None:
                    exec_res = self.ask_with_tools(
                        iter_prompt,
                        tools=registry,
                        reasoning_mode=iter_mode,
                        stream=stream,
                        on_event=inner_cb,
                        on_think=on_think,
                        on_token=on_token,
                    )
                else:
                    exec_res = self.memory.ask(
                        iter_prompt,
                        reasoning_mode=iter_mode,
                        max_tokens=direct_max_tok,
                        stream=stream,
                        use_cache=False,
                        on_event=inner_cb,
                        on_think=on_think,
                        on_token=on_token,
                    )
                best_answer = exec_res["answer"]
                last_plan = {
                    "goal": goal,
                    "status": "completed",
                    "steps": [{"id": 1, "title": "Direct execution" if it == 1 else f"Targeted repair #{it-1}", "status": "done"}],
                }
                total_prompt += exec_res["prompt_tokens"]
                total_completion += exec_res["completion_tokens"]
                total_reasoning += exec_res.get("reasoning_tokens", 0)
                if exec_res.get("thinking"):
                    thinks.append(exec_res["thinking"])
            else:
                plan_steps_cap = 1 if (feedback and _is_single_artifact_goal(goal)) else (2 if _is_single_artifact_goal(goal) else 4)
                plan_res = self.plan(
                    iter_prompt,
                    execute=True,
                    reasoning_mode=mode,
                    step_reasoning_mode=step_reasoning_mode,
                    max_steps=plan_steps_cap,
                    tools=registry,
                    stream=stream,
                    on_event=inner_cb,
                    on_think=on_think,
                    on_token=on_token,
                )
                best_answer = plan_res["answer"]
                last_plan = plan_res["plan"]
                total_prompt += plan_res["prompt_tokens"]
                total_completion += plan_res["completion_tokens"]
                total_reasoning += plan_res.get("reasoning_tokens", 0)
                if plan_res.get("thinking"):
                    thinks.append(plan_res["thinking"])

            issues = find_response_issues(best_answer, self.memory.intents.list(limit=100))
            ver_ok = not issues
            ver_msg = "; ".join(issues)

            if ver_ok and verifier_fn is not None:
                custom_ok, custom_msg = verifier_fn(best_answer, {"iteration": it, "goal": goal, "plan": last_plan})
                ver_ok = bool(custom_ok)
                if custom_msg:
                    ver_msg = custom_msg

            if ver_ok and verifier_fn is None:
                crit_text = "\n".join(f"- {c}" for c in criteria) if criteria else "- Directly, accurately fulfills the stated goal"
                verify_sys = (
                    "You are a strict Goal Mode verifier. Check ONLY whether the candidate answer satisfies the goal "
                    'and all criteria. Reply ONLY JSON: {"achieved": true|false, "feedback": "..."}.'
                )
                verify_user = f"Goal: {goal}\nCriteria:\n{crit_text}\n\nCandidate answer:\n{best_answer[:6000]}"
                v_res = self.memory.ask(verify_user, reasoning_mode="fast", system_prompt=verify_sys, use_cache=False)
                total_prompt += v_res["prompt_tokens"]
                total_completion += v_res["completion_tokens"]
                v_obj = _extract_json_obj(v_res["answer"])
                if v_obj is not None and "achieved" in v_obj:
                    ver_ok = bool(v_obj["achieved"])
                    ver_msg = str(v_obj.get("feedback") or "")
                elif "false" in v_res["answer"].lower():
                    ver_ok = False
                    ver_msg = v_res["answer"]

            _emit(
                on_event,
                "verify",
                "status",
                f"Iteration {it}: achieved={ver_ok}" + (f" ({ver_msg[:180]})" if ver_msg else ""),
                t0,
                mode,
            )
            iterations.append({
                "iteration": it,
                "achieved": ver_ok,
                "feedback": ver_msg,
                "answer_preview": best_answer[:200],
            })
            if ver_ok:
                achieved = True
                break
            prev_feedback_sig = cur_sig
            feedback = ver_msg or "Missing explicit verification of one or more criteria."
            if tiered is not None:
                tiered.record_cold(
                    f"[Goal Iter {it} Feedback] {feedback[:600]}",
                    source=f"goal_feedback_{it}",
                    doc_id="goal_trace",
                )

        status = "achieved" if achieved else "max_iterations_reached"
        report = {
            "goal": goal,
            "achieved": achieved,
            "status": status,
            "execution_mode": eff_exec,
            "iterations_used": len(iterations),
            "answer": best_answer,
            "plan": last_plan,
            "iterations": iterations,
            "thinking": "\n\n---\n\n".join(thinks),
            "reasoning_mode": mode,
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "reasoning_tokens": total_reasoning,
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        _emit(on_event, "done", "metrics", f"goal_{status} iters={len(iterations)}", t0, mode, {"result": report})
        return report

    def _stream(self, fn: Callable[..., dict[str, Any]], *args: Any, **kwargs: Any) -> Iterator[ThinkingEvent]:
        events: queue.Queue[Any] = queue.Queue()
        errors: list[BaseException] = []

        def on_ev(ev: ThinkingEvent) -> None:
            events.put(ev)

        def worker() -> None:
            try:
                fn(*args, **kwargs, stream=True, on_event=on_ev)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)
            finally:
                events.put(_STREAM_DONE)

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        while True:
            item = events.get()
            if item is _STREAM_DONE:
                break
            yield item
        t.join()
        if errors:
            raise errors[0]

    def stream_plan(self, goal: str, **kwargs: Any) -> Iterator[ThinkingEvent]:
        return self._stream(self.plan, goal, **kwargs)

    def stream_goal(self, goal: str, **kwargs: Any) -> Iterator[ThinkingEvent]:
        return self._stream(self.run_goal, goal, **kwargs)
