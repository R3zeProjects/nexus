"""Zero-dependency local LLM client with reasoning modes, live streaming, and think/answer separation."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, TextIO

logger = logging.getLogger(__name__)

LOCAL_LLM_PRESETS: dict[str, dict[str, str]] = {
    "llama_server": {
        "llm_url": "http://127.0.0.1:8080/v1/chat/completions",
        "embed_url": "http://127.0.0.1:8080/v1/embeddings",
    },
    "lmstudio": {
        "llm_url": "http://127.0.0.1:1234/v1/chat/completions",
        "embed_url": "http://127.0.0.1:1234/v1/embeddings",
    },
    "ollama": {
        "llm_url": "http://127.0.0.1:11434/v1/chat/completions",
        "embed_url": "http://127.0.0.1:11434/v1/embeddings",
    },
    "vllm": {
        "llm_url": "http://127.0.0.1:8000/v1/chat/completions",
        "embed_url": "http://127.0.0.1:8000/v1/embeddings",
    },
}

_RETRYABLE_HTTP_CODES = frozenset({429, 502, 503, 504})
_THINK_TAGS = (("<think>", "</think>"), ("<thought>", "</thought>"))
_THINK_BLOCK_RE = re.compile(r"<(?:think|thought)>(.*?)</(?:think|thought)>", re.DOTALL | re.IGNORECASE)
_COMPLEX_QUERY_RE = re.compile(
    r"\b(why|how|compare|analyze|verify|check|comply|explain|design|build|refactor|step by step|"
    r"почему|как|сравни|проанализируй|проверь|объясни|создай|архитектур|сопоставь|соблюда)\b",
    re.IGNORECASE | re.UNICODE,
)


@dataclass(frozen=True, slots=True)
class ReasoningProfile:
    """Sampling and thinking-budget profile for a neural reasoning mode."""

    name: str
    enable_thinking: bool
    reasoning_effort: str
    min_max_tokens: int | None
    deep_context: bool
    auto_refine_rounds: int
    system_suffix: str
    reasoning_hint: str


REASONING_MODES: dict[str, ReasoningProfile] = {
    "fast": ReasoningProfile(
        name="fast",
        enable_thinking=False,
        reasoning_effort="low",
        min_max_tokens=None,
        deep_context=False,
        auto_refine_rounds=0,
        system_suffix="/no_think",
        reasoning_hint="",
    ),
    "thinking": ReasoningProfile(
        name="thinking",
        enable_thinking=True,
        reasoning_effort="medium",
        min_max_tokens=1800,
        deep_context=False,
        auto_refine_rounds=0,
        system_suffix="",
        reasoning_hint="Think step-by-step internally before giving a concise, grounded final answer.",
    ),
    "extended": ReasoningProfile(
        name="extended",
        enable_thinking=True,
        reasoning_effort="high",
        min_max_tokens=2800,
        deep_context=True,
        auto_refine_rounds=1,
        system_suffix="",
        reasoning_hint=(
            "Perform extended, rigorous reasoning: verify every constraint in [USER INTENT BUFFER], "
            "compare conflicting turn_N revisions in [MEMORY], check edge cases, then produce the final answer."
        ),
    ),
}

VALID_REASONING_MODES = frozenset({"fast", "thinking", "extended", "auto"})


def resolve_reasoning_mode(
    requested: str | None = None,
    *,
    question: str = "",
    disable_thinking: bool = True,
) -> str:
    """Resolve an explicit or adaptive reasoning mode ('fast' | 'thinking' | 'extended')."""
    if requested is None:
        return "fast" if disable_thinking else "thinking"
    mode = requested.strip().lower()
    if mode not in VALID_REASONING_MODES:
        raise ValueError(f"Unsupported reasoning_mode {requested!r}; expected one of {sorted(VALID_REASONING_MODES)}")
    if mode != "auto":
        return mode
    q = (question or "").strip()
    matches = len(_COMPLEX_QUERY_RE.findall(q))
    has_multi_clause = " and " in q.lower() or " и " in q.lower() or ";" in q or "\n" in q
    if len(q) >= 220 or matches >= 2 or (matches >= 1 and (";" in q or "\n" in q)):
        return "extended"
    if len(q) >= 85 or matches >= 1 or has_multi_clause:
        return "thinking"
    return "fast"


def split_thinking_and_answer(content: str, reasoning_field: str = "") -> tuple[str, str]:
    """Separate reasoning trace and final answer from inline <think> tags and structured reasoning fields."""
    raw = (content or "").strip()
    extra_think = (reasoning_field or "").strip()
    extracted: list[str] = [extra_think] if extra_think else []

    if raw:
        for block in _THINK_BLOCK_RE.findall(raw):
            cleaned = block.strip()
            if cleaned:
                extracted.append(cleaned)
        answer = _THINK_BLOCK_RE.sub("", raw).strip()
        # Handle unclosed <think>/<thought> if generation hit max_tokens mid-thought.
        for open_tag, _ in _THINK_TAGS:
            idx = answer.lower().find(open_tag)
            if idx != -1:
                tail = answer[idx + len(open_tag) :].strip()
                if tail:
                    extracted.append(tail)
                answer = answer[:idx].strip()
    else:
        answer = ""

    return "\n\n".join(extracted).strip(), answer


class StreamingThinkParser:
    """Incremental parser splitting streamed content chunks into ('think' | 'answer', text) deltas."""

    def __init__(self) -> None:
        self._in_think = False
        self._active_close = "</think>"
        self._buf = ""

    def feed(self, *, content_delta: str = "", reasoning_delta: str = "") -> list[tuple[str, str]]:
        events: list[tuple[str, str]] = []
        if reasoning_delta:
            events.append(("think", reasoning_delta))
        if not content_delta:
            return events

        self._buf += content_delta
        while self._buf:
            low = self._buf.lower()
            if self._in_think:
                pos = low.find(self._active_close)
                if pos != -1:
                    if pos > 0:
                        events.append(("think", self._buf[:pos]))
                    self._buf = self._buf[pos + len(self._active_close) :]
                    self._in_think = False
                    continue
                keep = self._partial_suffix_len(low, self._active_close)
                emit_len = len(self._buf) - keep
                if emit_len > 0:
                    events.append(("think", self._buf[:emit_len]))
                    self._buf = self._buf[emit_len:]
                break

            best_idx = -1
            best_pair = _THINK_TAGS[0]
            for open_tag, close_tag in _THINK_TAGS:
                idx = low.find(open_tag)
                if idx != -1 and (best_idx == -1 or idx < best_idx):
                    best_idx = idx
                    best_pair = (open_tag, close_tag)

            if best_idx != -1:
                if best_idx > 0:
                    events.append(("answer", self._buf[:best_idx]))
                self._buf = self._buf[best_idx + len(best_pair[0]) :]
                self._in_think = True
                self._active_close = best_pair[1]
                continue

            keep = max(self._partial_suffix_len(low, open_tag) for open_tag, _ in _THINK_TAGS)
            emit_len = len(self._buf) - keep
            if emit_len > 0:
                events.append(("answer", self._buf[:emit_len]))
                self._buf = self._buf[emit_len:]
            break
        return events

    def flush(self) -> list[tuple[str, str]]:
        if not self._buf:
            return []
        kind = "think" if self._in_think else "answer"
        tail = self._buf
        self._buf = ""
        return [(kind, tail)]

    @staticmethod
    def _partial_suffix_len(low: str, tag: str) -> int:
        max_len = min(len(low), len(tag) - 1)
        for n in range(max_len, 0, -1):
            if tag.startswith(low[-n:]):
                return n
        return 0


@dataclass(frozen=True, slots=True)
class ThinkingEvent:
    """Real-time observability event emitted across context, planning, thinking, tool, answer, and goal stages."""

    stage: str  # 'context' | 'plan' | 'step' | 'goal' | 'tool' | 'thinking' | 'answer' | 'verify' | 'repair' | 'done'
    kind: str  # 'status' | 'think_delta' | 'answer_delta' | 'tool_call' | 'tool_result' | 'metrics'
    text: str = ""
    elapsed_ms: float = 0.0
    reasoning_mode: str = "fast"
    meta: dict[str, Any] = field(default_factory=dict)


class ConsoleThinkingObserver:
    """Live stream printer showing [CTX], [PLAN], [STEP], [GOAL], [TOOL], [THINK], [ANSWER], [VERIFY], [DONE]."""

    def __init__(self, stream: TextIO | None = None, *, show_context: bool = True, show_thinking: bool = True) -> None:
        self.stream = stream if stream is not None else sys.stdout
        self.show_context = show_context
        self.show_thinking = show_thinking
        self._last_stage = ""

    def _break_inline(self) -> None:
        if self._last_stage in ("thinking", "answer"):
            print(file=self.stream, flush=True)

    def __call__(self, event: ThinkingEvent) -> None:
        if event.stage == "context" and self.show_context:
            self._break_inline()
            print(f"\n[CTX {event.elapsed_ms:.0f}ms | mode={event.reasoning_mode}] {event.text}", file=self.stream, flush=True)
            self._last_stage = "context"
        elif event.stage in (
            "plan", "step", "goal", "tool", "verify", "repair",
            "deploy", "configurate", "bug", "media_plan", "contour", "render", "memory",
        ):
            self._break_inline()
            tag = event.stage.upper()
            print(f"[{tag} {event.elapsed_ms:.0f}ms] {event.text}", file=self.stream, flush=True)
            self._last_stage = event.stage
        elif event.stage == "thinking" and event.kind == "think_delta":
            if not self.show_thinking:
                return
            if self._last_stage != "thinking":
                print(f"[THINK ({event.reasoning_mode})]: ", end="", file=self.stream, flush=True)
                self._last_stage = "thinking"
            print(event.text, end="", file=self.stream, flush=True)
        elif event.stage == "answer" and event.kind == "answer_delta":
            if self._last_stage == "thinking":
                print(file=self.stream, flush=True)
            if self._last_stage != "answer":
                print("[ANSWER]: ", end="", file=self.stream, flush=True)
                self._last_stage = "answer"
            print(event.text, end="", file=self.stream, flush=True)
        elif event.stage == "done":
            self._break_inline()
            print(f"[DONE {event.elapsed_ms:.0f}ms] {event.text}", file=self.stream, flush=True)
            self._last_stage = "done"


@dataclass(frozen=True, slots=True)
class LocalLLMConfig:
    """Configuration for a local OpenAI-compatible inference server."""

    endpoint_url: str = "http://127.0.0.1:1234/v1/chat/completions"
    model: str = "local-model"
    ctx_tokens: int = 4096
    max_tokens: int = 512
    temperature: float = 0.0
    timeout_s: float = 120.0
    disable_thinking: bool = True
    max_retries: int = 2
    retry_backoff_s: float = 0.4
    reasoning_mode: str | None = None  # None delegates to disable_thinking ('fast' vs 'thinking')
    reasoning_effort: str | None = None  # 'low' | 'medium' | 'high'
    reasoning_budget_tokens: int | None = None
    top_p: float | None = None
    min_p: float | None = None
    repeat_penalty: float | None = None
    seed: int | None = None
    stream: bool = False


@dataclass(frozen=True, slots=True)
class LocalLLMReply:
    """Structured response from a local LLM call (positional 4-arg construction preserved)."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    wall_ms: float
    thinking: str = ""
    reasoning_tokens: int = 0
    reasoning_mode: str = "fast"
    ttft_ms: float = 0.0
    tok_per_sec: float = 0.0
    usage_reported: bool = True
    finish_reason: str | None = None


def _extract_http_error_detail(exc: urllib.error.HTTPError) -> str:
    """Safely extract a concise error description from an HTTP error body."""
    try:
        raw = exc.read().decode("utf-8", errors="replace").strip()
    except Exception:
        return exc.reason or "HTTP error"
    if not raw:
        return str(exc.reason or "HTTP error")
    try:
        parsed = json.loads(raw)
        err = parsed.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or err.get("type") or raw[:300])
        if err:
            return str(err)[:300]
    except ValueError:
        pass
    return raw[:300]


def _estimate_tokens(text: str) -> int:
    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, len(stripped) // 4)


class LocalLLMClient:
    """Minimal stdlib HTTP client with fast/thinking/extended modes and SSE streaming."""

    def __init__(self, cfg: LocalLLMConfig | None = None) -> None:
        self.cfg = cfg or LocalLLMConfig()

    def _open_with_retry(self, payload: dict, *, stream: bool):
        scheme = urllib.parse.urlparse(self.cfg.endpoint_url).scheme.lower()
        if scheme not in ("http", "https"):
            raise ValueError(f"Unsupported LLM endpoint URL scheme {scheme!r}; only http/https allowed")
        raw_body = json.dumps(payload).encode("utf-8")
        retries = max(0, int(self.cfg.max_retries))
        headers = {"Content-Type": "application/json"}
        if stream:
            headers["Accept"] = "text/event-stream"
        for attempt in range(retries + 1):
            req = urllib.request.Request(self.cfg.endpoint_url, data=raw_body, headers=headers)
            try:
                return urllib.request.urlopen(req, timeout=self.cfg.timeout_s)
            except urllib.error.HTTPError as exc:
                detail = _extract_http_error_detail(exc)
                if exc.code in _RETRYABLE_HTTP_CODES and attempt < retries:
                    delay = self.cfg.retry_backoff_s * (2**attempt)
                    logger.warning("LLM HTTP %s (%s); retrying in %.2fs", exc.code, detail, delay)
                    time.sleep(delay)
                    continue
                raise urllib.error.HTTPError(
                    exc.url, exc.code, f"{exc.msg}: {detail}", exc.hdrs, None
                ) from None
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt < retries:
                    delay = self.cfg.retry_backoff_s * (2**attempt)
                    logger.warning("LLM transport error (%s); retrying in %.2fs", exc, delay)
                    time.sleep(delay)
                    continue
                raise
        raise RuntimeError("unreachable retry loop termination")

    def _post_json(self, payload: dict) -> dict:
        with self._open_with_retry(payload, stream=False) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _prepare_request(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        reasoning_mode: str | None = None,
        stream: bool = False,
        response_format: dict | None = None,
        top_p: float | None = None,
        min_p: float | None = None,
        repeat_penalty: float | None = None,
        seed: int | None = None,
        stop: list[str] | tuple[str, ...] | None = None,
    ) -> tuple[dict, str]:
        mode = resolve_reasoning_mode(
            reasoning_mode if reasoning_mode is not None else self.cfg.reasoning_mode,
            question=user_prompt,
            disable_thinking=self.cfg.disable_thinking,
        )
        profile = REASONING_MODES[mode]

        sys_msg = system_prompt or ""
        if profile.reasoning_hint and profile.reasoning_hint not in sys_msg:
            sys_msg = f"{sys_msg}\n{profile.reasoning_hint}".strip() if sys_msg else profile.reasoning_hint
        if profile.system_suffix and profile.system_suffix not in sys_msg:
            sys_msg = f"{sys_msg} {profile.system_suffix}".strip() if sys_msg else profile.system_suffix

        resolved_max_tokens = self.cfg.max_tokens if max_tokens is None else max_tokens
        if profile.min_max_tokens is not None:
            resolved_max_tokens = max(resolved_max_tokens, profile.min_max_tokens)
            if self.cfg.reasoning_budget_tokens is not None and mode == "extended":
                resolved_max_tokens = max(resolved_max_tokens, self.cfg.reasoning_budget_tokens)
        if self.cfg.ctx_tokens > 512:
            resolved_max_tokens = min(resolved_max_tokens, max(256, self.cfg.ctx_tokens - 512))

        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.cfg.temperature if temperature is None else temperature,
            "max_tokens": resolved_max_tokens,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": profile.enable_thinking},
        }
        effort = self.cfg.reasoning_effort or (profile.reasoning_effort if profile.enable_thinking else None)
        if effort is not None:
            payload["reasoning_effort"] = effort
        if stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}

        # Optional modern generation parameters (sent only when explicitly set)
        eff_top_p = self.cfg.top_p if top_p is None else top_p
        eff_min_p = self.cfg.min_p if min_p is None else min_p
        eff_rep = self.cfg.repeat_penalty if repeat_penalty is None else repeat_penalty
        eff_seed = self.cfg.seed if seed is None else seed
        if eff_top_p is not None:
            payload["top_p"] = eff_top_p
        if eff_min_p is not None:
            payload["min_p"] = eff_min_p
        if eff_rep is not None:
            payload["repeat_penalty"] = eff_rep
        if eff_seed is not None:
            payload["seed"] = eff_seed
        if stop:
            payload["stop"] = list(stop)
        if response_format is not None:
            payload["response_format"] = response_format

        return payload, mode

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        reasoning_mode: str | None = None,
        stream: bool | None = None,
        response_format: dict | None = None,
        top_p: float | None = None,
        min_p: float | None = None,
        repeat_penalty: float | None = None,
        seed: int | None = None,
        stop: list[str] | tuple[str, ...] | None = None,
        on_event: Callable[[ThinkingEvent], None] | None = None,
        on_think: Callable[[str], None] | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> LocalLLMReply:
        """Send a chat request (non-streaming or SSE streaming) with think/answer separation."""
        use_stream = self.cfg.stream if stream is None else stream
        if on_think is not None or on_token is not None or on_event is not None:
            if stream is None:
                use_stream = True

        if use_stream:
            return self.stream_chat(
                system_prompt,
                user_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_mode=reasoning_mode,
                response_format=response_format,
                top_p=top_p,
                min_p=min_p,
                repeat_penalty=repeat_penalty,
                seed=seed,
                stop=stop,
                on_event=on_event,
                on_think=on_think,
                on_token=on_token,
            )

        payload, mode = self._prepare_request(
            system_prompt,
            user_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            reasoning_mode=reasoning_mode,
            stream=False,
            response_format=response_format,
            top_p=top_p,
            min_p=min_p,
            repeat_penalty=repeat_penalty,
            seed=seed,
            stop=stop,
        )
        t0 = time.perf_counter()
        data = self._post_json(payload)
        wall_ms = max(0.01, (time.perf_counter() - t0) * 1000.0)

        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        raw_content = msg.get("content") or ""
        raw_reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        thinking, text = split_thinking_and_answer(raw_content, raw_reasoning)
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        reasoning_tokens = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        if not reasoning_tokens and thinking:
            reasoning_tokens = _estimate_tokens(thinking)

        if not text and completion_tokens > 0 and not thinking:
            logger.warning(
                "LLM returned empty content with %d completion tokens (possible thinking-token exhaustion)",
                completion_tokens,
            )
        tps = round((completion_tokens / (wall_ms / 1000.0)), 1) if completion_tokens and wall_ms > 0 else 0.0
        return LocalLLMReply(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            wall_ms=round(wall_ms, 2),
            thinking=thinking,
            reasoning_tokens=reasoning_tokens,
            reasoning_mode=mode,
            ttft_ms=round(wall_ms, 2),
            tok_per_sec=tps,
            usage_reported=completion_tokens > 0,
            finish_reason=choice.get("finish_reason"),
        )

    def stream_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        reasoning_mode: str | None = None,
        response_format: dict | None = None,
        top_p: float | None = None,
        min_p: float | None = None,
        repeat_penalty: float | None = None,
        seed: int | None = None,
        stop: list[str] | tuple[str, ...] | None = None,
        on_event: Callable[[ThinkingEvent], None] | None = None,
        on_think: Callable[[str], None] | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> LocalLLMReply:
        """Stream OpenAI-compatible SSE chunks, dispatching live think/answer callbacks."""
        payload, mode = self._prepare_request(
            system_prompt,
            user_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            reasoning_mode=reasoning_mode,
            stream=True,
            response_format=response_format,
            top_p=top_p,
            min_p=min_p,
            repeat_penalty=repeat_penalty,
            seed=seed,
            stop=stop,
        )

        parser = StreamingThinkParser()
        think_parts: list[str] = []
        answer_parts: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        reasoning_tokens = 0
        ttft_ms = 0.0
        finished = False
        finish_reason = None
        t0 = time.perf_counter()

        def emit(kind: str, delta: str) -> None:
            if not delta:
                return
            nonlocal ttft_ms
            now_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if ttft_ms == 0.0:
                ttft_ms = now_ms
            if kind == "think":
                think_parts.append(delta)
                if on_think is not None:
                    on_think(delta)
                if on_event is not None:
                    on_event(ThinkingEvent("thinking", "think_delta", delta, now_ms, mode))
            else:
                answer_parts.append(delta)
                if on_token is not None:
                    on_token(delta)
                if on_event is not None:
                    on_event(ThinkingEvent("answer", "answer_delta", delta, now_ms, mode))

        with self._open_with_retry(payload, stream=True) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                if line.startswith("data:"):
                    line = line[5:].strip()
                if line == "[DONE]":
                    finished = True
                    break
                try:
                    chunk = json.loads(line)
                except ValueError:
                    continue
                if chunk.get("error"):
                    raise RuntimeError("inference server returned a stream error")
                usage = chunk.get("usage")
                if isinstance(usage, dict):
                    prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                    completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
                    reasoning_tokens = int(
                        (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or reasoning_tokens
                    )
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                finish_reason = choices[0].get("finish_reason") or finish_reason
                delta = choices[0].get("delta") or choices[0].get("message") or {}
                r_delta = delta.get("reasoning_content") or delta.get("reasoning") or ""
                c_delta = delta.get("content") or ""
                for kind, piece in parser.feed(content_delta=c_delta, reasoning_delta=r_delta):
                    emit(kind, piece)

        for kind, tail in parser.flush():
            emit(kind, tail)

        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        thinking = "".join(think_parts).strip()
        answer = "".join(answer_parts).strip()
        if not reasoning_tokens and thinking:
            reasoning_tokens = _estimate_tokens(thinking)
        reported = completion_tokens > 0
        if not completion_tokens:
            completion_tokens = _estimate_tokens(thinking) + _estimate_tokens(answer)
        decode_ms = (wall_ms - ttft_ms) if (ttft_ms > 0.0 and wall_ms > ttft_ms + 5.0 and completion_tokens > 1) else wall_ms
        tps = round((completion_tokens / (decode_ms / 1000.0)), 1) if completion_tokens and decode_ms > 0 else 0.0

        return LocalLLMReply(
            text=answer,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            wall_ms=wall_ms,
            thinking=thinking,
            reasoning_tokens=reasoning_tokens,
            reasoning_mode=mode,
            ttft_ms=ttft_ms or wall_ms,
            tok_per_sec=tps,
            usage_reported=reported,
            finish_reason=finish_reason or (None if finished else "interrupted"),
        )

    def __call__(self, system_prompt: str, user_prompt: str) -> str:
        return self.chat(system_prompt, user_prompt).text
