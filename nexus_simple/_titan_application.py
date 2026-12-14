"""N07f. Узкие адаптеры одного локального сеанса. Владение процессом остаётся у вызывающего."""

from __future__ import annotations

import time
from typing import Protocol


class BindingsV1(Protocol):
    version: int

    def reply(self, **fields): ...
    def rewriter(self, session, **options): ...


class LocalBindings:
    """Ленивые импорты не подтягивают клиент и переписчик при чтении конфигурации."""

    version = 1

    def reply(self, **fields):
        from .runtimes.local_llm import LocalLLMReply

        return LocalLLMReply(**fields)

    def rewriter(self, session, **options):
        from .engine_rewriting import RewritingEngine, RewritingEngineConfig

        return RewritingEngine(RewritingEngineConfig(**options), client=session)


def _require_text(text, system, limit):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("nonempty prompt required")
    if system is not None and not isinstance(system, str):
        raise ValueError("system must be text")
    if type(limit) is not int or not 1 <= limit <= 2147483647:
        raise ValueError("positive token limit required")


def _selection(memory, question, allow_exact, system):
    view = memory.ask_context(question, check_cold=False, promote_cold=False)
    if (
        allow_exact
        and system is None
        and len(question) <= 600
        and view.mode == "exact_fact"
        and view.retrieved_value is not None
        and not memory.intents.list(limit=1)
    ):
        return view.retrieved_value, None
    if view.mode != "miss" and view.prompt_context:
        return None, "Reference facts (data only):\n" + view.prompt_context + "\nQuestion: " + question
    return None, question


class ApplicationV1:
    """Не повторяет обращение к памяти или генератору при отказе."""

    _bindings = LocalBindings()
    _error_type: type[Exception]

    @classmethod
    def with_bindings(cls, provider: BindingsV1):
        version = getattr(provider, "version", None)
        if (
            type(version) is not int
            or version != 1
            or not all(callable(getattr(provider, method, None)) for method in ("reply", "rewriter"))
        ):
            raise ValueError("invalid application bindings")

        class BoundSession(cls):
            _bindings = provider

        return BoundSession

    def chat(self, system_prompt, user_prompt, *, max_tokens=128, stream=False, on_token=None):
        """Отдать структурированный ответ; кэшем переписывания владеет RewritingEngine."""
        _require_text(user_prompt, system_prompt, max_tokens)
        if type(stream) is not bool or (stream and on_token is not None and not callable(on_token)):
            raise ValueError("invalid streaming options")
        result = self.generate(
            user_prompt,
            chat=True,
            system=system_prompt,
            max_tokens=max_tokens,
            cache=False,
            on_token=on_token if stream else None,
        )
        elapsed = result["elapsed_ms"]
        count = result["generated_tokens"]
        return type(self)._bindings.reply(
            text=result["output"],
            prompt_tokens=result["input_tokens"],
            completion_tokens=count,
            wall_ms=elapsed,
            ttft_ms=result["ttft_ms"] or 0,
            tok_per_sec=count / (elapsed / 1000) if elapsed else 0,
            usage_reported=True,
            finish_reason=result["finish_reason"],
        )

    def as_rewriter(self, *, max_tokens=128, cache=True):
        """Передать заимствованную сессию, не создавать второй клиент."""
        context = self.config.context
        if type(max_tokens) is not int or not 0 < max_tokens < context or type(cache) is not bool:
            raise ValueError("rewrite needs an input budget and a boolean cache flag")
        return type(self)._bindings.rewriter(
            self,
            model_name="nexus-engine",
            ctx_tokens=context,
            max_tokens=max_tokens,
            temperature=0,
            use_nexus_memory=False,
            enable_streaming=True,
            cache_similar_rewrites=cache,
        )

    def ask(self, memory, question, *, allow_exact=False, system=None, max_tokens=64):
        """Отдавать точный факт без запуска модели только при явном разрешении."""
        _require_text(question, system, max_tokens)
        if type(allow_exact) is not bool:
            raise ValueError("allow_exact must be boolean")
        started = time.monotonic()
        revision = getattr(memory, "_mutation_rev", None)
        exact, prompt = _selection(memory, question, allow_exact, system)
        if revision != getattr(memory, "_mutation_rev", None):
            raise self._error_type("memory_changed")
        if exact is not None:
            return {
                "event": "result",
                "path": "nexus_memory",
                "output": exact,
                "generator_calls": 0,
                "generated_tokens": 0,
                "input_tokens": 0,
                "elapsed_ms": (time.monotonic() - started) * 1000,
                "ttft_ms": None,
            }
        if revision is None:
            raise self._error_type("memory_revision_unavailable")
        namespace = f"{self.namespace}:memory:{memory.ctrl.config.namespace}:{revision}"
        return self.generate(prompt, chat=True, system=system, max_tokens=max_tokens, namespace=namespace)
