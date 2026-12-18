"""Chat & AI Assistant Engine with OpenAI-compatible streaming + NexusMemory."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

from ..config import StudioConfig


class ChatEngine:
    """Multi-session AI Chat engine with persistent threads, SSE streaming, and NexusMemory."""

    def __init__(self, cfg: StudioConfig, registry=None) -> None:
        self.cfg = cfg
        self.registry = registry
        self._memory = None
        self._memory_ready = False

    # --- nexus-simple LocalLLMClient streaming (default backend) -------------

    def _stream_nexus_simple(self, sys_text, history, user_message, temperature, max_tokens):
        """Stream tokens via nexus_simple.runtimes.local_llm.LocalLLMClient (think/answer split)."""
        import queue
        import threading

        from nexus_simple.runtimes.local_llm import LocalLLMClient, LocalLLMConfig

        base = self.cfg.llm_base_url.rstrip("/")
        client = LocalLLMClient(
            LocalLLMConfig(
                endpoint_url=f"{base}/chat/completions",
                model=self.cfg.llm_model,
                max_tokens=int(max_tokens or self.cfg.llm_max_tokens),
                temperature=float(self.cfg.llm_temperature if temperature is None else temperature),
                disable_thinking=bool(self.cfg.llm_disable_thinking),
                timeout_s=180.0,
            )
        )
        transcript = ""
        for m in history:
            who = "User" if m["role"] == "user" else "Assistant"
            transcript += f"{who}: {m['content'][:1500]}\n"
        user_prompt = (f"[Conversation so far]\n{transcript}\n[New message]\n" if transcript else "") + user_message

        q: "queue.Queue" = queue.Queue()
        result: Dict[str, Any] = {}

        def run() -> None:
            try:
                reply = client.stream_chat(
                    sys_text,
                    user_prompt,
                    on_token=lambda d: q.put({"type": "delta", "content": d}),
                    on_think=lambda d: q.put({"type": "think", "content": d}),
                )
                if reply.finish_reason in ("interrupted", "error", "cancelled", "canceled", "length"):
                    raise RuntimeError("incomplete local generation")
                result["stats"] = {
                    "prompt_tokens": reply.prompt_tokens,
                    "completion_tokens": reply.completion_tokens,
                    "tok_per_sec": reply.tok_per_sec,
                    "ttft_ms": reply.ttft_ms,
                }
            except Exception as exc:  # surfaced to caller
                result["error"] = exc
            finally:
                q.put(None)

        threading.Thread(target=run, daemon=True).start()
        while True:
            ev = q.get()
            if ev is None:
                break
            yield ev
        if "error" in result:
            raise result["error"]
        if "stats" in result:
            yield {"type": "stats", **result["stats"]}

    def close(self) -> None:
        if self._memory is not None and hasattr(self._memory, "close"):
            try:
                self._memory.close()
            except Exception:
                pass
            self._memory = None

    def _get_memory(self):
        if not self.cfg.use_nexus_memory:
            return None
        if self._memory_ready:
            return self._memory
        self._memory_ready = True
        try:
            from nexus_simple import NexusMemory

            mem_dir = Path(self.cfg.data_dir) / "nexus_memory"
            mem_dir.mkdir(parents=True, exist_ok=True)
            self._memory = NexusMemory(
                save_dir=str(mem_dir),
                namespace="nexus_studio",
                embed_provider="hash_offline",
                use_bpcn=False,
            )
        except Exception:
            self._memory = None
        return self._memory

    # --- Thread persistence ---------------------------------------------------

    def _thread_path(self, thread_id: str) -> Path:
        safe = "".join(c for c in thread_id if c.isalnum() or c in "-_")
        return self.cfg.chats_dir / f"{safe}.json"

    def list_threads(self) -> List[Dict[str, Any]]:
        threads: List[Dict[str, Any]] = []
        for p in sorted(
            self.cfg.chats_dir.glob("*.json"),
            key=lambda x: x.stat().st_mtime,
            reverse=True,
        ):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                threads.append(
                    {
                        "id": data["id"],
                        "title": data.get("title", "New Chat"),
                        "updated_at": data.get("updated_at", p.stat().st_mtime),
                        "message_count": len(data.get("messages", [])),
                    }
                )
            except Exception:
                continue
        return threads

    def create_thread(self, title: str = "New Chat") -> Dict[str, Any]:
        tid = uuid.uuid4().hex[:12]
        data = {
            "id": tid,
            "title": title,
            "created_at": time.time(),
            "updated_at": time.time(),
            "messages": [],
        }
        self._thread_path(tid).write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return data

    def get_thread(self, thread_id: str) -> Dict[str, Any]:
        p = self._thread_path(thread_id)
        if not p.exists():
            return self.create_thread()
        return json.loads(p.read_text(encoding="utf-8"))

    def delete_thread(self, thread_id: str) -> bool:
        p = self._thread_path(thread_id)
        if p.exists():
            p.unlink()
            return True
        return False

    def save_thread(self, thread: Dict[str, Any]) -> None:
        thread["updated_at"] = time.time()
        self._thread_path(thread["id"]).write_text(
            json.dumps(thread, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # --- Memory inspection ----------------------------------------------------

    def memory_stats(self) -> Dict[str, Any]:
        mem = self._get_memory()
        if mem is None:
            return {"enabled": False, "facts": []}
        try:
            facts = mem.list_facts()
            stats = mem.stats() if hasattr(mem, "stats") else {}
            return {"enabled": True, "stats": stats, "facts": facts[:50]}
        except Exception as exc:
            return {"enabled": False, "error": str(exc), "facts": []}

    def memory_ingest(self, text: str) -> Dict[str, Any]:
        mem = self._get_memory()
        if mem is None:
            return {"ok": False, "error": "nexus_simple not available"}
        mem.ingest(text)
        return {"ok": True}

    # --- Provider model discovery --------------------------------------------

    def list_models(self) -> Dict[str, Any]:
        base = self.cfg.llm_base_url.rstrip("/")
        url = f"{base}/models"
        req = urllib.request.Request(url, method="GET")
        if self.cfg.llm_api_key:
            req.add_header("Authorization", f"Bearer {self.cfg.llm_api_key}")
        try:
            with urllib.request.urlopen(req, timeout=4) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                ids = [m.get("id") for m in data.get("data", []) if m.get("id")]
                return {"ok": True, "models": ids, "base_url": base}
        except Exception as exc:
            return {"ok": False, "models": [], "base_url": base, "error": str(exc)}

    # --- Streaming Chat Completion -------------------------------------------

    def stream_chat(
        self,
        thread_id: str,
        user_message: str,
        system_prompt: Optional[str] = None,
        code_context: Optional[Dict[str, str]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        thread = self.get_thread(thread_id)
        if not thread["messages"] and thread.get("title") == "New Chat":
            thread["title"] = user_message.strip().splitlines()[0][:48] or "Chat"

        # Retrieve NexusMemory context if enabled
        mem_ctx = ""
        mem = self._get_memory()
        if mem is not None:
            try:
                ctx = mem.ask_context_dynamic(user_message)
                if isinstance(ctx, dict):
                    ctx = ctx.get("context")
                if isinstance(ctx, str):
                    mem_ctx = ctx
                else:
                    mem_ctx = str(
                        getattr(ctx, "prompt_context", None)
                        or getattr(ctx, "context_text", None)
                        or getattr(ctx, "rendered_context", None)
                        or getattr(ctx, "context", None)
                        or ""
                    )
            except Exception:
                mem_ctx = ""

        # Build OpenAI messages payload
        sys_text = system_prompt or self.cfg.llm_system_prompt
        if mem_ctx:
            sys_text += f"\n\n[NexusMemory Relevant Context]\n{mem_ctx[:2000]}"
        if code_context and code_context.get("content"):
            fname = code_context.get("path", "untitled")
            sys_text += (
                f"\n\n[Active Editor File: {fname}]\n```\n"
                f"{code_context['content'][:8000]}\n```"
            )

        history = thread["messages"][-12:]
        thread["messages"].append(
            {"role": "user", "content": user_message, "ts": time.time()}
        )

        full_reply: list = []
        used_fallback = False
        backend_used = "nexus-simple"

        # Model requirement: support Local (nexus-simple + LM Studio) OR Cloud OpenAI-compatible API
        llm_mode = self.registry.execution_mode("llm") if self.registry else "local"
        use_cloud = llm_mode == "cloud" or (
            llm_mode == "auto"
            and self.registry is not None
            and not self.registry.llm_server_status().get("online")
            and self.registry.cloud_ready("llm")
        )
        status = {"online": True} if use_cloud or not self.registry else self.registry.llm_server_status()
        if not status.get("online"):
            used_fallback = True
            backend_used = "none"
            msg = self._offline_helper(user_message, mem_ctx, status.get("error", "offline"))
            full_reply.append(msg)
            yield {"type": "model_required", "kind": "llm", "content": msg}
        else:
            backend_used = "cloud-openai" if use_cloud else "nexus-simple"
            stream = self._stream_cloud if use_cloud else self._stream_nexus_simple
            try:
                for ev in stream(sys_text, history, user_message, temperature, max_tokens):
                    if ev["type"] == "delta":
                        full_reply.append(ev["content"])
                    yield ev
                if not "".join(full_reply).strip():
                    raise RuntimeError("empty response")
            except Exception:
                # The UI may show a partial answer, but neither a saved turn
                # nor the retrieval store should ever treat it as complete.
                yield {
                    "type": "interrupted" if full_reply else "error",
                    "content": "Response interrupted. Please retry." if full_reply else "No response. Check the model and retry.",
                    "backend": backend_used,
                    "thread_id": thread["id"],
                    "saved": False,
                }
                return

        assistant_text = "".join(full_reply)
        thread["messages"].append(
            {
                "role": "assistant",
                "content": assistant_text,
                "ts": time.time(),
                "offline_fallback": used_fallback,
            }
        )
        self.save_thread(thread)

        # Persist turn into NexusMemory
        if mem is not None and not used_fallback:
            try:
                mem.ingest(f"User: {user_message}\nAssistant: {assistant_text[:600]}")
            except Exception:
                pass

        yield {
            "type": "done",
            "backend": backend_used,
            "model": self.cfg.llm_model,
            "thread_id": thread["id"],
            "title": thread["title"],
            "offline_fallback": used_fallback,
        }

    def _stream_cloud(self, sys_text, history, user_message, temperature, max_tokens):
        """Stream from any OpenAI-compatible Cloud API (OpenRouter, Groq, OpenAI, DeepSeek, etc.)."""
        base = self.cfg.cloud_base_url.rstrip("/")
        url = f"{base}/chat/completions"
        messages = [{"role": "system", "content": sys_text}]
        for m in history:
            messages.append({"role": m["role"], "content": m["content"]})
        messages.append({"role": "user", "content": user_message})
        payload = {
            "model": self.cfg.cloud_llm_model,
            "messages": messages,
            "temperature": temperature if temperature is not None else self.cfg.llm_temperature,
            "max_tokens": max_tokens if max_tokens is not None else self.cfg.llm_max_tokens,
            "stream": True,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "Authorization": f"Bearer {self.cfg.cloud_api_key}",
            },
        )
        finished = False
        with urllib.request.urlopen(req, timeout=120) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line or not line.startswith("data:"):
                    continue
                chunk_str = line[5:].strip()
                if chunk_str == "[DONE]":
                    finished = True
                    break
                chunk = json.loads(chunk_str)
                if chunk.get("error"):
                    raise RuntimeError("cloud stream error")
                choices = chunk.get("choices") or []
                if not choices:  # provider usage record
                    continue
                reason = choices[0].get("finish_reason")
                if reason in ("interrupted", "error", "cancelled", "canceled", "length"):
                    raise RuntimeError("incomplete cloud generation")
                finished = finished or bool(reason)
                delta = (choices[0].get("delta") or {}).get("content")
                if delta:
                    yield {"type": "delta", "content": delta}
        if not finished:
            raise RuntimeError("cloud stream closed without a terminal event")

    def _offline_helper(self, prompt: str, mem_ctx: str, err: str) -> str:
        lines = [
            f"Warning: LLM server is not responding (`{self.cfg.llm_base_url}` — `{err}`).",
            "",
            "Chat requires a **Local LLM** or a **Cloud API**:",
            "- **Local (Recommended):** Open **Models -> Start Local LLM** to launch LM Studio and load a GPU-compatible model (e.g. `qwen3-8b`).",
            "- **Cloud:** Open **Models** or **Settings**, switch LLM routing to **Cloud**, and enter your OpenRouter / Groq / OpenAI API key.",
        ]
        if mem_ctx:
            lines += ["", "**Retrieved from local NexusMemory:**", mem_ctx[:1000]]
        lines += [
            "",
            "All other studio modules (**Code**, **Image**, **Video**, **Voice**, **Audio**, **3D**) remain available.",
        ]
        return "\n".join(lines)
