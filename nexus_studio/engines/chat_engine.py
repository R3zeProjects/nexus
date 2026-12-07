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

    def __init__(self, cfg: StudioConfig) -> None:
        self.cfg = cfg
        self._memory = None
        self._memory_ready = False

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
                    mem_ctx = str(ctx.get("context", "") or "")
                elif isinstance(ctx, str):
                    mem_ctx = ctx
                else:
                    mem_ctx = str(
                        getattr(ctx, "context_text", None)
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

        messages = [{"role": "system", "content": sys_text}]
        for m in thread["messages"][-16:]:
            messages.append({"role": m["role"], "content": m["content"]})
        messages.append({"role": "user", "content": user_message})

        thread["messages"].append(
            {"role": "user", "content": user_message, "ts": time.time()}
        )

        # Call OpenAI-compatible /chat/completions with stream=True
        base = self.cfg.llm_base_url.rstrip("/")
        url = f"{base}/chat/completions"
        payload = {
            "model": self.cfg.llm_model,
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
            },
        )
        if self.cfg.llm_api_key:
            req.add_header("Authorization", f"Bearer {self.cfg.llm_api_key}")

        full_reply = []
        used_fallback = False
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    chunk_str = line[5:].strip()
                    if chunk_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(chunk_str)
                        delta = (
                            chunk.get("choices", [{}])[0]
                            .get("delta", {})
                            .get("content")
                        )
                        if delta:
                            full_reply.append(delta)
                            yield {"type": "delta", "content": delta}
                    except Exception:
                        continue
        except Exception as exc:
            used_fallback = True
            fallback_msg = self._offline_helper(user_message, mem_ctx, str(exc))
            full_reply.append(fallback_msg)
            yield {"type": "delta", "content": fallback_msg}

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
            "thread_id": thread["id"],
            "title": thread["title"],
            "offline_fallback": used_fallback,
        }

    def _offline_helper(self, prompt: str, mem_ctx: str, err: str) -> str:
        lines = [
            f"⚠️ **LLM-сервер не отвечает** (`{self.cfg.llm_base_url}` — `{err}`).",
            "",
            "Запустите любой бесплатный OpenAI-совместимый сервер и выберите его в **⚙ Settings**:",
            "- **LM Studio** → `http://127.0.0.1:1234/v1`",
            "- **Ollama** → `http://127.0.0.1:11434/v1` (`ollama serve`)",
            "- **llama.cpp** → `http://127.0.0.1:8080/v1`",
            "- **OpenRouter / Groq** → облачный бесплатный tier по API-ключу",
        ]
        if mem_ctx:
            lines += ["", "**Найдено в локальной NexusMemory:**", mem_ctx[:1000]]
        lines += [
            "",
            "💡 При этом все остальные студии (**Code**, **Image**, **Video**, **Audio**, **3D**) полностью работают локально прямо сейчас.",
        ]
        return "\n".join(lines)
