"""Deterministic AI integration tests for reasoning modes and live SSE streaming."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import threading
import tempfile
import unittest
import urllib.error

from nexus_simple import (
    ConsoleThinkingObserver,
    NexusConfig,
    NexusMemory,
    resolve_reasoning_mode,
)
from nexus_simple.local_llm import LocalLLMClient, LocalLLMConfig, StreamingThinkParser


class _ChatHandler(BaseHTTPRequestHandler):
    requests: list[dict] = []
    responses: list[tuple[int, dict]] = []
    sse_chunks: list[list[dict]] = []

    def do_POST(self):  # noqa: N802 - stdlib handler API
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length))
        type(self).requests.append(req)

        if req.get("stream") and type(self).sse_chunks:
            chunks = type(self).sse_chunks.pop(0)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for chunk in chunks:
                line = f"data: {json.dumps(chunk)}\n\n".encode("utf-8")
                self.wfile.write(line)
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        if type(self).responses:
            status, payload = type(self).responses.pop(0)
        else:
            status, payload = 200, {
                "choices": [{"message": {"role": "assistant", "content": "fixture answer"}}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 2},
            }
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format, *_args):
        pass


class LocalAIIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _ChatHandler.requests = []
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _ChatHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.endpoint = f"http://127.0.0.1:{cls.server.server_port}/v1/chat/completions"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def setUp(self):
        _ChatHandler.requests.clear()
        _ChatHandler.responses.clear()
        _ChatHandler.sse_chunks.clear()

    def test_local_client_openai_compatible_contract(self):
        client = LocalLLMClient(LocalLLMConfig(endpoint_url=self.endpoint, model="tiny-fixture"))
        reply = client.chat("system rules", "user question")

        self.assertEqual(reply.text, "fixture answer")
        self.assertEqual(reply.reasoning_mode, "fast")
        self.assertEqual((reply.prompt_tokens, reply.completion_tokens), (9, 2))
        sent = _ChatHandler.requests[-1]
        self.assertEqual(sent["model"], "tiny-fixture")
        self.assertEqual(sent["messages"][1]["content"], "user question")
        self.assertEqual(sent["chat_template_kwargs"], {"enable_thinking": False})

    def test_nexus_chat_uses_retrieved_memory_and_remembers_turn(self):
        with tempfile.TemporaryDirectory() as folder:
            with NexusMemory(
                save_dir=folder,
                llm_url=self.endpoint,
                llm_model="tiny-fixture",
                embed_provider="hash_offline",
                use_bpcn=False,
            ) as memory:
                memory.ingest("The test reactor status is green.")
                result = memory.chat("What is the test reactor status?")
                self.assertEqual(result["answer"], "fixture answer")
                sent = _ChatHandler.requests[-1]
                prompt = sent["messages"][1]["content"]
                self.assertIn("test reactor", prompt.lower())

    def test_local_client_retries_503_and_surfaces_400_detail(self):
        _ChatHandler.responses.extend([
            (503, {"error": {"message": "server busy"}}),
            (200, {"choices": [{"message": {"role": "assistant", "content": "recovered"}}],
                   "usage": {"prompt_tokens": 3, "completion_tokens": 1}}),
        ])
        client = LocalLLMClient(LocalLLMConfig(endpoint_url=self.endpoint, model="tiny", retry_backoff_s=0.01))
        reply = client.chat("sys", "q")
        self.assertEqual(reply.text, "recovered")
        self.assertEqual(len(_ChatHandler.requests), 2)

        _ChatHandler.responses.append((400, {"error": {"message": "exceed_context_size_error"}}))
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            client.chat("sys", "q")
        self.assertIn("exceed_context_size_error", str(ctx.exception))

    def test_reasoning_modes_and_auto_resolution(self):
        self.assertEqual(resolve_reasoning_mode("auto", question="What is Gateway-A port?"), "fast")
        self.assertEqual(resolve_reasoning_mode("auto", question="Compare Gateway-A and Gateway-B latency."), "thinking")
        self.assertEqual(
            resolve_reasoning_mode("auto", question="Analyze and verify whether Gateway-A complies with both latency and mTLS rules."),
            "extended",
        )
        cfg = NexusConfig.from_mapping({
            "llm": {"reasoning_mode": "extended", "stream": True, "top_p": 0.9},
            "retrieval": {"embed_provider": "hash_offline"},
            "bpcn": {"use_bpcn": False},
        })
        with NexusMemory.from_config(cfg) as mem:
            self.assertEqual(mem.llm.cfg.reasoning_mode, "extended")
            self.assertFalse(mem.llm.cfg.disable_thinking)
            self.assertEqual(mem.set_reasoning_mode("fast", stream=False), "fast")
            self.assertTrue(mem.llm.cfg.disable_thinking)

    def test_streaming_think_parser_and_live_stream_ask(self):
        parser = StreamingThinkParser()
        out = []
        for chunk in ("<thi", "nk>Check 91 < 100", " MHz.</thi", "nk>  Yes, compliant."):
            out.extend(parser.feed(content_delta=chunk))
        out.extend(parser.flush())
        think_txt = "".join(t for k, t in out if k == "think")
        ans_txt = "".join(t for k, t in out if k == "answer").strip()
        self.assertEqual(think_txt, "Check 91 < 100 MHz.")
        self.assertEqual(ans_txt, "Yes, compliant.")

        # Test live SSE stream through NexusMemory.stream_ask with both reasoning_content and <think> tags
        _ChatHandler.sse_chunks.append([
            {"choices": [{"delta": {"reasoning_content": "Step 1: frequency=91 MHz. "}}]},
            {"choices": [{"delta": {"content": "<think>Step 2: 91 < 100.</think>Compliant: 91 MHz."}}]},
            {"choices": [], "usage": {"prompt_tokens": 18, "completion_tokens": 14, "completion_tokens_details": {"reasoning_tokens": 9}}},
        ])
        with NexusMemory(
            llm_url=self.endpoint,
            llm_model="qwen3-8b",
            llm_max_tokens=128,
            embed_provider="hash_offline",
            use_bpcn=False,
        ) as mem:
            mem.ingest("The frequency of Sensor Zorb is 91 MHz.")
            buf = io.StringIO()
            observer = ConsoleThinkingObserver(buf)
            events = []
            for ev in mem.stream_ask("Verify frequency compliance.", reasoning_mode="extended"):
                events.append(ev)
                observer(ev)

            stages = [e.stage for e in events]
            self.assertEqual(stages[0], "context")
            self.assertIn("thinking", stages)
            self.assertIn("answer", stages)
            self.assertEqual(stages[-1], "done")
            final_res = events[-1].meta["result"]
            self.assertEqual(final_res["reasoning_mode"], "extended")
            self.assertEqual(final_res["answer"], "Compliant: 91 MHz.")
            self.assertIn("Step 1: frequency=91 MHz.", final_res["thinking"])
            self.assertIn("Step 2: 91 < 100.", final_res["thinking"])
            self.assertEqual(final_res["reasoning_tokens"], 9)
            self.assertGreaterEqual(_ChatHandler.requests[-1]["max_tokens"], 2048)
            self.assertEqual(_ChatHandler.requests[-1]["reasoning_effort"], "high")
            self.assertTrue(_ChatHandler.requests[-1]["chat_template_kwargs"]["enable_thinking"])
            self.assertIn("[THINK (extended)]:", buf.getvalue())
            self.assertIn("[ANSWER]:", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
