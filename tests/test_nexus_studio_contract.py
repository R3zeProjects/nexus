"""Integration seams: partial replies and path changes must not pollute caches."""

import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from nexus_simple.runtimes.local_llm import LocalLLMClient, LocalLLMReply
from nexus_studio.config import StudioConfig
from nexus_studio.engines.chat_engine import ChatEngine
from nexus_studio.engines.image_engine import ImageStudioEngine


@pytest.fixture
def chat(tmp_path):
    cfg = StudioConfig(data_dir=str(tmp_path))
    cfg.chats_dir.mkdir(parents=True, exist_ok=True)
    instance = ChatEngine(cfg)
    instance._memory_ready = True
    instance._memory = Mock()
    instance._memory.ask_context_dynamic.return_value = {"context": SimpleNamespace(prompt_context="pine")}
    tid = instance.create_thread()["id"]
    return instance, tid


@pytest.mark.parametrize("failure", ["before", "after", "interrupted", "length", "success"])
def test_local_completion_contract(chat, failure):
    instance, tid = chat

    def fake(system, user, *, on_token, on_think):
        assert system.endswith("\npine")
        if failure == "before":
            raise OSError("fixture")
        on_token("piece")
        if failure == "after":
            raise OSError("fixture")
        stop = "stop" if failure == "success" else failure
        return LocalLLMReply("piece", 1, 1, 1, finish_reason=stop)

    with patch.object(LocalLLMClient, "stream_chat", side_effect=fake):
        rows = list(instance.stream_chat(tid, "hello"))
    history = instance.get_thread(tid)["messages"]
    if failure == "success":
        assert rows[-1]["type"] == "done" and history[-1]["content"] == "piece"
        instance._memory.ingest.assert_called_once()
    else:
        assert rows[-1]["type"] == ("error" if failure == "before" else "interrupted")
        assert not rows[-1]["saved"] and history == []
        instance._memory.ingest.assert_not_called()


@pytest.mark.parametrize(
    "suffix,complete",
    [
        (b"", False),
        (b'data: {"error":{"message":"stream closed"}}\n', False),
        (b'data: {"choices":[{"finish_reason":"stop"}]}\n', True),
        (b"data: [DONE]\n", True),
    ],
)
def test_cloud_terminal_marker(chat, suffix, complete):
    instance, tid = chat
    instance.registry = Mock()
    instance.registry.execution_mode.return_value = "cloud"
    data = b'data: {"choices":[{"delta":{"content":"piece"}}]}\n' + suffix
    with patch("urllib.request.urlopen", return_value=io.BytesIO(data)):
        rows = list(instance.stream_chat(tid, "hello"))
    assert rows[-1]["type"] == ("done" if complete else "interrupted")
    assert bool(instance.get_thread(tid)["messages"]) is complete
    assert instance._memory.ingest.called is complete


def test_image_model_change_with_same_profile(tmp_path):
    pytest.importorskip("nexus_image")
    first = tmp_path / "a" / "model"
    second = tmp_path / "b" / "model"
    for path in (first, second):
        path.mkdir(parents=True)
    engine = ImageStudioEngine(StudioConfig(), assets=None)

    def checkout(path):
        return engine._get_nexus_image("eco", "photo", None, None, str(path))

    with (
        patch("nexus_image.NexusImage", side_effect=lambda **k: SimpleNamespace(**k)),
        patch("nexus_image.z_image_backend.release_heavy_zimage_session") as release,
    ):
        one = checkout(first)
        assert checkout(first / ".." / "model") is one
        release.assert_not_called()
        two = checkout(second)
        release.assert_called_once()
        assert one is not two
        assert Path(two.model_dir) == second.resolve()
        assert len(engine._nexus_instances) == 1
