"""Literal allowlist and input validation for the explicit single-turn protocol."""

from __future__ import annotations

PROTOCOL = "titan-session/7"
SCOPE = "resident_single_turn"
READY = {"chat_template", "chat_status"}
# A client never interprets template source, and will not accept names from a
# mismatched catalog revision. A name is a wire framing, not a model architecture.
NAMES = frozenset(
    {
        "bailing",
        "bailing-think",
        "bailing2",
        "chatglm3",
        "chatglm4",
        "chatml",
        "command-r",
        "deepseek",
        "deepseek-ocr",
        "deepseek2",
        "deepseek3",
        "exaone-moe",
        "exaone3",
        "exaone4",
        "falcon3",
        "gemma",
        "gigachat",
        "glmedge",
        "gpt-oss",
        "granite",
        "granite-4.0",
        "granite-4.1",
        "grok-2",
        "hunyuan-dense",
        "hunyuan-moe",
        "hunyuan-vl",
        "kimi-k2",
        "llama2",
        "llama2-sys",
        "llama2-sys-bos",
        "llama2-sys-strip",
        "llama3",
        "llama4",
        "megrez",
        "minicpm",
        "mistral-v1",
        "mistral-v3",
        "mistral-v3-tekken",
        "mistral-v7",
        "mistral-v7-tekken",
        "monarch",
        "openchat",
        "orion",
        "pangu-embedded",
        "phi3",
        "phi4",
        "rwkv-world",
        "seed_oss",
        "smolvlm",
        "solar-open",
        "vicuna",
        "vicuna-orca",
        "yandex",
        "zephyr",
    }
)


def recognized(record: dict) -> bool:
    state = record.get("chat_status")
    name = record.get("chat_template")
    if state == "ready":
        return type(name) is str and name in NAMES
    return state in ("missing", "unsupported") and name is None


def fields(chat: bool, system: str | None) -> dict:
    if type(chat) is not bool:
        raise ValueError("invalid chat flag")
    if system is not None:
        if not chat or type(system) is not str or len(system) > 65536 or "\0" in system:
            raise ValueError("invalid system message")
        try:
            if len(system.encode("utf-8")) > 65536:
                raise ValueError("system message too large")
        except UnicodeError:
            raise ValueError("invalid system encoding") from None
        return {"chat": True, "system": system}
    return {"chat": True} if chat else {}
