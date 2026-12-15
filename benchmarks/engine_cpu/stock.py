"""Resident, non-streaming v0.7.4 vs standalone CPU. Always compare *external* request latency."""

import runpy
from pathlib import Path

BASE = "ca8ba5dcb3c320b23a0d600673d9ead735b5af7b"
kit = runpy.run_path(str(Path(__file__).with_name("run.py")))
digest, identify = kit["digest"], kit["identify"]


def check_ready(row, role, policy):
    if role == "A":
        required = {
            "event": "ready",
            "product": "nexus-engine",
            "backend": "CPU",
            "flow_protocol": 2,
            "threads": 1,
            "threads_batch": 1,
            "weight_only": policy,
            "reuse": False,
            "repack": False,
            "requested_k_cache": "f32",
            "requested_v_cache": "f32",
        }
    else:
        required = {
            "event": "ready",
            "protocol": "titan-session/1",
            "backend": "cpu",
            "profile": "direct",
            "history": False,
            "cross_request_kv": False,
            "vocabulary": 32000,
            "context": 128,
        }
    for key, value in required.items():
        if row.get(key) != value:
            raise ValueError(f"{role}: unexpected {key} at startup ({row.get('reason')})")


def check_reply(row, role, number, length, steps):
    if (
        row.get("event") != "result"
        or row["id"] != number
        or row["input_tokens"] != length
        or row["generated_tokens"] != steps
        or row["finish_reason"] != "length"
        or len(row["token_ids"]) != steps
        or not row["output"]
    ):
        raise ValueError(f"{role}: unexpected result ({row.get('reason')})")
    if role == "A":
        if row["generator_calls"] != 1 or row["reused_tokens"] or row["prompt_tokens_evaluated"] != length:
            raise ValueError("unexpected legacy cache/reuse")
    elif not row["generation"] or row["completed"] != number or row["live_payload_bytes"]:
        raise ValueError("unexpected standalone session state")


def parity(rows, expected):
    return all(r["ids"] == expected and r["output"] == rows[0]["output"] for r in rows)
