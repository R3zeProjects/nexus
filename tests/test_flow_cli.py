"""Portable CLI boundary tests; no GGUF weights needed for argument checks."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

START = Path(__file__).resolve().parents[1] / "start.py"


def call(*args):
    return subprocess.run([sys.executable, str(START), *args], text=True, capture_output=True, timeout=60)


@pytest.mark.parametrize("extra,expected", [
    (["--flow", "-1"], "invalid choice"),
    (["--context", "512", "--batch", "64", "--ubatch", "65"], "ubatch"),
    (["--reserve-mib", "-1"], "Memory limits"),
    (["--max-tokens", "512", "--context", "512"], "--max-tokens"),
    (["--threads", "0"], "threads"),
    (["--raw", "--effort", "low"], "not allowed"),
])
def test_bad_flags_rejected_before_model_access(extra, expected):
    out = call("ask", "--prompt", "Hi", "--model", "unused.gguf", *extra)
    assert out.returncode == 2 and expected in out.stderr and not out.stdout


def test_incomplete_gguf_diagnosable_but_not_usable():
    worker, header = os.environ.get("NEXUS_ENGINE"), os.environ.get("NEXUS_QWEN4_HEADER")
    if not worker or not header:
        pytest.skip("set NEXUS_ENGINE and NEXUS_QWEN4_HEADER")
    source = ["--model", header, "--worker", worker]
    doctor = call("doctor", *source)
    assert doctor.returncode == 0
    data = json.loads(doctor.stdout)
    assert not data["selection"]["metadata"]["payload_complete"]
    assert data["selection"]["architecture"] == "qwen4exp"
    assert data["selection"]["backend"] == "CPU"
    request = call("ask", "--prompt", "One", *source)
    assert request.returncode == 2 and "incomplete_gguf_payload" in request.stderr


def test_all_profiles_refuse_unsupported_effort_without_fallback():
    worker, model = os.environ.get("NEXUS_ENGINE"), os.environ.get("NEXUS_Q5_GGUF")
    if not worker or not model:
        pytest.skip("set NEXUS_ENGINE and NEXUS_Q5_GGUF")
    for profile in ("compact", "balanced", "long"):
        result = call("ask", "--prompt", "Hi", "--worker", worker, "--model", model, "--effort", "off",
                      "--profile", profile, "--max-tokens", "1")
        assert result.returncode == 2 and "reasoning_effort_requires_qwen4_chat" in result.stderr


def test_anchor_cli_refuses_invalid_policy_and_unsupported_measurements():
    worker, model = os.environ.get("NEXUS_ENGINE"), os.environ.get("NEXUS_Q5_GGUF")
    if not worker or not model:
        pytest.skip("set NEXUS_ENGINE and NEXUS_Q5_GGUF")
    flags = ["--model", model, "--worker", worker, "--dense-policy", "anchor"]
    no_cap = call("doctor", *flags)
    assert no_cap.returncode == 2 and "positive dense window" in no_cap.stderr
    plan = call("doctor", *flags, "--dense-window-mib", "144", "--decode-policy", "bands")
    assert plan.returncode == 0
    data = json.loads(plan.stdout)
    assert data["gpu_admission"] == "BLOCKED" and data["gpu_metrics"] == "NOT_MEASURED"
    assert data["vram_ratio"] is None and data["combined_pass"] is False
    assert data["selection"]["dense_policy"] == "anchor" and data["selection"]["decode_policy"] == "bands"
    for extra in (["--decode-policy", "guess"], ["--dense-policy", "invalid"]):
        assert call("doctor", *flags, *extra).returncode == 2
