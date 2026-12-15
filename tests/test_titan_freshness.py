"""Test diagnostic verdicts on synthetic rows. Run the independent CLI to judge a real wheel."""

import json
from types import SimpleNamespace

import pytest

from scripts import verify_titan_freshness as gate


def synthetic_memory(value, prompt="73 MHz → 91 MHz", revision=2):
    class Memory:
        def __init__(self, *, save_dir, namespace, embed_provider):
            assert namespace == "repro_0" and embed_provider == "hash_offline"
            assert not save_dir.exists()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def ingest_many(self, facts):
            assert len(facts) in (1, 20)
            self.initial = len(facts) == 1

        def ask_context_dynamic(self, question):
            assert question == "At what frequency does Sensor Zorb transmit?"
            row = SimpleNamespace(
                retrieved_value="73 MHz" if self.initial else value,
                prompt_context="73 MHz" if self.initial else prompt,
                mode="synthetic",
                revision=1 if self.initial else revision,
            )
            return {"context": row, "bpcn_gate": None}

    return Memory


def invoke(monkeypatch, capsys, memory):
    monkeypatch.setattr(gate, "installation", lambda *args: (memory, "fixture", 0))
    code = gate.main(["--wheel", "synthetic.whl", "--sha256", "0" * 64])
    return code, json.loads(capsys.readouterr().out)


def test_diagnostic_reports_failure_for_old_direct_field_even_on_hit(monkeypatch, capsys):
    code, report = invoke(monkeypatch, capsys, synthetic_memory("73 MHz", revision=1))
    assert report["current"]["benchmark_hit"] and report["current"]["prompt_has_current"]
    assert report["same_revision"] and report["current"]["revision"] == 1
    assert code == 1 and report["result"] == "FAIL" and report["issues"] == ["stale_direct_value"]


@pytest.mark.parametrize("value", [None, "", "191 MHz", "old 73 MHz or new 91 MHz"])
def test_direct_value_requires_complete_match(value):
    report = gate.diagnose(synthetic_memory(value))
    assert report["result"] == "FAIL" and report["issues"] == ["missing_or_wrong_direct_value"]


def test_serialized_hit_is_not_a_prompt_hit():
    report = gate.diagnose(synthetic_memory("91 MHz", prompt="191 MHz"))
    assert report["current"]["benchmark_hit"] and not report["current"]["prompt_has_current"]
    assert report["result"] == "FAIL" and report["issues"] == ["current_value_missing_in_prompt"]


def test_positive_control_requires_matching_prompt_and_direct_field(monkeypatch, capsys):
    code, report = invoke(monkeypatch, capsys, synthetic_memory("91 MHz"))
    assert code == 0 and report["result"] == "PASS" and report["issues"] == []
    assert not report["same_revision"] and report["direct_value_current"]


def test_changed_fixture_is_not_run_and_no_python_from_it_executes(monkeypatch, capsys, tmp_path):
    path = tmp_path / "run.py"
    path.write_text('FACTS: list = []\nQUERIES: list = []\nraise AssertionError("runner executed")\n')
    monkeypatch.setattr(gate, "FIXTURE", path)
    code, report = invoke(monkeypatch, capsys, synthetic_memory("91 MHz"))
    assert code == 3 and report["result"] == "NOT RUN" and report["reason"] == "corpus_changed"
    assert "current" not in report
