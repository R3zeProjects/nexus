"""Verify the checker itself without installing wheels or reading any real databases."""

import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import _titan_cli_probe as probe
from scripts import verify_titan_compact as compact
from scripts import verify_titan_isa as isa
from scripts import verify_titan_memory_cli as gate


def completed(row=None, *, status=0, stdout=None, stderr=""):
    return SimpleNamespace(
        returncode=status, stdout=json.dumps(row) if stdout is None else stdout, stderr=stderr
    )


def test_stale_target_in_either_public_field_fails_forget_check(tmp_path):
    expected = {"target_in_prompt": False, "target_in_direct": False}
    for prompt, direct, field in (
        (gate.TARGET_VALUE, None, "target_in_prompt"),
        ("different text", gate.TARGET_VALUE.upper(), "target_in_direct"),
    ):
        def run(*args):
            return completed({"prompt_context": prompt, "retrieved_value": direct})

        report = gate.step(run, "nexus", tmp_path, "ask_deleted", ["ask-context", gate.TARGET_QUESTION], expected)
        assert report["result"] == "FAIL" and report["failed_fields"] == [field]


@pytest.mark.parametrize("data", [{}, {"prompt_context": 0}, {"prompt_context": "", "retrieved_value": []}])
def test_missing_public_fields_do_not_count_as_deleted(tmp_path, data):
    expected = {"target_in_prompt": False, "target_in_direct": False}
    report = gate.step(
        lambda *args: completed(data), "nexus", tmp_path, "ask_deleted", ["ask-context", gate.TARGET_QUESTION],
        expected,
    )
    assert report["result"] == "FAIL"


def test_vector_context_can_be_correct_without_exact_reply(tmp_path):
    data = {"prompt_context": gate.TARGET_VALUE, "retrieved_value": None, "mode": "vector", "revision": None}
    report = gate.step(
        lambda *args: completed(data), "nexus", tmp_path, "ask_target", ["ask-context", gate.TARGET_QUESTION],
        {"target_in_prompt": True},
    )
    assert report["result"] == "PASS"
    assert report["observed"]["retrieved_value"] is None and report["observed"]["mode"] == "vector"


def test_nonzero_cli_or_malformed_json_is_visible(tmp_path):
    for proc, reason in [
        (completed(status=1, stderr=f"{tmp_path}/synthetic error"), "cli_exit"),
        (completed(stdout="not JSON"), "cli_json"),
        (completed(row=["not an object"]), "cli_json"),
    ]:
        report = gate.step(lambda *args: proc, "nexus", tmp_path, "reopen", ["stats"], {"facts": 1})
        assert report["result"] == "FAIL" and report["reason"] == reason
        if reason == "cli_exit":
            assert report["exit"] == 1 and str(tmp_path) not in report["stderr"]


def test_boolean_count_is_not_an_integer_fact_count(tmp_path):
    def run(*args):
        return completed({"stats": {"fact_store": {"count": True}}})

    report = gate.step(run, "nexus", tmp_path, "reopen", ["stats"], {"facts": 1})
    assert report["result"] == "FAIL" and report["failed_fields"] == ["facts"]


def test_console_run_disables_external_python_paths_and_preserves_args(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "external-source-tree")

    def start(args, **kw):
        assert args == [str(tmp_path / "nexus"), "memory", "ask-context", gate.TARGET_QUESTION]
        assert kw["cwd"] == tmp_path and kw["env"]["HOME"] == str(tmp_path)
        assert kw["env"]["PYTHONUTF8"] == "1" and "PYTHONPATH" not in kw["env"]
        assert kw["check"] is False
        return completed()

    monkeypatch.setattr(probe.subprocess, "run", start)
    assert (
        probe.run(tmp_path / "nexus", tmp_path, "memory", "ask-context", gate.TARGET_QUESTION).returncode == 0
    )


def test_workflow_uses_utf8_file_and_repeat_forget_in_order(tmp_path, monkeypatch):
    calls = []

    def step(run, exe, work, name, args, expected):
        assert exe == "nexus" and work == tmp_path
        if name == "ingest_file":
            assert Path(args[2]).read_bytes() == gate.FIXTURE.encode("utf-8")
        calls.append((name, args, expected))
        return {"step": name, "result": "PASS"}

    monkeypatch.setattr(gate, "step", step)
    report = gate.workflow(lambda *args: completed(stdout="nexus 0.8.41\n"), "nexus", "0.8.41", tmp_path)
    assert len(report) == 13 and report[-1] == {"step": "input_unchanged", "result": "PASS"}
    assert calls[3][0] == "reopen_before_forget" and calls[7][0] == "reopen_after_forget"
    assert calls[6][2]["deleted_facts"] == 1 and calls[10][2]["deleted_facts"] == 0
    assert calls[9][2] == {"target_in_prompt": False, "target_in_direct": False, "retained_in_prompt": True}


def test_wrong_entrypoint_version_errors_before_creating_data(tmp_path):
    with pytest.raises(ValueError, match="wrong_cli_version"):
        gate.workflow(lambda *args: completed(stdout="nexus 0.8.40\n"), "nexus", "0.8.41", tmp_path)
    assert not list(tmp_path.iterdir())


def test_bad_prerequisite_returns_not_run_instead_of_pass(capsys, monkeypatch):
    def missing(*args):
        raise ValueError("wheel_hash_mismatch")

    monkeypatch.setattr(gate, "load_cli_probe", lambda: (missing, probe.run))
    assert gate.main(["--wheel", "unknown.whl", "--sha256", "0" * 64]) == 3
    report = json.loads(capsys.readouterr().out)
    assert report["result"] == "NOT RUN" and report["reason"] == "wheel_hash_mismatch"


@pytest.mark.parametrize("checker", [gate, compact, isa])
def test_probe_resolves_same_sibling_without_import_path_mutation(checker, tmp_path, monkeypatch):
    (tmp_path / "_titan_cli_probe.py").write_text("raise AssertionError('not the sibling')")
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    lookup = sys.path.copy()
    installed_cli, run = checker.load_cli_probe()
    expected = Path(probe.__file__).resolve()
    assert Path(installed_cli.__code__.co_filename) == expected
    assert Path(run.__code__.co_filename) == expected
    assert sys.path == lookup
    assert sorted(p.name for p in tmp_path.iterdir()) == ["_titan_cli_probe.py"]


@pytest.mark.parametrize("checker", [gate, compact, isa])
@pytest.mark.parametrize("kind", ["missing", "directory", "symlink", "archive"])
def test_probe_refuses_non_source_sibling(checker, kind, tmp_path, monkeypatch):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    target = scripts / "_titan_cli_probe.py"
    ambient = tmp_path / target.name
    ambient.write_text("raise AssertionError('not the sibling')")
    if kind == "directory":
        target.mkdir()
        (target / "__main__.py").write_bytes(ambient.read_bytes())
    if kind == "symlink":
        try:
            target.symlink_to(ambient)
        except OSError:
            pytest.skip("symlinks unsupported for this account")
    if kind == "archive":
        # A regular .py path that is actually a ZIP must not execute __main__.
        with zipfile.ZipFile(target, "w") as archive:
            archive.writestr("__main__.py", ambient.read_bytes())
    monkeypatch.setattr(checker, "__file__", str(scripts / (checker.__name__ + ".py")))
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    reason = "cli_helper_invalid" if kind == "archive" else "cli_helper_not_regular"
    with pytest.raises(ValueError, match=reason):
        checker.load_cli_probe()
    assert not list(tmp_path.rglob("__pycache__"))
