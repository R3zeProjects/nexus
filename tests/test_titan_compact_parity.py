"""Checker unit cases; the real SQLite and runtime evidence comes from the two installed wheels."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scripts import verify_titan_compact as gate


def test_false_zero_or_partial_purge_is_not_positive_evidence():
    gate.purged(gate.ONE, gate.ONE, "session")
    gate.purged(gate.ZERO, gate.ZERO, "reopen")
    for result in (
        gate.ZERO,
        {"vector_purged": 1, "evidence_purged": 0},
        {"vector_purged": 1, "evidence_purged": True},
        {"vector_purged": 1},
    ):
        with pytest.raises(ValueError, match="unexpected_compact_count:session"):
            gate.purged(result, gate.ONE, "session")


def test_read_only_probe_refuses_unclosed_sqlite_folder(tmp_path, monkeypatch):
    for name in (*gate.TABLES, "vectors_compact.db-wal"):
        (tmp_path / name).touch()
    monkeypatch.setattr(
        gate.sqlite3, "connect", lambda *args, **kwargs: pytest.fail("opened unclosed SQLite")
    )
    with pytest.raises(ValueError, match="unsealed_sqlite_fixture"):
        gate.sealed_sqlite(tmp_path, [])


def test_sqlite_probe_requests_only_immutable_read_only_connections(tmp_path, monkeypatch):
    for name in gate.TABLES:
        (tmp_path / name).touch()
    seen = []

    def connect(location, **opts):
        assert location.endswith("?mode=ro&immutable=1") and opts == {"uri": True}
        seen.append(location)

        def execute(query):
            if query == "PRAGMA integrity_check":
                return [("ok",)]
            assert query == "SELECT text FROM vec_turns ORDER BY turn_id" and "vectors_compact.db" in location
            return SimpleNamespace(fetchall=lambda: [(gate.RETAINED,)])

        return SimpleNamespace(execute=execute, close=lambda: None)

    monkeypatch.setattr(gate.sqlite3, "connect", connect)
    report = gate.sealed_sqlite(tmp_path, [gate.RETAINED])
    assert report["read_only"] and report["vector_rows"] == 1 and len(seen) == len(gate.TABLES) == 5
    with pytest.raises(ValueError, match="sqlite_vector_rows"):
        gate.sealed_sqlite(tmp_path, [gate.TARGET])


@pytest.mark.parametrize(
    "row",
    [
        {"retrieved_value": "GREEN", "revision": 1, "prompt_context": "GREEN"},
        {"retrieved_value": None, "revision": 2, "prompt_context": "GREEN"},
        {"retrieved_value": "GREEN", "revision": 2, "prompt_context": "GREEN Z8Q2"},
    ],
)
def test_control_fact_requires_same_exact_value_and_revision_and_no_leak(row):
    with pytest.raises(ValueError, match="retained_fact_changed|forgotten_fact_returned"):
        gate.retained(row, after_forget=True)


def test_deleted_value_cannot_pass_even_when_direct_field_is_null():
    with pytest.raises(ValueError, match="forgotten_fact_returned"):
        gate.forgotten({"retrieved_value": None, "prompt_context": "Unit-C9 Z8Q2"})


def test_failed_operation_keeps_partial_evidence():
    def action(report):
        report["first_compact"] = gate.ZERO
        gate.purged(report["first_compact"], gate.ONE, "same_live_session")

    result = gate.checked(action)
    assert result == {
        "first_compact": gate.ZERO,
        "result": "FAIL",
        "reason": "unexpected_compact_count:same_live_session",
    }


def test_session_positivity_depends_on_original_instance_and_reopens_separately(tmp_path, monkeypatch):
    opened = []
    calls = []

    class Memory:
        def __init__(self, *, save_dir, namespace, embed_provider, use_bpcn):
            assert (namespace, embed_provider, use_bpcn) == (gate.NS, "hash_offline", False)
            assert Path(save_dir) == tmp_path
            self.n = 1
            self.removed = False
            self.number = len(opened)
            opened.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            calls.append(("close", self.number))

        def ingest_many(self, inputs):
            assert inputs == [gate.TARGET, gate.RETAINED]
            self.n = 2
            return ["written", "written"]

        def stats(self):
            return {"fact_store": {"count": self.n}, "vector_items": self.n}

        def forget_entity(self, name):
            assert name == "Unit-C9"
            self.n = 1
            self.removed = True
            return 1

        def compact(self):
            calls.append(("compact", self.number))
            existed, self.removed = self.removed, False
            return gate.ONE if existed else gate.ZERO

        def ask_context(self, query):
            if query == gate.KEEP_QUESTION:
                return SimpleNamespace(
                    mode="exact_fact", retrieved_value="GREEN", revision=2, prompt_context="GREEN"
                )
            return SimpleNamespace(mode="miss", retrieved_value=None, revision=None, prompt_context="")

    monkeypatch.setattr(gate, "sealed_sqlite", lambda *args: {"probe": True})
    result = gate.checked(gate.session_case, Memory, tmp_path)
    assert result["result"] == "PASS"
    assert result["first_compact"] == gate.ONE and result["repeat_compact"] == gate.ZERO
    assert calls == [("compact", 0), ("compact", 0), ("close", 0), ("compact", 1), ("close", 1)]


def test_missing_identity_is_not_a_product_pass(capsys):
    def missing(*args):
        raise ValueError("wheel_hash_mismatch")

    with patch.object(gate.runpy, "run_path", return_value={"installed_cli": missing}):
        rc = gate.main(["--wheel", "fake.whl", "--sha256", "0" * 64])
    assert rc == 3
    report = json.loads(capsys.readouterr().out)
    assert report["result"] == "NOT RUN" and "cli" not in report and "live_session" not in report
