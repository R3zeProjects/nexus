"""S9: compact private K/V snapshots, no answer cache. No timing or speedup assertions."""

from __future__ import annotations

import fcntl
import runpy
import struct
import sys
import tempfile
import time
from pathlib import Path

prior = runpy.run_path(str(Path(__file__).parents[1] / "stream/process.py"))
fixture, ask, encode, check, call, Session = (
    prior[name] for name in ("fixture", "ask", "encode", "check", "call", "Session")
)
raw = runpy.run_path(str(Path(__file__).parents[1] / "checkpoint/process.py"))
result = raw["result"]
MODES = ("direct", "staged")
IDENTITY = {"protocol": "titan-session/5", "backend": "cpu", "scope": "resident_plain_text"}


def args(path, mode, *flags):
    return ["--serve-v5", path, "--profile", mode, "--stride", "2", *flags]


def state(row, count, latest, payload):
    check(IDENTITY.items() <= row.items() and row["live_payload_bytes"] == 0, row)
    check(row["snapshots"] == count and row["snapshot_bytes"] == payload, row)
    check(row["latest_snapshot_tokens"] == latest, row)
    check(row["retained_kv_bytes"] == row["retained_tokens"] * 16, row)


def header(row, mode, marker=False, decode=False):
    state(row, 0, 0, 0)
    check(row["epoch"] == row["completed"] == row["retained_tokens"] == 0, row)
    check(row["event"] == "ready" and row["profile"] == mode and row["cross_request_kv"], row)
    check(row["snapshot_codec"] == "delta" and row["stride"] == 2 and row["slots"] == 3, row)
    check(row["checkpoint_decode"] is decode and row["history"] is False, row)
    check(row["stream"] and row["deadline"] and row["cancellation"] is marker, row)
    check(0 < row["prefix_index_bytes"] < row["session_bytes"] == 1 << 27, row)
    check(0 < row["snapshot_index_bytes"] <= row["snapshot_budget_bytes"] == 1 << 23, row)


def audit(client, cuts):
    before = client.exchange({"op": "status", "id": 0})
    check(before["snapshots"] == len(cuts), before)
    for query in ({"op": "audit_snapshots"}, {"op": "audit_snapshots", "id": -1, "timeout_ms": 86400000}):
        client.send(query)
        reply = client.read()
        check(reply["event"] == "audit" and reply.get("id") == query.get("id"), reply)
        check(reply["verified"] == reply["snapshots"] == len(cuts), reply)
        check(reply["verified_bytes"] == reply["snapshot_full_raw_bytes"] == 20 * sum(cuts), reply)
        check(reply["snapshot_latest_bytes"] == (20 * cuts[-1] if cuts else 0), reply)
        check(reply["snapshot_older_tail_bytes"] == reply["scratch_bytes"] == 0, reply)
        check(reply["snapshot_last_logical_increment"] == (56 if len(cuts) > 1 else 0), reply)
        check(type(reply["elapsed_ms"]) is int and reply["elapsed_ms"] >= 0, reply)
        check(all(reply[k] == v for k, v in before.items() if k not in {"event", "id"}), reply)
    check(before == client.exchange({"op": "status", "id": 0}), "audit changed state")


def restore(exe, path):
    for mode in MODES:
        for decode in (False, True):
            client = Session(exe, args(path, mode, "--checkpoint-decode", "on" if decode else "off"))
            try:
                header(client.read(), mode, decode=decode)
                audit(client, [])
                first = client.exchange(ask(1))
                result(first, "cold", 0, 2 if decode else 1)
                first_cut = 4 if decode else 2
                page = first["snapshot_bytes"] - first_cut * 16
                check(0 < page <= 4096, page)
                audit(client, [2, 4] if decode else [2])
                longer = dict(ask(2), prompt="XAAZ", max_tokens=2, restore_only=True, stream=True)
                client.send(longer)
                for _ in range(2):
                    check(client.read() == dict(prior["BASE"], id=2), "provisional piece")
                second = client.read()
                result(second, "checkpoint", first_cut, 1)
                latest = first_cut + 2
                state(second, latest // 2, latest, page + latest * 16)
                audit(client, [2, 4, 6] if decode else [2, 4])
                same = client.exchange(dict(longer, stream=False, restore_only=False))
                result(same, "kv_prefix", 5, 0, int(decode))
                short = client.exchange(dict(ask(3), restore_only=True))
                result(short, "checkpoint", 2, 0, int(decode))
                audit(client, [2, 4, 6] if decode else [2, 4])
                again = client.exchange(dict(longer, stream=False))
                result(again, "checkpoint", 4, 0, int(decode))
                disabled = client.exchange(dict(ask(4), reuse=False, restore_only=True))
                result(disabled, "cold", 0, 0)
                state(disabled, 0, 0, 0)
                audit(client, [])
                result(client.exchange(dict(ask(5), reset=True)), "cold", 0, 1 + int(decode))
                reset = client.exchange({"op": "reset", "id": 7})
                state(reset, 0, 0, 0)
                audit(client, [])
                check(reset["epoch"] == 1 and reset["completed"] == reset["retained_tokens"] == 0, reset)
                client.exit(0, quit=True)
            finally:
                client.close()


def quotas(exe, path):
    for mode in MODES:
        ready, trial = call(exe, path, encode(ask()), flags=args(path, mode))
        header(ready, mode)
        index = ready["snapshot_index_bytes"]
        payload = trial["snapshot_bytes"]
        check(40 < payload <= 4096, payload)
        for room in (0, payload - 1, payload, payload + 1):
            rows = call(
                exe,
                path,
                encode(ask()) + encode(dict(ask(), restore_only=True)),
                flags=args(path, mode, "--snapshot-bytes", str(index + room)),
            )
            check(rows[0]["snapshot_budget_bytes"] == index + room, rows[0])
            if room < payload:
                for row in rows[1:]:
                    result(row, "cold", 0, 0, 1)
                    state(row, 0, 0, 0)
            else:
                result(rows[1], "cold", 0, 1)
                result(rows[2], "checkpoint", 2, 0)
                state(rows[2], 1, 2, payload)
        (bad,) = call(exe, path, b"", flags=args(path, mode, "--snapshot-bytes", str(index - 1)), code=6)
        check(bad["reason"] == "budget_exhausted", bad)
        flags = ["--serve-v5", path, "--profile", mode]
        (default,) = call(exe, path, b"", flags=flags)
        check(
            default["stride"] == 128 and default["slots"] == 3 and not default["checkpoint_decode"], default
        )
        for key, values in {
            "--stride": ("0", "262145", "x"),
            "--slots": ("0", "65", "+3"),
            "--snapshot-bytes": ("0", "1073741825", "18446744073709551616", "-4", "1.5"),
            "--checkpoint-decode": ("1", "true", "", "ON"),
        }.items():
            for value in values:
                (bad,) = call(exe, path, b"", flags=[*flags, key, value], code=2)
                check(bad["reason"] == "invalid_arguments", bad)
        for key, value in (
            ("--slots", "1"),
            ("--stride", "1"),
            ("--snapshot-bytes", "65536"),
            ("--checkpoint-decode", "off"),
        ):
            (bad,) = call(exe, path, b"", flags=[*flags, key, value, key, value], code=2)
            check(bad["reason"] == "invalid_arguments", bad)
        for old in ("--serve-v1", "--serve-v2", "--serve-v3", "--serve-v4"):
            _, failure = call(exe, path, encode({"op": "audit_snapshots"}), flags=[old, path])
            check(failure["event"] == "error" and failure["reason"] == "not_implemented", failure)


def rejection(exe, path):
    for mode in MODES:
        path.write_bytes(fixture())
        for bad in (
            b'{"op":"generate","restore_only":false,"restore_only":true}\n',
            b"not a frame\n",
            encode(dict(ask(), max_tokens=6)),
            encode(dict(ask(), restore_only=1)),
            encode(dict(ask(), chat=True)),
            encode(dict(ask(), cache=True)),
            b'{"op":"audit_snapshots","timeout_ms":100,"timeout_ms":200}\n',
            *(
                encode({"op": "audit_snapshots", "timeout_ms": value})
                for value in (True, 0, -1, 86400001, 1.5, "1")
            ),
            *(
                encode({"op": "audit_snapshots", key: value})
                for key, value in (
                    ("prompt", "X"),
                    ("max_tokens", 1),
                    ("stream", False),
                    ("cache", False),
                    ("reuse", True),
                    ("restore_only", False),
                    ("reset", True),
                    ("chat", False),
                    ("other", 1),
                )
            ),
            encode({"op": "status", "restore_only": False}),
        ):
            ready, before, error, status, after = call(
                exe,
                path,
                encode(ask()) + bad + encode({"op": "status"}) + encode(dict(ask(), restore_only=True)),
                flags=args(path, mode),
            )
            header(ready, mode)
            result(before, "cold", 0, 1)
            check(error["event"] == "error", error)
            state(status, 0, 0, 0)
            check(status["completed"] == 1 and not status["retained_tokens"], status)
            result(after, "cold", 0, 1)
        client = Session(exe, args(path, mode))
        try:
            header(client.read(), mode)
            result(client.exchange(ask()), "cold", 0, 1)
            path.write_bytes(path.read_bytes() + b"\0")
            failure = client.exchange(dict(ask(), restore_only=True))
            check(failure["reason"] == "model_source_changed", failure)
            client.exit(6)
        finally:
            client.close()


def active(exe, path):
    marker = path.parent / "marker"
    pattern = b"llama.context_length" + struct.pack("<II", 4, 8)
    raw = fixture()
    check(raw.count(pattern) == 1, "fixture context")
    path.write_bytes(raw.replace(pattern, pattern[:-4] + struct.pack("<I", 128)))
    for mode in MODES:
        for kind in ("cancelled", "deadline", "disconnect"):
            session = Session(exe, args(path, mode, "--cancel-file", marker))
            try:
                header(session.read(), mode, True)
                result(session.exchange(ask()), "cold", 0, 1)
                check(fcntl.fcntl(session.child.stdout, fcntl.F_SETPIPE_SZ, 4096) == 4096, "pipe size")
                timeout = 800 if kind == "deadline" else 120000
                query = dict(
                    ask("\x01" * 256), restore_only=True, stream=True, max_tokens=100, timeout_ms=timeout
                )
                session.send(query)
                fragment = dict(prior["BASE"], id=query["id"])
                check(session.read() == fragment, "first delta")
                if kind == "disconnect":
                    session.child.stdout.close()
                    check(
                        session.child.wait(timeout=10) == 4 and not session.child.stderr.read(), "broken pipe"
                    )
                    continue
                if kind == "cancelled":
                    marker.touch(exist_ok=False)
                else:
                    # Reading is deliberately paused. No wall-clock performance assertion.
                    time.sleep(1.0)
                row = session.read()
                count = 1
                while row == fragment:
                    count += 1
                    check(count < 100, "unbounded deltas")
                    row = session.read()
                check(row == {"event": "error", "reason": kind, "id": query["id"]}, row)
                if kind == "cancelled":
                    marker.unlink()
                state(session.exchange({"op": "status", "id": 2}), 0, 0, 0)
                audit(session, [])
                result(session.exchange(dict(ask(), restore_only=True)), "cold", 0, 1)
                audit(session, [2])
                result(session.exchange(dict(ask(), restore_only=True)), "checkpoint", 2, 0)
                session.exit(0, quit=True)
            finally:
                session.close()


if __name__ == "__main__":
    exe = Path(sys.argv[1]).resolve(strict=True)
    with tempfile.TemporaryDirectory() as folder:
        model = Path(folder) / "HIDDEN модель.gguf"
        model.write_bytes(fixture())
        {"restore": restore, "quotas": quotas, "rejection": rejection, "active": active}[sys.argv[2]](
            exe, model
        )
        print("S9", sys.argv[2], "PASS")
