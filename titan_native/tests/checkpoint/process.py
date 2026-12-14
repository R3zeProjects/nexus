"""S8: actual private raw K/V snapshots, no answer cache. No timing or speedup assertions."""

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
MODES = ("direct", "staged")
IDENTITY = {"protocol": "titan-session/4", "backend": "cpu", "scope": "resident_plain_text"}


def args(path, mode, *flags):
    return ["--serve-v4", path, "--profile", mode, "--stride", "2", *flags]


def state(row, count, latest, payload):
    check(IDENTITY.items() <= row.items() and row["live_payload_bytes"] == 0, row)
    check(row["snapshots"] == count and row["snapshot_bytes"] == payload, row)
    check(row["latest_snapshot_tokens"] == latest, row)
    check(row["retained_kv_bytes"] == row["retained_tokens"] * 16, row)


def header(row, mode, marker=False, decode=False):
    state(row, 0, 0, 0)
    check(row["epoch"] == row["completed"] == row["retained_tokens"] == 0, row)
    check(row["event"] == "ready" and row["profile"] == mode and row["cross_request_kv"], row)
    check(row["snapshot_codec"] == "raw" and row["stride"] == 2 and row["slots"] == 3, row)
    check(row["checkpoint_decode"] is decode and row["history"] is False, row)
    check(row["stream"] and row["deadline"] and row["cancellation"] is marker, row)
    check(0 < row["prefix_index_bytes"] < row["session_bytes"] == 1 << 27, row)
    check(0 < row["snapshot_index_bytes"] <= row["snapshot_budget_bytes"] == 1 << 23, row)


def result(row, path, n, captured, skipped=0):
    check(row["event"] == "result" and row["path"] == path and row["generation"] is True, row)
    check(row["reused_tokens"] == n < row["input_tokens"], row)
    check(row["prompt_tokens_evaluated"] == row["input_tokens"] - n, row)
    actual = row["input_tokens"] + row["generated_tokens"] - int(row["finish_reason"] == "length")
    check(row["forwarded_tokens"] == actual - n and row["finish_reason"] == "length", row)
    check(row["output"] == "A" * row["generated_tokens"], row)
    check(row["captured"] == captured and row["skipped"] == skipped, row)


def restore(exe, path):
    for mode in MODES:
        for decode in (False, True):
            client = Session(exe, args(path, mode, "--checkpoint-decode", "on" if decode else "off"))
            try:
                header(client.read(), mode, decode=decode)
                first = client.exchange(ask(1))
                result(first, "cold", 0, 2 if decode else 1)
                state(first, 2, 4, 120) if decode else state(first, 1, 2, 40)
                longer = dict(ask(2), prompt="XAAZ", max_tokens=2, restore_only=True, stream=True)
                client.send(longer)
                for _ in range(2):
                    check(client.read() == dict(prior["BASE"], id=2), "provisional piece")
                second = client.read()
                result(second, "checkpoint", 4 if decode else 2, 1)
                state(second, 3, 6, 240) if decode else state(second, 2, 4, 120)
                same = client.exchange(dict(longer, stream=False, restore_only=False))
                result(same, "kv_prefix", 5, int(decode))
                short = client.exchange(dict(ask(3), restore_only=True))
                result(short, "checkpoint", 2, int(decode))
                disabled = client.exchange(dict(ask(4), reuse=False, restore_only=True))
                result(disabled, "cold", 0, 0)
                state(disabled, 0, 0, 0)
                check(disabled["retained_tokens"] == 0, disabled)
                result(client.exchange(dict(ask(5), restore_only=True)), "cold", 0, 1 + int(decode))
                result(client.exchange(dict(ask(6), reset=True)), "cold", 0, 1 + int(decode))
                reset = client.exchange({"op": "reset", "id": 7})
                state(reset, 0, 0, 0)
                check(reset["epoch"] == 1 and reset["completed"] == reset["retained_tokens"] == 0, reset)
                client.exit(0, quit=True)
            finally:
                client.close()


def quotas(exe, path):
    for mode in MODES:
        (ready,) = call(exe, path, b"", flags=args(path, mode))
        header(ready, mode)
        index = ready["snapshot_index_bytes"]
        for room in (0, 39, 40, 41):
            rows = call(
                exe,
                path,
                encode(ask()) + encode(dict(ask(), restore_only=True)),
                flags=args(path, mode, "--snapshot-bytes", str(index + room)),
            )
            check(rows[0]["snapshot_budget_bytes"] == index + room, rows[0])
            if room < 40:
                for row in rows[1:]:
                    result(row, "cold", 0, 0, 1)
                    state(row, 0, 0, 0)
            else:
                result(rows[1], "cold", 0, 1)
                result(rows[2], "checkpoint", 2, 0)
                state(rows[2], 1, 2, 40)
        (bad,) = call(exe, path, b"", flags=args(path, mode, "--snapshot-bytes", str(index - 1)), code=6)
        check(bad["reason"] == "budget_exhausted", bad)
        flags = ["--serve-v4", path, "--profile", mode]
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
        for old in ("--serve-v1", "--serve-v2", "--serve-v3"):
            (bad,) = call(exe, path, b"", flags=[old, path, "--snapshot-bytes", "4096"], code=2)
            check(bad["reason"] == "invalid_arguments", bad)
            _, failure = call(exe, path, encode(dict(ask(), restore_only=True)), flags=[old, path])
            check(failure["event"] == "error", failure)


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
            encode({"op": "audit_snapshots"}),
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
                result(session.exchange(dict(ask(), restore_only=True)), "cold", 0, 1)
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
        print("S8", sys.argv[2], "PASS")
