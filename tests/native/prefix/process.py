"""S7: exercise the actual opt-in v3 process. No timing or speedup assertions."""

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
IDENTITY = {"protocol": "titan-session/3", "backend": "cpu", "scope": "resident_plain_text"}


def args(path, mode, *flags):
    return ["--serve-v3", path, "--profile", mode, *flags]


def retained(row, tokens, epoch, completed):
    check(IDENTITY.items() <= row.items(), row)
    check(row["retained_tokens"] == tokens and row["retained_kv_bytes"] == 16 * tokens, row)
    check(row["epoch"] == epoch and row["completed"] == completed and row["live_payload_bytes"] == 0, row)


def header(row, mode, marker=False, budget=1 << 27):
    retained(row, 0, 0, 0)
    check(row["profile"] == mode and row["event"] == "ready" and row["cross_request_kv"] is True, row)
    check(
        row["history"] is False and row["stream"] and row["deadline"] and row["cancellation"] is marker, row
    )
    check(row["session_bytes"] == budget and 0 < row["prefix_index_bytes"] < budget, row)


def result(row, reused, epoch, done, *, keep=True, output="AAA"):
    check(row["event"] == "result" and row["generation"] and row["output"] == output, row)
    n = row["input_tokens"] + row["generated_tokens"] - int(row["finish_reason"] == "length")
    check(row["reused_tokens"] == reused < row["input_tokens"], row)
    check(row["prompt_tokens_evaluated"] == row["input_tokens"] - reused, row)
    check(row["forwarded_tokens"] == n - reused, row)
    check(row["path"] == ("kv_prefix" if reused else "cold"), row)
    retained(row, n if keep else 0, epoch, done)


def reuse(exe, path):
    for mode in MODES:
        path.write_bytes(fixture())
        client = Session(exe, args(path, mode))
        try:
            header(client.read(), mode)
            result(client.exchange(ask()), 0, 0, 1)
            retained(client.exchange({"op": "status", "id": 1}), 5, 0, 1)
            result(client.exchange(dict(ask(2), reuse=True)), 2, 0, 2)
            result(client.exchange(dict(ask(3), prompt="XAAZ", max_tokens=2)), 5, 0, 3, output="AA")
            result(client.exchange(dict(ask(4), prompt="XAX")), 4, 0, 4)
            result(client.exchange(ask(5)), 2, 0, 5)
            result(client.exchange(dict(ask(6), reuse=False)), 0, 0, 6, keep=False)
            result(client.exchange(ask(7)), 0, 0, 7)
            result(client.exchange(dict(ask(8), reset=True)), 0, 0, 8)
            client.send(dict(ask("repeat"), stream=True))
            for _ in range(3):
                check(client.read() == dict(prior["BASE"], id="repeat"), "unexpected delta")
            result(client.read(), 2, 0, 9)
            retained(client.exchange({"op": "reset", "id": 2}), 0, 1, 0)
            result(client.exchange(ask(9)), 0, 1, 1)
            client.exit(0, quit=True)
        finally:
            client.close()
        for late in (True, False):
            path.write_bytes(fixture(260 if late else 2, stop_after_one=late))
            _, first, second = call(exe, path, encode(ask()) * 2, flags=args(path, mode))
            for i, row in enumerate((first, second)):
                check(row["finish_reason"] == "stop", row)
                result(row, 2 * i, 0, i + 1, output="A" if late else "")


def quotas(exe, path):
    for mode in MODES:
        for v in ("--serve-v1", "--serve-v2"):
            (bad,) = call(exe, path, b"", flags=[v, path, "--session-bytes", "1048576"], code=2)
            check(bad["reason"] == "invalid_arguments", bad)
            ready, err = call(exe, path, encode(dict(ask(), reuse=True)), flags=[v, path])
            check(not ready["cross_request_kv"] and "prefix_index_bytes" not in ready, ready)
            check(err["reason"] == "not_implemented", err)
        for value in ("-1", "+1", "1.0", "0", "", "1x", "1073741825", "18446744073709551616"):
            (bad,) = call(exe, path, b"", flags=args(path, mode, "--session-bytes", value), code=2)
            check(bad["reason"] == "invalid_arguments", bad)
        duplicate = args(path, mode, "--session-bytes", "123456", "--session-bytes", "123456")
        (bad,) = call(exe, path, b"", flags=duplicate, code=2)
        check(bad["reason"] == "invalid_arguments", bad)
        (bad,) = call(exe, path, b"", flags=args(path, mode, "--session-bytes", "1"), code=6)
        check(bad["event"] == "fatal" and bad["reason"] == "budget_exhausted", bad)
        ready, first = call(exe, path, encode(ask()), flags=args(path, mode))
        exact = ready["prefix_index_bytes"] + first["kv_bytes"] + first["workspace_bound_bytes"]
        for budget in (exact, 1 << 30):
            first, answer, again = call(
                exe, path, encode(ask()) * 2, flags=args(path, mode, "--session-bytes", str(budget))
            )
            header(first, mode, budget=budget)
            result(answer, 0, 0, 1)
            result(again, 2, 0, 2)
        small = encode(dict(ask(), max_tokens=1))
        ready, yes, no, status, yes2 = call(
            exe,
            path,
            small + encode(ask()) + encode({"op": "status"}) + small,
            flags=args(path, mode, "--session-bytes", str(exact - 1)),
        )
        header(ready, mode, budget=exact - 1)
        result(yes, 0, 0, 1, output="A")
        check(no["reason"] == "budget_exhausted", no)
        retained(status, 0, 0, 1)
        result(yes2, 0, 0, 2, output="A")


def rejection(exe, path):
    for mode in MODES:
        path.write_bytes(fixture())
        for bad in (
            b"not an object\n",
            b"x" * ((1 << 20) + 1) + b"\n",
            encode(dict(ask(), prompt="X", max_tokens=6)),
            encode(dict(ask(), reuse=1)),
            encode(dict(ask(), cache=True)),
            encode(dict(ask(), restore_only=True)),
            encode(dict(ask(), chat=True)),
            encode({"op": "status", "reuse": True}),
        ):
            ready, ok, error, status, after = call(
                exe,
                path,
                encode(ask()) + bad + encode({"op": "status"}) + encode(ask()),
                flags=args(path, mode),
            )
            header(ready, mode)
            result(ok, 0, 0, 1)
            check(error["event"] == "error", error)
            retained(status, 0, 0, 1)
            result(after, 0, 0, 2)
        client = Session(exe, args(path, mode))
        try:
            header(client.read(), mode)
            result(client.exchange(ask()), 0, 0, 1)
            path.write_bytes(path.read_bytes() + b"\0")
            check(client.exchange(ask())["reason"] == "model_source_changed", "changed weights")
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
                result(session.exchange(ask()), 0, 0, 1)
                check(fcntl.fcntl(session.child.stdout, fcntl.F_SETPIPE_SZ, 4096) == 4096, "pipe size")
                timeout = 800 if kind == "deadline" else 120000
                query = dict(ask("\x01" * 256), stream=True, max_tokens=100, timeout_ms=timeout)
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
                retained(session.exchange({"op": "status", "id": 2}), 0, 0, 1)
                result(session.exchange(ask()), 0, 0, 2)
                result(session.exchange(ask()), 2, 0, 3)
                session.exit(0, quit=True)
            finally:
                session.close()


if __name__ == "__main__":
    exe = Path(sys.argv[1]).resolve(strict=True)
    with tempfile.TemporaryDirectory() as folder:
        model = Path(folder) / "HIDDEN модель.gguf"
        model.write_bytes(fixture())
        {"reuse": reuse, "quotas": quotas, "rejection": rejection, "active": active}[sys.argv[2]](exe, model)
        print("S7", sys.argv[2], "PASS")
