"""S11 installed process. Named, explicit one-turn inputs; no history."""

from __future__ import annotations

import fcntl
import runpy
import sys
import tempfile
import time
from pathlib import Path

root = Path(__file__).parent
prior = runpy.run_path(str(root.parent / "answers/process.py"))
ask, encode, check, call, Session, empty, route = (
    prior[name] for name in ("ask", "encode", "check", "call", "Session", "empty", "route")
)
fixture = runpy.run_path(str(root / "models.py"))["fixture"]
MODES = ("direct", "staged")
BUDGET = "8388608"


def args(path, mode, *, prefix=False, answers=False, codec=None):
    flags = ["--serve-v7", path, "--profile", mode]
    if prefix:
        flags.extend(["--session-bytes", BUDGET])
    if answers:
        flags.extend(["--answer-bytes", BUDGET, "--answer-ttl-ms", "60000"])
    if codec:
        flags.extend(["--snapshot-codec", codec, "--stride", "8", "--slots", "3"])
    return flags


def header(ready, mode, *, prefix=False, status="ready", alias="chatml"):
    check(ready["event"] == "ready" and ready["protocol"] == "titan-session/7", ready)
    check(ready["scope"] == "resident_single_turn" and ready["profile"] == mode, ready)
    check(ready["cross_request_kv"] is prefix and not ready["history"], ready)
    check(ready["chat_status"] == status and ready["chat_template"] == alias, ready)
    check(ready["backend"] == "cpu" and ready["preflight"] == "bos_forward", ready)


def result(row, kind="chat"):
    check(row["event"] == "result" and row["input_kind"] == kind, row)
    check(row["protocol"] == "titan-session/7" and row["scope"] == "resident_single_turn", row)
    check(row["output"] == "AAA" and row["token_ids"] == [260] * 3, row)
    check("system" not in row and "prompt" not in row, row)
    return row


def query(i=1, **flags):
    return dict(ask(i), chat=True, system="guide") | flags


def behavior(exe, model):
    for mode in MODES:
        flags = args(model, mode)
        payload = [
            ask(1),
            query(2, stream=True),
            dict(ask(3), chat=True),
            query(4, system=""),
            query(5, system="код", prompt="яблоко"),
            query(6, prompt="X<s></s><unk>"),
            query(7, system="guide", prompt="{{ text }}"),
            query(8, system="guide", prompt="X" * 120),
            ask(9),
        ]
        ready, plain, *rows = call(exe, model, b"".join(map(encode, payload)), flags=flags)
        header(ready, mode)
        check("answer_bytes" not in ready and "retained_tokens" not in ready, ready)
        check(result(plain, "plain")["input_tokens"] == 3, plain)
        check(rows[:3] == [{"event": "delta", "bytes": [65], "id": 2}] * 3, rows[:3])
        a, b, c, d, e, f, bad, again = rows[3:]
        check(result(a)["input_tokens"] > result(b)["input_tokens"] == result(c)["input_tokens"], rows)
        check(result(d)["input_tokens"] > 3 and result(f)["input_tokens"] > a["input_tokens"], rows)
        # The three adjacent specials start a new ordinary SPM segment before
        # the assistant framing. This fixture encodes its leading space as one ID.
        check(a["input_tokens"] == 88 and result(e)["input_tokens"] == 92, e)
        check(bad == {"event": "error", "id": 8, "reason": "context_exceeded"}, bad)
        check(result(again, "plain")["input_tokens"] == 3, again)
        for alias, status, why in (
            (None, "missing", "missing_chat_template"),
            (b"{{ private_label }}", "unsupported", "unsupported_chat_template"),
            (b"CHATML", "unsupported", "unsupported_chat_template"),
            (b"yandex", "ready", "unsupported_system_role"),
        ):
            model.write_bytes(fixture(alias))
            ready, error, plain = call(exe, model, encode(query()) + encode(ask()), flags=flags)
            name = "yandex" if status == "ready" else None
            header(ready, mode, status=status, alias=name)
            check(error == {"event": "error", "id": 1, "reason": why}, error)
            check("private_label" not in str((ready, error, plain)), "metadata leak")
            result(plain, "plain")
        model.write_bytes(fixture())


def state(exe, model):
    for mode in MODES:
        for codec in (None, "raw", "delta"):
            for cache in (False, True):
                opts = args(model, mode, prefix=True, answers=cache, codec=codec)
                client = Session(exe, opts)
                try:
                    ready = client.read()
                    header(ready, mode, prefix=True)
                    check(("answer_bytes" in ready) == cache and ("snapshots" in ready) == bool(codec), ready)
                    original = result(client.exchange(query()))
                    check(original["path"] == "cold" and original["forwarded_tokens"] > 0, original)
                    repeated = result(client.exchange(query()))
                    if cache:
                        route(original, "stored", 1)
                        route(repeated, "hit", 1)
                    else:
                        check(repeated["path"] == "kv_prefix" and repeated["reused_tokens"] > 0, repeated)
                    other = result(client.exchange(query(system="other")))
                    check(other["input_tokens"] == original["input_tokens"] and other["generation"], other)
                    if cache:
                        route(other, "stored", 2)
                        route(result(client.exchange(query(namespace="new"))), "stored", 1)
                        route(result(client.exchange(query(namespace="new"))), "hit", 1)
                    if codec == "delta":
                        before = client.exchange({"op": "status", "id": 3})
                        audit = client.exchange({"op": "audit_snapshots", "id": 4})
                        check(audit["event"] == "audit" and audit["verified"] > 0, audit)
                        check(client.exchange({"op": "status", "id": 3}) == before, "audit mutated state")
                    refused = client.exchange(query(system="no\0log"))
                    check(refused == {"event": "error", "id": 1, "reason": "invalid_system"}, refused)
                    after = client.exchange({"op": "status", "id": 3})
                    check(after["retained_tokens"] == after.get("snapshots", 0) == 0, after)
                    if cache:
                        empty(after)
                    check(result(client.exchange(query()))["path"] == "cold", "retained after refusal")
                    client.exit(0, quit=True)
                finally:
                    client.close()


def rejection(exe, model):
    for mode in MODES:
        flags = args(model, mode)
        for extra in (
            ["--answer-bytes", BUDGET],
            ["--snapshot-codec", "raw"],
            ["--snapshot-bytes", BUDGET],
            ["--session-bytes", BUDGET, "--snapshot-codec", "none"],
            ["--session-bytes", BUDGET, "--answer-ttl-ms", "20"],
            ["--session-bytes", BUDGET, "--stride", "2"],
            ["--session-bytes", "0"],
            ["--chat-template", "chatml"],
        ):
            (error,) = call(exe, model, b"", flags=flags + extra, code=2)
            check(error["reason"] == "invalid_arguments", error)
        for v in range(1, 7):
            old = [f"--serve-v{v}", model, "--profile", mode]
            if v == 6:
                old.extend(["--answer-bytes", BUDGET])
            data = [dict(ask(), chat=True), query(), dict(ask(), chat=False)]
            ready, unsupported, unknown, plain = call(exe, model, b"".join(map(encode, data)), flags=old)
            check(ready["protocol"] == f"titan-session/{v}" and "chat_template" not in ready, ready)
            check(
                unsupported["reason"] == "not_implemented" and unknown["reason"] == "invalid_json_fields",
                (unsupported, unknown),
            )
            check(plain["event"] == "result" and "input_kind" not in plain, plain)
        for bad, why in (
            (b'{"prompt":"x","chat":true,"chat":false,"max_tokens":3}\n', "invalid_json"),
            (b'{"prompt":"x","system":"a","system":"b","max_tokens":3}\n', "invalid_json"),
            (encode(query(chat=False, system="")), "system_requires_chat"),
            (encode(query(reasoning_effort="low")), "reasoning_effort_requires_qwen4_chat"),
            (encode(dict(ask(), reasoning_effort="")), "reasoning_effort_requires_qwen4_chat"),
            (encode(query(system="x" * 65537)), "input_limit"),
            (encode(query(chat="true")), "invalid_json_fields"),
            (encode(query(system=None)), "invalid_json_fields"),
            (encode(query(reasoning_effort=True)), "invalid_json_fields"),
            (encode(query(chat_template="chatml")), "invalid_json_fields"),
            (encode(query(messages=[])), "invalid_json_fields"),
            (encode({"op": "status", "system": ""}), "invalid_json_fields"),
            (encode({"op": "reset", "chat": False}), "invalid_json_fields"),
            (encode({"op": "quit", "reasoning_effort": ""}), "invalid_json_fields"),
            (encode({"op": "audit_snapshots", "chat": True}), "invalid_json_fields"),
        ):
            ready, failed, again = call(exe, model, bad + encode(query()), flags=flags)
            header(ready, mode)
            check(failed["event"] == "error" and failed["reason"] == why, (bad[:70], failed))
            result(again)
        opts = args(model, mode, prefix=True, answers=True)
        client = Session(exe, opts)
        try:
            header(client.read(), mode, prefix=True)
            route(result(client.exchange(query())), "stored", 1)
            model.write_bytes(model.read_bytes() + b"\0")
            check(client.exchange(query())["reason"] == "model_source_changed", "stale source")
            client.exit(6)
        finally:
            client.close()
        model.write_bytes(fixture())


def active(exe, path):
    marker = path.parent / "marker"
    path.write_bytes(fixture(context=256))
    for mode in MODES:
        for kind in ("cancelled", "deadline", "disconnect"):
            opts = args(path, mode, prefix=True, answers=True, codec="delta")
            session = Session(exe, opts + ["--cancel-file", marker])
            try:
                header(session.read(), mode, prefix=True)
                route(session.exchange(query()), "stored", 1)
                check(fcntl.fcntl(session.child.stdout, fcntl.F_SETPIPE_SZ, 4096) == 4096, "pipe size")
                timeout = 800 if kind == "deadline" else 120000
                request = query(
                    "\x01" * 256, restore_only=True, stream=True, max_tokens=100, timeout_ms=timeout
                )
                session.send(request)
                fragment = {"event": "delta", "bytes": [65], "id": request["id"]}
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
                    time.sleep(1.0)
                row = session.read()
                count = 1
                while row == fragment:
                    count += 1
                    check(count < 100, "unbounded deltas")
                    row = session.read()
                check(row == {"event": "error", "reason": kind, "id": request["id"]}, row)
                if kind == "cancelled":
                    marker.unlink()
                empty(session.exchange({"op": "status", "id": 2}))
                route(session.exchange(query()), "stored", 1)
                route(session.exchange(query()), "hit", 1)
                session.exit(0, quit=True)
            finally:
                session.close()


if __name__ == "__main__":
    exe = Path(sys.argv[1]).resolve(strict=True)
    with tempfile.TemporaryDirectory() as folder:
        model = Path(folder) / "HIDDEN модель.gguf"
        model.write_bytes(fixture())
        {"behavior": behavior, "state": state, "rejection": rejection, "active": active}[sys.argv[2]](
            exe, model
        )
        print("S11", sys.argv[2], "PASS")
