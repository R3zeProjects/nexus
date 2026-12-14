"""S10: strict isolated answer replay, not reusable K/V. No speed assertions."""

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
CODECS = ("none", "raw", "delta")
BUDGET = 8388608


def args(path, mode, codec="none", *flags, budget=BUDGET):
    out = ["--serve-v6", path, "--profile", mode, "--answer-bytes", str(budget)]
    if codec != "none":
        out.extend(["--snapshot-codec", codec, "--stride", "2"])
    return out + list(flags)


def empty(row):
    check(row["answer_count"] == row["answer_bytes"] == row["answer_capacity_bytes"] == 0, row)
    check(row["retained_tokens"] == row["retained_kv_bytes"] == row.get("snapshots", 0) == 0, row)


def header(row, mode, codec="none", *, budget=BUDGET, ttl=0):
    empty(row)
    check(row["event"] == "ready" and row["protocol"] == "titan-session/6", row)
    check(row["profile"] == mode and row["backend"] == "cpu" and row["cross_request_kv"], row)
    check(row["snapshot_codec"] == codec and ("snapshots" in row) == (codec != "none"), row)
    check(0 < row["answer_index_bytes"] <= row["answer_budget_bytes"] == budget, row)
    check(row["answer_ttl_ms"] == ttl and row["history"] is False and row["stream"], row)
    return row["answer_index_bytes"]


def route(row, mark, count):
    check(row["event"] == "result" and row["answer_state"] == mark, row)
    hit = mark == "hit"
    check((row["path"] == "answer_cache") == hit and row["generation"] is (not hit), row)
    check(row["generator_calls"] == int(not hit) and "namespace" not in row, row)
    check(row["answer_count"] == count and row["answer_bytes"] <= row["answer_capacity_bytes"], row)
    check(len(row["token_ids"]) == len(row["output"]) > 0 and row["finish_reason"] == "length", row)
    if hit:
        for key in (
            "reused_tokens",
            "prompt_tokens_evaluated",
            "forwarded_tokens",
            "generated_tokens",
            "kv_bytes",
            "workspace_bound_bytes",
            "captured",
            "skipped",
        ):
            check(row.get(key, 0) == 0, row)
    else:
        check(row["generated_tokens"] == len(row["token_ids"]) and row["forwarded_tokens"] > 0, row)
    return row


def status(client):
    return client.exchange({"op": "status", "id": 0})


def behavior(exe, path):
    for mode in MODES:
        for codec in CODECS:
            client = Session(exe, args(path, mode, codec))
            try:
                header(client.read(), mode, codec)
                a = route(client.exchange(ask()), "stored", 1)
                b = route(client.exchange(dict(ask(), max_tokens=2)), "stored", 2)
                check(a["output"] == "AAA" and b["output"] == "AA", (a, b))
                before = status(client)
                for stream in (True, False):
                    q = dict(ask(-3), stream=stream, cache=True, restore_only=codec != "none")
                    hit = route(client.exchange(q), "hit", 2)
                    check(hit["output"] == a["output"] and hit["token_ids"] == a["token_ids"], hit)
                if codec == "delta":
                    check(client.exchange({"op": "audit_snapshots", "id": 1})["event"] == "audit", "audit")
                after = status(client)
                check(before | {"completed": before["completed"] + 2} == after, (before, after))
                fresh = route(client.exchange(dict(ask(), cache=False)), "bypassed", 2)
                check(fresh["reused_tokens"] > 0, fresh)
                clean = route(client.exchange(dict(ask(), reuse=False)), "bypassed", 2)
                check(clean["retained_tokens"] == clean.get("snapshots", 0) == 0, clean)
                kept = route(client.exchange(ask()), "hit", 2)
                check(not kept["retained_tokens"], kept)
                name = "я" * 128
                for ns in (name, "a", "A", "", name):
                    query = dict(ask(), namespace=ns)
                    changed = route(client.exchange(query), "stored", 1)
                    check(changed["path"] == "cold", changed)
                    route(client.exchange(query), "hit", 1)
                route(client.exchange(dict(ask(), cache=False, namespace="b")), "bypassed", 0)
                route(client.exchange(dict(ask(), namespace=name)), "stored", 1)
                route(client.exchange(dict(ask(), namespace=name, reset=True)), "stored", 1)
                empty(client.exchange({"op": "reset", "id": 0}))
                route(client.exchange(dict(ask(), namespace=name)), "stored", 1)
                client.exit(0, quit=True)
            finally:
                client.close()


def quotas(exe, path):
    for mode in MODES:
        setup, row = call(exe, path, encode(ask()), flags=args(path, mode))
        index = header(setup, mode)
        price = row["answer_bytes"]
        check(price == (3 + row["input_tokens"]) * 4 + 3, row)
        for limit in (index, index + price - 1, index + price, 1 << 30):
            ready, a, b, c, d = call(
                exe,
                path,
                encode(ask()) * 2 + encode(dict(ask(), max_tokens=2)) + encode(ask()),
                flags=args(path, mode, budget=limit),
            )
            header(ready, mode, budget=limit)
            check(all(r["answer_capacity_bytes"] <= limit - index for r in (a, b, c, d)), (a, b, c, d))
            if limit < index + price:
                route(a, "no_space", 0)
                route(b, "no_space", 0)
            elif limit == index + price:
                route(b, "hit", 1)
                route(c, "stored", 1)
                route(d, "stored", 1)
            else:
                route(d, "hit", 2)
        (bad,) = call(exe, path, b"", flags=args(path, mode, budget=index - 1), code=6)
        check(bad["reason"] == "budget_exhausted", bad)
        client = Session(exe, args(path, mode, "none", "--answer-ttl-ms", "5"))
        try:
            header(client.read(), mode, ttl=5)
            route(client.exchange(ask()), "stored", 1)
            time.sleep(0.04)
            route(client.exchange(ask()), "stored", 1)
            client.exit(0, quit=True)
        finally:
            client.close()


def rejection(exe, path):
    for mode in MODES:
        path.write_bytes(fixture())
        flags = args(path, mode)
        for extra in (
            [],
            ["--answer-bytes", "0"],
            ["--answer-bytes", "-1"],
            ["--answer-bytes", "1.0"],
            ["--answer-bytes", "1073741825"],
            ["--answer-bytes", "18446744073709551616"],
        ):
            (bad,) = call(exe, path, b"", flags=flags[:-2] + extra, code=2)
            check(bad["reason"] == "invalid_arguments", bad)
        for option in (
            ["--answer-bytes", "8192"],
            ["--answer-ttl-ms", "0"],
            ["--answer-ttl-ms", "86400001"],
            ["--answer-ttl-ms", "2", "--answer-ttl-ms", "2"],
            ["--snapshot-codec", "foo"],
            ["--snapshot-codec", "raw", "--snapshot-codec", "delta"],
            ["--stride", "1"],
            ["--slots", "1"],
            ["--checkpoint-decode", "off"],
            ["--snapshot-bytes", "8192"],
        ):
            (bad,) = call(exe, path, b"", flags=flags + option, code=2)
            check(bad["reason"] == "invalid_arguments", bad)
        for version in range(1, 6):
            base = [f"--serve-v{version}", path, "--profile", mode]
            (bad,) = call(exe, path, b"", flags=base + flags[-2:], code=2)
            check(bad["reason"] == "invalid_arguments", bad)
            ready, c, ns = call(
                exe, path, encode(dict(ask(), cache=True)) + encode(dict(ask(), namespace="")), flags=base
            )
            check(ready["protocol"] == f"titan-session/{version}" and "answer_bytes" not in ready, ready)
            check(c["reason"] == "not_implemented" and ns["reason"] == "invalid_json_fields", (c, ns))
        for bad in (
            b'{"op":"generate","namespace":"a","namespace":"a"}\n',
            b"not a frame\n",
            encode(dict(ask(), max_tokens=6)),
            encode(dict(ask(), chat=True)),
            encode(dict(ask(), cache=1)),
            encode(dict(ask(), temperature=0)),
            *(encode(dict(ask(), namespace=v)) for v in (None, 1, False, {}, [], "A\0B", "я" * 128 + "x")),
            *(
                encode({"op": op, key: value})
                for op in ("status", "reset", "audit_snapshots", "quit")
                for key, value in (("cache", False), ("namespace", ""))
            ),
        ):
            ready, a, failure, st, again = call(
                exe,
                path,
                encode(ask()) + bad + encode({"op": "status"}) + encode(ask()),
                flags=args(path, mode, "delta"),
            )
            header(ready, mode, "delta")
            route(a, "stored", 1)
            check(failure["event"] == "error", failure)
            empty(st)
            route(again, "stored", 1)
        for codec in ("none", "raw"):
            _, bad = call(exe, path, encode({"op": "audit_snapshots"}), flags=args(path, mode, codec))
            check(bad["reason"] == "not_implemented", bad)
        client = Session(exe, flags)
        try:
            header(client.read(), mode)
            route(client.exchange(ask()), "stored", 1)
            path.write_bytes(path.read_bytes() + b"\0")
            check(client.exchange(ask())["reason"] == "model_source_changed", "stale hit")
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
            session = Session(exe, args(path, mode, "delta", "--cancel-file", marker))
            try:
                header(session.read(), mode, "delta")
                route(session.exchange(ask()), "stored", 1)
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
                empty(session.exchange({"op": "status", "id": 2}))
                route(session.exchange(ask()), "stored", 1)
                route(session.exchange(ask()), "hit", 1)
                session.exit(0, quit=True)
            finally:
                session.close()


if __name__ == "__main__":
    exe = Path(sys.argv[1]).resolve(strict=True)
    with tempfile.TemporaryDirectory() as folder:
        model = Path(folder) / "HIDDEN модель.gguf"
        model.write_bytes(fixture())
        {"behavior": behavior, "quotas": quotas, "rejection": rejection, "active": active}[sys.argv[2]](
            exe, model
        )
        print("S10", sys.argv[2], "PASS")
