"""S5b: actual Linux pipes, per-piece byte deltas, client-owned cancellation and recovery."""

from __future__ import annotations

import fcntl
import runpy
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

helpers = runpy.run_path(str(Path(__file__).parents[1] / "resident/process.py"))
fixture, ask, encode, check, state, call, Live = (
    helpers[k] for k in ("fixture", "ask", "encode", "check", "state", "call", "Live")
)
PROFILES = ("direct", "staged")
BASE = {"event": "delta", "bytes": [65]}


def args(path, mode, marker=None):
    flags = ["--serve-v2", path, "--profile", mode]
    if marker is not None:
        flags.extend(("--cancel-file", marker))
    return flags


def header(r, mode, cancel=False):
    check(r["protocol"] == "titan-session/2" and r["event"] == "ready" and r["profile"] == mode, r)
    check(
        r["scope"] == "resident_plain_text" and r["backend"] == "cpu" and r["preflight"] == "bos_forward", r
    )
    check(r["stream"] is True and r["deadline"] is True and r["cancellation"] is cancel, r)
    check(not r["history"] and not r["cross_request_kv"], r)
    state(r, 0, 0)


def terminal(r, output, epoch, completed):
    check(r["protocol"] == "titan-session/2" and r["event"] == "result" and r["generation"] is True, r)
    check(r["output"] == output and r["generated_tokens"] == len(r["token_ids"]), r)
    state(r, epoch, completed)


class Session(Live):
    def __init__(self, exe, flags):
        self.child = subprocess.Popen(
            [exe, *flags], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0
        )
        self.pid = self.child.pid

    def send(self, request):
        data = encode(request)
        check(self.child.stdin.write(data) == len(data), "short request")


def stream(exe, path):
    for mode in PROFILES:
        no_id = dict(ask(), stream=True)
        del no_id["id"]
        queries = [no_id, dict(ask(-1), stream=True), dict(ask('Ж\n"💧'), stream=True, timeout_ms=86400000)]
        rows = call(
            exe,
            path,
            b"".join(map(encode, [*queries, ask(4), {"op": "reset"}, {"op": "status"}])),
            flags=args(path, mode),
        )
        header(rows.pop(0), mode)
        for i, request in enumerate(queries, 1):
            delta = dict(BASE, id=request["id"]) if "id" in request else BASE
            check(rows[:3] == [delta] * 3, rows[:3])
            result = rows[3]
            check(result.get("id") == request.get("id") and ("id" in result) == ("id" in request), result)
            terminal(result, "AAA", 0, i)
            del rows[:4]
        response, fresh, status = rows
        terminal(response, "AAA", 0, 4)
        check(fresh["event"] == "reset" and status["event"] == "status", rows)
        for row in (fresh, status):
            state(row, 1, 0)
        old, failure = call(exe, path, encode(queries[1]), mode)
        check(old["protocol"] == "titan-session/1" and failure["reason"] == "not_implemented", old)
        (ready,) = call(exe, path, encode({"op": "quit"}) + encode(ask()), flags=["--serve-v2", path])
        header(ready, "direct")


def multibyte():
    # First forward chooses byte C3; feeding it back changes the next logit winner to A9.
    first, second = 3 + 0xC3, 3 + 0xA9
    data = bytearray(fixture(first))
    start = data.index(struct.pack("<ff", 1.0, 0.0) * 261)
    output = (start + 261 * 8 + 31) & ~31
    check(struct.unpack_from("<ff", data, output + first * 8) == (1.0, 0.0), "fixture layout")
    struct.pack_into("<ff", data, start + first * 8, 0.0, 1.0)
    struct.pack_into("<ff", data, output + second * 8, 0.0, 1.0)
    return data


def pieces(exe, path):
    for mode in PROFILES:
        prompt = dict(ask(), stream=True)
        for winner, late, result in (
            (2, False, ""),
            (260, True, "A"),
            (3, False, "\x00" * 3),
            (13, False, "\n" * 3),
            (37, False, '"' * 3),
            (95, False, "\\" * 3),
            (259, False, " " * 3),
        ):
            path.write_bytes(fixture(winner, stop_after_one=late))
            ready, *deltas, done = call(exe, path, encode(prompt), flags=args(path, mode))
            header(ready, mode)
            check(deltas == [{"event": "delta", "id": 1, "bytes": [ord(c)]} for c in result], deltas)
            terminal(done, result, 0, 1)
            check(done["finish_reason"] == ("stop" if winner == 2 or late else "length"), done)
        path.write_bytes(multibyte())
        requests = encode(dict(prompt, max_tokens=1)) + encode(dict(prompt, id=2, max_tokens=2))
        ready, partial, error, a, b, done = call(exe, path, requests, flags=args(path, mode))
        header(ready, mode)
        check(partial == {"event": "delta", "id": 1, "bytes": [195]}, partial)
        check(error == {"event": "error", "id": 1, "reason": "invalid_output_utf8"}, error)
        check([a, b] == [{"event": "delta", "id": 2, "bytes": [n]} for n in (195, 169)], (a, b))
        terminal(done, "é", 0, 1)


def rejection(exe, path):
    for mode in PROFILES:
        marker = path.parent / "missing" / "stop"
        (fatal,) = call(exe, path, b"", flags=args(path, mode, marker), code=6)
        check(fatal == {"event": "fatal", "reason": "cancel_channel_error"}, fatal)
        for options in (
            ["--profile", "bad"],
            ["--cancel-file"],
            ["--cancel-file", ""],
            ["--unknown", "1"],
            ["--profile", mode, "--profile", mode],
            ["--cancel-file", "a", "--cancel-file", "b"],
        ):
            (failure,) = call(exe, path, b"", flags=["--serve-v2", path, *options], code=2)
            check(failure == {"event": "fatal", "reason": "invalid_arguments"}, failure)
        query = dict(ask(), stream=True)
        rows = call(
            exe,
            path,
            b"".join(encode(dict(query, timeout_ms=n)) for n in [0, -1, False, 1.5, 86400001])
            + encode(dict(query, reuse=True))
            + encode(ask(8)),
            flags=args(path, mode),
        )
        header(rows[0], mode)
        check(rows[1:6] == [{"event": "error", "reason": "invalid_json_fields"}] * 5, rows[1:6])
        check(rows[6] == {"event": "error", "reason": "not_implemented", "id": 1}, rows[6])
        terminal(rows[7], "AAA", 0, 1)
        check(len(rows) == 8, "stray output")
        marker = path.parent / "cancel"
        marker.write_bytes(b"unchanged")
        s = Session(exe, args(path, mode, marker))
        try:
            header(s.read(), mode, True)
            for n in range(2):
                check(s.exchange(query) == {"event": "error", "reason": "cancelled", "id": 1}, "stale marker")
                check(marker.read_bytes() == b"unchanged", "worker must not consume the marker")
                state(s.exchange({"op": "reset", "id": -1}), n + 1, 0)
            marker.unlink()
            marker.mkdir()
            check(
                s.exchange(ask()) == {"event": "error", "reason": "cancel_channel_error", "id": 1},
                "channel failure",
            )
            marker.rmdir()
            terminal(s.exchange(ask()), "AAA", 2, 1)
            s.exit(0, quit=True)
        finally:
            s.close()


def active(exe, path):
    # With a 4096-byte pipe fewer than three of these 1500+ byte delta frames fit.
    # Once delta #1 was read, the worker cannot complete all steps before we signal.
    pattern = b"llama.context_length" + struct.pack("<II", 4, 8)
    raw = fixture()
    check(raw.count(pattern) == 1, "fixture context")
    path.write_bytes(raw.replace(pattern, pattern[:-4] + struct.pack("<I", 128)))
    marker = path.parent / "cancel"
    request = dict(ask("\x01" * 256), stream=True, max_tokens=100)
    for mode in PROFILES:
        for channel_loss in (False, True):
            s = Session(exe, args(path, mode, marker))
            try:
                header(s.read(), mode, True)
                actual = fcntl.fcntl(s.child.stdout, fcntl.F_SETPIPE_SZ, 4096)
                check(actual == 4096, "not the admitted Linux pipe size")
                s.send(request)
                fragment = dict(BASE, id=request["id"])
                check(s.read() == fragment, "first fragment")
                if channel_loss:
                    s.child.stdout.close()
                    check(
                        s.child.wait(timeout=10) == 4 and not s.child.stderr.read(),
                        "closed output must end process",
                    )
                    continue
                marker.touch(exist_ok=False)
                emitted = 1
                while True:
                    row = s.read()
                    if row != fragment:
                        break
                    emitted += 1
                    check(emitted <= 100, "too many deltas")
                check(row == {"event": "error", "id": request["id"], "reason": "cancelled"}, row)
                check(marker.is_file(), "marker ownership")
                marker.unlink()
                state(s.exchange({"op": "status", "id": "check"}), 0, 0)
                terminal(s.exchange(ask(9)), "AAA", 0, 1)
                s.exit(0, quit=True)
            finally:
                s.close()


if __name__ == "__main__":
    exe = Path(sys.argv[1]).resolve(strict=True)
    group = sys.argv[2]
    with tempfile.TemporaryDirectory() as folder:
        model = Path(folder) / "HIDDEN модель.gguf"
        model.write_bytes(fixture())
        {"stream": stream, "pieces": pieces, "rejection": rejection, "active": active}[group](exe, model)
    print("S5b", group, "PASS")
