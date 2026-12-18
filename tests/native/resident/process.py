"""S5a: actual pipe, actual descriptor and CPU forward pass, no worker substitute."""

from __future__ import annotations

import json
import runpy
import select
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

fixture = runpy.run_path(str(Path(__file__).parents[1] / "completion/process.py"))["fixture"]
PROFILES = ("direct", "staged")
LIMIT = 1 << 20


def check(ok, why):
    if not ok:
        raise AssertionError(why)


def encode(obj):
    return json.dumps(obj, ensure_ascii=True).encode("ascii") + b"\n"


def frame(line):
    check(line.endswith(b"\n") and b"HIDDEN" not in line and b".gguf" not in line, "wire redaction or frame")
    return json.loads(line)


def header(row, mode):
    check(
        row["event"] == "ready"
        and row["protocol"] == "titan-session/1"
        and row["scope"] == "resident_plain_text"
        and row["backend"] == "cpu"
        and row["preflight"] == "bos_forward"
        and row["profile"] == mode,
        row,
    )
    check(row["context"] == 8 and row["vocabulary"] == 261, row)
    check(not any(row[k] for k in ("history", "cross_request_kv", "cancellation", "stream")), row)
    state(row, 0, 0)


def state(row, epoch, completed):
    check(row["epoch"] == epoch and row["completed"] == completed, row)
    check(row["peak_payload_bytes"] == 2088 and row["live_payload_bytes"] == 0, row)


def ask(i=1):
    return {"id": i, "op": "generate", "prompt": "X", "max_tokens": 3}


def reply(row, i, output="AAA"):
    check(
        row["event"] == "result"
        and row["protocol"] == "titan-session/1"
        and row["backend"] == "cpu"
        and row["scope"] == "resident_plain_text"
        and row["output"] == output
        and row["generation"] is True
        and row["id"] == i
        and type(row["id"]) is type(i),
        row,
    )
    check(row["generated_tokens"] == len(row["token_ids"]) and row["input_tokens"] == 3, row)


def call(exe, path, data, mode="direct", *, code=0, flags=None):
    args = ["--serve-v1", path, "--profile", mode] if flags is None else flags
    p = subprocess.run([exe, *args], input=data, capture_output=True, timeout=20, check=False)
    check(p.returncode == code and not p.stderr, (p.returncode, p.stdout[:160], p.stderr[:160]))
    return [frame(line) for line in p.stdout.splitlines(keepends=True)]


class Live:
    def __init__(self, exe, path, mode):
        self.child = subprocess.Popen(
            [exe, "--serve-v1", path, "--profile", mode],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self.pid = self.child.pid

    def read(self):
        watch = self.child.stdout
        check(select.select([watch], [], [], 10)[0], "no live response before EOF")
        return frame(watch.readline())

    def exchange(self, obj):
        data = encode(obj)
        check(self.child.stdin.write(data) == len(data), "short input")
        row = self.read()
        check(row.get("id") == obj["id"], row)
        return row

    def exit(self, code, *, quit=False):
        if quit:
            self.child.stdin.write(encode({"op": "quit"}))
        check(self.child.wait(timeout=10) == code, "exit before forced EOF")
        check(not self.child.stderr.read() and not self.child.stdout.read(), "stray message")

    def close(self):
        if self.child.poll() is None:
            self.child.kill()
        self.child.wait(timeout=5)
        for stream in (self.child.stdin, self.child.stdout, self.child.stderr):
            stream.close()


def lifecycle(exe, path):
    for mode in PROFILES:
        path.write_bytes(fixture())
        original = path.stat()
        live = Live(exe, path, mode)
        try:
            header(live.read(), mode)
            proc = Path("/proc") / str(live.pid)
            check((proc / "exe").resolve() == exe, "wrong process")
            fd_root = proc / "fd"

            def descriptors(fd_root=fd_root, original=original):
                return [
                    f.name
                    for f in fd_root.iterdir()
                    if (f.stat().st_dev, f.stat().st_ino) == (original.st_dev, original.st_ino)
                ]

            fds = descriptors()
            check(len(fds) == 1, "not one model descriptor")
            state(live.exchange({"op": "status", "id": "first"}), 0, 0)
            for i in range(5):
                row = live.exchange(ask(i))
                reply(row, i)
                state(row, 0, i + 1)
                check(row["token_ids"] == [260] * 3 and row["finish_reason"] == "length", row)
            bad = live.exchange(dict(ask(5), prompt="XXXX"))
            check(bad == {"event": "error", "id": 5, "reason": "context_exceeded"}, bad)
            state(live.exchange({"op": "status", "id": "after error"}), 0, 5)
            other = path.with_suffix(".new")
            other.write_bytes(fixture(3 + ord("B")))
            other.replace(path)
            row = live.exchange(ask(-6))
            reply(row, -6)
            state(row, 0, 6)
            check(descriptors() == fds, "model replaced in active session")
            row = live.exchange({"op": "reset", "id": 7})
            check(row["event"] == "reset", row)
            state(row, 1, 0)
            row = live.exchange(ask("last"))
            reply(row, "last")
            state(row, 1, 1)
            check(descriptors() == fds, "model replaced at reset")
            live.exit(0, quit=True)
        finally:
            live.close()
        hello, row = call(exe, path, encode(ask()), mode)
        header(hello, mode)
        reply(row, 1, "BBB")
        state(row, 0, 1)


def opening(exe, path):
    for args in (
        ["--serve-v1"],
        ["--serve-v1", path, "--profile"],
        ["--serve-v1", path, "--profile", "gpu"],
        ["--serve-v1", path, "--worker", "direct"],
        ["--serve-v1", path, "extra"],
    ):
        check(
            call(exe, path, b"", flags=args, code=2) == [{"event": "fatal", "reason": "invalid_arguments"}],
            args,
        )
    path.unlink()
    check(call(exe, path, b"", code=6) == [{"event": "fatal", "reason": "model_not_found"}], "no file")
    broken = bytearray(fixture())
    position = broken.index(struct.pack("<ff", 1.0, 0.0) * 261)
    struct.pack_into("<f", broken, position + 8, float("nan"))
    for data, why in (
        (fixture(kind="unknown"), "unsupported_tokenizer"),
        (fixture()[:-1], "truncated_gguf_weights"),
        (broken, "nonfinite_weight"),
    ):
        path.write_bytes(data)
        check(call(exe, path, encode(ask()), code=6) == [{"event": "fatal", "reason": why}], why)
    for mode in PROFILES:
        path.write_bytes(fixture())
        live = Live(exe, path, mode)
        try:
            header(live.read(), mode)
            reply(live.exchange(ask(1)), 1)
            path.write_bytes(fixture()[:-32])
            check(
                live.exchange(ask(2)) == {"event": "error", "id": 2, "reason": "model_source_changed"},
                "source change",
            )
            live.exit(6)
        finally:
            live.close()
        path.write_bytes(fixture())
        hello, row = call(exe, path, encode(ask()), mode)
        header(hello, mode)
        reply(row, 1)


def grammar(exe, path):
    obj = {"op": "status", "id": 42}
    raw = encode(obj).rstrip(b"\n")
    cases = [
        (b"\n", "invalid_json", None),
        (b"{\xff}\n", "invalid_json", None),
        (b'{"id":2,"id":3}\n', "invalid_json", None),
        (b'{"id":1e0}\n', "invalid_id", None),
        (b'{"id":true}\n', "invalid_id", None),
        (b'{"id":1,"model":"HIDDEN"}\n', "invalid_json_fields", None),
        (encode(dict(ask(22), prompt="HIDDEN\0")), "invalid_prompt", 22),
        (encode(dict(ask(23), prompt="")), "invalid_prompt", 23),
        (encode(dict(ask(24), prompt="X" * 65537)), "input_limit", 24),
        (encode(dict(ask(25), stream=True)), "not_implemented", 25),
        (encode(dict(ask(26), reuse=True)), "not_implemented", 26),
        (encode(dict(ask(27), max_tokens=0)), "invalid_json_fields", 27),
        (encode({"op": "audit_snapshots", "id": "no"}), "not_implemented", "no"),
        (encode({"op": "fake", "id": 30}), "unknown_operation", 30),
        (encode({"op": "quit", "id": 31, "prompt": "HIDDEN"}), "invalid_json_fields", 31),
        (raw.ljust(LIMIT + 1, b" ") + b"\n", "line_too_large", None),
    ]
    for mode in PROFILES:
        data = b"".join(x for x, _, _ in cases) + raw.ljust(LIMIT, b" ") + b"\n"
        ids = ['\tДека🙂\n"\\', "", -(2**63), 2**64 - 1, 0]
        for i in ids:
            data += encode(ask(i))
        data += b'{"max_tokens":1,"prompt":"X\\r\\n"}\r\n'
        data += '{"max_tokens":1,"prompt":"Й"}\n'.encode()
        data += encode({"op": "quit"}) + encode(ask())
        hello, *rows = call(exe, path, data, mode)
        header(hello, mode)
        check(len(rows) == len(cases) + 1 + len(ids) + 2, "response count")
        for (_, why, i), row in zip(cases, rows[: len(cases)], strict=True):
            expected = {"event": "error", "reason": why}
            if i is not None:
                expected["id"] = i
            check(row == expected, (expected, row))
        status, *results = rows[len(cases) :]
        state(status, 0, 0)
        check(status["event"] == "status" and status["id"] == 42, status)
        for k, i in enumerate(ids):
            reply(results[k], i)
            state(results[k], 0, k + 1)
        for k, n in enumerate((5, 4)):
            row = results[len(ids) + k]
            check(row["input_tokens"] == n and "id" not in row and row["output"] == "A", row)
            state(row, 0, len(ids) + k + 1)


def channel(exe, path):
    for mode in PROFILES:
        (initial,) = call(exe, path, b"", mode)
        header(initial, mode)
        for data, output in (
            (fixture(2), ""),
            (fixture(stop_after_one=True), "A"),
            (fixture(3), "\0" * 3),
            (fixture(3 + 10), "\n" * 3),
            (fixture(3 + 34), '"' * 3),
        ):
            path.write_bytes(data)
            hello, row = call(exe, path, encode(ask()).rstrip(), mode)
            header(hello, mode)
            reply(row, 1, output)
            check(row["finish_reason"] == ("stop" if len(output) < 3 else "length"), row)
        path.write_bytes(fixture(258))
        hello, row, status = call(exe, path, encode(ask()) + encode({"op": "status"}), mode)
        header(hello, mode)
        check(row == {"event": "error", "reason": "invalid_output_utf8", "id": 1}, row)
        state(status, 0, 0)
        path.write_bytes(fixture())
        (row,) = call(exe, path, b"", flags=["--serve-v1", path])
        header(row, "direct")
        live = Live(exe, path, mode)
        try:
            header(live.read(), mode)
            live.child.stdout.close()
            live.child.stdin.write(encode(ask()))
            check(live.child.wait(timeout=10) == 4 and not live.child.stderr.read(), "closed channel")
        finally:
            live.close()


if __name__ == "__main__":
    program = Path(sys.argv[1]).resolve(strict=True)
    group = sys.argv[2]
    with tempfile.TemporaryDirectory() as folder:
        model = Path(folder) / "HIDDEN модель.gguf"
        model.write_bytes(fixture())
        if group == "library":
            result = subprocess.run(
                [program, model, sys.argv[3]], input=b"", capture_output=True, timeout=30, check=False
            )
            check(
                result.returncode == 0 and b"checks=" in result.stdout and not result.stderr,
                (result.returncode, result.stderr[:480]),
            )
            print(result.stdout.decode().strip())
        else:
            {"lifecycle": lifecycle, "opening": opening, "grammar": grammar, "channel": channel}[group](
                program, model
            )
    print("S5a", group, "PASS")
