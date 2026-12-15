"""Black-box S0 contract. No model, source tree, old executable or Python import is required by the process."""

from __future__ import annotations

import hashlib
import json
import os
import select
import subprocess
import sys
import tempfile
from pathlib import Path

CAPS = {
    "protocol": "titan-control/1",
    "scope": "control_only",
    "backend": "none",
    "gguf": False,
    "generation": False,
}
CONTROL = ["--control-v1"]
START = {"event": "service", **CAPS}
LIMIT = 1 << 20
ALLOWED = {
    "libc.so.6",
    "libm.so.6",
    "libgcc_s.so.1",
    "libstdc++.so.6",
    "libpthread.so.0",
    "ld-linux-x86-64.so.2",
    "libasan.so.8",
    "libubsan.so.1",
}


def require(ok, reason):
    if not ok:
        raise AssertionError(reason)


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def encode(row):
    return json.dumps(row, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def unique(items):
    result = {}
    for k, v in items:
        require(k not in result, "duplicate key")
        result[k] = v
    return result


def decode(raw):
    require(
        raw.endswith(b"\n") and b"\r" not in raw and b"\0" not in raw,
        "not one LF frame",
    )
    return json.loads(raw, object_pairs_hook=unique)


def run(exe, args, data=b"", code=0):
    proc = subprocess.run([exe, *args], input=data, capture_output=True, timeout=15, check=False)
    require(
        proc.returncode == code and not proc.stderr,
        "unexpected exit or secondary diagnostic",
    )
    return proc.stdout


def arguments(exe):
    require(run(exe, ["--version"]) == b"nexus-titan S20-dev\n", "version")
    require(
        decode(run(exe, ["--capabilities"])) == {"event": "capabilities", **CAPS},
        "capabilities",
    )
    for args in (
        [],
        ["--control-v1", "--profile", "missing"],
        ["--control-v1", "--profile"],
        ["--control-v1", "--profile", "direct", "bogus"],
        ["--version", "bogus"],
        ["--worker", "nexus-engine"],
    ):
        require(
            decode(run(exe, args, code=2)) == {"event": "fatal", "reason": "invalid_arguments"},
            "argument policy",
        )
    with tempfile.TemporaryDirectory() as work:
        fifo = Path(work) / "never open this.gguf"
        os.mkfifo(fifo)
        for args in (
            ["--model", fifo],
            ["--model", Path(work) / "nonexistent.gguf"],
            ["--generate"],
            ["--gguf", fifo],
        ):
            require(
                decode(run(exe, args, code=3)) == {"event": "fatal", "reason": "not_implemented"},
                "false inference",
            )
        require(list(Path(work).iterdir()) == [fifo], "model write")


def status(epoch, count, **extra):
    return {"event": "status", "epoch": epoch, "statuses": count, **extra}


def error(reason, **extra):
    return {"event": "error", "reason": reason, **extra}


def check_batch(exe, wire, expected):
    previous = None
    for args, profile in (
        (CONTROL, "direct"),
        (CONTROL + ["--profile", "staged"], "staged"),
        (CONTROL + ["--profile", "direct"], "direct"),
    ):
        raw = run(exe, args, wire)
        lines = raw.splitlines(keepends=True)
        require(len(lines) == len(expected) + 1, "wrong terminal count")
        require(decode(lines[0]) == {**START, "profile": profile}, "wrong greeting")
        require([decode(row) for row in lines[1:]] == expected, "wrong terminal")
        require(previous is None or previous == lines[1:], "profile difference")
        previous = lines[1:]
        require(
            b"secret-input" not in raw and b'"ready"' not in raw,
            "echo or fabricated readiness",
        )


def frames(exe):
    entries = [
        ({"op": "status", "id": 0}, status(0, 1, id=0)),
        (
            {"op": "generate", "prompt": "secret-input Привет 🌍", "id": 1},
            error("not_implemented", id=1),
        ),
        (
            {"op": "load_model", "model": "secret-input", "id": 2},
            error("not_implemented", id=2),
        ),
        ({"op": "open_gguf", "id": 3}, error("not_implemented", id=3)),
        ({"op": "audit_snapshots", "id": 4}, error("not_implemented", id=4)),
        ({"op": "unregistered", "id": 5}, error("unknown_operation", id=5)),
        (b'{"op":"quit","id":-1}', error("invalid_id")),
        (b'{"op":"quit","op":"status"}', error("invalid_json")),
        (b'\0{"op":"quit"}', error("invalid_json")),
        (b'{"op":"status","id":18446744073709551616}', error("invalid_id")),
        (b"null", error("invalid_json")),
        (b"", error("invalid_json")),
        ({"op": "status", "id": 5}, status(0, 2, id=5)),
        (
            {"op": "reset", "id": 6},
            {"event": "reset", "epoch": 1, "statuses": 0, "id": 6},
        ),
        ({"id": 2**64 - 1, "op": "status"}, status(1, 1, id=2**64 - 1)),
        ({"op": "status"}, status(1, 2)),
    ]
    rows = [row if isinstance(row, bytes) else encode(row) for row, _ in entries]
    expected = [res for _, res in entries]
    check_batch(exe, b"\r\n".join(rows), expected)
    check_batch(exe, b"\n".join(rows) + b'\n{"op":"quit"}\n{"op":"status"}\n', expected)
    check_batch(exe, b"", [])


def capacity(exe):
    frame = b'{"op":"status"}'
    boundary = frame.ljust(LIMIT)
    too_big = boundary + b" "
    check_batch(
        exe,
        b"\n".join((boundary, too_big, b"!" * (LIMIT * 2), frame)),
        [status(0, 1), error("line_too_large"), error("line_too_large"), status(0, 2)],
    )


def live(exe):
    pin = digest(exe)
    for profile in ("direct", "staged", "direct"):
        p = subprocess.Popen(
            [exe, *CONTROL, "--profile", profile],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )

        def receive(p=p):
            require(select.select([p.stdout], [], [], 8)[0], "response not flushed")
            return decode(p.stdout.readline(4096))

        def send(frame, p=p):
            require(p.stdin.write(frame) == len(frame), "short request")

        try:
            require(receive() == {**START, "profile": profile}, "profile")
            pid = Path("/proc") / str(p.pid)
            actual = pid / "exe"
            require(actual.samefile(exe) and digest(actual) == pin, "running image mismatch")
            for n in range(1, 65):
                send(b'{"op":"status"}\n')
                require(receive() == status(0, n), "state lost between writes")
            send(b'{"op":"generate"}\n')
            require(receive() == error("not_implemented"), "false success")
            send(b'{"op":"reset"}\n{"op":"status"}\n')
            require(receive() == {"event": "reset", "epoch": 1, "statuses": 0}, "reset")
            require(receive() == status(1, 1) and p.poll() is None, "process recovery")
            # The kernel need not expose CONFIG_PROC_CHILDREN. C06 uses waitpid at
            # each frame; installed acceptance also checks launch symbols + PATH canaries.
            tasks = list((pid / "task").iterdir())
            require(
                len(tasks) == 1 and tasks[0].name == str(p.pid),
                "unexpected control thread",
            )
            children = tasks[0] / "children"
            if children.is_file():
                require(not children.read_text().strip(), "child process")
            own_image = False
            for row in (pid / "maps").read_text().splitlines():
                cells = row.split(maxsplit=5)
                if len(cells) < 6 or not cells[5].startswith("/") or "x" not in cells[1]:
                    continue
                lib = Path(cells[5])
                if lib.samefile(exe):
                    own_image = True
                    continue
                system = lib.resolve(strict=True).is_relative_to("/usr/lib") or lib.resolve(
                    strict=True
                ).is_relative_to("/lib")
                require(
                    system
                    and any((lib.parent / n).is_file() and (lib.parent / n).samefile(lib) for n in ALLOWED),
                    "external executable mapping",
                )
            require(own_image, "empty map witness")
            send(b'{"op":"quit"}\n')
            require(
                p.wait(timeout=8) == 0 and not p.stdout.read() and not p.stderr.read(),
                "not a clean quit",
            )
            require(digest(exe) == pin, "changed image")
        finally:
            if p.poll() is None:
                p.kill()
                p.wait(timeout=8)
            for stream in (p.stdin, p.stdout, p.stderr):
                stream.close()


def pipe(exe):
    for profile in ("direct", "staged"):
        r, w = os.pipe()
        os.close(r)
        try:
            proc = subprocess.run(
                [exe, *CONTROL, "--profile", profile],
                stdout=w,
                stderr=subprocess.PIPE,
                input=b'{"op":"status"}\n',
                check=False,
                timeout=8,
            )
            require(
                proc.returncode == 4 and not proc.stderr,
                "broken channel was not terminal",
            )
        finally:
            os.close(w)


GROUPS = {
    "arguments": arguments,
    "frames": frames,
    "capacity": capacity,
    "live": live,
    "pipe": pipe,
}
if __name__ == "__main__":
    exe = Path(sys.argv[1]).resolve(strict=True)
    label = sys.argv[2]
    GROUPS[label](exe)
    print("S0", label, "PASS")
