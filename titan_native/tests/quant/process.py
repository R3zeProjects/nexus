"""S12–S21: installed CLI, dense control, malformed matrices and a live cancellation."""

import fcntl
import runpy
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parent
kit = runpy.run_path(str(root.parent / "chat/process.py"))
args, header, query, route, empty, Session, check = (
    kit[k] for k in ("args", "header", "query", "route", "empty", "Session", "check")
)
fixture = runpy.run_path(str(root / "models.py"))["fixture"]
ask = runpy.run_path(str(root.parent / "completion/process.py"))["ask"]


def behavior(exe, path, *, storage=8):
    path.write_bytes(fixture("dense", storage=storage))
    ref = ask(exe, path)
    check(ref["output"] == "AAA" and ref["token_ids"] == [260] * 3, ref)
    scratch = 5968 + (4 * 6 * (256 - 32) if storage in (10, 11, 12, 13, 14) else 0)
    check(ref["kv_bytes"] == 1280 and ref["workspace_bound_bytes"] == scratch, ref)
    for kind in ("quant", "mixed"):
        if storage in (10, 11, 12, 13, 14):
            peak = 256 * 34 if kind == "mixed" else 261 * 32 * 4
        else:
            peak = 261 * {2: 18, 3: 20, 6: 22, 7: 24, 8: 34}[storage]
        path.write_bytes(fixture(kind, storage=storage))
        actual = ask(exe, path)
        check(actual == dict(ref, workspace_bound_bytes=scratch + 128, peak_payload_bytes=peak), actual)
        flags = ["--decode-ids", path, "--ids", "1,259,91", "--steps", "3"]
        ids = ask(exe, path, prompt=b"", args=flags)
        check(ids["ids"] == ref["token_ids"] and ids["workspace_bound_bytes"] == scratch + 128, ids)
        check(ids["live_payload_bytes"] == 0 and ids["peak_payload_bytes"] == peak, ids)


def rejection(exe, path, *, storage=8):
    for case, reason in (
        ("shape", "invalid_tensor"),
        ("norm", "unsupported_layout"),
        ("other", "unsupported_layout"),
        ("bad", "nonfinite_weight"),
    ):
        path.write_bytes(fixture(case, storage=storage))
        check(ask(exe, path, code=6) == {"event": "error", "reason": reason}, case)
    if storage in (3, 7, 10, 12, 13):
        path.write_bytes(fixture("bad-offset", storage=storage))
        check(ask(exe, path, code=6) == {"event": "error", "reason": "nonfinite_weight"}, "bad-offset")
    if storage == 10:
        packed = fixture(storage=storage)
        for length in (84 - 15, 84 - 79, 84 - 81, 84 - 83):
            path.write_bytes(packed[:-length])
            check(ask(exe, path, code=6)["reason"] == "truncated_gguf_weights", length)
    if storage == 11:
        packed = fixture(storage=storage)
        for length in (110 - 31, 110 - 95, 110 - 107):
            path.write_bytes(packed[:-length])
            check(ask(exe, path, code=6)["reason"] == "truncated_gguf_weights", length)
    if storage == 13:
        packed = fixture(storage=storage)
        for length in (176 - 48, 176 - 16, 176 - 4):
            path.write_bytes(packed[:-length])
            check(ask(exe, path, code=6)["reason"] == "truncated_gguf_weights", length)
    path.write_bytes(fixture(storage=storage)[:-1])
    check(ask(exe, path, code=6)["reason"] == "truncated_gguf_weights", "truncated")
    path.write_bytes(fixture(storage=storage))
    check(ask(exe, path)["output"] == "AAA", "reopen")


def active(exe, path, *, storage=8):
    path.write_bytes(fixture(storage=storage))
    marker = path.parent / "stop"
    for mode in ("direct", "staged"):
        flags = args(path, mode, prefix=True, answers=True, codec="delta")
        session = Session(exe, flags + ["--cancel-file", marker])
        try:
            header(session.read(), mode, prefix=True)
            initial = session.exchange(query())
            route(initial, "stored", 1)
            check(initial["token_ids"] == [260] * 3, initial)
            check(fcntl.fcntl(session.child.stdout, fcntl.F_SETPIPE_SZ, 4096) == 4096, "pipe")
            request = query("\x01" * 256, restore_only=True, stream=True, max_tokens=100, timeout_ms=120000)
            session.send(request)
            chunk = {"event": "delta", "bytes": [65], "id": request["id"]}
            check(session.read() == chunk, "first token")
            marker.touch(exist_ok=False)
            row = session.read()
            seen = 1
            while row == chunk:
                seen += 1
                check(seen < 100, "cancel before completion")
                row = session.read()
            check(row == {"event": "error", "reason": "cancelled", "id": request["id"]}, row)
            marker.unlink()
            empty(session.exchange({"op": "status", "id": 2}))
            route(session.exchange(query()), "stored", 1)
            route(session.exchange(query()), "hit", 1)
            session.exit(0, quit=True)
        finally:
            session.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        worker = Path(sys.argv[1]).resolve(strict=True)
        {"behavior": behavior, "rejection": rejection, "active": active}[sys.argv[2]](
            worker, Path(temp) / "HIDDEN модель.gguf"
        )
        print("S12", sys.argv[2], "PASS")
