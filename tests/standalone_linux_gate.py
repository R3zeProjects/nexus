"""S6 B: explicit Linux gate. Requires a real installed S5b; never silently skipped."""

from __future__ import annotations

import hashlib
import os
import runpy
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from nexus_simple import _standalone_io as io
from nexus_simple import _standalone_wire as w


@pytest.fixture(scope="module")
def installed():
    assert sys.platform == "linux", "S6 Linux gate requires a native Linux host"
    exe = Path(os.environ["TITAN_STANDALONE_TEST_BIN"]).resolve(strict=True)
    pin = os.environ["TITAN_STANDALONE_TEST_SHA256"]
    assert os.access(exe, os.X_OK) and hashlib.sha256(exe.read_bytes()).hexdigest() == pin
    return exe, pin


@pytest.fixture
def model(tmp_path):
    build = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "titan_native/tests/completion/process.py")
    )["fixture"]
    path = tmp_path / "Вес 1.gguf"
    path.write_bytes(build())
    return path


@pytest.fixture
def pipes():
    source, feed = os.pipe()
    sink, target = os.pipe()
    try:
        yield io.Pipes(source, target), feed, sink
    finally:
        for fd in (source, feed, sink, target):
            os.close(fd)


def test_split_read_and_joined_frames(pipes):
    link, feed, _ = pipes
    os.write(feed, b'{"event":"a')
    with pytest.raises(w.TitanProcessError, match="transport_timeout"):
        link.receive(io.after(5))
    # The buffer still has an incomplete frame. An actual session retires on timeout.
    os.write(feed, b'"}\n{"event":"b"}\n')
    assert link.receive(io.after(500)) == b'{"event":"a"}\n'
    with pytest.raises(w.TitanProtocolError):
        link.boundary()
    assert link.receive(io.after(500)) == b'{"event":"b"}\n'
    link.boundary()
    os.write(feed, b"x")
    with pytest.raises(w.TitanProtocolError):
        link.boundary()


def test_exact_large_write(pipes):
    link, _, sink = pipes
    payload = b"x" * 393216 + b"\n"
    copies = []

    def reader():
        remaining = len(payload)
        while remaining:
            b = os.read(sink, min(remaining, 8192))
            if not b:
                break
            copies.append(b)
            remaining -= len(b)

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    link.send(payload, io.after(5000))
    thread.join(5)
    assert not thread.is_alive() and b"".join(copies) == payload


def test_write_timeout_and_deadline(pipes):
    link, feed, _ = pipes
    with pytest.raises(w.TitanProcessError, match="transport_timeout"):
        link.send(b"a" * (1 << 20), io.after(5))
    os.write(feed, b"X\nY\n")
    assert link.receive(io.after(500)) == b"X\n"
    with pytest.raises(w.TitanProcessError, match="transport_timeout"):
        link.receive(0)


@pytest.mark.parametrize("over", [False, True])
def test_frame_limit(pipes, over):
    link, feed, _ = pipes
    payload = b"a" * (w.MAX_LINE + int(over)) + b"\n"
    os.set_blocking(feed, False)
    finished = threading.Event()

    def writer():
        i = 0
        while i < len(payload) and not finished.is_set():
            try:
                i += os.write(feed, payload[i : i + 8192])
            except BlockingIOError:
                finished.wait(0.0001)

    thread = threading.Thread(target=writer)
    thread.start()
    try:
        if over:
            with pytest.raises(w.TitanProtocolError):
                link.receive(io.after(5000))
        else:
            assert link.receive(io.after(5000)) == payload
    finally:
        finished.set()
        thread.join(5)
        assert not thread.is_alive()


def test_broken_channel_no_retry():
    source, feed = os.pipe()
    sink, target = os.pipe()
    os.close(feed)
    os.close(sink)
    try:
        link = io.Pipes(source, target)
        with pytest.raises(w.TitanProcessError):
            link.receive(io.after(500))
        with pytest.raises(w.TitanProcessError):
            link.send(b"{}\n", io.after(500))
    finally:
        os.close(source)
        os.close(target)


def test_actual_image_identity_channel_cleanup(installed, model, tmp_path, monkeypatch):
    worker, pin = installed
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("TITAN_SESSION_ENGINE", "ignored")
    for profile in ("direct", "staged"):
        config = io.Launch(worker, model, profile, pin)
        endpoint = io.start(config, io.after(5000))
        pid = endpoint.pid
        assert type(pid) is int and pid > 0 and endpoint.worker_sha256 == pin and endpoint.version == 1
        root = endpoint.marker.parent
        try:
            assert (root.stat().st_mode & 0o077) == 0
            hello = w.read_ready(endpoint.receive(io.after(5000)), profile)
            assert hello.vocabulary == 261 and hello.context == 8
            endpoint.identify()
            assert os.path.samefile(f"/proc/{pid}/exe", worker)
            endpoint.boundary()
            endpoint.signal()
            endpoint.signal()
            assert endpoint.marker.is_file() and endpoint.marker.stat().st_size == 0
            endpoint.clear()
            endpoint.clear()
            assert not endpoint.marker.exists()
            cmd = w.control(1, "status")
            endpoint.send(cmd.body, io.after(500))
            status = w.Exchange(hello, hello.initial, cmd).feed(endpoint.receive(io.after(5000)))
            assert status == hello.initial
        finally:
            endpoint.shutdown(True)
            endpoint.shutdown(False)
        assert endpoint.pid is None and not root.exists()
        with pytest.raises(ChildProcessError):
            os.waitpid(pid, os.WNOHANG)


def test_refuse_missing_changed_and_non_executable(installed, model, tmp_path):
    worker, pin = installed
    not_worker = tmp_path / "not a worker"
    not_worker.write_text("not executable")
    for path in (tmp_path / "missing", tmp_path, not_worker):
        with pytest.raises(w.TitanProcessError):
            io.start(io.Launch(path, model, "direct", pin), io.after(500))
    with pytest.raises(w.TitanProcessError, match="worker_hash_mismatch"):
        io.start(io.Launch(worker, model, "direct", "0" * 64), io.after(500))
    with pytest.raises(w.TitanProcessError, match="transport_timeout"):
        io.start(io.Launch(worker, model, "direct", pin), 0)
    with pytest.raises(w.TitanProcessError):
        io.start(io.Launch(worker, tmp_path / "missing", "direct", pin), io.after(500))
    for settings in (
        (worker.name, model, "direct", pin),
        (worker, model.name, "direct", pin),
        (worker, model, "other", pin),
        (worker, model, "direct", "short"),
    ):
        with pytest.raises(ValueError):
            io.start(io.Launch(*settings), io.after(500))


def test_failed_pipe_setup_reaps_child(installed, model, monkeypatch):
    worker, pin = installed
    made = []
    start = subprocess.Popen

    def track(*args, **kwargs):
        child = start(*args, **kwargs)
        made.append((child, Path(kwargs["cwd"])))
        return child

    def deny(*_):
        raise OSError("PRIVATE")

    monkeypatch.setattr(subprocess, "Popen", track)
    monkeypatch.setattr(io, "Pipes", deny)
    with pytest.raises(w.TitanProcessError) as error:
        io.start(io.Launch(worker, model, "direct", pin), io.after(5000))
    assert "PRIVATE" not in str(error.value) and len(made) == 1
    child, folder = made[0]
    assert child.poll() is not None and child.stdin.closed and child.stdout.closed and not folder.exists()


def test_aborted_worker_and_prompt_cleanup(installed, model):
    worker, pin = installed
    endpoint = io.start(io.Launch(worker, model, "direct", None), io.after(5000))
    pid = endpoint.pid
    folder = endpoint.marker.parent
    try:
        assert endpoint.worker_sha256 == pin
        assert w.read_ready(endpoint.receive(io.after(5000)), "direct")
        endpoint.signal()
    finally:
        endpoint.shutdown(False)
    assert not folder.exists()
    with pytest.raises(ChildProcessError):
        os.waitpid(pid, os.WNOHANG)


def test_force_reap_when_terminate_not_enough(monkeypatch):
    child = subprocess.Popen(
        [sys.executable, "-I", "-B", "-c", "import time; time.sleep(30)"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    try:
        monkeypatch.setattr(child, "terminate", lambda: None)
        io.reap(child, False)
        assert child.returncode is not None and child.stdin.closed and child.stdout.closed
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)


@pytest.mark.parametrize("profile", ("direct", "staged"))
@pytest.mark.parametrize("kind", ("quant", "mixed"))
def test_q8_real_client(installed, tmp_path, profile, kind):
    _packed_real_client(installed, tmp_path, profile, kind, storage=8)


@pytest.mark.parametrize("profile", ("direct", "staged"))
@pytest.mark.parametrize("kind", ("quant", "mixed"))
def test_q4_real_client(installed, tmp_path, profile, kind):
    _packed_real_client(installed, tmp_path, profile, kind, storage=2)


@pytest.mark.parametrize("profile", ("direct", "staged"))
@pytest.mark.parametrize("kind", ("quant", "mixed"))
def test_q41_real_client(installed, tmp_path, profile, kind):
    _packed_real_client(installed, tmp_path, profile, kind, storage=3)


@pytest.mark.parametrize("profile", ("direct", "staged"))
@pytest.mark.parametrize("kind", ("quant", "mixed"))
def test_q5_real_client(installed, tmp_path, profile, kind):
    _packed_real_client(installed, tmp_path, profile, kind, storage=6)


@pytest.mark.parametrize("profile", ("direct", "staged"))
@pytest.mark.parametrize("kind", ("quant", "mixed"))
def test_q51_real_client(installed, tmp_path, profile, kind):
    _packed_real_client(installed, tmp_path, profile, kind, storage=7)


@pytest.mark.parametrize("profile", ("direct", "staged"))
@pytest.mark.parametrize("kind", ("quant", "mixed"))
def test_q4k_real_client(installed, tmp_path, profile, kind):
    _packed_real_client(installed, tmp_path, profile, kind, storage=12)


@pytest.mark.parametrize("profile", ("direct", "staged"))
@pytest.mark.parametrize("kind", ("quant", "mixed"))
def test_q6k_real_client(installed, tmp_path, profile, kind):
    _packed_real_client(installed, tmp_path, profile, kind, storage=14)


@pytest.mark.parametrize("profile", ("direct", "staged"))
@pytest.mark.parametrize("kind", ("quant", "mixed"))
def test_q5k_real_client(installed, tmp_path, profile, kind):
    _packed_real_client(installed, tmp_path, profile, kind, storage=13)


@pytest.mark.parametrize("profile", ("direct", "staged"))
@pytest.mark.parametrize("kind", ("quant", "mixed"))
def test_q3k_real_client(installed, tmp_path, profile, kind):
    _packed_real_client(installed, tmp_path, profile, kind, storage=11)


@pytest.mark.parametrize("profile", ("direct", "staged"))
@pytest.mark.parametrize("kind", ("quant", "mixed"))
def test_q2k_real_client(installed, tmp_path, profile, kind):
    _packed_real_client(installed, tmp_path, profile, kind, storage=10)


def _packed_real_client(installed, tmp_path, profile, kind, *, storage):
    from nexus_simple.standalone import AnswerOptions, CheckpointOptions, TitanRequestError, TitanSession

    fixture = runpy.run_path(str(Path(__file__).resolve().parents[1] / "titan_native/tests/quant/models.py"))[
        "fixture"
    ]
    worker, pin = installed
    path = tmp_path / f"Проверка {storage}.gguf"
    path.write_bytes(fixture(kind, storage=storage))
    params = {"worker": worker, "model": path, "sha256": pin, "profile": profile}
    with TitanSession(**params) as session:
        assert session.ready.protocol == "titan-session/2"
        pid = session.pid
        assert pid and os.path.samefile(f"/proc/{pid}/exe", worker)
        result = session.generate("X", max_tokens=3)
        assert result.token_ids == (260,) * 3 and result.output == "AAA"
        assert result.kv_bytes == 1280 and result.workspace_bound_bytes == (
            11472 if storage in (10, 11, 12, 13, 14) else 6096
        )
        expected = {
            8: 8874,
            2: 4698,
            3: 5220,
            6: 5742,
            7: 6264,
            10: 8704 if kind == "mixed" else 33408,
            11: 8704 if kind == "mixed" else 33408,
            12: 8704 if kind == "mixed" else 33408,
            13: 8704 if kind == "mixed" else 33408,
            14: 8704 if kind == "mixed" else 33408,
        }
        assert result.snapshot.peak_payload_bytes == expected[storage]
        with pytest.raises(TitanRequestError) as refused:
            session.generate("A" * 256, max_tokens=3)
        assert refused.value.code == "context_exceeded"
        assert session.generate("X", max_tokens=3).token_ids == result.token_ids and session.pid == pid
    assert session.pid is None
    with TitanSession(
        **params,
        chat_enabled=True,
        prefix_reuse=True,
        checkpoints=CheckpointOptions(stride=8, codec="delta"),
        answers=AnswerOptions(bytes=8 << 20),
    ) as session:
        assert session.ready.protocol == "titan-session/7" and session.ready.chat_template == "chatml"
        for state in ("stored", "hit"):
            item = session.generate("X", chat=True, system="guide", max_tokens=3)
            assert item.token_ids == (260,) * 3 and item.answer_state == state
            assert item.generator_calls == int(state != "hit")
        before = session.status()
        assert session.audit_snapshots().verified > 0 and before == session.status()
    assert session.pid is None


_BAD_MATRICES = (
    ("bad", "nonfinite_weight"),
    ("shape", "invalid_tensor"),
    ("norm", "unsupported_layout"),
    ("other", "unsupported_layout"),
)


@pytest.mark.parametrize(("kind", "reason"), _BAD_MATRICES)
def test_q8_schema_failures_are_explicit(installed, tmp_path, kind, reason):
    _packed_schema_failures_are_explicit(installed, tmp_path, kind, reason, storage=8)


@pytest.mark.parametrize(("kind", "reason"), _BAD_MATRICES)
def test_q4_schema_failures_are_explicit(installed, tmp_path, kind, reason):
    _packed_schema_failures_are_explicit(installed, tmp_path, kind, reason, storage=2)


@pytest.mark.parametrize(("kind", "reason"), _BAD_MATRICES + (("bad-offset", "nonfinite_weight"),))
def test_q41_schema_failures_are_explicit(installed, tmp_path, kind, reason):
    _packed_schema_failures_are_explicit(installed, tmp_path, kind, reason, storage=3)


@pytest.mark.parametrize(("kind", "reason"), _BAD_MATRICES + (("bad-offset", "nonfinite_weight"),))
def test_q51_schema_failures_are_explicit(installed, tmp_path, kind, reason):
    _packed_schema_failures_are_explicit(installed, tmp_path, kind, reason, storage=7)


@pytest.mark.parametrize(("kind", "reason"), _BAD_MATRICES)
def test_q5_schema_failures_are_explicit(installed, tmp_path, kind, reason):
    _packed_schema_failures_are_explicit(installed, tmp_path, kind, reason, storage=6)


@pytest.mark.parametrize("truncate", (False, True))
def test_q5_schema_upper_plane_is_not_a_half(installed, tmp_path, truncate):
    from nexus_simple.standalone import TitanProcessError, TitanSession

    fixture = runpy.run_path(str(Path(__file__).resolve().parents[1] / "titan_native/tests/quant/models.py"))[
        "fixture"
    ]
    worker, pin = installed
    # Last block of ffn_down: a valid scale, 32 high bits, then low nibbles.
    # Bytes that would encode +Inf in a Q4_1 offset are ordinary Q5_0 flags.
    data = bytearray(fixture("quant", storage=6))
    assert data[-22:-16] == b"\x00\x34\xff\xff\xff\xff"
    data[-20:-18] = b"\x00\x7c"
    path = tmp_path / "Plane.gguf"
    if truncate:
        path.write_bytes(data[:-17])  # Three high-plane bytes, not four.
        with pytest.raises(TitanProcessError) as refused, TitanSession(worker=worker, sha256=pin, model=path):
            raise AssertionError("truncated upper plane reached ready")
        assert refused.value.code == "truncated_gguf_weights"
    path.write_bytes(data)
    with TitanSession(worker=worker, sha256=pin, model=path) as session:
        answer = session.generate("X", max_tokens=1)
        assert len(answer.token_ids) == answer.generator_calls == 1
    assert session.pid is None


@pytest.mark.parametrize("truncate", (False, True))
def test_q51_schema_offset_precedes_upper_plane(installed, tmp_path, truncate):
    from nexus_simple.standalone import TitanProcessError, TitanSession

    fixture = runpy.run_path(str(Path(__file__).resolve().parents[1] / "titan_native/tests/quant/models.py"))[
        "fixture"
    ]
    worker, pin = installed
    data = bytearray(fixture("quant", storage=7))
    # The final block now has two half fields. A scale and a finite offset
    # are followed by the plane, where the same bits are ordinary flags.
    assert data[-24:-16] == b"\x00\x34\x80\xc3\x00\x00\x00\x80"
    path = tmp_path / "Offset.gguf"
    if truncate:
        path.write_bytes(data[:-17])  # Only three of four upper-plane bytes.
        reason = "truncated_gguf_weights"
    else:
        data[-22:-20] = b"\x00\x7c"
        path.write_bytes(data)
        reason = "nonfinite_weight"
    with pytest.raises(TitanProcessError) as refused, TitanSession(worker=worker, sha256=pin, model=path):
        raise AssertionError("invalid affine block reached ready")
    assert refused.value.code == reason
    data[-22:-20] = b"\x80\xc3"
    data[-20:-18] = b"\x00\x7c"
    path.write_bytes(data)
    with TitanSession(worker=worker, sha256=pin, model=path) as session:
        answer = session.generate("X", max_tokens=1)
        assert len(answer.token_ids) == answer.generator_calls == 1
    assert session.pid is None


@pytest.mark.parametrize(("kind", "reason"), _BAD_MATRICES + (("bad-offset", "nonfinite_weight"),))
def test_q4k_schema_failures_are_explicit(installed, tmp_path, kind, reason):
    _packed_schema_failures_are_explicit(installed, tmp_path, kind, reason, storage=12)


@pytest.mark.parametrize("truncate", (False, True))
def test_q4k_last_fields_are_codes_not_half(installed, tmp_path, truncate):
    from nexus_simple.standalone import TitanProcessError, TitanSession

    fixture = runpy.run_path(str(Path(__file__).resolve().parents[1] / "titan_native/tests/quant/models.py"))[
        "fixture"
    ]
    data = bytearray(fixture("quant", storage=12))
    assert data[-144:-128] == b"\x00\x34\x00\x34" + bytes([1] * 8 + [17] * 4)
    path = tmp_path / "Superblock.gguf"
    worker, pin = installed
    if truncate:
        path.write_bytes(data[:-129])  # only eleven complete bytes of scales
        reason = "truncated_gguf_weights"
    else:
        data[-142:-140] = b"\x00\x7c"
        path.write_bytes(data)
        reason = "nonfinite_weight"
    with pytest.raises(TitanProcessError) as refused, TitanSession(worker=worker, sha256=pin, model=path):
        raise AssertionError("invalid superblock reached ready")
    assert refused.value.code == reason
    data[-142:-140] = b"\x00\x34"
    data[-140:-138] = b"\x00\x7c"
    path.write_bytes(data)
    with TitanSession(worker=worker, sha256=pin, model=path) as client:
        assert client.generate("X", max_tokens=1).generator_calls == 1
    assert client.pid is None


@pytest.mark.parametrize(("kind", "reason"), _BAD_MATRICES)
def test_q6k_schema_failures_are_explicit(installed, tmp_path, kind, reason):
    _packed_schema_failures_are_explicit(installed, tmp_path, kind, reason, storage=14)


@pytest.mark.parametrize("truncate", (False, True))
def test_q6k_scale_is_the_last_half(installed, tmp_path, truncate):
    from nexus_simple.standalone import TitanProcessError, TitanSession

    fixture = runpy.run_path(str(Path(__file__).resolve().parents[1] / "titan_native/tests/quant/models.py"))[
        "fixture"
    ]
    data = bytearray(fixture("quant", storage=14))
    assert data[-18:] == bytes([1, 255] * 8) + b"\x00\x34"
    path = tmp_path / "Signed scales.gguf"
    worker, pin = installed
    if truncate:
        path.write_bytes(data[:-1])
        reason = "truncated_gguf_weights"
    else:
        data[-2:] = b"\x00\x7c"
        path.write_bytes(data)
        reason = "nonfinite_weight"
    with pytest.raises(TitanProcessError) as refused, TitanSession(worker=worker, sha256=pin, model=path):
        raise AssertionError("invalid trailing scale reached ready")
    assert refused.value.code == reason
    data[-2:] = b"\x00\x34"
    for at in (-210, -82, -18):
        data[at : at + 2] = b"\x00\x7c"  # low plane, high plane, two signed scales
    path.write_bytes(data)
    with TitanSession(worker=worker, sha256=pin, model=path) as client:
        assert client.generate("X", max_tokens=1).generator_calls == 1
    assert client.pid is None


def _packed_schema_failures_are_explicit(installed, tmp_path, kind, reason, *, storage):
    from nexus_simple.standalone import TitanProcessError, TitanSession

    fixture = runpy.run_path(str(Path(__file__).resolve().parents[1] / "titan_native/tests/quant/models.py"))[
        "fixture"
    ]
    worker, pin = installed
    path = tmp_path / "Rejected.gguf"
    path.write_bytes(fixture(kind, storage=storage))
    with pytest.raises(TitanProcessError) as refused, TitanSession(worker=worker, sha256=pin, model=path):
        raise AssertionError("unsupported image reached ready")
    assert refused.value.code == reason


@pytest.mark.parametrize(("kind", "reason"), _BAD_MATRICES + (("bad-offset", "nonfinite_weight"),))
def test_q5k_schema_failures_are_explicit(installed, tmp_path, kind, reason):
    _packed_schema_failures_are_explicit(installed, tmp_path, kind, reason, storage=13)


@pytest.mark.parametrize("truncate", (False, True))
def test_q5k_high_plane_is_data(installed, tmp_path, truncate):
    from nexus_simple.standalone import TitanProcessError, TitanSession

    fixture = runpy.run_path(str(Path(__file__).resolve().parents[1] / "titan_native/tests/quant/models.py"))[
        "fixture"
    ]
    data = bytearray(fixture("quant", storage=13))
    assert data[-176:-172] == b"\x00\x34\x40\x44"  # d=0.25, dm=4.25
    assert data[-160:-128] == bytes([255] * 32)
    path = tmp_path / "High plane.gguf"
    worker, pin = installed
    if truncate:
        path.write_bytes(data[:-129])  # all but the last byte of the high plane
        reason = "truncated_gguf_weights"
    else:
        data[-174:-172] = b"\x00\x7c"  # +Inf in dm
        path.write_bytes(data)
        reason = "nonfinite_weight"
    with pytest.raises(TitanProcessError) as refused, TitanSession(worker=worker, sha256=pin, model=path):
        raise AssertionError("invalid Q5_K superblock reached ready")
    assert refused.value.code == reason
    data[-174:-172] = b"\x40\x44"
    data[-160:-158] = b"\x00\x7c"  # not a half in the high plane
    path.write_bytes(data)
    with TitanSession(worker=worker, sha256=pin, model=path) as client:
        assert client.generate("X", max_tokens=1).generator_calls == 1
    assert client.pid is None

    data[-140:-138] = b"\x00\x7c"
    path.write_bytes(data)
    with TitanSession(worker=worker, sha256=pin, model=path) as client:
        assert client.generate("X", max_tokens=1).generator_calls == 1
    assert client.pid is None


@pytest.mark.parametrize(("kind", "reason"), _BAD_MATRICES)
def test_q3k_schema_failures_are_explicit(installed, tmp_path, kind, reason):
    _packed_schema_failures_are_explicit(installed, tmp_path, kind, reason, storage=11)


@pytest.mark.parametrize("truncate", (False, True))
def test_q3k_scale_is_the_last_half(installed, tmp_path, truncate):
    from nexus_simple.standalone import TitanProcessError, TitanSession

    fixture = runpy.run_path(str(Path(__file__).resolve().parents[1] / "titan_native/tests/quant/models.py"))[
        "fixture"
    ]
    data = bytearray(fixture("quant", storage=11))
    assert data[-14:] == bytes([0x11, 0xFF] * 4 + [0xAA, 0x55] * 2) + b"\x00\x34"
    path = tmp_path / "Signed scales.gguf"
    worker, pin = installed
    if truncate:
        path.write_bytes(data[:-1])
        reason = "truncated_gguf_weights"
    else:
        data[-2:] = b"\x00\x7c"
        path.write_bytes(data)
        reason = "nonfinite_weight"
    with pytest.raises(TitanProcessError) as refused, TitanSession(worker=worker, sha256=pin, model=path):
        raise AssertionError("invalid trailing scale reached ready")
    assert refused.value.code == reason


@pytest.mark.parametrize(("kind", "reason"), _BAD_MATRICES + (("bad-offset", "nonfinite_weight"),))
def test_q2k_schema_failures_are_explicit(installed, tmp_path, kind, reason):
    _packed_schema_failures_are_explicit(installed, tmp_path, kind, reason, storage=10)


@pytest.mark.parametrize("at", (-4, -2))
@pytest.mark.parametrize("truncate", (False, True))
def test_q2k_two_trailing_halves(installed, tmp_path, at, truncate):
    from nexus_simple.standalone import TitanProcessError, TitanSession

    fixture = runpy.run_path(str(Path(__file__).resolve().parents[1] / "titan_native/tests/quant/models.py"))[
        "fixture"
    ]
    data = bytearray(fixture("quant", storage=10))
    assert data[-84:-68] == bytes([0x11] * 16) and data[-4:] == b"\x00\x34" * 2
    path = tmp_path / "Affine pair.gguf"
    worker, pin = installed
    if truncate:
        path.write_bytes(data[: at + 1])
        reason = "truncated_gguf_weights"
    else:
        data[at + 1] = 0x7C
        path.write_bytes(data)
        reason = "nonfinite_weight"
    with pytest.raises(TitanProcessError) as refused, TitanSession(worker=worker, sha256=pin, model=path):
        raise AssertionError("invalid trailing constants reached ready")
    assert refused.value.code == reason
    data[at + 1] = 0x34
    # Arbitrary bit patterns in local fields and symbols are not binary16.
    data[-84:-82] = data[-68:-66] = b"\x00\x7c"
    path.write_bytes(data)
    with TitanSession(worker=worker, sha256=pin, model=path) as client:
        assert client.generate("X", max_tokens=1).generator_calls == 1
    assert client.pid is None


@pytest.mark.parametrize("scope", ["behavior", "rejection", "isolation"])
def test_qwen2_installed_tokenizer_only(installed, scope):
    script = Path(__file__).resolve().parents[1] / "titan_native/tests/qwen2/process.py"
    test = subprocess.run(
        [sys.executable, "-I", "-B", str(script), str(installed[0]), scope],
        timeout=90,
        capture_output=True,
        check=True,
    )
    assert not test.stderr and test.stdout == f"S22 {scope} PASS\n".encode()


@pytest.mark.parametrize("scope", ["plan", "scan", "rejection", "isolation"])
def test_qwen2_installed_layout_only(installed, scope):
    script = Path(__file__).resolve().parents[1] / "titan_native/tests/dense/process.py"
    test = subprocess.run(
        [sys.executable, "-I", "-B", str(script), str(installed[0]), scope],
        timeout=90,
        capture_output=True,
        check=True,
    )
    assert not test.stderr and test.stdout == f"S23 {scope} PASS\n".encode()


@pytest.mark.parametrize("scope", ["id", "raw", "reject", "isolate"])
def test_qwen2_installed_raw_ids(installed, scope):
    script = Path(__file__).resolve().parents[1] / "titan_native/tests/qcpu/process.py"
    test = subprocess.run(
        [sys.executable, "-I", "-B", str(script), str(installed[0]), scope],
        timeout=90,
        capture_output=True,
        check=True,
    )
    assert not test.stderr and test.stdout == f"S24 {scope} PASS\n".encode()
