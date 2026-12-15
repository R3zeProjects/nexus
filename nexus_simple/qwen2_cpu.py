"""One-shot literal Qwen2 CPU protocol. Not the resident TitanSession or a chat template."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import _standalone_wire as wire

__all__ = ["Qwen2Generation"]

_MAX_OUTPUT = 1 << 20
# Worst case: one JSON \u0000 per byte plus 256 token IDs and bounded counters.
_MAX_FRAME = 6 * _MAX_OUTPUT + 8192
_HEADER = {
    "event": "result",
    "protocol": "titan-qwen2-text/1",
    "profile": "qwen2-dense-cpu/1",
    "backend": "cpu",
}
_COUNTS = {
    "prefill",
    "decode",
    "kv_rows",
    "history",
    "outputs",
    "kv_bytes",
    "scratch_bytes",
    "work_bytes",
    "window_bytes",
    "peak_payload_bytes",
    "live_payload_bytes",
}


@dataclass(frozen=True, slots=True)
class Qwen2Generation:
    """Immutable CPU result. prefill and decode count positions, not milliseconds."""

    output: str | bytes = field(repr=False)
    token_ids: tuple[int, ...] = field(repr=False)
    finish_reason: str
    worker_sha256: str
    prefill: int
    decode: int
    kv_rows: int
    history: int
    kv_bytes: int
    scratch_bytes: int
    work_bytes: int
    window_bytes: int
    peak_payload_bytes: int


def _rendered(value: object, output: str) -> str | bytes:
    if type(value) is str:
        if output == "bytes":
            if len(value) <= 2 * _MAX_OUTPUT and len(value) % 2 == 0 and re.fullmatch("[0-9a-f]*", value):
                return bytes.fromhex(value)
        else:
            try:
                if len(value.encode("utf-8")) <= _MAX_OUTPUT:
                    return value
            except UnicodeEncodeError:
                pass
    raise wire.TitanProtocolError("invalid_output")


def _result(
    line: bytes, code: int, signature: str, *, steps: int, stop: str, output: str, window: int, work: int
) -> Qwen2Generation:
    row = wire._read(line, limit=_MAX_FRAME)
    if code != 0:
        if code == 2 and row == {"event": "fatal", "reason": "invalid_arguments"}:
            raise wire.TitanProcessError("unsupported_qwen2_text")
        if set(row) == {"event", "reason"} and row["event"] == "error":
            reason = wire._reason(row)
            if code == 6 and reason != "internal_error":
                raise wire.TitanRequestError(reason)
            if code == 5 and reason == "internal_error":
                raise wire.TitanProcessError(reason)
        raise wire.TitanProcessError("worker_exit")

    key = "text" if output == "text" else "bytes_hex"
    expected = _HEADER.keys() | _COUNTS | {"generation", "finish_reason", "ids", key}
    if set(row) != expected or any(row[k] != v for k, v in _HEADER.items()) or row["generation"] is not True:
        raise wire.TitanProtocolError("invalid_frame")
    if not all(wire.bounded(row[k], wire.MAX_ID, 0) for k in _COUNTS):
        raise wire.TitanProtocolError("invalid_counters")

    ids, finish, n = row["ids"], row["finish_reason"], row["outputs"]
    if not (
        type(ids) is list
        and 1 <= len(ids) == n <= steps
        and all(wire.bounded(i, 262143, 0) for i in ids)
        and ((finish == "length" and n == steps) or (finish == stop == "eos"))
    ):
        raise wire.TitanProtocolError("invalid_prediction")
    prefill, decode = row["prefill"], row["decode"]
    positions, reserved = prefill + decode, prefill + steps - 1
    if not (prefill and reserved <= 32768 and decode == n - 1):
        raise wire.TitanProtocolError("invalid_positions")
    layers, remainder = divmod(row["kv_rows"], positions)
    if remainder or not 1 <= layers <= 128:
        raise wire.TitanProtocolError("invalid_kv_rows")
    pairs = row["kv_rows"] * (positions - 1) // 2
    history = row["history"]
    if not (pairs <= history <= 256 * pairs) or (pairs and history % pairs):
        raise wire.TitanProtocolError("invalid_history")
    width, tail = divmod(row["kv_bytes"], 8 * layers * reserved)
    if not (
        tail == 0
        and 1 <= width <= 8192
        and row["scratch_bytes"]
        and row["work_bytes"] == row["kv_bytes"] + row["scratch_bytes"] <= work
        and row["window_bytes"] == window
        and 0 < row["peak_payload_bytes"] <= window
        and row["live_payload_bytes"] == 0
    ):
        raise wire.TitanProtocolError("invalid_budget")
    return Qwen2Generation(
        _rendered(row[key], output),
        tuple(ids),
        finish,
        signature,
        prefill,
        decode,
        row["kv_rows"],
        history,
        row["kv_bytes"],
        row["scratch_bytes"],
        row["work_bytes"],
        window,
        row["peak_payload_bytes"],
    )
