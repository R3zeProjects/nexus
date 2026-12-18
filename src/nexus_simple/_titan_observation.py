"""N07e. Единицы показаний и агрегаты; функции не обращаются к ОС."""

from __future__ import annotations

import csv
import math
import statistics
from dataclasses import dataclass
from pathlib import Path

MIB = 1 << 20
MAX_BYTES = (1 << 64) - 1


def counter(value):
    if type(value) is not int or not 0 <= value <= MAX_BYTES:
        raise ValueError("invalid unsigned counter")
    return value


def seconds(value):
    if type(value) not in (int, float) or not 0 <= value <= MAX_BYTES or not math.isfinite(value):
        raise ValueError("invalid nonnegative duration")
    return value


def _text_count(value):
    if not value.isascii() or not value.isdecimal() or len(value) > 20:
        raise ValueError("invalid unsigned digits")
    return counter(int(value))


def _optional(value, low, high):
    return value if type(value) is int and low <= value <= high else None


def _optional_int(value):
    digits = value.removeprefix("-")
    if len(digits) <= 10 and digits.isascii() and digits.isdecimal():
        return int(value)
    return None


def device_frame(row):
    """Без выбора среди нескольких GPU. Не подменять отсутствие опций нулями."""
    if type(row) is not dict or not isinstance(row.get("name"), str) or not row["name"].strip():
        raise ValueError("missing device")
    total = counter(row.get("total_mib"))
    used, free = counter(row.get("used_mib")), counter(row.get("free_mib"))
    if not 0 < total <= MAX_BYTES // MIB or used > total or free > total:
        raise ValueError("invalid device memory")
    return {
        "name": row["name"],
        "total_mib": total,
        "used_mib": used,
        "free_mib": free,
        "busy_percent": _optional(row.get("busy_percent"), 0, 100),
        "celsius": _optional(row.get("celsius"), -273, 2147483647),
    }


def parse_device(raw):
    if not isinstance(raw, str):
        return None
    lines = raw.strip().splitlines()
    if len(lines) != 1:
        return None
    try:
        index, name, total, used, free, busy, temp = next(
            csv.reader(lines, skipinitialspace=True, strict=True)
        )
        if index != "0":
            return None
        return device_frame(
            {
                "name": name,
                "total_mib": _text_count(total),
                "used_mib": _text_count(used),
                "free_mib": _text_count(free),
                "busy_percent": _optional_int(busy),
                "celsius": _optional_int(temp),
            }
        )
    except (StopIteration, ValueError, csv.Error):
        return None


def linux_status(raw):
    out = {}
    for line in raw.splitlines():
        key, _, words = line.partition(":")
        if key in {"RssAnon", "RssFile", "RssShmem", "VmHWM"}:
            size, unit = words.split()
            if key + "_bytes" in out or unit != "kB":
                raise ValueError("unexpected proc status")
            out[key + "_bytes"] = counter(_text_count(size) * 1024)
    return out


def linux_maps(rows, model):
    filename = str(Path(model).resolve())
    shared = weights = 0
    for row in rows:
        if row.path == filename:
            weights = counter(weights + counter(row.rss))
        shared = counter(shared + counter(row.shared_clean) + counter(row.shared_dirty))
    return {"gguf_resident_bytes": weights, "shared_resident_bytes": shared}


@dataclass(frozen=True)
class Host:
    rss: int
    threads: int
    available: int
    cpu: float
    peak: int | None = None
    private: int | None = None
    read: int | None = None


def _maybe(value):
    try:
        return counter(value)
    except ValueError:
        return None


class Totals:
    """Число полей фиксировано независимо от продолжительности измерения."""

    def __init__(self):
        self.data = {
            "host_samples": 0,
            "device_samples": 0,
            "process_gpu_samples": 0,
            "host_errors": 0,
            "gpu_errors": 0,
        }
        self.maxima, self.minima = {}, {}
        self.last = None

    def _high(self, key, value):
        if value is not None:
            self.maxima[key] = max(value, self.maxima.get(key, value))

    def _low(self, key, value):
        self.minima[key] = min(value, self.minima.get(key, value))

    def host(self, row, now):
        if not isinstance(row, Host):
            raise ValueError("host frame required")  # noqa: TRY004 - uniform rejection of invalid input frames
        rss, available = counter(row.rss), counter(row.available)
        count = counter(row.threads)
        cpu, time = seconds(row.cpu), seconds(now)
        if self.last and time < self.last[0]:
            raise ValueError("clock went backwards")
        if self.last and (dt := time - self.last[0]) > 0.02:
            self._high("cpu_cores", max(0, (cpu - self.last[1]) / dt))
        self._high("working_bytes", rss)
        self._high("working_bytes", _maybe(row.peak))
        self._high("private_commit_bytes", _maybe(row.private))
        self._high("disk_read_bytes", _maybe(row.read))
        self._high("cpu_seconds", cpu)
        self._high("threads", count)
        self._low("available_ram_bytes", available)
        self.last = time, cpu
        self.data["host_samples"] += 1

    def device(self, sample, first):
        row = device_frame(sample)
        if (row["name"], row["total_mib"]) != (first["name"], first["total_mib"]):
            raise ValueError("identity changed")
        self._high("device_used_mib", row["used_mib"])
        self._low("device_free_mib", row["free_mib"])
        self._high("device_busy_percent", row["busy_percent"])
        self._high("device_celsius", row["celsius"])
        self.data["device_samples"] += 1

    def process(self, row):
        if row is None:
            return
        if not isinstance(row, dict):
            raise ValueError("bad process measurement")  # noqa: TRY004 - same invalid-frame contract
        dedicated, shared = counter(row.get("dedicated_bytes")), counter(row.get("shared_bytes"))
        self._high("process_dedicated_bytes", dedicated)
        self._high("process_shared_gpu_bytes", shared)
        self.data["process_gpu_samples"] += 1

    def report(self, idle, duration):
        baseline = statistics.median(x["used_mib"] for x in idle) if idle else None
        high = self.maxima.get("device_used_mib")
        cpu = self.maxima.get("cpu_seconds")
        return {
            **self.data,
            "idle": [dict(row) for row in idle],
            "max": dict(self.maxima),
            "min": dict(self.minima),
            "device_idle_mib": baseline,
            "device_delta_mib": None if baseline is None or high is None else high - baseline,
            "elapsed_s": duration,
            "mean_cpu_cores": cpu / duration if duration and cpu is not None else None,
        }
