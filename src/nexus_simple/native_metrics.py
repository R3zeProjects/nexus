"""Child-process observations, never a sum of overlapping memory categories."""

from __future__ import annotations

import bisect
import csv
import ctypes
import os
import shutil
import statistics
import subprocess
import threading
import time
from pathlib import Path

import psutil

MIB = 1 << 20


def _integer(value):
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def nvidia():
    """Device 0 only. Reject an ambiguous multi-GPU system instead of comparing different adapters."""
    binary = shutil.which("nvidia-smi")
    if not binary:
        return None
    try:
        query = (
            subprocess.check_output(
                [
                    binary,
                    "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=4,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
            )
            .strip()
            .splitlines()
        )
        if len(query) != 1:
            return None
        row = next(csv.reader(query, skipinitialspace=True))
        if len(row) != 7 or row[0] != "0":
            return None
        return {
            "name": row[1],
            "total_mib": int(row[2]),
            "used_mib": int(row[3]),
            "free_mib": int(row[4]),
            "busy_percent": _integer(row[5]),
            "celsius": _integer(row[6]),
        }
    except (OSError, ValueError, csv.Error, subprocess.SubprocessError):
        return None


def process_gpu(pid):
    """WDDM per-PID GPU Process Memory counters. Unavailable is unknown, never zero."""
    if os.name != "nt":
        return None
    from ctypes import wintypes as w

    class Value(ctypes.Structure):
        _fields_ = [("status", w.DWORD), ("value", ctypes.c_longlong)]

    class Item(ctypes.Structure):
        _fields_ = [("name", w.LPWSTR), ("value", Value)]

    lib = ctypes.WinDLL("pdh")
    q = w.HANDLE()
    if lib.PdhOpenQueryW(None, 0, ctypes.byref(q)):
        return None
    try:
        counters = {}
        for label in ("Dedicated Usage", "Shared Usage"):
            c = w.HANDLE()
            path = "\\GPU Process Memory(*)\\" + label
            if lib.PdhAddEnglishCounterW(q, ctypes.c_wchar_p(path), 0, ctypes.byref(c)):
                return None
            counters[label] = c
        if lib.PdhCollectQueryData(q):
            return None
        output = {}
        for label, c in counters.items():
            size, count = w.DWORD(), w.DWORD()
            lib.PdhGetFormattedCounterArrayW(c, 0x400, ctypes.byref(size), ctypes.byref(count), None)
            if not 0 < size.value < 8 * MIB:
                return None
            raw = ctypes.create_string_buffer(size.value)
            if lib.PdhGetFormattedCounterArrayW(c, 0x400, ctypes.byref(size), ctypes.byref(count), raw):
                return None
            ptr = ctypes.cast(raw, ctypes.POINTER(Item))
            values = [
                ptr[i].value.value
                for i in range(count.value)
                if ptr[i].name and ptr[i].name.startswith(f"pid_{pid}_") and ptr[i].value.status in (0, 1)
            ]
            if not values:
                return None
            output[label.split()[0].lower() + "_bytes"] = sum(values)
        return output
    finally:
        lib.PdhCloseQuery(q)


def _windows_working_set(process, model):
    """Count resident, not mapped virtual pages. Snapshot only; never in a generation timer."""
    from ctypes import wintypes as w

    if ctypes.sizeof(ctypes.c_void_p) != 8:
        raise OSError("requires x64 Windows")

    class Region(ctypes.Structure):
        _fields_ = [
            ("base", ctypes.c_void_p),
            ("allocation", ctypes.c_void_p),
            ("protect0", w.DWORD),
            ("partition", w.WORD),
            ("size", ctypes.c_size_t),
            ("state", w.DWORD),
            ("protect", w.DWORD),
            ("kind", w.DWORD),
        ]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    lib = ctypes.WinDLL("psapi", use_last_error=True)
    k.OpenProcess.restype = w.HANDLE
    k.VirtualQueryEx.restype = ctypes.c_size_t
    handle = w.HANDLE(k.OpenProcess(0x0400 | 0x0010, False, process.pid))
    if not handle.value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        regions = []
        address = 0
        filename = ctypes.create_unicode_buffer(32768)
        while True:
            m = Region()
            if not k.VirtualQueryEx(handle, ctypes.c_void_p(address), ctypes.byref(m), ctypes.sizeof(m)):
                break
            start = m.base or 0
            end = start + m.size
            if end <= address:
                raise OSError("incomplete virtual memory map")
            if (
                m.kind == 0x40000
                and m.state == 0x1000
                and lib.GetMappedFileNameW(handle, ctypes.c_void_p(start), filename, len(filename))
                and Path(filename.value).name.casefold() == model.name.casefold()
            ):
                regions.append((start, end))
            address = end
        # Native PSAPI_WORKING_SET_BLOCK uses 12 low flag bits on Windows x64.
        capacity = max(16384, int(process.memory_info().rss / 4096 * 1.3) + 4096)
        for _ in range(3):
            if capacity > 32 * 1024 * 1024:
                raise OSError("resident-page snapshot too large")
            data = (ctypes.c_size_t * (capacity + 1))()
            if lib.QueryWorkingSet(handle, ctypes.byref(data), ctypes.sizeof(data)):
                break
            if ctypes.get_last_error() != 24:
                raise ctypes.WinError(ctypes.get_last_error())
            capacity *= 2
        else:
            raise OSError("unstable working set")
        starts = [a for a, _ in regions]
        shared = gguf = 0
        for i in range(1, data[0] + 1):
            block = data[i]
            page = (block >> 12) << 12
            if ((block >> 5) & 7) > 1:
                shared += 1
            j = bisect.bisect_right(starts, page) - 1
            if j >= 0 and page < regions[j][1]:
                gguf += 1
        return {
            "working_set_snapshot_bytes": data[0] * 4096,
            "shared_resident_bytes": shared * 4096,
            "gguf_resident_bytes": gguf * 4096 if regions else None,
            "gguf_match": "mapped basename, x64, 4KiB pages",
        }
    finally:
        k.CloseHandle(handle)


def detail(p, model):
    """Linux RssFile includes shared libraries. A GGUF's resident pages are a subset, not extra RAM."""
    info = p.memory_info()
    out = {"working_bytes": info.rss, "private_commit_bytes": getattr(info, "private", None)}
    try:
        out["unique_resident_bytes"] = p.memory_full_info().uss
    except (psutil.Error, OSError, AttributeError):
        out["unique_resident_bytes"] = None
    try:
        if os.name == "nt":
            out.update(_windows_working_set(p, model))
        elif Path(f"/proc/{p.pid}/status").is_file():
            for line in Path(f"/proc/{p.pid}/status").read_text().splitlines():
                key = line.partition(":")[0]
                if key in {"RssAnon", "RssFile", "RssShmem", "VmHWM"}:
                    out[key + "_bytes"] = int(line.split()[1]) * 1024
            rows = p.memory_maps(grouped=True)
            out["gguf_resident_bytes"] = sum(x.rss for x in rows if x.path == str(model.resolve()))
            out["shared_resident_bytes"] = sum(x.shared_clean + x.shared_dirty for x in rows)
    except (OSError, psutil.Error, AttributeError, ValueError) as err:
        out["detail_error"] = type(err).__name__
    return out


class Meter:
    """Bounded aggregates. Sampling starts at process launch and ends before process teardown."""

    def __init__(self, measure_gpu):
        self.with_gpu = measure_gpu
        self.idle = []
        if measure_gpu:
            for _ in range(3):
                g = nvidia()
                if not g:
                    raise RuntimeError("single_nvidia_gpu_telemetry_required")
                self.idle.append(g)
        self.process = None
        self.stop_event = threading.Event()
        self.thread = None
        self.data = {
            "host_samples": 0,
            "device_samples": 0,
            "process_gpu_samples": 0,
            "host_errors": 0,
            "gpu_errors": 0,
        }
        self.start_time = None
        self.maxima = {}
        self.minima = {}
        self.timings = {}

    def _max(self, key, value):
        if value is not None:
            self.maxima[key] = max(value, self.maxima.get(key, value))

    def _min(self, key, value):
        if value is not None:
            self.minima[key] = min(value, self.minima.get(key, value))

    def sample(self, with_gpu=False):
        try:
            p = self.process
            with p.oneshot():
                m = p.memory_info()
                self._max("working_bytes", m.rss)
                self._max("working_bytes", getattr(m, "peak_wset", None))
                self._max("private_commit_bytes", getattr(m, "private", None))
                self._max("threads", p.num_threads())
                self._min("available_ram_bytes", psutil.virtual_memory().available)
                cpu = p.cpu_times()
                t = time.perf_counter()
                self._max("cpu_seconds", cpu.user + cpu.system)
                if self.timings:
                    dt = t - self.timings["t"]
                    if dt > 0.02:
                        self._max("cpu_cores", max(0, (cpu.user + cpu.system - self.timings["cpu"]) / dt))
                self.timings = {"t": t, "cpu": cpu.user + cpu.system}
                self.data["host_samples"] += 1
                try:
                    self._max("disk_read_bytes", p.io_counters().read_bytes)
                except (psutil.Error, AttributeError, OSError):
                    pass
        except (psutil.Error, OSError):
            self.data["host_errors"] += 1
        if with_gpu:
            g = nvidia()
            if not g:
                self.data["gpu_errors"] += 1
                return
            self.data["device_samples"] += 1
            self._max("device_used_mib", g["used_mib"])
            self._min("device_free_mib", g["free_mib"])
            self._max("device_busy_percent", g["busy_percent"])
            self._max("device_celsius", g["celsius"])
            try:
                proc = process_gpu(p.pid)
                if proc:
                    self.data["process_gpu_samples"] += 1
                    self._max("process_dedicated_bytes", proc["dedicated_bytes"])
                    self._max("process_shared_gpu_bytes", proc["shared_bytes"])
            except (OSError, AttributeError, ValueError):
                self.data["gpu_errors"] += 1

    def _watch(self):
        next_device = 0
        while not self.stop_event.is_set():
            now = time.perf_counter()
            due = bool(self.with_gpu and now >= next_device)
            if due:
                next_device = now + 0.5
            self.sample(due)
            self.stop_event.wait(0.10)

    def start(self, pid):
        try:
            self.process = psutil.Process(pid)
        except psutil.NoSuchProcess:
            # Preserve a fast startup failure (e.g. admission rejection) from stdout.
            self.data["host_errors"] += 1
            return
        self.start_time = time.perf_counter()
        self.thread = threading.Thread(target=self._watch, name="nexus-meter", daemon=True)
        self.thread.start()

    def finish(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join()
        if self.process and self.process.is_running():
            self.sample(self.with_gpu)
        idle = statistics.median(x["used_mib"] for x in self.idle) if self.idle else None
        peak = self.maxima.get("device_used_mib")
        duration = time.perf_counter() - self.start_time if self.start_time else 0
        return {
            **self.data,
            "idle": self.idle,
            "max": self.maxima,
            "min": self.minima,
            "device_idle_mib": idle,
            "device_delta_mib": None if peak is None or idle is None else peak - idle,
            "elapsed_s": duration,
            "mean_cpu_cores": self.maxima.get("cpu_seconds", 0) / duration if duration else None,
        }
