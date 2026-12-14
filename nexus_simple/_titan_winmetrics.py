"""v0.7.4 native_metrics.py: COMPAT Windows providers, not tested on real Windows."""

import bisect
import ctypes
import os
from pathlib import Path

from ._titan_observation import MIB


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
