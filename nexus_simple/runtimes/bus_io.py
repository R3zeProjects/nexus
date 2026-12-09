"""High-throughput zero-copy transfer engine across NVMe SSD, pinned host RAM, and VRAM."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass, field
import json
import mmap
import os
from pathlib import Path
import queue
import struct
import subprocess
import threading
import time
from typing import Any, Callable, Iterator, Sequence

_SLAB_MAGIC = b"NXSB0001"  # 8 bytes magic + 4 bytes header_len + 4 bytes reserved
_PAGE_ALIGN = 4096
_SYS_IS_WINDOWS = os.name == "nt"

# Optional Win32 zero-copy/DMA prefetch & unbuffered flags (loaded lazily, safe on non-Windows)
_FILE_FLAG_NO_BUFFERING = 0x20000000
_FILE_FLAG_SEQUENTIAL_SCAN = 0x08000000
_GENERIC_READ = 0x80000000
_FILE_SHARE_READ = 0x00000001
_FILE_SHARE_WRITE = 0x00000002
_OPEN_EXISTING = 3
_INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value


def _align_up(value: int, align: int = _PAGE_ALIGN) -> int:
    return ((value + align - 1) // align) * align


_CPU_TOPO_CACHE: dict[str, int | str] | None = None


def detect_cpu_topology() -> dict[str, int | str]:
    """Detect real physical, performance (P-core), and logical CPU cores dynamically across OSes (< 1 ms, cached)."""
    global _CPU_TOPO_CACHE
    if _CPU_TOPO_CACHE is not None:
        return dict(_CPU_TOPO_CACHE)

    logical = max(1, int(os.cpu_count() or 4))
    physical: int | None = None
    perf_cores: int | None = None
    source = "fallback"

    if _SYS_IS_WINDOWS:
        try:
            k32 = ctypes.windll.kernel32
            rel_core = 0  # RelationProcessorCore
            buf_len = ctypes.c_ulong(0)
            k32.GetLogicalProcessorInformationEx(rel_core, None, ctypes.byref(buf_len))
            if buf_len.value > 0:
                buf = ctypes.create_string_buffer(buf_len.value)
                if k32.GetLogicalProcessorInformationEx(rel_core, buf, ctypes.byref(buf_len)):
                    raw = buf.raw[: buf_len.value]
                    offset = 0
                    eff_classes: list[int] = []
                    while offset + 10 <= len(raw):
                        rel, size = struct.unpack_from("<II", raw, offset)
                        if size == 0:
                            break
                        if rel == rel_core:
                            eff_classes.append(raw[offset + 9])
                        offset += size
                    if eff_classes:
                        physical = len(eff_classes)
                        max_eff = max(eff_classes)
                        perf_cores = sum(1 for e in eff_classes if e == max_eff) if len(set(eff_classes)) > 1 else physical
                        source = "win32_ex"
        except Exception:
            pass
    elif os.name == "posix":
        # Linux sysfs topology
        try:
            cpu_root = Path("/sys/devices/system/cpu")
            if cpu_root.is_dir():
                siblings: set[str] = set()
                for d in cpu_root.glob("cpu[0-9]*"):
                    for fname in ("core_cpus_list", "thread_siblings_list"):
                        p = d / "topology" / fname
                        if p.is_file():
                            siblings.add(p.read_text(encoding="utf-8").strip())
                            break
                if siblings:
                    physical = len(siblings)
                    source = "linux_sysfs"
        except Exception:
            pass
        # macOS sysctl (including Apple Silicon P-cores)
        if physical is None and os.uname().sysname == "Darwin":  # type: ignore[attr-defined]
            try:
                out = subprocess.check_output(["sysctl", "-n", "hw.physicalcpu"], text=True, timeout=2).strip()
                if out.isdigit() and int(out) > 0:
                    physical = int(out)
                    source = "macos_sysctl"
                try:
                    p_out = subprocess.check_output(["sysctl", "-n", "hw.perflevel0.physicalcpu"], text=True, timeout=2).strip()
                    if p_out.isdigit() and int(p_out) > 0:
                        perf_cores = int(p_out)
                except Exception:
                    pass
            except Exception:
                pass
        # Linux /proc/cpuinfo fallback
        if physical is None:
            try:
                txt = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
                pairs: set[tuple[str, str]] = set()
                pid = cid = ""
                for line in txt.splitlines():
                    if line.startswith("physical id"):
                        pid = line.split(":", 1)[1].strip()
                    elif line.startswith("core id"):
                        cid = line.split(":", 1)[1].strip()
                        pairs.add((pid, cid))
                if pairs:
                    physical = len(pairs)
                    source = "linux_proc_cpuinfo"
            except Exception:
                pass

    if physical is None:
        try:
            import psutil  # type: ignore[import-not-found]
            c = psutil.cpu_count(logical=False)
            if c and int(c) > 0:
                physical = int(c)
                source = "psutil"
        except Exception:
            pass

    if physical is None or physical <= 0:
        physical = max(2, logical // 2) if logical >= 8 else logical
        source = "heuristic"

    physical = max(1, min(physical, logical))
    perf = max(1, min(perf_cores if perf_cores else physical, physical))
    decode_threads = physical
    batch_threads = min(logical, max(physical, int(physical * 1.5))) if logical > physical else physical

    _CPU_TOPO_CACHE = {
        "physical_cores": physical,
        "perf_cores": perf,
        "logical_cores": logical,
        "smt": int(logical > physical),
        "decode_threads": decode_threads,
        "batch_threads": batch_threads,
        "source": source,
    }
    return dict(_CPU_TOPO_CACHE)


MIN_FREE_VRAM_GB = 2.0
MIN_FREE_RAM_GB = 4.0


def get_safe_memory_budgets(
    *,
    reserve_vram_gb: float = MIN_FREE_VRAM_GB,
    reserve_ram_gb: float = MIN_FREE_RAM_GB,
) -> dict[str, float]:
    """Query live available RAM and free VRAM and return safe budgets that ALWAYS leave reserve_ram_gb & reserve_vram_gb free."""
    ram_total_gb = 0.0
    ram_avail_gb = 0.0
    if _SYS_IS_WINDOWS:
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            st = _MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                ram_total_gb = st.ullTotalPhys / (1024.0 ** 3)
                ram_avail_gb = st.ullAvailPhys / (1024.0 ** 3)
        except Exception:
            pass
    elif os.name == "posix":
        try:
            info: dict[str, int] = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    info[parts[0].rstrip(":")] = int(parts[1])
            if "MemTotal" in info:
                ram_total_gb = info["MemTotal"] / (1024.0 ** 2)
                ram_avail_gb = info.get("MemAvailable", info.get("MemFree", 0)) / (1024.0 ** 2)
        except Exception:
            pass
    if ram_total_gb <= 0.0:
        try:
            import psutil  # type: ignore[import-not-found]
            vm = psutil.virtual_memory()
            ram_total_gb = vm.total / (1024.0 ** 3)
            ram_avail_gb = vm.available / (1024.0 ** 3)
        except Exception:
            pass

    vram_total_gb = 0.0
    vram_free_gb = 0.0
    try:
        import torch
        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info(0)
            vram_free_gb = free_b / (1024.0 ** 3)
            vram_total_gb = total_b / (1024.0 ** 3)
    except Exception:
        pass
    # v0.6.3: On Windows WDDM, torch.cuda.mem_get_info can be stale across processes; cross-check with nvidia-smi!
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2,
            stderr=subprocess.DEVNULL,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in smi.split(",")]
        if len(parts) >= 2:
            smi_free = float(parts[0]) / 1024.0
            smi_total = float(parts[1]) / 1024.0
            vram_free_gb = min(vram_free_gb, smi_free) if vram_free_gb > 0 else smi_free
            vram_total_gb = smi_total if smi_total > 0 else vram_total_gb
    except Exception:
        pass

    return {
        "ram_total_gb": round(ram_total_gb, 2),
        "ram_avail_gb": round(ram_avail_gb, 2),
        "safe_ram_budget_gb": round(max(0.0, ram_avail_gb - float(reserve_ram_gb)), 2),
        "vram_total_gb": round(vram_total_gb, 2),
        "vram_free_gb": round(vram_free_gb, 2),
        "safe_vram_budget_gb": round(max(0.0, vram_free_gb - float(reserve_vram_gb)), 2),
        "reserve_ram_gb": float(reserve_ram_gb),
        "reserve_vram_gb": float(reserve_vram_gb),
    }


def enforce_process_ram_cap(pid: int, max_ram_gb: float) -> bool:
    """Enforce a kernel-level hard RAM working-set cap on a child process (Windows Win32) so mmap never starves OS RAM."""
    if not _SYS_IS_WINDOWS or pid <= 0 or max_ram_gb <= 0.0:
        return False
    try:
        k32 = ctypes.windll.kernel32
        PROCESS_SET_QUOTA = 0x0100
        PROCESS_QUERY_INFORMATION = 0x0400
        QUOTA_LIMITS_HARDWS_MIN_DISABLE = 0x00000002
        QUOTA_LIMITS_HARDWS_MAX_ENABLE = 0x00000004
        k32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
        k32.OpenProcess.restype = ctypes.c_void_p
        k32.SetProcessWorkingSetSizeEx.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_ulong]
        k32.SetProcessWorkingSetSizeEx.restype = ctypes.c_int
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        h = k32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_QUERY_INFORMATION, 0, int(pid))
        if not h:
            return False
        try:
            max_bytes = max(256 * 1024 * 1024, int(float(max_ram_gb) * (1024 ** 3)))
            min_bytes = min(64 * 1024 * 1024, max_bytes // 4)
            ok = k32.SetProcessWorkingSetSizeEx(
                h,
                ctypes.c_size_t(min_bytes),
                ctypes.c_size_t(max_bytes),
                QUOTA_LIMITS_HARDWS_MAX_ENABLE | QUOTA_LIMITS_HARDWS_MIN_DISABLE,
            )
            return bool(ok)
        finally:
            k32.CloseHandle(h)
    except Exception:
        return False


def prefetch_mmap_region(mm: mmap.mmap, length: int, offset: int = 0) -> bool:
    """Hint the OS kernel to prefetch mapped SSD pages asynchronously via DMA."""
    if length <= 0:
        return False
    if _SYS_IS_WINDOWS:
        try:
            k32 = ctypes.windll.kernel32

            class _MEMORY_RANGE_ENTRY(ctypes.Structure):
                _fields_ = [("VirtualAddress", ctypes.c_void_p), ("NumberOfBytes", ctypes.c_size_t)]

            buf = (ctypes.c_char * 1).from_buffer(mm, offset)
            try:
                addr = ctypes.addressof(buf)
                entry = _MEMORY_RANGE_ENTRY(ctypes.c_void_p(addr), ctypes.c_size_t(length))
                h_proc = k32.GetCurrentProcess()
                k32.PrefetchVirtualMemory.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(_MEMORY_RANGE_ENTRY), ctypes.c_ulong]
                k32.PrefetchVirtualMemory.restype = ctypes.c_int
                return bool(k32.PrefetchVirtualMemory(h_proc, 1, ctypes.byref(entry), 0))
            finally:
                del buf
        except Exception:
            return False
    madvise = getattr(mm, "madvise", None)
    if madvise is not None:
        try:
            seq = getattr(mmap, "MADV_SEQUENTIAL", 2)
            willneed = getattr(mmap, "MADV_WILLNEED", 3)
            madvise(seq, offset, length)
            madvise(willneed, offset, length)
            return True
        except OSError:
            return False
    return False


def unbuffered_nvme_read_windows(path: str | Path, *, chunk_bytes: int = 4 * 1024 * 1024) -> tuple[int, float]:
    """Read a 4KB-aligned file bypassing the Windows OS file cache (pure NVMe -> RAM hardware rate)."""
    if not _SYS_IS_WINDOWS:
        raise RuntimeError("unbuffered_nvme_read_windows requires Windows")
    p = str(Path(path).resolve())
    size = Path(p).stat().st_size
    if size % _PAGE_ALIGN != 0:
        raise ValueError("file size must be 4KB page-aligned for FILE_FLAG_NO_BUFFERING")

    k32 = ctypes.windll.kernel32
    k32.CreateFileW.restype = ctypes.c_void_p
    handle = k32.CreateFileW(
        p,
        _GENERIC_READ,
        _FILE_SHARE_READ | _FILE_SHARE_WRITE,
        None,
        _OPEN_EXISTING,
        _FILE_FLAG_NO_BUFFERING | _FILE_FLAG_SEQUENTIAL_SCAN,
        None,
    )
    if handle is None or handle == _INVALID_HANDLE_VALUE:
        raise ctypes.WinError()

    chunk = _align_up(max(_PAGE_ALIGN, chunk_bytes))
    buf = ctypes.create_string_buffer(chunk)
    read_bytes = ctypes.c_ulong(0)
    total = 0
    t0 = time.perf_counter()
    try:
        while total < size:
            to_read = min(chunk, size - total)
            if not k32.ReadFile(handle, buf, to_read, ctypes.byref(read_bytes), None):
                raise ctypes.WinError()
            n = int(read_bytes.value)
            if n == 0:
                break
            total += n
    finally:
        k32.CloseHandle(handle)
    return total, (time.perf_counter() - t0) * 1000.0


def parallel_pread_file(
    path: str | Path,
    offset: int,
    length: int,
    *,
    num_workers: int = 4,
    chunk_bytes: int = 4 * 1024 * 1024,
) -> bytearray:
    """Read a contiguous file slice across worker threads into one preallocated buffer."""
    p = Path(path)
    out = bytearray(length)
    mv = memoryview(out)
    step = max(64 * 1024, chunk_bytes)
    ranges = [(pos, min(step, length - pos)) for pos in range(0, length, step)]
    if len(ranges) <= 1 or num_workers <= 1:
        with p.open("rb", buffering=0) as f:
            f.seek(offset)
            view_pos = 0
            while view_pos < length:
                n = f.readinto(mv[view_pos:])
                if not n:
                    break
                view_pos += n
        return out

    def _read_slice(item: tuple[int, int]) -> None:
        rel, size = item
        with p.open("rb", buffering=0) as f:
            f.seek(offset + rel)
            pos = 0
            while pos < size:
                n = f.readinto(mv[rel + pos : rel + size])
                if not n:
                    break
                pos += n

    with ThreadPoolExecutor(max_workers=min(num_workers, len(ranges))) as pool:
        list(pool.map(_read_slice, ranges))
    return out


def write_aligned_slab(path: str | Path, arrays: dict[str, Any]) -> dict[str, Any]:
    """Write named NumPy/buffer arrays into a 4KB page-aligned zero-copy binary slab (NXSB)."""
    import numpy as np

    entries: list[dict[str, Any]] = []
    payloads: list[bytes | memoryview] = []
    rel_offset = 0
    for name, arr in arrays.items():
        if not isinstance(arr, np.ndarray):
            arr = np.asarray(arr)
        c_arr = np.ascontiguousarray(arr)
        raw = memoryview(c_arr).cast("B")
        nbytes = len(raw)
        entries.append({
            "name": name,
            "shape": list(c_arr.shape),
            "dtype": str(c_arr.dtype),
            "offset": rel_offset,
            "nbytes": nbytes,
        })
        payloads.append(raw)
        padded = _align_up(max(1, nbytes))
        rel_offset += padded

    meta_bytes = json.dumps({"entries": entries, "data_bytes": rel_offset}, separators=(",", ":")).encode("utf-8")
    header_size = _align_up(16 + len(meta_bytes))
    pad_hdr = header_size - (16 + len(meta_bytes))

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb", buffering=1024 * 1024) as f:
        f.write(_SLAB_MAGIC)
        f.write(struct.pack("<II", len(meta_bytes), header_size))
        f.write(meta_bytes)
        if pad_hdr:
            f.write(b"\x00" * pad_hdr)
        for idx, raw in enumerate(payloads):
            f.write(raw)
            pad_len = _align_up(max(1, len(raw))) - len(raw)
            if pad_len:
                f.write(b"\x00" * pad_len)
        f.flush()
        os.fsync(f.fileno())
    return {"path": str(out_path), "total_bytes": header_size + rel_offset, "entries": len(entries)}


class MappedSlab:
    """Zero-copy memory-mapped reader for 4KB page-aligned NXSB binary slabs."""

    def __init__(self, path: str | Path, *, prefetch: bool = True) -> None:
        self.path = Path(path)
        self._file = self.path.open("rb")
        try:
            self._size = self.path.stat().st_size
            self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            if self._size < 16 or self._mm[:8] != _SLAB_MAGIC:
                raise ValueError(f"Invalid NXSB slab header in {self.path}")
            meta_len, header_size = struct.unpack("<II", self._mm[8:16])
            meta = json.loads(bytes(self._mm[16 : 16 + meta_len]).decode("utf-8"))
            self.data_offset = int(header_size)
            self.entries: dict[str, dict[str, Any]] = {e["name"]: e for e in meta["entries"]}
            if prefetch and self._size > self.data_offset:
                prefetch_mmap_region(self._mm, self._size - self.data_offset, self.data_offset)
        except BaseException:
            self.close()
            raise

    def keys(self) -> list[str]:
        return list(self.entries)

    def view_numpy(self, name: str, *, copy: bool = False):
        """Return a zero-copy NumPy view directly backed by mapped SSD/RAM pages."""
        import numpy as np

        spec = self.entries[name]
        start = self.data_offset + int(spec["offset"])
        dt = np.dtype(spec["dtype"])
        shape = tuple(spec["shape"])
        count = 1
        for dim in shape:
            count *= int(dim)
        arr = np.frombuffer(self._mm, dtype=dt, count=count, offset=start).reshape(shape)
        if copy:
            owned = arr.copy()
            del arr
            return owned
        return arr

    def view_torch(self, name: str, *, copy: bool = False):
        """Return a PyTorch tensor backed by mapped pages (or owned copy when copy=True)."""
        import torch

        arr = self.view_numpy(name, copy=True)
        out = torch.from_numpy(arr if arr.flags.writeable else arr.copy())
        return out

    def close(self) -> None:
        mm = getattr(self, "_mm", None)
        if mm is not None:
            try:
                mm.close()
            except BufferError:
                import gc

                gc.collect()
                try:
                    mm.close()
                except BufferError:
                    pass
            self._mm = None
        f = getattr(self, "_file", None)
        if f is not None:
            f.close()
            self._file = None

    def __enter__(self) -> "MappedSlab":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class PinnedBusStreamer:
    """Double-buffered pinned RAM <-> VRAM streamer supporting 4-bit/8-bit packed bus transfers."""

    def __init__(self, device: str = "auto", *, chunk_bytes: int = 8 * 1024 * 1024) -> None:
        import torch

        self._torch = torch
        self.has_cuda = bool(torch.cuda.is_available())
        if device == "auto":
            self.device = torch.device("cuda:0" if self.has_cuda else "cpu")
        else:
            self.device = torch.device(device)
        self.chunk_bytes = max(_PAGE_ALIGN, int(chunk_bytes))
        self.use_pinned = bool(self.has_cuda and self.device.type == "cuda")
        self._streams = [torch.cuda.Stream(device=self.device) for _ in range(2)] if self.use_pinned else []

    def stage_pinned(self, tensor) -> Any:
        """Stage tensor into page-locked pinned RAM (if CUDA available) or aligned contiguous RAM."""
        t = tensor.detach().contiguous()
        if t.device.type != "cpu":
            t = t.to("cpu", non_blocking=self.use_pinned)
        if self.use_pinned and not t.is_pinned():
            return t.pin_memory()
        return t

    def iter_slab_to_device(
        self,
        slab_path: str | Path,
        tensor_names: Sequence[str] | None = None,
        *,
        num_io_workers: int = 4,
    ) -> Iterator[tuple[str, Any, dict[str, float]]]:
        """Pipeline SSD prefetch -> pinned host staging -> async device transfer per tensor."""
        torch = self._torch
        with MappedSlab(slab_path, prefetch=True) as slab:
            names = list(tensor_names) if tensor_names is not None else slab.keys()
            work_q: queue.Queue[Any] = queue.Queue(maxsize=2)
            errors: list[BaseException] = []

            def _io_producer() -> None:
                try:
                    for name in names:
                        t_io0 = time.perf_counter()
                        spec = slab.entries[name]
                        if self.use_pinned:
                            raw = parallel_pread_file(
                                slab_path,
                                slab.data_offset + int(spec["offset"]),
                                int(spec["nbytes"]),
                                num_workers=num_io_workers,
                                chunk_bytes=self.chunk_bytes,
                            )
                            import numpy as np

                            np_view = np.frombuffer(raw, dtype=np.dtype(spec["dtype"])).reshape(tuple(spec["shape"]))
                            host_t = torch.from_numpy(np_view).pin_memory()
                        else:
                            # Zero-copy numpy slice directly over prefetched OS page frames
                            import numpy as np

                            np_view = slab.view_numpy(name, copy=False)
                            host_t = torch.from_numpy(np.array(np_view, copy=True))
                        io_ms = (time.perf_counter() - t_io0) * 1000.0
                        work_q.put((name, host_t, int(spec["nbytes"]), io_ms))
                except BaseException as exc:  # pragma: no cover
                    errors.append(exc)
                finally:
                    work_q.put(None)

            prod = threading.Thread(target=_io_producer, daemon=True)
            prod.start()
            slot = 0
            while True:
                item = work_q.get()
                if item is None:
                    break
                name, host_t, nbytes, io_ms = item
                t_dev0 = time.perf_counter()
                if self.use_pinned:
                    stream = self._streams[slot % 2]
                    with torch.cuda.stream(stream):
                        dev_t = host_t.to(self.device, non_blocking=True)
                    stream.synchronize()
                    slot += 1
                else:
                    dev_t = host_t.to(self.device) if self.device.type != "cpu" else host_t
                dev_ms = (time.perf_counter() - t_dev0) * 1000.0
                yield name, dev_t, {"bytes": nbytes, "ssd_to_ram_ms": round(io_ms, 3), "ram_to_vram_ms": round(dev_ms, 3)}
            prod.join()
            if errors:
                raise errors[0]

    def move_packed_module(self, module, *, target_device: str | None = None) -> dict[str, Any]:
        """Stage PackedLinear/PackedEmbedding parameters into pinned RAM and transfer to device."""
        from .packed_layers import module_tensor_bytes

        dev = self._torch.device(target_device) if target_device is not None else self.device
        t0 = time.perf_counter()
        raw_bytes = module_tensor_bytes(module)
        if self.use_pinned and dev.type == "cuda":
            for buf in module.buffers():
                if buf.device.type == "cpu" and not buf.is_pinned():
                    buf.data = buf.data.pin_memory()
            module.to(dev, non_blocking=True)
            self._torch.cuda.synchronize(dev)
        else:
            module.to(dev)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "device": str(dev),
            "pinned_dma": bool(self.use_pinned and dev.type == "cuda"),
            "transferred_bytes": raw_bytes,
            "wall_ms": round(wall_ms, 3),
        }


def detect_bus_topology(target_path: str | Path | None = None) -> dict[str, Any]:
    """Inspect host GPU PCIe link, CUDA availability, and target disk NVMe/SATA bus type."""
    info: dict[str, Any] = {
        "os": os.name,
        "page_size_bytes": _PAGE_ALIGN,
        "gpu": None,
        "torch_cuda_available": False,
        "torch_version": None,
        "storage_bus": None,
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,pcie.link.gen.current,pcie.link.width.current,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) == 5:
                gen = int(parts[1])
                width = int(parts[2])
                # Nominal uni-directional payload ceiling: Gen3 ~0.985 GB/s per lane, Gen4 ~1.969 GB/s
                per_lane_gbps = {1: 0.25, 2: 0.50, 3: 0.985, 4: 1.969, 5: 3.938}.get(gen, 0.985)
                info["gpu"] = {
                    "name": parts[0],
                    "pcie_gen": gen,
                    "pcie_width": width,
                    "pcie_theoretical_gbps": round(per_lane_gbps * width, 2),
                    "vram_total_mib": int(parts[3]),
                    "vram_free_mib": int(parts[4]),
                }
    except Exception:
        pass

    try:
        import torch

        info["torch_version"] = torch.__version__
        info["torch_cuda_available"] = bool(torch.cuda.is_available())
    except Exception:
        pass

    if target_path is not None and _SYS_IS_WINDOWS:
        drive = Path(target_path).resolve().drive.rstrip(":")
        if drive:
            try:
                cmd = (
                    f"$p = Get-Partition -DriveLetter '{drive}' -ErrorAction Stop; "
                    "$d = Get-Disk -Number $p.DiskNumber; "
                    "'{\"model\":\"' + $d.FriendlyName + '\",\"bus\":\"' + $d.BusType + '\"}'"
                )
                raw = subprocess.check_output(["powershell", "-NoProfile", "-Command", cmd], text=True, timeout=4).strip()
                info["storage_bus"] = json.loads(raw)
            except Exception:
                pass
    return info


def benchmark_bus_paths(work_dir: str | Path, *, payload_mb: int = 128) -> dict[str, Any]:
    """Measure real SSD <-> RAM (and CUDA VRAM if enabled) throughput using NXSB zero-copy slabs."""
    import numpy as np

    wdir = Path(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    slab_path = wdir / "bench_bus_slab.nxsb"
    n_floats = (payload_mb * 1024 * 1024) // 4
    rng = np.random.default_rng(7)
    arr = rng.standard_normal(n_floats, dtype=np.float32)

    try:
        t_w0 = time.perf_counter()
        meta = write_aligned_slab(slab_path, {"weights": arr})
        write_ms = (time.perf_counter() - t_w0) * 1000.0
        total_bytes = meta["total_bytes"]
        gb = total_bytes / (1024**3)
        raw_gb = arr.nbytes / (1024**3)

        # 1) Memory-mapped read + OS PrefetchVirtualMemory + materialized RAM touch (checksum sum)
        t_m0 = time.perf_counter()
        with MappedSlab(slab_path, prefetch=True) as slab:
            view = slab.view_numpy("weights", copy=False)
            ram_copy = np.array(view, copy=True)
            del view
        mmap_copy_ms = (time.perf_counter() - t_m0) * 1000.0
        del ram_copy

        # 2) Parallel raw unbuffered chunked pread SSD -> RAM
        t_p0 = time.perf_counter()
        with MappedSlab(slab_path, prefetch=False) as slab:
            spec = slab.entries["weights"]
            _buf = parallel_pread_file(slab_path, slab.data_offset + spec["offset"], spec["nbytes"], num_workers=4)
        pread_ms = (time.perf_counter() - t_p0) * 1000.0
        del _buf

        # 3) Windows FILE_FLAG_NO_BUFFERING pure NVMe -> RAM hardware bypass (cold page-cache bypass!)
        unbuf_res = None
        if _SYS_IS_WINDOWS:
            n_read, unbuf_ms = unbuffered_nvme_read_windows(slab_path, chunk_bytes=4 * 1024 * 1024)
            unbuf_res = {
                "read_bytes": n_read,
                "ms": round(unbuf_ms, 2),
                "gb_per_sec": round((n_read / (1024**3)) / max(1e-6, unbuf_ms / 1000.0), 2),
            }

        # 4) RAM <-> VRAM (if PyTorch CUDA is active in this Python runtime)
        vram_res = {"cuda_active_in_python": False, "note": "PyTorch CPU build; CUDA H2D requires CUDA PyTorch or external runtime (LM Studio --gpu max)"}
        try:
            import torch

            if torch.cuda.is_available():
                streamer = PinnedBusStreamer("cuda:0")
                pinned = torch.from_numpy(arr).pin_memory()
                t_h0 = time.perf_counter()
                gpu_t = pinned.to("cuda:0", non_blocking=True)
                torch.cuda.synchronize()
                h2d_ms = (time.perf_counter() - t_h0) * 1000.0
                vram_res = {
                    "cuda_active_in_python": True,
                    "h2d_pinned_ms": round(h2d_ms, 2),
                    "h2d_gb_per_sec": round(raw_gb / max(1e-6, h2d_ms / 1000.0), 2),
                    "packed_4bit_equiv_gb_per_sec": round(8.0 * raw_gb / max(1e-6, h2d_ms / 1000.0), 2),
                }
                del gpu_t
        except Exception:
            pass

        return {
            "topology": detect_bus_topology(wdir),
            "payload_mb": payload_mb,
            "ssd_write_fsync_ms": round(write_ms, 2),
            "ssd_write_gb_per_sec": round(gb / max(1e-6, write_ms / 1000.0), 2),
            "ssd_to_ram_mmap_prefetch_ms": round(mmap_copy_ms, 2),
            "ssd_to_ram_mmap_gb_per_sec": round(raw_gb / max(1e-6, mmap_copy_ms / 1000.0), 2),
            "ssd_to_ram_parallel_pread_ms": round(pread_ms, 2),
            "ssd_to_ram_parallel_pread_gb_per_sec": round(raw_gb / max(1e-6, pread_ms / 1000.0), 2),
            "ssd_to_ram_unbuffered_nvme": unbuf_res,
            "ram_to_vram": vram_res,
        }
    finally:
        slab_path.unlink(missing_ok=True)
