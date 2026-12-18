"""N07e. Единый открытый API диагностики нового клиента."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

from ._titan_observation import MIB, Host, counter, linux_maps, linux_status, parse_device
from ._titan_sampling import ProbeV1, Sampler

__all__ = ["MIB", "Meter", "ProbeV1", "SystemProbe", "detail", "nvidia", "process_gpu"]

_QUERY = "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu"


_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def nvidia():
    """Один явно опознанный адаптер. Ни данные другой карты, ни синтетический ноль."""
    try:
        binary = shutil.which("nvidia-smi")
        if not binary:
            return None
        raw = subprocess.check_output(
            [binary, _QUERY, "--format=csv,noheader,nounits"],
            text=True,
            timeout=4,
            stderr=subprocess.DEVNULL,
            shell=False,
            creationflags=_NO_WINDOW,
        )
        return parse_device(raw)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def process_gpu(pid):
    if os.name != "nt":
        return None
    from ._titan_winmetrics import process_gpu as windows_process

    return windows_process(pid)


def _windows_working_set(process, model):
    from ._titan_winmetrics import _windows_working_set as windows_resident

    return windows_resident(process, model)


def _snapshot(p, model, status, errors, windows):
    info = p.memory_info()
    result = {"working_bytes": counter(info.rss), "private_commit_bytes": None, "unique_resident_bytes": None}
    try:
        result["private_commit_bytes"] = counter(info.private)
    except errors:
        pass
    try:
        result["unique_resident_bytes"] = counter(p.memory_full_info().uss)
    except errors:
        pass
    try:
        if windows:
            result.update(_windows_working_set(p, model))
        elif status.is_file():
            result.update(linux_status(status.read_text(encoding="utf-8", errors="replace")))
            result.update(linux_maps(p.memory_maps(grouped=True), model))
    except errors as exc:
        result["detail_error"] = type(exc).__name__
    return result


def detail(p, model):
    """RSS, USS, привязанные страницы и разделяемые страницы пересекаются."""
    import psutil

    return _snapshot(
        p,
        model,
        Path(f"/proc/{p.pid}/status"),
        (psutil.Error, OSError, AttributeError, TypeError, ValueError),
        os.name == "nt",
    )


class SystemProbe:
    """Реальный порт. Измерять только собственный запущенный worker."""

    version = 1

    def attach(self, pid):
        import psutil

        try:
            return psutil.Process(pid)
        except psutil.NoSuchProcess:
            return None

    def clock(self):
        return time.perf_counter()

    def host(self, process):
        import psutil

        try:
            with process.oneshot():
                memory = process.memory_info()
                cpu = process.cpu_times()
                try:
                    disk = process.io_counters().read_bytes
                except (psutil.Error, AttributeError, OSError):
                    disk = None
                return Host(
                    rss=memory.rss,
                    threads=process.num_threads(),
                    available=psutil.virtual_memory().available,
                    cpu=cpu.user + cpu.system,
                    peak=getattr(memory, "peak_wset", None),
                    private=getattr(memory, "private", None),
                    read=disk,
                )
        except psutil.Error as exc:
            raise OSError("host counters unavailable") from exc

    def device(self):
        return nvidia()

    def process_device(self, pid):
        return process_gpu(pid)


class Meter(Sampler):
    """На одно владение процессом. Выбор поставщика через Meter.with_probe."""

    _provider = SystemProbe()
