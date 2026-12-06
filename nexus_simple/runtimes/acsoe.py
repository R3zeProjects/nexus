"""Optional ACSOE 0.2.0 CPU runtime for supported GGUF models."""
from __future__ import annotations

import os
import re
import shutil
import warnings
import subprocess
import sys
import tempfile
from pathlib import Path


_STATS = re.compile(r"tokens=(\d+) layers=(\d+) vocab=(\d+) trained_context=(\d+) kv_bytes=(\d+) kv_read_bytes=(\d+) kv_write_bytes=(\d+) cache_hits=(\d+) cache_misses=(\d+) peak_page_bytes=(\d+)")


class ACSOEClient:
    """Run the bundled ACSOE native transformer with disk-backed KV sessions."""

    def __init__(self, model_path, *, work_dir, executable=None, page_tokens=128,
                 cache_pages=8, chunk_tokens=128, max_context=None,
                 allow_extended=False, retain_latest=False):
        self.model_path = Path(model_path).resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(self.model_path)
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.executable = Path(executable).resolve() if executable else self._find_executable()
        if not self.executable.is_file():
            raise FileNotFoundError(self.executable)
        if min(page_tokens, chunk_tokens) < 1 or cache_pages < 0:
            raise ValueError("invalid ACSOE paging configuration")
        if max_context is not None and max_context < 1:
            raise ValueError("max_context must be positive")
        self.page_tokens = page_tokens
        self.cache_pages = cache_pages
        self.chunk_tokens = chunk_tokens
        self.max_context = max_context
        self.allow_extended = allow_extended
        self.retain_latest = retain_latest
        self._checkpoint: Path | None = None
        self._sequence = 0

    @staticmethod
    def _find_executable():
        root = Path(__file__).resolve().parents[2]
        name = "acsoe_native.exe" if os.name == "nt" else "acsoe_native"
        return root / "build" / "acsoe" / name

    @staticmethod
    def build(build_dir=None):
        """Build the bundled native runtime and return its executable path."""
        root = Path(__file__).resolve().parents[1] / "native" / "acsoe"
        output = Path(build_dir).resolve() if build_dir else root.parents[2] / "build" / "acsoe"
        subprocess.run(["cmake", "-S", str(root), "-B", str(output), "-DCMAKE_BUILD_TYPE=Release"], check=True)
        subprocess.run(["cmake", "--build", str(output), "--config", "Release", "--parallel"], check=True)
        name = "acsoe_native.exe" if os.name == "nt" else "acsoe_native"
        candidates = [output / name, output / "Release" / name]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(f"ACSOE build completed without {name}")

    def generate(self, prompt, *, max_new_tokens=64):
        if not prompt or max_new_tokens < 1:
            raise ValueError("prompt and positive max_new_tokens are required")
        self._sequence += 1
        work = self.work_dir / f"session-{self._sequence:08d}"
        checkpoint = self.work_dir / f"checkpoint-{self._sequence:08d}"
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=self.work_dir,
                                         prefix="prompt-", suffix=".txt", delete=False) as stream:
            stream.write(prompt)
            text_path = Path(stream.name)
        launcher = [sys.executable, str(self.executable)] if self.executable.suffix == ".py" else [str(self.executable)]
        command = [*launcher, "--model", str(self.model_path),
                   "--work", str(work), "--text", str(text_path),
                   "--page", str(self.page_tokens), "--cache", str(self.cache_pages),
                   "--chunk", str(self.chunk_tokens), "--generate", str(max_new_tokens),
                   "--checkpoint", str(checkpoint)]
        if self.max_context is not None:
            command.extend(["--max-context", str(self.max_context)])
        if self.allow_extended:
            command.append("--allow-extended")
        if self._checkpoint is not None:
            command.extend(["--restore", str(self._checkpoint)])
        try:
            completed = subprocess.run(command, check=True, capture_output=True, text=True,
                                       encoding="utf-8", errors="replace")
        finally:
            text_path.unlink(missing_ok=True)
        output = completed.stdout
        pieces = re.search(r"^generated_pieces=(.*)$", output, re.MULTILINE)
        stats = _STATS.search(output)
        if stats is None:
            raise RuntimeError("ACSOE output did not include session statistics")
        values = [int(value) for value in stats.groups()]
        previous = self._checkpoint
        self._checkpoint = checkpoint
        if self.retain_latest:
            # Keep only the newest complete snapshot. Old returned checkpoint paths
            # are intentionally invalidated in this opt-in mode.
            if not checkpoint.is_dir():
                self._checkpoint = previous
                raise RuntimeError("ACSOE did not create its checkpoint")
            for obsolete in (work, previous):
                if obsolete is None:
                    continue
                try:
                    shutil.rmtree(obsolete)
                except FileNotFoundError:
                    pass
                except OSError as error:
                    warnings.warn(f"ACSOE could not remove {obsolete}: {error}", RuntimeWarning)
        return {
            "text": pieces.group(1).strip() if pieces else "",
            "stats": dict(zip(("tokens", "layers", "vocab", "trained_context", "kv_bytes",
                               "kv_read_bytes", "kv_write_bytes", "cache_hits", "cache_misses",
                               "peak_page_bytes"), values)),
            "checkpoint": str(checkpoint),
        }
