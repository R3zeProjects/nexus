"""Shared internal installation pin and isolated subprocess for Titan-a CLI gates."""

from __future__ import annotations

import hashlib
import io
import os
import subprocess
import sys
import sysconfig
import zipfile
from importlib import metadata
from pathlib import Path


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def installed_cli(wheel, pin):
    """Use only the selected wheel, environment and console entry point."""
    require(
        sys.flags.isolated and sys.flags.dont_write_bytecode and sys.prefix != sys.base_prefix,
        "use_venv_python_-IB",
    )
    require(wheel.is_file() and wheel.suffix == ".whl", "wheel_required")
    raw = wheel.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "wheel_hash_mismatch")
    dist = metadata.distribution("nexus_simple")
    prefix = Path(sys.prefix).resolve()
    installed = Path(dist.locate_file("")).resolve()
    require(installed.is_relative_to(prefix), "wrong_environment")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        names = archive.namelist()
        meta = f"nexus_simple-{dist.version}.dist-info/METADATA"
        payload = [p for p in names if ".dist-info/" not in p]
        require(meta in names and len(names) == len(set(names)), "wheel_metadata")
        require("nexus_simple/nexus_cli.py" in payload, "wrong_wheel")
        for name in [meta, *payload]:
            path = (installed / name).resolve()
            require(
                path.is_relative_to(installed) and path.is_file() and path.read_bytes() == archive.read(name),
                "installation_mismatch",
            )
    require(
        any(
            entry.group == "console_scripts"
            and entry.name == "nexus"
            and entry.value == "nexus_simple.nexus_cli:main"
            for entry in dist.entry_points
        ),
        "wheel_console_script",
    )
    exe = Path(sysconfig.get_path("scripts")) / ("nexus.exe" if os.name == "nt" else "nexus")
    require(exe.is_file() and exe.resolve().is_relative_to(prefix), "installed_console_script")
    return exe, dist.version, len(payload)


def run(exe, work, *args):
    env = {name: value for name, value in os.environ.items() if not name.startswith("PYTHON")}
    env.update(
        HOME=str(work),
        USERPROFILE=str(work),
        PYTHONUTF8="1",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    return subprocess.run(
        [str(exe), *args],
        cwd=work,
        env=env,
        encoding="utf-8",
        capture_output=True,
        check=False,
        timeout=30,
    )
