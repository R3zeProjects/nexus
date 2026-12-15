"""Build a local opt-in kit from exact Titan and engine commits, without a branch merge."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_COMMIT = re.compile("[0-9a-f]{40}")
S26_ENGINE_COMMIT = "6a25f2a6809f20261a377686a2b72dad4fc3807b"
S26_PARALLEL_ENGINE_COMMIT = "8175e0536a0b1937db8d7352c8e7cae49e9f0ceb"
S26_ENGINE_COMMITS = (S26_ENGINE_COMMIT, S26_PARALLEL_ENGINE_COMMIT)
_S26_SOURCES = (
    "qwen2_cpu.py",
    "_standalone_io.py",
    "_standalone_wire.py",
    "_standalone_answers.py",
    "_standalone_checkpoints.py",
    "_standalone_chat.py",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _pin(repo: Path, commit: str) -> str:
    if not _COMMIT.fullmatch(commit):
        raise ValueError("use a full lowercase Git commit SHA (not a branch, tag or abbreviated SHA)")
    if _git(repo, "rev-parse", "--verify", commit + "^{commit}") != commit:
        raise ValueError("expected a Git commit SHA, not another Git object")
    return commit


def _archive(repo: Path, commit: str, dest: Path, *paths: str) -> None:
    dest.mkdir()
    tar = dest.with_suffix(".tar")
    _git(repo, "archive", "--format=tar", "--output=" + str(tar), commit, *paths)
    subprocess.run(["tar", "-xf", str(tar), "-C", str(dest)], check=True)
    tar.unlink()


def _build_env(repo: Path, commit: str) -> dict[str, str]:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update(
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        PIP_NO_CACHE_DIR="1",
        SOURCE_DATE_EPOCH=_git(repo, "show", "-s", "--format=%ct", commit),
    )
    return env


def _stage_native_s26(titan: Path, engine: Path, engine_commit: str) -> None:
    target = titan / "nexus_simple/_joined_s26"
    target.mkdir()
    (target / "__init__.py").write_text(
        '"""Private, engine-pinned one-shot S26 client."""\n', encoding="ascii"
    )
    for name in _S26_SOURCES:
        shutil.copyfile(engine / "nexus_simple" / name, target / name)
    (target / "_engine_source.txt").write_text(engine_commit + "\n", encoding="ascii")


def build(
    repo: Path,
    titan_commit: str,
    engine_commit: str,
    out: Path,
    jobs: int,
    *,
    native_s26: bool = False,
) -> dict:
    if sys.platform != "linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        raise ValueError("building a joined kit requires Linux x86-64")
    if jobs < 1:
        raise ValueError("--jobs must be positive")
    titan_commit, engine_commit = (_pin(repo, rev) for rev in (titan_commit, engine_commit))
    if native_s26 and engine_commit not in S26_ENGINE_COMMITS:
        raise ValueError("--native-s26 requires the accepted 0.8.54 or 0.8.57 engine commit")
    if out.exists() or out.is_symlink():
        raise FileExistsError("kit output already exists; choose a fresh directory")
    with tempfile.TemporaryDirectory(prefix="titan-join-", dir=out.parent) as temp:
        staging = Path(temp)
        titan, engine = staging / "titan", staging / "engine"
        _archive(repo, titan_commit, titan)
        python_paths = tuple("nexus_simple/" + file for file in _S26_SOURCES) if native_s26 else ()
        _archive(repo, engine_commit, engine, "titan_native", *python_paths)
        if not (titan / "nexus_simple/joined_engine.py").is_file():
            raise ValueError("the Titan commit does not contain the joined API")

        # The exact source identity lives in the generated wheel, not a local
        # branch name, and does not alter a normal wheel's inference behavior.
        (titan / "nexus_simple/_joined_source.txt").write_text(titan_commit + "\n", encoding="ascii")
        if native_s26:
            if not (titan / "nexus_simple/joined_native.py").is_file():
                raise ValueError("the Titan commit does not contain the native S26 route")
            _stage_native_s26(titan, engine, engine_commit)
        wheel_dir, worker_dir = staging / "wheel", staging / "worker"
        wheel_dir.mkdir()
        subprocess.run(
            [sys.executable, "-I", "-B", "-m", "pip", "wheel", "--no-index",
             "--no-build-isolation", "--no-deps", "--wheel-dir", str(wheel_dir), str(titan)],
            check=True,
            env=_build_env(repo, titan_commit),
        )
        (wheel,) = wheel_dir.glob("nexus_simple-*.whl")

        native = staging / "native"
        worker_env = _build_env(repo, engine_commit)
        for command in (
            ["cmake", "-S", str(engine / "titan_native"), "-B", str(native),
             "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=OFF"],
            ["cmake", "--build", str(native), "--target", "nexus-titan", "--parallel", str(jobs)],
            ["cmake", "--install", str(native), "--prefix", str(worker_dir)],
        ):
            subprocess.run(command, check=True, env=worker_env)
        worker = worker_dir / "bin/nexus-titan"
        if not worker.is_file() or not os.access(worker, os.X_OK):
            raise ValueError("CMake did not install the expected executable worker")
        manifest = {
            "schema": 1,
            "titan_commit": titan_commit,
            "engine_commit": engine_commit,
            "worker_sha256": _sha256(worker),
        }
        lock = staging / "join-lock.json"
        lock.write_text(json.dumps(manifest, sort_keys=True) + "\n", encoding="ascii")
        checksums = {path.relative_to(staging).as_posix(): _sha256(path) for path in (lock, wheel, worker)}
        sums = staging / "SHA256SUMS"
        sums.write_text("".join(f"{sha}  {name}\n" for name, sha in checksums.items()), encoding="ascii")

        # A failed build never replaces the previous kit. Publish the lock last.
        out.mkdir()
        for item in (wheel_dir, worker_dir, sums, lock):
            item.rename(out / item.name)
    return {**manifest, "kit": str(out), "sha256": checksums}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="Git repo with both exact source commits")
    parser.add_argument("--titan-commit", required=True)
    parser.add_argument("--engine-commit", required=True)
    parser.add_argument("--out", type=Path, required=True, help="New directory for the wheel, worker and lock")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--native-s26", action="store_true", help="Embed the exact accepted S26 client")
    args = parser.parse_args()
    try:
        result = build(
            args.repo.resolve(), args.titan_commit, args.engine_commit, args.out.absolute(),
            args.jobs, native_s26=args.native_s26,
        )
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"build_titan_join: {error}\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
