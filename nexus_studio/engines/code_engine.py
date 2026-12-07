"""VS Code-grade Workspace, File Explorer, Search, Git, and Terminal Engine."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List

from ..config import StudioConfig

IGNORED_DIRS = {
    ".git",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    ".mypy_cache",
    ".pytest_cache",
    "dist",
    "build",
    ".next",
}


class CodeEngine:
    """Handles workspace file ops, full-text search, Git, and terminal execution."""

    def __init__(self, cfg: StudioConfig) -> None:
        self.cfg = cfg

    @property
    def root(self) -> Path:
        return Path(self.cfg.workspace_dir).resolve()

    def _safe_path(self, rel_path: str) -> Path:
        rel_path = (rel_path or "").strip().lstrip("/\\")
        target = (self.root / rel_path).resolve()
        try:
            target.relative_to(self.root)
        except ValueError as exc:
            raise PermissionError("Path escapes active workspace") from exc
        return target

    # --- File Tree & CRUD -----------------------------------------------------

    def list_tree(self, rel_path: str = "", max_depth: int = 4) -> Dict[str, Any]:
        base = self._safe_path(rel_path) if rel_path else self.root

        def walk(p: Path, depth: int) -> List[Dict[str, Any]]:
            if depth > max_depth or not p.is_dir():
                return []
            entries: List[Dict[str, Any]] = []
            try:
                children = sorted(
                    p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())
                )
            except PermissionError:
                return []
            for child in children[:300]:
                if child.name in IGNORED_DIRS:
                    continue
                rel = child.relative_to(self.root).as_posix()
                node: Dict[str, Any] = {
                    "name": child.name,
                    "path": rel,
                    "is_dir": child.is_dir(),
                }
                if child.is_dir():
                    node["children"] = walk(child, depth + 1) if depth < max_depth else []
                else:
                    try:
                        node["size"] = child.stat().st_size
                    except Exception:
                        node["size"] = 0
                entries.append(node)
            return entries

        return {
            "workspace": str(self.root),
            "name": self.root.name,
            "tree": walk(base, 0),
        }

    def read_file(self, rel_path: str) -> Dict[str, Any]:
        p = self._safe_path(rel_path)
        if not p.is_file():
            raise FileNotFoundError(rel_path)
        size = p.stat().st_size
        if size > 4 * 1024 * 1024:
            raise ValueError("File exceeds 4 MB editor limit")
        content = p.read_text(encoding="utf-8", errors="replace")
        return {
            "path": p.relative_to(self.root).as_posix(),
            "name": p.name,
            "ext": p.suffix.lower(),
            "size": size,
            "content": content,
        }

    def write_file(self, rel_path: str, content: str) -> Dict[str, Any]:
        p = self._safe_path(rel_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return {
            "ok": True,
            "path": p.relative_to(self.root).as_posix(),
            "size": p.stat().st_size,
        }

    def create_entry(self, rel_path: str, is_dir: bool = False) -> Dict[str, Any]:
        p = self._safe_path(rel_path)
        if is_dir:
            p.mkdir(parents=True, exist_ok=True)
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            if not p.exists():
                p.write_text("", encoding="utf-8")
        return {"ok": True, "path": p.relative_to(self.root).as_posix(), "is_dir": is_dir}

    def delete_entry(self, rel_path: str) -> Dict[str, Any]:
        p = self._safe_path(rel_path)
        if p == self.root:
            raise PermissionError("Cannot delete workspace root")
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()
        return {"ok": True}

    def rename_entry(self, old_rel: str, new_rel: str) -> Dict[str, Any]:
        src = self._safe_path(old_rel)
        dst = self._safe_path(new_rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        src.rename(dst)
        return {"ok": True, "path": dst.relative_to(self.root).as_posix()}

    # --- Project Search -------------------------------------------------------

    def search(self, query: str, is_regex: bool = False, limit: int = 120) -> Dict[str, Any]:
        if not query:
            return {"query": query, "matches": []}
        flags = re.IGNORECASE
        pattern = re.compile(query if is_regex else re.escape(query), flags)
        matches: List[Dict[str, Any]] = []

        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = [d for d in dirnames if d not in IGNORED_DIRS]
            for fn in filenames:
                p = Path(dirpath) / fn
                if p.suffix.lower() in {
                    ".png", ".jpg", ".jpeg", ".webp", ".gif", ".wav", ".mp3",
                    ".mp4", ".glb", ".zip", ".nxsb", ".safetensors", ".pt", ".bin", ".exe",
                }:
                    continue
                try:
                    if p.stat().st_size > 1_000_000:
                        continue
                    text = p.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                rel = p.relative_to(self.root).as_posix()
                for idx, line in enumerate(text.splitlines(), 1):
                    if pattern.search(line):
                        matches.append(
                            {
                                "path": rel,
                                "line": idx,
                                "preview": line.strip()[:180],
                            }
                        )
                        if len(matches) >= limit:
                            return {"query": query, "matches": matches, "truncated": True}
        return {"query": query, "matches": matches, "truncated": False}

    # --- Integrated Terminal --------------------------------------------------

    def run_command(self, command: str, timeout: int = 45) -> Dict[str, Any]:
        if not command.strip():
            return {"ok": True, "stdout": "", "stderr": "", "returncode": 0}
        try:
            if os.name == "nt":
                cmd = ["powershell", "-NoProfile", "-Command", command]
            else:
                cmd = ["/bin/bash", "-lc", command]
            proc = subprocess.run(
                cmd,
                cwd=str(self.root),
                capture_output=True,
                text=True,
                timeout=timeout,
                encoding="utf-8",
                errors="replace",
            )
            return {
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "stdout": proc.stdout[-24000:],
                "stderr": proc.stderr[-12000:],
                "cwd": str(self.root),
            }
        except subprocess.TimeoutExpired:
            return {"ok": False, "returncode": -1, "stdout": "", "stderr": f"Command timed out ({timeout}s)", "cwd": str(self.root)}
        except Exception as exc:
            return {"ok": False, "returncode": -1, "stdout": "", "stderr": str(exc), "cwd": str(self.root)}

    # --- Git Integration ------------------------------------------------------

    def git_status(self) -> Dict[str, Any]:
        res = self.run_command("git status --porcelain=v1 -b", timeout=10)
        if not res["ok"]:
            return {"is_repo": False, "branch": "", "files": []}
        lines = [l for l in res["stdout"].splitlines() if l.strip()]
        branch = ""
        files: List[Dict[str, str]] = []
        for line in lines:
            if line.startswith("## "):
                branch = line[3:].split("...")[0].strip()
            else:
                files.append({"status": line[:2].strip() or "M", "path": line[3:].strip()})
        return {"is_repo": True, "branch": branch, "files": files}

    def git_diff(self, rel_path: str = "") -> Dict[str, Any]:
        cmd = f'git diff -- "{rel_path}"' if rel_path else "git diff"
        res = self.run_command(cmd, timeout=10)
        return {"ok": res["ok"], "diff": res["stdout"] or res["stderr"]}

    def git_commit(self, message: str) -> Dict[str, Any]:
        if not message.strip():
            return {"ok": False, "error": "Empty commit message"}
        safe_msg = message.replace('"', '\\"')
        res = self.run_command(f'git add -A; git commit -m "{safe_msg}"', timeout=20)
        return res
