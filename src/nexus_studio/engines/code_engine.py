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
        self._symbol_cache: Dict[str, Tuple[float, List[Dict[str, Any]]]] = {}
        self._lint_cache: Dict[str, float] = {}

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

    # --- Project Planning, Test Runner, Lint & Deploy -------------------------

    def get_plan(self) -> Dict[str, Any]:
        plan_file = self.root / "PLAN.md"
        if plan_file.exists():
            return {"exists": True, "path": "PLAN.md", "content": plan_file.read_text(encoding="utf-8", errors="replace")}
        template = (
            f"# {self.root.name} — Engineering Plan\n\n"
            "## Goals\n- [ ] Define core milestones\n- [ ] Implement features\n\n"
            "## Verification & Testing\n- [ ] Unit tests passing\n- [ ] Lint & static checks clean\n\n"
            "## Deployment\n- [ ] Build package / container\n- [ ] Release tag & push\n"
        )
        return {"exists": False, "path": "PLAN.md", "content": template}

    def save_plan(self, content: str) -> Dict[str, Any]:
        return self.write_file("PLAN.md", content)

    def run_tests(self, command: str = "") -> Dict[str, Any]:
        """Auto-detect and run Python unittest/pytest or Node npm test."""
        cmd = (command or "").strip()
        if not cmd:
            if (self.root / "tests").is_dir():
                cmd = "python -m unittest discover -s tests -v"
            elif (self.root / "package.json").is_file():
                cmd = "npm test"
            else:
                cmd = "python -m unittest discover -v"
        res = self.run_command(cmd, timeout=90)
        res["command"] = cmd
        return res

    def run_lint(self) -> Dict[str, Any]:
        """Incremental fast static syntax & compile check across Python files (skips unchanged mtimes)."""
        import py_compile

        checked = 0
        cached_skips = 0
        errors: List[Dict[str, str]] = []
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = [d for d in dirnames if d not in IGNORED_DIRS]
            for fn in filenames:
                if not fn.endswith(".py"):
                    continue
                p = Path(dirpath) / fn
                checked += 1
                mtime = p.stat().st_mtime
                key = str(p)
                if self._lint_cache.get(key) == mtime:
                    cached_skips += 1
                    continue
                try:
                    py_compile.compile(str(p), doraise=True)
                    self._lint_cache[key] = mtime
                except py_compile.PyCompileError as exc:
                    self._lint_cache.pop(key, None)
                    errors.append({"path": p.relative_to(self.root).as_posix(), "error": str(exc.msg)})
        return {"ok": len(errors) == 0, "checked_files": checked, "cached_skips": cached_skips, "errors": errors}

    def run_deploy(self, target: str = "build_wheel", custom_cmd: str = "") -> Dict[str, Any]:
        """Run build/deploy actions or scaffold deployment configs (Dockerfile / GitHub Actions)."""
        if target == "scaffold_docker":
            dockerfile = (
                "FROM python:3.12-slim\n"
                "WORKDIR /app\n"
                "COPY . /app\n"
                "RUN pip install --no-cache-dir -e .\n"
                "EXPOSE 8765\n"
                'CMD ["python", "-m", "nexus_studio", "--host", "0.0.0.0", "--no-browser"]\n'
            )
            res = self.write_file("Dockerfile", dockerfile)
            return {"ok": True, "action": "scaffold_docker", "stdout": f"Created {res['path']} ({res['size']} bytes)", "stderr": ""}
        if target == "scaffold_ci":
            ci = (
                "name: CI\n"
                "on: [push, pull_request]\n"
                "jobs:\n"
                "  test:\n"
                "    runs-on: ubuntu-latest\n"
                "    steps:\n"
                "      - uses: actions/checkout@v4\n"
                "      - uses: actions/setup-python@v5\n"
                "        with:\n"
                "          python-version: '3.12'\n"
                "      - run: python -m unittest discover -s tests -v\n"
            )
            res = self.write_file(".github/workflows/ci.yml", ci)
            return {"ok": True, "action": "scaffold_ci", "stdout": f"Created {res['path']} ({res['size']} bytes)", "stderr": ""}
        if target == "git_push":
            cmd = "git push"
        elif target == "custom" and custom_cmd.strip():
            cmd = custom_cmd.strip()
        else:
            cmd = "python -m pip wheel --no-deps -w dist ."
        res = self.run_command(cmd, timeout=120)
        res["command"] = cmd
        return res

    # --- AST & Symbol Outline (Python AST + Multi-Language Regex) -------------

    def list_symbols(self, rel_path: str) -> Dict[str, Any]:
        """Extract classes, functions, and methods with exact line numbers."""
        import ast

        p = self._safe_path(rel_path)
        if not p.is_file():
            raise FileNotFoundError(rel_path)
        mtime = p.stat().st_mtime
        cached = self._symbol_cache.get(str(p))
        if cached and cached[0] == mtime:
            return {"path": rel_path, "symbols": cached[1], "cached": True}
        text = p.read_text(encoding="utf-8", errors="replace")
        symbols: List[Dict[str, Any]] = []

        if p.suffix.lower() == ".py":
            try:
                tree = ast.parse(text)
                for node in ast.walk(tree):
                    if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                        kind = "class" if isinstance(node, ast.ClassDef) else "function"
                        symbols.append({"name": node.name, "kind": kind, "line": int(node.lineno)})
                symbols.sort(key=lambda x: x["line"])
                self._symbol_cache[str(p)] = (mtime, symbols)
                return {"path": rel_path, "symbols": symbols}
            except SyntaxError:
                pass

        # Generic regex outline for JS / TS / C++ / Go / Rust
        pat = re.compile(r"^\s*(?:export\s+)?(?:async\s+)?(?:function|class|def|struct|interface|fn|func)\s+([A-Za-z_][A-Za-z0-9_]*)")
        for idx, line in enumerate(text.splitlines(), 1):
            m = pat.match(line)
            if m:
                kind = "class" if "class " in line or "struct " in line else "function"
                symbols.append({"name": m.group(1), "kind": kind, "line": idx})
        self._symbol_cache[str(p)] = (mtime, symbols)
        return {"path": rel_path, "symbols": symbols}
