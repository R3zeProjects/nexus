"""Operational engineering modes: `deploy` (build/deploy/test/bug-list) and `configurate` (complex dependency setup)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import queue
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Iterator, Sequence

from .bus_io import detect_bus_topology
from .local_llm import ThinkingEvent

_STREAM_DONE = object()
_PY_FAIL_RE = re.compile(r"^(?:ERROR|FAIL):\s+(.+?)\s*$", re.MULTILINE)
_PY_TRACE_LOC_RE = re.compile(r'File "([^"]+)", line (\d+)')
_PY_IMPORT_RE = re.compile(r"^\s*(?:from\s+([A-Za-z0-9_.]+)\s+import|import\s+([A-Za-z0-9_.]+))", re.MULTILINE)
_JS_IMPORT_RE = re.compile(r"""(?:import\s+.*?\s+from\s+['"](\.[^'"]+)['"]|require\(\s*['"](\.[^'"]+)['"]\s*\))""")
_PYTEST_FAIL_RE = re.compile(r"^FAILED\s+(?!\()(?!failures=|errors=)([^\s]+)(?:\s+-\s+(.*))?$", re.MULTILINE)
_TS_ERR_RE = re.compile(r"^([^\s(][^(]*?)\((\d+),\d+\):\s+error\s+(TS\d+):\s+(.+)$", re.MULTILINE)
_TS_COLON_ERR_RE = re.compile(r"^([^\s:][^:\n]*\.(?:ts|tsx|js|jsx)):(\d+):\d+\s*-\s*error\s+(TS\d+):\s+(.+)$", re.MULTILINE)
_RUST_ERR_RE = re.compile(r"^error(?:\[(E\d+)\])?:\s+(.+?)\r?\n\s*-->\s+([^\s:]+):(\d+):", re.MULTILINE)
_CLANG_GCC_ERR_RE = re.compile(
    r"^([^\s:][^:\n]*\.(?:c|cc|cpp|cxx|h|hpp|go|java|kt|rs|ts|tsx|js|jsx|py)):(\d+)(?::\d+)?:\s+(?:fatal\s+)?error:\s+(.+)$",
    re.MULTILINE,
)
_MSVC_CS_ERR_RE = re.compile(
    r"^([^\s(][^(]*\.(?:cs|cpp|c|cc|h|hpp))\((\d+)(?:,\d+)?\):\s+error\s+([A-Z]+\d+):\s+(.+)$",
    re.MULTILINE,
)
_GO_FAIL_RE = re.compile(r"^---\s+FAIL:\s+(\S+)", re.MULTILINE)
_JEST_VITEST_FAIL_RE = re.compile(r"^\s*FAIL\s+([^\s]+\.(?:test|spec)\.[jt]sx?)", re.MULTILINE)
_GENERIC_ERR_RE = re.compile(
    r"^(?:.*?(?:AssertionError|ImportError|ModuleNotFoundError|RuntimeError|SyntaxError|TypeError|ValueError|ReferenceError|Error:).*)$",
    re.MULTILINE,
)
_REQ_SPEC_RE = re.compile(r"^\s*([A-Za-z0-9_.-]+)\s*(.*)$")
_SOURCE_EXTS = frozenset({
    ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
    ".rs", ".go", ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp",
    ".java", ".kt", ".cs", ".rb", ".php", ".vue", ".svelte",
})


def _extract_numbered_window(text: str, line_no: int | None, *, radius: int = 7, max_chars: int = 850) -> str:
    """Return a compact line-numbered window around ``line_no`` (or the head if line_no is None)."""
    lines = text.splitlines()
    if not lines:
        return ""
    if line_no is None or line_no < 1 or line_no > len(lines):
        head = "\n".join(f"{i:4d} | {ln}" for i, ln in enumerate(lines[:28], 1))
        return head[:max_chars].rstrip()
    start = max(1, line_no - radius)
    end = min(len(lines), line_no + radius)
    formatted = [
        f"{'>' if idx == line_no else ' '} {idx:3d} | {lines[idx - 1]}"
        for idx in range(start, end + 1)
    ]
    out = "\n".join(formatted)
    if len(out) > max_chars:
        out = out[:max_chars].rstrip() + "\n..."
    return out


def _gather_bug_code_context(target: Path, bug_list: Sequence["BugItem"], *, max_chars: int = 2200) -> str:
    """Read focused source windows around failing locations across Python, TS/JS, Rust, Go, C/C++, Java, C#, etc."""
    loc_lines: dict[Path, int] = {}
    candidates: list[Path] = []
    seen: set[Path] = set()

    def _add_path(p: Path, line_no: int | None = None) -> None:
        try:
            rp = p.resolve()
        except Exception:
            return
        if rp.is_file() and rp.suffix.lower() in _SOURCE_EXTS:
            try:
                rp.relative_to(target)
            except ValueError:
                return
            if line_no is not None and rp not in loc_lines:
                loc_lines[rp] = line_no
            if rp not in seen:
                seen.add(rp)
                candidates.append(rp)

    for b in bug_list[:8]:
        loc = (b.location or "").strip()
        if not loc:
            continue
        m = re.match(r"^(.*?):(\d+)$", loc)
        if m:
            fpath, lno = m.group(1), int(m.group(2))
        else:
            fpath, lno = loc, None
        p = Path(fpath)
        _add_path(p if p.is_absolute() else (target / fpath), lno)

    # Follow local module imports inside failing traced files (Python & TS/JS).
    for cp in list(candidates):
        try:
            src = cp.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        if cp.suffix == ".py":
            for m in _PY_IMPORT_RE.finditer(src):
                mod = (m.group(1) or m.group(2) or "").split(".")[0]
                if mod:
                    _add_path(target / f"{mod}.py")
        elif cp.suffix.lower() in {".ts", ".tsx", ".js", ".jsx", ".mjs"}:
            for m in _JS_IMPORT_RE.finditer(src):
                rel = m.group(1) or m.group(2)
                if rel:
                    for ext in ("", ".ts", ".tsx", ".js", ".jsx"):
                        _add_path(cp.parent / f"{rel}{ext}")

    if not candidates:
        for p in sorted(target.iterdir()):
            if p.is_file() and p.suffix.lower() in _SOURCE_EXTS:
                _add_path(p)
                if len(candidates) >= 3:
                    break

    # Prioritize files with explicit error line numbers and non-test implementation files.
    candidates.sort(key=lambda p: (p not in loc_lines, "test" in p.name.lower(), p.name))
    blocks: list[str] = []
    used = 0
    for cp in candidates:
        try:
            content = cp.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        snippet = _extract_numbered_window(content, loc_lines.get(cp), radius=7, max_chars=900)
        entry = f"--- {cp.relative_to(target)} ---\n{snippet}"
        if used + len(entry) + 2 > max_chars and blocks:
            break
        blocks.append(entry)
        used += len(entry) + 2
    return "\n\n".join(blocks)


def _emit(
    on_event: Callable[[ThinkingEvent], None] | None,
    stage: str,
    kind: str,
    text: str,
    t0: float,
    mode: str = "fast",
    meta: dict[str, Any] | None = None,
) -> None:
    if on_event is None:
        return
    on_event(
        ThinkingEvent(
            stage=stage,
            kind=kind,
            text=text,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            reasoning_mode=mode,
            meta=meta or {},
        )
    )


def _run_step_cmd(
    cmd: str | Sequence[str],
    *,
    cwd: Path,
    timeout_s: float = 120.0,
    env_extra: dict[str, str] | None = None,
) -> dict[str, Any]:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    use_shell = isinstance(cmd, str)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            shell=use_shell,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        return {
            "command": cmd if isinstance(cmd, str) else " ".join(str(x) for x in cmd),
            "returncode": proc.returncode,
            "ok": proc.returncode == 0,
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "timed_out": False,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "command": cmd if isinstance(cmd, str) else " ".join(str(x) for x in cmd),
            "returncode": -1,
            "ok": False,
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "stdout": (exc.stdout or "") if isinstance(exc.stdout, str) else "",
            "stderr": f"Command timed out after {timeout_s}s",
            "timed_out": True,
        }
    except Exception as exc:
        return {
            "command": cmd if isinstance(cmd, str) else " ".join(str(x) for x in cmd),
            "returncode": -1,
            "ok": False,
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "stdout": "",
            "stderr": str(exc),
            "timed_out": False,
        }


@dataclass(slots=True)
class BugItem:
    """Single actionable bug entry extracted from build, deploy, or test execution logs."""

    bug_id: str
    severity: str  # 'critical' | 'high' | 'medium' | 'low'
    stage: str  # 'build' | 'deploy' | 'test' | 'diagnosis'
    title: str
    location: str = ""
    evidence: str = ""
    suggested_fix: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class DeployReport:
    """Complete result from `deploy` mode (build, deployment, tests, and structured bug list)."""

    target_dir: str
    stack: str
    status: str  # 'passed' | 'failed' | 'dry_run'
    stages: list[dict[str, Any]] = field(default_factory=list)
    bug_list: list[BugItem] = field(default_factory=list)
    diagnosis: str = ""
    wall_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_dir": self.target_dir,
            "stack": self.stack,
            "status": self.status,
            "stages": self.stages,
            "bugs_count": len(self.bug_list),
            "bug_list": [b.to_dict() for b in self.bug_list],
            "diagnosis": self.diagnosis,
            "wall_ms": self.wall_ms,
        }


@dataclass(slots=True)
class DependencyCheck:
    """Audit and remediation status for a single software dependency or runtime tool."""

    name: str
    kind: str  # 'python_pkg' | 'binary' | 'env' | 'cuda'
    required: str = ""
    installed: str = ""
    status: str = "ok"  # 'ok' | 'missing' | 'mismatch' | 'installed' | 'failed' | 'planned'
    install_cmd: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ConfigurateReport:
    """Audit, dependency resolution, setup actions, and verification result from `configurate` mode."""

    target_dir: str
    status: str  # 'ready' | 'needs_action' | 'configured' | 'partial'
    environment: dict[str, Any] = field(default_factory=dict)
    checks: list[DependencyCheck] = field(default_factory=list)
    actions_taken: list[dict[str, Any]] = field(default_factory=list)
    env_updates: dict[str, str] = field(default_factory=dict)
    recommendations: list[str] = field(default_factory=list)
    wall_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_dir": self.target_dir,
            "status": self.status,
            "environment": self.environment,
            "checks": [c.to_dict() for c in self.checks],
            "actions_taken": self.actions_taken,
            "env_updates": self.env_updates,
            "recommendations": self.recommendations,
            "wall_ms": self.wall_ms,
        }


def _resolve_local_tsc(target: Path) -> str | None:
    bin_name = "tsc.cmd" if os.name == "nt" else "tsc"
    for p in (target / "node_modules" / ".bin" / bin_name, target.parent / "node_modules" / ".bin" / bin_name):
        if p.is_file():
            return f'"{p}"'
    found = shutil.which("tsc")
    return f'"{found}"' if found else None


def _detect_stack_and_defaults(target: Path) -> tuple[str, dict[str, Any]]:
    py = f'"{sys.executable}"'
    # Explicit manifest detection first, then file-extension fallback across major ecosystems.
    if (target / "pyproject.toml").exists() or (target / "setup.py").exists() or (target / "requirements.txt").exists():
        has_tests = (target / "tests").is_dir() or any(target.glob("test_*.py")) or any(target.glob("*_test.py"))
        test_dir = "tests" if (target / "tests").is_dir() else "."
        test_cmd = f"{py} -m unittest discover -s {test_dir}" if has_tests else ""
        if (target / "pytest.ini").exists() or (target / "conftest.py").exists():
            if importlib.util.find_spec("pytest") is not None:
                test_cmd = f"{py} -m pytest -q"
        build_cmd = f"{py} -S -m compileall -q ."
        return "python", {"build_cmd": build_cmd, "deploy_cmd": "", "test_cmd": test_cmd}

    if (target / "package.json").exists() or (target / "tsconfig.json").exists():
        pkg: dict[str, Any] = {}
        if (target / "package.json").exists():
            try:
                pkg = json.loads((target / "package.json").read_text(encoding="utf-8"))
            except Exception:
                pkg = {}
        scripts = pkg.get("scripts") or {}
        deps = {**(pkg.get("dependencies") or {}), **(pkg.get("devDependencies") or {})}
        has_ts = (target / "tsconfig.json").exists() or "typescript" in deps or any(target.glob("*.ts")) or any(target.glob("*.tsx"))
        build_cmd = ""
        if "build" in scripts:
            build_cmd = "npm run build"
        elif "typecheck" in scripts:
            build_cmd = "npm run typecheck"
        elif has_ts:
            tsc = _resolve_local_tsc(target)
            if tsc:
                build_cmd = f"{tsc} --noEmit"
        test_cmd = ""
        if "test" in scripts and "no test specified" not in str(scripts.get("test", "")):
            test_cmd = "npm test"
        elif any(target.glob("*.test.*")) or any(target.glob("*.spec.*")):
            test_cmd = "npx vitest run" if "vitest" in deps else "node --test"
        return ("typescript" if has_ts else "node"), {"build_cmd": build_cmd, "deploy_cmd": "", "test_cmd": test_cmd}

    if (target / "Cargo.toml").exists():
        return "rust", {"build_cmd": "cargo build", "deploy_cmd": "", "test_cmd": "cargo test"}
    if (target / "go.mod").exists():
        return "go", {"build_cmd": "go build ./...", "deploy_cmd": "", "test_cmd": "go test ./..."}
    if (target / "CMakeLists.txt").exists():
        return "cpp", {"build_cmd": "cmake -B build && cmake --build build", "deploy_cmd": "", "test_cmd": "ctest --test-dir build --output-on-failure"}
    if (target / "pom.xml").exists():
        return "java", {"build_cmd": "mvn -q test-compile", "deploy_cmd": "", "test_cmd": "mvn -q test"}
    if (target / "build.gradle").exists() or (target / "build.gradle.kts").exists():
        return "java", {"build_cmd": "gradle classes", "deploy_cmd": "", "test_cmd": "gradle test"}
    if any(target.glob("*.csproj")) or any(target.glob("*.sln")):
        return "dotnet", {"build_cmd": "dotnet build", "deploy_cmd": "", "test_cmd": "dotnet test"}
    if (target / "composer.json").exists():
        return "php", {"build_cmd": "", "deploy_cmd": "", "test_cmd": "composer test" if (target / "vendor" / "bin" / "phpunit").exists() else ""}
    if (target / "Gemfile").exists():
        return "ruby", {"build_cmd": "", "deploy_cmd": "", "test_cmd": "bundle exec rspec" if shutil.which("bundle") else ""}

    # Source-only folders without manifests
    if any(target.glob("*.py")) or (target / "tests").is_dir():
        has_tests = (target / "tests").is_dir() or any(target.glob("test_*.py")) or any(target.glob("*_test.py"))
        test_dir = "tests" if (target / "tests").is_dir() else "."
        return "python", {
            "build_cmd": f"{py} -S -m compileall -q .",
            "deploy_cmd": "",
            "test_cmd": f"{py} -m unittest discover -s {test_dir}" if has_tests else "",
        }
    if any(target.glob("*.ts")) or any(target.glob("*.tsx")):
        tsc = _resolve_local_tsc(target)
        files = " ".join(f'"{p.name}"' for p in sorted(list(target.glob("*.ts")) + list(target.glob("*.tsx")))[:8])
        return "typescript", {
            "build_cmd": f"{tsc} --noEmit --jsx react-jsx {files}" if tsc else "",
            "deploy_cmd": "",
            "test_cmd": "node --test" if (any(target.glob("*.test.ts")) or any(target.glob("*.spec.ts"))) else "",
        }
    if any(target.glob("*.js")) or any(target.glob("*.mjs")):
        first_js = sorted(list(target.glob("*.js")) + list(target.glob("*.mjs")))[0].name
        return "node", {
            "build_cmd": f'node --check "{first_js}"' if shutil.which("node") else "",
            "deploy_cmd": "",
            "test_cmd": "node --test" if (any(target.glob("*.test.js")) or any(target.glob("*.spec.js"))) else "",
        }
    if any(target.glob("*.go")):
        return "go", {"build_cmd": "go build .", "deploy_cmd": "", "test_cmd": "go test ./..."}
    if any(target.glob("*.rs")):
        first_rs = sorted(target.glob("*.rs"))[0].name
        return "rust", {"build_cmd": f'rustc --emit=metadata "{first_rs}"' if shutil.which("rustc") else "", "deploy_cmd": "", "test_cmd": ""}
    if any(target.glob("*.cpp")) or any(target.glob("*.c")):
        cxx = shutil.which("g++") or shutil.which("clang++") or shutil.which("cl")
        srcs = " ".join(f'"{p.name}"' for p in sorted(list(target.glob("*.cpp")) + list(target.glob("*.c")))[:6])
        return "cpp", {
            "build_cmd": f"{cxx} -fsyntax-only {srcs}" if (cxx and "cl" not in Path(cxx).name.lower()) else "",
            "deploy_cmd": "",
            "test_cmd": "",
        }
    if any(target.glob("*.java")):
        return "java", {"build_cmd": "javac *.java" if shutil.which("javac") else "", "deploy_cmd": "", "test_cmd": ""}
    return "generic", {"build_cmd": "", "deploy_cmd": "", "test_cmd": ""}


def extract_bugs_from_logs(stage: str, stdout: str, stderr: str, returncode: int) -> list[BugItem]:
    """Parse compiler, test-runner, and runtime logs into deduplicated structured BugItem rows."""
    combined = f"{stdout}\n{stderr}".strip()
    bugs: list[BugItem] = []
    seen_titles: set[str] = set()

    def _add(severity: str, title: str, location: str = "", evidence: str = "", fix: str = "") -> None:
        key = (stage, title.strip().casefold())
        if str(key) in seen_titles:
            return
        seen_titles.add(str(key))
        bugs.append(
            BugItem(
                bug_id=f"BUG-{len(bugs) + 1:03d}",
                severity=severity,
                stage=stage,
                title=title.strip()[:200],
                location=location[:200],
                evidence=evidence.strip()[:500],
                suggested_fix=fix.strip()[:300],
            )
        )

    for m in _PY_FAIL_RE.finditer(combined):
        title = m.group(1).strip()
        tail = combined[m.end() : m.end() + 900]
        locs = _PY_TRACE_LOC_RE.findall(tail)
        loc = f"{locs[-1][0]}:{locs[-1][1]}" if locs else ""
        exc_match = _GENERIC_ERR_RE.search(tail)
        ev = exc_match.group(0) if exc_match else tail.splitlines()[0] if tail.splitlines() else ""
        sev = "critical" if stage in ("build", "deploy") or "ImportError" in ev or "SyntaxError" in ev else "high"
        _add(sev, f"Test/module failure: {title}", location=loc, evidence=ev)

    for m in _PYTEST_FAIL_RE.finditer(combined):
        _add("high", f"Pytest failure: {m.group(1)}", location=m.group(1), evidence=m.group(2) or "")

    for m in _TS_ERR_RE.finditer(combined):
        fpath, lno, tscode, msg = m.group(1).strip(), m.group(2), m.group(3), m.group(4).strip()
        _add("critical" if stage in ("build", "deploy") else "high", f"TypeScript {tscode}: {msg}", location=f"{fpath}:{lno}", evidence=m.group(0))
        if len(bugs) >= 12:
            break

    for m in _TS_COLON_ERR_RE.finditer(combined):
        fpath, lno, tscode, msg = m.group(1).strip(), m.group(2), m.group(3), m.group(4).strip()
        _add("critical" if stage in ("build", "deploy") else "high", f"TypeScript {tscode}: {msg}", location=f"{fpath}:{lno}", evidence=m.group(0))
        if len(bugs) >= 12:
            break

    for m in _RUST_ERR_RE.finditer(combined):
        ecode, msg, fpath, lno = (m.group(1) or "rustc"), m.group(2).strip(), m.group(3).strip(), m.group(4)
        _add("critical" if stage in ("build", "deploy") else "high", f"Rust {ecode}: {msg}", location=f"{fpath}:{lno}", evidence=m.group(0))
        if len(bugs) >= 12:
            break

    for m in _MSVC_CS_ERR_RE.finditer(combined):
        fpath, lno, ecode, msg = m.group(1).strip(), m.group(2), m.group(3), m.group(4).strip()
        _add("critical" if stage in ("build", "deploy") else "high", f"Compiler {ecode}: {msg}", location=f"{fpath}:{lno}", evidence=m.group(0))
        if len(bugs) >= 12:
            break

    for m in _CLANG_GCC_ERR_RE.finditer(combined):
        fpath, lno, msg = m.group(1).strip(), m.group(2), m.group(3).strip()
        _add("critical" if stage in ("build", "deploy") else "high", f"Compile error: {msg}", location=f"{fpath}:{lno}", evidence=m.group(0))
        if len(bugs) >= 12:
            break

    for m in _GO_FAIL_RE.finditer(combined):
        _add("high", f"Go test failure: {m.group(1)}", evidence=m.group(0))
        if len(bugs) >= 12:
            break

    for m in _JEST_VITEST_FAIL_RE.finditer(combined):
        _add("high", f"JS/TS test failure: {m.group(1)}", location=m.group(1), evidence=m.group(0))
        if len(bugs) >= 12:
            break

    if not bugs:
        for m in _GENERIC_ERR_RE.finditer(combined):
            line = m.group(0).strip()
            locs = _PY_TRACE_LOC_RE.findall(combined[: m.start() + len(line)])
            loc = f"{locs[-1][0]}:{locs[-1][1]}" if locs else ""
            sev = "critical" if stage in ("build", "deploy") else "high"
            _add(sev, line[:140], location=loc, evidence=line)
            if len(bugs) >= 12:
                break

    if not bugs and returncode != 0:
        snippet = "\n".join(combined.splitlines()[-8:])
        _add("critical" if stage != "test" else "high", f"{stage} exited with code {returncode}", evidence=snippet)

    return bugs


def _parse_requirements_file(path: Path) -> list[str]:
    reqs: list[str] = []
    if not path.is_file():
        return reqs
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith(("-r", "--", "-e")):
            continue
        reqs.append(line)
    return reqs


def _parse_pyproject_deps(path: Path, *, include_optional: bool = False) -> list[str]:
    if not path.is_file():
        return []
    try:
        import tomllib

        data = tomllib.loads(path.read_text(encoding="utf-8"))
        deps = list((data.get("project") or {}).get("dependencies") or ())
        if include_optional:
            opt = (data.get("project") or {}).get("optional-dependencies") or {}
            if isinstance(opt, dict):
                for vals in opt.values():
                    if isinstance(vals, list):
                        deps.extend(str(v) for v in vals)
        return [str(d) for d in deps]
    except Exception:
        return []


def _installed_pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        try:
            return importlib.metadata.version(name.replace("_", "-"))
        except importlib.metadata.PackageNotFoundError:
            return None


def _version_tuple(ver: str) -> tuple[int, ...]:
    nums = re.findall(r"\d+", ver.split("+", 1)[0])
    return tuple(int(x) for x in nums[:4]) if nums else (0,)


def _check_spec_satisfied(installed: str, constraint: str) -> bool:
    if not constraint:
        return True
    iv = _version_tuple(installed)
    for part in constraint.split(","):
        p = part.strip()
        m = re.match(r"^(==|>=|<=|>|<|~=)\s*([0-9][0-9A-Za-z.]*)$", p)
        if not m:
            continue
        op, rhs = m.group(1), m.group(2)
        rv = _version_tuple(rhs)
        if op == "==" and iv[: len(rv)] != rv:
            return False
        if op == ">=" and iv < rv:
            return False
        if op == "<=" and iv > rv:
            return False
        if op == ">" and iv <= rv:
            return False
        if op == "<" and iv >= rv:
            return False
        if op == "~=" and (iv < rv or iv[: max(1, len(rv) - 1)] != rv[: max(1, len(rv) - 1)]):
            return False
    return True


class OpsRunner:
    """Coordinates `deploy` (build/deploy/test/bug-list) and `configurate` (complex dependency setup)."""

    def __init__(self, memory) -> None:
        self.memory = memory

    def deploy(
        self,
        target_dir: str | Path = ".",
        *,
        build_cmd: str | Sequence[str] | None = None,
        deploy_cmd: str | Sequence[str] | None = None,
        test_cmd: str | Sequence[str] | None = None,
        dry_run: bool = False,
        stop_on_build_failure: bool = True,
        timeout_s: float = 120.0,
        use_llm_diagnosis: bool = True,
        reasoning_mode: str = "fast",
        env_extra: dict[str, str] | None = None,
        on_event: Callable[[ThinkingEvent], None] | None = None,
        on_think: Callable[[str], None] | None = None,
        stream: bool | None = None,
    ) -> dict[str, Any]:
        """Run build -> deploy -> test pipeline, build structured bug list, and persist findings."""
        t0 = time.perf_counter()
        target = Path(target_dir).resolve()
        if not target.is_dir():
            raise ValueError(f"target_dir does not exist: {target}")

        stack, defaults = _detect_stack_and_defaults(target)
        resolved_build = defaults["build_cmd"] if build_cmd is None else build_cmd
        resolved_deploy = defaults["deploy_cmd"] if deploy_cmd is None else deploy_cmd
        resolved_test = defaults["test_cmd"] if test_cmd is None else test_cmd

        _emit(
            on_event,
            "deploy",
            "status",
            f"stack={stack} target={target} dry_run={dry_run}",
            t0,
            reasoning_mode,
        )

        plan_steps = [
            ("build", resolved_build),
            ("deploy", resolved_deploy),
            ("test", resolved_test),
        ]
        stages: list[dict[str, Any]] = []
        bug_list: list[BugItem] = []

        if dry_run:
            for stage_name, cmd in plan_steps:
                if cmd:
                    stages.append({"stage": stage_name, "command": str(cmd), "status": "planned", "ok": True})
            report = DeployReport(
                target_dir=str(target),
                stack=stack,
                status="dry_run",
                stages=stages,
                wall_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
            _emit(on_event, "done", "metrics", f"deploy_dry_run stages={len(stages)}", t0, reasoning_mode, {"result": report.to_dict()})
            return report.to_dict()

        all_ok = True
        for stage_name, cmd in plan_steps:
            if not cmd:
                continue
            _emit(on_event, "deploy", "status", f"[{stage_name.upper()}] running: {cmd}", t0, reasoning_mode)
            res = _run_step_cmd(cmd, cwd=target, timeout_s=timeout_s, env_extra=env_extra)
            stage_bugs = [] if res["ok"] else extract_bugs_from_logs(stage_name, res["stdout"], res["stderr"], res["returncode"])
            # Renumber bug IDs globally
            for b in stage_bugs:
                b.bug_id = f"BUG-{len(bug_list) + 1:03d}"
                bug_list.append(b)
                _emit(on_event, "bug", "status", f"{b.bug_id} [{b.severity}] {b.title} ({b.location or stage_name})", t0, reasoning_mode)
            stages.append({
                "stage": stage_name,
                "command": res["command"],
                "returncode": res["returncode"],
                "ok": res["ok"],
                "wall_ms": res["wall_ms"],
                "stdout_tail": "\n".join(res["stdout"].splitlines()[-15:]),
                "stderr_tail": "\n".join(res["stderr"].splitlines()[-15:]),
            })
            _emit(
                on_event,
                "deploy",
                "status",
                f"[{stage_name.upper()}] {'OK' if res['ok'] else 'FAILED'} ({res['wall_ms']:.0f}ms)",
                t0,
                reasoning_mode,
            )
            if not res["ok"]:
                all_ok = False
                # Optionally stop pipeline on broken build unless caller explicitly wants downstream test diagnostics too.
                if stage_name == "build" and stop_on_build_failure:
                    break

        code_ctx = _gather_bug_code_context(target, bug_list, max_chars=2200) if bug_list else ""
        diagnosis = ""
        if bug_list and use_llm_diagnosis:
            try:
                bug_lines = "\n".join(
                    f"- {b.bug_id} [{b.severity}/{b.stage}] {b.title} @ {b.location}: {b.evidence[:200]}"
                    for b in bug_list[:10]
                )
                diag_sys = (
                    "Analyze these build/deploy/test failures concisely using ONLY the logs and source snippets below. "
                    "For each BUG-NNN state exact root cause (quoting the buggy line) and exact fix."
                )
                diag_prompt = (
                    f"Target: {target} (stack={stack})\nFailures:\n{bug_lines}"
                    + (f"\n\nSource Snippets:\n{code_ctx}" if code_ctx else "")
                )
                diag_max_tok = max(420, getattr(self.memory.llm.cfg, "max_tokens", 512))
                diag_res = self.memory.ask(
                    diag_prompt,
                    system_prompt=diag_sys,
                    reasoning_mode=reasoning_mode,
                    max_tokens=diag_max_tok,
                    stream=stream,
                    use_cache=False,
                    on_think=on_think,
                    on_event=(lambda ev: on_event(ev) if (on_event and ev.stage != "done") else None),
                )
                diagnosis = diag_res.get("answer", "")
                if diagnosis and not bug_list[0].suggested_fix:
                    bug_list[0].suggested_fix = diagnosis[:280]
            except Exception as exc:
                diagnosis = f"(diagnosis skipped: {exc})"

        summary_txt = f"Deploy {target.name} ({stack}): status={'passed' if all_ok else 'failed'}, bugs={len(bug_list)}"
        if bug_list:
            summary_txt += " | " + "; ".join(f"{b.bug_id}: {b.title}" for b in bug_list[:5])
        self.memory.pipeline.record_turn("assistant", summary_txt[:900])
        tiered = getattr(self.memory, "tiered", None)
        if tiered is not None and bug_list:
            full_bugs = summary_txt + "\n" + "\n".join(
                f"{b.bug_id} [{b.severity}/{b.stage}] {b.title} @ {b.location}: {b.evidence}" for b in bug_list
            )
            tiered.promote_to_hot(summary_txt[:600], source=f"deploy:{target.name}", priority=2.2)
            tiered.record_cold(full_bugs, source=f"deploy_report:{target.name}", doc_id="deploy")
        if hasattr(self.memory, "_bump_mutation"):
            self.memory._bump_mutation()

        report = DeployReport(
            target_dir=str(target),
            stack=stack,
            status="passed" if all_ok else "failed",
            stages=stages,
            bug_list=bug_list,
            diagnosis=diagnosis,
            wall_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
        out = report.to_dict()
        if code_ctx:
            out["code_context"] = code_ctx
        _emit(
            on_event,
            "done",
            "metrics",
            f"deploy_{report.status} bugs={len(bug_list)} ({report.wall_ms:.0f}ms)",
            t0,
            reasoning_mode,
            {"result": out},
        )
        return out

    def configurate(
        self,
        target_dir: str | Path = ".",
        *,
        packages: Sequence[str] = (),
        binaries: Sequence[str] = ("git", "cmake", "nvidia-smi"),
        include_optional: bool = False,
        require_cuda: bool = False,
        apply: bool = False,
        verify: bool = True,
        pip_index_url: str | None = None,
        pip_args: Sequence[str] = (),
        use_llm_advisor: bool = False,
        reasoning_mode: str = "fast",
        timeout_s: float = 300.0,
        on_event: Callable[[ThinkingEvent], None] | None = None,
        on_think: Callable[[str], None] | None = None,
        stream: bool | None = None,
    ) -> dict[str, Any]:
        """Audit environment, resolve complex dependencies/CUDA/toolchains, optionally install & verify."""
        t0 = time.perf_counter()
        target = Path(target_dir).resolve()
        topo = detect_bus_topology(target)
        gpu = topo.get("gpu")
        storage = topo.get("storage_bus")

        env_info = {
            "os": f"{platform.system()} {platform.release()}",
            "python": sys.version.split()[0],
            "executable": sys.executable,
            "gpu": gpu,
            "torch_version": topo.get("torch_version"),
            "torch_cuda_available": topo.get("torch_cuda_available"),
            "storage_bus": storage,
            "package_managers": {
                pm: bool(shutil.which(pm))
                for pm in ("pip", "uv", "npm", "pnpm", "yarn", "conda", "winget", "choco", "cargo", "go", "dotnet", "mvn", "gradle")
            },
        }
        _emit(
            on_event,
            "configurate",
            "status",
            f"python={env_info['python']} gpu={(gpu or {}).get('name', 'none')} "
            f"torch_cuda={env_info['torch_cuda_available']} storage={(storage or {}).get('bus', 'unknown')}",
            t0,
            reasoning_mode,
        )

        # Gather requested + project dependencies
        spec_list = list(packages)
        spec_list.extend(_parse_requirements_file(target / "requirements.txt"))
        spec_list.extend(_parse_pyproject_deps(target / "pyproject.toml", include_optional=include_optional))

        checks: list[DependencyCheck] = []
        recommendations: list[str] = []
        env_updates: dict[str, str] = {}
        py = f'"{sys.executable}"'

        # Check CUDA alignment if NVIDIA GPU is present or CUDA explicitly requested
        if (gpu is not None or require_cuda) and not topo.get("torch_cuda_available"):
            idx_url = pip_index_url or "https://download.pytorch.org/whl/cu124"
            install_torch = f"{py} -m pip install --upgrade torch --index-url {idx_url}"
            cuda_status = "mismatch" if require_cuda else "advisory"
            checks.append(
                DependencyCheck(
                    name="torch[cuda]",
                    kind="cuda",
                    required="cuda_enabled" if require_cuda else "optional_acceleration",
                    installed=str(topo.get("torch_version") or "missing"),
                    status=cuda_status,
                    install_cmd=install_torch,
                    notes=f"GPU {gpu['name']} detected, but Python PyTorch has cuda=False (CPU build)." if gpu else "CUDA requested.",
                )
            )
            recommendations.append(f"Upgrade to CUDA PyTorch for full VRAM/PCIe DMA acceleration: {install_torch}")

        # Warn on slow SATA HDD paths
        if storage and storage.get("bus") == "SATA":
            recommendations.append(
                f"Target path {target} is on SATA ({storage.get('model')}); move save_dir/slabs to NVMe SSD for ~8x-11x I/O speed."
            )

        # Check OpenSSL/Git toolchain binary paths on Windows
        git_usr_bin = Path(r"C:\Program Files\Git\usr\bin")
        if os.name == "nt" and shutil.which("openssl") is None and (git_usr_bin / "openssl.exe").is_file():
            env_updates["PATH_APPEND"] = str(git_usr_bin)
            recommendations.append(f"Add '{git_usr_bin}' to PATH for TLS/openssl verification tests.")

        # Check Python packages
        seen_pkgs: set[str] = set()
        for raw_spec in spec_list:
            m = _REQ_SPEC_RE.match(raw_spec)
            if not m:
                continue
            name, constraint = m.group(1), m.group(2).strip()
            # Drop environment markers like `; python_version < ...` for simple parsing
            constraint_clean = constraint.split(";", 1)[0].strip()
            key = name.casefold()
            if key in seen_pkgs:
                continue
            seen_pkgs.add(key)
            inst_ver = _installed_pkg_version(name)
            extra_flags = (" " + " ".join(pip_args)) if pip_args else ""
            idx_flag = f" --index-url {pip_index_url}" if pip_index_url else ""
            cmd = f'{py} -m pip install "{raw_spec.split(";", 1)[0].strip()}"{idx_flag}{extra_flags}'
            if inst_ver is None:
                checks.append(DependencyCheck(name, "python_pkg", constraint_clean, "missing", "missing", cmd))
            elif not _check_spec_satisfied(inst_ver, constraint_clean):
                checks.append(
                    DependencyCheck(
                        name,
                        "python_pkg",
                        constraint_clean,
                        inst_ver,
                        "mismatch",
                        cmd,
                        notes=f"Installed {inst_ver} does not satisfy {constraint_clean}",
                    )
                )
            else:
                checks.append(DependencyCheck(name, "python_pkg", constraint_clean, inst_ver, "ok"))

        # Check binaries + auto-detected polyglot project toolchains
        req_binaries: list[str] = list(binaries)
        seen_bins: set[str] = {b.casefold() for b in req_binaries}

        def _req_bin(bname: str) -> None:
            if bname.casefold() not in seen_bins:
                seen_bins.add(bname.casefold())
                req_binaries.append(bname)

        # Audit Node / TypeScript / React package.json dependencies
        pkg_json_path = target / "package.json"
        if pkg_json_path.is_file():
            _req_bin("node")
            _req_bin("npm")
            try:
                pkg_data = json.loads(pkg_json_path.read_text(encoding="utf-8"))
            except Exception:
                pkg_data = {}
            node_deps = dict(pkg_data.get("dependencies") or {})
            if include_optional:
                node_deps.update(pkg_data.get("devDependencies") or {})
            nm_dir = target / "node_modules"
            for dep_name, ver_spec in node_deps.items():
                mod_pkg = nm_dir / Path(*dep_name.split("/")) / "package.json"
                inst_ver_js = None
                if mod_pkg.is_file():
                    try:
                        inst_ver_js = str(json.loads(mod_pkg.read_text(encoding="utf-8")).get("version") or "installed")
                    except Exception:
                        inst_ver_js = "installed"
                pm_cmd = f"npm install {dep_name}@{ver_spec}" if shutil.which("npm") else f"npm install {dep_name}"
                checks.append(
                    DependencyCheck(
                        name=dep_name,
                        kind="node_pkg",
                        required=str(ver_spec),
                        installed=inst_ver_js or "missing",
                        status="ok" if inst_ver_js else "missing",
                        install_cmd=pm_cmd if not inst_ver_js else "",
                    )
                )

        if (target / "Cargo.toml").is_file():
            _req_bin("cargo")
            _req_bin("rustc")
        if (target / "go.mod").is_file():
            _req_bin("go")
        if (target / "CMakeLists.txt").is_file():
            _req_bin("cmake")
            if os.name != "nt" and not (shutil.which("g++") or shutil.which("clang++")):
                _req_bin("g++")
        if (target / "pom.xml").is_file():
            _req_bin("java")
            _req_bin("mvn")
        elif (target / "build.gradle").is_file() or (target / "build.gradle.kts").is_file():
            _req_bin("java")
            _req_bin("gradle")
        if any(target.glob("*.csproj")) or any(target.glob("*.sln")):
            _req_bin("dotnet")

        for bin_name in req_binaries:
            found_path = shutil.which(bin_name)
            if not found_path and bin_name == "openssl" and (git_usr_bin / "openssl.exe").is_file():
                found_path = str(git_usr_bin / "openssl.exe")
            checks.append(
                DependencyCheck(
                    name=bin_name,
                    kind="binary",
                    required="available_on_path",
                    installed=found_path or "missing",
                    status="ok" if found_path else "missing",
                )
            )

        actions_taken: list[dict[str, Any]] = []
        if env_updates.get("PATH_APPEND") and apply:
            add_dir = env_updates["PATH_APPEND"]
            if add_dir not in os.environ.get("PATH", ""):
                os.environ["PATH"] = add_dir + os.pathsep + os.environ.get("PATH", "")
                actions_taken.append({"action": "env_path_append", "value": add_dir, "ok": True})

        if apply:
            for chk in checks:
                if chk.kind in ("python_pkg", "cuda", "node_pkg") and chk.status in ("missing", "mismatch") and chk.install_cmd:
                    _emit(on_event, "configurate", "status", f"Installing {chk.name}: {chk.install_cmd}", t0, reasoning_mode)
                    res = _run_step_cmd(chk.install_cmd, cwd=target, timeout_s=timeout_s)
                    actions_taken.append({"package": chk.name, **res})
                    if res["ok"] and verify:
                        importlib.invalidate_caches()
                        if chk.kind == "cuda":
                            chk.installed = str(_installed_pkg_version("torch") or "installed")
                            chk.status = "installed"
                        elif chk.kind == "node_pkg":
                            mod_pkg = target / "node_modules" / Path(*chk.name.split("/")) / "package.json"
                            if mod_pkg.is_file():
                                try:
                                    chk.installed = str(json.loads(mod_pkg.read_text(encoding="utf-8")).get("version") or "installed")
                                except Exception:
                                    chk.installed = "installed"
                                chk.status = "installed"
                            else:
                                chk.status = "failed"
                                chk.notes = "npm install exited 0 but package directory missing."
                        else:
                            new_ver = _installed_pkg_version(chk.name)
                            if new_ver and _check_spec_satisfied(new_ver, chk.required):
                                chk.installed = new_ver
                                chk.status = "installed"
                            else:
                                chk.status = "failed"
                                chk.notes = "Install completed but version check failed."
                    elif not res["ok"]:
                        chk.status = "failed"
                        chk.notes = (res["stderr"] or res["stdout"])[-300:]

        if use_llm_advisor and any(c.status in ("missing", "mismatch", "failed") for c in checks):
            try:
                unresolved = "\n".join(
                    f"- {c.name} ({c.kind}): status={c.status}, req={c.required}, installed={c.installed}"
                    for c in checks
                    if c.status != "ok"
                )
                adv = self.memory.ask(
                    f"Environment: {json.dumps(env_info, ensure_ascii=False)}\nUnresolved dependencies:\n{unresolved}\n"
                    "Provide exact commands and order to resolve these dependencies cleanly.",
                    reasoning_mode=reasoning_mode,
                    stream=stream,
                    use_cache=False,
                    on_think=on_think,
                    on_event=(lambda ev: on_event(ev) if (on_event and ev.stage != "done") else None),
                )
                if adv.get("answer"):
                    recommendations.append(adv["answer"])
            except Exception:
                pass

        has_failures = any(c.status == "failed" for c in checks)
        has_pending = any(c.status in ("missing", "mismatch") for c in checks)
        if apply:
            status = "partial" if (has_failures or has_pending) else "configured"
        else:
            status = "needs_action" if has_pending else "ready"

        self.memory.pipeline.record_turn(
            "assistant",
            f"Configurate {target.name}: status={status}, issues={sum(1 for c in checks if c.status not in ('ok', 'installed'))}",
        )
        if hasattr(self.memory, "_bump_mutation"):
            self.memory._bump_mutation()

        report = ConfigurateReport(
            target_dir=str(target),
            status=status,
            environment=env_info,
            checks=checks,
            actions_taken=actions_taken,
            env_updates=env_updates,
            recommendations=recommendations,
            wall_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
        out = report.to_dict()
        _emit(
            on_event,
            "done",
            "metrics",
            f"configurate_{status} checks={len(checks)} actions={len(actions_taken)} ({report.wall_ms:.0f}ms)",
            t0,
            reasoning_mode,
            {"result": out},
        )
        return out

    def _stream(self, fn: Callable[..., dict[str, Any]], *args: Any, **kwargs: Any) -> Iterator[ThinkingEvent]:
        events: queue.Queue[Any] = queue.Queue()
        errors: list[BaseException] = []

        def on_ev(ev: ThinkingEvent) -> None:
            events.put(ev)

        def worker() -> None:
            try:
                fn(*args, **kwargs, stream=True, on_event=on_ev)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)
            finally:
                events.put(_STREAM_DONE)

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        while True:
            item = events.get()
            if item is _STREAM_DONE:
                break
            yield item
        t.join()
        if errors:
            raise errors[0]

    def stream_deploy(self, target_dir: str | Path = ".", **kwargs: Any) -> Iterator[ThinkingEvent]:
        return self._stream(self.deploy, target_dir, **kwargs)

    def stream_configurate(self, target_dir: str | Path = ".", **kwargs: Any) -> Iterator[ThinkingEvent]:
        return self._stream(self.configurate, target_dir, **kwargs)
