"""Проверка и запуск локальной Nexus Studio из установленного wheel без автозагрузки зависимостей."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import re
import shutil
import socket
import subprocess
import sys
from importlib import metadata
from pathlib import Path

# The studio extra of nexus_simple 0.7.4 and 0.8.41. Import names differ from distribution names.
EXTRAS = (("numpy", "1.24", "numpy"), ("Pillow", "10.0", "PIL.Image"), ("scipy", "1.11", "scipy"))


def execute(args):
    """Use only the selected interpreter, not a local clone, PYTHONPATH or an unrelated nexus on PATH."""
    command = [sys.executable, "-IB", "-X", "utf8", *args]
    if os.name == "nt":
        return subprocess.call(command)
    os.execv(sys.executable, command)


def status(name, floor, module):
    item = {"name": name, "minimum": floor, "version": None, "status": "missing"}
    try:
        version = item["version"] = metadata.version(name)
    except metadata.PackageNotFoundError:
        return item
    # Compare stable numeric releases only. Don't guess compatibility of pre-releases.
    if not re.fullmatch(r"\d+\.\d+(?:\.\d+)*(?:\.post\d+)?(?:\+[\w.-]+)?", version):
        item["status"] = "unverified_version"
    elif tuple(map(int, re.match(r"\d+\.\d+", version)[0].split("."))) < tuple(map(int, floor.split("."))):
        item["status"] = "outdated"
    else:
        try:
            importlib.import_module(module)
            item["status"] = "ok"
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            item.update(status="import_failed", error=str(exc))
    return item


def preflight():
    report = {"ready": False, "version": None, "dependencies": []}
    try:
        dist = metadata.distribution("nexus_simple")
    except metadata.PackageNotFoundError:
        return dict(report, reason="wheel_not_installed")
    report["version"] = dist.version
    package = Path(dist.locate_file("nexus_studio")).resolve()
    spec = importlib.util.find_spec("nexus_studio")
    if (
        spec is None
        or not spec.origin
        or Path(spec.origin).resolve() != package / "__init__.py"
        or not (package / "__main__.py").is_file()
    ):
        return dict(report, reason="studio_not_in_wheel")
    deps = report["dependencies"] = [status(*extra) for extra in EXTRAS]
    if any(d["status"] != "ok" for d in deps):
        installable = [d for d in deps if d["status"] in {"missing", "outdated"}]
        if installable:
            command = "python -m pip install"
            if importlib.util.find_spec("pip") is None:
                if shutil.which("uv"):
                    command = 'uv pip install --python "' + sys.executable + '"'
                else:
                    report["pip_missing"] = True
            report["suggestion"] = command + "".join(f' "{d["name"]}>={d["minimum"]}"' for d in installable)
        return dict(report, reason="studio_dependencies")
    try:
        entry = importlib.import_module("nexus_studio.__main__")
        if not callable(getattr(entry, "main", None)):
            return dict(report, reason="studio_entry_missing")
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        return dict(report, reason="studio_import_failed", error=str(exc))
    return dict(report, ready=True)


def explain(report):
    if report["ready"]:
        return f"Nexus {report['version']}: Studio готова к запуску на 127.0.0.1."
    reasons = {
        "wheel_not_installed": "Установите доверенный wheel nexus_simple в выбранное окружение.",
        "studio_not_in_wheel": "Проверьте установку wheel: не найдена соответствующая ему Nexus Studio.",
        "studio_entry_missing": "Точка входа Studio не поддерживается.",
        "studio_import_failed": "Не удалось импортировать Studio из установленного пакета.",
        "studio_dependencies": "Проверьте зависимости Studio в этом окружении:",
    }
    lines = [reasons[report["reason"]]]
    if "error" in report:
        lines.append(report["error"])
    for dep in report["dependencies"]:
        if dep["status"] != "ok":
            current = dep["version"] or "не установлен"
            lines.append(f"{dep['name']}>={dep['minimum']}: {current} ({dep['status']})")
            if "error" in dep:
                lines.append(dep["error"])
    if report.get("pip_missing"):
        lines.append("Сначала подключите pip в это окружение.")
    if "suggestion" in report:
        lines.append(report["suggestion"])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--check", action="store_true", help="Проверить wheel и импорты без запуска сервера")
    parser.add_argument("--json", action="store_true", help="Машиночитаемый результат --check")
    parser.add_argument("--port", type=int, default=8765, help="Порт 127.0.0.1 (по умолчанию 8765)")
    parser.add_argument("--workspace", type=Path, default=Path.cwd(), help="Существующая папка проекта")
    parser.add_argument("--data-dir", type=Path, help="Данные Studio (по умолчанию ~/.nexus_titan_a/studio)")
    parser.add_argument("--no-browser", action="store_true", help="Не открывать окно браузера")
    args = parser.parse_args(argv)
    if args.json and not args.check:
        parser.error("--json требует --check")
    if not 1 <= args.port <= 65535:
        parser.error("--port: допустимы значения от 1 до 65535")
    workspace = args.workspace.expanduser().resolve()
    data = (args.data_dir or Path.home() / ".nexus_titan_a" / "studio").expanduser().resolve()
    if not workspace.is_dir():
        parser.error("--workspace: укажите существующую папку")
    if data.exists() and not data.is_dir():
        parser.error("--data-dir: ожидается путь к папке")

    report = preflight()
    if args.json:
        print(json.dumps(report, sort_keys=True))
    elif not report["ready"]:
        print(explain(report), file=sys.stderr)
    elif args.check:
        print(explain(report))
    if args.check or not report["ready"]:
        return 0 if report["ready"] else 1

    # Don't create user configuration for a port already known to be unavailable.
    try:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", args.port))
    except OSError as exc:
        print(f"Порт {args.port} недоступен: {exc}. Укажите другой --port.", file=sys.stderr)
        return 1
    command = [
        "-m",
        "nexus_studio",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--workspace",
        str(workspace),
        "--data-dir",
        str(data),
    ]
    if args.no_browser:
        command.append("--no-browser")
    return execute(command)


if __name__ == "__main__":
    try:
        if not sys.flags.isolated or not sys.flags.dont_write_bytecode:
            raise SystemExit(execute([str(Path(__file__).resolve()), *sys.argv[1:]]))
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
