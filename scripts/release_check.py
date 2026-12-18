"""Предрелизная проверка репозитория.

Проверяет:
  1. Чистое рабочее дерево git.
  2. Совпадение версии в pyproject.toml и в nexus_simple/__init__.py.
  3. Наличие секции версии в CHANGELOG.md.
  4. Наличие SECURITY.md и docs/STABILITY.md.
  5. Прохождение сверки тиров стабильности.
  6. Совпадение тега git с версией (если тег передан).

Коды выхода:
  0 — всё в порядке;
  1 — есть провалы проверок;
  2 — проверку невозможно выполнить (нет git, нет файлов).
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = ROOT / "pyproject.toml"
INIT_PATH = ROOT / "src" / "nexus_simple" / "__init__.py"
CHANGELOG = ROOT / "CHANGELOG.md"
SECURITY = ROOT / "SECURITY.md"
STABILITY = ROOT / "docs" / "STABILITY.md"
COVERAGE_SCRIPT = ROOT / "scripts" / "check_stability_coverage.py"

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_BROKEN = 2


def run_git(args: list[str]) -> tuple[int, str]:
    """Выполняет git-команду и возвращает код и вывод."""
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return 127, "git не найден"
    output = (completed.stdout or "") + (completed.stderr or "")
    return completed.returncode, output.strip()


def read_text(path: Path) -> str | None:
    """Читает файл или возвращает None."""
    if not path.is_file():
        return None
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


def version_from_pyproject(text: str) -> str | None:
    """Извлекает version из секции [project] или [tool.poetry]."""
    try:
        import tomllib  # Python 3.11+
    except ModuleNotFoundError:
        tomllib = None

    if tomllib is not None:
        try:
            data = tomllib.loads(text)
        except Exception:
            data = None
        if isinstance(data, dict):
            project = data.get("project")
            if isinstance(project, dict):
                version = project.get("version")
                if isinstance(version, str):
                    return version
            tool = data.get("tool")
            if isinstance(tool, dict):
                poetry = tool.get("poetry")
                if isinstance(poetry, dict):
                    version = poetry.get("version")
                    if isinstance(version, str):
                        return version

    match = re.search(r'^\s*version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if match:
        return match.group(1)
    return None


def version_from_init(text: str) -> str | None:
    """Извлекает __version__ из исходника пакета."""
    match = re.search(r'^__version__\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if match:
        return match.group(1)
    match = re.search(r"^__version__\s*=\s*'([^']+)'", text, re.MULTILINE)
    if match:
        return match.group(1)
    return None


def check_clean_tree() -> tuple[bool, str]:
    """Рабочее дерево должно быть чистым."""
    code, output = run_git(["status", "--porcelain"])
    if code == 127:
        return False, "git недоступен, проверка чистоты дерева пропущена"
    if code != 0:
        return False, f"git status вернул код {code}: {output}"
    if output:
        return False, f"рабочее дерево содержит изменения:\n{output}"
    return True, "рабочее дерево чистое"


def check_versions() -> tuple[bool, str]:
    """Версии в pyproject и __init__ должны совпадать."""
    pyproject_text = read_text(PYPROJECT)
    if pyproject_text is None:
        return False, "не найден pyproject.toml"
    init_text = read_text(INIT_PATH)
    if init_text is None:
        return False, f"не найден {INIT_PATH.relative_to(ROOT)}"

    v_project = version_from_pyproject(pyproject_text)
    v_init = version_from_init(init_text)

    if v_project is None:
        return False, "не удалось прочитать version из pyproject.toml"
    if v_init is None:
        return False, "не удалось прочитать __version__ из пакета"
    if v_project != v_init:
        return False, f"расхождение версий: pyproject {v_project}, пакет {v_init}"
    return True, f"версия совпадает: {v_project}"


def check_changelog(version: str | None) -> tuple[bool, str]:
    """В CHANGELOG должна быть секция с текущей версией."""
    text = read_text(CHANGELOG)
    if text is None:
        return False, "не найден CHANGELOG.md"
    if not text.strip():
        return False, "CHANGELOG.md пуст"
    if version is None:
        return True, "CHANGELOG.md существует, версия для сверки не определена"
    if version in text:
        return True, f"CHANGELOG.md содержит версию {version}"
    return False, f"CHANGELOG.md не содержит секцию версии {version}"


def check_required_files() -> tuple[bool, str]:
    """Обязательные файлы политики должны существовать."""
    missing = [
        str(path.relative_to(ROOT))
        for path in (SECURITY, STABILITY)
        if not path.is_file()
    ]
    if missing:
        return False, "отсутствуют обязательные файлы: " + ", ".join(missing)
    return True, "SECURITY.md и docs/STABILITY.md на месте"


def check_stability() -> tuple[bool, str]:
    """Запускает сверку тиров стабильности."""
    if not COVERAGE_SCRIPT.is_file():
        return False, f"не найден {COVERAGE_SCRIPT.relative_to(ROOT)}"
    try:
        completed = subprocess.run(
            [sys.executable, str(COVERAGE_SCRIPT)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as error:
        return False, f"не удалось запустить сверку тиров: {error}"
    output = ((completed.stdout or "") + (completed.stderr or "")).strip()
    if completed.returncode != 0:
        return False, f"сверка тиров вернула код {completed.returncode}: {output}"
    return True, output or "сверка тиров пройдена"


def check_tag(tag: str | None, version: str | None) -> tuple[bool, str]:
    """Тег вида vX.Y.Z должен совпадать с версией пакета."""
    if not tag:
        return True, "тег не передан, сверка тега пропущена"
    if version is None:
        return False, "версия не определена, сверка тега невозможна"
    expected = f"v{version}"
    if tag != expected:
        return False, f"тег {tag} не совпадает с ожидаемым {expected}"
    return True, f"тег совпадает: {tag}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Предрелизная проверка nexus")
    parser.add_argument("--tag", default=None, help="тег релиза, например v0.6.8")
    args = parser.parse_args()

    pyproject_text = read_text(PYPROJECT)
    init_text = read_text(INIT_PATH)
    version = version_from_pyproject(pyproject_text) if pyproject_text else None
    if version is None and init_text is not None:
        version = version_from_init(init_text)

    checks = [
        ("чистое дерево", *check_clean_tree()),
        ("версии", *check_versions()),
        ("CHANGELOG", *check_changelog(version)),
        ("обязательные файлы", *check_required_files()),
        ("тиры стабильности", *check_stability()),
        ("тег", *check_tag(args.tag, version)),
    ]

    failed = 0
    for title, ok, message in checks:
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {title}: {message}")
        if not ok:
            failed += 1

    if failed:
        print(f"\nПровалено проверок: {failed}. Исправьте и запустите снова.")
        return EXIT_FAIL

    print("\nВсе проверки пройдены. Релиз можно готовить.")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
