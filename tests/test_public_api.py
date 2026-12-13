"""Контрактные тесты публичного API.

Проверяют то, что нельзя увидеть в обычных функциональных тестах:
полноту `__all__`, отсутствие тяжёлых зависимостей на пути импорта
и работоспособность скриптов-стражей из `scripts/`.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import nexus_simple
from nexus_simple import __all__ as public_all
from nexus_simple import __version__

def test_version_is_pep440_like():
    parts = __version__.split(".")
    assert len(parts) >= 3
    assert all(part.isdigit() for part in parts[:3])

def test_all_has_no_duplicates():
    assert len(public_all) == len(set(public_all))
    assert public_all, "пустой __all__ означает, что публичного API нет"

def test_every_name_is_resolvable():
    """Каждое имя либо уже атрибут модуля, либо объявлено ленивым.

    Ленивые имена требуют PyTorch, поэтому проверяется их регистрация в
    `_LAZY_RUNTIME_EXPORTS`, а не фактическая загрузка.
    """
    lazy = getattr(nexus_simple, "_LAZY_RUNTIME_EXPORTS", frozenset())
    missing = []
    for name in public_all:
        if name in lazy:
            continue
        if not hasattr(nexus_simple, name):
            missing.append(name)
    assert not missing, f"объявлены в __all__, но недоступны: {missing}"

def test_lazy_exports_are_declared_in_all():
    """Ленивый экспорт без записи в __all__ — это скрытый публичный символ."""
    lazy = getattr(nexus_simple, "_LAZY_RUNTIME_EXPORTS", frozenset())
    orphaned = sorted(set(lazy) - set(public_all))
    assert not orphaned, f"ленивые экспорты вне __all__: {orphaned}"

def test_import_does_not_pull_torch():
    """Импорт пакета обязан оставаться лёгким: PyTorch не должен грузиться.

    Регресс из `[0.1.0]` был возвращён в `memory_core/neural.py` и
    `memory_core/session.py`; исправлен ленивым импортом `NeuralRouter`
    внутри `Session.__init__`. Тест держит это состояние.
    """
    code = "import sys; import nexus_simple; assert 'torch' not in sys.modules, 'torch imported eagerly'"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr

def test_neural_router_is_lazy():
    """`memory_core.neural` не должен попадать в sys.modules при импорте пакета."""
    code = (
        "import sys; import nexus_simple; "
        "assert 'nexus_simple.memory_core.neural' not in sys.modules, 'neural imported eagerly'"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr

def test_stability_coverage_script_passes(repo_root: Path):
    result = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "check_stability_coverage.py")],
        capture_output=True,
        text=True,
        cwd=repo_root,
    )
    assert result.returncode == 0, result.stdout + result.stderr

def test_import_boundaries_script_passes(repo_root: Path):
    script = repo_root / "scripts" / "check_import_boundaries.py"
    if not script.is_file():
        pytest.skip("скрипт проверки границ ещё не добавлен")
    result = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        cwd=repo_root,
    )
    assert result.returncode == 0, result.stdout + result.stderr

def test_legacy_shim_returns_same_class():
    """Старый путь импорта обязан отдавать тот же объект, а не копию."""
    from nexus_simple.memory_core.store import FactStore as new_path
    from nexus_simple.store import FactStore as old_path

    assert old_path is new_path
