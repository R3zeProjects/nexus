"""Проверка правил зависимостей между слоями пакета nexus_simple.

Правила:
  1. Домен (memory_core/, retrieval/, context/) не импортирует адаптеры
     (runtimes/, media/, distributed/, bpcn/) на уровне выполнения.
  2. contracts.py не импортирует ничего из пакета на уровне выполнения.
     Импорты под `if TYPE_CHECKING:` разрешены: они не выполняются.
  3. Домен не импортирует корневые фасады (memory.py, engine.py, cli.py,
     engine_rewriting.py): это дало бы цикл «фасад -> домен -> фасад».

`components` намеренно НЕ входит в список фасадов: это DI-слой, который на
уровне выполнения зависит только от contracts и чистых политик, а всё
относящееся к домену держит под TYPE_CHECKING. Цикла он не создаёт, и запрет
на него запретил бы домену пользоваться внедрением зависимостей.

Проверка статическая (AST), пакет не импортируется, поэтому работает
и на машине без опциональных зависимостей. Учитываются только импорты уровня
модуля: ленивый импорт внутри функции при загрузке модуля не выполняется.

Коды выхода:
  0 — нарушений нет;
  1 — найдены нарушения;
  2 — не удалось разобрать дерево.
"""

from __future__ import annotations

import ast
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "nexus_simple"

DOMAIN_PACKAGES = ("memory_core", "retrieval", "context")
ADAPTER_PACKAGES = ("runtimes", "media", "distributed", "bpcn")
FACADE_MODULES = ("memory", "engine", "cli", "engine_rewriting")
CONTRACTS_MODULE = "contracts"

EXIT_OK = 0
EXIT_VIOLATIONS = 1
EXIT_BROKEN = 2

@dataclass(frozen=True, slots=True)
class Violation:
    path: str
    line: int
    rule: str
    detail: str

def _is_type_checking_test(node: ast.expr) -> bool:
    """True для `if TYPE_CHECKING:` и `if typing.TYPE_CHECKING:`."""
    if isinstance(node, ast.Name):
        return node.id == "TYPE_CHECKING"
    if isinstance(node, ast.Attribute):
        return node.attr == "TYPE_CHECKING"
    return False

def _iter_module_level_nodes(body: list[ast.stmt]):
    """Обходит верхний уровень модуля, не заходя в тела функций и классов.

    Ленивый импорт внутри функции при импорте модуля не выполняется, поэтому
    границы слоёв он не нарушает. Проверяются импорты, которые срабатывают
    при загрузке самого модуля, включая конструкции try/except и if.
    """
    for node in body:
        yield node
        if isinstance(node, (ast.If, ast.Try)):
            yield from _iter_module_level_nodes(node.body)
            yield from _iter_module_level_nodes(node.orelse)
            for handler in getattr(node, "handlers", []):
                yield from _iter_module_level_nodes(handler.body)
            yield from _iter_module_level_nodes(getattr(node, "finalbody", []))

def _runtime_imports(tree: ast.Module) -> list[tuple[int, str, int]]:
    """Собирает импорты уровня модуля: (line, module, level).

    Импорты внутри `if TYPE_CHECKING:` пропускаются целиком: они не выполняются.
    Импорты внутри функций тоже не попадают в результат — они ленивые.
    """
    skipped: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and _is_type_checking_test(node.test):
            for child in ast.walk(node):
                line = getattr(child, "lineno", None)
                if line is not None:
                    skipped.add(line)

    found: list[tuple[int, str, int]] = []
    for node in _iter_module_level_nodes(tree.body):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if node.lineno in skipped:
            continue
        if isinstance(node, ast.ImportFrom):
            found.append((node.lineno, node.module or "", node.level))
        else:
            for alias in node.names:
                found.append((node.lineno, alias.name, 0))
    return found

def _resolve_relative(package_relative: Path, module: str, level: int) -> str:
    """Разрешает относительный импорт в путь внутри пакета.

    `package_relative` — путь файла относительно каталога nexus_simple.
    level=1 — текущий пакет, level=2 — на уровень выше и так далее.
    """
    if level == 0:
        return module
    parts = list(package_relative.with_suffix("").parts)
    base = parts[: max(0, len(parts) - level)]
    if module:
        base.extend(module.split("."))
    return ".".join(base)

def _domain_package(package_relative: Path) -> str | None:
    """Имя доменного подпакета для файла внутри nexus_simple, иначе None."""
    parts = package_relative.parts
    if len(parts) >= 2 and parts[0] in DOMAIN_PACKAGES:
        return parts[0]
    return None

def check_file(path: Path) -> list[Violation]:
    relative = path.relative_to(ROOT)
    package_relative = path.relative_to(PACKAGE)
    try:
        source = path.read_text(encoding="utf-8")
    except OSError as exc:
        return [Violation(str(relative), 0, "read", f"не читается: {exc}")]
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [Violation(str(relative), exc.lineno or 0, "parse", f"синтаксис: {exc.msg}")]

    violations: list[Violation] = []
    top_level_name = package_relative.parts[0] if len(package_relative.parts) > 1 else package_relative.stem
    domain = _domain_package(package_relative)

    for line, module, level in _runtime_imports(tree):
        if level > 0:
            resolved = _resolve_relative(package_relative, module, level)
        elif module.startswith("nexus_simple."):
            resolved = module[len("nexus_simple."):]
        else:
            continue

        head = resolved.split(".")[0]

        if top_level_name == CONTRACTS_MODULE:
            violations.append(
                Violation(str(relative), line, "contracts-is-leaf",
                          f"contracts.py импортирует {resolved!r} в рантайме")
            )
            continue

        if domain is not None:
            if head in ADAPTER_PACKAGES:
                violations.append(
                    Violation(str(relative), line, "domain-not-to-adapters",
                              f"{domain}/ импортирует адаптер {resolved!r}")
                )
            elif head in FACADE_MODULES:
                violations.append(
                    Violation(str(relative), line, "domain-not-to-facades",
                              f"{domain}/ импортирует фасад {resolved!r} (цикл)")
                )
    return violations

def main() -> int:
    if not PACKAGE.is_dir():
        print(f"НЕ НАЙДЕН пакет {PACKAGE}", file=sys.stderr)
        return EXIT_BROKEN

    violations: list[Violation] = []
    for path in sorted(PACKAGE.rglob("*.py")):
        if "native" in path.parts or "vendor" in path.parts:
            continue
        violations.extend(check_file(path))

    if violations:
        print("Нарушены правила зависимостей:", file=sys.stderr)
        for item in violations:
            print(f"  {item.path}:{item.line}  [{item.rule}]  {item.detail}", file=sys.stderr)
        print(f"\nВсего нарушений: {len(violations)}", file=sys.stderr)
        return EXIT_VIOLATIONS

    print("OK: правила зависимостей между слоями соблюдены.")
    return EXIT_OK

if __name__ == "__main__":
    sys.exit(main())
