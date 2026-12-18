"""Сверка публичного API с документом тиров стабильности.

Читает __all__ из nexus_simple/__init__.py статически (без импорта пакета)
и выполняет две проверки:

  1. Прямая: каждый символ из __all__ упомянут в docs/STABILITY.md как `имя`.
  2. Обратная: каждая строка таблицы в документе ссылается только на символы,
     которые действительно есть в __all__. Так документ не может обещать
     Beta-контракт для того, чего нет в публичном API.

Коды выхода:
  0 — обе проверки пройдены;
  1 — есть символы из __all__ без записи в документе;
  2 — не удалось разобрать структуру (нет файла, нет __all__);
  3 — документ обещает символы, которых нет в __all__.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INIT_PATH = ROOT / "src" / "nexus_simple" / "__init__.py"
DOC_PATH = ROOT / "docs" / "STABILITY.md"

EXIT_OK = 0
EXIT_MISSING = 1
EXIT_BROKEN = 2
EXIT_EXTRA = 3

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TICKED = re.compile(r"`([^`]+)`")

def extract_all(init_path: Path) -> list[str] | None:
    """Возвращает список имён из __all__ или None, если разбор невозможен."""
    if not init_path.is_file():
        return None
    try:
        source = init_path.read_text(encoding="utf-8")
    except OSError:
        return None
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None

    found: list[str] | None = None
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        names = [t.id for t in targets if isinstance(t, ast.Name)]
        if "__all__" not in names:
            continue
        value = node.value
        if value is None:
            continue
        try:
            literal = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return None
        if isinstance(literal, (list, tuple)):
            found = [str(item) for item in literal]
        else:
            return None
    return found

def read_doc(doc_path: Path) -> str | None:
    """Возвращает текст документа или None, если он недоступен."""
    if not doc_path.is_file():
        return None
    try:
        return doc_path.read_text(encoding="utf-8")
    except OSError:
        return None

def is_documented(doc_text: str, name: str) -> bool:
    """Символ считается задокументированным, если он встречается как `name`."""
    return f"`{name}`" in doc_text

def table_symbols(doc_text: str) -> set[str]:
    """Собирает имена символов из первой колонки markdown-таблицы.

    Берутся только строки, начинающиеся с '|'. Из первого столбца извлекаются
    все `идентификаторы` в обратных кавычках; всё, что не является валидным
    идентификатором Python (например команды запуска), пропускается.
    """
    symbols: set[str] = set()
    for line in doc_text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = stripped.split("|")
        if len(cells) < 3:
            continue
        first_column = cells[1]
        for candidate in _TICKED.findall(first_column):
            cleaned = candidate.strip()
            if _IDENTIFIER.match(cleaned):
                symbols.add(cleaned)
    return symbols

def main() -> int:
    public_names = extract_all(INIT_PATH)
    if public_names is None:
        print(
            f"НЕ НАЙДЕН ИЛИ НЕ РАЗОБРАН {INIT_PATH.relative_to(ROOT)}. "
            "Проверьте, что файл существует и содержит __all__ со списком строк.",
            file=sys.stderr,
        )
        return EXIT_BROKEN

    if not public_names:
        print(
            "Список __all__ пуст. Сверять нечего: добавьте публичные символы "
            "или исправьте извлечение.",
            file=sys.stderr,
        )
        return EXIT_BROKEN

    doc_text = read_doc(DOC_PATH)
    if doc_text is None:
        print(
            f"НЕ НАЙДЕН {DOC_PATH.relative_to(ROOT)}. Создайте документ тиров "
            "стабильности по шаблону из docs/ARCHITECTURE.md.",
            file=sys.stderr,
        )
        return EXIT_BROKEN

    public_set = set(public_names)
    missing = [name for name in public_names if not is_documented(doc_text, name)]
    extra = sorted(table_symbols(doc_text) - public_set)

    failed = False
    if missing:
        failed = True
        print("Не задокументированы тиры для символов:", file=sys.stderr)
        for name in missing:
            print(f"  - {name}", file=sys.stderr)
        print(
            "Добавьте строку в таблицу docs/STABILITY.md с именем в обратных "
            "кавычках и укажите тир: Stable, Beta или Experimental.",
            file=sys.stderr,
        )

    if extra:
        failed = True
        print("Документ обещает символы, которых нет в __all__:", file=sys.stderr)
        for name in extra:
            print(f"  - {name}", file=sys.stderr)
        print(
            "Либо добавьте символ в __all__ пакета, либо уберите его из таблицы "
            "docs/STABILITY.md, либо исправьте имя.",
            file=sys.stderr,
        )

    if failed:
        return EXIT_MISSING if missing and not extra else (EXIT_EXTRA if extra and not missing else EXIT_MISSING)

    print(f"OK: {len(public_names)} символов покрыты тирами стабильности.")
    return EXIT_OK

if __name__ == "__main__":
    sys.exit(main())
