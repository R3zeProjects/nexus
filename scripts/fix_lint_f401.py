"""Точечная правка 27 находок F401: реэкспорты закрепляются, мусор удаляется.

Ключевое правило: `from x import y as y` ruff считает намеренным реэкспортом
и не помечает как unused. Обычный `from x import y` без использования —
помечает. Поэтому публичные перевыставления сохраняются формой `as`, а
удаляется только то, для чего поиск по репозиторию не нашёл потребителей.

Каждая замена проверяется на уникальность: скрипт либо применяет всё
целиком, либо падает до записи. В пакет не входит, запускается вручную.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

class FixError(RuntimeError):
    """Замена не нашла ровно одно вхождение — файл не изменён."""

def replace_once(text: str, old: str, new: str, *, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise FixError(f"{label}: ожидалось 1 вхождение, найдено {count}")
    return text.replace(old, new, 1)

def replace_all(text: str, old: str, new: str, *, expected: int, label: str) -> str:
    count = text.count(old)
    if count != expected:
        raise FixError(f"{label}: ожидалось {expected} вхождений, найдено {count}")
    return text.replace(old, new)

def fix_memory(path: Path) -> str:
    """`chunk_text` перевыставляется через `nexus_simple/__init__.py`."""
    text = path.read_text(encoding="utf-8")
    return replace_once(
        text,
        "from .context.chunking import chunk_text\n",
        "from .context.chunking import chunk_text as chunk_text\n",
        label="memory.py: реэкспорт chunk_text",
    )

def fix_vector_store(path: Path) -> str:
    """Публичные эмбеддеры и `_token_hashes` остаются доступны по старому пути."""
    text = path.read_text(encoding="utf-8")
    text = replace_once(
        text,
        "from .embeddings import (EmbedderConfig, BaseEmbedder, OpenAIHTTPEmbedder,\n"
        "                         SentenceTransformersEmbedder, HashOfflineEmbedder, CallableEmbedder,\n"
        "                         create_embedder, _token_hashes, _normalize_vec)\n"
        "from .vector_codec import _BLOB_MAGIC, _MAX_PACKED_RAW, _encode_sqlite_blob, _decode_sqlite_blob\n",
        "from .embeddings import (EmbedderConfig, BaseEmbedder, OpenAIHTTPEmbedder as OpenAIHTTPEmbedder,\n"
        "                         SentenceTransformersEmbedder as SentenceTransformersEmbedder,\n"
        "                         HashOfflineEmbedder as HashOfflineEmbedder,\n"
        "                         CallableEmbedder as CallableEmbedder,\n"
        "                         create_embedder, _token_hashes as _token_hashes)\n"
        "from .vector_codec import _encode_sqlite_blob, _decode_sqlite_blob\n",
        label="vector_store.py: реэкспорты эмбеддеров",
    )
    # Два локальных импорта faiss (12 пробелов отступа) проверяют доступность
    # пакета перед вызовом _r3.faiss_index; это намеренно, как и на строке 115,
    # где noqa уже стоит.
    return replace_all(
        text,
        "            import faiss\n",
        "            import faiss  # noqa: F401\n",
        expected=2,
        label="vector_store.py: noqa для проверки faiss",
    )

def fix_bridge(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    return replace_once(
        text,
        "from collections import OrderedDict\n",
        "",
        label="bridge.py: неиспользуемый OrderedDict",
    )

def fix_fusion(path: Path) -> str:
    """`F.` в модуле не встречается: используется только `nn.`."""
    text = path.read_text(encoding="utf-8")
    return replace_once(
        text,
        "from torch.nn import functional as F\n",
        "",
        label="fusion.py: неиспользуемый torch.nn.functional",
    )

def fix_qa(path: Path) -> str:
    """`ContextAdapter` используется, `encode_values` — нет."""
    text = path.read_text(encoding="utf-8")
    return replace_once(
        text,
        "from .fusion import ContextAdapter,encode_values\n",
        "from .fusion import ContextAdapter\n",
        label="qa.py: неиспользуемый encode_values",
    )

def fix_diffusion(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    return replace_once(
        text,
        "    clamp,\n    fbm2d,\n    parse_color,\n",
        "    clamp,\n    parse_color,\n",
        label="diffusion.py: неиспользуемый fbm2d",
    )

def fix_bus_io(path: Path) -> str:
    """Ни `@dataclass`, ни `field()`, ни `Callable[...]` в модуле не встречаются."""
    text = path.read_text(encoding="utf-8")
    text = replace_once(
        text,
        "from dataclasses import dataclass, field\n",
        "",
        label="bus_io.py: неиспользуемые dataclass/field",
    )
    return replace_once(
        text,
        "from typing import Any, Callable, Iterator, Sequence\n",
        "from typing import Any, Iterator, Sequence\n",
        label="bus_io.py: неиспользуемый Callable",
    )

def fix_inference_3gb(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    return replace_once(
        text,
        "from dataclasses import dataclass, field\n",
        "from dataclasses import dataclass\n",
        label="inference_3gb.py: неиспользуемый field",
    )

def fix_ops_modes(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    return replace_once(
        text,
        "import shlex\n",
        "",
        label="ops_modes.py: неиспользуемый shlex",
    )

def fix_titan(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    return replace_once(
        text,
        "from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple\n",
        "from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple\n",
        label="titan_120b.py: неиспользуемый Iterable",
    )

def fix_weight_compression(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    return replace_once(
        text,
        "import sys\nfrom pathlib import Path\n",
        "from pathlib import Path\n",
        label="weight_compression.py: неиспользуемый sys",
    )

def fix_test_distributed(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    return replace_once(
        text,
        "from unittest.mock import patch\n",
        "",
        label="test_distributed_integration.py: неиспользуемый patch",
    )

def fix_test_integrations(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    return replace_once(
        text,
        "from nexus_simple.bpcn.compressed import load_state\n",
        "",
        label="test_integrations.py: неиспользуемый load_state",
    )

def fix_test_packed(path: Path) -> str:
    """`pack` не используется только в profile-тесте; в двух других методах он нужен.

    Поэтому якорь — имя метода: строка `from nexus_simple import pack, profile`
    встречается трижды и замену по ней делать нельзя.
    """
    text = path.read_text(encoding="utf-8")
    return replace_once(
        text,
        "    def test_v017_fp8_e4m3_profile_and_accuracy(self):\n"
        "        from nexus_simple import pack, profile\n",
        "    def test_v017_fp8_e4m3_profile_and_accuracy(self):\n"
        "        from nexus_simple import profile\n",
        label="test_packed_layers.py: неиспользуемый pack в profile-тесте",
    )

def fix_test_retrieval(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    return replace_once(
        text,
        "        import io\n        import json\n",
        "        import json\n",
        label="test_retrieval.py: неиспользуемый io",
    )

def fix_test_tiered(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    return replace_once(
        text,
        "import sys\n",
        "",
        label="test_tiered_hot_cold_and_modes.py: неиспользуемый sys",
    )

def main() -> int:
    targets = [
        (ROOT / "src" / "nexus_simple" / "memory.py", fix_memory),
        (ROOT / "src" / "nexus_simple" / "retrieval" / "vector_store.py", fix_vector_store),
        (ROOT / "src" / "nexus_simple" / "bpcn" / "bridge.py", fix_bridge),
        (ROOT / "src" / "nexus_simple" / "bpcn" / "fusion.py", fix_fusion),
        (ROOT / "src" / "nexus_simple" / "bpcn" / "qa.py", fix_qa),
        (ROOT / "src" / "nexus_simple" / "media" / "diffusion.py", fix_diffusion),
        (ROOT / "src" / "nexus_simple" / "runtimes" / "bus_io.py", fix_bus_io),
        (ROOT / "src" / "nexus_simple" / "runtimes" / "inference_3gb.py", fix_inference_3gb),
        (ROOT / "src" / "nexus_simple" / "runtimes" / "ops_modes.py", fix_ops_modes),
        (ROOT / "src" / "nexus_simple" / "runtimes" / "titan_120b.py", fix_titan),
        (ROOT / "src" / "nexus_simple" / "runtimes" / "weight_compression.py", fix_weight_compression),
        (ROOT / "tests" / "test_distributed_integration.py", fix_test_distributed),
        (ROOT / "tests" / "test_integrations.py", fix_test_integrations),
        (ROOT / "tests" / "test_packed_layers.py", fix_test_packed),
        (ROOT / "tests" / "test_retrieval.py", fix_test_retrieval),
        (ROOT / "tests" / "test_tiered_hot_cold_and_modes.py", fix_test_tiered),
    ]
    staged: list[tuple[Path, str]] = []
    for path, fixer in targets:
        try:
            updated = fixer(path)
        except FixError as exc:
            print(f"ОТМЕНА: {exc}", file=sys.stderr)
            return 1
        if updated != path.read_text(encoding="utf-8"):
            staged.append((path, updated))
        else:
            print(f"без изменений: {path.relative_to(ROOT)}")

    for path, updated in staged:
        path.write_text(updated, encoding="utf-8", newline="\n")
        print(f"записан: {path.relative_to(ROOT)}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
