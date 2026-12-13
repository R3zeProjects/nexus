"""Общие фикстуры и пути для всего набора тестов.

Пакет импортируется из корня репозитория без установки: тесты должны
работать и на чистой машине после `git clone`, и в CI после `pip install -e .`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Корень репозитория: от него строятся пути к скриптам и документам."""
    return ROOT

@pytest.fixture
def memory_factory(tmp_path):
    """Фабрика NexusMemory с офлайн-эмбеддером и без BPCN.

    Возвращает вызываемый объект, чтобы один тест мог создать несколько
    независимых хранилищ в разных подкаталогах tmp_path.
    """
    from nexus_simple import NexusMemory

    created = []

    def factory(name: str = "mem", **overrides):
        options = {
            "save_dir": tmp_path / name,
            "embed_provider": "hash_offline",
            "use_bpcn": False,
            "literal_fact_reply": True,
        }
        options.update(overrides)
        mem = NexusMemory(**options)
        created.append(mem)
        return mem

    yield factory

    for mem in reversed(created):
        mem.close()

@pytest.fixture
def quiet_hash_memory(tmp_path):
    """Одиночный экземпляр NexusMemory для простых сценариев."""
    from nexus_simple import NexusMemory

    mem = NexusMemory(
        save_dir=tmp_path / "quiet",
        embed_provider="hash_offline",
        use_bpcn=False,
        literal_fact_reply=True,
    )
    try:
        yield mem
    finally:
        mem.close()
