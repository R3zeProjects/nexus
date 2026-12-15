# T-F05-S03. Поиск по предложениям (опционально)

В рабочей ветке Titan это отдельный индекс в RAM. Он возвращает исходные
предложения, а не сгенерированный ответ. Штатный `EvidenceIndex` не заменён.
Версия пакета общая с базой; проверяйте SHA, а не только `0.8.39`.

## Явное подключение

```python
from functools import partial
from nexus_f05 import BM25Evidence
from nexus_simple import ComponentFactories, NexusMemory

evidence = partial(BM25Evidence, backend="fallback", order="stable", scorer="auto")
with NexusMemory(components=ComponentFactories(evidence=evidence),
                 use_vector_db=False, use_bpcn=False) as memory:
    memory.ingest_many(["Маяк белый. Восточный берег.", "Фонарь зелёный."])
    print(memory.ask_context("маяк").prompt_context)
    memory.forget_entity("Маяк")  # скрывает весь соответствующий источник
    assert memory.ask_context("маяк").mode == "miss"
    print(memory.compact())
```

Та же фабрика подходит для `NexusEngine`. Для отката закройте экземпляр и
создайте новый со штатной `ComponentFactories()`. Если хранилища нет, подайте
разрешённые документы заново. Поиск не изменяет BPCN, слияние или политику прав.
Разрешение на запись и выдачу проверяет вызывающая сторона.

## Прямой API

```python
from nexus_f05 import BM25Index
from nexus_f05.lexical import LexicalAnalyzer
from nexus_simple.lexical_data import LEXICAL_RULES

analyzer = LexicalAnalyzer(LEXICAL_RULES, backend="fallback")
index = BM25Index(analyzer, max_bytes=4096, max_sentences=100, scorer="python")
text = "Первое предложение.  Синий маяк."
assert index.add("ref-1", text) == 2
hit, = index.search("маяк", top_k=5)
assert text[hit.start:hit.end] == hit.text == "Синий маяк."
assert index.delete_sources(["ref-1"]) == 1
assert index.search("маяк") == []
assert index.compact() == 2
```

- Профиль S02 фиксируется при создании. `backend="fallback"` не требует NLTK,
  `"snowball"` требует NLTK, `"auto"` выбирает доступный профиль.
- `max_bytes` учитывает UTF-8 исходного текста с разделителями и имени источника.
  Это не предел RSS. `max_sentences` ограничивает число предложений. Превышение
  вызывает `nexus_f05.CapacityError`, через адаптер — `nexus_simple.CapacityError`.
  Дубликат имени отклоняется. Неполная индексация источника не публикуется.
- `search(text, top_k=3)` принимает `1..100`. BM25: k1=1,2, b=0,75, единица
  подсчёта — предложение. Повтор терма в запросе не увеличивает вес. Равные
  оценки разрешаются по порядку ввода. В `order="stable"` (по умолчанию)
  термы суммируются в лексикографическом порядке. `"compat"` воспроизводит
  порядок множества 0.7.4 при том же интерпретаторе, профиле и PYTHONHASHSEED.
  Из-за округления FP64 у разных порядков могут расходиться оценки и почти равные места.
- `scorer="auto"` использует NumPy для плотных запросов при наличии;
  `"python"` принудительно использует скалярный путь, `"numpy"` требует NumPy.
  `BM25Hit` хранит источник, диапазон [start,end) в кодовых точках, текст и оценку.
  Адаптер возвращает штатный тип `Evidence`.
- `delete_sources` возвращает число новых скрытых источников; они исключены
  до выбора top-k и не видны в новом снимке `docs`. Как в 0.7.4, статистика до
  `compact()` учитывает скрытые строки. Уплотнение возвращает число удалённых
  предложений, освобождает имена и бюджет, пересчитывает статистику.
  Это не физическое стирание уже выданных копий или данных в других системах.

## Проверка и измерения

```bash
python -m unittest discover -s tests -p 'test_titan_f05*.py'
git worktree add --detach ../ref-074 ca8ba5dcb3c320b23a0d600673d9ead735b5af7b
git worktree add --detach ../ref-titan 3f7a1a038bb4abc3e54cb32263fd7990ed23ab62
python benchmarks/titan_f05_bm25.py --v074 ../ref-074 --titan ../ref-titan --out /tmp/f05.json
```

Тесты B01–B16 проверяют корпус RU/EN (9 предложений, 12 размеченных запросов),
границы UTF-8 и кодовых точек, отказы, пропуски, ничьи на пороге, удаление,
уплотнение, два фасада и восстановление с возвратом к штатному индексу.
Отдельно проверяется стабильность на четырёх семенах хеширования.

Синтетика `round2_ab`: один источник, 50 000 предложений, 28 запросов top-5
после прогрева. Медианы трёх отдельных процессов на профиль (seed 42, 43, 44),
порядок профилей перемешан. Linux x86-64, AMD EPYC 9V74, Python 3.12.16,
NumPy 2.3.5, fallback, PYTHONHASHSEED=0, BLAS/OMP/MKL по одному потоку.
Проверенный локальный исходник `37ec6b9c7b3b33a0b4192471dd75541f46efd0be`;
Git-дерево каталога `nexus_f05`: `c1dfebf684c1f4276f2481092430474d489bb718`.

| Профиль | CPU, 28 запросов, мс | p95 запроса, мс | CPU ввода, мс | Пик RSS, МиБ | Совпало выдач с 0.7.4 |
|---|---:|---:|---:|---:|---:|
| v0.7.4 | 63,84 | 3,50 | 1241,06 | 80,47 | эталон |
| Titan, штатный | 76,60 | 4,56 | 1279,94 | 80,48 | 84/84 |
| S03, compat | 54,78 | 2,80 | 1190,49 | 77,24 | 84/84 |
| S03, stable | 48,65 | 2,75 | 1018,07 | 77,11 | 84/84 |

Сверяется порядок источников, диапазонов и текста. Полный SHA-256 с оценками
совпал во всех трёх повторах для compat и штатного Titan, но не для stable.
Показана медиана, а не гарантия ускорения: на seed 44 CPU запросов compat
был 112,83 мс против 63,84 мс в 0.7.4. Тест не измеряет языковую модель,
GPU, Windows, BPCN или полную систему Titan.
