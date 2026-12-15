# Titan · Явная перенастройка частоты

До исправления строка `Sensor Zorb was retuned to 91 MHz on the second run.`
попадала в поисковые материалы, но не обновляла проверенный факт. Полная
грамматика частоты ожидала конец предложения после MHz. Модель могла увидеть
91 MHz в контексте, а прямое поле API всё ещё возвращало 73 MHz.

Теперь контролируемая запись понимает полную английскую форму
`<устройство> was retuned to <значение с единицами> on the <first…tenth> run.`
Проверенный факт содержит лишь значение и единицу, без метки прогона.
Короткая форма без метки по-прежнему поддерживается.

```python
from tempfile import TemporaryDirectory

from nexus_simple import NexusMemory

question = "At what frequency does Sensor Zorb transmit?"

with TemporaryDirectory() as folder, NexusMemory(
    save_dir=folder, namespace="demo", embed_provider="hash_offline", use_bpcn=False
) as memory:
    memory.ingest("Sensor Zorb transmits at 73 MHz.", trusted=True)
    before = memory.ask_context_dynamic(question)["context"]
    memory.ingest("Sensor Zorb was retuned to 91 MHz on the second run.", trusted=True)
    after = memory.ask_context_dynamic(question)["context"]
    assert before.retrieved_value == "73 MHz"
    assert after.retrieved_value == "91 MHz"
    assert after.revision > before.revision
```

`trusted=True` здесь означает, что вызывающая сторона подтверждает обновление
и передаёт такие записи в порядке принятия. Слово `second` не является
временем события и не меняет порядок. Без доверия допустимая строка даёт
предложение, но не заменяет факт. Если обновление запрещено, сохраняется
прежний факт. Варианты с произвольным хвостом, `before/after`, условием,
отрицанием, альтернативой, числовым `2nd` или за пределами списка не
записывают новое значение через это правило. Исторический текст из документа
не становится текущим только из-за порядка поступления или появления в prompt.

Меняется только ключ частоты данного устройства. Основная и резервная частоты,
частота дискретизации и записи других устройств не заменяются. Старые
материалы могут оставаться в контексте как свидетельства. Поиск, формат
хранилища и политика удаления не менялись.

## Контроль

На полном [синтетическом корпусе](../benchmarks/repro/run.py) сравнивалось
именно `context.retrieved_value`, а не наличие подстроки в prompt.
SHA-256 входных литералов:
`3db9ab137d601506b5c6da3d2478e9919c39a6db88b2a4f8858fb05fafd79712`.

| Сборка | Первая запись | Статус второй записи | Прямое поле полного корпуса |
|---|---|---|---|
| v0.7.4 (`ca8ba5dc`) | 73 MHz, рев. 1 | reject | 73 MHz, рев. 1 |
| Titan 0.8.47 (`510d6346`) | 73 MHz, рев. 1 | reject | 73 MHz, рев. 1 |
| С исправлением | 73 MHz, рев. 1 | written | 91 MHz, рев. 2 |

На всех трёх версиях 91 MHz встречается в prompt полного корпуса. Это
проверка прямого поля памяти, не качества ответа модели и не сравнение скорости.

```sh
python -B -m unittest discover -s tests -p 'test_retune_frequency_update.py' -v
```
