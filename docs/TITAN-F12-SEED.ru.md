# F12. Повторяемая правка встроенным CPU-экспертом

Если результат нужно воспроизвести в другом процессе, явно передайте
`cpu_expert_seed`. Без него прежний `edit_image_region` действует
как раньше. Это коррекция деталей выделенной области встроенным
NumPy-экспертом, не правка сцены по текстовому запросу.

```python
from nexus_image import edit_image_region

result = edit_image_region(
    "original.png", mask="mask.png", cpu_expert_seed=0, output_path="edited-cpu.png",
)
print(result["cpu_expert_seed"], result["changed_pixels"])
```

Seed — целый номер от 0 до 2⁶⁴−1, не bool. Для одного и того же seed,
исходника, выделения, встроенного эксперта и окружения соль
`PYTHONHASHSEED` не меняет байты. Другой seed может поменять рисунок
деталей. Значение 0 для каждого встроенного эксперта закрепляет
последовательность инициализации Hero 0.7.4 при CPython 3.12 x86-64
и `PYTHONHASHSEED=0`. Пользователю менять переменную не нужно.
Совпадение между разными версиями NumPy, архитектурами или с
нейронной правкой не гарантировано.

Передайте либо маску той же геометрии, либо `bbox`. Маска 0
сохраняет RGB; 255 применяет полный вес до штатного плавного
перехода. Целая маска нормализуется из 0…255, float из 0…1.
Изменение считается в RGB8 точности PNG. Выход не меняется, если
выделение пустое или после расчёта не изменился ни один RGB-пиксель.

По умолчанию используется `plumage_fur`. Чтобы выбрать другой
встроенный эксперт, задайте `region="water"` (варианты: `sky`,
`water`, `foliage`, `plumage_fur`, `architecture`, `ground_rock`).
Режим не использует внешние веса, registry, Torch backend или GPU.
Его нельзя совмещать с replacement, запросом, сгенерированным слоем,
перекраской, памятью или старым seed рендера.

Путь записи — новый PNG. `overwrite=True` явно разрешает заменить
обычный выход, но не входы или ссылки на них. По умолчанию существующий
выход и входы остаются неизменными. Если `output_path` не задан,
`result["rgb"]` содержит RGB в памяти, диапазон 0…1.

Тест API: `python -m pytest -q tests_image/test_titan_f12_seed.py`.

## Командная строка

```console
nexus edit-cpu original.png --seed 0 --mask mask.png -o refined.png --json
nexus edit-cpu original.png --seed 43 --region 0.1,0.2,0.6,0.7 --expert water -o refined-water.png
```

`--seed` обязателен. Выберите `--mask` или `--region`, где
координаты — нормализованные left,top,right,bottom. `--expert`
выбирает встроенного эксперта, а не модель или путь к весам.
`--json` возвращает seed, фактический backend и счётчики пикселей.
Без `--out` файл называется `nexus_cpu_edited.png`.
`--overwrite` действует только для обычного существующего выхода.

Справка работает и без image extras. Для CPU-правки нужны NumPy и
Pillow: `python -m pip install "numpy>=1.24" "Pillow>=10.0"`.
Штатные команды `nexus edit` и `nexus replace` не изменились.
Код 2 означает ошибку синтаксиса, код 1 — правка или сохранение не удались.

Тест CLI: `python -m pytest -q tests/test_titan_seed_cli.py tests/test_nexus_cli.py`.
