# F12 I04. Локальная замена детали без модели

Оригинал и замена должны иметь одинаковые размеры и быть уже совмещены.
Передайте маску той же геометрии или прямоугольник. Маска 0 сохраняет
исходный пиксель; 255 берёт пиксель замены; 1 в восьмибитной маске
смешивает с весом 1/255. Для числовой float-маски диапазон 0…1, для
bool — False/True. Для прямоугольника применяется штатный плавный край.

```python
from nexus_image import edit_image_region

result = edit_image_region("before.png", replacement="after.png",
                           mask="mask.png", output_path="detail.png")
print(result["changed_pixels"], result["locked_pixels"])

# Или ровно одна область: left, top, right, bottom в долях кадра.
result = edit_image_region("before.png", replacement="after.png",
                           bbox=(0.1, 0.2, 0.6, 0.7))
rgb = result["rgb"]  # float RGB 0…1, если output_path не задан
```

RGB сохраняется в исходной геометрии. Файлы читаются как RGB;
для массивов целые каналы — 0…255, float — 0…1. Альфа входа, профиль
цвета и метаданные не переносятся. Режим не подгоняет кадры, не
дорисовывает по тексту и не загружает модель. Без параметра replacement
прежний edit_image_region не меняется.

`edited_pixels` — размер положительной маски, `changed_pixels` —
фактически изменившиеся RGB-пиксели в восьмибитной точности PNG.
Нулевое изменение, пустая маска или несовпадающая геометрия приводят к
отказу. Результат с `output_path` создаётся атомарно; по умолчанию не
заменяет файл. Явный `overwrite=True` разрешает замену обычного выхода,
но не входов, их жёстких ссылок или символической ссылки назначения.
Файловая система должна поддерживать жёсткие ссылки для публикации без
перезаписи. При ошибке исходные файлы и прежний выход сохраняются.

Тест API: `python -m pytest -q tests_image/test_titan_f12_detail.py`.

## Командная строка

```console
nexus replace before.png after.png --mask mask.png -o detail.png --json
nexus replace before.png after.png --region 0.1,0.2,0.6,0.7 -o region.png
```

Команда `nexus replace --help` доступна даже без необязательных
зависимостей. Для замены нужны NumPy и Pillow; в минимальном окружении
их можно добавить через `python -m pip install "numpy>=1.24" "Pillow>=10.0"`.
Штатная `nexus edit` для правки по текстовому запросу не меняется.

Должен быть ровно один способ выделения: `--mask` или `--region`.
Координаты области нормализованы 0…1, оси идут слева направо и сверху
вниз. Если не передать `--out`, выход `nexus_replaced.png`.
`--overwrite` разрешает заменить прежний результат, но никогда вход.
Код 2 означает ошибку аргументов, код 1 — правка или сохранение не
удались. При успехе с `--json` выводятся в том числе `image_path`,
`changed_pixels`, `edited_pixels` и `locked_pixels`.

Тест CLI: `python -m pytest -q tests/test_titan_detail_cli.py tests/test_nexus_cli.py`.
