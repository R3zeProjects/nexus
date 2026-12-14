# Nexus Titan: ручная проверка Windows x64

## Текущий статус и следующий шаг

- **Базовая линия готова.** В [отчёте N09d](benchmarks/windows-x64.md) зафиксирован `STOCK_BASELINE_ONLY`: штатный Nexus **0.7.4** прошёл 20/20 CTest на Windows 10 x64/MSVC в режиме SSE4.2.
- **Нативная сборка Titan на Windows x64 / MSVC (W02–W04): пройдена для CPU (`sse42`, `avx2`).** Единый код ядра Titan (`--titan-cpu`) собирается под Windows x64 / MSVC >= 19.38 + Ninja под `/W4 /WX` за счёт платформенных стражей (`_WIN32`/`_MSC_VER`/`MSVC`) без изменения Linux-веток. Пройдено **378/378 CTest** (включая статический C API `nexus-titan.lib`), подтверждена карта статической линковки `nexus-engine-titan.map`, переключение `штатный → Titan → штатный` на кириллической синтетической GGUF и `pytest` (`test_titan_*.py`).
- **Физический GPU (Vulkan, отдельно от CPU-only):** пройдена сборка `--titan-cpu --isa avx2 --gpu vulkan` под MSVC `/W4 /WX` (684/684 целей, **360/360 CTest**), подтверждены `Vulkan0` (`NV_coopmat2v`, `vulkan_control_v1: true`, `--probe-vulkan Vulkan0`), `start.py verify --gpu-auto` (`equal_ids_and_text: true`) и замеры на 8B–9B GGUF моделях (**48.99 tok/s** decode, **2430 tok/s** prefill, **41.2 мс** multi-turn `--reuse` TTFT на RTX 4060 Ti 16 GB). Подробности в [сводке Windows x64](benchmarks/windows-x64.md).

## Как собрать и проверить ядро Titan на Windows x64 (MSVC)

Открой **x64 Native Tools Command Prompt for VS 2022** (MSVC >= 19.38, CMake >= 3.20, Ninja, dumpbin, lib, Python 3.12 x64):

```cmd
py -3.12 -B start.py build --build-dir C:\titan-win-sse42 --titan-cpu --isa sse42 --jobs 8
set "TITAN_CPU_BUILD=C:\titan-win-sse42"
set "TITAN_SESSION_ENGINE=C:\titan-win-sse42\bin\nexus-engine-titan.exe"
py -3.12 -m pytest tests/test_titan_cpu.py tests/test_titan_isa.py tests/test_titan_session.py -v
```

### Сборка и запуск с Vulkan GPU (отдельный каталог, требуется Vulkan SDK)

```cmd
py -3.12 -B start.py build --build-dir C:\titan-win-vulkan --titan-cpu --isa avx2 --gpu vulkan --jobs 8
py -3.12 -B start.py doctor --build-dir C:\titan-win-vulkan --worker C:\titan-win-vulkan\bin\nexus-engine-titan.exe --model <model.gguf> --gpu-auto
py -3.12 -B start.py verify --build-dir C:\titan-win-vulkan --worker C:\titan-win-vulkan\bin\nexus-engine-titan.exe --model <model.gguf> --gpu-auto
py -3.12 -B start.py ask --build-dir C:\titan-win-vulkan --worker C:\titan-win-vulkan\bin\nexus-engine-titan.exe --model <model.gguf> --gpu-auto --fast --stats --prompt "..."
```

Поддерживаются явные профили `--isa sse42`, `avx`, `avx2`, `avx512` (допуск хоста проверяется через Win32 `IsProcessorFeaturePresent`; при кросс-сборке можно указать `--skip-tests`). **Не нужно повторять `stock` сейчас**, если стенд и окружение не менялись.

## Как повторить базовую линию (не запуск Titan)

Исходный архив стенда и исходный `consumer.c` не воспроизводят успешный Windows-прогон без двух исправлений, описанных в [отчёте](benchmarks/windows-x64.md): `/link` в локальном `runner/stock.py` и проверка RAM под `_WIN32` в `consumer.c`. Указанные ниже SHA относятся к исходным снимкам. Используй чистые снимки для сверки; локальные изменения храни отдельно. Повтор успешной проверки требует версии стенда, учитывающей эти исправления, а не обхода проверки хешей.

## 1. Проверить среду

Распакуй полученный в чате архив `Nexus-Titan-N09d-Windows-stand.zip`, например в `C:\N09d`. SHA-256 архива: `1ffac13d5cab38c631a71e3b5feb355b49b0be4592d8e938922edc874951cd30`.

Открой **x64 Native Tools Command Prompt for VS 2022**. Нужны MSVC и Windows SDK, Python 3.12 x64 для команд ниже; для полной сборки также CMake/CTest, Ninja и dumpbin. От имени администратора запускать не нужно.

```cmd
cd /d C:\N09d
py -3.12 -I -B run.py inventory
py -3.12 -I -B run.py probe --out C:\n9-p1
```

`inventory` ничего не скачивает и не собирает. `probe` компилирует только небольшую проверку CPU. Выходной каталог должен быть новым. Если отчёт показывает `BLOCKED` или недостающие признаки для `sse42`, остановись и сохрани причину; не обходи проверку.

## 2. Запустить контрольную сборку

Скачай ZIP точных снимков [Nexus v0.7.4](https://github.com/R3zeProjects/nexus/archive/ca8ba5dcb3c320b23a0d600673d9ead735b5af7b.zip) и [Titan 0.8.10](https://github.com/R3zeProjects/nexus/archive/0a7e6235568e33e508b87ab349344ca132510d24.zip), распакуй их в `C:\src`. Нужны чистые снимки, не рабочие копии: стенд сверяет имена и хеши файлов. Используется именно этот SHA Titan, а не текущая вершина ветки.

Если проба разрешила SSE4.2, из папки стенда выполни:

```cmd
set "OLD=C:\src\nexus-ca8ba5dcb3c320b23a0d600673d9ead735b5af7b"
set "TITAN=C:\src\nexus-0a7e6235568e33e508b87ab349344ca132510d24"
py -3.12 -I -B run.py stock --old "%OLD%" --source "%TITAN%" --out C:\n9-s1 --tier sse42
```

Стенд соберёт только штатный движок в отдельном каталоге и проверит CTest и CLI на синтетической GGUF. Пользовательские модели не нужны. Ожидаемый итог: `STOCK_BASELINE_ONLY`, при этом `windows_titan` остаётся `NOT RUN`.

## 3. Передать результат

Смотри `C:\n9-s1\report.json`. Для результата в ветке `Titan` достаточно обезличенной Markdown-сводки, например `docs/benchmarks/windows-x64.md`: проверенный SHA, версия Windows и MSVC, CPU-профиль, итог проверок, число прошедших тестов и причина остановки, если была. Не публикуй исходные журналы, локальные пути, имена пользователей, ключи или модели. Для диагностики можно прислать статус и причину в личный чат.

Базовая линия не измеряет ускорение Titan. Для сравнения нужен отдельный запуск нового Windows-worker на том же ПК, с теми же данными, настройками и проверкой отката.
