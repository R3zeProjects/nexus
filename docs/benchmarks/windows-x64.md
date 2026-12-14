# Nexus Titan: сводка проверки Windows x64 (N09d, 2026-12-14)

> Проверка выполнена по инструкции [TITAN-WINDOWS-BENCHMARK.ru.md](../TITAN-WINDOWS-BENCHMARK.ru.md). Штатный снимок Nexus v0.7.4 (`ca8ba5d...`) не изменялся. В ходе первого нативного запуска на Windows/MSVC были выявлены и исправлены две несовместимости (в вызове компоновщика стенда и в `nexus_llama/nexus/titan/tests/consumer.c`), после чего базовый прогон завершился со статусом **`STOCK_BASELINE_ONLY`**.

## Итоговая сводка (`STOCK_BASELINE_ONLY`)

| Поле | Значение |
|---|---|
| Дата | 2026-12-14 |
| Стенд | `Nexus-Titan-N09d-Windows-stand.zip` (исходный SHA-256: `1ffac13d5cab38c631a71e3b5feb355b49b0be4592d8e938922edc874951cd30`, с локальным фиксом `/link` в `runner/stock.py`) |
| Проверяемый движок (stock v0.7.4) | `ca8ba5dcb3c320b23a0d600673d9ead735b5af7b` (без изменений) |
| Источник ABI-тестов (Titan 0.8.10) | `0a7e6235568e33e508b87ab349344ca132510d24` + фикс `_WIN32` в `nexus_llama/nexus/titan/tests/consumer.c` |
| ОС | Windows 10 Pro x64 (`10.0.19045`, build `19045`) |
| MSVC / инструменты | VS 2022 Developer Command Prompt `v17.14.45`, MSVC `14.44.35207` (`cl.exe 19.44.35230` x64), CMake `4.5.0`, Ninja `1.13.2`, Python `3.12.10` x64 |
| CPU | AMD64, 8 ядер / 16 логических CPU (`processor_groups: [16]`), `AMD Ryzen 7 PRO 1700X` |
| CPU-профиль (проба) | `sse42`: OK (`missing: []`), `avx`: OK (`missing: []`), `avx2`: OK (`missing: []`), `avx512`: недоступен (`avx512bw`, `avx512cd`, `avx512dq`, `avx512f`, `avx512vl`, `os_state`, `xcr0`) |
| Запрошенный / фактический профиль | `sse42` / `ggml_c_cpp_arch: SSE4.2` |
| Итог `inventory` | `INVENTORY` (`cl.exe`, `cmake.exe`, `ctest.exe`, `dumpbin.exe`, `ninja.exe` — все доступны) |
| Итог `probe` | `PROBE_ONLY` |
| Итог `stock` | **`STOCK_BASELINE_ONLY`** (exit code `0`) |
| Статус `windows_titan` | `NOT RUN` |
| Пройдено `CTest` (stock v0.7.4, Release) | **20 / 20** (100%) |
| Клиентский smoke-тест (`doctor → ask → verify`) | `backend: CPU`, `text: "XX"`, `flows: [0, 1, 2, "auto"]`, `equal_ids_and_text: true` |
| C ABI: экспорты `nexus.lib` (`dumpbin`) | `active_symbols: 30` |
| C ABI: `consumer.c` (C11) | `C ABI decisions=12288 callbacks=4654 suffixes=257 cache_modes=4 ledger=4d5e6fab195a76ab` (совпал с эталоном) |
| C ABI: `layout.c` (C11 == C++20, MSVC LLP64) | `layout_rows: 114`, `layout_sha256: a2413acfb02f43b47e56fb9097a9a5a40a8447d9ec629ba3780a933432a8f275` |
| SHA-256 артефактов прогона | `worker_sha256: ac1ca6807f0a9b3dc684c892ded6e11988240a6f547297e83e137d320e009e77`, `archive_sha256: 3b9a5c96d1fcbe99bfb68a00f7b96561a096548031bf0b9ce6eb2f66eaf51b05`, `fixture_sha256: fa38dab7d8c6757fd809cd23c68f8363a21e3ff66a7d99e0569eb523eb9008cb` |
| Python-тесты ветки `Titan` (`tests/test_titan_*.py`) | **133 passed, 5 skipped** |

## Выявленные и исправленные несовместимости Windows/MSVC

1. **Прогон 1 (исходный стенд N09d) → `BLOCKED` (`compile-consumer_failed`)**:
   - В `runner/stock.py` (шаг `abi_smoke`) компилятор `cl.exe` вызывался с глобальным флагом `/TC` и передачей `nexus.lib` позиционным аргументом без `/link`. В MSVC глобальный `/TC` заставляет компилировать все позиционные файлы как C-исходники, из-за чего `cl.exe` пытался скомпилировать бинарный `nexus.lib` (`C2018` / `C1003`).
   - Исправление в стенде: передача библиотек после `/Fe` через `["/link", *link]`. Встроенные тесты стенда: 21 passed, 1 Linux-only skipped.
2. **Прогон 2 (после фикса `/link` в стенде, исходный `consumer.c`) → `BLOCKED` (`consumer_failed`)**:
   - На строке 168 `nexus_llama/nexus/titan/tests/consumer.c` проверялось `!host.total_memory && !host.available_memory` для `nexus_detect_gpu(0)`. Это выполняется только на Linux: на Windows (`_WIN32`) штатный `nexus_llama/nexus/src/nexus-gpu-detect.c` намеренно возвращает физическую RAM хоста через `GlobalMemoryStatusEx` (при `device_id == -1`, `device_name == "CPU"`).
   - Исправление в репозитории (`nexus_llama/nexus/titan/tests/consumer.c`): под `#ifdef _WIN32` проверяется `host.device_id == -1 && !strcmp(host.device_name, "CPU") && host.available_memory <= host.total_memory`, а для не-Windows платформ сохранена исходная строгая проверка `!host.total_memory && !host.available_memory`.
3. **Прогон 3 (с обоими исправлениями) → `STOCK_BASELINE_ONLY`**:
   - Все 4 живые пробы CPU, сборка v0.7.4 (`--isa sse42`), 20/20 `CTest`, CLI smoke-тест (`doctor`, `ask`, `verify`), 30 C-символов `nexus.lib`, C11-потребитель `consumer.c` и 114 строк сверки `layout.c` (C11 vs C++20) прошли успешно.

## Примечание

Статус `windows_titan` остаётся `NOT RUN`. Данная базовая линия подтверждает штатный Nexus v0.7.4 и C ABI контракт на Windows x64, но не подтверждает работу нового ядра Titan на Windows и не измеряет его ускорение.
