# Nexus Titan: сводка проверки и бенчмарка Windows x64 (2026-12-14)

## 1. Нативная сборка, `/W4 /WX` и проверка ядра Titan на Windows x64 / MSVC (W02–W04)

Единая кодовая база Titan (`nexus_llama/nexus/core/titan/`, `nexus_llama/nexus/titan/`, `start.py`, `nexus_simple/_titan_isa.py`) собирается на Windows x64 / MSVC с включённым `/W4 /WX` (аналог `-Wall -Wextra -Werror` на Linux/GCC) при полном сохранении исходных Linux-веток.

| Поле | `sse42` | `avx2` |
|---|---|---|
| Дата / ОС | 2026-12-14 · Windows 10 Pro x64 (`10.0.19045`) | 2026-12-14 · Windows 10 Pro x64 (`10.0.19045`) |
| Инструменты | VS 2022 `v17.14.45`, MSVC `14.44.35207` (`cl 19.44.35230` x64), CMake `4.5.0`, Ninja `1.13.2`, Python `3.12.10` | те же |
| CPU / флаги `ggml-cpu` | `AMD Ryzen 7 PRO 1700X` · `/arch:SSE4.2`, `GGML_SSE42` | `AMD Ryzen 7 PRO 1700X` · `/arch:AVX2`, `GGML_AVX2;GGML_FMA;GGML_F16C;__BMI2__;GGML_BMI2` |
| Сборка под MSVC `/W4 /WX` | **376 / 376 целей**, 0 предупреждений | **376 / 376 целей**, 0 предупреждений |
| `CTest` (Release) | **378 / 378 passed (100%, 3.71 с)** | **378 / 378 passed (100%, 17.21 с)** |
| Статический C API (`nexus-titan.lib`) | `titan-c-contract`, `titan-cache-contract`, `titan-c-load-paths` — **PASSED** | `titan-c-contract`, `titan-cache-contract`, `titan-c-load-paths` — **PASSED** |
| Карта линковки (`test_titan_link_ownership`) | **PASSED** (4 приватных объекта + модули `next_*`) | **PASSED** (4 приватных объекта + модули `next_*`) |
| Откат `штатный → Titan → штатный` | **PASSED** (кириллическая GGUF `fa38dab7...`) | **PASSED** (кириллическая GGUF `fa38dab7...`) |
| `pytest` (с `TITAN_CPU_BUILD` и `TITAN_SESSION_ENGINE`) | **178 passed, 1 skipped** (полный набор Titan + CLI + ISA; пропуск только CUDA) | **36 / 36 passed** (`test_titan_cpu.py` + `test_titan_session.py`) |
| Физический GPU | `NOT RUN` (CPU-only проверка) | `NOT RUN` (CPU-only проверка) |

### SHA-256 собранных артефактов (MSVC `/W4 /WX`, Windows x64)

| Профиль | Файл | Размер (байт) | SHA-256 |
|---|---|---:|---|
| `sse42` | `nexus-engine.exe` | 5 128 704 | `73ab2fc633e1959c1e0b5bf9e1b4a1baff7abc95a261d06f3b103e8899c132ac` |
| `sse42` | `nexus-engine-titan.exe` | 5 212 672 | `2ae523a3a2d8544e054ce54b48b7df62cb83e5f51328a3ffabe5a542eca96395` |
| `sse42` | `nexus.lib` | 39 948 | `619d46328b374959e023833fb1070d732a10c8a8a8d29c9f1c469667a20f9f58` |
| `sse42` | `nexus-titan.lib` | 45 996 | `779844c637e21a76538f4de0e9921a15c1128f75f5d305b6a96f227121a055af` |
| `avx2` | `nexus-engine.exe` | 5 422 080 | `91afdbb70af0c425154677c82c840d8a1fb2816ce33e6d94972020f9331fd79e` |
| `avx2` | `nexus-engine-titan.exe` | 5 507 072 | `499b5bd24dbdfd257f72279cf7496486ca77821e7468cd9288c2fca4b08e3096` |
| `avx2` | `nexus.lib` | 39 944 | `af5687b1af80eadfa05ec7532ddc7e08201de71b6cc9b64b3443bc819b00bf88` |
| `avx2` | `nexus-titan.lib` | 45 992 | `af06edbc66e139d7a41eef1a06e55a9c9da0a373cacbbffcd6d0896920e3b33c` |

### Парный сравнительный бенчмарк `stock` vs `Titan` (Windows x64, медиана из 7 чередующихся прогонов)

Параметры: синтетическая 1-блочная GGUF (`fa38dab7...`, кириллическое имя файла), `--context 256 --threads 4 --max-tokens 64 --raw`, 68 входных / 64 сгенерированных токенов, проверка `equal_ids_and_text=true`, `one_worker=true`, `cached=false` на каждом прогоне.

| Профиль | Движок | `flow` | TTFT (медиана, мс) | Elapsed (медиана, мс) | Decode (медиана, tok/s) | Peak worker (MiB) |
|---|---|---|---:|---:|---:|---:|
| `sse42` | stock | `0` | 3.316 | 14.310 | 5695.2 | 10.11 |
| `sse42` | Titan | `0` | 3.320 | 15.863 | 5237.6 | 10.23 |
| `sse42` | stock | `1` | 2.109 | 14.947 | 4922.4 | 10.16 |
| `sse42` | Titan | `1` | 2.189 | 15.125 | 4793.9 | 10.29 |
| `sse42` | stock | `2` | 3.087 | 16.248 | 4774.1 | 10.24 |
| `sse42` | Titan | `2` | 3.223 | 14.804 | 5481.5 | 10.36 |
| `sse42` | stock | `auto` | 1.895 | 13.944 | 5137.1 | 10.24 |
| `sse42` | Titan | `auto` | 2.070 | 13.910 | 5320.9 | 10.36 |
| `avx2` | stock | `0` | 2.938 | 13.014 | 6028.4 | 10.15 |
| `avx2` | Titan | `0` | 2.680 | 13.132 | 6110.3 | 10.30 |
| `avx2` | stock | `1` | 1.520 | 12.552 | 5627.3 | 10.20 |
| `avx2` | Titan | `1` | 1.705 | 12.749 | 5954.1 | 10.35 |
| `avx2` | stock | `2` | 2.266 | 12.402 | 6158.1 | 10.27 |
| `avx2` | Titan | `2` | 2.586 | 13.829 | 5638.9 | 10.43 |
| `avx2` | stock | `auto` | 1.401 | 11.726 | 6061.4 | 10.27 |
| `avx2` | Titan | `auto` | 1.417 | 12.162 | 5943.2 | 10.43 |

> Примечание: синтетическая 1-блочная GGUF подтверждает паритет вывода, низкие накладные расходы нового ядра (`+0.12–0.16 MiB` пиковой памяти) и выигрыш профиля `avx2` относительно `sse42` (~12–30% по TTFT и decode).

### Замер на реальной 8B модели (`Qwen3-8B-Q4_K_M`, 4.68 GiB, 36 слоёв: 217 `Q4_K` + 37 `Q6_K`, Windows x64 AVX2)

Сравнение `start.py ask` (до) и `start.py ask --fast` (авто-топология 8 decode / 16 prefill потоков, целочисленный AVX2 `Q4_K × Q8_K` без repack, беспотерный `verify-window=4 / draft-min=4`) и многоходового `--reuse`:

| Сценарий (`nexus-engine-titan.exe`, AVX2) | Потоки (dec/prefill) | TTFT (мс) | Decode (tok/s) | Elapsed (мс) | Пик RAM | Ускорение |
|---|---|---:|---:|---:|---:|---|
| Короткий промпт (13 in / 32 out), старый дефолт (`fused`) | 4 / 4 | 4438.9 | 1.29 | 28447.0 | 4641.6 MiB | 1.00× |
| Короткий промпт (13 in / 32 out), `start.py ask --fast` | 8 / 16 (авто) | **2400.3** | **2.92** | **13009.1** | **4613.4 MiB** | **2.26× decode / 2.19× total** |
| Рефакторинг кода (81 in / 64 out), старый дефолт (`fused`) | 4 / 4 | 16855.7 | 1.45 | 60453.7 | 4.54 GiB | 1.00× |
| Рефакторинг кода (81 in / 64 out), `--fast --repack` (`spec=4/4`) | 8 / 16 | **7704.6** | **2.75** | **30612.5** | 7.64 GiB | **2.19× TTFT / 1.97× total** (`13/31` draft, побитовый паритет) |
| Рефакторинг кода (81 in / 64 out), `--fast` (`--no-repack`, `spec=4/4`) | 8 / 16 | **8034.9** | **2.51–2.71** | **33183.2** | **4.51 GiB** | **2.10× TTFT / 1.82× total** (без роста RAM) |
| 2-й ход диалога с `--reuse` (81 токен из KV-кэша) | 8 / 16 | **841.0** | 2.09 | 15668.6 | 4.52 GiB | **20.0× TTFT** к старому дефолту (**11.8×** к 1-му ходу) |

### Исправления предупреждений `/W4 /WX` и ускорение CPU-режима
- **CMake**: включён `/WX` на MSVC в `nexus_llama/nexus/titan/CMakeLists.txt` и `nexus_llama/nexus/core/titan/modules.cmake` (аналог `-Werror` на GCC).
- **`nexus_llama/ggml/src/ggml-cpu/nexus-weight-only.h`**: добавлен `GGML_TYPE_Q4_K` в `bands` для уменьшения конкуренции на очереди задач в строгом режиме `fused`.
- **`start.py`**: авто-разделение потоков (физические ядра на decode / все логические на prefill через Win32 `GetLogicalProcessorInformationEx`), добавлены `--threads-batch`, `--weight-only`, `--repack/--no-repack`, `--verify-window`, `--draft-min`, `--reuse` и пресет `--fast`.
- **`nexus_llama/nexus/titan/tests/concurrency.c`**: явные `float`-литералы (`ram ? 0.0f : 1.0f, 1.0f`) вместо `int` (устранено `C4244` под MSVC `/W3 /WX` и `/W4 /WX`, выявленное стендом N09e).
- **`nexus_llama/nexus/core/titan/tests/history.cpp`**: `std::uint8_t{255}` в `std::fill_n` (устранено `C4244`).
- **`nexus_llama/nexus/core/titan/tests/pages.cpp`**: определение `Invalid::adopt` inline (устранено `C5046`).
- **Ранее исправленные баги Windows/MSVC**: `guard.cpp` (UB в `Pause::marker()` при повторном `std::latch::count_down`), `host/limits.hpp` (UTF-8 путь модели через `std::u8string`), `consumer.c` (`_WIN32` `GlobalMemoryStatusEx`).

---

## 2. Базовая линия эталона v0.7.4 (стенд N09d, `STOCK_BASELINE_ONLY`)

| Поле | Значение |
|---|---|
| Стенд | `Nexus-Titan-N09d-Windows-stand.zip` (исходный SHA-256: `1ffac13d5cab38c631a71e3b5feb355b49b0be4592d8e938922edc874951cd30`, с локальным фиксом `/link` в `runner/stock.py`) |
| Проверяемый движок (stock v0.7.4) | `ca8ba5dcb3c320b23a0d600673d9ead735b5af7b` (без изменений) |
| Источник ABI-тестов (Titan 0.8.10) | `0a7e6235568e33e508b87ab349344ca132510d24` + фикс `_WIN32` в `consumer.c` |
| Итог `inventory` / `probe` / `stock` | `INVENTORY` / `PROBE_ONLY` / **`STOCK_BASELINE_ONLY`** (exit code `0`, `SSE4.2`, CTest **20 / 20**, 30 C-символов, 114 строк layout) |
| Стенд N09e (W02, SHA-256 `08efcd0a...`) | Зафиксировал `C4244` под `/W3 /WX` в `titan/tests/concurrency.c:29` (исправлено в ветке `Titan`) |
