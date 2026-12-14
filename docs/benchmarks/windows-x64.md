# Nexus Titan: сводка проверки Windows x64 (2026-12-14)

## 1. Нативная сборка и проверка ядра Titan на Windows x64 / MSVC (W02–W04)

Единая кодовая база Titan (`nexus_llama/nexus/core/titan/`, `nexus_llama/nexus/titan/`, `start.py`, `nexus_simple/_titan_isa.py`) переведена на платформенные и компиляторные стражи (`WIN32`/`MSVC` и `_WIN32`/`_MSC_VER` при сохранении исходных веток Linux/GCC).

| Поле | Значение |
|---|---|
| Дата | 2026-12-14 |
| ОС | Windows 10 Pro x64 (`10.0.19045`, build `19045`) |
| Инструменты | VS 2022 Developer Command Prompt `v17.14.45`, MSVC `14.44.35207` (`cl.exe 19.44.35230` x64), CMake `4.5.0`, Ninja `1.13.2`, Python `3.12.10` x64 |
| CPU / профиль | `AMD Ryzen 7 PRO 1700X` (8 ядер / 16 потоков), профиль `sse42` (`/arch:SSE4.2`, `GGML_SSE42`) |
| Команда сборки | `py -3.12 -B start.py build --build-dir <build_dir> --titan-cpu --isa sse42 --jobs 8` |
| `CTest` (Release, полный набор) | **378 / 378 passed (100%, 3.88 с)** (20 stock + N00–N06d + `titan-cpu-devices` + `titan-cpu-isa` + `titan-c-*` + `titan-cache-*` + `titan-c-load-paths`) |
| Статический C API (`nexus-titan.lib`) | `titan-c-contract` (30 символов `dumpbin`, layout C11==C++20 SHA-256 `0e70a4d2...`), `titan-cache-contract` (4 формата, `lib /list` + `/MAP`), `titan-c-load-paths` (stock/mixed/integrated) — **все пройдены** |
| Карта линковки (`nexus-engine-titan.map`) | `test_titan_link_ownership`: **PASSED** (4 приватных объекта `llama-model`, `llama-batch`, `ggml-backend`, `ops` + модули `next_*`) |
| Переключение `штатный → Titan → штатный` | `test_titan_start_select_and_roll_back`: **PASSED** (синтетическая кириллическая GGUF `fa38dab7...`, `doctor`/`ask`/`verify`, `text="XX"`, `flows=[0, 1, 2, "auto"]`, `equal_ids_and_text=true`) |
| `pytest tests/test_titan_*.py` (`TITAN_CPU_BUILD` + `TITAN_SESSION_ENGINE=nexus-engine-titan.exe`) | **141 passed, 1 skipped** (пропущен только CUDA-тест `test_05_on_demand_head_offload_modes_cuda`; `test_titan_session.py`: **32 / 32 passed**) |
| Физический GPU | `NOT RUN` (CPU-only проверка) |

### SHA-256 собранных артефактов (`sse42`, Windows x64 MSVC)

| Файл | Размер (байт) | SHA-256 |
|---|---:|---|
| `nexus-engine.exe` (штатный) | 5 128 704 | `2be39f55ebffa9de8bebd2af892ea2840be3a1232b7b9636cd8efe28abd58c3b` |
| `nexus-engine-titan.exe` (Titan) | 5 212 672 | `dd382b459fe89e47c446cc787fafa46777323ebd544dfa9b03c8d566064bb2db` |
| `nexus.lib` (штатный C API) | 39 948 | `619d46328b374959e023833fb1070d732a10c8a8a8d29c9f1c469667a20f9f58` |
| `nexus-titan.lib` (Titan C API) | 45 996 | `d10774746cf24de1a8e78de2b543ae1b7dda8a9ecc75e4db7e87737dba665ae2` |

### Платформенные стражи и исправления, вошедшие в сборку Windows x64
- **CMake (`core/titan/CMakeLists.txt`, `modules.cmake`, `isa.cmake`, `titan/CMakeLists.txt`, `placement.cmake`)**: параллельные ветки для `Linux + GCC >= 13` и `Windows x64 + MSVC >= 19.38` (`/utf-8`, `/fp:precise`, `/arch:SSE4.2|AVX|AVX2|AVX512`, `/MAP:...`, `dumpbin`/`lib`, `psapi`).
- **C/C++ стражи**:
  - `nexus_llama/nexus/core/titan/tests/isa.cpp`: проверка MSVC `GGML_SSE42` и `__declspec(noinline)` вместо `[[gnu::noinline]]`, учёт поведения `ggml-cpu-impl.h` для `sse42`.
  - `nexus_llama/nexus/titan/binding.c`: `__declspec(thread)` под `_MSC_VER`, `_Thread_local` под GCC/Linux.
  - `nexus_llama/nexus/titan/tests/concurrency.c`, `cache-threads.c`: Win32 `CreateThread` / `SYNCHRONIZATION_BARRIER` под `_WIN32`, `pthread` на POSIX.
  - `nexus_llama/nexus/titan/tests/contract.cmake`, `cache-contract.cmake`, `placement.py`: ветки `MSVC_HOST` (`dumpbin`, `lib /list`, `/MAP`, нормализация хвостовых нулей UCRT `%a`).
- **Выявленные и устранённые баги**:
  - `nexus_llama/nexus/core/titan/tests/guard.cpp`: устранено UB C++20 в `Pause::marker()` (повторный `std::latch::count_down()` при нулевом счётчике, вызывавший `0xc0000409` в MSVC STL).
  - `nexus_llama/nexus/core/titan/host/limits.hpp`: путь модели на `_WIN32` передаётся в `std::filesystem::path` через `std::u8string`, исправляя `model_not_found` на кириллических путях.
- **Python (`nexus_simple/_titan_isa.py`, `start.py`, `tests/test_titan_isa.py`, `tests/test_titan_cpu.py`)**: допуск Windows x64 через Win32 `IsProcessorFeaturePresent`, суффикс `.exe` и проверка MSVC `.map`.

---

## 2. Базовая линия эталона v0.7.4 (стенд N09d, `STOCK_BASELINE_ONLY`)

> Проверка выполнена по инструкции [TITAN-WINDOWS-BENCHMARK.ru.md](../TITAN-WINDOWS-BENCHMARK.ru.md). Штатный снимок Nexus v0.7.4 (`ca8ba5d...`) не изменялся. В ходе первого нативного запуска на Windows/MSVC были выявлены и исправлены две несовместимости (в вызове компоновщика стенда и в `nexus_llama/nexus/titan/tests/consumer.c`), после чего базовый прогон завершился со статусом **`STOCK_BASELINE_ONLY`**.

| Поле | Значение |
|---|---|
| Стенд | `Nexus-Titan-N09d-Windows-stand.zip` (исходный SHA-256: `1ffac13d5cab38c631a71e3b5feb355b49b0be4592d8e938922edc874951cd30`, с локальным фиксом `/link` в `runner/stock.py`) |
| Проверяемый движок (stock v0.7.4) | `ca8ba5dcb3c320b23a0d600673d9ead735b5af7b` (без изменений) |
| Источник ABI-тестов (Titan 0.8.10) | `0a7e6235568e33e508b87ab349344ca132510d24` + фикс `_WIN32` в `nexus_llama/nexus/titan/tests/consumer.c` |
| CPU-профиль (проба) | `sse42`: OK (`missing: []`), `avx`: OK (`missing: []`), `avx2`: OK (`missing: []`), `avx512`: недоступен (`avx512bw`, `avx512cd`, `avx512dq`, `avx512f`, `avx512vl`, `os_state`, `xcr0`) |
| Итог `inventory` / `probe` / `stock` | `INVENTORY` / `PROBE_ONLY` / **`STOCK_BASELINE_ONLY`** (exit code `0`, `ggml_c_cpp_arch: SSE4.2`) |
| Пройдено `CTest` (stock v0.7.4, Release) | **20 / 20** (100%) |
| Клиентский smoke-тест (`doctor → ask → verify`) | `backend: CPU`, `text: "XX"`, `flows: [0, 1, 2, "auto"]`, `equal_ids_and_text: true` |
| C ABI (`dumpbin` / `consumer.c` / `layout.c`) | `active_symbols: 30`; `C ABI decisions=12288 callbacks=4654 suffixes=257 cache_modes=4 ledger=4d5e6fab195a76ab`; `layout_rows: 114` (`layout_sha256: a2413acfb02f43b47e56fb9097a9a5a40a8447d9ec629ba3780a933432a8f275`) |
| SHA-256 артефактов эталона | `worker_sha256: ac1ca6807f0a9b3dc684c892ded6e11988240a6f547297e83e137d320e009e77`, `archive_sha256: 3b9a5c96d1fcbe99bfb68a00f7b96561a096548031bf0b9ce6eb2f66eaf51b05`, `fixture_sha256: fa38dab7d8c6757fd809cd23c68f8363a21e3ff66a7d99e0569eb523eb9008cb` |

### Выявленные и исправленные несовместимости N09d
1. **Прогон 1 → `BLOCKED` (`compile-consumer_failed`)**: в `runner/stock.py` передача `nexus.lib` шла под глобальным `/TC` без `/link`. Исправлено переносом `["/link", *link]` после `/Fe`.
2. **Прогон 2 → `BLOCKED` (`consumer_failed`)**: в `consumer.c:168` проверялось `!host.total_memory && !host.available_memory` (Linux-only); под `_WIN32` учтён возврат физической RAM через `GlobalMemoryStatusEx`.
3. **Прогон 3 → `STOCK_BASELINE_ONLY`**: все ворота пройдены.
