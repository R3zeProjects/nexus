# Ускорение квантованного matvec (`Q4_0 / Q8_0 / Q4_K / Q5_K / Q6_K`) в `titan_native` — замер 2026-12-15

## Цель и изменение

В `titan_native/src/numeric.cpp` добавлены SIMD row-lane ядра (SSE2, независимые строки в дорожках при сохранении строгого упорядоченного IEEE-754 `binary64`-накопления внутри каждой строки и компиляции с `-fno-fast-math -ffp-contract=off`):

- **Q4_0 (`code == 2`)**: 8-строчное (`ordered_q4_eight`), 4-строчное (`ordered_q4_four`) и поблочное (`ordered_q4_block`) декодирование + накопление без косвенных вызовов `quant->unpack` и `opts.reduce`.
- **Q8_0 (`code == 8`)**: 8-строчное (`ordered_q8_eight`), 4-строчное (`ordered_q8_four`) и поблочное (`ordered_q8_block`).
- **Q4_K (`code == 12`) и Q5_K (`code == 13`)**: 4-строчное (`ordered_affine_k_four<4|5>`) и поблочное (`ordered_affine_k_block<4|5>`) декодирование с однократным `decode_fp16` масштабов на суперблок (256 весов) вместо 16 вызовов `numeric::decode` с проверкой `fegetround()/_mm_getcsr()`.
- **Q6_K (`code == 14`)**: 4-строчное (`ordered_q6k_four`) и поблочное (`ordered_q6k_block`).
- **F32 (`code == 0`) и Q2_K/Q3_K (`code == 10, 11`)**: `ordered_f32` (`ordered_head_four`) и `ordered_k` включены для всех архитектур, а не только `llama`.
- Все пути ошибок (`nonfinite_weight`, `output_overflow`, `cancelled`, некорректный `FP16` масштаб) сохраняют точную семантику отката на исходный поблочный путь.

## Методика

- Скрипт: `benchmarks/engine_simd_rowlane/run.py`
- Артефакт данных: `benchmarks/engine_simd_rowlane/result-cpu.json`
- Окружение: Linux x86_64 (WSL2, GCC 14.2.0, `-std=c++23 -Werror -fno-fast-math`), AMD Ryzen 7 PRO 1700X, привязка `taskset -c 0` (1 физическое ядро).
- Сравнение: `baseline` (`engine 0.8.60`, до оптимизации `numeric.cpp`) против `optimized` (`engine 0.8.61`).
- Модель: детерминированный GGUF с ширинами `dim=1024, ffn=3072, heads=16, kv_heads=4, head_dim=64, layers=4, vocab=265`, вход 8 токенов, 6 шагов генерации, окно `1 MiB`, 2 прогрева + 5 чередующихся пар AB/BA.
- Контроль шума A/A (`llama_q4_k`, `optimized` vs `optimized`): медиана `467.60 ms` vs `477.79 ms`, отношение `0.979` (~2.1% шум).

## Результаты (1 физическое ядро, медиана 5 пар AB/BA)

| Профиль | Размер | Baseline (`0.8.60`) | Optimized (`0.8.61`) | Ускорение | Сокращение времени | Диапазон пар | Побитовое совпадение (`stdout_digest_exact`) |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `llama_q4_0` | 26.21 MiB | `2709.80 ms` | `408.68 ms` | **`6.63×`** | `−84.92%` | `6.46×–6.81×` | `true` |
| `qwen2_q4_0` | 26.23 MiB | `2741.60 ms` | `421.50 ms` | **`6.50×`** | `−84.63%` | `6.14×–6.55×` | `true` |
| `llama_q8_0` | 49.47 MiB | `2702.32 ms` | `509.86 ms` | **`5.30×`** | `−81.13%` | `5.03×–5.43×` | `true` |
| `qwen2_q8_0` | 49.49 MiB | `2776.60 ms` | `526.00 ms` | **`5.28×`** | `−81.06%` | `5.28×–5.80×` | `true` |
| `llama_q5_k` | 32.02 MiB | `2657.43 ms` | `556.66 ms` | **`4.77×`** | `−79.05%` | `4.75×–4.94×` | `true` |
| `llama_q4_k` | 26.21 MiB | `1747.76 ms` | `463.85 ms` | **`3.77×`** | `−73.46%` | `3.55×–3.84×` | `true` |
| `llama_q6_k` | 38.20 MiB | `2007.31 ms` | `647.67 ms` | **`3.10×`** | `−67.73%` | `2.93×–3.74×` | `true` |

## Проверка корректности

- Полный набор `ctest` (Linux GCC 14.2.0): **825 / 825 PASS** (0 сбоев).
- S0-аудит (`titan_native/tools/audit.py`): **PASS**.
- Во всех 7 профилях и всех 35 прогонах `ids_equal: true` и `stdout_digest_exact: true` (побитово идентичные ID и JSON-кадры).
