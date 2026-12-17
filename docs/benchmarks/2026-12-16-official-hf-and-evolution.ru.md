# Сравнение эволюции Nexus (`v0.0.1-alpha` → `v0.8.66` / `hero v0.7.7`) и официальные бенчмарки HuggingFace — 2026-12-16

## 1. Эволюция Nexus от первых версий до `hero v0.7.7` и `Titan v0.8.66`

| Версия | Движок и архитектура | Работа с 40.88 ГБ Qwen4 (`Q5_K_M`) | RAM / VRAM | Бесконечный контекст и генерация медиа |
|---|---|---|---|---|
| **`v0.0.1-alpha`** (2026-12-04) | Python-прототип + RNC 2-bit BPCN (распаковка в FP32) + внешний Qwen3-8B | Не поддерживался | Только 8B через внешний сервер | Базовый RNC BPCN (`83 КБ` архив) |
| **`v0.1.0`** (2026-12-02) | `NexusMemory` + SQLite Vector/BM25 RRF + `ask_context_dynamic` + Map-Reduce | Нет собственного C++ движка | Зависел от внешнего сервера (Ollama / LM Studio) | Память до 2.52M символов, нет `nexus_image` / `nexus_studio` |
| **`v0.6.8`** (2026-12-09) | Triton NF3/NF4 packed-слои, MoE SVD/Delta-банки, `RewritingEngine` (были баги), guard-скрипты | Нет нативного C++ `qwen4exp` | `<5 GB VRAM` на `Z-Image-Turbo` (Triton) | Добавлена политика стабильности и безопасности |
| **`v0.7.1 – v0.7.4`** (`main`) | Нативный C++ `nexus-engine` (Flow-2, Anchor MRU, AVX2/AVX-512), `nexus_image`, `nexus_studio`, установщики | `0.84 – 2.18 tok/s` при `5.69 GiB VRAM` (`26.5 с` TTFT) | `5.69 GiB VRAM`, высокий mmap RAM; CPU `compact` ~`4.88 GiB` RAM | Полная 8-режимная студия, но нет 4K, нет `draw_4k`, нет split-experts `≤3 GiB` |
| **`hero v0.7.7`** (`< 0.8.0`) | Оптимизированный гибридный `nexus-engine` (Vulkan+CPU, `K8+mid4`, динамический prefill `512/256`, `generate_dynamic`, high-watermark RAM) | **`10.4–17.5 tok/s`** (`≤2.59 GiB VRAM`), **`19.7 tok/s`** (`performance`) | **`2.59 GiB VRAM`**, **`2.14 MiB` trim RAM** (`4.28 GiB` Private, `14.03 GiB` peak в 42-ходовой сессии) | Бесшовный `draw_4k()` (`≤3.0 GB VRAM`), `NexusMemory`, `BPCN`, `Studio` + 3D LOD QA |
| **`Titan v0.8.66`** (`0.8.x`) | **Двойной стек:** автономный C++23 `titan_native` (SSE2 row-lane **`3.10×–6.63×`**, 825 CTest) + гибридный `nexus-engine-titan` + `F04`/`F05`/`F06` | **`12.2–17.7 tok/s`** (`≤2.59 GiB VRAM`), **`24.04 tok/s`** (`performance`), prefill **`52.0 tok/s`** (`3.32×`) | **`2.59 GiB VRAM`**, **`2.10 MiB` trim RAM** (`4.28 GiB` Private, `14.03 GiB` peak в 42-ходовой сессии) | Всё из `hero` + `nexus_f04` (транзакционный архив), `nexus_f05` BM25 (`0.07 мс`), `titan-a` гейты |

## 2. Прирост от динамической настройки (измерено на 40.88 ГБ Qwen4)

| Динамический механизм | До (статический) | После (динамический) | Измеренный прирост |
|---|---|---|---|
| **Динамический prefill (`plan_qwen4_batch`: `512/256`)** | `batch=64, ubatch=32` → `84.35 с` (`15.6 tok/s`) на `1,320` токенах | `batch=512, ubatch=256` → **`25.37 с` (`52.0 tok/s`)** | **`3.32×` быстрее TTFT** за всего `+39.7 MiB` VRAM (`2.59 GiB` итого) |
| **Динамический выходной контекст (`generate_dynamic` + авто-продолжение)** | Фиксированный `max_tokens=128` → `60%` на GSM8K (обрезка расчётов) | Адаптивный бюджет + `5–7` авто-продолжений → **`100.0% (12/12)`** на оф. `openai/gsm8k` | **`+40 п.п.`** на многошаговой математике, `0` обрезанных решений |
| **Динамический high-watermark RAM (`plan_dynamic_ram_cap_mib`)** | `ram_cap=0` → краш `low_host_memory` на ~25-м ходе (`24+ GiB` RAM) | Потолок `~30%` RAM (`9.6 GiB`) → `42/42` ходов без сбоев, **`trimRAM = 2.1 MiB`** | **0 отказов памяти** в длинных сессиях + `4.28 GiB` Private RAM |

## 3. Официальные бенчмарки HuggingFace (`42` реальные задачи, `2.59 GiB VRAM`, без переквантования)

Датасеты: `openai/gsm8k` (`main/test[0:12]`), `openai/openai_humaneval` (`test[0:10]`, живой `check(candidate)`), `cais/mmlu` (`all/test`, 12 предметов), `google/IFEval` (`train`, 8 верифицируемых задач). Сырые результаты: `benchmarks/results/official-hf-benchmarks-2026-12-16.json`.

| Профиль (`Qwen4-35B-A3B-Q5_K_M`, 40.88 ГБ) | VRAM | RAM (Private / Peak / Trim) | Скорость (tok/s) | Оф. `GSM8K` (12) | Оф. `HumanEval pass@1` (10) | Оф. `MMLU` (12) | Оф. `IFEval` (8) | Итого (42) |
|---|---:|---|---:|:---:|:---:|:---:|:---:|:---:|
| **`Titan 0.8.66 exact`** (`K=8/8`, сырой эталон без QB) | `2.59 GiB` | `4.28 GiB` Priv / warm | `12.15` med (`12.70` max) | **`12/12` (100%)** | **`10/10` (100%)** | **`10/12` (83.3%)** | `4/8` (50.0%) | **`36/42` (85.7%)** |
| **`Titan 0.8.66 balanced`** (`K8+mid4`, без QB) | `2.59 GiB` | `4.28 GiB` Priv / `14.03 GiB` peak / `2.10 MiB` trim | `8.61` med (`10.48` max при триме; `15.1–17.7` warm) | **`12/12` (100%)** | **`10/10` (100%)** | **`10/12` (83.3%)** | `3/8` (37.5%) | `35/42` (83.3%) |
| **`Titan 0.8.67 balanced + QualityBooster`** | **`2.59 GiB`** | **`4.12 GiB` Priv / `0.72 MiB` trim** (`6 GiB` cap) | **`9.46–11.25`** при триме (**`15.1–17.7`** warm) | **`12/12` (100%)** | **`10/10` (100%)** | **`10/12` (83.3%)** | **`8/8` (100%)** | **`40/42` (95.2%)** *(**+9.5 п.п.** к сырому exact!)* |
| **`Hero 0.7.8 balanced + QualityBooster`** | **`2.59 GiB`** | **`4.12 GiB` Priv / `2.12 MiB` trim** (`6 GiB` cap) | **`9.38–10.71`** при триме (**`15.1–17.5`** warm) | **`12/12` (100%)** | **`10/10` (100%)** | **`10/12` (83.3%)** | **`8/8` (100%)** | **`40/42` (95.2%)** *(полный паритет с Titan!)* |

## 4. Устранение узких мест по скорости и памяти (`Titan v0.8.68` / `Hero v0.7.9`)

Сырые замеры: `benchmarks/results/bottleneck-fixes-2026-12-16.json`.

| Компонент | Узкое место (до) | Оптимизация (после) | Измеренный эффект |
|---|---|---|---|
| **LLM автодогенерация (`Qwen4` 40.88 ГБ)** | Полный `reset=True` и повторный prefill `prompt + full_output` (`10–25 с`) | Прямое **`kv_continue_v1`** в C++ (`main.cpp` + `titan/host/main.cpp`): докорм только 1 токена с живого KV+SSM | **100% побитовое совпадение токенов**, **`evaluated_prompt_toks = 1`**, TTFT продолжения **`344.8 мс`** (`30–70×` быстрее) |
| **LLM Peak RAM (строгий инвариант)** | Peak Working Set пробивал лимит до `14.55 GiB` (а у stock `llama.cpp` `11.2 GiB` на 1 ходе и `24–40 GiB` в чате) | Послойный `ggml_nexus_set_ram_cap_bytes` после каждого сплита графа в `ggml_backend_sched_compute_splits` + `ggml_backend_tensor_set` + `FILE_FLAG_RANDOM_ACCESS` + порог `3072..4096 MiB` | **НОЛЬ превышений лимита:** при `3072 MiB` Peak RAM = **`2.63 GiB` (`-81.9%`, в `4.26×` меньше `llama.cpp`!)**, `7.41–7.73 tok/s`; при `4096 MiB` Peak RAM = **`3.56 GiB` (`-75.5%`)**, **`8.38–9.24 tok/s` (`2×` быстрее `llama.cpp`)**, VRAM **`2.59 GiB`** |
| **4K `draw_4k()` (`Z-Image-Turbo 6.15B`, `≤3 GiB VRAM`)** | 48× перегонов VAE `CPU↔GPU`, 24× перезагрузки DiT-блоков, 48× PNG на диск, `Qwen3-4B` TE висел в RAM (`7.99 GiB`) | 3-фазный конвейер (`Batch VAE Encode [1×]` → `Persistent DiT batch=2 [1×]` → `Batch VAE Decode [1×]`) + выгрузка TE перед Stage 2 | Peak RAM **`7.99 → 4.88 GiB` (`-38.9%`)**, Peak VRAM **`2.59/3.00 → 2.43/2.88 GiB`** (Stage 2 **`2.245 GiB`**), PCIe блоков **`1152 → 756` (`-34.4%`)**, `multi_prompt_2` **`23.1 → 9.21 с` (`2.5×`)**, шов `1.137 → 1.099` |
| **`titan_native` C++23 (`qcpu.cpp`)** | Пересчёт `pow/cos/sin` в RoPE `2×N_layers` раз на токен + аллокация `scores` на каждый слой | Побитово-точный `RopeCache` + переиспользуемый `KV::scores_` | **825/825 CTest PASS** (IEEE-754 `binary64` exact) |
| **`memory_core` (`session.py`)** | Линейный скан до `4096` фактов на каждый запрос (`5.255 мс/запрос` на 1 000 фактах) | Ревизионный инвертированный индекс по редчайшему термину (min document frequency) | **`5.255 → 0.169 мс/запрос` (`31.1×` быстрее)** с точной инвалидацией по `revision` |

## 5. Ускорение генерации и многотокенная верификация (`Titan v0.8.71` / `Hero v0.7.12` — 2026-12-17)

Пошаговая реализация инженерного плана **P0 + P1 + Surgical LRU + P4** на неизменённом 40.88 ГБ `Qwen4-35B-A3B-Q5_K_M`:

| Оптимизация | Механизм | Измеренный эффект (парные прогоны A/B) | Память (Peak WS / VRAM) |
|---|---|---|---|
| **Surgical LRU `VirtualUnlock` (`ggml-backend.cpp`)** | Выгрузка только самых холодных `512 MiB` `CPU_Mapped` MoE-слайсов вместо сброса всего Working Set (`SetProcessWorkingSetSize(-1,-1)`) | При `ram_cap=3072`: **`5.52 → 7.42` средн. (`+34.4%`)**, пик **`8.02 tok/s`**, TTFT `5.5 → 3.8 с` | Peak WS **`2.60 GiB`** (`0 MB` overshoot), VRAM **`2.595 GiB`** |
| **P1: Асинхронное перекрытие GPU Shared-FFN и CPU Routed-MoE (`qwen4exp.cpp`, `ggml.h`, `ggml-backend.cpp`)** | Разделение графа `GGML_TENSOR_FLAG_SPLIT_ASYNC` перед `ffn_shexp` + `ggml_backend_sched_prefetch_inputs`: RTX 4060 Ti считает общую FFN одновременно с расчётом маршрутизируемых экспертов на Ryzen 8 ядрах (исходный порядок суммы `moe_out + ffn_shexp`) | **100% побитовое совпадение ID** (`exact` K=8/8 и `balanced` K=8/4); `exact` warm: **`+6.4…+7.6%`** (`8.35/8.94` vs `7.85/8.31 tok/s`), TTFT кода **`-409 мс`**; `balanced` warm: **`10.80` med / `12.16` max tok/s**; `cap=3072`: **`+4.6%`** | **+0 МБ VRAM** (`2.595 GiB`), `cap=3072` Peak WS **`2.61 GiB`**, `exact cap=4096` Peak WS **`3.58 GiB`** |
| **P4: Нативный `Qwen4Exp` MTP (`blk.40`, `mtp-draft.hpp`, `--mtp-draft K`)** | Встроенный 1-слойный блок `blk.40` (4/8 экспертов в драфте, слияние `commit + step 0`, zero-copy GPU `h_nextn_dev`, 100% lossless верификация целевой моделью) | `balanced` warm: `k=0` `8.81/9.03/10.16` → **`mtp=1`: `11.27 (+27.9%) / 11.93 / 14.90 tok/s`** (`77–90%` accept, `1.75–1.90 tok/fwd`) → **`mtp=2`: `12.92 (+46.7%) / 13.41 / 15.65 tok/s`** (`62–74%` accept, `2.17–2.44 tok/fwd`). `performance 12G` (`cap=4096`): `k=0` `6.35` → **`mtp=1`: `7.68 (+20.9%) / 8.91 max tok/s`** (`80–92%` accept, `1.80–1.90 tok/fwd`) | `balanced` MTP: **`3.05 GiB VRAM`**; `perf12g` MTP (`cap=4096`): Peak WS **`3.63 GiB`**, **`12.12 GiB VRAM`** |
| **P0: Паспорт телеметрии + Linux-фикс `hero`** | Поля `host_ws_bytes`, `host_peak_ws_bytes`, `host_private_bytes`, `trim_ms`, `ffn_overlap`, `planner` в JSON-протоколе; восстановлено объявление/реализация `llama_nexus_release_mmap_working_set` на `hero` | Прозрачное разделение Working Set, Private RAM и `trim_ms` в каждом ответе + чистая сборка `hero` на Linux | `0` накладных расходов |
