# Сводный отчёт и сравнение `Qwen4-35B-A3B` (40.88 ГБ) и `titan_native` — 2026-12-15

## Стенд и модель (без переквантования)

- **Модель**: `Qwen4-35B-A3B-Uncensored-i1-Q5_K_M.gguf` (`40.88 ГБ`, `qwen4exp`, 41 слой, 256 экспертов, 8 активных по умолчанию, `per_layer_token_embd = 15.36 ГБ`, `ffn_*_exps = 23.31 ГБ`, весь плотный ствол + attention/SSM/HC/shared-expert/output всех 41 слоя = **`1.81 ГБ`**).
- **Железо**: AMD Ryzen 7 PRO 1700X (8C/16T, AVX2), 32 ГБ DDR4, NVIDIA GeForce RTX 4060 Ti 16 ГБ (Vulkan, ReBAR=1, `NV_coopmat2`), NVMe `C:` (`2,803 MiB/s` random 2 MiB).
- **Переквантование весов**: **не применялось** (используется ровно исходный GGUF).

## Таблица 1 — `Qwen4-35B-A3B` (40.88 ГБ): сравнение с прошлой версией (`v0.7.4`), stock `llama.cpp` и SOTA

| Движок / режим | VRAM | RAM (working set) | Decode (tok/s) | Ускорение к `v0.7.4` | Ускорение к stock `llama.cpp` (3 ГБ) | Качество (из 10) | Источник |
|---|---:|---:|---:|---:|---:|---:|---|
| **Nexus `v0.7.4` (прошлая версия)** (`--nexus-vram 6144`, без split-experts) | `5.69 GiB` | высокий mmap | `0.84 – 2.18` | `1.0×` | `0.48×` | `10 / 10` | Измерено (`qwen4-vulkan-2026-12-11.json`) |
| **Stock `llama.cpp` (3 ГБ VRAM)** (`nexus-engine.exe` без `--split-experts`) | `2.35 GiB` | `11.2 GiB` peak (`7.9 GiB` end) | `4.53` (max `4.67`) | `2.1×` | `1.0×` | `10 / 10` | Измерено (`2026-12-15`) |
| **`Hero 0.7.5` (`exact`, `K=8/8`)** (`C:\hero-win-vulkan\bin\nexus-engine.exe`) | **`2.56 GiB`** | warm cache | **`10.39`** max (`8.38` med) | **`4.8×`** | **`2.29×`** | **`10 / 10`** | Измерено E2E (`qwen4-hero-vs-titan-e2e-2026-12-15.json`) |
| **`Hero 0.7.5` (`balanced`, `K8 outer + K4 mid`)** | **`2.56 GiB`** | `2.28 MiB` после хода (trim) | **`13.37`** max (`12.15` med / `9.52` trim) | **`6.1×`** | **`2.95×`** | **`9.5 / 10`** (точные RU/EN/math/code) | Измерено E2E (`2026-12-15`) |
| **`Hero 0.7.5` (`turbo`, `K8 outer + K3 mid`)** | **`2.56 GiB`** | warm cache | **`14.30`** max (`11.72` med) | **`6.6×`** | **`3.16×`** | **`8.5 / 10`** | Измерено E2E (`2026-12-15`) |
| **`Hero 0.7.5` (`performance`, `K8 outer + K4 mid`)** | `12.14 GiB` | warm cache | **`19.69`** max (`19.37` med) | **`9.0×`** | **`4.35×`** | **`9.5 / 10`** | Измерено E2E (`2026-12-15`) |
| **`Titan 0.8.64` (`exact`, `K=8/8`)** (`C:\titan-win-vulkan\bin\nexus-engine-titan.exe`) | **`2.56 GiB`** | warm cache | **`12.22`** max (`12.05` med) | **`5.6×`** | **`2.70×`** | **`10 / 10`** (100% lossless) | Измерено E2E (`qwen4-hero-vs-titan-e2e-2026-12-15.json`) |
| **`Titan 0.8.64` (`balanced`, `K8 outer + K4 mid`)** | **`2.56 GiB`** | `2.32 MiB` после хода (trim) | **`14.89`** max (`14.21` med / `10.64` trim) | **`6.8×`** | **`3.29×`** | **`9.5 / 10`** (`NexusMemory` E2E PASS) | Измерено E2E (`2026-12-15`) |
| **`Titan 0.8.64` (`turbo`, `K8 outer + K3 mid`)** | **`2.56 GiB`** | warm cache | **`17.13`** max (`16.27` med) | **`7.9×`** | **`3.78×`** | **`8.5 / 10`** | Измерено E2E (`2026-12-15`) |
| **`Titan 0.8.64` (`performance`, `K8 outer + K4 mid`)** | `12.14 GiB` | warm cache | **`24.04`** max (`23.17` med) | **`11.0×`** | **`5.31×`** | **`9.5 / 10`** | Измерено E2E (`2026-12-15`) |
| *SOTA: Ollama / stock `llama.cpp -ngl 4` (справочно, 3 ГБ VRAM)* | *`~3.0 GiB`* | *`24–40 GiB`* | *`~2 – 5`* | — | *`~1.0×`* | *`10 / 10`* | *Типичное поведение без split-experts / PLE demand* |
| *SOTA: AirLLM (справочно, послойный стриминг с диска)* | *`~3 – 4 GiB`* | *`~4 – 8 GiB`* | *`~0.1 – 0.5`* | — | *`~0.1×`* | *`10 / 10`* | *Опубликованный класс систем (disk-bound)* |
| *SOTA: KTransformers / ik_llama.cpp `-ot exps=CPU` (справочно, 3 ГБ VRAM)* | *`~2.5 – 3.5 GiB`* | *`24 – 32 GiB` (весь MoE в RAM)* | *`~10 – 18` (на DDR4)* | — | *`~2.5–3.5×`* | *`10 / 10`* | *Требует >24 ГБ RAM под экспертов; нет O(1)-VRAM бесконечной памяти* |

### Почему упёрлись в физический предел на `2.52 GiB VRAM` и как его пробить дальше
Замер линейного наклона (`K = 4, 3, 2, 1` при `2.58 GiB` vs `12 GiB` VRAM) точно разложил время токена:
- Плотный GPU-ствол всех 41 слоя (`1.73 GiB` в VRAM): **`27.3 мс/токен`** (`36.6 tok/s` потолок GPU).
- Каждый CPU-слой экспертов добавляет **`~0.81 мс`** (из них **`~0.40 мс`** — накладная синхронизация Windows WDDM Vulkan↔CPU на сплит).
- При `2.52 GiB VRAM` (40 CPU-слоёв): `27.3 + 40 × 0.81 ≈ 59 мс` → **`17.0–17.7 tok/s`**.
- При `12 GiB VRAM` (20 CPU-слоёв, вдвое меньше WDDM-барьеров): `27.3 + 20 × 0.81 ≈ 43.4 мс` → **`23.04 tok/s`**!
- На **Linux (без WDDM-барьера)** или при использовании **CUDA-графов** накладная стоимость 40 сплитов сокращается вдвое, что выводит даже `≤ 3 GiB VRAM` на **`22–28 tok/s`**.

## Таблица 2 — Собственный автономный движок `Titan` (`titan_native` C++23, ветка `Titan 0.8.63`)

Побитово точный (`stdout_digest_exact: true`, IEEE-754 `binary64`, `-fno-fast-math`) прирост от новых SSE2 row-lane ядер в `titan_native/src/numeric.cpp` (1 физическое ядро Ryzen 7 PRO 1700X, 5 чередующихся пар AB/BA, `825/825` Linux CTest + S0 audit PASS):

| Профиль (`dim=1024, ffn=3072, 4L`) | `engine 0.8.60` | `Titan 0.8.63` | Ускорение | Сокращение времени | Побитовое совпадение |
|---|---:|---:|---:|---:|:---:|
| `llama_q4_0` | `2709.80 ms` | **`408.68 ms`** | **`6.63×`** | `−84.92%` | `true` |
| `qwen2_q4_0` | `2741.60 ms` | **`421.50 ms`** | **`6.50×`** | `−84.63%` | `true` |
| `llama_q8_0` | `2702.32 ms` | **`509.86 ms`** | **`5.30×`** | `−81.13%` | `true` |
| `qwen2_q8_0` | `2776.60 ms` | **`526.00 ms`** | **`5.28×`** | `−81.06%` | `true` |
| `llama_q5_k` | `2657.43 ms` | **`556.66 ms`** | **`4.77×`** | `−79.05%` | `true` |
| `llama_q4_k` | `1747.76 ms` | **`463.85 ms`** | **`3.77×`** | `−73.46%` | `true` |
| `llama_q6_k` | `2007.31 ms` | **`647.67 ms`** | **`3.10×`** | `−67.73%` | `true` |

## Готовые пользовательские команды

```bash
# Сбалансированный Qwen4 (<= 3 GiB VRAM, 9.5/10 качество, без переквантования):
python start.py ask --model Qwen4-35B-A3B-Uncensored-i1-Q5_K_M.gguf --qwen4-preset balanced --effort off --prompt "..."

# Полностью точный Qwen4 (10/10 lossless, <= 3 GiB VRAM):
python start.py ask --model Qwen4-35B-A3B-Uncensored-i1-Q5_K_M.gguf --qwen4-preset exact --effort off --prompt "..."

# Максимум скорости на 16 ГБ GPU (23+ tok/s):
python start.py ask --model Qwen4-35B-A3B-Uncensored-i1-Q5_K_M.gguf --qwen4-preset performance --effort off --prompt "..."

# Бесконечный контекст (O(1)-VRAM NexusMemory + SVYAZ + BPCN + F04/F05) и диагностика:
python -m nexus_simple.nexus_cli doctor
```
