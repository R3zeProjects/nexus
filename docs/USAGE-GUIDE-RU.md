# Nexus AI v0.7.4 — Подробное руководство пользователя (Linux и Windows)

> **English version:** [docs/USAGE-GUIDE.md](USAGE-GUIDE.md)

Полное пошаговое руководство по установке, автоматическому подбору инструкций процессора (CPU ISA), выбору профилей под железо и примерам запуска всех режимов **Nexus AI `v0.7.3`** на **Windows 10/11** и **Linux (Ubuntu 22.04+, Debian 12+, Fedora, Arch)**.

---

## Содержание

1. [Требования к железу и выбор профиля](#1-требования-к-железу-и-выбор-профиля)
2. [Установка на Windows и Linux](#2-установка-на-windows-и-linux)
3. [Автоматический подбор CPU ISA (`AVX-512 / AVX2 / AVX / SSE4.2`)](#3-автоматический-подбор-cpu-isa-avx-512--avx2--avx--sse42)
4. [Режим 1 — Бесконечная память (`NexusMemory`)](#4-режим-1--бесконечная-память-nexusmemory)
5. [Режим 2 — Нативный LLM-движок (`Qwen4-35B` MoE и `Qwen3-8B` MRU)](#5-режим-2--нативный-llm-движок-qwen4-35b-moe-и-qwen3-8b-mru)
6. [Режим 3 — Переписывание текста и промптов (`RewritingEngine`)](#6-режим-3--переписывание-текста-и-промптов-rewritingengine)
7. [Режим 4 — Генерация фото (`Z-Image-Turbo 6.15B` + Triton NF4→FP8)](#7-режим-4--генерация-фото-z-image-turbo-615b--triton-nf4fp8)
8. [Режим 5 — Масочное редактирование $C^1$ (`nexus edit`)](#8-режим-5--масочное-редактирование-c1-nexus-edit)
9. [Режим 6 — Видео, музыка, SFX, озвучка и Image-to-3D (`.glb`)](#9-режим-6--видео-музыка-sfx-озвучка-и-image-to-3d-glb)
10. [Режим 7 — Автономная генерация кодовых проектов и самопочинка](#10-режим-7--автономная-генерация-кодовых-проектов-и-самопочинка)
11. [Частые проблемы и решения](#11-частые-проблемы-и-решения)

---

## 1. Требования к железу и выбор профиля

| Сценарий | Минимум | Рекомендуется | Профиль / параметры |
|---|---|---|---|
| **Ядро `NexusMemory` + CLI** | Любой x86-64 / ARM64 CPU, 2 ГБ RAM | 8+ ГБ RAM | Zero-dep ядро (`pip install -e .`) |
| **Нативная 8B LLM (`Qwen3-8B` GGUF)** | 8 ГБ RAM, CPU SSE4.2+ | 16 ГБ RAM, AVX2 / AVX-512 | `--dense-policy anchor --dense-window-mib 1536` |
| **Нативная 35B MoE (`Qwen4-35B-A3B`)** | 12 ГБ RAM, CPU AVX2+ | 32 ГБ RAM, AVX2 / AVX-512 | `compact` (`batch=16`, `expert_window_mib=3072`, ~4.9 ГБ RAM) |
| **Генерация фото (`Z-Image-Turbo 6.15B`)** | 4–6 ГБ CUDA VRAM | 8–16 ГБ CUDA VRAM + Triton | `nano` (<4 ГБ), `ultra` (~4.3 ГБ), `eco` (~5.0 ГБ), `max_speed` (>18 ГБ) |
| **Полная студия (Видео / Звук / 3D / Код)** | 16 ГБ RAM, 8 ГБ VRAM | 32 ГБ RAM, 12–16 ГБ VRAM | `nexus studio` + профиль `eco` |

Проверить своё окружение в любой момент:

```bash
nexus doctor
```

---

## 2. Установка на Windows и Linux

### Windows 10 / 11 (двойной клик или PowerShell)

**Самый простой способ (без терминала):** дважды кликните по файлу **`Install-Nexus.bat`** в папке проекта. Установщик сам проверит Python 3.10+ (предложит поставить автоматически через `winget`, если его нет), создаст чистое окружение `.venv`, даст выбрать режим (**1 — Стандартный / 2 — Лёгкий / 3 — Полный NVIDIA GPU**), скачает и проверит `nexus-engine.exe` по SHA-256 и создаст ярлыки **`Start-Nexus-Studio.bat`** и **`Nexus-Doctor.bat`**.

Или через PowerShell:

```powershell
git clone https://github.com/R3zeProjects/nexus.git
cd nexus
.\install.ps1                    # пошаговый интерактивный установщик
# Автоматическая установка с NVIDIA CUDA + Triton:
.\install.ps1 -Preset gpu -NonInteractive
```

### Linux (Ubuntu 22.04+, Debian 12+, Fedora, Arch)

```bash
git clone https://github.com/R3zeProjects/nexus.git
cd nexus
chmod +x install.sh
./install.sh                     # пошаговый установщик (сам создаст .venv и ./start-nexus-studio.sh)
# Автоматическая установка с NVIDIA CUDA + Triton:
./install.sh --preset gpu --yes
```

### Минимальная установка (только память, 0 зависимостей)

```bash
pip install -e .
nexus doctor
```

### Сборка `nexus-engine` из исходников (если нужны правки C++ или ARM64/macOS)

- **Windows (MSVC + Ninja, в том числе с кириллицей в пути Visual Studio):**
  ```powershell
  python start.py build --isa auto --jobs 8
  ```
- **Linux (GCC/Clang + CMake + Ninja):**
  ```bash
  sudo apt install -y build-essential cmake ninja-build
  python3 start.py build --isa auto --jobs "$(nproc)"
  ```

---

## 3. Автоматический подбор CPU ISA (`AVX-512 / AVX2 / AVX / SSE4.2`)

В `v0.7.3` автоподбор работает **идентично на Windows и Linux**:

- **Windows:** Win32 `kernel32.IsProcessorFeaturePresent`
- **Linux:** разбор флагов `/proc/cpuinfo` (`avx512f+cd+bw+dq+vl`, `avx2+fma+f16c`, `avx`, `sse4_2`)
- **macOS:** `sysctl machdep.cpu.*`

| Уровень | Файл для Windows | Файл для Linux x86_64 | Цепочка отката |
|---|---|---|---|
| `avx512` | `nexus-engine-win64-avx512.exe` | `nexus-engine-linux-x86_64-avx512` | `avx512 → avx2 → avx → sse42` |
| `avx2` | `nexus-engine-win64-avx2.exe` | `nexus-engine-linux-x86_64-avx2` | `avx2 → avx → sse42` |
| `avx` | `nexus-engine-win64-avx.exe` | `nexus-engine-linux-x86_64-avx` | `avx → sse42` |
| `sse42` | `nexus-engine-win64-sse42.exe` | `nexus-engine-linux-x86_64-sse42` | `sse42` |

**Что именно проверяется:** при включённой проверке установка останавливается, если отсутствует или не совпадает SHA-256. После сверки `--list-devices` проверяет только запуск и список устройств. Это не тест всех инструкций. В Windows автоматический выбор ограничен AVX2, пока не подтверждены все нужные расширения AVX-512. В манифесте `build-only` означает, что вариант скомпилирован без проверки генерации на этом исполнителе.

```bash
# Посмотреть флаги процессора и выбранный уровень ISA
python -m nexus_simple.cpu_isa --json

# Скачать / обновить оптимальный бинарник для текущего ПК
nexus download-engine --version v0.7.3

# Принудительно выбрать уровень ISA (с авто-откатом, если не запустится)
nexus download-engine --version v0.7.3 --isa avx2
```

---

## 4. Режим 1 — Бесконечная память (`NexusMemory`)

Сочетает горячую оперативную память, холодное хранилище SQLite, мгновенный точный поиск фактов и гибридный поиск BM25 + Vector RRF с расходом O(1) VRAM.

### Через CLI

```bash
nexus memory --save-dir ./my_mem ingest --text "remember КиберМаяк|луч|янтарно-голубой"
nexus memory --save-dir ./my_mem ingest --file ./docs.txt
nexus memory --save-dir ./my_mem ask-context "Какой луч у КиберМаяка?"
nexus memory --save-dir ./my_mem stats
nexus memory --save-dir ./my_mem forget КиберМаяк
nexus memory --save-dir ./my_mem compact
```

### Через Python

```python
from nexus_simple import NexusMemory

with NexusMemory(
    save_dir="./my_mem",
    namespace="default",
    embed_provider="hash_offline",  # офлайн без моделей; либо "sentence_transformers" с `.[st]`
    literal_fact_reply=True,
) as mem:
    mem.ingest("remember CyberLighthouse|beacon|amber-cyan")
    mem.ingest("Маяк стоит на базальтовых скалах посреди ночного шторма.")

    ans = mem.ask("lookup CyberLighthouse|beacon")
    print(ans["answer"])  # -> amber-cyan

    ctx = mem.ask_context("Где стоит маяк?", top_k=3)
    print(ctx.mode, ctx.prompt_context)
```

---

## 5. Режим 2 — Нативный LLM-движок (`Qwen4-35B` MoE и `Qwen3-8B` MRU)

`nexus-engine` запускает оригинальные GGUF-веса без потери точности (F32 активации и KV-кэш), поддерживает нативный `qwen4` пре-токенизатор и укладывает 38-гигабайтные MoE-модели в ~5 ГБ RAM.

### Быстрый запрос через CLI

```bash
nexus native --model ./Qwen3-8B-Q4_K_M.gguf --window-mib 1536 "Объясни MRU-кэширование в 3 пунктах."
```

Параметр `--window-mib` ограничивает только отображённые участки весов, не всю RAM. По метаданным GGUF выбирается окно экспертов для MoE или плотное окно для dense; 0 отключает окно. Если SIMD-ядро `fused` недоступно, стандартный строгий режим допускает более медленный `reference` с теми же F32-входами и KV. GPU здесь не используется.

### Интерактивный чат и тонкая настройка (`start.py`)

```bash
# 38 ГБ Qwen4-35B-A3B MoE в ~4.9 ГБ RAM:
python start.py chat \
  --model /path/to/Qwen4-35B-A3B-Uncensored-i1-Q5_K_M.gguf \
  --profile compact \
  --expert-window-mib 3072 \
  --threads 8

# Плотная 8B модель с MRU-окном Anchor (+34.5% скорости декода против LRU):
python start.py ask \
  --model /path/to/Qwen3-8B-Q4_K_M.gguf \
  --profile balanced \
  --dense-policy anchor \
  --dense-window-mib 1536 \
  --prompt "Опиши штормовой маяк."
```

### Через Python

```python
from nexus_simple import NativeConfig, NexusSession

cfg = NativeConfig.for_model(
    "bin/nexus-engine",  # на Windows: "bin/nexus-engine.exe"
    "/path/to/Qwen4-35B-A3B-Q5_K_M.gguf",
    weight_only="fused",
    context=512,
    batch=16,
    ubatch=16,
    expert_window_mib=3072,
    threads=8,
)
with NexusSession(cfg) as session:
    reply = session.generate("Напиши короткий промпт для киберпанк-маяка.", chat=True, max_tokens=128)
    print(reply["output"])
```

---

## 6. Режим 3 — Переписывание текста и промптов (`RewritingEngine`)

Работает поверх любого локального OpenAI-совместимого сервера (`llama-server`, Ollama, LM Studio) с ограничением памяти, проверкой `finish_reason` и обходом генератора через `NexusMemory`.

```python
import asyncio
from nexus_simple import LocalLLMConfig, RewritingEngine, RewritingEngineConfig

async def main():
    llm_cfg = LocalLLMConfig(base_url="http://127.0.0.1:8080/v1", model="local-model")
    cfg = RewritingEngineConfig(style="professional", max_tokens=256)
    with RewritingEngine(llm_config=llm_cfg, config=cfg) as engine:
        res = await engine.rewrite("сделай этот текст лаконичным и деловым")
        print(res.rewritten, res.finish_reason)

asyncio.run(main())
```

---

## 7. Режим 4 — Генерация фото (`Z-Image-Turbo 6.15B` + Triton NF4→FP8)

При первом запуске модель квантуется в 4KB-выровненный кэш `.nxsb` (MappedSlab). Все последующие запуски мгновенно грузятся из кэша, объединяют `34/34` QKV и `34/34` SwiGLU слоёв и используют прямые ядра Triton NF4→FP8 (`4.99 ГБ VRAM` в профиле `eco`).

### Через CLI

```bash
nexus draw "обсидиановый маяк на штормовых скалах, янтарный и голубой луч" \
  --profile eco --width 768 --height 768 --seed 42 -o lighthouse.png
```

### Через Python

```python
import nexus_image
from nexus_image.z_image_backend import clear_heavy_zimage_sessions

res = nexus_image.draw(
    "obsidian basalt lighthouse on stormy cliffs, molten amber and electric cyan beacon, 8k",
    model_dir="/path/to/Z-Image-Turbo",  # по умолчанию на Windows: G:\mdels\Z-Image-Turbo
    profile="eco",                        # nano | ultra | eco | max_speed
    output="lighthouse.png",
    size=(768, 768),
    seed=42,
)

# Освободить VRAM перед сменой профиля или запуском другой нейросети
clear_heavy_zimage_sessions()
```

---

## 8. Режим 5 — Масочное редактирование $C^1$ (`nexus edit`)

Меняет только целевой фрагмент сцены, сохраняя ~70–85% исходного окружения без перегенерации всей картинки.

```bash
nexus edit lighthouse.png "сделай двойной луч маяка в два раза ярче в штормовом небе" \
  --profile eco --strength 0.65 --region 0.3,0.2,0.7,0.6 -o lighthouse_edited.png
```

```python
import nexus_image

edited = nexus_image.edit(
    "lighthouse.png",
    "intensify the amber-cyan beacon beam cutting through storm clouds",
    output="lighthouse_edited.png",
    model_dir="/path/to/Z-Image-Turbo",
    area=(0.3, 0.2, 0.7, 0.6),
    profile="eco",
    strength=0.65,
)
```

---

## 9. Режим 6 — Видео, музыка, SFX, озвучка и Image-to-3D (`.glb`)

### Запуск веб-студии

```bash
nexus studio
```

### Программный конвейер (Python)

```python
from pathlib import Path
from nexus_studio.config import StudioConfig
from nexus_studio.engines.asset_store import AssetStore
from nexus_studio.engines.video_engine import VideoStudioEngine
from nexus_studio.engines.audio_engine import AudioStudioEngine
from nexus_studio.engines.model3d_engine import Model3DStudioEngine

cfg = StudioConfig(workspace_dir=Path("./studio_out"))
store = AssetStore(cfg.workspace_dir / "assets")

# Видео WebP ($C^2$ dissolve между кадрами)
vid = VideoStudioEngine(cfg, store)
vid.generate_dissolve(["lighthouse.png", "lighthouse_edited.png"], fps=12, total_frames=36)

# Музыка и SFX
aud = AudioStudioEngine(cfg, store)
aud.generate_music(prompt="dark oceanic storm synthwave", duration_s=8.0)
aud.generate_sfx(prompt="rolling ocean thunder", duration_s=4.0)

# 3D-модель .glb из фото через локальную модель глубины dpt-hybrid-midas
m3d = Model3DStudioEngine(cfg, store)
m3d.image_to_3d("lighthouse.png", depth_model_dir="/path/to/dpt-hybrid-midas")
```

---

## 10. Режим 7 — Автономная генерация кодовых проектов и самопочинка

`CodeEngine` генерирует многофайловые Python-проекты через локальный OpenAI-сервер (`llama-server` с `Qwen3.5-9B-Q4_K_M`), запускает `pytest` и автоматически чинит упавшие тесты.

```bash
# Запустите локальный сервер (например llama-server на порту 8080)
llama-server -m Qwen3.5-9B-Q4_K_M.gguf --port 8080 -ngl 99

# Запустите режим кода Nexus Studio
nexus code
```

---

## 11. Частые проблемы и решения

- **`nexus doctor` пишет `Triton NF4: not installed`**:
  - Windows: `pip install triton-windows` внутри CUDA-окружения.
  - Linux: `pip install triton` внутри CUDA-окружения.
- **Ошибка `low_host_memory` при запуске 35B MoE**:
  - Используйте `--profile compact` (`batch=16, ubatch=16`) и `--expert-window-mib 2048` или `3072`.
- **Падение скорости фото на Windows при переключении профилей**:
  - Вызывайте `clear_heavy_zimage_sessions()` перед сменой профиля и используйте `eco` (`<5 ГБ VRAM`), если часть видеопамяти занята игрой или браузером.
- **Linux `Permission denied` при запуске `bin/nexus-engine`**:
  - Выполните `chmod +x bin/nexus-engine` (скрипты `install.sh` и `nexus download-engine` делают это автоматически).
- **Linux `error while loading shared libraries: libgomp.so.1`**:
  - Установите OpenMP runtime: `sudo apt install -y libgomp1` (Debian/Ubuntu) или `sudo dnf install -y libgomp` (Fedora).
- **Сбросить кэш `.nxsb` после обновления драйверов**:
  - Удалите `~/.cache/nexus_image_slabs/` (Linux) или `%USERPROFILE%\.cache\nexus_image_slabs\` (Windows).
