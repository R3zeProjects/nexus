# nexus-image

**`nexus-image`** — отдельный подключаемый графический модуль-расширение и аддон визуальной преемственности для **`nexus-simple`**.

В то время как `nexus-simple` отвечает исключительно за долговременную память (`FactStore`, `VectorMemoryIndex`, `HotColdContextManager`, `BPCN`, LLM/Agent orchestration), **`nexus-image`** отвечает за визуальную генерацию, стилизацию и главное — **создание согласованных серий, частичное изменение области и бесшовное продолжение готовых картинок БЕЗ полного перерендера заново**.

---

## Ключевые возможности

1. **Трёхфазный художественный пайплайн (`Силуэт → Тени → Краски + Стиль`):**
   - **Фаза 1 (`Silhouette`):** конструктивные формы, 3D-глубина, контуры и семантические маски областей (`sky`, `water`, `foliage`, `plumage_fur`, `architecture`, `ground_rock`).
   - **Фаза 2 (`Shadows / Grisaille`):** монохромная светотень, мягкие ray-marched тени, AO и контровой свет *до* наложения цвета (`*_phase2_shadows.png`).
   - **Фаза 3 (`Paint + Micro-Experts + StyleEngine`):** наложение красок, прогон подгружаемых нейронных микро-экспертов строго по своим маскам и объединение глобальным стилем (`Heun` ODE диффузия + цветовая кривая + оптика).
2. **Подгружаемые микро-нейроэксперты (`nexus_image/micro_experts.py`):**
   - Реальные лёгкие `PyTorch` Conv2d-адаптеры (`MicroRegionConvNet`, с NumPy-резервом).
   - Умеют подгружать и проецировать веса из внешних обычных нейросетей: PyTorch `.pt`/`.pth` (включая `4D Conv2d` и `2D Linear`/LoRA слои), `.npz` и сжатые `.rnc` архивы (`nexus_simple.runtimes.weight_compression`), а также дообучаться через `distill_from_pair()`.
3. **Аддон к моделям без перерендера (`nexus_image/continuity.py`):**
   - `edit_region(...)` — меняет **ТОЛЬКО** указанную маску / bbox / объект, замораживая 100% остальных пикселей без сдвига (`PSNR = ∞` вне маски).
   - `extend_canvas(...)` — бесшовно продолжает существующую картинку вправо/влево/вверх/вниз, адаптируя горизонт, палитру и спектральный профиль края без изменения исходных пикселей.
   - `continue_series(...)` — сохраняет `SceneAnchor` в `NexusMemory` (порода/цвета/seed/стиль) и рисует следующие кадры серии с тем же персонажем.
   - `refine_external_image(...)` — работает поверх PNG от **любой внешней нейросети**, оценивая псевдо-глубину, освещение и области и применяя локальных микро-экспертов и единый стиль.

---

## Установка и совместная работа с `nexus-simple`

```bash
# 1. Ядро памяти (из папки reks / nexus-simple)
pip install -e ../reks

# 2. Визуальное расширение (из папки nexus-image)
pip install -e .
```

### Пример совместного использования

```python
from nexus_simple import NexusMemory
from nexus_image import attach_nexus_image

with NexusMemory(save_dir="./mem", embed_provider="hash_offline", use_bpcn=False) as mem:
    img = attach_nexus_image(mem)

    # 1. Базовая генерация с сохранением якоря в NexusMemory (Силуэт -> Тени -> Краски + Стиль)
    base = img.generate_image(
        "Barn owl perched on a winter branch at night",
        output_dir="./out",
        stem="owl_base",
        style="cinematic_oil",
        save_phases=True,
        use_llm=False,
    )

    # 2. Частичная доработка области БЕЗ перерендера остальной совы и фона
    edited = img.edit_region(
        anchor_id="active",
        prompt="glowing lantern on the left",
        bbox=(0.04, 0.35, 0.30, 0.72),
        output_dir="./out",
        stem="owl_with_lantern",
    )

    # 3. Продолжение картинки вправо (левая исходная часть заморожена попиксельно)
    extended = img.extend_canvas(
        edited["image_path"],
        direction="right",
        expand_ratio=0.5,
        prompt="pine tree",
        output_dir="./out",
        stem="owl_panorama",
    )
```

## CLI

```bash
python -m nexus_image rigs
python -m nexus_image experts
python -m nexus_image styles
python -m nexus_image image "Northern lights over snowy pine lake" --style cinematic_oil --phases
python -m nexus_image edit ./out/owl_base.png --bbox 0.05 0.35 0.30 0.75 --prompt "lantern" --out ./out/edit.png
python -m nexus_image extend ./out/owl_base.png --direction right --expand-ratio 0.5 --out ./out/ext.png
python -m nexus_image addon ./external_sd_render.png --regions water sky --style photoreal_film
```
