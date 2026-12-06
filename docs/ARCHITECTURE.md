# Архитектура разделения `nexus-simple` и `nexus-image`

```
+-------------------------------------------------------------------+
|                         nexus-simple                              |
|  (c:\Users\r3ze\Downloads\reks)                                   |
|                                                                   |
|  - FactStore (SQLite CAS)          - VectorMemoryIndex (RRF)      |
|  - HotColdContextManager           - WorkingMemory & Intents      |
|  - LocalLLMClient (Qwen3/LMStudio) - WeightOpt / RNC5 compression |
|  - NexusExtension Protocol (register_extension / extension_tools) |
+---------------------------------+---------------------------------+
                                  |
                                  | расширяет через NexusExtension
                                  v
+-------------------------------------------------------------------+
|                         nexus-image                               |
|  (c:\Users\r3ze\Downloads\nexus-image)                            |
|                                                                   |
|  [continuity.py]    SceneAnchor, edit_image_region (0-drift mask),|
|                     extend_canvas_seamless, refine_external_image |
|  [render_pro.py]    Фаза 1 (Силуэт) -> Фаза 2 (Тени/Гризайль) ->  |
|                     Фаза 3 (Краски + MicroExperts + StyleEngine)  |
|  [micro_experts.py] PyTorch/.pt/.rnc/.npz региональные эксперты   |
|  [style_engine.py]  Style grading + Heun ODE + SpectralPrior      |
|  [ai_composer.py]   Промпт-парсер, префабы, Aurora/Galaxy шейдеры |
|  [rigs.py / sdf.py] Матричная иерархия 4x4, SDF, Metaballs, PBR   |
+-------------------------------------------------------------------+
```

## Разделение ответственности
1. **`nexus-simple` ничего не знает о 3D-шейдерах, диффузии и визуальных экспертах.** Он хранит факты (`nexus_image_anchor`, `spectral_prior`, `micro_expert_registry`), историю сцен в `Cold/Hot` памяти и проксирует LLM/инструменты.
2. **`nexus-image` расширяет `NexusMemory`** через `attach_nexus_image(mem)` (`register_extension`), добавляя методы генерации, инкрементального редактирования (`edit_region`), панорамного продолжения (`extend_canvas`), серий с одним героем (`continue_series`) и доработки картинок сторонних нейросетей (`refine_external_image`), а также `ToolSpec` для агента.
