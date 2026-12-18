# Тиры стабильности API

Документ фиксирует, что можно использовать в продакшене, а что может измениться
без предупреждения. Сверка выполняется скриптом
`scripts/check_stability_coverage.py`: каждый символ из `__all__` пакета
`nexus_simple` обязан присутствовать в таблице ниже, и наоборот — таблица не
должна обещать символов, которых нет в `__all__`.

## Определения

- **Stable** — публичный контракт. Ломающее изменение только в major-версии,
  с migration guide и deprecation-окном не меньше одного minor-релиза.
- **Beta** — работает и покрыт тестами, но сигнатуры и поведение могут
  измениться в minor-версии. Изменения описываются в CHANGELOG.
- **Experimental** — исследовательский код, интерфейс не гарантирован,
  может быть удалён в любой момент. Не использовать в продакшене.

## Таблица

| Символ | Тир | Примечание |
|---|---|---|
| `NexusMemory` | Stable | основной вход для памяти и retrieval |
| `FactStore`, `Fact`, `CapacityError`, `ConflictError` | Stable | хранилище фактов и ошибки контракта |
| `Session`, `Result` | Stable | сессия записи/чтения фактов |
| `EvidenceIndex`, `chunk_text` | Stable | индекс доказательств и разбиение документов |
| `profile` | Stable | пресеты конфигурации |
| `parse_spec` | Stable | парсер DSL-строки конфигурации |
| `format_spec` | Stable | обратный к `parse_spec` |
| `list_codecs` | Stable | чтение реестра кодеков |
| `NexusEngine` | Beta | единая точка входа, зависит от опциональных рантаймов |
| `NexusConfig`, `ComponentFactories` | Beta | центральный конфиг и фабрики бэкендов |
| `StorageSettings`, `RetrievalSettings`, `ContextSettings` | Beta | настройки подсистем хранения, поиска и контекста |
| `LLMSettings`, `BPCNSettings`, `WeightOptSettings`, `ACSOESettings` | Beta | настройки LLM и опциональных нейроядер |
| `FactBackend`, `EvidenceBackend`, `EmbeddingBackend`, `VectorBackend` | Beta | протоколы бэкендов (typing contracts) |
| `BudgetBackend`, `TextClient`, `GenerationBackend`, `ExpertPredictor` | Beta | протоколы бюджета, генерации и маршрутизации |
| `NexusExtension`, `VectorRecord`, `RetrievalBudget`, `Chunker`, `FusionPolicy`, `ContextBudgetPolicy`, `LongQueryBackend` | Beta | контракты расширений и политик |
| `VectorMemoryIndex`, `VectorDBConfig`, `EmbedderConfig`, `VectorHit`, `create_embedder` | Beta | векторный индекс и эмбеддеры |
| `ContextPipeline`, `HotColdContextManager`, `HotEntry`, `ColdRecord` | Beta | конвейер контекста и hot/cold менеджер |
| `CoverageReport`, `QARunner`, `IntentBuffer`, `IntentEntry`, `PinnedRecord`, `PinnedVectorMemory`, `classify_importance`, `WorkingMemory`, `DialogueTurn` | Beta | метрики покрытия, буфер намерений, отдельная векторная БД важного постоянного контекста и рабочая память |
| `PlanStep`, `TaskPlan`, `ToolRegistry`, `ToolSpec`, `default_memory_tools` | Beta | планирование и реестр инструментов |
| `LocalLLMClient`, `LocalLLMConfig`, `LocalLLMReply`, `LOCAL_LLM_PRESETS` | Beta | OpenAI-совместимый клиент локальных LLM |
| `REASONING_MODES`, `ReasoningProfile`, `ThinkingEvent`, `ConsoleThinkingObserver`, `resolve_reasoning_mode` | Beta | управление режимами рассуждений |
| `pack` | Beta | требует совместимый PyTorch |
| `auto_profile` | Beta | результат зависит от железа |
| `ResourceProfile`, `RESOURCE_PROFILES`, `resolve_resource_profile` | Beta | профили ресурсов и квантизации |
| `pack_profile_bits` | Beta | 32-битная упаковка флагов |
| `register_codec` | Beta | расширение реестра кодеков |
| `MappedSlab`, `PinnedBusStreamer`, `write_aligned_slab`, `detect_bus_topology`, `benchmark_bus_paths` | Beta | шина PCIe/RAM и 4KB-слабы |
| `MIN_FREE_RAM_GB`, `MIN_FREE_VRAM_GB`, `get_safe_memory_budgets`, `detect_cpu_topology`, `enforce_process_ram_cap` | Beta | обязательные резервы памяти и защита от голодания системы |
| `HybridResidentStreamer`, `MoEExpertCache`, `SpeculativeDecoder`, `TitanPlacementPlan`, `estimate_120b_plan` | Beta | 3-уровневый стриминг 120B–1T+ моделей |
| `UNIVERSAL_SENSITIVE_PATTERNS`, `detect_repeating_blocks`, `accelerate_neural_model`, `save_universal_slab`, `load_universal_slab` | Beta | универсальное ускорение нейромоделей |
| `MoEDeltaBank`, `MoELowRankBank`, `TieredMoECompressor`, `MoEHybridBank` | Beta | MoE-сжатие и автогейт качества (`v0.6.0`–`v0.6.8`) |
| `compress_weights`, `restore_weights`, `inspect_weights` | Beta | требуют установленного RNC |
| `ImageGenerator`, `VideoGenerator`, `SoundGenerator`, `MediaRunner`, `TensorCanvas`, `media_tools` | Beta | мультимодальные утилиты генерации |
| `DistributedConfig`, `NetworkSettings`, `NodeConfig` | Experimental | настройки distributed-кластера |
| `WeightOptClient` | Experimental | отдельная архитектура |
| `ACSOEClient` | Experimental | экспериментальный рантайм ACSOE |
| `SVYAZ`, `SVYAZContextController`, `SVYAZControllerConfig`, `ControllerContext` | Experimental | наследуемый интерфейс SVYAZ |
| `BugItem`, `DeployReport`, `DependencyCheck`, `ConfigurateReport`, `OpsRunner` | Experimental | отладочные ops-утилиты |
| `RewritingEngine`, `RewritingEngineConfig`, `RewriteMetrics`, `RewriteResult`, `RewriteError`, `rewrite_text_simple` | Beta | ограниченный асинхронный движок переписывания текста и промптов с проверкой `finish_reason` и метриками |
| `NativeConfig`, `NexusSession`, `EngineError` | Beta | клиент локального нативного воркера `nexus-engine` (Nexus Anchor / Flow 2) |
| `CpuCapabilities`, `detect_cpu_capabilities` | Beta | кроссплатформенный детект CPU ISA (`avx512`/`avx2`/`avx`/`sse42`/`arm64`) и автоподбор бинарника `nexus-engine` |
| distributed-подсистема (`python -m nexus_simple.distributed`) | Experimental | включается только явной конфигурацией |
| ACSOE-рантайм (`native/acsoe`, `model="acsoe"`) | Experimental | без GPU, рост стоимости с длиной контекста |

## Отдельный пакет Titan F05

`nexus_f05.BM25Index`, `nexus_f05.BM25Hit` и `nexus_f05.BM25Evidence` —
Experimental. [S03](TITAN-F05-BM25.ru.md) включается явно, не изменяя
публичные символы или штатный индекс `nexus_simple`.

## Правила для сопровождающего

1. Новый публичный символ: добавить в `__all__`, в эту таблицу и в CHANGELOG
   в одном PR.
2. Перевод тира вверх (Experimental → Beta → Stable) — отдельный PR, после
   того как появились тесты и документация.
3. Перевод тира вниз — только с записью в CHANGELOG и обоснованием.
4. Experimental-модули не импортируются на верхнем уровне пакета. Тяжёлые
   рантаймы (PyTorch и подобные) подключаются только через ленивый
   `__getattr__` из `_LAZY_RUNTIME_EXPORTS`.
