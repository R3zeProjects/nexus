# РўРёСЂС‹ СЃС‚Р°Р±РёР»СЊРЅРѕСЃС‚Рё API

Р”РѕРєСѓРјРµРЅС‚ С„РёРєСЃРёСЂСѓРµС‚, С‡С‚Рѕ РјРѕР¶РЅРѕ РёСЃРїРѕР»СЊР·РѕРІР°С‚СЊ РІ РїСЂРѕРґР°РєС€РµРЅРµ, Р° С‡С‚Рѕ РјРѕР¶РµС‚ РёР·РјРµРЅРёС‚СЊСЃСЏ
Р±РµР· РїСЂРµРґСѓРїСЂРµР¶РґРµРЅРёСЏ. РЎРІРµСЂРєР° РІС‹РїРѕР»РЅСЏРµС‚СЃСЏ СЃРєСЂРёРїС‚РѕРј
`scripts/check_stability_coverage.py`: РєР°Р¶РґС‹Р№ СЃРёРјРІРѕР» РёР· `__all__` РїР°РєРµС‚Р°
`nexus_simple` РѕР±СЏР·Р°РЅ РїСЂРёСЃСѓС‚СЃС‚РІРѕРІР°С‚СЊ РІ С‚Р°Р±Р»РёС†Рµ РЅРёР¶Рµ.

## РћРїСЂРµРґРµР»РµРЅРёСЏ

- **Stable** вЂ” РїСѓР±Р»РёС‡РЅС‹Р№ РєРѕРЅС‚СЂР°РєС‚. Р›РѕРјР°СЋС‰РµРµ РёР·РјРµРЅРµРЅРёРµ С‚РѕР»СЊРєРѕ РІ major-РІРµСЂСЃРёРё,
  СЃ migration guide Рё deprecation-РѕРєРЅРѕРј РЅРµ РјРµРЅСЊС€Рµ РѕРґРЅРѕРіРѕ minor-СЂРµР»РёР·Р°.
- **Beta** вЂ” СЂР°Р±РѕС‚Р°РµС‚ Рё РїРѕРєСЂС‹С‚ С‚РµСЃС‚Р°РјРё, РЅРѕ СЃРёРіРЅР°С‚СѓСЂС‹ Рё РїРѕРІРµРґРµРЅРёРµ РјРѕРіСѓС‚
  РёР·РјРµРЅРёС‚СЊСЃСЏ РІ minor-РІРµСЂСЃРёРё. РР·РјРµРЅРµРЅРёСЏ РѕРїРёСЃС‹РІР°СЋС‚СЃСЏ РІ CHANGELOG.
- **Experimental** вЂ” РёСЃСЃР»РµРґРѕРІР°С‚РµР»СЊСЃРєРёР№ РєРѕРґ, РёРЅС‚РµСЂС„РµР№СЃ РЅРµ РіР°СЂР°РЅС‚РёСЂРѕРІР°РЅ,
  РјРѕР¶РµС‚ Р±С‹С‚СЊ СѓРґР°Р»С‘РЅ РІ Р»СЋР±РѕР№ РјРѕРјРµРЅС‚. РќРµ РёСЃРїРѕР»СЊР·РѕРІР°С‚СЊ РІ РїСЂРѕРґР°РєС€РµРЅРµ.

## РўР°Р±Р»РёС†Р°

| РЎРёРјРІРѕР» | РўРёСЂ | РџСЂРёРјРµС‡Р°РЅРёРµ |
|---|---|---|
| `NativeConfig`, `NexusSession`, `EngineError` | Experimental | Конфигурация, сессия и ошибки нативного движка |
| `RewritingEngine`, `RewritingEngineConfig`, `RewriteMetrics`, `RewriteResult`, `RewriteError`, `rewrite_text_simple` | Beta | Переписывание текста, результаты и метрики |
| `NexusMemory` | Stable | РѕСЃРЅРѕРІРЅРѕР№ РІС…РѕРґ РґР»СЏ РїР°РјСЏС‚Рё Рё retrieval |
| `NexusEngine` | Beta | РµРґРёРЅР°СЏ С‚РѕС‡РєР° РІС…РѕРґР°, Р·Р°РІРёСЃРёС‚ РѕС‚ РѕРїС†РёРѕРЅР°Р»СЊРЅС‹С… СЂР°РЅС‚Р°Р№РјРѕРІ |
| `NexusConfig`, `ComponentFactories` | Beta | С†РµРЅС‚СЂР°Р»СЊРЅС‹Р№ РєРѕРЅС„РёРі Рё С„Р°Р±СЂРёРєРё Р±СЌРєРµРЅРґРѕРІ |
| `StorageSettings`, `RetrievalSettings`, `ContextSettings` | Beta | РЅР°СЃС‚СЂРѕР№РєРё РїРѕРґСЃРёСЃС‚РµРј С…СЂР°РЅРµРЅРёСЏ, РїРѕРёСЃРєР° Рё РєРѕРЅС‚РµРєСЃС‚Р° |
| `LLMSettings`, `BPCNSettings`, `WeightOptSettings`, `ACSOESettings` | Beta | РЅР°СЃС‚СЂРѕР№РєРё LLM Рё РѕРїС†РёРѕРЅР°Р»СЊРЅС‹С… РЅРµР№СЂРѕСЏРґРµСЂ |
| `DistributedConfig`, `NetworkSettings`, `NodeConfig` | Experimental | РЅР°СЃС‚СЂРѕР№РєРё distributed-РєР»Р°СЃС‚РµСЂР° |
| `FactBackend`, `EvidenceBackend`, `EmbeddingBackend`, `VectorBackend` | Beta | РїСЂРѕС‚РѕРєРѕР»С‹ Р±СЌРєРµРЅРґРѕРІ (typing contracts) |
| `BudgetBackend`, `TextClient`, `GenerationBackend`, `ExpertPredictor` | Beta | РїСЂРѕС‚РѕРєРѕР»С‹ Р±СЋРґР¶РµС‚Р°, РіРµРЅРµСЂР°С†РёРё Рё РјР°СЂС€СЂСѓС‚РёР·Р°С†РёРё |
| `NexusExtension`, `VectorRecord`, `RetrievalBudget`, `Chunker`, `FusionPolicy`, `ContextBudgetPolicy`, `LongQueryBackend` | Beta | РєРѕРЅС‚СЂР°РєС‚С‹ СЂР°СЃС€РёСЂРµРЅРёР№ Рё РїРѕР»РёС‚РёРє |
| `FactStore`, `Fact`, `CapacityError`, `ConflictError` | Stable | С…СЂР°РЅРёР»РёС‰Рµ С„Р°РєС‚РѕРІ Рё РѕС€РёР±РєРё РєРѕРЅС‚СЂР°РєС‚Р° |
| `Session`, `Result` | Stable | СЃРµСЃСЃРёСЏ Р·Р°РїРёСЃРё/С‡С‚РµРЅРёСЏ С„Р°РєС‚РѕРІ |
| `EvidenceIndex`, `chunk_text` | Stable | РёРЅРґРµРєСЃ РґРѕРєР°Р·Р°С‚РµР»СЊСЃС‚РІ Рё СЂР°Р·Р±РёРµРЅРёРµ РґРѕРєСѓРјРµРЅС‚РѕРІ |
| `VectorMemoryIndex`, `VectorDBConfig`, `EmbedderConfig`, `VectorHit`, `create_embedder` | Beta | РІРµРєС‚РѕСЂРЅС‹Р№ РёРЅРґРµРєСЃ Рё СЌРјР±РµРґРґРµСЂС‹ |
| `ContextPipeline`, `HotColdContextManager`, `HotEntry`, `ColdRecord` | Beta | РєРѕРЅРІРµР№РµСЂ РєРѕРЅС‚РµРєСЃС‚Р° Рё hot/cold РјРµРЅРµРґР¶РµСЂ |
| `CoverageReport`, `QARunner`, `IntentBuffer`, `IntentEntry`, `WorkingMemory`, `DialogueTurn` | Beta | РјРµС‚СЂРёРєРё РїРѕРєСЂС‹С‚РёСЏ, Р±СѓС„РµСЂ РЅР°РјРµСЂРµРЅРёР№ Рё СЂР°Р±РѕС‡Р°СЏ РїР°РјСЏС‚СЊ |
| `PlanStep`, `TaskPlan`, `ToolRegistry`, `ToolSpec`, `default_memory_tools` | Beta | РїР»Р°РЅРёСЂРѕРІР°РЅРёРµ Рё СЂРµРµСЃС‚СЂ РёРЅСЃС‚СЂСѓРјРµРЅС‚РѕРІ |
| `LocalLLMClient`, `LocalLLMConfig`, `LocalLLMReply`, `LOCAL_LLM_PRESETS` | Beta | OpenAI-СЃРѕРІРјРµСЃС‚РёРјС‹Р№ РєР»РёРµРЅС‚ Р»РѕРєР°Р»СЊРЅС‹С… LLM |
| `REASONING_MODES`, `ReasoningProfile`, `ThinkingEvent`, `ConsoleThinkingObserver`, `resolve_reasoning_mode` | Beta | СѓРїСЂР°РІР»РµРЅРёРµ СЂРµР¶РёРјР°РјРё СЂР°СЃСЃСѓР¶РґРµРЅРёР№ |
| `pack` | Beta | С‚СЂРµР±СѓРµС‚ СЃРѕРІРјРµСЃС‚РёРјС‹Р№ PyTorch |
| `profile` | Stable | РїСЂРµСЃРµС‚С‹ РєРѕРЅС„РёРіСѓСЂР°С†РёРё |
| `auto_profile` | Beta | СЂРµР·СѓР»СЊС‚Р°С‚ Р·Р°РІРёСЃРёС‚ РѕС‚ Р¶РµР»РµР·Р° |
| `ResourceProfile`, `RESOURCE_PROFILES`, `resolve_resource_profile` | Beta | РїСЂРѕС„РёР»Рё СЂРµСЃСѓСЂСЃРѕРІ Рё РєРІР°РЅС‚РёР·Р°С†РёРё |
| `parse_spec` | Stable | РїР°СЂСЃРµСЂ DSL-СЃС‚СЂРѕРєРё РєРѕРЅС„РёРіСѓСЂР°С†РёРё |
| `format_spec` | Stable | РѕР±СЂР°С‚РЅС‹Р№ Рє `parse_spec` |
| `pack_profile_bits` | Beta | 32-Р±РёС‚РЅР°СЏ СѓРїР°РєРѕРІРєР° С„Р»Р°РіРѕРІ |
| `register_codec` | Beta | СЂР°СЃС€РёСЂРµРЅРёРµ СЂРµРµСЃС‚СЂР° РєРѕРґРµРєРѕРІ |
| `list_codecs` | Stable | С‡С‚РµРЅРёРµ СЂРµРµСЃС‚СЂР° РєРѕРґРµРєРѕРІ |
| `MappedSlab`, `PinnedBusStreamer`, `write_aligned_slab`, `detect_bus_topology`, `benchmark_bus_paths` | Beta | С€РёРЅР° PCIe/RAM Рё 4KB-СЃР»Р°Р±С‹ |
| `HybridResidentStreamer`, `MoEExpertCache`, `SpeculativeDecoder`, `TitanPlacementPlan`, `estimate_120b_plan` | Beta | 3-СѓСЂРѕРІРЅРµРІС‹Р№ СЃС‚СЂРёРјРёРЅРі 120BвЂ“1T+ РјРѕРґРµР»РµР№ |
| `UNIVERSAL_SENSITIVE_PATTERNS`, `detect_repeating_blocks`, `accelerate_neural_model`, `save_universal_slab`, `load_universal_slab` | Beta | СѓРЅРёРІРµСЂСЃР°Р»СЊРЅРѕРµ СѓСЃРєРѕСЂРµРЅРёРµ РЅРµР№СЂРѕРјРѕРґРµР»РµР№ |
| `MoEDeltaBank`, `MoELowRankBank`, `TieredMoECompressor`, `MoEHybridBank` | Beta | MoE-СЃР¶Р°С‚РёРµ Рё Р°РІС‚РѕРіРµР№С‚ РєР°С‡РµСЃС‚РІР° (`v0.6.0вЂ“v0.6.8`) |
| `compress_weights`, `restore_weights`, `inspect_weights` | Beta | С‚СЂРµР±СѓСЋС‚ СѓСЃС‚Р°РЅРѕРІР»РµРЅРЅРѕРіРѕ RNC |
| `WeightOptClient` | Experimental | РѕС‚РґРµР»СЊРЅР°СЏ Р°СЂС…РёС‚РµРєС‚СѓСЂР° |
| `ACSOEClient` | Experimental | СЌРєСЃРїРµСЂРёРјРµРЅС‚Р°Р»СЊРЅС‹Р№ СЂР°РЅС‚Р°Р№Рј ACSOE |
| `SVYAZ`, `SVYAZContextController`, `SVYAZControllerConfig`, `ControllerContext` | Experimental | РЅР°СЃР»РµРґСѓРµРјС‹Р№ РёРЅС‚РµСЂС„РµР№СЃ SVYAZ |
| `ImageGenerator`, `VideoGenerator`, `SoundGenerator`, `MediaRunner`, `TensorCanvas`, `media_tools` | Beta | РјСѓР»СЊС‚РёРјРѕРґР°Р»СЊРЅС‹Рµ СѓС‚РёР»РёС‚С‹ РіРµРЅРµСЂР°С†РёРё |
| `BugItem`, `DeployReport`, `DependencyCheck`, `ConfigurateReport`, `OpsRunner` | Experimental | РѕС‚Р»Р°РґРѕС‡РЅС‹Рµ ops-СѓС‚РёР»РёС‚С‹ |
| distributed-РїРѕРґСЃРёСЃС‚РµРјР° (`python -m nexus_simple.distributed`) | Experimental | РІРєР»СЋС‡Р°РµС‚СЃСЏ С‚РѕР»СЊРєРѕ СЏРІРЅРѕР№ РєРѕРЅС„РёРіСѓСЂР°С†РёРµР№ |
| ACSOE-СЂР°РЅС‚Р°Р№Рј (`native/acsoe`, `model="acsoe"`) | Experimental | Р±РµР· GPU, СЂРѕСЃС‚ СЃС‚РѕРёРјРѕСЃС‚Рё СЃ РґР»РёРЅРѕР№ РєРѕРЅС‚РµРєСЃС‚Р° |

## РџСЂР°РІРёР»Р° РґР»СЏ СЃРѕРїСЂРѕРІРѕР¶РґР°СЋС‰РµРіРѕ

1. РќРѕРІС‹Р№ РїСѓР±Р»РёС‡РЅС‹Р№ СЃРёРјРІРѕР»: РґРѕР±Р°РІРёС‚СЊ РІ `__all__`, РІ СЌС‚Сѓ С‚Р°Р±Р»РёС†Сѓ Рё РІ CHANGELOG РІ РѕРґРЅРѕРј PR.
2. РџРµСЂРµРІРѕРґ С‚РёСЂР° РІРІРµСЂС… (Experimental в†’ Beta в†’ Stable) вЂ” РѕС‚РґРµР»СЊРЅС‹Р№ PR, РїРѕСЃР»Рµ С‚РѕРіРѕ РєР°Рє РїРѕСЏРІРёР»РёСЃСЊ С‚РµСЃС‚С‹ Рё РґРѕРєСѓРјРµРЅС‚Р°С†РёСЏ.
3. РџРµСЂРµРІРѕРґ С‚РёСЂР° РІРЅРёР· вЂ” С‚РѕР»СЊРєРѕ СЃ Р·Р°РїРёСЃСЊСЋ РІ CHANGELOG Рё РѕР±РѕСЃРЅРѕРІР°РЅРёРµРј.
4. Experimental-РјРѕРґСѓР»Рё РЅРµ РёРјРїРѕСЂС‚РёСЂСѓСЋС‚СЃСЏ РЅР° РІРµСЂС…РЅРµРј СѓСЂРѕРІРЅРµ РїР°РєРµС‚Р°.
