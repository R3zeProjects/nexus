"""nexus_simple: Local-LLM-first O(1)-VRAM dynamic memory, hybrid retrieval & Map-Reduce library."""

from importlib import import_module as _load
from typing import TYPE_CHECKING

# Preserve static names without starting unrelated backends at runtime.
if TYPE_CHECKING:
    from .memory import NexusMemory, chunk_text
    from .native_engine import EngineError, NativeConfig, NexusSession
    from .cpu_isa import CpuCapabilities, detect_cpu_capabilities
    from .context.intent_buffer import IntentBuffer, IntentEntry
    from .context.pipeline import ContextPipeline
    from .context.tiered_store import ColdRecord, CoverageReport, HotColdContextManager, HotEntry
    from .context.pinned_store import PinnedRecord, PinnedVectorMemory, classify_importance
    from .context.working_memory import WorkingMemory, DialogueTurn
    from .engine import NexusEngine
    from .engine_rewriting import (
        RewritingEngine,
        RewritingEngineConfig,
        RewriteMetrics,
        RewriteResult,
        RewriteError,
        rewrite_text_simple,
    )
    from .runtimes.acsoe import ACSOEClient
    from .runtimes.qa_runner import QARunner
    from .memory_core.controller import ControllerContext, SVYAZContextController, SVYAZControllerConfig
    from .runtimes.agent_modes import (
        PlanStep,
        TaskPlan,
        ToolRegistry,
        ToolSpec,
        default_memory_tools,
    )
    from .media import (
        ImageGenerator,
        MediaRunner,
        SoundGenerator,
        TensorCanvas,
        VideoGenerator,
        media_tools,
    )
    from .runtimes.bus_io import (
        MIN_FREE_RAM_GB,
        MIN_FREE_VRAM_GB,
        MappedSlab,
        PinnedBusStreamer,
        benchmark_bus_paths,
        detect_bus_topology,
        detect_cpu_topology,
        enforce_process_ram_cap,
        get_safe_memory_budgets,
        write_aligned_slab,
    )
    from .runtimes.ops_modes import (
        BugItem,
        ConfigurateReport,
        DependencyCheck,
        DeployReport,
        OpsRunner,
    )
    from .runtimes.local_llm import (
        ConsoleThinkingObserver,
        LOCAL_LLM_PRESETS,
        LocalLLMClient,
        LocalLLMConfig,
        LocalLLMReply,
        REASONING_MODES,
        ReasoningProfile,
        ThinkingEvent,
        resolve_reasoning_mode,
    )
    from .retrieval.vector_store import (
        EmbedderConfig,
        VectorDBConfig,
        VectorHit,
        VectorMemoryIndex,
        create_embedder,
    )
    from .memory_core.store import FactStore, Fact, CapacityError, ConflictError
    from .memory_core.session import Session, Result
    from .retrieval.evidence import EvidenceIndex
    from .runtimes.weight_compression import (
        WeightOptClient,
        compress_weights,
        restore_weights,
        inspect_weights,
    )
    from .memory_core.system import SVYAZ

    from .components import ComponentFactories
    from .config import (
        NexusConfig,
        StorageSettings,
        RetrievalSettings,
        ContextSettings,
        LLMSettings,
        BPCNSettings,
        WeightOptSettings,
        ACSOESettings,
    )
    from .distributed.config import DistributedConfig, NetworkSettings, NodeConfig
    from .contracts import (
        FactBackend,
        EvidenceBackend,
        EmbeddingBackend,
        VectorBackend,
        BudgetBackend,
        TextClient,
        GenerationBackend,
        ExpertPredictor,
        NexusExtension,
        VectorRecord,
        RetrievalBudget,
        Chunker,
        FusionPolicy,
        ContextBudgetPolicy,
        LongQueryBackend,
    )

__version__ = "0.7.26"

__all__ = [
    "EngineError",
    "NativeConfig",
    "NexusSession",
    "CpuCapabilities",
    "detect_cpu_capabilities",
    "ComponentFactories",
    "NexusConfig",
    "StorageSettings",
    "RetrievalSettings",
    "ContextSettings",
    "LLMSettings",
    "BPCNSettings",
    "WeightOptSettings",
    "ACSOESettings",
    "DistributedConfig",
    "NetworkSettings",
    "NodeConfig",
    "FactBackend",
    "EvidenceBackend",
    "EmbeddingBackend",
    "VectorBackend",
    "BudgetBackend",
    "TextClient",
    "GenerationBackend",
    "ExpertPredictor",
    "NexusExtension",
    "VectorRecord",
    "RetrievalBudget",
    "Chunker",
    "FusionPolicy",
    "ContextBudgetPolicy",
    "LongQueryBackend",
    "NexusMemory",
    "ContextPipeline",
    "HotColdContextManager",
    "HotEntry",
    "ColdRecord",
    "CoverageReport",
    "QARunner",
    "IntentBuffer",
    "IntentEntry",
    "PinnedRecord",
    "PinnedVectorMemory",
    "classify_importance",
    "WorkingMemory",
    "DialogueTurn",
    "NexusEngine",
    "RewritingEngine",
    "RewritingEngineConfig",
    "RewriteMetrics",
    "RewriteResult",
    "RewriteError",
    "rewrite_text_simple",
    "ACSOEClient",
    "WeightOptClient",
    "compress_weights",
    "restore_weights",
    "inspect_weights",
    "chunk_text",
    "LocalLLMClient",
    "LocalLLMConfig",
    "LocalLLMReply",
    "LOCAL_LLM_PRESETS",
    "REASONING_MODES",
    "ReasoningProfile",
    "ThinkingEvent",
    "ConsoleThinkingObserver",
    "resolve_reasoning_mode",
    "PlanStep",
    "TaskPlan",
    "ToolRegistry",
    "ToolSpec",
    "default_memory_tools",
    "ImageGenerator",
    "VideoGenerator",
    "SoundGenerator",
    "MediaRunner",
    "TensorCanvas",
    "media_tools",
    "MappedSlab",
    "PinnedBusStreamer",
    "write_aligned_slab",
    "detect_bus_topology",
    "benchmark_bus_paths",
    "MIN_FREE_RAM_GB",
    "MIN_FREE_VRAM_GB",
    "detect_cpu_topology",
    "enforce_process_ram_cap",
    "get_safe_memory_budgets",
    "BugItem",
    "DeployReport",
    "DependencyCheck",
    "ConfigurateReport",
    "OpsRunner",
    "SVYAZContextController",
    "SVYAZControllerConfig",
    "ControllerContext",
    "VectorMemoryIndex",
    "VectorDBConfig",
    "EmbedderConfig",
    "VectorHit",
    "create_embedder",
    "FactStore",
    "Fact",
    "CapacityError",
    "ConflictError",
    "Session",
    "Result",
    "EvidenceIndex",
    "SVYAZ",
    "pack",
    "profile",
    "auto_profile",
    "ResourceProfile",
    "RESOURCE_PROFILES",
    "resolve_resource_profile",
    "parse_spec",
    "format_spec",
    "pack_profile_bits",
    "register_codec",
    "list_codecs",
    "HybridResidentStreamer",
    "MoEExpertCache",
    "SpeculativeDecoder",
    "TitanPlacementPlan",
    "estimate_120b_plan",
    "UNIVERSAL_SENSITIVE_PATTERNS",
    "detect_repeating_blocks",
    "accelerate_neural_model",
    "save_universal_slab",
    "load_universal_slab",
    "MoEDeltaBank",
    "MoELowRankBank",
    "TieredMoECompressor",
    "MoEHybridBank",
]

_LAZY_RUNTIME_EXPORTS = frozenset(
    {
        "pack",
        "profile",
        "auto_profile",
        "ResourceProfile",
        "RESOURCE_PROFILES",
        "resolve_resource_profile",
        "parse_spec",
        "format_spec",
        "pack_profile_bits",
        "register_codec",
        "list_codecs",
        "HybridResidentStreamer",
        "MoEExpertCache",
        "SpeculativeDecoder",
        "TitanPlacementPlan",
        "estimate_120b_plan",
        "UNIVERSAL_SENSITIVE_PATTERNS",
        "detect_repeating_blocks",
        "accelerate_neural_model",
        "save_universal_slab",
        "load_universal_slab",
        "MoEDeltaBank",
        "MoELowRankBank",
        "TieredMoECompressor",
        "MoEHybridBank",
    }
)


# Only explicit public imports (including historical non-__all__ aliases).
# A failed or partial import is never cached. Python serializes loading of
# each module; accessing an option does not import unrelated engines.
_EXPORTS = {
    name: owner
    for owner, symbols in {
        "memory": ("NexusMemory", "chunk_text"),
        "native_engine": ("EngineError", "NativeConfig", "NexusSession"),
        "cpu_isa": ("CpuCapabilities", "detect_cpu_capabilities"),
        "context.intent_buffer": ("IntentBuffer", "IntentEntry"),
        "context.pipeline": ("ContextPipeline",),
        "context.tiered_store": ("ColdRecord", "CoverageReport", "HotColdContextManager", "HotEntry"),
        "context.pinned_store": ("PinnedRecord", "PinnedVectorMemory", "classify_importance"),
        "context.working_memory": ("WorkingMemory", "DialogueTurn"),
        "engine": ("NexusEngine",),
        "engine_rewriting": (
            "RewritingEngine",
            "RewritingEngineConfig",
            "RewriteMetrics",
            "RewriteResult",
            "RewriteError",
            "rewrite_text_simple",
        ),
        "runtimes.acsoe": ("ACSOEClient",),
        "runtimes.qa_runner": ("QARunner",),
        "memory_core.controller": ("ControllerContext", "SVYAZContextController", "SVYAZControllerConfig"),
        "runtimes.agent_modes": ("PlanStep", "TaskPlan", "ToolRegistry", "ToolSpec", "default_memory_tools"),
        "media": (
            "ImageGenerator",
            "MediaRunner",
            "SoundGenerator",
            "TensorCanvas",
            "VideoGenerator",
            "media_tools",
        ),
        "runtimes.bus_io": (
            "MIN_FREE_RAM_GB",
            "MIN_FREE_VRAM_GB",
            "MappedSlab",
            "PinnedBusStreamer",
            "benchmark_bus_paths",
            "detect_bus_topology",
            "detect_cpu_topology",
            "enforce_process_ram_cap",
            "get_safe_memory_budgets",
            "write_aligned_slab",
        ),
        "runtimes.ops_modes": (
            "BugItem",
            "ConfigurateReport",
            "DependencyCheck",
            "DeployReport",
            "OpsRunner",
        ),
        "runtimes.local_llm": (
            "ConsoleThinkingObserver",
            "LOCAL_LLM_PRESETS",
            "LocalLLMClient",
            "LocalLLMConfig",
            "LocalLLMReply",
            "REASONING_MODES",
            "ReasoningProfile",
            "ThinkingEvent",
            "resolve_reasoning_mode",
        ),
        "retrieval.vector_store": (
            "EmbedderConfig",
            "VectorDBConfig",
            "VectorHit",
            "VectorMemoryIndex",
            "create_embedder",
        ),
        "memory_core.store": ("FactStore", "Fact", "CapacityError", "ConflictError"),
        "memory_core.session": ("Session", "Result"),
        "retrieval.evidence": ("EvidenceIndex",),
        "runtimes.weight_compression": (
            "WeightOptClient",
            "compress_weights",
            "restore_weights",
            "inspect_weights",
        ),
        "memory_core.system": ("SVYAZ",),
        "components": ("ComponentFactories",),
        "config": (
            "NexusConfig",
            "StorageSettings",
            "RetrievalSettings",
            "ContextSettings",
            "LLMSettings",
            "BPCNSettings",
            "WeightOptSettings",
            "ACSOESettings",
        ),
        "distributed.config": ("DistributedConfig", "NetworkSettings", "NodeConfig"),
        "contracts": (
            "FactBackend",
            "EvidenceBackend",
            "EmbeddingBackend",
            "VectorBackend",
            "BudgetBackend",
            "TextClient",
            "GenerationBackend",
            "ExpertPredictor",
            "NexusExtension",
            "VectorRecord",
            "RetrievalBudget",
            "Chunker",
            "FusionPolicy",
            "ContextBudgetPolicy",
            "LongQueryBackend",
        ),
    }.items()
    for name in symbols
}
_MODULES = frozenset(
    (
        "_sqlite",
        "components",
        "config",
        "context",
        "contracts",
        "distributed",
        "engine",
        "engine_rewriting",
        "lexical_data",
        "media",
        "memory",
        "memory_core",
        "native_engine",
        "retrieval",
        "runtimes",
    )
)


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is not None:
        value = getattr(_load("." + module, __name__), name)
    elif name in _LAZY_RUNTIME_EXPORTS:
        value = getattr(_load(".runtimes", __name__), name)
    elif name in _MODULES:
        value = _load("." + name, __name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()).union(_EXPORTS, _LAZY_RUNTIME_EXPORTS, _MODULES))
