"""nexus_simple: Local-LLM-first O(1)-VRAM dynamic memory, hybrid retrieval & Map-Reduce library."""
from .memory import NexusMemory, chunk_text
from .native_engine import EngineError, NativeConfig, NexusSession
from .context.intent_buffer import IntentBuffer, IntentEntry
from .context.pipeline import ContextPipeline
from .context.tiered_store import ColdRecord, CoverageReport, HotColdContextManager, HotEntry
from .context.working_memory import WorkingMemory, DialogueTurn
from .engine import NexusEngine
from .engine_rewriting import RewritingEngine, RewritingEngineConfig, RewriteMetrics, RewriteResult, RewriteError, rewrite_text_simple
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
from .runtimes.weight_compression import WeightOptClient, compress_weights, restore_weights, inspect_weights
from .memory_core.system import SVYAZ

from .components import ComponentFactories
from .config import (NexusConfig, StorageSettings, RetrievalSettings, ContextSettings,
                     LLMSettings, BPCNSettings, WeightOptSettings, ACSOESettings)
from .distributed.config import DistributedConfig, NetworkSettings, NodeConfig
from .contracts import (FactBackend, EvidenceBackend, EmbeddingBackend, VectorBackend,
                        BudgetBackend, TextClient, GenerationBackend, ExpertPredictor,
                        NexusExtension, VectorRecord, RetrievalBudget, Chunker, FusionPolicy,
                        ContextBudgetPolicy, LongQueryBackend)

__version__ = "0.6.8"

__all__ = [
    "EngineError",
    "NativeConfig",
    "NexusSession",
    "ComponentFactories", "NexusConfig", "StorageSettings", "RetrievalSettings",
    "ContextSettings", "LLMSettings", "BPCNSettings", "WeightOptSettings", "ACSOESettings",
    "DistributedConfig", "NetworkSettings", "NodeConfig", "FactBackend", "EvidenceBackend",
    "EmbeddingBackend", "VectorBackend", "BudgetBackend", "TextClient", "GenerationBackend",
    "ExpertPredictor", "NexusExtension", "VectorRecord", "RetrievalBudget", "Chunker", "FusionPolicy", "ContextBudgetPolicy", "LongQueryBackend",
    "NexusMemory",
    "ContextPipeline",
    "HotColdContextManager",
    "HotEntry",
    "ColdRecord",
    "CoverageReport",
    "QARunner",
    "IntentBuffer",
    "IntentEntry",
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
]

_LAZY_RUNTIME_EXPORTS = frozenset({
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
})


def __getattr__(name: str):
    if name in _LAZY_RUNTIME_EXPORTS:
        from . import runtimes
        return getattr(runtimes, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
