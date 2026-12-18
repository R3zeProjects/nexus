"""BPCN-SVYAZ v0.4 512-neuron / 10-bank dual-associative engine for nexus_simple."""
from .bridge import BPCNEngine
from .fusion import ContextAdapter, FactFusion, encode_values
from .legacy import load_continuous
from .qa import QuestionTransformer
from .svyaz import BANKS, MergeCore, MergeState

__all__ = [
    "BPCNEngine",
    "BANKS",
    "MergeCore",
    "MergeState",
    "load_continuous",
    "ContextAdapter",
    "FactFusion",
    "QuestionTransformer",
    "encode_values",
]
