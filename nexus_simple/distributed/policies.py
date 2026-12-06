"""Replaceable distributed compute policies without changing the NXR2 wire format."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Protocol, Callable, Any
from .optimization import RateLimiter, AdaptiveBatch, CompressionPolicy, ReplicaSelector
from .transport import Stream, connect


class ExpertModel(Protocol):
    version: bytes
    dim: int
    weight_bytes: int
    activation_bytes_per_row: int
    def logits(self, features: Any) -> Any: ...


@dataclass(frozen=True, slots=True)
class NetworkPolicies:
    rate_limiter: Callable = RateLimiter
    batch: Callable = AdaptiveBatch
    compression: Callable = CompressionPolicy
    replicas: Callable = ReplicaSelector
    stream: Callable = Stream
    connect: Callable = connect
