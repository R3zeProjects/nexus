"""Embedding providers, normalization, and bounded token feature caching."""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Protocol
import hashlib
import json
import math
import re
import urllib.parse
import urllib.request


@dataclass(frozen=True, slots=True)
class EmbedderConfig:
    provider: str = "openai_http"  # 'openai_http' | 'sentence_transformers' | 'hash_offline' | 'callable'
    model_name: str = "text-embedding-nomic-embed-text-v1.5"
    endpoint_url: str = "http://127.0.0.1:1234/v1/embeddings"
    api_key: str | None = None
    dim: int = 384  # used by hash_offline
    custom_fn: Callable[[list[str]], list[list[float]]] | None = None


class BaseEmbedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _normalize_vec(v: list[float]) -> list[float]:
    norm = math.hypot(*v) or 1.0
    inv = 1.0 / norm
    return [x * inv for x in v]


class OpenAIHTTPEmbedder:
    """Calls any OpenAI-compatible /v1/embeddings endpoint (LM Studio, Ollama, vLLM, OpenAI)."""

    def __init__(self, cfg: EmbedderConfig):
        self.cfg = cfg

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        payload = {"model": self.cfg.model_name, "input": texts}
        scheme = urllib.parse.urlparse(self.cfg.endpoint_url).scheme.lower()
        if scheme not in ("http", "https"):
            raise ValueError(f"Unsupported embeddings endpoint URL scheme {scheme!r}; only http/https allowed")
        req = urllib.request.Request(self.cfg.endpoint_url, data=json.dumps(payload).encode("utf-8"), headers=headers)
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("data"), list):
            raise ValueError("Malformed embeddings HTTP response: missing 'data' list")
        items = data["data"]
        if len(items) != len(texts):
            raise ValueError(f"Embeddings count mismatch: expected {len(texts)}, got {len(items)}")
        by_idx: dict[int, list[float]] = {}
        expected_dim: int | None = None
        for item in items:
            if not isinstance(item, dict) or "index" not in item or "embedding" not in item:
                raise ValueError("Malformed embedding entry in HTTP response")
            idx = item["index"]
            if isinstance(idx, bool) or not isinstance(idx, int) or not (0 <= idx < len(texts)):
                raise ValueError(f"Invalid embedding index {idx!r} for batch size {len(texts)}")
            if idx in by_idx:
                raise ValueError(f"Duplicate embedding index {idx} in HTTP response")
            raw_vec = item["embedding"]
            if not isinstance(raw_vec, list) or not raw_vec:
                raise ValueError(f"Invalid embedding vector at index {idx}")
            if expected_dim is None:
                expected_dim = len(raw_vec)
            elif len(raw_vec) != expected_dim:
                raise ValueError(f"Inconsistent embedding dimension at index {idx}: expected {expected_dim}, got {len(raw_vec)}")
            vec: list[float] = []
            for val in raw_vec:
                fv = float(val)
                if not math.isfinite(fv):
                    raise ValueError(f"Non-finite value in embedding at index {idx}")
                vec.append(fv)
            by_idx[idx] = _normalize_vec(vec)
        return [by_idx[i] for i in range(len(texts))]


class SentenceTransformersEmbedder:
    """Local HuggingFace SentenceTransformer embedder (optional dependency)."""

    def __init__(self, cfg: EmbedderConfig):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(cfg.model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = self.model.encode(texts, normalize_embeddings=True)
        return [v.tolist() for v in vecs]


@lru_cache(maxsize=8192)
def _token_hashes(tok: str) -> tuple[int, ...]:
    feats = [f"w:{tok}"] + [f"g:{tok[i:i+3]}" for i in range(max(1, len(tok) - 2))]
    return tuple(int.from_bytes(hashlib.blake2s(f.encode("utf-8"), digest_size=4).digest(), "little") for f in feats)


class HashOfflineEmbedder:
    """Zero-dependency deterministic char/word n-gram hash embedder fallback."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        dim = self.dim
        out = []
        for t in texts:
            v = [0.0] * dim
            for tok in _TOKEN_RE.findall(t.casefold()):
                # Do not retain very long user-controlled tokens in the shared cache.
                hashes = _token_hashes(tok) if len(tok) <= 64 else _token_hashes.__wrapped__(tok)
                for h in hashes:
                    v[h % dim] += 1.0
            out.append(_normalize_vec(v))
        return out


class CallableEmbedder:
    def __init__(self, fn: Callable[[list[str]], list[list[float]]]):
        self.fn = fn

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [_normalize_vec(v) for v in self.fn(texts)] if texts else []


def create_embedder(cfg: EmbedderConfig) -> BaseEmbedder:
    if cfg.provider in ("local_http", "openai_http"):
        return OpenAIHTTPEmbedder(cfg)
    if cfg.provider == "sentence_transformers":
        return SentenceTransformersEmbedder(cfg)
    if cfg.provider == "hash_offline":
        return HashOfflineEmbedder(cfg.dim)
    if cfg.provider == "callable":
        if cfg.custom_fn is None:
            raise ValueError("custom_fn is required when provider='callable'")
        return CallableEmbedder(cfg.custom_fn)
    raise ValueError(f"Unknown embedder provider: {cfg.provider}")
