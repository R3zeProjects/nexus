"""Small multi-head span and intent network.

All surface fields are copied from observed text. Labels enter only training.
No vocabulary of object identities.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path

try:
    import torch
    from torch import nn
    _BASE = nn.Module
except ImportError:
    torch = nn = None
    _BASE = object

from nexus_simple.memory_core.language import ALIASES, Proposal, TOKEN, relation_id, unsafe_write

MAX_T = 48
K = 10
VOCAB = 4096
RELATIONS = tuple(ALIASES)
INTENTS = ("reject", "write", "read")
ROLE = {"E": 1, "R": 2, "V": 3}
DEFAULT = Path(__file__).resolve().parents[1] / "bpcn" / "weights" / "router_11.pt"


@dataclass(frozen=True, slots=True)
class RouterConfig:
    """Hyperparameters matching the pretrained router checkpoint."""

    vocab_size: int = VOCAB
    emb_dim: int = 32
    proj_dim: int = 64
    gru_hidden: int = 48
    max_tokens: int = MAX_T
    num_features: int = K
    num_tags: int = 4


@lru_cache(maxsize=20000)
def hash_feature(s: str) -> int:
    """Hash a surface token feature into ``[1, VOCAB - 1]``."""
    digest = hashlib.blake2s(s.encode("utf-8"), digest_size=4).digest()
    return 1 + int.from_bytes(digest, "little") % (VOCAB - 1)


@lru_cache(maxsize=20000)
def features(token: str) -> tuple[int, ...]:
    """Extract fixed-length hashed morphological features for a token."""
    s = token.casefold()
    p = "^" + s + "$"
    shape = "D" if s.isdigit() else "A" if s.isalpha() else "M"
    g = [
        "w:" + s,
        "p:" + s[:2],
        "s:" + s[-2:],
        "p3:" + s[:3],
        "s3:" + s[-3:],
        "shape:" + shape,
        "case:" + str(token[:1].isupper()),
    ]
    grams = [p[i : i + 3] for i in range(max(1, len(p) - 2))]
    if grams:
        indices = sorted({0, len(grams) // 2, len(grams) - 1})
        g += ["g:" + grams[i] for i in indices]
    hashed = [hash_feature(a) for a in g][:K]
    return tuple(hashed + [0] * max(0, K - len(hashed)))


def encode(text: str):
    """Tokenize and encode a single text if within ``MAX_T`` tokens."""
    matches = list(TOKEN.finditer(text))
    if not matches or len(matches) > MAX_T:
        return None, matches
    return [features(m.group()) for m in matches], matches


def batch_encode(texts: list[str], *, device: str = "cpu"):
    """Encode a batch of texts into ``(batch, MAX_T, K)`` index tensor."""
    x = torch.zeros((len(texts), MAX_T, K), dtype=torch.long)
    valid = []
    spans = []
    for i, t in enumerate(texts):
        fs, ms = encode(t)
        valid.append(fs is not None)
        spans.append(ms)
        if fs is not None:
            x[i, : len(fs)] = torch.tensor(fs, dtype=torch.long)
    if device != "cpu":
        x = x.to(device)
    return x, valid, spans


class Router(_BASE):
    """Lightweight BiGRU + Attention span-and-intent network."""

    def __init__(self, cfg: RouterConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or RouterConfig()
        hidden_bi = self.cfg.gru_hidden * 2
        self.emb = nn.Embedding(self.cfg.vocab_size, self.cfg.emb_dim, padding_idx=0)
        self.proj = nn.Linear(self.cfg.emb_dim, self.cfg.proj_dim)
        self.sequence = nn.GRU(
            self.cfg.proj_dim,
            self.cfg.gru_hidden,
            batch_first=True,
            bidirectional=True,
        )
        self.tags = nn.Linear(hidden_bi, self.cfg.num_tags)
        self.attention = nn.Linear(hidden_bi, 1)
        self.intent = nn.Sequential(
            nn.Linear(hidden_bi, self.cfg.proj_dim),
            nn.GELU(),
            nn.Linear(self.cfg.proj_dim, len(INTENTS)),
        )
        self.relation = nn.Sequential(
            nn.Linear(hidden_bi, self.cfg.proj_dim),
            nn.GELU(),
            nn.Linear(self.cfg.proj_dim, len(RELATIONS)),
        )

    def forward(self, x):
        """Compute intent, relation, and per-token tag logits."""
        mask = x[:, :, 0] != 0
        denom = x.ne(0).sum(-1, keepdim=True).clamp_min(1).sqrt()
        z = self.emb(x).sum(-2) / denom
        h, _ = self.sequence(self.proj(z).tanh())
        a = self.attention(h).squeeze(-1).masked_fill(~mask, -1e4).softmax(-1)
        pooled = (a[:, :, None] * h).sum(1)
        return self.intent(pooled), self.relation(pooled), self.tags(h)


class NeuralRouter:
    """Inference wrapper around ``Router`` with batched execution and safety gates."""

    def __init__(
        self,
        checkpoint: str | Path = DEFAULT,
        *,
        device: str = "cpu",
        batch_size: int = 64,
        cfg: RouterConfig | None = None,
        packed_bits: int | None = None,
    ) -> None:
        if torch is None:
            raise ImportError("PyTorch is required for NeuralRouter")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if packed_bits is not None and packed_bits not in (4, 8):
            raise ValueError("packed_bits must be 4, 8, or None")
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if ck["relations"] != list(RELATIONS) or ck["version"] != 1:
            raise ValueError("incompatible router checkpoint")
        self.device = device
        self.batch_size = batch_size
        self.packed_bits = packed_bits
        self.model = Router(cfg).to(device)
        self.model.load_state_dict(ck["state"])
        self.model.eval()
        if packed_bits is not None:
            from nexus_simple.runtimes.packed_layers import pack_module
            pack_module(self.model, bits=packed_bits)
        self.threshold = float(ck["threshold"])

    def weight_bytes(self) -> int:
        """Return total runtime tensor bytes held by the router model in RAM/VRAM."""
        from nexus_simple.runtimes.packed_layers import module_tensor_bytes
        return module_tensor_bytes(self.model)

    def _predict_batch(self, texts: list[str]) -> list[Proposal]:
        x, valid, spans = batch_encode(texts, device=self.device)
        ip, rp, tp = self.model(x)
        ips = ip.softmax(-1).cpu()
        rps = rp.softmax(-1).cpu()
        tps = tp.softmax(-1).cpu()
        out: list[Proposal] = []
        for i, (text, ok, ms) in enumerate(zip(texts, valid, spans)):
            if not ok:
                out.append(Proposal("reject", reason="length"))
                continue
            op = int(ips[i].argmax())
            rel = int(rps[i].argmax())
            labels = tps[i, : len(ms)].argmax(-1).tolist()
            if op == 0:
                out.append(Proposal("reject", confidence=float(ips[i, op]), route="neural", reason="intent"))
                continue
            if op == 1 and unsafe_write(text):
                out.append(Proposal("reject", reason="uncertain/unsafe write"))
                continue
            fields: dict[str, str] = {}
            scores = [float(ips[i, op]), float(rps[i, rel])]
            for k, id_ in ROLE.items():
                ids = [j for j, t in enumerate(labels) if t == id_]
                if ids and ids == list(range(ids[0], ids[-1] + 1)):
                    fields[k] = text[ms[ids[0]].start() : ms[ids[-1]].end()]
                    if k != "R":
                        scores.append(float(tps[i, ids, id_].mean()))
            if not fields.get("E") or (op == 1 and not fields.get("V")):
                out.append(Proposal("reject", reason="noncontiguous/missing span"))
                continue
            rel_id = RELATIONS[rel]
            # Surface relation can resolve an alias; arbitrary unknown relation needs explicit syntax.
            if "R" in fields:
                rr = relation_id(fields["R"])
                if rr in ALIASES:
                    if rr != rel_id:
                        scores.append(float(rps[i, RELATIONS.index(rr)]))
                    rel_id = rr
            score = min(scores)
            if score < self.threshold:
                out.append(Proposal("reject", confidence=score, reason="low confidence"))
                continue
            out.append(Proposal(INTENTS[op], fields["E"], rel_id, fields.get("V", "") if op == 1 else "", score, "neural"))
        return out

    @(torch.inference_mode() if torch is not None else (lambda f: f))
    def predict_many(self, texts: list[str]) -> list[Proposal]:
        """Predict proposals for a list of utterances in bounded batches."""
        if not texts:
            return []
        if len(texts) <= self.batch_size:
            return self._predict_batch(texts)
        out: list[Proposal] = []
        for i in range(0, len(texts), self.batch_size):
            out.extend(self._predict_batch(texts[i : i + self.batch_size]))
        return out

    def predict(self, text: str) -> Proposal:
        """Predict a single proposal."""
        return self.predict_many([text])[0]
