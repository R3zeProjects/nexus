"""Public policy. Accuracy is relative to the reference, not teacher agreement."""
from dataclasses import dataclass
import math
from decimal import Decimal, ROUND_FLOOR

@dataclass(frozen=True, slots=True)
class Target:
    compression: float = 100.0
    accuracy_retention: float = .90
    max_ppl_ratio: float | None = None
    max_resident_bytes: int | None = None

    def __post_init__(self):
        if not math.isfinite(self.compression) or self.compression < 1:
            raise ValueError('compression must be finite and >= 1')
        if not math.isfinite(self.accuracy_retention) or not 0 < self.accuracy_retention <= 1:
            raise ValueError('accuracy_retention must be in (0,1]')
        if self.max_ppl_ratio is not None and (not math.isfinite(self.max_ppl_ratio) or self.max_ppl_ratio <= 0):
            raise ValueError('max_ppl_ratio must be positive and finite')
        if self.max_resident_bytes is not None and (not isinstance(self.max_resident_bytes,int) or self.max_resident_bytes <= 0):
            raise ValueError('max_resident_bytes must be a positive integer')

    def budget(self, reference_bytes: int) -> int:
        if not isinstance(reference_bytes,int) or reference_bytes <= 0: raise ValueError('reference_bytes')
        return int((Decimal(reference_bytes)/Decimal(str(self.compression))).to_integral_value(rounding=ROUND_FLOOR))

@dataclass(frozen=True, slots=True)
class Profile:
    # Residual, attention, FFN, embedding and position ranks.
    ranks: tuple[int,int,int,int,int] = (48,32,28,32,16)
    metric_rank: int = 2
    correction_rank: int = 5
    correction_bits: int = 4
    fixed_bits: int = 4
    scale_bits: int = 4
    objective: str = 'control'

    def __post_init__(self):
        if len(self.ranks)!=5 or any(not isinstance(a,int) or not 0<a<=cap for a,cap in zip(self.ranks,(128,128,255,255,64))): raise ValueError('ranks')
        if not isinstance(self.metric_rank,int) or not 0<=self.metric_rank<=min(32,self.ranks[1]): raise ValueError('metric rank')
        if not isinstance(self.correction_rank,int) or not 0<=self.correction_rank<=16: raise ValueError('correction rank')
        if self.correction_bits not in (2,4) or self.fixed_bits not in (4,8) or self.scale_bits not in (4,8): raise ValueError('bits')
        if self.objective not in ('control','electric','thermal','damping','resonance','interference','elastic','pressure','local','global','joint'): raise ValueError('objective')

@dataclass(frozen=True, slots=True)
class SearchBudget:
    steps: int = 200
    checkpoint_interval: int = 50
    max_trials: int = 24
    batch_size: int = 8
    lr: float = .00045
    seed: int = 20261203
    def __post_init__(self):
        if any(not isinstance(x,int) for x in (self.steps,self.checkpoint_interval,self.max_trials,self.batch_size,self.seed)) or self.steps<0 or min(self.checkpoint_interval,self.max_trials,self.batch_size)<1 or not math.isfinite(self.lr) or self.lr<=0:raise ValueError('invalid search budget')

@dataclass(frozen=True, slots=True)
class Decision:
    accepted: bool
    reasons: tuple[str,...]


def gate(target,reference_bytes,archive_bytes,metrics,resident_bytes):
    reasons=[]
    if archive_bytes<=0 or archive_bytes>target.budget(reference_bytes):reasons.append('compression')
    if metrics is None:reasons.append('missing_quality_evidence')
    else:
        if not math.isfinite(metrics.min_retention) or metrics.min_retention<target.accuracy_retention:reasons.append('accuracy_retention')
        if target.max_ppl_ratio is not None and (not math.isfinite(metrics.max_ppl_ratio) or metrics.max_ppl_ratio>target.max_ppl_ratio):reasons.append('perplexity_ratio')
    if target.max_resident_bytes is not None and (resident_bytes is None or resident_bytes>target.max_resident_bytes):reasons.append('resident_tensor_budget')
    return Decision(not reasons,tuple(reasons))
