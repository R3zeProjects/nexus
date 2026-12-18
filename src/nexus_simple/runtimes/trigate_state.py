"""TriGate v0 candidate state cell and controlled baselines (Spec 0.1 Section 4, S1/S2).

Explicit authorship boundary (Section 4):
    ``TriGate v0`` is an architectural candidate hypothesis (non-monotonic triangular gate with
    diagonal recurrence) for controlled evaluation against ``GRU``, ``DiagSigmoid``, and
    ``DiagHardGate``. It is NOT a drop-in replacement for pretrained Qwen4 weights, nor does it
    replace ACC-Operator or cubic BPCN.

Exact reference formula (Section 4.1):
    s = Wg @ x + u * h + bg
    g = clamp(1 - abs((s - c) / d), 0, 1)      # fixed c=0, d=1 in v0 (d > 0)
    v = clip(Wv @ x + a * h + bv, -1, 1)
    h_next = h + g * (v - h)

Contract guarantees (Section 4.3):
- ``state_step(x, previous, parameters, scratch, next_state, *, active_mask=None)``
- Strict NaN/Inf rejection at API boundary; atomic publication into ``next_state`` only on success.
- Explicit bit-preserving copy of ``h`` (including ``-0.0``) when ``g == 0`` or ``active_mask == False``.
- Explicit copy of ``v`` when ``g == 1``; final FP32 clamp to ``[-1, 1]`` on active updates.
- Checkpoint binds ``cell_type`` + ``cell_version`` + geometry and refuses cross-cell loading.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CELL_TYPE_TRIGATE = "trigate"
CELL_VERSION_TRIGATE = "0"


class StateContractError(ValueError):
    """Raised on shape/parameter/scratch/aliasing/NaN/checkpoint contract violations without mutating state."""


def count_trigate_params(input_dim: int, hidden_dim: int) -> int:
    """Exact TriGate v0 parameter count with fixed (c, d): ``2*H*D + 4*H``."""
    return 2 * int(hidden_dim) * int(input_dim) + 4 * int(hidden_dim)


def count_gru_params(input_dim: int, hidden_dim: int) -> int:
    """Exact PyTorch ``nn.GRU`` parameter count (two bias vectors): ``3*H*D + 3*H^2 + 6*H``."""
    d, h = int(input_dim), int(hidden_dim)
    return 3 * h * d + 3 * h * h + 6 * h


def required_scratch_elems(batch_size: int, hidden_dim: int) -> int:
    """Minimum float32 scratch elements needed by ``state_step`` (s, g, v, candidate = 4*B*H)."""
    return 4 * int(batch_size) * int(hidden_dim)


@dataclass
class TriGateParameters:
    """Immutable-contract float32 parameter container for TriGate v0."""

    wg: np.ndarray  # [H, D]
    wv: np.ndarray  # [H, D]
    u: np.ndarray   # [H]
    a: np.ndarray   # [H]
    bg: np.ndarray  # [H]
    bv: np.ndarray  # [H]
    c: float = 0.0
    d: float = 1.0
    cell_type: str = CELL_TYPE_TRIGATE
    cell_version: str = CELL_VERSION_TRIGATE

    @property
    def hidden_dim(self) -> int:
        return int(self.wg.shape[0])

    @property
    def input_dim(self) -> int:
        return int(self.wg.shape[1])

    @property
    def param_count(self) -> int:
        return count_trigate_params(self.input_dim, self.hidden_dim)

    def validate(self) -> None:
        if self.cell_type != CELL_TYPE_TRIGATE or self.cell_version != CELL_VERSION_TRIGATE:
            raise StateContractError(f"Unsupported cell identity: {self.cell_type}@{self.cell_version}")
        if not np.isfinite(self.c) or not np.isfinite(self.d) or float(self.d) <= 0.0:
            raise StateContractError(f"Invalid TriGate (c, d)=({self.c}, {self.d}); require finite and d > 0")
        if self.wg.ndim != 2 or self.wv.ndim != 2 or self.wg.shape != self.wv.shape:
            raise StateContractError(f"Wg/Wv shape mismatch: {self.wg.shape} vs {self.wv.shape}")
        h = self.wg.shape[0]
        for name, arr in (("wg", self.wg), ("wv", self.wv), ("u", self.u), ("a", self.a), ("bg", self.bg), ("bv", self.bv)):
            if arr.dtype != np.float32:
                raise StateContractError(f"Parameter {name} must be float32, got {arr.dtype}")
            if not np.all(np.isfinite(arr)):
                raise StateContractError(f"Non-finite value in parameter {name}")
        for name, vec in (("u", self.u), ("a", self.a), ("bg", self.bg), ("bv", self.bv)):
            if vec.shape != (h,):
                raise StateContractError(f"Parameter {name} shape {vec.shape} != ({h},)")

    @classmethod
    def random_init(cls, input_dim: int, hidden_dim: int, *, seed: int = 42) -> "TriGateParameters":
        rng = np.random.default_rng(seed)
        scale = np.float32(1.0 / np.sqrt(max(1, input_dim)))
        return cls(
            wg=(rng.standard_normal((hidden_dim, input_dim)).astype(np.float32) * scale),
            wv=(rng.standard_normal((hidden_dim, input_dim)).astype(np.float32) * scale),
            u=np.zeros((hidden_dim,), dtype=np.float32),
            a=np.full((hidden_dim,), 0.5, dtype=np.float32),
            bg=np.zeros((hidden_dim,), dtype=np.float32),
            bv=np.zeros((hidden_dim,), dtype=np.float32),
            c=0.0,
            d=1.0,
        )


@dataclass(frozen=True)
class GateTelemetry:
    """Gate saturation and effective-update statistics (Section 4.1)."""

    frac_g_zero: float
    frac_g_one: float
    frac_g_active: float
    mean_g: float


@dataclass(frozen=True)
class StateCheckpoint:
    """Versioned, cell-type-bound state snapshot (Section 4.3)."""

    cell_type: str
    cell_version: str
    dtype: str
    input_dim: int
    hidden_dim: int
    batch_size: int
    step_index: int
    state_bytes: bytes


def save_state_checkpoint(
    state: np.ndarray,
    parameters: TriGateParameters,
    *,
    step_index: int = 0,
) -> StateCheckpoint:
    """Serialize state with explicit cell type/version binding."""
    parameters.validate()
    if state.dtype != np.float32 or state.ndim != 2 or state.shape[1] != parameters.hidden_dim:
        raise StateContractError(f"Invalid state shape/dtype {state.shape}/{state.dtype}")
    if not np.all(np.isfinite(state)):
        raise StateContractError("Cannot checkpoint non-finite state")
    return StateCheckpoint(
        cell_type=parameters.cell_type,
        cell_version=parameters.cell_version,
        dtype="float32",
        input_dim=parameters.input_dim,
        hidden_dim=parameters.hidden_dim,
        batch_size=int(state.shape[0]),
        step_index=int(step_index),
        state_bytes=np.ascontiguousarray(state, dtype=np.float32).tobytes(),
    )


def load_state_checkpoint(ckpt: StateCheckpoint, parameters: TriGateParameters) -> np.ndarray:
    """Restore state only if cell_type, cell_version, dtype, and geometry match exactly."""
    parameters.validate()
    if ckpt.cell_type != parameters.cell_type or ckpt.cell_version != parameters.cell_version:
        raise StateContractError(
            f"Incompatible checkpoint cell {ckpt.cell_type}@{ckpt.cell_version} "
            f"for {parameters.cell_type}@{parameters.cell_version} (explicit migration required)"
        )
    if ckpt.dtype != "float32":
        raise StateContractError(f"Unsupported checkpoint dtype {ckpt.dtype}")
    if ckpt.input_dim != parameters.input_dim or ckpt.hidden_dim != parameters.hidden_dim:
        raise StateContractError(
            f"Geometry mismatch: checkpoint ({ckpt.input_dim}, {ckpt.hidden_dim}) != ({parameters.input_dim}, {parameters.hidden_dim})"
        )
    expected_bytes = ckpt.batch_size * ckpt.hidden_dim * 4
    if len(ckpt.state_bytes) != expected_bytes:
        raise StateContractError(f"Corrupt checkpoint length {len(ckpt.state_bytes)} != {expected_bytes}")
    arr = np.frombuffer(ckpt.state_bytes, dtype=np.float32).reshape(ckpt.batch_size, ckpt.hidden_dim).copy()
    if not np.all(np.isfinite(arr)):
        raise StateContractError("Checkpoint contains non-finite values")
    return arr


_F32_ZERO = np.float32(0.0)
_F32_ONE = np.float32(1.0)
_F32_NEG_ONE = np.float32(-1.0)


def _state_step_unchecked(
    x_2d: np.ndarray,
    prev_2d: np.ndarray,
    wg_t: np.ndarray,
    wv_t: np.ndarray,
    u_row: np.ndarray,
    a_row: np.ndarray,
    bg_row: np.ndarray,
    bv_row: np.ndarray,
    c32: np.float32,
    d32: np.float32,
    s_buf: np.ndarray,
    g_buf: np.ndarray,
    v_buf: np.ndarray,
    cand_buf: np.ndarray,
    next_2d: np.ndarray,
    mask_2d: np.ndarray,
) -> GateTelemetry:
    """Fast pre-validated core step with bit-exact uint32 parity against Section 4.1."""
    # Exact FP32 order matching the original reference implementation!
    np.matmul(x_2d, wg_t, out=s_buf)
    np.multiply(prev_2d, u_row, out=g_buf)
    g_buf += bg_row
    s_buf += g_buf

    np.subtract(s_buf, c32, out=g_buf)
    np.abs(g_buf, out=g_buf)
    g_buf /= d32
    np.subtract(_F32_ONE, g_buf, out=g_buf)
    np.clip(g_buf, _F32_ZERO, _F32_ONE, out=g_buf)

    np.matmul(x_2d, wv_t, out=v_buf)
    np.multiply(prev_2d, a_row, out=cand_buf)
    cand_buf += bv_row
    v_buf += cand_buf
    np.clip(v_buf, _F32_NEG_ONE, _F32_ONE, out=v_buf)

    np.subtract(v_buf, prev_2d, out=cand_buf)
    cand_buf *= g_buf
    cand_buf += prev_2d
    np.clip(cand_buf, _F32_NEG_ONE, _F32_ONE, out=cand_buf)

    g_is_one = (g_buf == _F32_ONE) & mask_2d
    g_is_zero_or_inactive = (g_buf == _F32_ZERO) | (~mask_2d)
    if np.any(g_is_one):
        np.copyto(cand_buf, v_buf, where=g_is_one)
    if np.any(g_is_zero_or_inactive):
        np.copyto(cand_buf.view(np.uint32), prev_2d.view(np.uint32), where=g_is_zero_or_inactive)

    if not np.all(np.isfinite(cand_buf)):
        raise StateContractError("Overflow produced non-finite next state (aborted before publish)")

    np.copyto(next_2d.view(np.uint32), cand_buf.view(np.uint32))

    if np.any(mask_2d):
        g_act = g_buf if bool(np.all(mask_2d)) else g_buf[np.broadcast_to(mask_2d, g_buf.shape)]
        n_act = max(1, g_act.size)
        fz = float(np.count_nonzero(g_act == _F32_ZERO)) / n_act
        fo = float(np.count_nonzero(g_act == _F32_ONE)) / n_act
        fa = float(np.count_nonzero((g_act > _F32_ZERO) & (g_act < _F32_ONE))) / n_act
        mg = float(np.mean(g_act))
    else:
        fz, fo, fa, mg = 1.0, 0.0, 0.0, 0.0
    return GateTelemetry(round(fz, 5), round(fo, 5), round(fa, 5), round(mg, 5))


def state_step(
    x: np.ndarray,
    previous: np.ndarray,
    parameters: TriGateParameters,
    scratch: np.ndarray,
    next_state: np.ndarray,
    *,
    active_mask: np.ndarray | None = None,
) -> GateTelemetry:
    """Exact atomic TriGate v0 step matching Section 4.1 & 4.3 contract.

    Never mutates ``previous``; publishes to ``next_state`` ONLY after all checks succeed.
    """
    parameters.validate()
    h_dim = parameters.hidden_dim
    d_dim = parameters.input_dim

    if not isinstance(x, np.ndarray) or not isinstance(previous, np.ndarray) or not isinstance(next_state, np.ndarray):
        raise StateContractError("x, previous, and next_state must be numpy.ndarray")
    if x.dtype != np.float32 or previous.dtype != np.float32 or next_state.dtype != np.float32 or scratch.dtype != np.float32:
        raise StateContractError("All buffers must be float32")

    is_1d = previous.ndim == 1
    if is_1d:
        if x.shape != (d_dim,) or previous.shape != (h_dim,) or next_state.shape != (h_dim,):
            raise StateContractError(f"1D shape mismatch: x={x.shape}, prev={previous.shape}, next={next_state.shape}")
        batch = 1
        x_2d = x[None, :]
        prev_2d = previous[None, :]
        next_2d = next_state[None, :]
    else:
        if previous.ndim != 2 or x.ndim != 2 or next_state.ndim != 2:
            raise StateContractError("Expected 1D or 2D [B, D]/[B, H] buffers")
        batch = int(previous.shape[0])
        if x.shape != (batch, d_dim) or previous.shape != (batch, h_dim) or next_state.shape != (batch, h_dim):
            raise StateContractError(f"2D shape mismatch: x={x.shape}, prev={previous.shape}, next={next_state.shape}")
        x_2d = x
        prev_2d = previous
        next_2d = next_state

    # Explicit non-aliasing check (Section 4.3)
    if np.shares_memory(previous, next_state) or np.shares_memory(scratch, next_state) or np.shares_memory(scratch, previous):
        raise StateContractError("Buffer aliasing detected between previous, scratch, and next_state")
    req = required_scratch_elems(batch, h_dim)
    if scratch.size < req:
        raise StateContractError(f"Insufficient scratch buffer: {scratch.size} < required {req}")

    # Strict NaN/Inf boundary rejection BEFORE writing anything to next_state
    if not np.all(np.isfinite(x_2d)):
        raise StateContractError("Non-finite value in input x")
    if not np.all(np.isfinite(prev_2d)):
        raise StateContractError("Non-finite value in previous state")

    if active_mask is not None:
        mask_arr = np.asarray(active_mask, dtype=bool)
        if is_1d and mask_arr.ndim == 0:
            mask_2d = mask_arr.reshape(1, 1)
        elif mask_arr.shape == (batch,):
            mask_2d = mask_arr[:, None]
        elif mask_arr.shape == (batch, 1):
            mask_2d = mask_arr
        else:
            raise StateContractError(f"Invalid active_mask shape {mask_arr.shape} for batch={batch}")
    else:
        mask_2d = np.ones((batch, 1), dtype=bool)

    # Partition scratch into 4 [B, H] float32 views: s, g, v, cand
    flat_s = scratch.reshape(-1)
    n_bh = batch * h_dim
    return _state_step_unchecked(
        x_2d,
        prev_2d,
        parameters.wg.T,
        parameters.wv.T,
        parameters.u[None, :],
        parameters.a[None, :],
        parameters.bg[None, :],
        parameters.bv[None, :],
        np.float32(parameters.c),
        np.float32(parameters.d),
        flat_s[0:n_bh].reshape(batch, h_dim),
        flat_s[n_bh : 2 * n_bh].reshape(batch, h_dim),
        flat_s[2 * n_bh : 3 * n_bh].reshape(batch, h_dim),
        flat_s[3 * n_bh : 4 * n_bh].reshape(batch, h_dim),
        next_2d,
        mask_2d,
    )


def state_rollout(
    xs: np.ndarray,
    initial: np.ndarray,
    parameters: TriGateParameters,
    *,
    active_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[GateTelemetry]]:
    """Run deterministic sequence rollout ``xs[T, B, D]`` matching sequential ``state_step`` bit-for-bit."""
    parameters.validate()
    if xs.ndim != 3:
        raise StateContractError(f"xs must have shape [T, B, D], got {xs.shape}")
    t_steps, batch, d_dim = xs.shape
    h_dim = parameters.hidden_dim
    if xs.dtype != np.float32 or d_dim != parameters.input_dim:
        raise StateContractError(f"xs dtype/shape mismatch: {xs.shape}/{xs.dtype}")
    if initial.dtype != np.float32 or initial.shape != (batch, h_dim):
        raise StateContractError(f"initial shape/dtype mismatch: {initial.shape}/{initial.dtype}")
    if not np.all(np.isfinite(xs)) or not np.all(np.isfinite(initial)):
        raise StateContractError("Non-finite value in xs or initial state")

    if active_mask is not None:
        m_all = np.asarray(active_mask, dtype=bool)
        if m_all.shape == (t_steps, batch):
            m_all = m_all[:, :, None]
        elif m_all.shape != (t_steps, batch, 1):
            raise StateContractError(f"Invalid active_mask shape {m_all.shape} for T={t_steps}, B={batch}")
    else:
        m_all = None

    cur = np.array(initial, dtype=np.float32, copy=True)
    nxt = np.empty((batch, h_dim), dtype=np.float32)
    scratch = np.empty(required_scratch_elems(batch, h_dim), dtype=np.float32)
    n_bh = batch * h_dim
    s_buf = scratch[0:n_bh].reshape(batch, h_dim)
    g_buf = scratch[n_bh : 2 * n_bh].reshape(batch, h_dim)
    v_buf = scratch[2 * n_bh : 3 * n_bh].reshape(batch, h_dim)
    cand_buf = scratch[3 * n_bh : 4 * n_bh].reshape(batch, h_dim)

    wg_t = np.ascontiguousarray(parameters.wg.T)
    wv_t = np.ascontiguousarray(parameters.wv.T)
    u_row = parameters.u[None, :]
    a_row = parameters.a[None, :]
    bg_row = parameters.bg[None, :]
    bv_row = parameters.bv[None, :]
    c32 = np.float32(parameters.c)
    d32 = np.float32(parameters.d)
    ones_mask = np.ones((batch, 1), dtype=bool)

    outputs = np.empty((t_steps, batch, h_dim), dtype=np.float32)
    telemetry: list[GateTelemetry] = []
    for t in range(t_steps):
        m_t = m_all[t] if m_all is not None else ones_mask
        tel = _state_step_unchecked(
            xs[t], cur, wg_t, wv_t, u_row, a_row, bg_row, bv_row, c32, d32,
            s_buf, g_buf, v_buf, cand_buf, nxt, m_t,
        )
        np.copyto(outputs[t].view(np.uint32), nxt.view(np.uint32))
        cur, nxt = nxt, cur
        telemetry.append(tel)
    return outputs, cur, telemetry


# ---------------------------------------------------------------------------
# Optional PyTorch Trainable Modules for S2 Controlled Comparison (Section 4.2)
# ---------------------------------------------------------------------------


def get_torch_state_cells():
    """Return ``(TriGateCellTorch, DiagSigmoidCellTorch, DiagHardGateCellTorch, GRUControlTorch)``."""
    import torch
    from torch import nn

    class _TriangularGateFn(torch.autograd.Function):
        """``g = clamp(1 - |z|, 0, 1)`` with explicit fixed subgradient at kinks ``z = 0, ±1`` (Section 4.1)."""

        @staticmethod
        def forward(ctx, z: torch.Tensor) -> torch.Tensor:
            ctx.save_for_backward(z)
            return torch.clamp(1.0 - torch.abs(z), 0.0, 1.0)

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
            (z,) = ctx.saved_tensors
            # Fixed subgradient: +1 on (-1, 0), -1 on (0, 1), 0 at peak z==0 and outside |z|>=1
            grad_z = torch.where((z > -1.0) & (z < 0.0), 1.0, torch.where((z > 0.0) & (z < 1.0), -1.0, 0.0))
            return grad_out * grad_z

    class _DiagBaseCell(nn.Module):
        """Shared 2*H*D + 4*H diagonal recurrence backbone so only the gate shape varies across controls."""

        def __init__(self, input_dim: int, hidden_dim: int, gate_kind: str) -> None:
            super().__init__()
            self.input_dim = int(input_dim)
            self.hidden_dim = int(hidden_dim)
            self.gate_kind = gate_kind
            self.wg = nn.Linear(input_dim, hidden_dim, bias=True)
            self.wv = nn.Linear(input_dim, hidden_dim, bias=True)
            self.u = nn.Parameter(torch.zeros(hidden_dim))
            self.a = nn.Parameter(torch.full((hidden_dim,), 0.5))
            # Mildly tighten gate linear init so TriGate starts inside (-1, 1) active window
            nn.init.xavier_uniform_(self.wg.weight, gain=0.5)
            nn.init.zeros_(self.wg.bias)
            nn.init.xavier_uniform_(self.wv.weight, gain=1.0)
            nn.init.zeros_(self.wv.bias)

        def param_count(self) -> int:
            return sum(p.numel() for p in self.parameters())

        def _gate(self, s: torch.Tensor) -> torch.Tensor:
            if self.gate_kind == "trigate":
                return _TriangularGateFn.apply(s)
            if self.gate_kind == "sigmoid":
                return torch.sigmoid(s)
            if self.gate_kind == "hardgate":
                return torch.clamp(0.5 + 0.5 * s, 0.0, 1.0)
            raise ValueError(f"Unknown gate_kind={self.gate_kind}")

        def forward(
            self,
            xs: torch.Tensor,
            h0: torch.Tensor | None = None,
            active_mask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
            # xs: [T, B, D]
            t_steps, batch, _ = xs.shape
            h = torch.zeros((batch, self.hidden_dim), device=xs.device, dtype=xs.dtype) if h0 is None else h0
            # Precompute input projections in one batched GEMM for fast rollout
            gx_all = self.wg(xs)
            vx_all = self.wv(xs)
            outs = []
            z_zero = torch.zeros((), device=xs.device, dtype=torch.float32)
            z_one = torch.zeros((), device=xs.device, dtype=torch.float32)
            z_act = torch.zeros((), device=xs.device, dtype=torch.float32)
            for t in range(t_steps):
                s = gx_all[t] + self.u * h
                g = self._gate(s)
                v = torch.clamp(vx_all[t] + self.a * h, -1.0, 1.0)
                h_cand = torch.clamp(h + g * (v - h), -1.0, 1.0)
                if active_mask is not None:
                    mt = active_mask[t].unsqueeze(-1).to(dtype=torch.bool)
                    h = torch.where(mt, h_cand, h)
                else:
                    h = h_cand
                outs.append(h)
                with torch.no_grad():
                    z_zero = z_zero + (g == 0.0).float().mean()
                    z_one = z_one + (g == 1.0).float().mean()
                    z_act = z_act + ((g > 0.0) & (g < 1.0)).float().mean()
            denom = max(1, t_steps)
            stats = {
                "frac_g_zero": round(float(z_zero.item()) / denom, 4),
                "frac_g_one": round(float(z_one.item()) / denom, 4),
                "frac_g_active": round(float(z_act.item()) / denom, 4),
            }
            return torch.stack(outs, dim=0), h, stats

    class TriGateCellTorch(_DiagBaseCell):
        def __init__(self, input_dim: int, hidden_dim: int) -> None:
            super().__init__(input_dim, hidden_dim, gate_kind="trigate")

    class DiagSigmoidCellTorch(_DiagBaseCell):
        def __init__(self, input_dim: int, hidden_dim: int) -> None:
            super().__init__(input_dim, hidden_dim, gate_kind="sigmoid")

    class DiagHardGateCellTorch(_DiagBaseCell):
        def __init__(self, input_dim: int, hidden_dim: int) -> None:
            super().__init__(input_dim, hidden_dim, gate_kind="hardgate")

    class GRUControlTorch(nn.Module):
        """Standard PyTorch ``nn.GRU`` control with matching ``(xs, h0) -> (outs, h_last, stats)`` API."""

        def __init__(self, input_dim: int, hidden_dim: int) -> None:
            super().__init__()
            self.input_dim = int(input_dim)
            self.hidden_dim = int(hidden_dim)
            self.gru = nn.GRU(input_dim, hidden_dim, num_layers=1, bias=True, batch_first=False)

        def param_count(self) -> int:
            return sum(p.numel() for p in self.parameters())

        def forward(
            self,
            xs: torch.Tensor,
            h0: torch.Tensor | None = None,
            active_mask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
            t_steps, batch, _ = xs.shape
            if active_mask is None:
                h_in = None if h0 is None else h0.unsqueeze(0)
                outs, hn = self.gru(xs, h_in)
                return outs, hn.squeeze(0), {"frac_g_zero": 0.0, "frac_g_one": 0.0, "frac_g_active": 1.0}
            h = torch.zeros((1, batch, self.hidden_dim), device=xs.device, dtype=xs.dtype) if h0 is None else h0.unsqueeze(0)
            outs = []
            for t in range(t_steps):
                _, h_cand = self.gru(xs[t : t + 1], h)
                mt = active_mask[t].unsqueeze(0).unsqueeze(-1).to(dtype=torch.bool)
                h = torch.where(mt, h_cand, h)
                outs.append(h.squeeze(0))
            return torch.stack(outs, dim=0), h.squeeze(0), {"frac_g_zero": 0.0, "frac_g_one": 0.0, "frac_g_active": 1.0}

    return TriGateCellTorch, DiagSigmoidCellTorch, DiagHardGateCellTorch, GRUControlTorch


__all__ = [
    "CELL_TYPE_TRIGATE",
    "CELL_VERSION_TRIGATE",
    "StateContractError",
    "count_trigate_params",
    "count_gru_params",
    "required_scratch_elems",
    "TriGateParameters",
    "GateTelemetry",
    "StateCheckpoint",
    "save_state_checkpoint",
    "load_state_checkpoint",
    "state_step",
    "state_rollout",
    "get_torch_state_cells",
]
