"""Fused elementwise Triton kernels for the fp32-residual DiT inference path.

Each kernel replaces a chain of small PyTorch ops that the profiler showed
dominating the non-GEMM time of a DiT step:

* ``modulated_rms_norm``: ``(rms_norm(h) * w) * (1 + scale) + shift`` from the
  fp32 residual stream to the bf16/fp16 sub-block input, in one pass;
* ``gated_residual_add_``: ``h += y * gate`` (gate optional) in place on the
  fp32 residual stream;
* ``qk_norm_rope``: per-head RMSNorm of q and k plus rotary embedding,
  reading the fused qkv projection output and writing contiguous
  ``[B, L, H, D]`` q/k for FlashAttention.

``scale``/``shift``/``gate`` are per batch item (``[B, 1, K]`` or ``[B, K]``).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _modulated_rms_norm_kernel(
    H, stride_h, W, SCALE, SHIFT, stride_mb, OUT, stride_o, K, ROWS_PER_B, eps,
    HAS_MOD: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < K
    x = tl.load(H + row * stride_h + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / K
    y = x * tl.math.rsqrt(var + eps) * tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_MOD:
        b = row // ROWS_PER_B
        sc = tl.load(SCALE + b * stride_mb + cols, mask=mask, other=0.0).to(tl.float32)
        sh = tl.load(SHIFT + b * stride_mb + cols, mask=mask, other=0.0).to(tl.float32)
        y = y * (1.0 + sc) + sh
    tl.store(OUT + row * stride_o + cols, y.to(OUT.dtype.element_ty), mask=mask)


def _batch_vector(t: torch.Tensor | None, batch: int, k: int) -> torch.Tensor | None:
    if t is None:
        return None
    v = t.reshape(t.shape[0], -1)
    if v.shape[1] != k or v.shape[0] not in (1, batch):
        raise ValueError(f"modulation shape {tuple(t.shape)} does not match batch {batch} width {k}")
    if v.shape[0] == 1 and batch > 1:
        v = v.expand(batch, k)
    return v.float().contiguous() if v.dtype != torch.float32 or not v.is_contiguous() else v


def modulated_rms_norm(
    h: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """RMSNorm of ``h [B, L, K]`` times ``weight``, optionally ``* (1 + scale) + shift``."""

    b, l, k = h.shape
    h2 = h.reshape(b * l, k)
    if h2.stride(-1) != 1:
        h2 = h2.contiguous()
    out = torch.empty((b * l, k), device=h.device, dtype=out_dtype)
    sc = _batch_vector(scale, b, k)
    sh = _batch_vector(shift, b, k)
    has_mod = sc is not None
    block = triton.next_power_of_2(k)
    _modulated_rms_norm_kernel[(b * l,)](
        h2, h2.stride(0), weight, sc if has_mod else h2, sh if has_mod else h2, sc.stride(0) if has_mod else 0,
        out, out.stride(0), k, l, float(eps),
        HAS_MOD=has_mod, BLOCK=block, num_warps=8 if block >= 4096 else 4,
    )
    return out.reshape(b, l, k)


@triton.jit
def _gated_residual_kernel(
    H, Y, stride_y, GATE, stride_gb, N_COLS, ROWS_PER_B, n_elements,
    HAS_GATE: tl.constexpr, BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    row = offs // N_COLS
    col = offs % N_COLS
    y = tl.load(Y + row * stride_y + col, mask=mask, other=0.0).to(tl.float32)
    if HAS_GATE:
        g = tl.load(GATE + (row // ROWS_PER_B) * stride_gb + col, mask=mask, other=0.0).to(tl.float32)
        y = y * g
    h = tl.load(H + offs, mask=mask, other=0.0)
    tl.store(H + offs, h + y, mask=mask)


def gated_residual_add_(h: torch.Tensor, y: torch.Tensor, gate: torch.Tensor | None = None) -> torch.Tensor:
    """In-place ``h += y * gate`` for an fp32 contiguous ``h [B, L, K]``."""

    if h.dtype != torch.float32 or not h.is_contiguous():
        raise ValueError("residual stream must be a contiguous fp32 tensor")
    b, l, k = h.shape
    y2 = y.reshape(b * l, k)
    if y2.stride(-1) != 1:
        y2 = y2.contiguous()
    g = _batch_vector(gate, b, k)
    n = h.numel()
    block = 2048
    _gated_residual_kernel[(triton.cdiv(n, block),)](
        h, y2, y2.stride(0), g if g is not None else h, g.stride(0) if g is not None else 0, k, l, n,
        HAS_GATE=g is not None, BLOCK=block, num_warps=8,
    )
    return h


@triton.jit
def _qk_norm_rope_kernel(
    Q_IN, stride_q, K_IN, stride_k, QW, KW, COS, SIN, stride_cs, Q_OUT, K_OUT, L, HQ, HKV, eps,
    D: tl.constexpr,
):
    """One program per (token, head) over q heads then k heads: RMSNorm(D) * w, then RoPE."""
    tok = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    pos = tok % L
    half: tl.constexpr = D // 2
    d1 = tl.arange(0, half)
    is_q = head < HQ
    if is_q:
        base = Q_IN + tok * stride_q + head * D
        w_ptr = QW
        dst = Q_OUT + (tok * HQ + head) * D
    else:
        base = K_IN + tok * stride_k + (head - HQ) * D
        w_ptr = KW
        dst = K_OUT + (tok * HKV + (head - HQ)) * D
    x1 = tl.load(base + d1).to(tl.float32)
    x2 = tl.load(base + half + d1).to(tl.float32)
    var = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / D
    inv = tl.math.rsqrt(var + eps)
    w1 = tl.load(w_ptr + d1).to(tl.float32)
    w2 = tl.load(w_ptr + half + d1).to(tl.float32)
    # Qwen3RMSNorm rounds the normalized value to the activation dtype before the weight multiply.
    n1 = ((x1 * inv).to(Q_OUT.dtype.element_ty).to(tl.float32) * w1).to(Q_OUT.dtype.element_ty).to(tl.float32)
    n2 = ((x2 * inv).to(Q_OUT.dtype.element_ty).to(tl.float32) * w2).to(Q_OUT.dtype.element_ty).to(tl.float32)
    c1 = tl.load(COS + pos * stride_cs + d1).to(tl.float32)
    c2 = tl.load(COS + pos * stride_cs + half + d1).to(tl.float32)
    s1 = tl.load(SIN + pos * stride_cs + d1).to(tl.float32)
    s2 = tl.load(SIN + pos * stride_cs + half + d1).to(tl.float32)
    tl.store(dst + d1, (n1 * c1 - n2 * s1).to(Q_OUT.dtype.element_ty))
    tl.store(dst + half + d1, (n2 * c2 + n1 * s2).to(Q_OUT.dtype.element_ty))


def qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    eps: float,
    cos: torch.Tensor,
    sin: torch.Tensor,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-head RMSNorm + RoPE of ``q [B, L, Hq*D]`` and ``k [B, L, Hkv*D]`` (row-strided views allowed).

    Returns contiguous ``[B, L, Hq, D]`` and ``[B, L, Hkv, D]`` tensors.
    """

    b, l, wq = q.shape
    wk = k.shape[-1]
    hq, hkv = wq // head_dim, wk // head_dim
    q2 = q.reshape(b * l, wq)
    k2 = k.reshape(b * l, wk)
    if q2.stride(-1) != 1:
        q2 = q2.contiguous()
    if k2.stride(-1) != 1:
        k2 = k2.contiguous()
    cos2 = cos.reshape(-1, head_dim)
    sin2 = sin.reshape(-1, head_dim)
    if cos2.shape[0] != l:
        raise ValueError(f"rotary tables cover {cos2.shape[0]} positions, expected {l}")
    cos2 = cos2.contiguous()
    sin2 = sin2.contiguous()
    q_out = torch.empty((b, l, hq, head_dim), device=q.device, dtype=q.dtype)
    k_out = torch.empty((b, l, hkv, head_dim), device=q.device, dtype=q.dtype)
    _qk_norm_rope_kernel[(b * l, hq + hkv)](
        q2, q2.stride(0), k2, k2.stride(0), q_norm_weight, k_norm_weight, cos2, sin2, cos2.stride(0),
        q_out, k_out, l, hq, hkv, float(eps), D=head_dim, num_warps=1,
    )
    return q_out, k_out