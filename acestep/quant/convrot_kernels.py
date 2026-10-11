"""Triton kernels for INT8 ConvRot (W8A8) inference.

ConvRot rotates every 256-wide input group with the regular Hadamard matrix
``H256 = (H4 kron H4 kron H4 kron H4) / 16``, the convention of ComfyUI's
``int8_tensorwise`` + ``convrot`` checkpoints. Weights are stored rotated
(``W @ H``, H is symmetric and orthogonal) with one fp32 scale per output row,
so ``x @ W.T == (x @ H) @ (W @ H).T``.

Activations are quantized dynamically, either with one scale per row or with
one scale per (row, 256-group). Group scales keep a large group (an outlier
channel the rotation only spreads within its own group) from coarsening the
rest of the row; they lower the DiT output error at some GEMM cost.

Kernels:
  * ``rotate_quantize``: optional SwiGLU (``silu(gate) * up`` of a fused
    gate|up projection), group rotation and INT8 quantization;
  * ``int8_linear_q``: INT8 x INT8 GEMM with int32 accumulation (per K group
    for group scales) and a fused epilogue (scales, bias, output dtype).

Adapted from the SECourses Whisper/IndexTTS ConvRot kernels.
"""

from __future__ import annotations

import os
import threading
import time

import torch
import triton
import triton.language as tl
from loguru import logger

CONVROT_GROUP = 256

ACT_NONE = 0
ACT_SWIGLU = 1


@triton.jit
def _h4_stage(values, BLOCK: tl.constexpr, STRIDE: tl.constexpr):
    """Apply one H4 factor on the base-4 digit with the given stride."""
    OUTER: tl.constexpr = BLOCK // (4 * STRIDE)
    grouped = tl.reshape(values, (OUTER, 4, STRIDE))
    quartets = tl.permute(grouped, (0, 2, 1))
    paired = tl.reshape(quartets, (OUTER, STRIDE, 2, 2))
    ac, bd = tl.split(paired)
    a, c = tl.split(ac)
    b, d = tl.split(bd)
    p = a + b
    q = a - b
    r = c + d
    s = c - d
    y02 = tl.join(p + s, q + r)
    y13 = tl.join(p - s, r - q)
    out = tl.reshape(tl.join(y02, y13), (OUTER, STRIDE, 4))
    out = tl.permute(out, (0, 2, 1))
    return tl.reshape(out, (BLOCK,))


@triton.jit
def _rotate_groups256(values, BLOCK: tl.constexpr):
    """Unnormalized H256 on every contiguous 256-group of a flat block."""
    values = _h4_stage(values, BLOCK, 1)
    values = _h4_stage(values, BLOCK, 4)
    values = _h4_stage(values, BLOCK, 16)
    values = _h4_stage(values, BLOCK, 64)
    return values


@triton.jit
def _load_activation(x_row, col, mask, K, ACT: tl.constexpr):
    if ACT == 1:
        gate = tl.load(x_row + col, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(x_row + K + col, mask=mask, other=0.0).to(tl.float32)
        return gate / (1.0 + tl.exp(-gate)) * up
    return tl.load(x_row + col, mask=mask, other=0.0).to(tl.float32)


@triton.jit
def _rotate_quantize_group_kernel(X, stride_xm, Q, S, K, ACT: tl.constexpr, GPB: tl.constexpr):
    """One program per (row, GPB consecutive 256-groups): rotate + per-group INT8."""
    row = tl.program_id(0).to(tl.int64)
    gblk = tl.program_id(1)
    NG = K // 256
    g = gblk * GPB + tl.arange(0, GPB)
    c = tl.arange(0, 256)
    col = g[:, None] * 256 + c[None, :]
    gmask = g < NG
    mask = gmask[:, None]
    x = _load_activation(X + row * stride_xm, col, mask, K, ACT)
    flat = _rotate_groups256(tl.reshape(x, (GPB * 256,)), GPB * 256) * 0.0625
    x = tl.reshape(flat, (GPB, 256))
    scale = tl.maximum(tl.max(tl.abs(x), axis=1) / 127.0, 1e-30)
    qv = tl.extra.cuda.libdevice.rint(x / scale[:, None])
    qv = tl.minimum(tl.maximum(qv, -127.0), 127.0)
    tl.store(Q + row * K + col, qv.to(tl.int8), mask=mask)
    tl.store(S + row * NG + g, scale, mask=gmask)


@triton.jit
def _rotate_quantize_row_kernel(X, stride_xm, Q, S, K, ACT: tl.constexpr, NG_P2: tl.constexpr):
    """One program per row: rotate every group, one INT8 scale for the whole row."""
    row = tl.program_id(0).to(tl.int64)
    NG = K // 256
    g = tl.arange(0, NG_P2)
    c = tl.arange(0, 256)
    col = g[:, None] * 256 + c[None, :]
    mask = (g < NG)[:, None]
    x = _load_activation(X + row * stride_xm, col, mask, K, ACT)
    flat = _rotate_groups256(tl.reshape(x, (NG_P2 * 256,)), NG_P2 * 256) * 0.0625
    x = tl.reshape(flat, (NG_P2, 256))
    amax = tl.max(tl.max(tl.abs(x), axis=1), axis=0)
    scale = tl.maximum(amax / 127.0, 1e-30)
    qv = tl.extra.cuda.libdevice.rint(x / scale)
    qv = tl.minimum(tl.maximum(qv, -127.0), 127.0)
    tl.store(Q + row * K + col, qv.to(tl.int8), mask=mask)
    tl.store(S + row, scale)


def _next_pow2(v: int) -> int:
    return 1 << (int(v) - 1).bit_length()


def rotate_quantize(x: torch.Tensor, act: int = ACT_NONE, group_scales: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate every 256-group of each row of ``x`` and quantize it to INT8.

    ``x`` is ``[..., K]`` (``[..., 2K]`` with ``act=ACT_SWIGLU``: gate then up).
    Returns ``(q [M, K] int8, scale fp32)`` with ``scale`` of shape ``[M, K/256]``
    (group scales) or ``[M]`` (row scales).
    """

    width = x.shape[-1]
    k = width // 2 if act == ACT_SWIGLU else width
    if k % CONVROT_GROUP:
        raise ValueError(f"ConvRot needs K divisible by {CONVROT_GROUP}, got {k}")
    x2 = x.reshape(-1, width)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    m = x2.shape[0]
    ng = k // CONVROT_GROUP
    q = torch.empty((m, k), device=x.device, dtype=torch.int8)
    s = torch.empty((m, ng) if group_scales else (m,), device=x.device, dtype=torch.float32)
    if m == 0:
        return q, s
    if group_scales:
        gpb = 2 if ng % 2 == 0 else 1
        _rotate_quantize_group_kernel[(m, triton.cdiv(ng, gpb))](x2, x2.stride(0), q, s, k, ACT=act, GPB=gpb, num_warps=4)
    else:
        ng_p2 = _next_pow2(ng)
        warps = 4 if ng_p2 <= 8 else (8 if ng_p2 <= 16 else 16)
        _rotate_quantize_row_kernel[(m,)](x2, x2.stride(0), q, s, k, ACT=act, NG_P2=ng_p2, num_warps=warps)
    return q, s


def _gemm_configs():
    configs = []
    for bm, bn, bk, warps, stages in (
        (128, 128, 64, 4, 4),
        (128, 128, 128, 8, 3),
        (128, 256, 64, 8, 3),
        (256, 128, 64, 8, 3),
        (64, 128, 128, 4, 4),
        (128, 64, 128, 4, 4),
        (64, 64, 256, 4, 3),
        (128, 128, 256, 8, 2),
    ):
        configs.append(triton.Config({"BM": bm, "BN": bn, "BK": bk}, num_warps=warps, num_stages=stages))
    return configs


@triton.autotune(configs=_gemm_configs(), key=["M_BUCKET", "N", "K", "GS"], restore_value=["C"],
                 warmup=5, rep=25, cache_results=True)
@triton.jit
def _int8_gemm_kernel(
    A, B, C, SA, SB, BIAS, M, N, K, M_BUCKET,
    stride_am, stride_bn, stride_cm,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, HAS_BIAS: tl.constexpr, GS: tl.constexpr,
):
    """C = (A * sa) @ (B * sb).T (+ bias); ``sa`` per row, or per (row, 256-group) with GS."""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    group_m = 8
    num_pid_in_group = group_m * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * group_m
    group_size_m = min(num_pid_m - first_pid_m, group_m)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < M
    n_mask = offs_n < N
    a_ptrs = A + (offs_m[:, None] % M).to(tl.int64) * stride_am + offs_k[None, :]
    b_ptrs = B + (offs_n[None, :] % N).to(tl.int64) * stride_bn + offs_k[:, None]
    if GS:
        NG = K // 256
        sa_ptrs = SA + offs_m.to(tl.int64) * NG
        acc_f = tl.zeros((BM, BN), dtype=tl.float32)
        for g in range(0, NG):
            acc = tl.zeros((BM, BN), dtype=tl.int32)
            for _kk in tl.static_range(256 // BK):
                a = tl.load(a_ptrs)
                b = tl.load(b_ptrs)
                acc = tl.dot(a, b, acc, out_dtype=tl.int32)
                a_ptrs += BK
                b_ptrs += BK
            sa_g = tl.load(sa_ptrs + g, mask=m_mask, other=0.0)
            acc_f += acc.to(tl.float32) * sa_g[:, None]
        out = acc_f
    else:
        acc = tl.zeros((BM, BN), dtype=tl.int32)
        for _ in range(0, K, BK):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            acc = tl.dot(a, b, acc, out_dtype=tl.int32)
            a_ptrs += BK
            b_ptrs += BK
        sa = tl.load(SA + offs_m, mask=m_mask, other=0.0)
        out = acc.to(tl.float32) * sa[:, None]
    sb = tl.load(SB + offs_n, mask=n_mask, other=0.0)
    out = out * sb[None, :]
    if HAS_BIAS:
        out += tl.load(BIAS + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]
    mask = m_mask[:, None] & n_mask[None, :]
    tl.store(C + offs_m[:, None].to(tl.int64) * stride_cm + offs_n[None, :], out.to(C.dtype.element_ty), mask=mask)


_M_BUCKETS = (16, 64, 256, 1024, 4096, 16384)


def _m_bucket(m: int) -> int:
    """Coarse row-count classes for autotuning: few classes keep first-run tuning short."""
    for bucket in _M_BUCKETS:
        if m <= bucket:
            return bucket
    return 65536


_TUNE_LOCK = threading.Lock()
_TUNED: set[tuple] = set()


def int8_linear_q(
    xq: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """``out = (xq * x_scale) @ (weight * w_scale).T + bias``.

    ``x_scale`` is ``[M]`` (row scales) or ``[M, K/256]`` (group scales).
    """

    m, k = xq.shape
    n = weight.shape[0]
    out = torch.empty((m, n), device=xq.device, dtype=out_dtype)
    if m == 0:
        return out
    gs = x_scale.dim() == 2
    bias_arg = bias if bias is not None else w_scale
    mb = _m_bucket(m)
    key = (xq.device.index, mb, n, k, gs)
    started = None
    if key not in _TUNED:
        with _TUNE_LOCK:
            if key not in _TUNED:
                started = time.perf_counter()
    grid = lambda meta: (triton.cdiv(m, meta["BM"]) * triton.cdiv(n, meta["BN"]),)
    _int8_gemm_kernel[grid](
        xq, weight, out, x_scale, w_scale, bias_arg, m, n, k, mb,
        xq.stride(0), weight.stride(0), out.stride(0),
        HAS_BIAS=bias is not None, GS=gs,
    )
    if started is not None:
        _TUNED.add(key)
        elapsed = time.perf_counter() - started
        if elapsed > 1.0:
            logger.info(
                "[INT8 ConvRot] Prepared the INT8 GEMM for M<={} N={} K={} in {:.1f}s "
                "(first use on this GPU only; cached on disk).",
                mb, n, k, elapsed,
            )
    return out


def convrot_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    act: int = ACT_NONE,
    group_scales: bool = True,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Full W8A8 ConvRot linear of ``x [..., K]`` (``[..., 2K]`` with SwiGLU)."""

    lead = x.shape[:-1]
    xq, xs = rotate_quantize(x, act=act, group_scales=group_scales)
    y = int8_linear_q(xq, xs, weight, w_scale, bias=bias, out_dtype=out_dtype or x.dtype)
    return y.reshape(*lead, weight.shape[0])


def kernels_supported(device: torch.device) -> bool:
    """Whether these Triton INT8 kernels can run on ``device`` (NVIDIA SM 8.0+)."""

    if os.environ.get("ACESTEP_INT8_DISABLE_TRITON", "").strip().lower() in {"1", "true", "yes"}:
        return False
    if device.type != "cuda" or torch.version.hip is not None:
        return False
    index = device.index if device.index is not None else torch.cuda.current_device()
    return torch.cuda.get_device_capability(index) >= (8, 0)
