"""Higher-precision inference paths for the ACE-Step XL DiT.

Measured against an fp32 evaluation of the same weights, most of the BF16
model's own numerical error comes from rounding the residual stream to BF16
after every sub-block and from the BF16 timestep MLP that produces the adaLN
modulation. Keeping the residual stream, the RMSNorm/adaLN math and the
timestep MLP in fp32 (the sub-block GEMMs and attention still run in BF16 or
INT8) cuts that error, and lets the INT8 ConvRot model match the plain BF16
model's distance to the fp32 result. The cost is a few extra elementwise
passes per layer.

The patches are applied per module instance and only change inference: with
gradients enabled or in training mode every patched module runs its original
code, so LoRA training numerics and memory are unchanged. The model code
files are not modified. Set ``ACESTEP_DIT_FP32_RESIDUAL=0`` to disable.
"""

from __future__ import annotations

import os
import types

import torch
import torch.nn.functional as F
from torch import nn


def _rms_norm_fp32(norm: nn.Module, x32: torch.Tensor) -> torch.Tensor:
    variance = x32.pow(2).mean(-1, keepdim=True)
    return norm.weight.float() * (x32 * torch.rsqrt(variance + norm.variance_epsilon))


def _linear_fp32(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    # Plain weights only: quantized tensor subclasses (torchao) cannot be cast to fp32.
    if isinstance(module, nn.Linear) and type(module.weight) in (torch.Tensor, nn.Parameter):
        bias = None if module.bias is None else module.bias.float()
        return F.linear(x, module.weight.float(), bias)
    return module(x.to(torch.bfloat16)).float()


def _use_original(module: nn.Module) -> bool:
    return module.training or torch.is_grad_enabled()


def _timestep_embedding_forward_fp32(self, t):
    if _use_original(self):
        return type(self).forward(self, t)
    t_freq = self.timestep_embedding(t, self.in_channels)
    temb = _linear_fp32(self.linear_2, F.silu(_linear_fp32(self.linear_1, t_freq)))
    timestep_proj = _linear_fp32(self.time_proj, F.silu(temb)).unflatten(1, (6, -1))
    return temb, timestep_proj


def _dit_layer_forward_fp32_residual(
    self,
    hidden_states,
    position_embeddings,
    temb,
    attention_mask=None,
    position_ids=None,
    past_key_value=None,
    output_attentions=False,
    use_cache=False,
    cache_position=None,
    encoder_hidden_states=None,
    encoder_attention_mask=None,
    **kwargs,
):
    if _use_original(self):
        return type(self).forward(
            self, hidden_states, position_embeddings, temb, attention_mask=attention_mask,
            position_ids=position_ids, past_key_value=past_key_value, output_attentions=output_attentions,
            use_cache=use_cache, cache_position=cache_position, encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask, **kwargs,
        )
    compute_dtype = self.self_attn_norm.weight.dtype
    modulation = self.scale_shift_table.float() + temb.float()
    shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = modulation.chunk(6, dim=1)
    hidden = hidden_states.float()

    normed = (_rms_norm_fp32(self.self_attn_norm, hidden) * (1 + scale_msa) + shift_msa).to(compute_dtype)
    attn_output, self_attn_weights = self.self_attn(
        hidden_states=normed,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        position_ids=position_ids,
        output_attentions=output_attentions,
        use_cache=False,
        past_key_value=None,
        **kwargs,
    )
    hidden = hidden + attn_output.float() * gate_msa

    cross_attn_weights = None
    if self.use_cross_attention:
        normed = _rms_norm_fp32(self.cross_attn_norm, hidden).to(compute_dtype)
        attn_output, cross_attn_weights = self.cross_attn(
            hidden_states=normed,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=encoder_attention_mask,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            **kwargs,
        )
        hidden = hidden + attn_output.float()

    normed = (_rms_norm_fp32(self.mlp_norm, hidden) * (1 + c_scale_msa) + c_shift_msa).to(compute_dtype)
    hidden = hidden + self.mlp(normed).float() * c_gate_msa

    outputs = (hidden,)
    if output_attentions:
        outputs += (self_attn_weights, cross_attn_weights)
    return outputs


_FUSED_STATE: dict[str, object] = {}


def _fused_available(x: torch.Tensor) -> bool:
    if not x.is_cuda or torch.version.hip is not None:
        return False
    if "ok" not in _FUSED_STATE:
        try:
            from flash_attn import flash_attn_func  # noqa: F401

            from . import fused_kernels  # noqa: F401

            index = x.device.index if x.device.index is not None else torch.cuda.current_device()
            _FUSED_STATE["ok"] = torch.cuda.get_device_capability(index) >= (8, 0)
        except Exception:
            _FUSED_STATE["ok"] = False
    return bool(_FUSED_STATE["ok"])


def _fused_self_attention(attn: nn.Module, x: torch.Tensor, position_embeddings) -> torch.Tensor:
    from flash_attn import flash_attn_func

    from .fused_kernels import qk_norm_rope

    b, l, _ = x.shape
    head_dim = attn.head_dim
    fused = getattr(attn, "qkv_fused", None)
    if fused is not None:
        qkv = fused.fused(x)
        q_width, k_width, _ = fused.split_sizes
        q = qkv[..., :q_width]
        k = qkv[..., q_width:q_width + k_width]
        v = qkv[..., q_width + k_width:]
    else:
        q, k, v = attn.q_proj(x), attn.k_proj(x), attn.v_proj(x)
    cos, sin = position_embeddings
    q, k = qk_norm_rope(q, k, attn.q_norm.weight, attn.k_norm.weight, attn.q_norm.variance_epsilon, cos, sin, head_dim)
    v = v.reshape(b, l, -1, head_dim)
    window = attn.sliding_window
    window_size = (window - 1, window - 1) if window is not None and l > window else (-1, -1)
    out = flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=attn.scaling, causal=False, window_size=window_size)
    return attn.o_proj(out.reshape(b, l, -1))


def _dit_layer_forward_fused(
    self,
    hidden_states,
    position_embeddings,
    temb,
    attention_mask=None,
    position_ids=None,
    past_key_value=None,
    output_attentions=False,
    use_cache=False,
    cache_position=None,
    encoder_hidden_states=None,
    encoder_attention_mask=None,
    **kwargs,
):
    """fp32-residual DiT layer with fused Triton norms, q/k-norm+RoPE and residual updates.

    Falls back to the reference fp32-residual path whenever the fast path's
    assumptions do not hold (gradients, attention weights requested, a mask,
    a non-FlashAttention backend, or no supported GPU).
    """

    if (
        output_attentions
        or _use_original(self)
        or attention_mask is not None
        or getattr(self.self_attn.config, "_attn_implementation", "") != "flash_attention_2"
        or not _fused_available(hidden_states)
    ):
        return _dit_layer_forward_fp32_residual(
            self, hidden_states, position_embeddings, temb, attention_mask=attention_mask,
            position_ids=position_ids, past_key_value=past_key_value, output_attentions=output_attentions,
            use_cache=use_cache, cache_position=cache_position, encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask, **kwargs,
        )
    from .fused_kernels import gated_residual_add_, modulated_rms_norm

    compute_dtype = self.self_attn_norm.weight.dtype
    modulation = self.scale_shift_table.float() + temb.float()
    shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = modulation.chunk(6, dim=1)
    hidden = hidden_states if hidden_states.dtype == torch.float32 and hidden_states.is_contiguous() else hidden_states.float().contiguous()

    normed = modulated_rms_norm(hidden, self.self_attn_norm.weight, self.self_attn_norm.variance_epsilon,
                                scale_msa, shift_msa, out_dtype=compute_dtype)
    gated_residual_add_(hidden, _fused_self_attention(self.self_attn, normed, position_embeddings), gate_msa)

    if self.use_cross_attention:
        normed = modulated_rms_norm(hidden, self.cross_attn_norm.weight, self.cross_attn_norm.variance_epsilon,
                                    out_dtype=compute_dtype)
        attn_output, _ = self.cross_attn(
            hidden_states=normed,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=encoder_attention_mask,
            past_key_value=past_key_value,
            output_attentions=False,
            use_cache=use_cache,
            **kwargs,
        )
        gated_residual_add_(hidden, attn_output)

    normed = modulated_rms_norm(hidden, self.mlp_norm.weight, self.mlp_norm.variance_epsilon,
                                c_scale_msa, c_shift_msa, out_dtype=compute_dtype)
    gated_residual_add_(hidden, self.mlp(normed), c_gate_msa)
    return (hidden,)

class _CastInput(nn.Module):
    """Casts the fp32 residual stream back to the compute dtype before ``proj_out``."""

    def __init__(self, inner: nn.Module, dtype: torch.dtype) -> None:
        super().__init__()
        self.inner = inner
        self.dtype = dtype

    def forward(self, x):
        return self.inner(x.to(self.dtype))


def fp32_residual_enabled() -> bool:
    return os.environ.get("ACESTEP_DIT_FP32_RESIDUAL", "1").strip().lower() not in {"0", "false", "no", "off"}


def enable_fp32_residual_inference(model: nn.Module, fused: bool = True) -> bool:
    """Patch an ACE-Step XL model's DiT decoder for the fp32 residual path.

    Returns ``False`` (and changes nothing) when the decoder does not have the
    expected XL structure.
    """

    if not fp32_residual_enabled():
        return False
    decoder = getattr(model, "decoder", None)
    layers = getattr(decoder, "layers", None)
    proj_out = getattr(decoder, "proj_out", None)
    if decoder is None or layers is None or not isinstance(proj_out, nn.Sequential) or len(proj_out) != 3:
        return False
    if getattr(decoder, "_acestep_fp32_residual", False):
        return True
    required = ("self_attn_norm", "self_attn", "mlp_norm", "mlp", "scale_shift_table", "use_cross_attention")
    if not all(all(hasattr(layer, attr) for attr in required) for layer in layers):
        return False
    layer_forward = _dit_layer_forward_fused if fused else _dit_layer_forward_fp32_residual
    for layer in layers:
        layer.forward = types.MethodType(layer_forward, layer)
    for embedding in (getattr(decoder, "time_embed", None), getattr(decoder, "time_embed_r", None)):
        if embedding is not None and hasattr(embedding, "timestep_embedding"):
            embedding.forward = types.MethodType(_timestep_embedding_forward_fp32, embedding)
    proj_out[0] = _CastInput(proj_out[0], proj_out[1].weight.dtype)
    decoder._acestep_fp32_residual = True
    return True
