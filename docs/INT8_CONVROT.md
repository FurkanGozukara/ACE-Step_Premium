# INT8 ConvRot Quantization

INT8 ConvRot replaced the removed FP8 options (DiT `fp8_weight_only` / `fp8_scaled`,
the SAM-Audio FP8 cache and the LoRA "FP8 scaled" frozen base) on October 11, 2026.
Older settings, presets, CLI arguments and training configs that name an FP8 mode load
INT8 ConvRot instead.

## Models

Prequantized files live in `MonsterMMORPG/Wan_GGUF` and are fetched by
`HF_model_downloader.py` (part of the `main` bundle, so `Windows_Download_All_Models.bat`
downloads them) or automatically the first time the app needs them.

| Downloader key | Content | Used by |
| --- | --- | --- |
| `ACEStep_1_5_XL_Turbo_INT8_ConvRot` | Folder, 5.66 GiB | DiT quantization `int8_convrot` / `int8_convrot_fast` with an XL Turbo model |
| `ACEStep_1_5_XL_SFT_INT8_ConvRot` | Folder, 5.66 GiB | Same, XL SFT |
| `ACEStep_1_5_XL_Base_INT8_ConvRot` | Folder, 5.66 GiB | Same, XL Base |
| `sam-audio-int8` | `SAM-Audio-Large-INT8-ConvRot.safetensors`, 4.32 GiB | SAM-Audio quantization `int8_convrot` (12GB/10GB presets) |

The selected model stays the BF16 name in the UI; `acestep/quant/names.py` maps it to
the INT8 folder. Models without an INT8 build load in BF16.

## Format

- DiT: the 288 decoder transformer-block projections (self-attention q/k/v/o,
  cross-attention q/o, MLP gate/up/down) are INT8. SAM-Audio: the 242 transformer
  attention and feed-forward projections. Every other tensor is the unchanged BF16 one.
- Each weight row is multiplied by a regular Hadamard matrix
  `(H4 x H4 x H4 x H4) / 16` per 256-input group (64 when the width is not a multiple
  of 256), then quantized with one FP32 scale per output row; the scale is the
  MSE-optimal clip of the row absmax (three-stage search).
- Tensors: `<layer>.weight` int8, `<layer>.weight_scale` float32 `[N]`,
  `<layer>.comfy_quant` (JSON marker), plus `_quantization_metadata` in the header -
  the `int8_tensorwise` + `convrot` convention of ComfyUI.

## Runtime

- `acestep/quant/convrot_kernels.py`: Triton kernels for NVIDIA SM80+. Activations are
  rotated and quantized in one kernel (optionally applying SwiGLU first), the GEMM uses
  INT8 tensor cores with INT32 accumulation and dequantizes per 256 group in FP32.
  `int8_convrot` uses one activation scale per (row, 256 group); `int8_convrot_fast`
  uses one per row.
- `acestep/quant/dit_int8.py`: builds the model on the meta device, assigns the
  checkpoint tensors straight to the target device, fuses q/k/v and gate/up into single
  GEMMs and enables `acestep/quant/dit_precision.py` (FP32 residual stream and timestep
  MLP, fused norms, fused QK-norm + RoPE, direct FlashAttention). The BF16 path uses the
  same FP32-residual inference path.
- Cross-attention k/v (computed once per generation) and every layer on GPUs without the
  kernels run weight-only: rotate the activation, dequantize, BF16/FP16 matmul.
- SAM-Audio runs weight-only by default (`ACESTEP_SAM_INT8_MODE=w8a8` switches 256-group
  layers to W8A8). SAM is launch-bound per 10 s chunk, and weight-only measured the
  highest accuracy.
- LoRA training (`use_int8_base`): frozen decoder Linear weights are kept as INT8 codes
  and dequantized per call in forward and backward (`acestep/quant/training_int8.py`).

## Converting

From the app folder, inside the venv:

```bash
python -m acestep.quant.dit_int8_convert models/ACEStep_1_5_XL_SFT_BF16 models/ACEStep_1_5_XL_SFT_INT8_ConvRot
python -m acestep.quant.sam_int8 models/SAM-Audio-Large-BF16.safetensors models/SAM-Audio-Large-INT8-ConvRot.safetensors
```

Both write a report with per-layer relative weight error and cosine (DiT: mean 0.87%,
max 1.44-1.45%, min cosine 0.99995) and refuse any layer below cosine 0.999.

## Verification (RTX 5090, October 11, 2026)

Accuracy is measured against FP32, not BF16: the DiT velocity output on inputs captured
from real generations (60 s instrumental, 120 s pop vocal, 240 s orchestral vocal),
every denoising step. Final latents are not used as the main metric, because BF16 and
FP32 runs of the same seed already diverge by 20-58%.

| Model | Path | Conditional error | Guided error (CFG 7) | DiT step, ms (60/120/240 s) |
| --- | --- | ---: | ---: | --- |
| XL SFT | BF16, previous path | 1.56% | 9.62% | 96.8 / 180.1 / 372.3 |
| XL SFT | BF16, FP32-residual path | 0.76% | 4.10% | 75.2 / 142.1 / 290.5 |
| XL SFT | INT8 ConvRot | 1.05% | 5.51% | 56.0 / 87.5 / 186.8 |
| XL SFT | INT8 ConvRot fast | 1.15% | 6.51% | 49.6 / 73.9 / 152.8 |
| XL Base | BF16, previous path | 1.59% | 9.89% | 97.8 / 180.3 / 372.9 |
| XL Base | INT8 ConvRot | 1.04% | 5.33% | 52.1 / 88.0 / 187.3 |
| XL Turbo | BF16, previous path | 2.22% (late steps) | - | 71.1 / 102.4 / 178.6 |
| XL Turbo | INT8 ConvRot | 2.28% (late steps) | - | 44.7 / 52.4 / 92.3 |

End to end (steady state, previous BF16 path -> INT8 ConvRot): SFT 1.67-1.83x, Base
1.59-1.86x, Turbo 1.12-1.26x faster; peak allocated VRAM 11.88 -> 8.34 GiB (DiT + VAE +
text encoder).

SAM-Audio, 120 s song, vocals, SNR against an FP32 run: INT8 ConvRot 19.24 dB, BF16
18.28 dB, removed FP8 cache 15.02 dB. The 12GB preset peak (NVML, full song, max of 3)
went from 9.36 GiB (FP8) to 7.20 GiB; one 10 s chunk takes 3.68 s (FP8 3.31 s, BF16
2.47 s).
