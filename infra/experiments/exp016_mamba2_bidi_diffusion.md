# EXP-016: Mamba2 1.3B Bidirectional Diffusion (MDLM)

> **Status**: pending (waiting for EXP-015 AR baseline)
> **Target GPU**: RTX 3090 (local)
> **Estimated time**: ~4 hours (batch=1, ~500 tok/s est)
> **Script**: `infra/train_mamba2_diffusion.py`
> **wandb**: project `diffusion-mamba2`, run `exp016-bidi-mdlm`
> **Depends on**: EXP-015 (AR baseline proves model learns SQL)

## Goal

First diffusion training on Mamba2 1.3B using DiffuMamba architecture.
Prove that bidirectional Mamba2 + MDLM loss produces coherent text
from fully masked input.

## Architecture (DiffuMamba-style)

```
Per layer (48 layers):
  x → AdaRMSNorm(x, sigma(t))
  → Conv1d (shared, pretrained)
  → h_fwd = SSD_forward(x)      [pretrained weights]
  → h_bwd = SSD_forward(flip(x)).flip  [random init]
  → h = h_fwd + gate * h_bwd    [gate starts at 0]
  → out_proj(h) + residual
```

- Forward SSM: pretrained Mamba2 1.3B weights
- Backward SSM: random init, same architecture
- Fusion: additive with learnable gate (DiffuMamba validated)
- Timestep: sigma(t) → sinusoidal embed → MLP → per-layer scale+shift

## Why This Architecture

- DiffuMamba paper (2511.15927) validated at 1.3B scale
- 5.3x throughput over Transformer diffusion
- No attention → no flash_attn → trains on 3090 locally
- Bidirectional SSM is natural (forward + reverse scan)
- Our Hymba experiments showed bidi breaks causal SSM; this avoids that

## Config

| Param | Value | Reason |
|-------|-------|--------|
| Model | BidiMamba2 1.3B (~2.6B total) | DiffuMamba validated |
| LR (backward+AdaLN) | 3e-4 | New params, fast learning |
| LR (forward SSM) | 3e-5 | Preserve pretrained knowledge |
| LR schedule | Cosine with 500-step warmup | Standard |
| Optimizer | AdamW, betas=(0.9, 0.95) | SSM best practice |
| Weight decay | 0.1 | Standard (exclude A_log, D, dt_bias) |
| Batch | 1 | Memory limited (2.6B params + AdamW ≈ 23GB) |
| SEQ | 512 | Balance quality + memory |
| Steps | 10000 | ~5M tokens, validate architecture |
| Loss | MDLM (cosine noise, sigma param) | From kuleshov-group/mdlm |
| [MASK] token | 50287 (last pad token) | GPT-NeoX vocab boundary |
| Gradient clipping | 1.0 | Essential for SSM |
| Data | 60% SQL + 40% general | Same as EXP-015 |

## Eval (every 1000 steps)

1. **DDPM generation** — 64 denoising steps from fully masked input
2. **SQL fill** — mask after SQL prompt, denoise to fill
3. **Loss tracking** — weighted + unweighted loss, mask ratio

## Memory Budget (3090, 24GB)

```
Model (bf16):         5.3 GB  (2636M × 2 bytes, all loaded)
AdamW m (f32):        5.2 GB  (1292M TRAINABLE × 4 bytes)
AdamW v (f32):        5.2 GB  (1292M TRAINABLE × 4 bytes)
Activations+grads:    4.0 GB  (batch=1, seq=512)
TOTAL:               19.7 GB  ← forward SSM FROZEN to fit!

Forward SSM frozen (1344M params), only backward+AdaLN trained (1292M).
Verified: smoke test (3 steps) completed on 3090.
```

## Success Criteria

- MDLM loss decreasing consistently
- At step 5K: some readable English from fully masked input
- At step 10K: SQL-like patterns in fill mode
- No catastrophic forgetting (forward SSM preserved)

## Key Differences from Hymba Experiments

| Aspect | Hymba (EXP-001→014) | Mamba2 (EXP-016) |
|--------|---------------------|-------------------|
| Architecture | Parallel SSM+Attention | Pure SSM (bidi) |
| Bidi approach | Repurpose causal | Separate fwd+bwd scans |
| flash_attn needed | Yes (blocks local) | No |
| AR inference | Broken by bidi training | Not attempted |
| CUDA binary | ~2000 lines | PyTorch (native mamba_ssm) |
| Throughput | 6K tok/s (5090) | TBD |

## Change Log

| Date | Change | Notes |
|------|--------|-------|
| 2026-04-02 | Created | Based on DiffuMamba research findings |
