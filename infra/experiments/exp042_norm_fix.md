# Exp042: MDLM from Pretrained Base + h_bwd Magnitude Normalization Fix

> **Status**: running
> **Started**: 2026-04-25
> **VM**: vast.ai 5090 ($0.59/hr)
> **Script**: infra/train_mdlm_1.3b_exp042.py
> **Checkpoint**: checkpoints/exp042_norm_fix/
> **wandb**: diffusion-exp042

## Hypothesis

All MDLM experiments exp037b–exp041 produced word salad (QA=1.0/10) because
h_bwd had unconstrained magnitude — 100× larger than h_fwd. Even with gate=0.044,
the backward path completely dominated predictions (top1_change_rate=1.0, KL=7.18).

After fixing magnitude normalization, gate will truly control mixing ratio and
MDLM training on a clean pretrained base should produce coherent output.

**Expected Outcomes**:
- bwd_overlap at step 0: ~0 (gate=0, pure forward)
- bwd_overlap at step 5K: 0.05–0.20 (gate learns, bwd contributes proportionally)
- QA at step 10K: > 2.0/10 (coherent text, even if imperfect)
- QA at step 30K: > 4.0/10 (measurably better than random)

## Key Changes vs All Prior Experiments

| Change | Why |
|--------|-----|
| **Magnitude normalization** (new) | h_bwd norm was 100× h_fwd; gate couldn't control mixing ratio |
| **Start from pretrained base** | All bidi checkpoints were trained on corrupted architecture |
| **Gate trainable** (not frozen) | Gate should learn correct scale under new normalization |
| **No resume from exp037b–exp041** | Those checkpoints have bwd weights adapted to dominate fwd |

## Architecture Fix (bidi_mamba2.py)

```python
# Before (exp033–exp041): unconstrained h_bwd
gate = torch.tanh(self.bwd_gate).to(h_fwd.dtype)
hidden_states = h_fwd + gate * h_bwd

# After (exp042+): magnitude-normalized h_bwd
h_fwd_norm = h_fwd.norm(dim=-1, keepdim=True)
h_bwd_norm = h_bwd.norm(dim=-1, keepdim=True).clamp(min=1e-6)
h_bwd_n = h_bwd * (h_fwd_norm / h_bwd_norm)
gate = torch.tanh(self.bwd_gate).to(h_fwd.dtype)
hidden_states = h_fwd + gate * h_bwd_n
```

Meaning: gate=0.05 now means 5% bwd contribution per position, always.
h_bwd can grow arbitrarily large in parameter space but its contribution to
hidden states is always bounded by h_fwd magnitude × gate.

## Config

```
MODEL_PATH  = "models/mamba2-1.3b"      # pretrained base, no bidi ckpt
STEPS       = 50_000
BATCH       = 8
SEQ         = 512
LR_BWD      = 3e-4
LR_GATE     = 1e-4
LR_NORM     = 1e-4
WARMUP      = 500
DATA        = instruct_mega.bin          # same as exp040/041
FROZEN      = mixer_fwd only            # bwd + gate + ada_norm trainable
```

## Results

| Step | PPL | QA | bwd_overlap | gate_mean | Notes |
|------|-----|----|-------------|-----------|-------|
| 0 (baseline) | — | — | — | ~0.0 | pretrained base, gate=0 |
| 5000 | — | — | — | — | |
| 10000 | — | — | — | — | |

## Diagnosis Evidence (from prior experiments)

**bwd_overlap measurements** (2026-04-25):

| Checkpoint | gate_mean | top1_change_rate | KL_div | top5_overlap | Verdict |
|-----------|-----------|-----------------|--------|--------------|---------|
| exp037b final | 0.219 | 0.936 | 4.86 | 0.143 | bwd dominated |
| exp041 step15k | 0.044 | 1.000 | 7.18 | 0.002 | bwd completely dominated |

Gate surgery (exp040) + continued training (exp041) made the problem worse:
gate dropped 5× (0.22→0.044) but KL increased 50% (4.86→7.18).

**Root cause chain**:
1. bwd mixer initialized randomly (or from fwd copy) → similar magnitude at init
2. MDLM training updates bwd weights with large LR (3e-4) without magnitude constraint
3. h_bwd norm grows unconstrained → 100× h_fwd after 10K steps
4. gate=0.044 × 100× = 4.4× forward contribution → bwd dominates
5. Model essentially discards pretrained AR representations every forward pass
6. Word salad: bwd path outputs noise at positions it hasn't learned to fill

**Why PPL=30 despite word salad**:
MDLM loss measures cross-entropy on masked tokens. Even with bwd dominating,
model can achieve PPL≈30 by memorizing token co-occurrence at the corpus level
(BERT-style MLM). But sampling from this distribution produces incoherent output
because per-position predictions are not conditioned on globally consistent context.

## Change Log

| Date | Change |
|------|--------|
| 2026-04-25 | Exp created, launched on 5090 |
