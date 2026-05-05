# Exp053 — Gate-Based BiDi + Research Improvements (LLaDA/NBDiff/Stable-DiffCoder)

> **Status**: FAILED
> **Date**: 2026-05-04 — 2026-05-04
> **Model**: BiDi Mamba2-1.3B (gate-based, magnitude normalization, bidi_mamba2.py)
> **Start checkpoint**: exp052 step45000.pt (QA 3.00/10)
> **Script**: `infra/train_mdlm_1.3b_exp053.py`
> **wandb**: TBD

---

## Hypothesis

**H1**: Block-size WSD curriculum (64→128→256) improves diffusion quality without breaking AR.
exp052 used fixed block_size=64. Growing block size lets the model adapt to larger bidirectional
context windows progressively. LLaDA 2.0 (100B scale) proved this at 1→4→32→64→4096; we adapt
conservatively (64→128→256) because SSMs are more sensitive to MASK corruption than Transformers.
**Expected**: diffusion generation coherence improves as blocks grow, gate stays >0.015.

**H2**: Mask-ratio warmup (0.30→0.85 over 2K steps) stabilizes early training.
exp052 started at MAX_MASK_RATE=0.85 from step 1, which worked because it resumed from exp042
(30K steps already adapted). For fresh starts or curriculum changes, capping early corruption
prevents gradient explosion. Stable-DiffCoder (ByteDance Seed) showed both loss and gradient
norm substantially more stable with warmup.
**Expected**: smoother loss curve in first 2K steps, no loss spikes >20.

**H3**: MASK embedding = mean of all token embeddings reduces OOD shock.
MASK_TOKEN_ID=1 injects a single token's embedding into all masked positions. If that embedding
is far from the manifold of real tokens, the SSM sees it as adversarial input (HiSPA effect).
Initializing as the mean keeps it closer to the token distribution centroid.
**Expected**: initial loss ~5% lower vs random MASK embedding at step 0.

**H4**: AR auxiliary loss (weight=0.1) preserves pretrained knowledge during diffusion training.
NBDiff (Tian et al., Dec 2025) showed that adding a next-token prediction loss on unmasked
positions is the single most important trick for maintaining AR quality during AR→diffusion
transition. Without it, diffusion training gradually overwrites AR representations.
**Expected**: AR text generation remains coherent throughout training, gate stays >0.018.

**H5**: 30 eval questions reduce QA variance enough to distinguish real improvement from noise.
exp052 used 10 questions with QA swinging 1.1–3.0 between evals. 30 questions should reduce
variance by ~√3, making a 0.5-point improvement detectable.
**Expected**: QA standard deviation across evals drops from ~0.6 to ~0.35.

**H6 (primary)**: Combined improvements push QA from 3.0 to ≥4.0/10 over 30K steps.
exp052 was still improving at step 45K (QA=3.00, upward trend). Longer training alone might
reach 3.5. Block curriculum + AR preservation + mask warmup should add another 0.5-1.0 points.
**Expected**: QA ≥ 4.0 by step 30K (step 75K from pretrained start).

---

## What changed vs exp052

| Parameter | exp052 | exp053 |
|---|---|---|
| Architecture | Gate-based BiDi | Same (bidi_mamba2.py, no changes) |
| Data | fineweb_edu + dolly 13K | Same + auto-detect JSONL formats |
| ANS_WEIGHT | 2.5 | 2.5 (unchanged) |
| Block size | Fixed 64 | WSD curriculum: 64→128→256 |
| Mask rate | Fixed 0.85 | Warmup: 0.30→0.85 over 2K steps |
| MASK embedding | Token 1 original | Mean of all token embeddings |
| AR auxiliary loss | None | Weight 0.1 (NBDiff) |
| Eval questions | 10 | 30 |
| Steps | 15K | 30K |
| LR_BWD | 3.5e-4 | 3.5e-4 (unchanged) |
| LR_GATE | 1e-3 | 1e-3 (unchanged) |

---

## Expected Outcomes

| Metric | exp052 (baseline) | exp053 target | Success |
|--------|-------------------|---------------|---------|
| QA score at +30K steps | 3.00 (at +15K) | ≥ 4.00 | ≥ 3.50 |
| gate_raw | 0.0214 (stable) | > 0.015 | > 0.010 |
| fw_loss | 5.0–8.0 (stable) | 4.0–7.0 | < 10.0 |
| AR coherence | OK | OK | No word salad |
| Best single answer | 7.0 (vaccines) | ≥ 7.5 | ≥ 7.0 |
| QA std across evals | ~0.6 | ~0.35 | < 0.5 |

---

## Failure Modes

| Failure | Diagnosis | Action |
|---------|-----------|--------|
| QA drops below 3.0 | Curriculum too aggressive, blocks growing too fast | Revert to fixed block_size=64 |
| gate→0 | AR aux loss too weak, diffusion overwrites fwd | Increase AR_AUX_WEIGHT to 0.3 |
| Loss spikes >20 | Mask warmup insufficient | Extend MASK_WARMUP_STEPS to 5K |
| OOM on 3090 | BATCH=8 + grad checkpointing + dual loss | Use --batch 4 |
| dolly data missing | No JSONL found | Script falls back to fineweb-only mode |

---

## Run Plan

### Mode 1: Continue from exp052 (recommended)

```bash
# On 5090 VM
python infra/train_mdlm_1.3b_exp053.py

# On 3090 local (reduced batch)
python infra/train_mdlm_1.3b_exp053.py --batch 4
```

Starts from exp052 step45000.pt, block curriculum starts at 64.

### Mode 2: Full training from pretrained

```bash
python infra/train_mdlm_1.3b_exp053.py --from-pretrained
```

Block curriculum: 1→4→32→64→128→256. Longer warmup needed.

### Milestones

| Step | Block | Mask Rate | Expected |
|------|-------|-----------|----------|
| 0 | 64 | 0.30 | Baseline QA=3.0 (from exp052 ckpt) |
| 2K | 64 | 0.85 | Mask warmup complete, loss stabilizing |
| 5K | 64 | 0.85 | First eval, QA should be ≥3.0 |
| 10K | 128 | 0.85 | Block growth begins, QA ≥3.3 |
| 15K | 128 | 0.85 | Compare with exp052 at same step count |
| 20K | 256 | 0.85 | Full block size, QA ≥3.5 |
| 25K | 256 | 0.85 | QA convergence zone |
| 30K | 256 | 0.85 | Final: QA ≥4.0 target |

---

## Research References

| Improvement | Paper | arXiv | Key finding |
|-------------|-------|-------|-------------|
| Block-size WSD | LLaDA 2.0 | 2512.15745 | 1→4→32→64→4096 curriculum, 100B scale |
| Mask-ratio warmup | Stable-DiffCoder | 2601.15892 | Capped corruption during warmup, stable gradients |
| MASK embedding init | MDLM / Dream-7B | 2406.07524 / 2508.15487 | Mean embedding reduces OOD shock |
| AR auxiliary loss | NBDiff | 2512.06776 | Single most important trick for AR preservation |
| Gate-based BiDi | exp052 | internal | QA 3.0/10, word salad eliminated |

---

## Actual Results

| Step | QA | gate | fw_loss | block | mask_rate | Notes |
|------|-----|------|---------|-------|-----------|-------|
| 45100 | — | 0.0200 | 4.94 | 64 | 0.33 | Start, warmup active |
| 50000 | 1.89 | 0.0187 | 5.91 | 64 | 0.85 | Warmup done, QA dropped from 3.0 |
| 55000 | 1.83 | 0.0177 | 5.34 | 64 | 0.85 | No recovery |
| 60000 | 1.73 | 0.0171 | 5.28 | 128 | 0.85 | Block grew, QA still falling |

**Outcome**: QA regressed 3.0 → 1.73. H6 FAILED (target ≥4.0).

### Hypothesis Verdicts

| Hypothesis | Expected | Actual | Verdict |
|------------|----------|--------|---------|
| H1: Block curriculum improves diffusion | QA improves as blocks grow | No improvement at block=128 | INCONCLUSIVE (gate declining may mask effect) |
| H2: Mask warmup stabilizes training | Smoother loss, no spikes >20 | Loss stable BUT QA regressed 3.0→1.73 | **HARMED** — disrupted checkpoint's adapted state |
| H3: Mean mask embedding reduces OOD shock | 5% lower initial loss | fw_loss 4.94 at start (exp052 was 5-8) | PLAUSIBLE but can't isolate |
| H4: AR aux loss preserves pretrained knowledge | Gate >0.018, AR coherent | Gate 0.0200→0.0171, AR aux 1.1-1.5 | **FAILED** — gate declining faster than exp052 |
| H5: 30 eval questions reduce variance | QA std ~0.35 | Std across 3 evals: 0.08 | CONFIRMED — variance much lower |
| H6: Combined push QA to ≥4.0 | QA ≥4.0 | QA 1.73 | **FAILED** |

### Root Cause

**Mask-ratio warmup (H2) was the primary failure**. exp052 was trained at mask_rate=0.85 for 15K steps — the backward SSM and gate had adapted to that corruption level. exp053 reset mask_rate to 0.30 and warmed back to 0.85 over 2K steps. This:

1. **Erased learned backward adaptation** — backward SSM saw less corruption, drifted away from 0.85-adapted weights
2. **Gate declined faster** — with less masking signal, backward contribution became less useful, gate shrank
3. **AR aux loss couldn't compensate** — it preserves AR on unmasked positions but doesn't fix disrupted diffusion state

**Mask warmup is only useful for fresh starts (from pretrained), not checkpoint resumes.**

### Follow-up: exp054

Resume exp052 checkpoint with ONLY block-size curriculum. No warmup, no AR aux, no mean embedding. Single-variable test.

---

## Change Log

| Date | Change | Reason |
|------|--------|--------|
| 2026-05-04 | Results recorded | QA 1.73/10, mask warmup identified as failure cause |
| 2026-05-04 | Created | exp052 QA=3.0 baseline, add research improvements |
