# Exp054 — Block Curriculum Only (Single Variable Test)

> **Status**: planned
> **Date**: 2026-05-04
> **Model**: BiDi Mamba2-1.3B (gate-based, magnitude normalization, bidi_mamba2.py)
> **Start checkpoint**: exp052 step45000.pt (QA 3.00/10)
> **Script**: `infra/train_mdlm_1.3b_exp054.py`
> **wandb**: TBD

---

## Hypothesis

**H1**: Block-size WSD curriculum (64→128→256) improves diffusion quality without breaking AR.
exp053 FAILED because mask warmup disrupted the checkpoint's adapted state (QA 3.0→1.73).
exp054 isolates block curriculum as the ONLY change from exp052. Everything else identical.

**Why block curriculum should help**: Larger blocks give backward SSM more context within each
masked region. At block=64, backward sees 64 tokens bidirectionally. At block=256, it sees 256.
LLaDA 2.0 proved progressive block growth works at 100B scale.

**Expected**: QA improves from 3.0 to ≥3.5 by step 75K (30K more steps than exp052).

---

## What changed vs exp052

| Parameter | exp052 | exp054 |
|---|---|---|
| Architecture | Gate-based BiDi | Same (bidi_mamba2.py, no changes) |
| Data | fineweb_edu + dolly 13K | Same |
| ANS_WEIGHT | 2.5 | 2.5 |
| Block size | Fixed 64 | WSD curriculum: 64→128→256 |
| Mask rate | Fixed 0.85 | Fixed 0.85 (NO warmup) |
| MASK embedding | Token 1 original | Token 1 original (NO mean init) |
| AR auxiliary loss | None | None (NO AR aux) |
| Eval questions | 10 | 30 (from exp053, lower variance) |
| Steps | 15K | 30K |
| LR_BWD | 3.5e-4 | 3.5e-4 |
| LR_GATE | 1e-3 | 1e-3 |

**Single variable: block-size curriculum.** Everything else is exp052-proven.

---

## Expected Outcomes

| Metric | exp052 (baseline) | exp054 target | Success |
|--------|-------------------|---------------|---------|
| QA score at +30K steps | 3.00 (at +15K) | ≥ 3.50 | ≥ 3.20 |
| gate_raw | 0.0214 (stable) | > 0.015 | > 0.010 |
| fw_loss | 5.0–8.0 (stable) | 4.0–7.0 | < 10.0 |
| AR coherence | OK | OK | No word salad |
| QA std across evals | ~0.6 | ~0.35 (30 questions) | < 0.5 |

---

## Failure Modes

| Failure | Diagnosis | Action |
|---------|-----------|--------|
| QA drops below 2.5 | Block growth disrupts adaptation | Revert to fixed block_size=64 |
| gate→0 | Block size too large, backward overwhelmed | Reduce max block to 128 |
| Loss spikes >20 | Block transition too abrupt | Smoother block schedule |
| OOM on 3090 | BATCH=8 + grad checkpointing | Use --batch 4 |

---

## Run Plan

```bash
# On 5090 VM
python infra/train_mdlm_1.3b_exp054.py --steps 75000

# On 3090 local (reduced batch)
python infra/train_mdlm_1.3b_exp054.py --batch 4 --steps 75000
```

Starts from exp052 step45000.pt, block curriculum starts at 64.

### Milestones

| Step | Block | Expected |
|------|-------|----------|
| 0 (45K) | 64 | Baseline QA=3.0 (from exp052 ckpt) |
| 50K | 64 | QA should be ≥3.0 (same as exp052) |
| 55K | 128 | Block growth begins |
| 60K | 128 | QA ≥3.2 |
| 65K | 256 | Full block size |
| 70K | 256 | QA ≥3.5 |
| 75K | 256 | Final: QA ≥3.5 target |

---

## Why exp053 Failed

exp053 added 4 changes simultaneously. Mask warmup (0.30→0.85) disrupted the checkpoint's
adapted diffusion state. exp052 was trained at mask_rate=0.85 for 15K steps. Resetting to
0.30 erased that adaptation. Result: QA 3.0→1.73, declining with each eval.

exp054 changes ONLY the block size. No warmup, no new losses, no embedding changes.
If QA stays ≥3.0, the baseline is preserved. If it improves, block curriculum works.

---

## Change Log

| Date | Change | Reason |
|------|--------|--------|
| 2026-05-04 | Created | Single-variable test after exp053 failure |
