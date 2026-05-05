# Exp056 — Long Training: exp052 Recipe to 150K Steps

> **Status**: planned
> **Date**: 2026-05-05
> **Model**: BiDi Mamba2-1.3B (gate-based, magnitude normalization, bidi_mamba2.py)
> **Start checkpoint**: exp052 step75000.pt (latest, QA ~2.2/10 with 20 questions)
> **Script**: `infra/train_mdlm_1.3b_exp052.py` (on VM, unchanged recipe)
> **wandb**: TBD

---

## Hypothesis

**H1**: exp052's QA plateau at 75K steps is due to insufficient training, not architecture.
exp055 validated that gate + mask_token + frozen is the best architecture (loss 3398,
accuracy 2x better than any proj fusion variant). The model was still slowly improving
at 75K — extending to 150K should push QA past 2.5.

**Expected**: QA ≥ 3.0/10 by step 150K (with 20-question eval).

---

## What changed vs exp052

| Parameter | exp052 (baseline) | exp056 |
|---|---|---|
| Architecture | Gate-based BiDi | Same — no changes |
| Data | fineweb_edu + dolly 13K | Same |
| ANS_WEIGHT | 2.5 | 2.5 |
| Block size | Fixed 64 | Fixed 64 |
| Mask rate | Cosine per-sample | Same |
| MASK_TOKEN_ID | 50277 | Same |
| Optimizer | AdamW fp32 | Same |
| BATCH | 4 | Same |
| LR_BWD | 3.5e-4 | Same |
| LR_GATE | 3.5e-4 | Same |
| Forward | Frozen | Frozen |
| Steps | 75K total | 150K total (+75K) |
| Eval questions | 20 | 20 |

**Nothing changed.** This is pure "train longer."

---

## Expected Outcomes

| Metric | exp052 at 75K | exp056 target | Success |
|--------|---------------|---------------|---------|
| QA score | 2.16/10 (20q) | ≥ 3.00 | ≥ 2.50 |
| gate_raw | ~0.0194 | > 0.015 | > 0.010 |
| fw_loss | 5.0–8.0 | 4.0–7.0 | < 10.0 |
| Best single answer | ? | ≥ 5.0 | ≥ 4.0 |

---

## Run Plan

```bash
# On 5090 VM — resume from exp052 latest checkpoint
# Modify exp052 script: RESUME_FROM → exp052 step75K, STEPS → 150K
python infra/train_mdlm_1.3b_exp052.py
```

Starts from exp052 step75K.pt (or step45K if 75K unavailable).
Everything identical to exp052 except total step count.

### Time estimate

- exp052 did 30K steps in ~8hrs on 5090 (BATCH=4, no grad checkpointing)
- 75K more steps ≈ 20hrs on 5090
- Total cost: ~$12 on vast.ai 5090 ($0.60/hr)

### Milestones

| Step | Expected |
|------|----------|
| 75K (start) | QA ~2.2 (exp052 baseline) |
| 90K | QA ≥ 2.4 |
| 105K | QA ≥ 2.6 |
| 120K | QA ≥ 2.8 |
| 135K | QA ≥ 3.0 |
| 150K | QA ≥ 3.0 (final) |

---

## Failure Modes

| Failure | Diagnosis | Action |
|---------|-----------|--------|
| QA still 2.2 at 120K | Model saturated on fineweb+dolly | Add domain data (finance, SQL) |
| Loss stops decreasing | Learning rate too low for late training | Slight LR increase or cosine decay restart |
| Gate → 0 | Backward path dying | Accept — gate at 0.02 means AR preserved |
| QA drops | Catastrophic forgetting | Revert to last good checkpoint |

---

## Why This Should Work

1. exp055 proved exp052's architecture is optimal — no better config exists
2. exp052's loss was still decreasing at 75K (not fully converged)
3. QA was slowly trending up (1.5 → 2.2 over 30K steps)
4. Gate stable at 0.02 — model is learning, not collapsing
5. LLaDA/Dream train for billions of tokens — we've only done ~200M

---

## Change Log

| Date | Change | Reason |
|------|--------|--------|
| 2026-05-05 | Created | exp055 validated exp052 recipe, extend training |
