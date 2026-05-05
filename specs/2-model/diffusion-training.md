# Diffusion Training Specification

> **Status**: active
> **Depends on**: [2-model/bidi-adaptation, 2-model/quality-targets]
> **Last changed**: 2026-03-14
> **Change trigger**: Initial creation

## Constraints

From `2-model/bidi-adaptation`:
- Model is bidirectional Mamba2 with ~970M total params (concat fusion) or ~570M (additive fusion)
<!-- CHANGED: 2026-03-14 — triggered by 2-model/base-model verification: 48 layers doubles bidi overhead -->
- Forward SSM initialized from pretrained, backward from random
- Timestep conditioning via adaptive RMSNorm

From `2-model/quality-targets`:
- Must pass G4 (coherent generation) within first 1B tokens
- Training loss target <4.0
- Perplexity target <25 on Pile test

## Decisions

### Training objective: MDLM (Masked Discrete Diffusion Language Modeling)

**Forward process (corruption):**
Each token position independently transitions to [MASK] at rate α(t):
```
q(x_t | x_0) = α(t) · δ(x_t = [MASK]) + (1 - α(t)) · δ(x_t = x_0)
```
where α(t) follows a cosine schedule: `α(t) = 1 - cos(πt/2)`

**Reverse process (denoising):**
Model predicts clean token probabilities for all masked positions:
```
p_θ(x_0 | x_t, t) = softmax(model(x_t, t))
```

**Loss function (corrected per kuleshov-group/mdlm):**
<!-- CHANGED: 2026-04-02 — triggered by MDLM codebase analysis -->
Noise is parameterized via sigma(t), not alpha(t) directly:
```
sigma(t) = -log(eps + (1-eps) * cos(pi*t/2))     # eps=1e-3
move_chance(t) = 1 - exp(-sigma(t))               # mask probability
dsigma(t) = pi/2 * (1-eps)*sin(pi*t/2) / (eps + (1-eps)*cos(pi*t/2))
```

Loss with importance weighting:
```
L = E_{t~U(eps,1)} [ (dsigma/dt) / (exp(sigma(t)) - 1) * (-log p_θ(x_0 | x_t, t)) ]
  = E_t [ w(t) * NLL ]
  where w(t) = dsigma / expm1(sigma)
```

Key differences from our earlier simplified formulation:
- eps=1e-3 in noise schedule (numerical stability at t=0 and t=1)
- t sampled from U(eps, 1), NOT U(0, 1) — avoids zero-mask degenerate case
- Antithetic sampling: stratify t across batch to reduce variance
- Subs parameterization: model predicts p(x_0|x_t), not score
- [MASK] logit forced to -inf before softmax (model can't predict MASK)
- Unmasked positions clamped to one-hot (loss only meaningful at masked positions)

### Training hyperparameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Optimizer | AdamW | Standard for LLM training |
| Learning rate | 3e-4 (peak) | Standard for 350M-class |
| LR schedule | Cosine decay to 3e-5 | With 2000-step linear warmup |
| Batch size | 32,768–65,536 tokens effective | BS=4-8 × seq=1024 × grad_accum=8 (scale BS with VRAM) |
| Sequence length | 1024 | Standard for Pile training |
| Training tokens | 6B | ~5-7 days on M4 Pro, ~12h on A100 |
| Precision | bf16 mixed | bf16 forward, fp32 optimizer states |
| Gradient checkpointing | Yes | Required for 24GB VRAM |
| Weight decay | 0.1 | Standard AdamW |
| Gradient clipping | 1.0 | Stabilize early training |
| Noise schedule | Cosine | α(t) = 1 - cos(πt/2) |
| Timestep sampling | Uniform t ~ U(0, 1) | Per MDLM paper |

### Training data

| Dataset | Tokens | Usage |
|---------|--------|-------|
| OpenWebText2 | ~17B available | Primary training data |
| Pile (held-out) | ~5B | Validation / perplexity eval |

Tokenization: GPT-NeoX tokenizer (matching pretrained mamba2 model).

### Training phases

**Phase 1: Warm-up (0–500M tokens)**
- All parameters trainable
- Backward SSM learning rate 10× higher than forward (catch-up schedule)
- Monitor: training loss should decrease smoothly
- **Gate check: G1 (loss < 4.0 by 1B tokens)**

**Phase 2: Main training (500M–4B tokens)**
- Uniform learning rate across all parameters
- Cosine decay active
- **Gate check: G4 (coherent generation) by 1B tokens**
- **Gate check: G3 (50+ token coherent spans) by 2B tokens**

**Phase 3: Refinement (4B–6B tokens)**
- Lower learning rate (cosine tail)
- Possibly increase sequence length to 2048
- **Gate check: G2 (perplexity < 25) at end**

### Checkpointing strategy

Save checkpoint every 500M tokens. Keep last 3 + best (lowest val loss).
Each checkpoint: ~2.7GB (670M params × 4 bytes fp32 state_dict).

### Hardware plan
<!-- CHANGED: 2026-03-16 — actual benchmarks from RunPod training -->

| Option | tok/s | Batch size | Time (6B tok) | Cost | Notes |
|--------|-------|------------|---------------|------|-------|
| RTX 3090 (local) | ~14K | 4 | ~5 days | $0 | Verified, sm86 |
| RTX 5090 (RunPod) | 20K→35-40K | 4→8 | ~2-3.5 days | ~$40-58 @ $0.69/hr | Verified, sm120 (Blackwell) |
| B200 (RunPod) | est. 150-200K | 64+ | ~8-10 hours | ~$36-45 @ $3.59-5/hr | sm120, same wheels as 5090 |
| A100 SXM (RunPod) | est. 40-50K | 8-16 | ~1.5-2 days | ~$50-67 @ $1.39/hr | sm80 |

Best cost-efficiency: **RTX 5090** ($0.69/hr, High stock on RunPod).
B200 not yet available on RunPod but architecturally compatible (sm120).

⚠️ `mamba_ssm` CUDA kernels do NOT work on MPS. Pure PyTorch fallback is
~2-3× slower. For M4 Pro training, need to implement SSD scan in pure PyTorch
or use the `mamba.py` reference implementation (no custom CUDA).

## Interface

```yaml
training_output:
  format: safetensors
  total_params: ~970M (concat fusion) or ~570M (additive fusion)
  checkpoint_size: ~3.9GB (concat) or ~2.3GB (additive)
  final_checkpoint: "bidi-mamba2-370m-mdlm-6B.safetensors"
  
  training_metadata:
    tokens_trained: 6B
    final_loss: <target 4.0>
    final_ppl: <target 25>
    noise_schedule: cosine
    base_model: "state-spaces/mamba2-370m"
    
training_config:
  framework: pytorch
  mamba_backend: pure-pytorch  # or cuda if available
  precision: bf16-mixed
  effective_batch_size: 32768
  sequence_length: 1024
  total_tokens: 6B
  optimizer: adamw
  peak_lr: 3e-4
```

## Implementation Notes

### Codebase setup
```bash
# Fork MDLM as starting point
git clone https://github.com/kuleshov-group/mdlm
cd mdlm

# Key files to modify:
# - model.py: Replace DiffusionTransformer with BiDiMamba2
# - noise_schedule.py: Reuse as-is (cosine schedule)
# - diffusion.py: Reuse loss computation, modify forward pass
# - sample.py: Reuse sampling loop
```

### Critical implementation detail: pure PyTorch SSD
For M4 Pro training without CUDA, implement SSD scan as:
```python
def ssd_scan_pytorch(x, A, B, C, dt):
    """Pure PyTorch SSD scan — no custom CUDA kernels needed.
    Slower than Triton but runs on any backend (CPU, MPS, CUDA)."""
    batch, seq_len, d_inner = x.shape
    d_state = A.shape[-1]
    
    # Discretize
    dA = torch.exp(dt.unsqueeze(-1) * A)  # [B, L, D, N]
    dB = dt.unsqueeze(-1) * B  # [B, L, D, N]
    
    # Scan (sequential, but works on MPS)
    h = torch.zeros(batch, d_inner, d_state, device=x.device)
    outputs = []
    for t in range(seq_len):
        h = dA[:, t] * h + dB[:, t] * x[:, t, :, None]
        y = (h * C[:, t]).sum(-1)
        outputs.append(y)
    
    return torch.stack(outputs, dim=1)
```
This is O(BLD·N) sequential — slow but correct. For training with gradient
checkpointing, this is acceptable at 350M scale.

### Training for low-step inference
<!-- CHANGED: 2026-03-15 — real-time agent requirements -->

For real-time deployment (1-3 steps), the model must produce acceptable output
even with minimal denoising. Training considerations:

1. **Timestep sampling bias**: current training samples t~U(0,1) uniformly.
   For 1-step inference, the model sees t=1 (fully masked) → t=0 (clean) in
   one jump. Consider adding more training weight to large t values.

2. **Consistency distillation**: train a student model to match the 10-step
   teacher in 1-3 steps. Proven technique from image diffusion (consistency models).

3. **Progressive training**: start with 10-step, gradually reduce to 1-step
   during training. The model learns to produce better single-step outputs.

These are Phase 2+ optimizations. The current MDLM training produces a model
that works at any step count out of the box — quality just degrades gracefully.

## Mamba2 1.3B Diffusion Training Plan (2026-04-02)
<!-- CHANGED: 2026-04-02 — triggered by DiffuMamba research + Mamba2 1.3B download -->

### Architecture: BidiMamba2 + AdaLN
Based on DiffuMamba (2511.15927), adapted for fine-tuning pretrained weights:

```
For each of 48 layers:
  x → AdaRMSNorm(x, t_embed)
  → Conv1d (shared, from pretrained)
  → h_fwd = SSD_forward(x, A_f, B_f, C_f, dt_f)    [pretrained]
  → h_bwd = SSD_forward(x.flip, A_b, B_b, C_b, dt_b).flip  [new, random init]
  → h = h_fwd + h_bwd                                [additive fusion]
  → out_proj(h) + residual
```

### Training config for 1.3B diffusion
| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Model | BidiMamba2 1.3B (~2.7B total) | DiffuMamba validated |
| Optimizer | AdamW, betas=(0.9, 0.95) | SSM standard |
| LR (backward+AdaLN) | 3e-4 | New params, needs fast learning |
| LR (forward SSM) | 3e-5 | Pretrained, preserve knowledge |
| LR schedule | Cosine to 1/10 of peak | With 500-step warmup |
| Batch | 1-2 (3090) / 4-8 (5090) | Memory limited |
| SEQ | 512 | Balance quality + memory |
| Noise | Cosine (MDLM) | Validated |
| Timestep sampling | Antithetic U(eps, 1) | Variance reduction |
| Weight decay | 0.1 (exclude A_log, D, dt_bias) | SSM best practice |
| Gradient clipping | 1.0 | Essential for SSM |
| Data | 60% SQL + 40% general | Same as EXP-015 |

### Training strategy: two LR groups
1. **Frozen/slow group**: forward SSM params (A_f, B_f, C_f, dt_f, conv1d, out_proj) — lr=3e-5
2. **Fast group**: backward SSM params + AdaLN + timestep MLP — lr=3e-4

This preserves pretrained knowledge while letting new bidi params catch up.
DiffuMamba trains from scratch, but we're fine-tuning — different dynamics.

## Open Questions

1. ~~Is 6B tokens enough?~~ Reduce scope: start with 20M tokens (10K steps) to
   validate architecture, then scale up.
2. ~~MDLM vs SEDD?~~ **RESOLVED: MDLM (simpler, DiffuMamba uses it)**
3. ~~Pure PyTorch SSD scan on MPS~~ — **Not needed. NVIDIA GPU with mamba_ssm CUDA kernels.**
4. Quality at 1-step vs 10-step: measure after training.
5. Should forward SSM be completely frozen or slow-trained? Need to experiment.
6. Memory: BidiMamba2 1.3B is ~2.7B params total — fits on 3090 batch=1 only.
   Is batch=1 sufficient or do we need cloud?

## Change Log

| Date | Change | Triggered by |
|------|--------|-------------|
| 2026-03-14 | Initial creation | BiDi adaptation + quality targets |
| 2026-03-14 | Updated param counts (670M→970M/570M depending on fusion) and checkpoint sizes | base-model verification cascade |
| 2026-03-15 | Added real-time agent deployment modes, 1-step inference, GPU colocation scenario | Agent use case analysis |
| 2026-03-16 | Updated hardware plan with actual benchmarks (RTX 3090, 5090, B200 estimates), batch size range | RunPod training benchmarks |
| 2026-04-02 | Corrected MDLM loss formula (sigma parameterization, eps, antithetic sampling). Added Mamba2 1.3B diffusion training plan with BidiMamba2 + AdaLN. Two-LR-group strategy. | DiffuMamba research + MDLM codebase analysis |
