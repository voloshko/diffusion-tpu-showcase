# Diffusion — Mamba2 SSM Diffusion Language Model

Non-autoregressive language model using **Mamba2 State Space Models** with **masked discrete diffusion** (MDLM). Parallel token generation replaces sequential autoregressive decoding, trading memory-bandwidth bottleneck for compute-bound tensor core utilization.

## Why This Matters

Autoregressive LLMs generate one token at a time — fundamentally memory-bandwidth limited. Diffusion LMs denoise entire sequences in parallel — compute-bound, fully utilizing GPU tensor cores. Mamba2's linear-time SSM (vs Transformer's quadratic attention) compounds this throughput advantage. [DiffuApriel](https://arxiv.org/abs/2511.15927) demonstrated **8.2x throughput** over Transformer-based diffusion at 1.3B scale.

This project builds a production-quality diffusion LM from open-weights Mamba2 backbones, with a custom **Mojo/MAX inference engine** targeting NVIDIA, AMD, and Apple Silicon GPUs.

## Architecture

**Bidirectional Mamba2 with gated fusion** — the first (to our knowledge) open-source diffusion LM built on pure SSM backbones:

```
Per layer (48 layers, 1.3B base):
  x -> AdaRMSNorm(x, sigma(t))          # timestep conditioning
  -> Conv1d (shared, pretrained)
  -> h_fwd = SSD_forward(x)             # pretrained Mamba2 forward scan
  -> h_bwd = SSD_forward(flip(x)).flip  # backward scan, trained from scratch
  -> h_bwd_n = h_bwd * (||h_fwd||/||h_bwd||)  # magnitude normalization
  -> gate = tanh(learnable_scalar)
  -> h = h_fwd + gate * h_bwd_n        # additive fusion, forward preserved
  -> out_proj(h) + residual
```

**Key design decisions validated through exhaustive search** (exp055, 12-trial Optuna grid):

| Choice | Tested | Winner | Why |
|--------|--------|--------|-----|
| Fusion method | gate vs projection (90/10, 80/20) | **gate** | Additive — preserves forward AR signal. Projection replaces output entirely, breaks AR. |
| Masking strategy | mask_token vs random replacement | **mask_token** | Dedicated MASK token (50277) gives cleaner signal than random vocab noise |
| Forward SSM | frozen vs unfrozen (LR=1e-5) | **frozen** | Even 1e-5 LR corrupts pretrained sequential dependencies, causes repetition collapse |
| Normalization | none vs magnitude norm | **magnitude norm** | Unnormalized h_bwd grows 100x larger than h_fwd, gate cannot control mixing |

## Experiment Results

### exp052 — First Coherent Diffusion Output (QA 3.0/10)

**Breakthrough experiment** — first to consistently produce grammatically correct, topically relevant, factually accurate answers from diffusion sampling. Previous experiments produced word salad or repetitive loops.

| Metric | Value |
|--------|-------|
| Model | BiDi Mamba2 1.3B (2.6B total params) |
| Training data | fineweb_edu 10B tokens + dolly 13K QA |
| Training steps | 15K (30K total from pretrained start) |
| GPU | RTX 5090, ~1600 tok/s |
| Best QA score | **3.0/10** (LLM-judged, 20 questions) |

**Best generated answers** (64-step DDPM from fully masked input):

| Score | Question | Generated Answer |
|-------|----------|-----------------|
| **7.0** | How do vaccines work? | "At vaccines initial exposure, they stimulate and train your body's defenses." |
| **7.0** | Why do we need sleep? | "Sleep is essential for health." |
| **5.75** | How to start investing? | "You can start investing with very small amounts right now." |
| **5.5** | What is photosynthesis? | "Photosynthesis is the process used by living plants to make food." |
| **3.5** | What is greenhouse effect? | "It is a process that leads to global warming and..." |

### exp055 — Optuna Architecture Search (12-trial exhaustive grid)

Validated every major architecture choice. Each trial: 2K steps from exp052 checkpoint, QA eval, AR baseline test.

| Fusion | Masking | Forward | Loss | Accuracy |
|--------|---------|---------|------|----------|
| **gate** | **mask_token** | **frozen** | **3398** | **0.157** |
| proj_90_10 | mask_token | unfrozen | 4186 | 0.081 |
| proj_80_20 | mask_token | frozen | 4245 | 0.070 |
| gate | replacement | frozen | 4298 | 0.118 |

Gate fusion wins by 23% loss reduction over projection. MASK token wins by 15% over replacement. Frozen forward is mandatory.

### exp056 — Long Training (in progress)

Extending exp052 recipe to 150K total steps. Currently running on 5090 VM. Target: QA >= 3.0/10 with more stable scores.

### exp042 — Magnitude Normalization Fix

Diagnosed and fixed the root cause of word salad across 8+ failed experiments: unconstrained h_bwd magnitude growing 100x larger than h_fwd, making gate meaningless. After fix, gate truly controls backward contribution at every position.

## Experiment History

| Exp | Approach | QA/10 | Status | Key Finding |
|-----|----------|-------|--------|-------------|
| exp016 | First BiDi Mamba2 MDLM design | — | design | Pure SSM bidi architecture, no flash_attn needed |
| exp042 | Magnitude normalization fix | 2.54 | complete | h_bwd 100x dominance was root cause of word salad |
| exp052 | fineweb_edu + dolly dual-loss | **3.00** | complete | First coherent diffusion output. Word salad eliminated. |
| exp053 | Block curriculum + mask warmup + AR aux | 1.73 | failed | Mask warmup disrupted adapted checkpoint state |
| exp054 | Block curriculum only | — | skipped | Isolated test after exp053 failure |
| exp055 | Optuna architecture search (12 trials) | — | complete | Gate+mask+frozen validated as optimal combo |
| exp056 | Long training to 150K steps | — | running | Testing if longer training pushes QA past 3.0 |

## Infrastructure

- **Training**: PyTorch + mamba_ssm on vast.ai 5090 ($0.59/hr) and B200 ($2.97/hr)
- **Inference engine**: Mojo/MAX targeting NVIDIA (Turing+), AMD (MI300X+), Apple Silicon (future)
- **Data**: 10B+ pre-tokenized tokens on HuggingFace (`voloshko/training-data`)
- **Checkpoints**: HuggingFace (`voloshko/training-checkpoints`), safetensors format
- **Tracking**: wandb for all experiments
- **Serving**: B200 trains+serves on same GPU, Cloudflare Tunnel for endpoints

## Project Structure

```
impl/
  bidi_model/
    bidi_mamba2.py          # Gate-based BiDi Mamba2 (exp052 validated)
    bidi_mamba2_proj.py     # Projection fusion variant (exp055 rejected)
    bitlinear.py            # 1.58-bit quantization for training
  training/
    noise_schedule.py       # MDLM sigma schedule, move_chance, sample_t
    sample.py               # DDPM sampling (64-step denoising)
engine/
  cuda/                     # CUDA custom kernels + Mojo inference engine
infra/
  train_mdlm_1.3b_exp052.py  # Best training script (gate+mask+frozen)
  optuna_arch_search.py      # 12-trial architecture search (exp055)
  experiments/               # Experiment cards with hypothesis + results
specs/                        # Spec-driven requirements (DEPS.toml graph)
```

## Key References

- [DiffuApriel](https://arxiv.org/abs/2511.15927) — Mamba2 + diffusion, 8.2x throughput over Transformer diffusion
- [MDLM](https://arxiv.org/abs/2406.07524) — Masked diffusion training framework
- [Mamba2 SSD](https://arxiv.org/abs/2405.21060) — State Space Duality architecture
- [Dream](https://arxiv.org/abs/2508.15487) — 7B diffusion LM scaling
- [NBDiff](https://arxiv.org/abs/2512.06776) — AR preservation during diffusion training
- [LLaDA 2.0](https://arxiv.org/abs/2512.15745) — Block curriculum at 100B scale
- [Mercury](https://www.inceptionlabs.ai) — Commercial diffusion LM validation
