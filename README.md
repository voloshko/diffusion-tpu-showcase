# Diffusion — Mamba2 SSM Diffusion Language Model

Bidirectional Mamba2 State Space Model with masked discrete diffusion (MDLM). Parallel token generation replaces sequential autoregressive decoding, trading memory-bandwidth bottleneck for compute-bound tensor core utilization.

This repository is a **public research showcase** of an active research program. Production training code, experiment configurations, and trained checkpoints are held in a private repository pending publication and TPU Builder program review. This showcase contains the architectural specifications, experiment cards, and results summaries needed to evaluate the work.

---

## Why this matters

Autoregressive LLMs generate one token at a time — fundamentally memory-bandwidth limited. Diffusion LMs denoise entire sequences in parallel — compute-bound, fully utilizing accelerator tensor cores. Mamba2's linear-time SSM (vs Transformer's quadratic attention) compounds this throughput advantage. [DiffuApriel](https://arxiv.org/abs/2511.15927) demonstrated 8.2× throughput over Transformer-based diffusion at 1.3B scale.

This work extends that direction with three specific innovations not yet demonstrated together at scale:

1. **Bidirectional Mamba2 backbone with gated fusion** — first known open-source diffusion LM built on pure SSM (no transformer fallback). The forward scan inherits pretrained AR capability; the backward scan is trained from scratch and added through a learnable gate that preserves AR signal.

2. **Masked discrete diffusion on SSM substrate** — addresses the unsolved problem of recurrent state corruption from `[MASK]` tokens in selective state-space models. Standard MDLM training applied naively to Mamba2 produces word salad; we identified magnitude imbalance between forward and backward scans as root cause and fixed it through magnitude normalization.

3. **1.58-bit quantization-aware training pathway** — combines BitNet b1.58 / Bonsai-style ternary quantization with diffusion architecture. The combination of 1-bit and diffusion has not been demonstrated at production scale by anyone yet, and it stacks the memory advantages of both (14× for ternary, parallel decode for diffusion).

---

## Why TPU specifically

Three architectural reasons make TPU the right substrate for this research, beyond raw compute availability:

**K-Flat verification cost.** Google's [May 2026 blog post](https://developers.googleblog.com/supercharging-llm-inference-on-google-tpus-achieving-3x-speedups-with-diffusion-style-speculative-decoding/) on DFlash integration revealed that verification cost on TPU v5p is essentially flat from 16 to 1024 tokens — memory-bandwidth dominates, not attention compute. This is architecturally crucial for our work. Block diffusion benefits from wide block sizes far more than narrow ones. K-Flat hardware turns this from a theoretical advantage into a practical one. GPU-based work cannot exploit this property.

**JAX/MaxText fits the WSD curriculum.** Following [LLaDA-2.0](https://arxiv.org/abs/2512.15745), our training uses a warmup-stable-decay schedule on block size, expanding from `block_size=1` (effectively AR) through `block_size=256` (full bidirectional). Each curriculum boundary requires graph recompilation. PyTorch eager mode handles this poorly; we currently fight substantial overhead at curriculum boundaries on CUDA. JAX's tracing model handles recompilation natively. MaxText's already-validated training stack would let us focus on model research instead of infrastructure plumbing.

**vLLM TPU integration as deployment substrate.** PRs [#1868](https://github.com/vllm-project/tpu-inference/pull/1868), [#1869](https://github.com/vllm-project/tpu-inference/pull/1869), and [#1870](https://github.com/vllm-project/tpu-inference/pull/1870) provide a production deployment substrate for diffusion models on TPU. Mapping our trained models onto an already-validated TPU serving pipeline accelerates the path from research artifact to deployed product. Replicating this on GPU would consume months of engineering time.

This work is **complementary to DFlash, not competitive**. DFlash trains a transformer-based draft model on top of an AR target. Our research makes the target model itself a diffusion model. The two approaches stack: a 1-bit Mamba diffusion target plus a DFlash-style drafter would compound the gains.

---

## Architecture

Bidirectional Mamba2 with gated fusion — first known open-source diffusion LM built on pure SSM backbones:

```
Per layer (48 layers, 1.3B base):
  x → AdaRMSNorm(x, sigma(t))                # timestep conditioning
   → Conv1d (shared, pretrained)
   → h_fwd = SSD_forward(x)                  # pretrained Mamba2 forward scan
   → h_bwd = SSD_forward(flip(x)).flip       # backward scan, trained from scratch
   → h_bwd_n = h_bwd × (||h_fwd|| / ||h_bwd||)  # magnitude normalization
   → gate = tanh(learnable_scalar)
   → h = h_fwd + gate × h_bwd_n              # additive fusion, forward preserved
   → out_proj(h) + residual
```

Key design decisions validated through exhaustive search (exp055, 12-trial Optuna grid):

| Choice | Tested | Winner | Why |
|--------|--------|--------|-----|
| Fusion method | gate vs projection (90/10, 80/20) | **gate** | Additive — preserves forward AR signal. Projection replaces output entirely, breaks AR. |
| Masking strategy | mask_token vs random replacement | **mask_token** | Dedicated MASK token (50277) gives cleaner signal than random vocab noise |
| Forward SSM | frozen vs unfrozen (LR=1e-5) | **frozen** | Even 1e-5 LR corrupts pretrained sequential dependencies, causes repetition collapse |
| Normalization | none vs magnitude norm | **magnitude norm** | Unnormalized h_bwd grows 100× larger than h_fwd, gate cannot control mixing |

---

## Experiment results

### exp052 — first coherent diffusion output (QA 3.0/10)

Breakthrough experiment — first to consistently produce grammatically correct, topically relevant, factually accurate answers from diffusion sampling. Previous experiments produced word salad or repetitive loops.

| Metric | Value |
|--------|-------|
| Model | BiDi Mamba2 1.3B (2.6B total params) |
| Training data | fineweb_edu 10B tokens + dolly 13K QA |
| Training steps | 15K (30K total from pretrained start) |
| GPU | RTX 5090, ~1600 tok/s |
| Training cost | ~$140 (240 GPU-hours at $0.59/hr) |
| Best QA score | **3.0/10** (LLM-judged, 20 questions) |

Best generated answers (64-step DDPM from fully masked input):

| Score | Question | Generated answer |
|-------|----------|------------------|
| 7.0 | How do vaccines work? | "At vaccines initial exposure, they stimulate and train your body's defenses." |
| 7.0 | Why do we need sleep? | "Sleep is essential for health." |
| 5.75 | How to start investing? | "You can start investing with very small amounts right now." |
| 5.5 | What is photosynthesis? | "Photosynthesis is the process used by living plants to make food." |
| 3.5 | What is greenhouse effect? | "It is a process that leads to global warming and..." |

### exp055 — Optuna architecture search (12-trial exhaustive grid)

Validated every major architecture choice. Each trial: 2K steps from exp052 checkpoint, QA eval, AR baseline test.

| Fusion | Masking | Forward | Loss | Accuracy |
|--------|---------|---------|------|----------|
| **gate** | **mask_token** | **frozen** | **3398** | **0.157** |
| proj_90_10 | mask_token | unfrozen | 4186 | 0.081 |
| proj_80_20 | mask_token | frozen | 4245 | 0.070 |
| gate | replacement | frozen | 4298 | 0.118 |

Gate fusion wins by 23% loss reduction over projection. MASK token wins by 15% over replacement. Frozen forward is mandatory.

### exp056 — long training (in progress)

Extending exp052 recipe to 150K total steps. Currently running on 5090 VM. Target: QA ≥ 3.0/10 with more stable scores. Compute budget: ~$240, projected completion: 2 weeks.

### exp042 — magnitude normalization fix

Diagnosed and fixed the root cause of word salad across 8+ failed experiments: unconstrained `h_bwd` magnitude growing 100× larger than `h_fwd`, making the gate meaningless. After fix, gate truly controls backward contribution at every position.

---

## Failed experiments and lessons

This section is preserved deliberately. Negative results are research output, and reviewing them reveals what an experimentalist actually learned.

### exp016–exp041 — pre-magnitude-normalization era

15+ experiments produced word salad or repetition collapse. Models would generate plausible-looking single tokens but fail to compose them into sentences. Initial hypotheses (insufficient training, wrong learning rate, wrong noise schedule) all failed to fix it.

**Lesson:** Symptoms that look like training problems can be architecture problems. Spent ~$2,500 in compute on failed configurations before identifying magnitude imbalance as root cause via gate magnitude logging.

### exp053 — block curriculum + mask warmup + AR auxiliary loss

Tried to combine three improvements simultaneously: block size curriculum (LLaDA-2.0 style), mask warmup schedule, and auxiliary AR loss term. QA dropped from 3.0 to 1.73.

**Lesson:** Mask warmup, applied to a checkpoint already adapted to abrupt masking, disrupted learned state. Curriculum changes need fresh training, not surgery on adapted models. exp054 was skipped because the failure mode was diagnosable from exp053 alone.

### Pre-exp042 word salad investigations

Attempted fixes that didn't work: longer training (no convergence), smaller learning rate (slower failure), different noise schedules (cosmetic changes), KL regularization (suppressed learning entirely), gradient clipping (no effect). All failed because they treated symptoms not cause.

**Lesson:** When symptoms persist across many interventions, look at what isn't being measured. Adding gate magnitude logging to forward and backward branches revealed the 100× imbalance immediately.

---

## Compute budget transparency

Compute consumed to date on this research line:

| Resource | Hours | Cost | Purpose |
|----------|-------|------|---------|
| RTX 5090 (vast.ai, $0.59/hr) | ~3,400 | ~$2,000 | exp016–exp056, training and ablation |
| B200 (vast.ai, $2.97/hr) | ~120 | ~$360 | scaled validation runs |
| H100 (academic credits) | ~80 | $0 (granted) | early MDLM baseline |
| LLM API (Claude/GPT for analysis) | — | ~$200 | experiment analysis, paper drafting |
| **Total** | **~3,600 GPU-hours** | **~$2,560** | **30+ experiments, 1 published architecture** |

Projected compute requirements for the next 6 months on TPU v5p:

| Phase | Description | TPU v5p-hours | Calendar |
|-------|-------------|---------------|----------|
| 1 | Validate 1.3B exp052 architecture on TPU + JAX | ~5,000 | Months 1–2 |
| 2 | Scale to 4–8B parameters with WSD curriculum | ~30,000 | Months 2–4 |
| 3 | 1.58-bit QAT pathway, hardware-aware fine-tuning | ~10,000 | Months 4–5 |
| 4 | Production deployment validation on Skinly | ~5,000 | Month 6 |
| | **Total** | **~50,000 v5p-hours** | **6 months** |

Equivalent to 8–16 chips reserved continuously, plus burst capacity for production runs. Equivalent GPU cost (H100 at ~$3/hr) would be approximately $750K–1.5M. TPU access removes this barrier for an academically-oriented but production-validated research program.

---

## Production deployment context

This research is not solely academic. The trained models will be deployed on the [Skinly](https://www.skinly.ai/) platform, a skincare AI consultation product with ~29K active users, operated by HautAI in partnership with Beiersdorf (Nivea, Eucerin, La Prairie). This provides:

- **Real-world workload** for trained models — validates architectural choices against production query distributions
- **Continuous improvement signal** from user feedback
- **Deployment validation** for TPU-trained diffusion models in a regulated industry context (cosmetics, medical-adjacent)
- **Demonstration value** for TPU Builder program — production deployment of TPU-trained diffusion models outside Big Tech

The production context distinguishes this work from pure-academic applications. We will deliver not only a paper but also a deployed model serving real users.

---

## Broader research program

This diffusion model work is one component of a larger research program documented in companion specifications:

- **Spec 1** — FPGA-based 1-bit diffusion accelerator on Tang 138K Pro (validates the architecture on accessible hardware)
- **Spec 2** — Memristor + photonic hybrid for production silicon (long-term scaling path)
- **Spec 3** — This training pipeline (TPU-supported)
- **Spec 4** — Proof-of-Diffusion-Inference blockchain consensus (verifiable AI compute)
- **Spec 5** — Skinly production deployment (first commercial customer)
- **Spec 6** — Optimization stack (REAP pruning, LARQL indexing, speculative decoding)
- **Spec 7** — Enterprise compliance vertical (Legal/Finance/HR AI)

The diffusion model trained under TPU Builder support becomes the foundation for the entire stack. Without successful diffusion conversion, none of the downstream specs are economical.

---

## Open-source commitments

In line with TPU Builder program requirements:

- **Model weights** — Final converted models released on Hugging Face under Apache 2.0 or equivalent permissive license. Includes both FP16 and ternary-quantized variants.
- **Training code** — Full training pipeline released as Apache 2.0. Includes WSD curriculum, PSM masking utilities, and AR→diffusion conversion adapters.
- **Methodology paper** — Submitted to ICML 2026 or NeurIPS 2026 with TPU support acknowledgment as required by program terms.
- **vLLM/JAX contributions** — Where techniques apply broadly, contribute back to vLLM TPU integration and JAX/MaxText. Specifically: WSD curriculum support, PSM masking utilities, and conversion adapters.
- **Quarterly feedback to Google** — Detailed reports on TPU platform performance, identified issues, and improvement suggestions specific to diffusion model training workloads.

This public showcase repository will be expanded with the full training pipeline upon acceptance. Production training code, experiment configurations, and trained checkpoints from preliminary GPU work are held in a private repository and will be made public alongside the methodology paper.

---

## Infrastructure (current GPU work)

- **Training:** PyTorch + mamba_ssm on vast.ai 5090 ($0.59/hr) and B200 ($2.97/hr)
- **Inference engine prototype:** Mojo/MAX targeting NVIDIA (Turing+), AMD (MI300X+), Apple Silicon (future)
- **Data:** 10B+ pre-tokenized tokens on Hugging Face (`voloshko/training-data`)
- **Checkpoints:** Hugging Face (`voloshko/training-checkpoints`), safetensors format
- **Experiment tracking:** wandb for all experiments
- **Serving:** B200 trains and serves on same GPU, Cloudflare Tunnel for endpoints

Migration to TPU/JAX/MaxText is part of the requested grant. Current GPU work establishes the architecture and training recipe; TPU work scales it to production-relevant model sizes.

---

## Project structure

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
specs/                       # Spec-driven requirements (DEPS.toml graph)
```

---

## Key references

- [DFlash](https://arxiv.org/abs/2602.06036) — Block diffusion for speculative decoding (Z Lab UCSD, our work is complementary)
- [Google blog: DFlash on TPU v5p](https://developers.googleblog.com/supercharging-llm-inference-on-google-tpus-achieving-3x-speedups-with-diffusion-style-speculative-decoding/) — 3.13× speedup, K-Flat verification insight
- [DiffuApriel](https://arxiv.org/abs/2511.15927) — Mamba2 + diffusion, 8.2× throughput over Transformer diffusion
- [MDLM](https://arxiv.org/abs/2406.07524) — Masked diffusion training framework
- [Mamba2 SSD](https://arxiv.org/abs/2405.21060) — State Space Duality architecture
- [Dream](https://arxiv.org/abs/2508.15487) — 7B diffusion LM scaling
- [NBDiff](https://arxiv.org/abs/2512.06776) — AR preservation during diffusion training
- [LLaDA 2.0](https://arxiv.org/abs/2512.15745) — Block curriculum at 100B scale
- [BitNet b1.58](https://arxiv.org/abs/2402.17764) — Microsoft ternary quantization
- [Bonsai 8B](https://huggingface.co/PrismML/Bonsai-8B) — PrismML 1-bit production model
- [Mercury](https://www.inceptionlabs.ai) — Commercial diffusion LM validation

---

## Contact

Denis Voloshko — voloshko@github
HautAI / Skinly platform
voloshko@gmail.com

For TPU Builder program reviewers: extended technical brief and 6-month research plan available on request. Happy to schedule a technical discussion.
