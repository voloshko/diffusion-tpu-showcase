# Architecture Evolution — Beyond Mamba2

> **Status**: draft
> **Depends on**: [2-model/bidi-adaptation]
> **Last changed**: 2026-05-03
> **Change trigger**: Optuna exp062 failure + research synthesis (HiSPA, MaBERT, LLaDA 2.0, NBDiff, Fast-dLLM v2)

## Current State

We have a working Mamba2 BiDi + MDLM system with custom CUDA/Mojo kernels.
370M, 1.3B, 3B trained. 8B training in progress. Edge inference infrastructure ready.

## Architecture Landscape (March 2026)

### Tier 1: Proven replacements for Mamba2

| Architecture | vs Mamba2 | Production | BiDi Compatible | Kernels |
|-------------|-----------|------------|-----------------|---------|
| **Gated DeltaNet** | Better quality across the board | Qwen3-Next (80B), Kimi Linear | ✅ GLA proven in DiG (CVPR 2025) | FlashLinearAttention |
| **Mamba-3** | +0.6pp accuracy, solves parity tasks | Research (March 2026) | Likely (same SSM framework) | Not yet |
| **Hybrid 7:1** (SSM + Attention) | Enables ICL, format-following | Jamba, Nemotron-H, Zamba2 | ✅ Attention layers are naturally BiDi | Standard FA2/FA3 |

### Tier 2: Radical but relevant

| Architecture | Key Advantage | Trade-off | Diffusion Compatible |
|-------------|--------------|-----------|---------------------|
| **BitNet b1.58** | 12× energy, 0.4GB for 2B model | Ternary weights {-1,0,1} | ✅ Drop-in BitLinear replacement |
| **xLSTM 7B** | ~50% faster than Mamba2 inference | sLSTM is sequential (no BiDi) | ⚠️ mLSTM only |
| **Titans** | 2M+ context, neural long-term memory | More complex architecture | ✅ MAC variant feeds into attention |
| **MoE** | 2.2× fewer training steps | Routing complexity | ✅ LLaDA-MoE proved it for diffusion |

### Tier 3: Skip for now

KAN (too slow), Hyena (absorbed into Mamba), MEGALODON (no adoption),
RetNet (less ecosystem), TTT (conflicts with parallel denoising).

## Priority Actions

### 1. Replace Mamba2 → Gated DeltaNet (highest impact)

Evidence is overwhelming. Use 3:1 ratio (GDN : full BiDi attention) from Qwen3-Next.
FlashLinearAttention provides ready kernels. Our Mojo kernel can be adapted —
the core SSD scan is similar, delta rule replaces scalar gating.

**Effort:** ~2 weeks kernel adaptation + 1 week training validation
**Expected gain:** +5-10% quality at same compute, better ICL and retrieval

### 2. Implement Autoresearch Loop (Karpathy pattern)

```
LLM agent proposes change → modify train.py → run 5-min experiment →
keep/discard based on val_bpb → repeat 700 times → best architecture
```

**Setup:**
- Single file: `train.py` with architecture + optimizer + loop
- Single metric: `val_bpb` (bits per byte on validation)
- Fixed budget: 5 min per experiment on 3090/4090
- Agent: Claude or GPT-4 with code execution
- µP for hyperparameter transfer from 100M proxy to 8B target

**Search space:**
- Layer types: Mamba2, Gated DeltaNet, Mamba-3, mLSTM, attention
- Hybrid ratios: 3:1, 7:1, 15:1 (SSM : attention)
- MoE: expert count (64-256), top-k routing (4-8), shared experts
- BitNet: ternary weights for specific layers
- d_model, n_layers, d_state, expand ratio, headdim

**Cost:** ~50K GPU-hours (~$5K on spot) for comprehensive search
**Expected gain:** 10-20% training speedup + quality improvement

### 3. Retrieval-Augmented Training (RAG during training)

```mermaid
flowchart LR
    BATCH[Training Batch<br/>input_ids] --> FWD[Forward Pass<br/>generate predictions]
    FWD --> EMBED[Embed predictions<br/>bge-small, 2ms]
    EMBED --> SEARCH[GPU Vector Search<br/>FAISS IVF-PQ, 5ms]
    SEARCH --> CONTEXT[Retrieved Ground Truth<br/>top-5 documents]
    CONTEXT --> LOSS[Retrieval-Agreement Loss<br/>penalize deviations from RAG]
    LOSS --> BWD[Backward Pass<br/>update weights]
    BWD --> BATCH
```

**Two approaches:**

**A. RETRO-style (frozen retriever, recommended first):**
- Freeze BERT/bge embeddings for knowledge base
- Add chunked cross-attention every 4 layers
- GPU-resident FAISS index (100K-5M docs in 1-2GB VRAM)
- 5-15% training overhead, 2.58% additional GPU hours
- InstructRetro finding: improves representations even when retrieval removed at inference

**B. End-to-end differentiable (REALM-style, future):**
- Gradient flows through retrieval scores
- Retriever improves alongside LLM
- Async index refresh every N steps
- More complex but higher ceiling

**For our system:** Start with (A). The B200 has 13GB free VRAM —
enough for bge-small (0.5GB) + FAISS index (1.5GB) + activations.
Same 3-stream architecture: training (low) + inference (high) + RAG (medium).

**Expected gain:** 10× parameter efficiency on knowledge tasks (RETRO proved this)

### 4. Add MoE to SSM Layers (after architecture settled)

- MoE-Mamba: 2.2× fewer training steps
- LLaDA-MoE: proven for masked diffusion
- DeepSeek-V3 routing: auxiliary-loss-free, 256 fine-grained experts
- Expert-choice routing natural for diffusion (full sequence available)
- **Kernel reference**: [DeepSeek TileKernels](https://github.com/deepseek-ai/TileKernels) —
  production MoE dispatch kernels (top-k gate, expand/reduce, load-balance loss) built with
  TileLang. Requires SM90+ (H100/Blackwell) for FP8 path; routing math works on any GPU.
  Use `tile_kernels/moe/` as reference when implementing aux-free routing.

**Wait until architecture search (step 2) identifies best base layer type,
then add MoE on top. Don't MoE-ify Mamba2 if we're switching to GDN.**

## RAG-Grounded Training — Detailed Design

The key insight: **during training, we generate predictions, retrieve ground truth
from the knowledge base, and penalize disagreement — all in one forward pass.**

```python
# Modified training step with RAG grounding
def training_step_with_rag(model, batch, rag_engine, alpha=0.1):
    # Standard MDLM forward
    predictions = model(batch.noisy_tokens, batch.timestep)

    # RAG: embed predictions, search knowledge base
    with torch.cuda.stream(rag_stream):
        pred_text = decode(predictions.argmax(-1))
        context = rag_engine.search(pred_text, k=5)

    # Standard diffusion loss
    diffusion_loss = mdlm_loss(predictions, batch.clean_tokens)

    # RAG agreement loss: penalize predictions that contradict retrieved facts
    if context:
        rag_loss = compute_rag_agreement(predictions, context)
        total_loss = diffusion_loss + alpha * rag_loss
    else:
        total_loss = diffusion_loss

    total_loss.backward()
```

**What this achieves:**
- Model learns factual knowledge from RAG instead of memorizing in weights
- Smaller model can be factually accurate (RETRO: GPT-3 quality with 25× fewer params)
- Knowledge base updates = instant model improvement (no retraining)
- Training data efficiency: RAG provides "free" supervision signal

## Autoresearch Implementation Plan

```python
# autoresearch.py — Karpathy-style architecture search
import subprocess
import json

AGENT_PROMPT = """
You are optimizing a diffusion language model architecture.
Current val_bpb: {current_bpb}
Previous experiments: {history}

Modify ONE thing in train.py to improve val_bpb.
Options: layer type, d_model, n_layers, hybrid ratio, MoE config, etc.
Keep changes small and testable in 5 minutes.
"""

def run_experiment(train_py_path, max_time=300):
    """Run training for max_time seconds, return val_bpb."""
    result = subprocess.run(
        ["python", train_py_path, "--max-time", str(max_time)],
        capture_output=True, timeout=max_time + 60
    )
    # Parse val_bpb from output
    return parse_bpb(result.stdout)

def search_loop(n_experiments=700):
    history = []
    best_bpb = float('inf')

    for i in range(n_experiments):
        # LLM proposes modification
        modification = agent.propose(AGENT_PROMPT.format(
            current_bpb=best_bpb, history=history[-20:]
        ))

        # Apply modification to train.py
        apply_modification(modification)

        # Run experiment
        bpb = run_experiment("train.py")

        # Keep or discard
        if bpb < best_bpb:
            best_bpb = bpb
            save_best("train.py")
            history.append({"mod": modification, "bpb": bpb, "kept": True})
        else:
            revert("train.py")
            history.append({"mod": modification, "bpb": bpb, "kept": False})

        print(f"Exp {i}: bpb={bpb:.4f} {'✅' if bpb < best_bpb else '❌'}")
```

## Implementation Details

### Layer Type: Mamba2 → Gated DeltaNet

```python
# Current (mamba_ssm)
from mamba_ssm import Mamba2
layer = Mamba2(d_model=2560, d_state=128, d_conv=4, expand=2, headdim=64)

# Replacement (flash-linear-attention) — same interface
from fla.layers import GatedDeltaNet
layer = GatedDeltaNet(d_model=2560, d_state=128, d_conv=4, expand=2, head_dim=64)
```

**Both**: `(B, L, D) → (B, L, D)`. Internal difference:
- Mamba2: scalar gating, diagonal SSM state transition
- GDN: data-dependent forget gate + delta rule (gradient descent on associative memory per token)

**Migration path:**
1. `pip install flash-linear-attention` (Triton CUDA kernels included)
2. Replace `Mamba2` → `GatedDeltaNet` in `bidi_mamba2.py`
3. Transfer weights: embedding, norms, projections match directly
4. SSM-specific weights (A, B, C, D, dt) → random init (delta rule params are structurally different)
5. Warm-start from 3B checkpoint: freeze embedding+norms, train new SSM layers
6. ~2B tokens to adapt (same as our 3B pre-training budget)

**Pretrained GDN weights:** None standalone. Qwen3-Next-80B uses GDN but different dimensions.
Must warm-start from our existing weights + random-init the SSM-specific params.

**Mamba-3 status:** Paper March 2026, **no pretrained weights released**. Skip until
`state-spaces/mamba3-*` appears on HF. Could adapt Mamba-2 weights (similar structure,
add complex-valued components initialized to identity) but risky without reference impl.

### Hybrid 7:1 (SSM + Attention)

```python
# Current: 48 layers, all SSM
layers = [Mamba2Block() for _ in range(48)]

# Hybrid 7:1: every 8th layer is full bidirectional attention
layers = []
for i in range(48):
    if i % 8 == 7:  # layers 7, 15, 23, 31, 39, 47
        layers.append(BidirectionalAttentionBlock(d_model=2560, n_heads=40))
    else:
        layers.append(Mamba2Block(d_model=2560))
# Result: 42 SSM + 6 attention = 87.5% SSM, 12.5% attention
```

**What 6 attention layers add:**
- In-context learning (few-shot prompting)
- Format following (JSON, markdown, structured output)
- Long-range exact copying (SSMs approximate this)
- Better instruction following

**Cost:** ~15% more FLOPs (O(n²) in 6 layers, but overall still ~O(n)).
At seq_len=1024, attention cost is small. At 4K+, attention layers dominate.

**BiDi advantage:** Attention layers are naturally bidirectional — no causal mask
needed for diffusion. This is simpler than autoregressive hybrid models.

**Validated by:** Jamba (AI21, "no substantial difference" 1:3 vs 1:7),
Zamba2 (just 2 shared attention blocks + LoRA projectors per layer),
Nemotron-H (57 Mamba2 + 7 attention).

### MoE: 64 Fine-Grained Experts (DeepSeek-V3 Style)

```python
class MoESSMBlock(nn.Module):
    """SSM + MoE-FFN. DeepSeek-V3 routing: auxiliary-loss-free, fine-grained."""

    def __init__(self, d_model=2560, n_experts=64, top_k=4):
        super().__init__()
        self.ssm = Mamba2(d_model=d_model, d_state=128, expand=2, headdim=64)
        self.norm_ssm = RMSNorm(d_model)
        self.norm_moe = RMSNorm(d_model)

        # Router (auxiliary-loss-free: dynamic bias, not gradient-based)
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.router_bias = nn.Parameter(torch.zeros(n_experts))  # dynamic balance

        # Shared expert (always active, captures common knowledge)
        self.shared_expert = FFN(d_model, d_model * 2)

        # Fine-grained experts (each d_model/4 — 64 small > 8 large)
        expert_dim = d_model // 4
        self.experts = nn.ModuleList([FFN(d_model, expert_dim) for _ in range(n_experts)])
        self.top_k = top_k

    def forward(self, x):
        # SSM scan (causal or bidi)
        h = self.ssm(self.norm_ssm(x)) + x

        # MoE FFN
        h_norm = self.norm_moe(h)
        logits = self.router(h_norm) + self.router_bias  # [B, L, n_experts]
        topk_vals, topk_idx = logits.topk(self.top_k, dim=-1)
        topk_weights = torch.softmax(topk_vals, dim=-1)

        # Dispatch (simplified — production uses grouped GEMM)
        expert_out = torch.zeros_like(h_norm)
        for i in range(self.top_k):
            for e in range(len(self.experts)):
                mask = (topk_idx[:, :, i] == e)
                if mask.any():
                    expert_out[mask] += topk_weights[:, :, i:i+1][mask] * self.experts[e](h_norm[mask])

        shared = self.shared_expert(h_norm)
        return shared + expert_out + h
```

**8 vs 64 experts trade-off:**

| Config | Expert size | Total params | Active params | Routing |
|--------|-----------|-------------|---------------|---------|
| 8 large, top-2 | d_model | 8× base | 2× base | Simple |
| **64 small, top-4** | d_model/4 | 16× base | **4× base** | Fine-grained |

64 fine-grained experts with top-4 is the DeepSeek-V3 approach:
- More flexible combinations (C(64,4) = 635K possible expert combos)
- Better load balancing (each expert sees ~6% of tokens)
- Shared expert captures common patterns (always active)
- For diffusion: expert-choice routing works especially well because
  full sequence is visible at each denoising step

### RAG Integration: RETRO-Style Cross-Attention

```python
class RETROLayer(nn.Module):
    """SSM layer + cross-attention over retrieved context."""

    def __init__(self, d_model=2560, n_heads=16):
        super().__init__()
        self.ssm = Mamba2(d_model=d_model, d_state=128, expand=2, headdim=64)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm_ssm = RMSNorm(d_model)
        self.norm_cross = RMSNorm(d_model)

    def forward(self, x, retrieved_context=None):
        # SSM scan
        h = self.ssm(self.norm_ssm(x)) + x

        # Cross-attention over retrieved docs (skip if no RAG)
        if retrieved_context is not None:
            # retrieved_context: [B, K*chunk_len, D] from K retrieved docs
            h_cross = self.cross_attn(
                query=self.norm_cross(h),
                key=retrieved_context,
                value=retrieved_context
            )[0]
            h = h_cross + h

        return h

# Model architecture: cross-attention every 4th layer
layers = []
for i in range(48):
    if i % 4 == 3:  # layers 3, 7, 11, 15, ...
        layers.append(RETROLayer(d_model=2560))   # SSM + cross-attn
    else:
        layers.append(SSMOnlyLayer(d_model=2560))  # SSM only
# Result: 36 SSM-only + 12 RETRO layers
```

**Key properties:**
- **With RAG at inference:** cross-attention grounds response in retrieved facts
- **Without RAG at inference:** cross-attention skipped (context=None), pure SSM
- InstructRetro proved: model trained with RAG works well WITHOUT RAG at inference
  (retrieval improves internal representations even when removed)
- ~10-30% more compute per forward pass (only in 12/48 layers)
- Frozen retriever (bge-small): no gradient through retrieval, simple training

**For diffusion specifically:** At early denoising steps (high noise), the noisy
sequence provides weak self-context. RAG provides STRONG external context that
guides denoising toward factually correct outputs. This is a unique advantage
over autoregressive models where RAG just prepends context.

### Combined Architecture Vision

The ultimate model combines all four innovations:

```
Layer 0-6:   GatedDeltaNet (SSM)
Layer 7:     Bidirectional Attention
Layer 8-10:  GatedDeltaNet (SSM) + MoE-FFN
Layer 11:    RETRO (SSM + Cross-Attention over RAG)
Layer 12-14: GatedDeltaNet (SSM)
Layer 15:    Bidirectional Attention
Layer 16-18: GatedDeltaNet (SSM) + MoE-FFN
Layer 19:    RETRO (SSM + Cross-Attention over RAG)
... repeat ...
```

Pattern per 8 layers: 3× pure SSM → 1× attention → 2× SSM+MoE → 1× RETRO → 1× SSM
= GDN backbone + 7:1 attention + MoE on half the layers + RETRO every 4th

**Build incrementally:** Start with GDN swap (step 1), add attention (step 2),
add RETRO (step 3), add MoE (step 4). Each step validated independently.

## Context Length Analysis

### Compute Cost Scaling

| Architecture | Cost Formula | 4K | 16K | 64K | 1M |
|-------------|-------------|-----|------|------|-----|
| Transformer | O(n²) | 1× | 16× | 256× | 62,500× |
| **Mamba2 / GDN** | O(n) | 1× | 4× | 16× | 256× |
| **Hybrid 7:1** | O(n) + 6×O(n²) | 1× | ~5× | ~25× | attention dominates |
| **RETRO** | O(n) + O(n×k) | 1× | 4× | 16× | 256× (k fixed) |

### Quality at Long Context

| Architecture | 4K | 64K | 1M | Why |
|-------------|-----|------|-----|-----|
| Transformer | Excellent | Good (RoPE) | Degrades | KV cache grows, attention dilutes |
| **Mamba2** | Good | Good | Good | O(1) state, but compresses old info |
| **Gated DeltaNet** | **Better** | **Better** | **Better** | Delta rule = precise targeted memory updates + forgetting |
| **Hybrid 7:1** | **Best** | Good | Limited | Attention handles boundaries, SSM handles streaming |
| **RETRO** | Best for facts | **Best** | **Infinite** | Knowledge base IS the context (external, not in memory) |

### Memory Per User at Inference

| Architecture | State Size | 1K users | Notes |
|-------------|-----------|----------|-------|
| Transformer | O(n) KV cache: ~200MB/user at 64K | **200GB** | Grows with context |
| **Mamba2 / GDN** | O(1) SSM state: ~2MB/user | **2GB** | Fixed, independent of context |
| **Hybrid 7:1** | O(1) SSM + O(n) for 6 attn layers | ~15MB/user | Attention layers need KV cache |
| **RETRO** | O(1) SSM + O(k) retrieved: ~3MB/user | **3GB** | k=5 docs, fixed |

**100× less memory per user** with SSM vs Transformer. This is the key to cost-effective
serving — fit 100× more concurrent users per GPU.

### Why RETRO Gives Effectively Infinite Context

The model doesn't need 1M token context window. It needs the right 5 passages:

```
User: "What ingredients interact with retinol?"

Without long context (pure SSM, 4K window):
  → Model must have memorized this during training
  → If not seen in training data → hallucination

With 1M context transformer:
  → Feed entire PubMed paper into context
  → $0.01 per query (1M tokens × $10/M)
  → Slow (1M attention = seconds)

With RETRO (our approach):
  → Retrieve 5 PubMed passages in 7ms (GPU FAISS)
  → Cross-attention over ~2K tokens of context
  → $0.0001 per query (2K tokens, SSM-speed)
  → Accurate (relevant passages, not entire corpus)
  → Knowledge base updated without retraining
```

**RETRO replaces context length with retrieval precision.**
A 3B model + RAG over 100M documents has more effective knowledge than
a 70B model with 1M context window — and it's 100× cheaper to serve.

### Sliding Window Attention for Hybrid Layers

For the 6 attention layers in the hybrid 7:1 architecture, use **sliding window
attention** (SWA) instead of full attention at long context:

| Attention Type | Cost at 64K | Quality | Use Case |
|---------------|-------------|---------|----------|
| Full attention | O(n²) = 4B ops | Best | Short context (<4K) |
| **Sliding window (4K)** | O(n×w) = 256M ops | Very good | Long context, local patterns |
| Sparse (BigBird-style) | O(n×√n) = 16M ops | Good | Very long context |

With SWA at window=4K, the 6 attention layers cost the same at 64K as at 4K.
The SSM layers handle long-range dependencies, attention handles local patterns.

### Context Length Recommendation

For our skincare LLM:
- **Training:** seq_len=4096 (sufficient for most medical abstracts)
- **Inference:** SSM handles streaming context (no limit), attention SWA=4096
- **Knowledge:** RETRO over PubMed/products (effectively infinite)
- **No need for 64K+ context** — RAG is more efficient and accurate

## Nemotron-3-Nano: Reference Mamba2 Hybrid Architecture (NVIDIA)
<!-- CHANGED: 2026-03-23 — Nemotron-3-Nano runs locally via Ollama, architecture analyzed -->

Nemotron-3-Nano is NVIDIA's production Mamba2 hybrid — **same SSM architecture we use**.
Running locally via Ollama for distillation (free, ~5s/query on 3090).

### Architecture (from config.json)

```
hybrid_override_pattern: "M-M-M-MM-M-M*-M-M*-M-M-M*-M-M-MM*-MMM-M-M-"
  M = Mamba2 layer
  * = Attention layer
  - = separator
```

| Component | Nemotron 4B | Nemotron 30B | Our 3B | Opportunity |
|-----------|------------|-------------|--------|-------------|
| Architecture | NemotronH (Mamba2 + Attn + MoE) | Same | Pure Mamba2 | Add attention + MoE |
| Layers | 42 | 52 | 64 | |
| d_model | 3136 | 2688 | 2560 | Close enough to transfer |
| **SSM d_state** | **128** | **128** | **64** | **Double ours — try 128** |
| SSM conv_kernel | 4 | 4 | 4 | Same |
| SSM n_groups | 8 | 8 | 10 | Similar |
| **Attention heads** | 40 (8 KV) | 32 | None | **Add ~6 attention layers** |
| **MoE experts** | None | **128, top-6** | None | **Add MoE (30B only)** |
| Shared expert | None | 1 | None | Always-on expert |
| **Hybrid ratio** | **~6:1 (M:Attn)** | Similar | N/A | **Validated by NVIDIA** |
| Context | 256K | 1M | 4K | Mamba2 enables long context |
| Vocab | 131072 | 131072 | 50288 | |

### What We Can Take From Nemotron

1. **Hybrid ratio 6:1 is validated** — NVIDIA chose ~7 attention layers per 42 Mamba2.
   Confirms our planned 7:1 (6 attention in 48 SSM). Not 1:1, not 3:1.

2. **d_state=128 is standard** — both 4B and 30B use 128, we use 64. Doubling state
   gives better memory retention. Low cost: +64 params per head per layer.

3. **MoE with 128 experts, top-6** — aggressive routing, fine-grained. With 1 shared
   expert always active. This is the 30B model getting 3.3× throughput vs Qwen.

4. **d_model ~2688-3136** — very close to our 2560. Weight transfer from Nemotron
   Mamba2 layers to our BiDi model is feasible with dimension padding/projection.

5. **chunk_size=256** — Mamba2 SSD scan uses 256-token chunks. We should match this.

### Architecturally-Matched Distillation

Distilling from Nemotron into our model is uniquely effective because:
- Same Mamba2 SSM layers → internal representations are similar
- Same conv1d + SSD scan computation → features map naturally
- Teacher and student "think" the same way, just at different scales
- Cross-architecture distillation (e.g., Transformer → SSM) loses structure

**This is why Nemotron is our #1 distillation teacher** — not just for output quality,
but for architectural compatibility.

## Architecture v2: Nemotron-Style Hybrid (Post-Distillation)
<!-- CHANGED: 2026-03-23 — concrete plan based on Nemotron 30B config -->

After distillation makes current models usable, evolve architecture to match
NVIDIA's validated Nemotron pattern. This is the **biggest quality + speed jump**.

### Target Architecture

```
Pattern per 6 layers: M-E-M-E-M*-E
  M  = Mamba2 (d_state=128, our BiDi forward+backward scan)
  E  = MoE-FFN (128 experts, top-6, 1 shared expert)
  M* = Mamba2 + Bidirectional Attention (GQA, 32Q/2KV)
```

For 48 layers: 24× Mamba2 + 18× MoE + 6× Attention = same pattern as Nemotron 30B.

### Migration Plan

```mermaid
gantt
    title Architecture v2 Roadmap
    dateFormat YYYY-MM-DD
    axisFormat %b %d

    section Current (v1)
    8B base training finishes             :v1, 2026-03-28, 1d
    Distillation fine-tune (1.3B → 8B)    :v1b, after v1, 3d

    section Architecture v2
    Step 1: d_state 64→128 (1.3B proxy)   :a1, 2026-04-01, 2d
    Step 2: Add 6 attention layers         :a2, after a1, 3d
    Step 3: Add MoE-128 to FFN             :a3, after a2, 5d
    Step 4: Full v2 at 3B scale            :a4, after a3, 5d
    Step 5: v2 at 8B scale                 :a5, after a4, 7d
```

### Step 1: Double d_state (64→128)

Cheapest change, biggest impact on memory retention.
- Change `d_state=64` → `d_state=128` in model config
- Adds ~0.1% params, zero speed impact
- Reuse existing Mamba2 weights, zero-init new state dimensions
- Train 1.3B proxy, 500M tokens, measure quality improvement
- **Cost: $0 (local 3090, 4h)**

### Step 2: Add 6 Attention Layers (GQA)

Follow Nemotron pattern: attention every 6th layer.
- Add `nn.MultiheadAttention` (GQA: 32 Q, 2 KV heads) at layers 5,11,17,23,29,35
- BiDi attention (no causal mask) — natural for diffusion
- Init from scratch, freeze SSM layers, train attention only
- 1.3B proxy, 1B tokens
- **Cost: ~$2 (vast.ai 5090 spot, 8h)**

### Step 3: Add MoE-128

Interleave MoE-FFN after every Mamba2 layer (Nemotron pattern).
- 128 small experts (d_model/4 each), top-6 routing, 1 shared expert
- DeepSeek-V3 auxiliary-loss-free routing
- Total params 4× but active params only 6/128 + shared = ~10% overhead
- 1.3B proxy → 3B-equivalent with MoE (3B active, ~30B total)
- **Cost: ~$10 (vast.ai 5090, 2 days)**

### Step 4: Full v2 at 3B Scale

Combine all three changes at 3B:
- d_state=128 + 6 attention + MoE-128
- Warm-start from Nemotron 30B Mamba2 layers (d=2688 → pad/project to 2560)
- Train 2B tokens with instruction + distillation data
- **Cost: ~$50 (B200, 2 days)**

### Step 5: v2 at 8B Scale

Scale up winning v2 architecture:
- Transfer µP hyperparameters from 3B
- Warm-start from our 8B base + Nemotron 30B attention/MoE layers
- Train 5B tokens
- **Cost: ~$500 (B200, 6 days)**

### Expected Results

| Model | Architecture | Quality (vs current) | Speed (vs current) | Params |
|-------|-------------|---------------------|--------------------| -------|
| Current 3B | Pure Mamba2 | Baseline | Baseline | 5.4B |
| v2 3B | Mamba2 + Attn + MoE | **+30-50% quality** | -15% per step, -50% total steps | 5.4B active / ~30B total |
| v2 8B | Mamba2 + Attn + MoE | **+50-70% quality** | -15% per step, -50% total steps | 14.5B active / ~80B total |

The MoE models have more total params but same active params — so inference
speed is similar while quality is dramatically better.

### Weight Transfer from Nemotron 30B

Nemotron Mamba2 weights use **identical key names** to our mamba_ssm format.
Direct transfer is possible with minor dimension adjustment (2688→2560).

**Source:** `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` (13 safetensors shards, 68GB)

**Key mapping:**

| Nemotron Key | Our Key | Shape (Nemotron) | Shape (Ours) | Transfer |
|-------------|---------|-----------------|-------------|----------|
| `backbone.layers.{N}.mixer.A_log` | Same | [64] | [64/80] | Direct (head count) |
| `backbone.layers.{N}.mixer.D` | Same | [64] | [64/80] | Direct |
| `backbone.layers.{N}.mixer.dt_bias` | Same | [64] | [64/80] | Direct |
| `backbone.layers.{N}.mixer.conv1d.weight` | Same | [d_inner, 1, 4] | Same structure | Truncate d_inner |
| `backbone.layers.{N}.mixer.in_proj.weight` | Same | [d_in_proj, 2688] | [d_in_proj, 2560] | Truncate cols |
| `backbone.layers.{N}.mixer.out_proj.weight` | Same | [2688, d_inner] | [2560, d_inner] | Truncate rows |
| `backbone.layers.{N}.mixer.norm.weight` | Same | [d_inner] | Same | Truncate |
| `backbone.layers.{N}.norm.weight` | Same | [2688] | [2560] | Truncate |

**Attention layers** (6 layers at positions 5, 12, 19, 26, 33, 42):
```
q_proj.weight: [num_heads × head_dim, d_model] = [4096, 2688]
k_proj.weight: [num_kv_heads × head_dim, d_model] = [256, 2688]
v_proj.weight: [num_kv_heads × head_dim, d_model] = [256, 2688]
o_proj.weight: [d_model, num_heads × head_dim] = [2688, 4096]
```
GQA with 32 Q heads, 2 KV heads. Transfer with dimension projection.

**MoE layers** (128 experts each, ~23 layers):
```
experts.{0-127}.up_proj.weight:   [1856, 2688]
experts.{0-127}.down_proj.weight: [2688, 1856]
shared_experts.up_proj.weight:    [3712, 2688]
shared_experts.down_proj.weight:  [2688, 3712]
gate.weight:                      [128, 2688]
```

**Extraction script (selective download — not full 68GB):**

```python
from huggingface_hub import hf_hub_download
from safetensors import safe_open
import torch, json

# 1. Download index to find which shard has which layers
index_path = hf_hub_download(
    'nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16',
    'model.safetensors.index.json'
)
with open(index_path) as f:
    index = json.load(f)

# 2. Find which shards contain Mamba2 layers (not MoE/attention)
mamba_layers = [0, 2, 4, 6, 8, 10, 14, 16, 18, 20, 22, 24,
                28, 30, 32, 34, 36, 38, 44, 46, 48, 50]
needed_shards = set()
for layer in mamba_layers:
    key = f'backbone.layers.{layer}.mixer.in_proj.weight'
    if key in index['weight_map']:
        needed_shards.add(index['weight_map'][key])

# 3. Download only needed shards (~10-15GB instead of 68GB)
for shard in needed_shards:
    hf_hub_download('nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16', shard)

# 4. Extract and resize Mamba2 weights
def transfer_mamba_layer(src_layer, src_d=2688, dst_d=2560):
    """Transfer Nemotron Mamba2 weights to our model dimensions."""
    transferred = {}
    for key, tensor in src_layer.items():
        if tensor.shape[-1] == src_d:
            # Truncate last dim from 2688 → 2560
            transferred[key] = tensor[..., :dst_d].clone()
        elif tensor.shape[0] == src_d:
            # Truncate first dim
            transferred[key] = tensor[:dst_d, ...].clone()
        else:
            # SSM params (A_log, D, dt_bias) — transfer directly
            transferred[key] = tensor.clone()
    return transferred
```

**Optimized download process (proven on B200, 82GB disk):**

```
For 240GB models on machines with <100GB disk:
1. wget model.safetensors.index.json (tells shard→tensor mapping)
2. Identify which shards contain needed tensors (e.g. Mamba2 only)
3. For each shard (5GB each):
   wget -O /tmp/shard.safetensors  ← download (~10s at 400MB/s)
   safe_open → extract needed tensors to RAM
   os.remove(shard)                ← delete immediately
4. Save all extracted tensors → upload to HF
Peak disk: ~20GB (1 shard + extracted weights). NOT 240GB.

NEVER use hf_hub_download for 50GB+ models — it caches to
~/.cache/huggingface doubling disk usage. wget has zero cache.
```

**What NOT to transfer:**
- Embedding (vocab 131072 vs 50288 — incompatible)
- MoE expert weights (different architecture, init from scratch)
- LM head (tied to embedding)

**What to transfer:**
- All 22 Mamba2 layer weights (in_proj, out_proj, conv1d, A_log, D, dt_bias, norm)
- 6 Attention layer weights (q/k/v/o_proj with dimension adjustment)
- Final norm weight

**Expected benefit:** Nemotron was trained on trillions of tokens. Our warm-start
from state-spaces/mamba2-2.7b used ~300B tokens of pre-training. Nemotron's Mamba2
layers may encode better representations. Especially the SSM dynamics (A_log, D, dt_bias)
which capture temporal patterns — these should transfer well.

### Why After Distillation, Not Now

1. Distillation ($2, 5 days) gives immediate usable quality
2. Architecture v2 ($50-500, 2-4 weeks) gives best possible quality
3. Distilled v1 validates the benchmark pipeline before investing in v2
4. v1 serves users while v2 trains in background
5. v2 can distill from v1's user feedback + teacher models

## Attention Layers in Diffusion — Investigation Plan

### Why Attention Matters for MDLM

Nemotron uses 6-8 attention layers for a reason. Pure Mamba2 (our 4B, 17 layers)
produces "Original Original..." repetition — may lack the global token mixing
that attention provides.

### Attention in Diffusion vs Autoregressive

| Property | Autoregressive | Diffusion (MDLM) |
|----------|---------------|-------------------|
| Mask | Causal (triangular) | **None (full bidirectional)** |
| KV cache at inference | Yes (grows with seq) | **No (full sequence every step)** |
| Memory per user | O(n) KV cache | **O(1) — no cache, recompute** |
| Implementation | Complex (causal mask) | **Simple (standard MHA)** |
| BiDi | Needs separate fwd/bwd | **Naturally bidirectional** |

**Key insight: attention in diffusion does NOT need KV cache.**
Every denoising step processes the full sequence from scratch.
No state to carry between steps. Memory cost = O(n²) compute per step,
but O(1) state per user (same as SSM).

### Memory Impact

For 6 attention layers at seq=512:

| Component | Per-step compute | Per-user state |
|-----------|-----------------|----------------|
| SSM (39 layers) | O(n) | O(1) fixed |
| Attention (6 layers) | O(n²) = 512² × 6 = 1.6M ops | **O(1) — no KV cache!** |
| Total | ~5% more than pure SSM | **Same as pure SSM** |

**No KV cache means attention is FREE in terms of per-user memory.**
The only cost is compute: O(n²) per attention layer per denoising step.
At seq=512, this is negligible. At seq=4K+, it becomes significant.

### Investigation Steps (tomorrow)

1. Extract attention weights from Nemotron 120B: `impl/training/extract_nemotron_attention.py`
2. Add attention blocks to BiDi model at Nemotron's layer positions
3. Compare: 39 Mamba2-only vs 39 Mamba2 + 6 attention (same base weights)
4. Measure: quality improvement, speed impact, memory impact
5. If attention helps → use for all specialized models

### How Attention Layers Are Trained in Our Hybrid Model

```
Hybrid BiDi Model — what's frozen vs trained:

FROZEN (from Nemotron, trillion-token pre-trained):
  ├── Forward Mamba2 SSM layers (39 layers)  ← already good at language
  ├── Attention layers (6-9 layers)          ← already good at token mixing
  └── Their norms and projections

TRAINED (new, learn BiDi + diffusion):
  ├── Backward Mamba2 SSM layers (39 layers) ← learn reverse context
  ├── BiDi fusion gates                      ← learn fwd/bwd balance
  └── Embedding + LM head                   ← adapt to our vocab

Training process:
  1. Load Nemotron weights → freeze forward SSM + attention
  2. Initialize backward SSM from forward (better than random)
  3. MDLM training: mask tokens → predict through hybrid model
     - Mamba2 layers: forward scan + backward scan + gate fusion
     - Attention layers: full bidirectional (no mask, sees everything)
     - Loss: cross-entropy on masked positions only
  4. Only backward SSM + gates + embeddings get gradient updates
  5. Attention layers provide global context "for free" (no training cost)
```

**Why not train attention too?**
- Nemotron's attention already learned token relationships from trillions of tokens
- Fine-tuning would need much more data to match that quality
- Frozen attention = zero extra training cost, immediate quality boost
- Can unfreeze later if needed (Phase 2 optimization)


### AR-to-Diffusion Conversion — Consolidated Plan
<!-- CHANGED: 2026-05-03 — consolidated research synthesis + seeding phase -->
<!-- CHANGED: 2026-05-03 — Optuna exp062 confirmed: no HP tuning fixes architectural MASK poisoning -->

**Core principle: we are NOT learning new knowledge. We already have a pretrained AR
Mamba2 that understands language. We are teaching it ONE new skill: handling MASK tokens
without self-destructing. Fast-dLLM v2 proved ~1B tokens suffices for this transfer.**

#### Root Cause (Empirically Confirmed, 2026)

MASK token corrupts Mamba's recurrent state. Proven by:
- **HiSPA** (Ghent/imec, arXiv:2601.01972): adversarial triggers on Mamba-1, Mamba-2, Jamba, Nemotron-3-Nano. Single OOD token = irreversible state overwrite. Hybrids at 8% attention don't rescue it.
- **MaBERT** (Hanyang, arXiv:2603.03001): padding-induced state contamination in SSMs. PSM fix validated on all 8 GLUE tasks.
- **Our Optuna exp062** (9 trials): all generation methods fail (QA 1.0/8). Interpolation shows misleading 99.5% training accuracy but generates garbage — measures noise robustness, not denoising.
- **Our diagnostic**: pretrained Mamba2 AR works perfectly (top-1 correct), ALL diffusion sampling produces garbage.

SSM math: `h_t = A_t * h_{t-1} + B_t * x_t`. MASK embedding (never seen in pretraining)
= aberrant delta/B/C = state overwritten irreversibly = all subsequent positions poisoned.

#### Phase 0: Seeding (Weight Transfer, NOT Training)

Before any diffusion training, seed the model with existing AR knowledge:

```
1. Load pretrained Mamba2 (forward path) — already knows language
2. Copy ALL forward weights to backward path (already implemented in BiDiMamba2)
   - mixer_bwd = deepcopy(mixer_fwd)
   - This gives backward scan the same language understanding
3. Initialize PSM mechanism:
   - mask_positions parameter on every SSM layer
   - Pre-SSM: zero masked positions before scan
   - Post-block: re-zero masked positions after FFN+residual
4. Initialize MASK embedding:
   - Mean of all token embeddings (not random — reduces OOD shock to B_t/delta_t)
   - MaBERT + MDLM both recommend this
5. Init gates at 0.5 (tanh(0.5)=0.46, bidirectional from step 1)
6. ALL weights frozen except: backward path, gates, PSM params, mask embedding
```

**Why seeding works:** The pretrained forward path already has perfect language knowledge.
The backward path starts as a copy of that knowledge. We only need to teach the
backward path to provide context through PSM-safe masked positions. The model already
knows what words should go where — we're just adding the mechanism to fill in blanks.

**Data needed:** ~1B tokens (Fast-dLLM v2 proved this is sufficient for AR-to-diffusion).
Not 500B, not 50B. 1B tokens. Knowledge transfer, not knowledge acquisition.

#### Phase 1: PSM Adaptation (5% mask, ~500M tokens)

Teach the model to handle MASK tokens through PSM, starting with minimal corruption.

```
Trainable:
  - Backward SSM mixer (delta/B/C projections + conv1d)
  - PSM mask parameters
  - MASK token embedding (single row in embedding matrix)
  - BiDi fusion gates
  - AdaLN/sigma conditioning

Frozen:
  - Forward SSM (perfect AR knowledge, don't touch)
  - FFN/MLP (stores factual knowledge)
  - Attention layers (if hybrid)

Mask ratio: 5% (barely any MASK tokens, easy to learn)
Block size: 1 (autoregressive — no inter-block corruption)
Loss: MDLM with 1/(1-alpha_t) reweighting DISABLED (Stable-DiffCoder warmup)
Auxiliary AR loss: enabled (NBDiff — keep next-token prediction alive)
LR: 1e-4 for attention/gates, 1e-5 for mixers, 1e-6 for FFN (RND1 layer-specific LRs)
```

**Success metric:** Token accuracy at masked positions > 80%. QA eval > 2.0/8.

#### Phase 2: Block Diffusion Warmup (5% to 30% mask, block_size 1 to 32)

Progressive increase in block size and mask ratio (LLaDA 2.0 WSD schedule).

```
Block size schedule: 1 -> 4 -> 8 -> 16 -> 32
Mask ratio schedule: 5% -> 10% -> 20% -> 30%
Each transition: ~100M tokens

At block_size=32 with PSM:
  - MASK corruption bounded to 32-token blocks
  - SSM scan between blocks is causal (clean)
  - Bidirectional attention within blocks only

Unfreeze: Mamba mixers at 0.1x attention LR
Still frozen: Forward SSM, FFN/MLP

Loss: Full MDLM with reweighting re-enabled
AR auxiliary loss: still enabled (NBDiff)
```

**Success metric:** QA eval > 4.0/8. Block perplexity stable across block sizes 16-32.

#### Phase 3: Full MDLM (up to 85% mask, block_size 32-256)

Full diffusion capability. Most training happens here.

```
Block size: 32 (stable phase), optionally 64-256 if PSM is rock-solid
Mask ratio: up to 85% (full MDLM bandwidth alpha_t in [0.05, 0.95])
Data: remaining ~300M tokens

Gradual unfreeze:
  - After 100M tokens: FFN/MLP at 0.01x attention LR
  - After 200M tokens: forward SSM at 0.05x attention LR

AR auxiliary loss: taper off over last 100M tokens
Complementary masking: enable for data efficiency (Fast-dLLM v2)
```

**Success metric:** QA eval > 5.5/8. Generation coherent and factual.

#### PSM Implementation Detail (Pre+Post, MaBERT 3.3)

Single-stage (pre-only) is NOT sufficient. MaBERT ablation shows post-block re-zeroing
is critical because depthwise conv1d + residual + FFN re-introduce non-zero values at
masked positions even after SSM input was zeroed.

```python
# In each Mamba2 block forward:
def forward(self, x, mask_positions=None):
    h = self.norm(x)

    # PSM Stage 1: Pre-SSM — zero masked positions BEFORE scan
    if mask_positions is not None:
        h = h * (~mask_positions).unsqueeze(-1)  # zero at MASK/pad

    h = x + self.ssm(h)  # SSM ignores masked positions (zero input)

    # PSM Stage 2: Post-block — re-zero after FFN+residual
    h = h + self.ffn(self.norm2(h))
    if mask_positions is not None:
        h = h * (~mask_positions).unsqueeze(-1)  # re-zero contamination

    return h
```

**Mask embedding init:**
```python
# Mean of all token embeddings, scaled to median norm
mask_emb = model.embedding.weight[:-1].mean(dim=0)  # exclude last token
mask_emb = mask_emb / mask_emb.norm() * model.embedding.weight[:-1].norm(dim=1).median()
model.embedding.weight[MASK_TOKEN_ID] = mask_emb
```

#### Soft-Masking (Optional Belt-and-Suspenders)

Blend MASK embedding with confidence-weighted top-k predictions instead of hard MASK:
`sm = (1-lambda)*mask_emb + lambda * sum(pi_i * v_i)` where v_i are top-k token
embeddings from previous step. Input to B_t stays in-distribution.
Orthogonal to PSM — can stack both.

#### Layer-Specific Learning Rates (RND1-Adapted)

| Parameter Group | Relative LR | Rationale |
|----------------|-------------|-----------|
| Attention layers | 1.0x (base) | Need most adaptation (causal to bidirectional) |
| Mamba mixers (delta/B/C/conv) | 0.1-0.3x | Selectivity mechanism — overtrain = destroyed |
| Gates + PSM params | 1.0x | New params, train freely |
| MASK embedding | 1.0x | Single row, fast convergence |
| FFN/MLP | 0.01x | Stores factual knowledge, protect |
| Forward SSM | 0.0x (Phase 1-2), 0.05x (Phase 3) | Last to unfreeze |

#### Why This Plan Works (Evidence Chain)

1. **PSM prevents state corruption** — MaBERT ablations: PSM lifts CoLA 0.596 to 0.641, cosine drift flat vs monotonically growing without PSM
2. **Seeding transfers knowledge** — Backward path starts as copy of pretrained forward, not random init. No knowledge gap to bridge.
3. ~1B **tokens sufficient** — Fast-dLLM v2: AR-to-diffusion with only ~1B tokens (500x less than Dream-7B's 580B)
4. **Block diffusion bounds corruption** — BD3-LM: block_size=32 limits MASK damage to 32 positions, not 8192
5. **Layer-specific LRs protect knowledge** — RND1: near-zero LR on FFN preserves factual knowledge during conversion
6. **AR auxiliary loss anchors pretrained weights** — NBDiff: keeps next-token prediction alive during transition
7. **Mask-ratio warmup prevents early collapse** — Stable-DiffCoder: u_max from 0.05 to 0.95 with disabled reweighting = stable gradients

#### What Attention Adds to MDLM

- SSM processes tokens sequentially (even BiDi: forward + backward separate scans)
- Attention sees ALL tokens simultaneously — better at fill-in-the-blank (MDLM's task)
- When predicting masked token at position 50, attention directly looks at tokens 1-49 AND 51-128
- SSM must compress all context into fixed-size state — loses detail
- DiffuApriel validates: hybrid 1:5 attention:Mamba ratio = 2.6-2.8x throughput over pure Transformer
- Attention in diffusion: no KV cache needed (full sequence each step), O(1) state per user

#### Sliding Window Attention for Long Context

For seq > 4K, use sliding window (SWA = 4096) on attention layers:
- Attention compute bounded: O(n x window) instead of O(n^2)
- SSM handles long-range dependencies
- Attention handles local patterns within window
- Same pattern as Nemotron production deployment

#### Fallback: TCS Distillation (Apple, arXiv:2504.16431)

If after ~1B tokens of seeded training the model still generates garbage, switch to
TCS distillation: use the original AR model as frozen teacher, distill top-K logits at
every position into diffusion student. Dense supervision (every position) vs sparse
(diffusion ELBO, masked positions only). No catastrophic forgetting. Last resort.



## Open Questions

1. **PSM leakage at high block sizes**: Does PSM hold at block_size=256+? Measure cosine-distance metric (MaBERT proxy) at increasing block sizes. If drift > 0.05, cap block size.
2. **PSM + Mamba2 kernel integration**: Current PSM implemented for Nemotron. Need to port to `bidi_mamba2.py` with Pre+Post masking on every layer.
3. **Soft-masking vs hard MASK**: Which gives better QA scores when stacked with PSM? Ablation needed.
4. **AR auxiliary loss weight**: NBDiff uses it but doesn't specify weight. Start with 0.1x MDLM loss, tune.
5. **Optimal block size for Mamba-heavy hybrid**: LLaDA 2.0 uses 4096 but is 92% attention. For 92% Mamba, 32-256 is the hypothesis. Needs empirical validation.
6. **WeDLM topological reordering for Mamba**: No public Mamba implementation exists. Could enable causal-only serving infrastructure with diffusion. Research item, not blocking.

## Change Log

| Date | Change | Triggered by |
|------|--------|-------------|
| 2026-03-22 | Initial architecture evolution plan — GDN, autoresearch, RAG training, MoE | Research survey of 2026 architecture landscape |
| 2026-03-24 | Added freeze strategy decision (3 options) pending 8B hybrid QA results | 8B+4B frozen models produce garbage, 1.3B fully-trained works |
| 2026-03-24 | ROOT CAUSE FOUND: MASK poisons Mamba SSM state. PSM fix implemented. | HiSPA/MaBERT research + 8 failed experiments. PSM verified on 4B. |
| 2026-05-03 | Consolidated AR-to-diffusion plan with seeding phase. Replaced Options A/B/C. | Optuna exp062 (9 trials, all fail). Research survey: HiSPA, MaBERT, LLaDA 2.0, NBDiff, Fast-dLLM v2, RND1, DiffuApriel, Stable-DiffCoder. |
