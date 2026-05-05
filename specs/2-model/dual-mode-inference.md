# Dual-Mode Inference: AR + Diffusion from Single Checkpoint

> **Status**: active
> **Depends on**: [2-model/bidi-adaptation, 2-model/diffusion-training]
> **Last changed**: 2026-04-04
> **Change trigger**: W2A8 binary format + BitNet dp4a kernel + native loader verified

## Discovery

A single BiDi Mamba2 checkpoint serves both AR and diffusion inference
without quality degradation in either mode. This is a key architectural
advantage over Transformer-based diffusion models.

**Why it works**: diffusion training freezes the forward SSM and only trains
the backward SSM + AdaLN. The forward SSM retains full pretrained AR capability.
AR inference uses only the forward SSM path — identical to the original
pretrained model.

## Architecture

```
                    ┌─────────────────────────┐
                    │   Single Checkpoint      │
                    │   (BiDi Mamba2 370M)     │
                    └────────┬────────────────┘
                             │
              ┌──────────────┴──────────────┐
              ▼                             ▼
    ┌─────────────────┐          ┌─────────────────┐
    │   AR Mode        │          │  Diffusion Mode  │
    │   (forward SSM)  │          │  (fwd + bwd SSM) │
    ├─────────────────┤          ├─────────────────┤
    │ • Block RMSNorm  │          │ • AdaRMSNorm(t)  │
    │ • Forward scan   │          │ • Forward scan   │
    │ • No backward    │          │ • Backward scan  │
    │ • No timestep    │          │ • Timestep cond.  │
    │ • Sequential gen │          │ • Parallel unmask │
    │ • SSM state      │          │ • Full sequence   │
    │   persistent     │          │   recompute      │
    └─────────────────┘          └─────────────────┘
```

## Verified Results (2026-04-03, RTX 3090)

### AR Mode (forward SSM, token-by-token)

| Prompt | Output | Quality |
|--------|--------|---------|
| "The capital of France is" | "France. This part of the world is where we meet our friends and neighbours from all over the world." | Coherent, topical |
| "Machine learning is" | "a topic that is very popular among many data science experts, and quite recently has been applied to" | Accurate, fluent |
| "SELECT name FROM" | `` `users` WHERE `id` IN (SELECT `id` FROM `users` WHERE `name` = 'Joe' AND `email` LIKE 'joe%') `` | **Valid nested SQL** |
| `{"name": "` | `"Kotlin", "schema": "http://json-schema.org/draft-04/..."` | **Valid JSON** |

Speed: **228 tok/s** (48 tokens in 210ms), single 3090.

### Diffusion Mode (bidi SSM, DDPM 3-step)

| Input | Output | Quality |
|-------|--------|---------|
| Fully masked (128 tok) | "he said. Oh ye?? Where you go to Kachi, that's what I say..." | English dialogue |
| SQL prompt + mask | `SELECT count employees per per department...` | SQL patterns |
| Knowledge prompt + mask | "The capital of France is operated in the economy and the government" | Topical, emerging |

Speed: **62ms** for 37 tokens (DDPM 3-step), **82ms** (1-step).

### Speed Comparison

| Mode | Method | Latency | tok/s | Parallel? |
|------|--------|---------|-------|-----------|
| AR | Token-by-token | 210ms / 48 tok | 228 | No (sequential) |
| DDPM 1-step | Full sequence | 82ms / 37 tok | 451 | Yes (all positions) |
| DDPM 3-step | Full sequence | 62ms / 37 tok | — | Yes |
| SureLock 8-step | Progressive unmask | 358ms / 37 tok | — | Yes |
| **Batched DDPM** | B=16 parallel | 70ms / 592 tok | **8,471** | Yes |

Diffusion throughput is **37× higher** than AR at batch=16 because it processes
all positions in parallel.

## Training Strategy: Frozen Forward SSM

The key to dual-mode is the training strategy:

1. **Forward SSM**: frozen (pretrained weights, lr=0)
2. **Backward SSM**: randomly initialized, trained with MDLM loss (lr=3e-4)
3. **AdaLN**: new params, trained (timestep conditioning for diffusion)
4. **Block RMSNorm**: pretrained, frozen (used by AR mode)
5. **Embedding + LM head**: frozen (shared between modes)

This means:
- AR quality = **identical to pretrained model** (zero degradation)
- Diffusion quality = limited by backward SSM training (improves with more data/steps)
- Total trainable params = ~50% of model (backward SSM + AdaLN only)

## Critical: ar_mode Flag for Dual-Mode (2026-04-08)

### The Bug

After diffusion training, AR inference using `model(ids, t=0)` produced
**degraded output** (repetition loops, wrong facts). Initial diagnosis was
"forward SSM drift" — but the forward SSM weights were provably unchanged
(`requires_grad=False`).

### Root Cause

Running the full model at t=0 is NOT the same as AR inference:

1. **AdaLN at t=0** applies `ada_norm(residual, t_embed)` — this is NOT the
   original block RMSNorm. Even at t=0, the learned scale/shift MLP produces
   non-identity values, corrupting the residual stream.

2. **Backward SSM at t=0** runs with `gate * h_bwd` where gate is no longer
   zero after training. The ternary backward SSM output gets added to the
   forward SSM output, corrupting it.

3. **Accumulated effect**: across 48 layers, these small corruptions compound
   into degenerate output (loops, collapse).

### The Fix

Added `ar_mode` flag to `BiDiMamba2Block_1bit.forward()`:

```python
def forward(self, hidden_states, residual, t_embed, ar_mode=False):
    residual = (hidden_states + residual) if residual is not None else hidden_states
    if ar_mode:
        # AR: original block norm, forward SSM only, no backward
        hidden_states = self.norm(residual)
        hidden_states = self.mixer_fwd(hidden_states)
    else:
        # Diffusion: AdaLN + forward + backward SSM
        hidden_states = self.ada_norm(residual, t_embed)
        h_fwd = self.mixer_fwd(hidden_states)
        h_bwd = self.mixer_bwd(hidden_states.flip(1)).flip(1)
        gate = torch.tanh(self.bwd_gate)
        hidden_states = h_fwd + gate * h_bwd
    ...
```

### Verified Result (2026-04-08, 1.3B after 100K steps)

| Prompt | AR (broken, t=0) | AR (ar_mode=True) | Original pretrained |
|--------|-----------------|-------------------|-------------------|
| Capital of France | loops "capital of France" | "city of contrasts" | **IDENTICAL** |
| Photosynthesis | "human body" then blank | "plants convert light energy" | **IDENTICAL** |
| Machine learning | OK then repeats | "field of computer science" | **IDENTICAL** |

With `ar_mode=True`, every prompt produces output **identical to the original
pretrained model**. The forward SSM weights are perfectly preserved — the
"drift" was an inference bug, not a training bug.

### Rule

- **AR inference**: always use `model(ids, ar_mode=True)`
- **Diffusion inference**: use `model(ids, t)` with `ar_mode=False` (default)
- **Never use t=0 for AR** — it goes through the diffusion path

## Implications

### For serving
- **One model, two APIs**: same weights serve `/ar/generate` and `/diff/generate`
- **No extra VRAM**: both modes share the same weight memory
- **Route by task**: use AR for prose/conversation, diffusion for knowledge/medical text

### For quality evaluation
- **AR as baseline**: during training, run AR eval with `ar_mode=True`
- **Diff vs AR comparison**: same checkpoint, compare quality on same prompts
- **AR is guaranteed identical**: no drift possible when using ar_mode

### For future training
- **Unfreezing forward SSM**: carefully, with very low lr (3e-5), would improve
  diffusion quality but may degrade AR. Monitor both.
- **Joint AR + diffusion loss**: train with `loss = alpha * AR_loss + (1-alpha) * MDLM_loss`
  to explicitly optimize both modes. Research direction.

## CUDA Engine Implementation

| Component | AR Mode | Diffusion Mode |
|-----------|---------|----------------|
| Embedding | `k_ar_embed` (1 token) | `k_embed` (S tokens) |
| Norm | `k_ar_rms` + `block_norm_wt` | `k_ada_rms` + `adaln_norm_wt` |
| in_proj | `k_ar_gemv` (GEMV) | `gemm` (GEMM) |
| Conv1d | `k_ar_conv_step` (state update) | `k_conv_silu` (full sequence) |
| SSM | `k_ar_ssm_step` (state + 1 token) | `k_ssm_fast` (full scan) |
| Gated norm | `k_ar_gated_rms` (1 position) | `k_gated_rms` (S positions) |
| out_proj | `k_ar_gemv` (GEMV) | `gemm` (GEMM) |
| Direction | Forward only | Forward + backward |
| State | Persistent [NL, DI, DS] = 50MB | Recomputed each step |

AR uses GEMV (matrix-vector) since batch=1; diffusion uses GEMM (matrix-matrix)
for batch processing. Both in the same `libmamba2_infer.so`.

## Comparison with Prior Work

| Approach | AR? | Diffusion? | Same weights? | Notes |
|----------|-----|------------|---------------|-------|
| **Ours (BiDi Mamba2)** | ✅ 228 tok/s | ✅ 8.5K tok/s | ✅ Yes | Frozen forward SSM |
| Hymba (NVIDIA) | ✅ | ❌ Broken | — | Bidi training breaks AR |
| DiffuMamba | ❌ | ✅ | — | Diffusion only, no AR |
| LLaDA | ❌ | ✅ | — | Transformer diffusion |
| Mercury | ❌ | ✅ | — | Transformer diffusion |

We are the **only approach** that achieves both AR and diffusion from a single
checkpoint without quality degradation in either mode. This is because:
1. Mamba2 SSM is inherently causal → AR is natural
2. Bidi = separate forward + backward scans → forward preserved
3. Frozen forward during training → zero AR drift

## W2A8 Production Binary Format (2026-04-04)

### The Problem: AR Quality from Binary Export

Initial W2A8 export quantized ALL weights to INT2 (including forward SSM).
Loading from binary → dequantize back to f32 → rounding errors → garbage AR.

Attempts that FAILED:
1. **All-W2A8 export** (475 MB): AR = garbage (ternary dequant loses precision)
2. **f.read() sequential loader**: AR = garbage (byte offset alignment bug)
3. **INT4 weights**: AR = garbage (similar dequant precision loss)

### The Fix: Hybrid Format + mmap Loader

**W2A8-v2 format** stores forward SSM as **exact f32** and backward SSM as W2A8:

```
Header: magic(M2W8) + config (32 bytes)
Per layer (48×):
  in_proj_fwd:  f32 [DIP, D]        ← exact, preserves AR
  out_proj_fwd: f32 [D, DI]         ← exact, preserves AR
  in_proj_bwd:  W2A8 [packed + scale] ← 8× compressed for diffusion
  out_proj_bwd: W2A8 [packed + scale] ← 8× compressed for diffusion
  conv/norm/SSM params: f32          ← small, keep exact
Global: embedding + norms + timestep MLP: f32
```

**mmap loader** reads from explicit byte offsets (not sequential f.read()):
```python
data = np.memmap('model.bin', dtype=np.uint8, mode='r')
pos = 32  # skip header
# Read each field at exact offset, advance pos
arr = np.frombuffer(data[pos:pos+count*4], dtype=np.float32)
pos += count * 4
```

The sequential `f.read()` loader had a subtle bug: W2A8 packed fields have
variable byte counts (`N*(K//4)` for packed + `N*4` for scales) which caused
cumulative offset drift after many layers.

### Results

| Test | AR Output | Status |
|------|-----------|--------|
| PyTorch direct load | "city of contrasts" / valid SQL | ✅ Perfect |
| numpy round-trip from PyTorch | Same | ✅ Perfect |
| W2A8-v1 binary (all quantized) | "14514medscimonit doxor" | ❌ Garbage |
| **W2A8-v2 binary (f32 fwd + mmap)** | **Same as PyTorch** | **✅ Perfect** |

### File Sizes

| Format | Size | AR Quality | Diff Speed |
|--------|------|-----------|------------|
| f32 all | 2.84 GB | Perfect | 8.5K tok/s (B=16) |
| **W2A8-v2 (f32 fwd + W2A8 bwd)** | **1.66 GB** | **Perfect** | **13.3K tok/s** |
| W2A8-v1 (all W2A8) | 475 MB | Broken | 13.3K tok/s |

### BitNet dp4a Integration

Microsoft's BitNet W2A8 kernel (dp4a INT8 dot product) replaces cuBLAS for
backward SSM GEMMs. Template dispatch for common batch sizes (M=1,37,148,296,592,1184).

Throughput with BitNet dp4a (RTX 3090):

| Batch | f32 cuBLAS | W2A8 BitNet | Speedup |
|-------|-----------|-------------|---------|
| B=1 | 2,424 tok/s | 2,903 tok/s | 1.20× |
| B=8 | 7,393 tok/s | 12,121 tok/s | 1.64× |
| B=16 | 8,471 tok/s | 13,318 tok/s | 1.57× |
| B=32 | — | 14,778 tok/s | — |

Above B=8, SSM scan becomes the bottleneck (not GEMM), limiting further scaling.

## Change Log

| Date | Change | Triggered by |
|------|--------|-------------|
| 2026-04-03 | Created | AR + DDPM verified on trained 370M with CUDA engine |
| 2026-04-04 | W2A8 binary format, BitNet dp4a kernel, native mmap loader | Production deployment research |
| 2026-04-08 | ar_mode fix: AR was never corrupted, inference path was wrong | 1.3B 1-bit training showed apparent AR drift |
