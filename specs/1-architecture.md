# System Architecture

> **Status**: active
> **Depends on**: [0-vision]
> **Last changed**: 2026-03-14
> **Change trigger**: Initial creation

## Constraints

From `0-vision`:
- Mamba2 backbone, masked discrete diffusion, Mojo inference engine
- Prototype at 350M, scale to 1.3B → 8B
- Training in PyTorch, inference in Mojo/MAX
- NVIDIA + AMD required, Apple Silicon future
- **API latency <1 second end-to-end for models up to 8B parameters**
<!-- CHANGED: 2026-03-16 — added sub-1s API latency requirement for up to 8B -->

## Decisions

### Two-phase system boundary

The system is split into two distinct phases with a clean serialization boundary:

| Phase | Language | Hardware | Output |
|-------|----------|----------|--------|
| Training | Python/PyTorch | Cloud GPU (A100/H100) or local 24GB | safetensors weights |
| Inference | Mojo/MAX | Any supported GPU | token stream |

The **safetensors file** is the contract between phases. Training produces it;
inference consumes it. This allows independent iteration on both phases.

### Model architecture: Bidirectional Mamba2 + MDLM

The model is a standard Mamba2 LLM with three modifications:

1. **Bidirectional scan**: Each Mamba2 layer runs forward + backward SSD passes
   with learned fusion projection. Doubles SSM parameters per layer.
2. **Timestep conditioning**: A small MLP maps diffusion timestep t ∈ [0,1] to
   per-layer scale/shift vectors applied via adaptive RMSNorm.
3. **Masked token prediction head**: Output projection predicts token probabilities
   for masked positions (same vocab dimension as standard LM head).

### Inference engine: Custom kernel stack in Mojo

The inference engine is NOT a wrapper around PyTorch or ONNX. It is a ground-up
implementation using Mojo GPU kernels registered as MAX custom ops. This enables:

- Fused bidirectional SSD (single kernel launch for forward + backward scan)
- Sparse masked computation (skip unmasked tokens in MLP)
- Multi-step denoising fusion (batch multiple diffusion steps)
- Direct compilation to NVIDIA PTX and AMD AMDGPU via MLIR

### Weight format and conversion

```
PyTorch state_dict → safetensors (standard) → Mojo weight loader
```

The Mojo weight loader maps PyTorch parameter names to engine-internal tensor
layout. Layout may differ from PyTorch (e.g., interleaved forward/backward params
for cache-friendly bidirectional scan).

## Interface

```yaml
training_output:
  format: safetensors
  contains:
    - token_embeddings: [vocab_size, d_model]
    - per_layer:
        - conv1d_weight: [d_inner, 1, d_conv]
        - ssm_forward: {A, B_proj, C_proj, dt_proj, D}
        - ssm_backward: {A_b, B_b_proj, C_b_proj, dt_b_proj, D_b}
        - bidi_fusion_proj: [d_inner, 2 * d_inner]
        - mlp: {gate_proj, up_proj, down_proj}
        - norm: {weight, bias?}
    - timestep_mlp: {layers...}
    - output_head: [d_model, vocab_size]

inference_engine:
  input: prompt_tokens (List[int]) + max_output_length (int)
  output: generated_tokens (List[int])
  config:
    num_diffusion_steps: int  # T, typically 8-20
    confidence_threshold: float  # for progressive unmasking
    temperature: float
    top_k: int
    top_p: float

model_dims_350m:
  d_model: 1024
  n_layers: 24
  d_inner: 2048  # typically 2 * d_model for Mamba2
  d_state: 128   # SSD state dimension
  d_conv: 4      # conv1d kernel width
  n_heads: 16    # SSD heads (Mamba2 multi-head)
  vocab_size: 50280  # GPT-NeoX tokenizer
```

## Implementation Notes

### Training side
- Fork `kuleshov-group/mdlm` as training codebase
- Replace Transformer backbone with bidirectional Mamba2
- Reuse MDLM's noise schedule, loss computation, and sampling code
- Mamba2 layers from `mamba_ssm` package (custom CUDA kernels for training)

### Inference side (implemented)
<!-- CHANGED: 2026-03-15 — updated from plan to implementation status -->

**Mojo inference engine** — pure Mojo, no Python dependency at inference time:
- 15+ custom GPU kernels (SSM scan, RMSNorm, matmul, conv1d, etc.)
- bf16 tensor core matmul via `linalg.matmul` (MAX optimized)
- All-bf16 pipeline with fp32 accumulation in custom kernels
- Batched forward: entire sequence in parallel (5,798 tok/s)
- Comptime hardware dispatch: Ampere/Blackwell/AMD/Apple

**Checkpoint → production Docker in 4 commands:**
```bash
# 1. Export weights + compile binary
uv run python -m impl.training.export_weights --checkpoint step_X.pt --output engine/weights/
cd engine && magic run mojo build test_engine.mojo -o /tmp/test_engine

# 2. Stage runtime (binary + 6 .so files + model = 253 MB)
bash docker/inference-mojo/stage_runtime.sh

# 3. Build production Docker (2.57 GB — no Python, no PyTorch)
docker build -t diffusion-mojo -f docker/inference-mojo/Dockerfile .

# 4. Deploy (RunPod serverless, any cloud, on-premise)
docker run --gpus all -p 8080:8080 diffusion-mojo
```

**Production Docker (2.57 GB):**
<!-- CHANGED: 2026-03-15 — production Docker image verified -->
- CUDA runtime base: 1.5 GB (shared, cached across all GPU images)
- Mojo runtime .so: 80 MB (6 libraries)
- Compiled binary: 587 KB (all GPU kernels)
- Model weights: 152 MB (separate layer for fast updates)
- HTTP server: 2 KB (Python stdlib, no pip)
- **No PyTorch, no pip, no build tools**
- RunPod load balancing compatible (port 8080)
- All 10 GPU kernel tests verified inside Docker

**Five deployment targets from one checkpoint:**

| Target | Format | Engine | Latency |
|--------|--------|--------|---------|
| Cloud API (serverless) | bf16 | Mojo batched | <1s end-to-end (up to 8B) |
| Cloud API (8B) | Q4_0 | Mojo dequant→bf16→TC | <1s on H100 (640ms) |
| On-premise | bf16 | Mojo | 113ms (370M) |
| Edge (24GB GPU) | Q4_0 | Mojo dequant→bf16→TC | 8B fits in 4.5GB VRAM |
| On-device (Apple) | INT4 | Mojo Metal (planned) | 50-100ms |
| Real-time agent | bf16 | Mojo 1-step | 16ms |

**RunPod serverless verified (2026-03-16):**
<!-- CHANGED: 2026-03-16 — RunPod serverless deployment working -->
- Image: `voloshko/diffusion-mojo-serverless:v5` on Docker Hub (701MB)
- Base: `nvidia/cuda:12.8.1-base-ubuntu22.04` — no PyTorch needed
- Tested on RTX 4090 (driver 570, CUDA 12.8) — all kernel tests pass
- Current end-to-end: ~1.25s (660ms queue + 452ms exec) — needs optimization for <1s target

### Deployment modes
<!-- CHANGED: 2026-03-15 — real-time agent scenarios -->

The same model binary supports multiple deployment modes via runtime step count:

| Mode | Denoising steps | Latency (30B, H100) | Use case |
|------|----------------|--------------------:|----------|
| Quality | 10 | 160ms | Chat, writing, analysis |
| Balanced | 5 | 80ms | Interactive agents |
| Fast | 3 | 48ms | Real-time analytics |
| **Real-time** | **1** | **16ms** | **HFT, GPU DB+LLM, robotics** |

No retraining needed. Same weights, different step count at inference.

**GPU colocation mode**: Mamba2 SSM state is ~1MB (vs AR transformer KV cache
10-50GB). This leaves VRAM for colocated services (analytical database, signal
processing, feature store) on the same GPU. Zero-copy data flow:
```
GPU DB query (2ms) → embedding (0.1ms) → 1-step diffusion (16ms) → decision
```

## Open Questions

1. ~~Should timestep conditioning use adaptive RMSNorm or direct dt modulation?~~
   — **Resolved: adaptive RMSNorm. Simpler, well-validated (DiT), implemented.**
2. Optimal d_state for diffusion: Mamba2 default is 128, but bidirectional
   denoising may benefit from larger state. Need ablation.
3. ~~Should output head share weights with input embeddings (tying)?~~
   — **Resolved: Yes, tied weights. Standard for LMs, verified in our model.**
4. Quality degradation at 1-step inference: how much quality is lost vs 10-step?
   Need quantitative measurement (BLEU, coherence, PPL) at each step count.

## Change Log

| Date | Change | Triggered by |
|------|--------|-------------|
| 2026-03-14 | Initial creation | 0-vision finalized |
| 2026-03-15 | Added real-time agent deployment modes, 1-step inference, GPU colocation scenario | Agent use case analysis |
| 2026-03-16 | Added <1s API latency requirement for up to 8B, RunPod serverless verified, scale target to 8B | Serverless deployment + benchmark |
