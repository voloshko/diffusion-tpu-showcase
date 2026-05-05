# Modular Kernel Reuse Strategy

> **Status**: active
> **Depends on**: [specs/3-engine/gpu-backends.md]
> **Last changed**: 2026-03-28
> **Change trigger**: Discovery of Modular's open-source SSM + structured kernel library

## Constraints

- Must maintain multi-GPU portability (NVIDIA + AMD) — Modular kernels provide this natively
- Must not regress inference performance vs our current CUDA kernels
- Bidirectional SSD and diffusion-specific ops remain custom

## Decisions

| Decision | Rationale | Alternatives considered |
|----------|-----------|----------------------|
| Replace hand-written SSM kernels with Modular's `state_space/` | Production-grade, multi-GPU, fused ops (scan+norm+residual), variable-length batching built-in | Keep our own (NVIDIA-only, harder to maintain) |
| Adopt structured kernel pattern (TileIO/TilePipeline/TileOp) | 48% less code, 0% perf loss, context managers prevent sync bugs, enables composition | Keep raw kernel style (more code, more bugs) |
| Write bidi SSD + confidence decode ourselves using structured pattern | No existing implementation anywhere; unique to our architecture | Wait for Modular to add (unlikely, too niche) |

## Interface

Kernels to replace with Modular equivalents:

```yaml
replace:
  ssd_scan.mojo → state_space/selective_scan.mojo
  ssd_chunked.mojo → state_space/selective_scan.mojo (chunked mode)
  conv1d.mojo → state_space/causal_conv1d.mojo
  rmsnorm_ffi.mojo → state_space/rms_norm_fused_residual.mojo
  gated_rmsnorm.mojo → state_space/rms_norm_fused_residual.mojo

add_from_modular:
  varlen_selective_scan.mojo → variable-length batched inference
  linalg/matmul/ → arch-specific GEMM with tuning tables
  quantization/ → INT4/INT8 patterns

keep_custom:
  bidi_ssd.mojo → bidirectional SSD (forward+backward+fusion)
  bidi_ssd_allheads.mojo → multi-head bidi variant
  confidence_decode.mojo → MDLM diffusion sampling
  marlin_ffi.mojo → Marlin INT4 CUDA FFI (until Mojo native)
  mamba2_layer.mojo → full fused layer (uses above components)
```

## Implementation Notes

### Modular Source Reference
- Repo: `github.com/modular/modular/tree/main/max/kernels/src`
- SSM: `state_space/` — selective_scan, causal_conv1d, rms_norm_fused_residual, varlen variants
- GEMM: `linalg/matmul/` — GPU (sm80, sm90, sm100) + CPU with tuning tables
- Quant: `quantization/` — QInt4, QInt8, per-channel grouped
- NN: `nn/` — 85+ ops including attention, normalization, activation

### Structured Kernel Pattern (for custom kernels)

Three pillars — each is independent, composable:

1. **TileIO** — data movement (TMA on NVIDIA, buffer resources on AMD)
   - Same interface, different hardware backends
   - `loader.load(tile, barrier, k_coord, m_coord)`

2. **TilePipeline** — producer/consumer synchronization
   - Context managers: `with producer.acquire() as tiles:`
   - Parameterized by `TilePayload` trait (standard, block-scaled, blockwise FP8)
   - mbarrier (NVIDIA) or atomic counters (AMD)

3. **TileOp** — compute (MMA instructions, register management)
   - TMEM context on Blackwell, VGPRs on AMD
   - `with mma_ctx:` guarantees TMEM lifecycle

### Key SSM Kernel Patterns from Modular

```
- Register-resident state: MAX_DSTATE=16 in SIMD registers
- A × LOG2E → exp2() instead of exp() (faster on GPU)
- TILE_SIZE=8 with chunk checkpointing at 2048 boundaries
- @compiler.register("ssd_scan_fwd") for graph integration
- Variable-length: cu_seqlens (batch+1) array for concatenated sequences
- Fused: ssd_combined_gpu does scan + norm + residual in one kernel
```

### Migration Plan

1. **Phase 1**: Import Modular's selective_scan + causal_conv1d + rms_norm as dependencies
2. **Phase 2**: Refactor bidi_ssd to use structured pattern, call Modular's forward scan internally
3. **Phase 3**: Replace our GEMM with Modular's matmul (get arch-specific tuning for free)
4. **Phase 4**: Add varlen batching for production serving

## Open Questions

1. Can we import Modular kernels as a pixi/magic dependency, or must we vendor them?
2. Will `ssd_combined_gpu` (scan+norm+residual) work with our bidi fusion pattern?
3. Performance delta: Modular's selective_scan vs our hand-tuned ssd_scan on RTX 3090?

## Change Log

| Date | Change | Triggered by |
|------|--------|-------------|
| 2026-03-28 | Initial creation — kernel reuse strategy from Modular open-source | Analysis of Modular kernel repo + structured kernel blog series |
