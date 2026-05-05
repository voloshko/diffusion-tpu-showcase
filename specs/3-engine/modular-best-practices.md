# Modular/Mojo Best Practices for Engine Development

> **Status**: active
> **Depends on**: [specs/3-engine/modular-kernel-reuse.md, specs/3-engine/gpu-backends.md]
> **Last changed**: 2026-03-28
> **Change trigger**: Deep analysis of Modular's production kernel codebase (750K lines)

## Constraints

- All new Mojo kernels MUST follow Modular's patterns (not ad-hoc)
- Use `comptime` (not `alias`) for compile-time constants
- Use structured kernel pattern for any kernel >50 lines
- Register all ops via `@compiler.register` for MAX graph integration

## Decisions

| Decision | Rationale |
|----------|-----------|
| Follow Modular's two-file pattern (*_ops.mojo + *.mojo) | Clean separation of registration from implementation |
| Use `comptime if is_gpu[target]()` dispatch | Portable CPU/GPU from single source |
| Use TileTensor + LayoutTensor (not raw pointers) | Type-safe, layout-aware, zero overhead |
| Use context managers for GPU resource lifecycle | Prevents sync bugs, TMEM leaks |
| Use exp2(x * LOG2E) instead of exp(x) | Faster on GPU hardware |
| Accumulate in float32 regardless of kernel dtype | Numerical stability |

## Interface — Kernel Writing Checklist

Every new kernel must:

```yaml
registration:
  - @compiler.register("op_name") struct in *_ops.mojo
  - execute[dtype, target]() with InputTensor/OutputTensor
  - shape() static method for output shape inference

dispatch:
  - comptime if is_cpu[target](): cpu_impl()
  - elif is_gpu[target](): gpu_impl()
  - else: raise Error("Unsupported target")

gpu_launch:
  - ctx.get_device_context()
  - compiled = gpu_ctx.compile_function[kernel, kernel]()
  - gpu_ctx.enqueue_function(compiled, args, grid_dim=..., block_dim=...)

types:
  - TileTensor for tensor args (not raw DeviceBuffer)
  - IndexList for strides
  - SIMD[DType.float32, N] for register-resident state
  - comptime for all compile-time parameters
```

## Implementation Notes — Key Patterns

### 1. Op Registration (two-file pattern)

```mojo
# ssd_scan_ops.mojo
@compiler.register("ssd_scan_fwd")
struct SSDScanFwd:
    @staticmethod
    def execute[dtype: DType, target: StaticString](
        output: OutputTensor[dtype=dtype, rank=3],
        x: InputTensor[dtype=dtype, rank=3],
        ...
        ctx: DeviceContextPtr,
    ) capturing raises:
        comptime if is_cpu[target]():
            ssd_scan_cpu[dtype](...)
        elif is_gpu[target]():
            ssd_scan_gpu[dtype](...)

    @staticmethod
    def shape[dtype: DType](...) -> IndexList[3]:
        return x.shape()
```

### 2. GPU Kernel Launch

```mojo
# Three-step: compile → configure → enqueue
var gpu_ctx = ctx.get_device_context()
var compiled = gpu_ctx.compile_function[
    my_kernel[dtype, DSTATE, layout_types...],
    my_kernel[dtype, DSTATE, layout_types...],
]()
gpu_ctx.enqueue_function(
    compiled, arg1, arg2, ...,
    grid_dim=(num_blocks,),
    block_dim=(BLOCK_SIZE,),
)
```

### 3. Runtime-to-Comptime Dispatch

```mojo
# Runtime values → compile-time specialization
if dstate == 16:
    comptime DSTATE = 16
    launch_kernel[DSTATE]()
elif dstate == 8:
    comptime DSTATE = 8
    launch_kernel[DSTATE]()
```

### 4. SSM Kernel Optimizations

```mojo
# Register-resident state (no shared memory for state)
var state = SIMD[DType.float32, MAX_DSTATE](0.0)

# exp2 instead of exp (faster on GPU)
var A_val = A_data * LOG2E  # precompute
var decay = exp2(A_val * delta)  # instead of exp(A * delta)

# Tiled sequence processing
comptime TILE_SIZE = 8
for tile in range(0, seqlen, TILE_SIZE):
    # process TILE_SIZE elements with unrolled inner loop
```

### 5. Matmul Architecture Dispatch

```
Priority cascade:
1. SM100 (Blackwell) → structured kernel with TMA + TMEM
2. SM90 (Hopper) → warp-specialized GEMM with multicast TMA
3. SM80 (Ampere/3090) → 128x128x32 tiles, 4 pipeline stages
4. AMD CDNA → PingPong matmul for FP8, standard for BF16
5. AMD RDNA → WMMA-based 128x128 or 64x64
6. Vendor BLAS fallback → cuBLAS / hipBLASLt
7. Naive → 16x16 blocks (correctness reference)
```

### 6. Structured Kernel Pattern (for complex kernels)

Three pillars — independent, composable:

```mojo
# TileIO — data movement
struct TileLoaderTMA[...]:
    def load(self, dest, barrier, k_coord, m_coord): ...

# TilePipeline — synchronization
struct InputTilePipeline[Payload: TilePayload, stages: Int]:
    def producer(self) -> InputProducer: ...
    def consumer(self) -> InputConsumer: ...

# TileOp — compute
struct MmaWarpContext[...]:
    def __enter__(self) -> Self: ...   # allocate TMEM
    def __exit__(self): ...            # deallocate after epilogue

# Composition via context managers (impossible to deadlock)
with mma_ctx:
    with input_pipeline.consumer() as consumer:
        with consumer.acquire() as tiles:
            mma(tiles)
```

### 7. Epilogue Fusion (fuse activation into matmul)

```mojo
# Pass lambda as compile-time parameter
_matmul_gpu[
    elementwise_lambda_fn = my_activation,
](output, lhs, rhs, ctx)
```

### 8. RMSNorm with Higher-Order Functions

```mojo
@parameter @always_inline
def input_fn[width: Int, rank: Int](coords: IndexList[rank]) -> SIMD[dtype, width]:
    return input.load[width=width](coords)

rms_norm_fused_residual[input_fn, output_fn, target=target](
    shape, gamma, epsilon, ctx
)
```

### 9. Normalization — Block Reduce Pattern

```mojo
def block_reduce[dtype, max_warps](val):
    # Step 1: warp.sum(val) within warp
    # Step 2: per-warp results to shared memory
    # Step 3: warp 0 reduces across warps
    # Step 4: broadcast via shared memory
```

## Open Questions

1. How to integrate Modular kernels as pixi dependency vs vendoring?
2. Does `ssd_combined_gpu` (scan+norm+residual) fuse with our bidi pattern?
3. When will Modular add SM80 tuning tables (currently empty, PAQ-1284)?

## Change Log

| Date | Change | Triggered by |
|------|--------|-------------|
| 2026-03-28 | Initial creation — complete best practices from Modular codebase analysis | Deep dive into 750K lines of production Mojo kernels |
