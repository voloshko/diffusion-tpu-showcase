# Base Model Selection

> **Status**: active
> **Depends on**: [0-vision, 1-architecture]
> **Last changed**: 2026-03-14
> **Change trigger**: Verified against actual model weights

## Constraints

From `0-vision`:
- Must be Mamba2 (SSD) architecture, not Mamba1
- Apache 2.0 or equivalent license
- 350M parameter class for prototype

From `1-architecture`:
- Must support extraction of SSM parameters (A, B, C, dt, D)
- Must use GPT-NeoX compatible tokenizer (vocab_size ~50280)
- Pure Mamba2 preferred; hybrid acceptable if ≤10% attention

## Decisions

### Primary model: `state-spaces/mamba2-370m`

| Attribute | Value |
|-----------|-------|
| HuggingFace ID | `state-spaces/mamba2-370m` |
| Parameters | ~370M |
| Architecture | Pure Mamba2 (SSD), no attention |
| Training data | 300B tokens (The Pile) |
| Tokenizer | GPT-NeoX (50277 vocab, padded to 50288) |
| Tokenizer source | `EleutherAI/gpt-neox-20b` |
| License | Apache 2.0 |
| d_model | 1024 |
| n_layers | 48 (verified) |
| n_heads | 32 |
| d_inner | 2048 |
| d_state | 64 (per-head) |
| d_conv | 4 |
| Context length | 2048 (training), extensible |
| GPU memory (fp16) | 0.75 GB |

**Why this model:**
1. Pure Mamba2 — no attention layers to handle specially during bidirectional
   adaptation. Simplest possible conversion path.
2. From the architecture creators (Tri Dao, Albert Gu) — most canonical
   implementation of SSD, guaranteed correct.
3. Apache 2.0 — no restrictions on modification or commercial use.
4. 370M fits comfortably in 24GB for full fine-tuning (bidirectional ~550M total).
5. Matching scale to DiffuApriel's validated 420M experiments.

### Scale-up model: `state-spaces/mamba2-1.3b` (NOW PRIMARY FOR DIFFUSION)
<!-- CHANGED: 2026-04-02 — triggered by DiffuMamba research (2511.15927) validating 1.3B scale -->

Same family, same architecture, 1.3B parameters. **Now the primary target for
diffusion training**, validated by DiffuMamba paper at exactly this scale.
Fits on 3090 (24GB) with batch=4 for AR, batch=2-3 for bidi diffusion.

| Attribute | Value |
|-----------|-------|
| HuggingFace ID | `state-spaces/mamba2-1.3b` |
| Parameters | 1,344M (1447M with embeddings) |
| d_model | 2048 |
| n_layers | 48 |
| n_heads | 128 |
| d_inner | 4096 |
| d_state | 128 (per-head) |
| n_groups | 8 |
| d_conv | 4 |
| vocab_size | 50277 (padded to 50288) |
| Tokenizer | GPT-NeoX (`EleutherAI/gpt-neox-20b`) |
| GPU memory (bf16) | 2.7 GB |
| Local status | Downloaded (`models/mamba2-1.3b/pytorch_model.bin`) |

**Why 1.3B for diffusion (not 370M):**
1. DiffuMamba paper tested at 1.3B — direct validation
2. At 1.3B, hybrid outperforms pure SSM (more capacity for bidi fusion)
3. Still fits on 3090 for training (AR: 6.7GB model, ~17GB total with AdamW)
4. Better SQL/domain knowledge transfer from pretrained weights

### Rejected alternatives

| Model | Reason for rejection |
|-------|---------------------|
| Falcon Mamba 7B | Uses Mamba1, NOT Mamba2 |
| AI21 Jamba | Mamba1 + MoE + Transformer hybrid, too complex |
| Codestral Mamba 7B | Too large for prototype phase (7.3B) |
| NVIDIA mamba2-8b | Megatron-LM format, non-trivial conversion; too large |
| Zamba2-2.7B | Good candidate for Phase 2 hybrid experiments |
| Bamba-9B | Too large for prototype; good for Phase 3 |
| Nemotron-H-8B | NVIDIA restrictive license ❌ |

## Interface

```yaml
base_model:
  id: "state-spaces/mamba2-370m"
  architecture: pure-mamba2-ssd
  params: 370M
  params_bidirectional: ~670M  # after adding backward scan + fusion
  d_model: 1024
  n_layers: 48
  n_heads: 32
  d_inner: 2048
  d_state: 64  # per-head (32 heads × 64 = 2048 total state dim)
  d_conv: 4
  vocab_size: 50277  # padded to 50288 (multiple of 16)
  tokenizer: EleutherAI/gpt-neox-20b
  pad_vocab_size_multiple: 16
  pretrained_weights: forward-scan-only  # backward must be initialized
  
scale_up:
  id: "state-spaces/mamba2-1.3b"
  trigger: prototype-validated
```

## Implementation Notes

### Weight loading
```python
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("state-spaces/mamba2-370m")
# Or directly:
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
model = MambaLMHeadModel.from_pretrained("state-spaces/mamba2-370m")
```

### Verified parameter shapes (per layer)
```python
# backbone.layers.{i}.mixer:
#   A_log:           [32]              — per-head (n_heads=32), NOT [d_inner, d_state]
#   D:               [32]              — per-head
#   dt_bias:         [32]              — per-head
#   in_proj.weight:  [4384, 1024]      — projects d_model → mixed SSM inputs
#   conv1d.weight:   [2304, 1, 4]      — depthwise conv, d_conv=4
#   conv1d.bias:     [2304]
#   norm.weight:     [2048]            — RMSNorm on d_inner
#   out_proj.weight: [1024, 2048]      — projects d_inner → d_model
```

### Verify architecture before committing
```python
# Run this first to confirm layer structure matches expectations:
for name, param in model.named_parameters():
    print(f"{name}: {param.shape}")
```

## Open Questions

1. ~~Exact n_layers for 370M variant~~ — **Resolved: 48 layers** (verified 2026-03-14).
2. ~~Does `mamba2-370m` exist on HuggingFace?~~ — **Resolved: Yes, confirmed** (verified 2026-03-14).
3. Is GPT-NeoX tokenizer the right choice, or should we retokenize with a
   modern tokenizer (e.g., Llama's SentencePiece)?

## Change Log

| Date | Change | Triggered by |
|------|--------|-------------|
| 2026-03-14 | Initial creation | Architecture spec finalized |
| 2026-03-14 | Corrected n_layers (48), vocab_size (50277), A_log shape (per-head [32]), added n_heads (32), d_state (64 per-head) | Model verification against actual weights |
