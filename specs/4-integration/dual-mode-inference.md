# Dual-Mode Inference — Fast Diffusion + Quality AR from Same Weights

> **Status**: active
> **Date**: 2026-03-28
> **Depends on**: [2-model/architecture-evolution, 2-model/diffusion-training]
> **Last changed**: 2026-03-28
> **Change trigger**: AR vs Diffusion comparison on Hymba 1.5B (step 26000) confirmed dual-mode viability

## The Idea

Same Nemotron weights serve two modes simultaneously:

1. **Diffusion mode** (fast, parallel): All tokens at once, RAG-grounded, ~100ms
2. **AR mode** (quality, sequential): Token-by-token, full reasoning, ~2-5s

User sees fast answer immediately, quality answer upgrades it seconds later.
Like progressive JPEG — instant rough image, sharpens over time.

## Architecture

```
                    ┌─── Diffusion path (BiDi SSM + PSM) ──→ Fast answer (100ms)
User query ──→ RAG ─┤                                         ↓ shows immediately
                    └─── AR path (causal Nemotron) ────────→ Quality answer (2-5s)
                                                               ↓ replaces/appends
                    Same weights in VRAM ─────────────────→ 1× memory cost
```

## Why This Works

### Forward SSM = AR mode (Nemotron's native mode)
- The forward Mamba2 SSM was trained for causal next-token prediction
- Run it exactly as NVIDIA intended: sequential, high quality
- Use the same `mamba_split_conv1d_scan_combined` kernel
- ~100 tokens/second on RTX 3090

### BiDi SSM + PSM = Diffusion mode (our innovation)
- Forward + backward SSM with PSM for [MASK] handling
- Parallel generation: all tokens at once via iterative denoising
- Lower per-token quality but MUCH faster first response
- RAG context compensates for quality gap

### Same weights, different execution paths
```python
class DualModeModel:
    def __init__(self, nemotron_weights):
        self.model = load_nemotron(nemotron_weights)
        # Forward SSM weights used for:
        #   AR mode: standard causal scan (native)
        #   Diffusion mode: PSM-protected forward scan + backward scan

    def generate_fast(self, query, rag_context):
        """Diffusion mode: parallel, ~100ms."""
        # Prepend RAG context
        input_ids = tokenize(f"{rag_context}\n{query}\n[MASK]...")
        # Iterative denoising (10-50 steps)
        for step in range(50, 0, -1):
            logits = self.model(input_ids, use_psm=True)  # BiDi forward
            unmask_top_confidence(input_ids, logits, step)
        return decode(input_ids)

    def generate_quality(self, query, rag_context):
        """AR mode: sequential, ~2-5s."""
        input_ids = tokenize(f"{rag_context}\n{query}\n")
        for _ in range(max_tokens):
            logits = self.model.forward_only(input_ids)  # Causal forward
            next_token = sample(logits[:, -1])
            input_ids = append(input_ids, next_token)
            yield next_token  # stream to user
```

## User Experience

```
[0ms]    User asks: "What helps with acne?"
[10ms]   RAG retrieves 3 PubMed abstracts about acne treatment
[100ms]  FAST ANSWER appears (diffusion):
         "Salicylic acid, benzoyl peroxide, and niacinamide help treat acne"
         [badge: "Quick answer • Generating detailed response..."]

[2000ms] QUALITY ANSWER streams in (AR):
         "Acne is a common skin condition caused by excess sebum production
          and bacterial growth in hair follicles. Based on clinical evidence:

          1. Salicylic acid (BHA) — penetrates pores, dissolves sebum plugs.
             Recommended concentration: 0.5-2%.
          2. Benzoyl peroxide — kills Propionibacterium acnes bacteria.
             Start with 2.5%, increase to 5-10% if tolerated.
          3. Niacinamide (Vitamin B3) — reduces inflammation and sebum
             production. Effective at 2-5% concentration.

          For severe acne, consult a dermatologist for prescription retinoids
          or oral antibiotics.

          Sources: PubMed:34521889, PubMed:31290993"

         [badge: "Detailed answer • Based on 3 medical sources"]
```

## Why This is a Product Differentiator

| | ChatGPT/Claude | Google | Us |
|---|---|---|---|
| First response | 500ms-2s | 200ms (but just search results) | **100ms (real answer)** |
| Answer quality | High | Medium (snippets) | High (AR) + Instant (diffusion) |
| Medical grounding | Hallucination risk | Links only | **RAG-verified, cited** |
| Memory per user | KV cache grows | N/A | **O(1) diffusion, no KV** |
| Concurrent users | Limited by KV | Unlimited | **Unlimited (diffusion)** |

## CUDA Stream Architecture

Both modes run on the same GPU using CUDA streams:

```
Stream 0 (high priority): Diffusion inference
  └── 10-50 denoising steps, all tokens parallel
  └── Uses: forward SSM + backward SSM + attention (if hybrid)
  └── VRAM: model weights (shared) + sequence buffer (small)

Stream 1 (normal priority): AR inference
  └── Sequential token generation
  └── Uses: forward SSM only (causal)
  └── VRAM: model weights (shared) + KV cache (per user)
  └── Starts after diffusion returns first answer
```

Both streams share the same weight tensors in VRAM.
No weight duplication. Total VRAM = 1× model + small buffers.

## Progressive Streaming Protocol

```json
// WebSocket message sequence:
{"type": "fast_answer", "text": "Salicylic acid and...", "confidence": 0.82, "latency_ms": 95}
{"type": "quality_start", "status": "generating detailed answer..."}
{"type": "quality_token", "token": "Acne"}
{"type": "quality_token", "token": " is"}
{"type": "quality_token", "token": " a"}
...
{"type": "quality_done", "text": "full answer...", "sources": ["PubMed:123"], "latency_ms": 2340}
```

Cloudflare Worker handles the WebSocket and progressive rendering.

## Implementation Plan

### Phase 1: Prove dual-mode works (Day 3)
1. Load trained PSM model
2. Implement `generate_fast` (diffusion sampling)
3. Implement `generate_quality` (forward-only AR)
4. Compare: same question, same weights, two modes
5. Measure latency difference

### Phase 2: RAG integration (Week 2)
1. RAG context prepended to both modes
2. Diffusion mode uses full context (bidirectional)
3. AR mode uses context as prefix (causal)

### Phase 3: Progressive streaming (Week 2)
1. WebSocket endpoint
2. Fast answer → quality answer upgrade
3. Cloudflare Worker for edge serving

### Phase 4: Production (Week 3)
1. Mojo engine support for both modes
2. CUDA stream priority management
3. Load balancing: more users → more diffusion, fewer AR
4. Quality metrics: when does AR actually improve on diffusion?

## Feasibility Test Results (370M, 3090)

```
✅ DUAL MODE WORKS — same weights, two execution paths

Diffusion: 59 tokens in 20 denoising steps → output (all parallel)
AR:        59 tokens sequential → output (token by token)
VRAM:      1.5GB total (shared weights, no duplication)
```

**Both modes produce output from identical model weights.**
Quality is garbage (untrained 370M) but the mechanism is proven.

At 370M, AR is faster (13 tok/s vs 3 tok/s) because:
- Model too small for diffusion amortization to help
- 20 denoising steps = 20× forward passes

At 8B with 128+ output tokens, diffusion should win because:
- AR: full context recomputed per token (growing KV)
- Diffusion: fixed cost regardless of output length
- Breakeven: ~50 output tokens (model-dependent)

**The "abstract vs full paper" UX works regardless of speed:**
- Diffusion gives instant DRAFT (even if same speed)
- AR gives polished FINAL (streaming)
- User perceives faster because they see something immediately

## Experimental Results (2026-03-28, Hymba 1.5B step 26000, mask 67%)

### Speed comparison (RTX 5090, gen_len=120)

| Mode | Time | Mechanism |
|------|------|-----------|
| **Diffusion** | **8.3s** | 48 parallel demasking steps |
| **AR** | **21s** | 120 sequential token-by-token |
| **Speedup** | **2.5×** | |

### Quality comparison by domain

| Domain | Question | DIFF winner? | AR winner? | Notes |
|--------|----------|-------------|------------|-------|
| **SQL** | `SELECT AVG(salary) GROUP BY dept` | ✅ | | DIFF gets GROUP BY, AR misses it |
| **SQL** | Top 5 customers by spending | ✅ | | DIFF has SUM(), AR just ORDER BY |
| **Finance** | P/E ratio | | ✅ | AR: "market price to EPS, compare value". DIFF: stutters |
| **Finance** | Compound interest | ≈ | ≈ | Both know concept, both degrade |
| **General** | Photosynthesis | | ✅ | AR: "sunlight+CO2→food+oxygen". DIFF: incomplete |
| **General** | Earthquakes | | ✅ | AR: "crust and mantle". DIFF: fragments |
| **General** | GDP | | ✅ | AR: "value of goods+services". DIFF: repeats |
| **Abstract** | Blockchain | | ✅ | AR: full coherent description |
| **Math** | 15% of 240 | ❌ | ❌ | Both wrong (neither can compute) |
| **Coding** | is_prime | ✅ | | DIFF produces code structure, AR describes |

### Key findings

1. **DIFF excels at structured output** (SQL, code) — parallel fill is natural for syntax
2. **AR excels at coherent prose** (explanations, reasoning) — sequential flow matters
3. **Both fail at computation** (math, NPV) — 1.5B limitation, not mode issue
4. **DIFF 2.5× faster** — 48 steps vs 120 tokens
5. **Same weights, no extra VRAM** — dual mode is free

### Internal quality benchmark

AR mode from the same checkpoint is the quality ceiling for Diffusion mode.
Training goal: Diffusion quality approaches AR on general, exceeds AR on domains.

| Domain | Current DIFF vs AR | Target |
|--------|--------------------|--------|
| SQL | DIFF > AR | Maintain advantage |
| Finance | DIFF < AR | DIFF ≥ AR |
| General | DIFF << AR (8 vs 3) | DIFF ≈ AR (close gap) |
| Code | DIFF > AR | Maintain advantage |

**Key metric**: on 13-question eval, DIFF wins should go from 3/13 → 8/13+
as mask training progresses to 85% and data diversity increases.

### Routing recommendation

```
finance/SQL domain → Diffusion (faster + better for structured)
general knowledge  → AR (slower but coherent)
unknown domain     → Diffusion first, if confidence < threshold → AR fallback
```

## Two-Endpoint API Design

```
POST /generate/diff   — Diffusion mode (fast, structured)
POST /generate/ar     — AR mode (slow, coherent)
POST /generate        — Auto-route by domain

Request:  { "question": str, "mode": "auto"|"diff"|"ar" }
Response: { "answer": str, "mode": str, "confidence": float,
            "time_ms": int, "domain": str, "fallback": bool }
```

### Self-aware routing (no external classifier)

The model is its own router via **confidence-based self-awareness**.
No external classifier or keyword matching needed:

1. **Always try Diffusion first** (8ms) — fast enough to probe any query
2. **Read confidence** — avg softmax probability across generated tokens
3. **High confidence (≥0.3)** → return answer (domain expert, fast)
4. **Low confidence (<0.3)** → model knows it's not an expert:
   - Fast negative response: "Routing to specialist..."
   - Simultaneously route to distributed expert fleet (other domain models)
   - Or fallback to AR on same model (slower but more general)

```
User query
    │
    ▼
Diffusion probe (8ms, parallel)
    │
    ├── confidence ≥ 0.3 → Return answer (I'm the expert)
    │
    └── confidence < 0.3 → Self-awareness: "not my domain"
         ├── Route to expert fleet (finance, SQL, medical models)
         └── OR fallback AR mode (same model, slower, general)
```

**Why self-aware routing > keyword classifier:**
- No manual domain lists to maintain
- Model discovers its own competence boundaries
- Works for unknown/mixed domains
- 8ms Diffusion probe is cheaper than any classifier
- Confidence calibrates automatically as training improves

**RAG integration with self-awareness:**
- High confidence → trained knowledge sufficient, skip RAG
- Low confidence → fetch domain RAG context, retry with grounding
- RAG KB auto-selected by domain (sql_kb, finance_kb, general_kb)
- Experiment showed: RAG helps prose, hurts structured output (SQL/code)
  → only apply RAG when confidence is low AND domain is not SQL/code

**Connection to distributed expert fleet** (specs/0-vision.md):
Each model in the fleet is trained on different domains. Self-awareness
score determines routing. No central classifier — each expert knows its limits.
Fleet discovery via Cloudflare KV (already implemented for GPU auto-registration).

### Domain classifier (v1 — keyword fallback)

Used when confidence routing is disabled, and for RAG KB selection:

```python
DIFF_DOMAINS = {
    "sql": {"sql", "select", "query", "table", "join", "where", "group by", "insert"},
    "finance": {"stock", "bond", "p/e", "earnings", "interest rate", "inflation",
                "balance sheet", "portfolio", "dividend", "fiscal", "monetary",
                "revenue", "profit", "valuation"},
}

def route(query):
    q = query.lower()
    for domain, keywords in DIFF_DOMAINS.items():
        if any(kw in q for kw in keywords):
            return "diff", domain
    return "ar", "general"
```

## Open Questions

1. ~~Does AR mode work with diffusion-trained weights?~~ **YES — confirmed 2026-03-28.**
2. ~~What's the quality delta?~~ **Measured: AR better for prose, DIFF better for SQL/code.**
3. ~~How to route without external classifier?~~ **Self-awareness via confidence score (2026-03-28).**
4. Can we use the fast diffusion answer to WARM START the AR mode? (skip tokens the diffusion already got right)
5. Memory: KV cache for AR mode grows per user. How many concurrent AR users before VRAM limit?
6. Confidence threshold calibration: need to measure confidence distribution across in-domain vs out-of-domain queries to set optimal threshold.
7. RAG KB selection: should the model's low-confidence signal also pick which KB to use?

## Change Log

| Date | Change | Triggered by |
|------|--------|-------------|
| 2026-03-24 | Initial dual-mode design | Insight: same weights serve both AR and diffusion |
| 2026-03-28 | Added experimental results: AR vs DIFF on 13 questions, speed/quality comparison. Two-endpoint API design. Domain router. Resolved open questions 1-2. | AR vs Diffusion experiment on Hymba 1.5B step 26000 |
| 2026-03-28 | Self-aware routing: model uses own confidence as router, no external classifier. RAG domain-aware (helps prose, hurts SQL). Connected to distributed expert fleet vision. | Confidence analysis + RAG A/B test |
