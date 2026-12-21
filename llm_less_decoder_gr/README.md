# LLM-less Decoder GR

Experiment: an "LLM-less decoder" for generative retrieval (GR).

## 1. Setup

- There is an input embedding `h` (dim `D`), coming from the last hidden
  layer of prefill. We don't touch how it's produced — we just assume it
  exists.
- There are `T` layers of semantic codes, each with `S` possible codes per
  layer. One code per layer forms a semantic ID, e.g. `<a_1234><b_3412><c_5571>`
  for `T=3`.
- Each semantic code has its own embedding (dim `D`), so there are `S x T`
  embeddings total.
- We do beam search with beam width `B` to find the top-`B` semantic IDs for
  a given `h`.

### Scoring

- Layer 1 score for code `x`: `h . a_x`
- Layer 2 score for codes `(x, y)`: `h.a_x + h.b_y + a_x.b_y`
- Layer 3 score for codes `(x, y, z)`:
  `h.a_x + h.b_y + a_x.b_y + h.c_z + a_x.c_z + b_y.c_z`
- In general, at layer `t` the score is the sum of pairwise inner products
  among `{h, code_1, ..., code_t}` involving the layer-`t` code, plus
  everything already accumulated from previous layers (cumulative).

## 2. Current implementation (this PR)

CPU reference version: correctness-first, deliberately simple — plain nested
loops / vector-vector dot products, no modularization into "GEMM" or
"scheduling" components, processes one request (one `h`) at a time.

- `method_decoder_cpu.cuh` — `decodeCpu()`: straightforward CPU beam search.
  Scores are accumulated incrementally using the elementwise sum of chosen
  embeddings so far (`v_embSum`), so each new layer's cross-terms are a
  single dot product rather than re-deriving all pairwise terms from
  scratch. Top-`B` selection is a sort + truncate (ties broken arbitrarily).
- `method_brute_force.cuh` — independent correctness oracle: enumerates all
  `S^T` semantic IDs and scores each one from scratch (no incremental
  reuse, no pruning).
- `main.cu` — entry point. Generates random `h` and embeddings, runs an
  "exact" beam search (beam width `B = S^(T-1)`, which provably never prunes
  a hypothesis at any layer) and checks it matches brute force exactly, then
  runs a realistic narrower-beam search and prints the top results.
- CLI options (see `main.cu`):
  - `--D <int>` embedding dim (default 16)
  - `--S <int>` semantic codes per layer (default 6)
  - `--T <int>` number of layers (default 3)
  - `--B <int>` beam width for the realistic run (default 3)
  - `--runCpu <0|1>` run the CPU beam search decoder (default 1)
  - `--runBruteForce <0|1>` run the brute-force correctness check (default 1)
  - These toggles exist because eventually we'll want to run only the GPU
    version without paying for the CPU/brute-force checks every time.
- `run.sh` — builds (if needed) and runs with a fixed set of example args.
  Pass `-a` to force a clean rebuild; otherwise it reuses the existing
  `build/` dir and just reruns the binary.

## 3. GPU implementation (planned, variant by variant)

Each variant is a separate, future PR that improves on one specific thing
over the previous one:

- **v0 — naive**: always do vector-mat-mul. E.g. for the first layer, if we
  select `a0, a1`, we do `a0 * [b0, ..., bS]`, then `a1 * [b0, ..., bS]` as
  two separate vec-mat-muls.
- **v1 — aggregate into mat-mat-mul**: aggregate the per-beam vec-mat-muls
  from v0 into a single mat-mat-mul. For the example above: `[a0, a1] *
  [b0, ..., bS]` as one mat-mat-mul.
- **v2 — batching**: batch across requests. E.g. with batch size 2, do
  `[h1, h2] * [a0, ..., aS]` in the first layer instead of processing `h1`
  and `h2` separately.
- **v3 — top-k improvement**: replace the naive top-k with `thrust::sort`
  (sort candidates by score, then take the first `B`).

### Open question: beam survivor manager on GPU

Not yet designed. A simple starting idea:

1. At each layer, compute a flattened score array of size `B_prev * S`
   (scores for every (surviving beam, candidate code) pair).
2. Run top-k (e.g. `thrust::sort_by_key` on the flattened scores, keeping
   track of the original flat index) to get the top-`B` flat indices.
3. Decode each winning flat index back into `(parentBeamIdx, codeIdx)` via
   `parentBeamIdx = flatIdx / S` and `codeIdx = flatIdx % S`.
4. Build the next layer's beam state into a fresh buffer (double-buffer
   per layer, no in-place update) by gathering: `v_codeIdx = parent's
   v_codeIdx + codeIdx`, `score = topk score`, `v_embSum = parent's
   v_embSum + emb[layer][codeIdx]` (a small vector add, done per beam).

This turns "maintain B winners" into: flatten → sort/top-k → decode parent
index → gather-and-update, which composes naturally with the v3 top-k
approach. Needs to be validated/refined once we get to implementing it.

## 4. Improvement ideas / future work (not yet implemented)

- The GPU variants (v0–v3) above, plus whatever comes after v3.
- Beam survivor manager design (see open question above) — needs a real
  implementation and perf validation on GPU.
- **Embedding lookup caching**: avoid repeated memcpy for embedding lookups
  (currently indices are looked up fresh from the `S x T x D` table every
  time they're needed).
- **"Scheduled" GEMM terminology**: in the GPU design, aggregating many
  small vec-vec / small mat-mat multiplies (per beam hypothesis, per
  candidate code, per batched request) into fewer, larger GEMMs sized well
  for Tensor Cores. v1/v2 above are steps toward this; not implemented in
  the CPU version, which intentionally avoids this abstraction.
- **Tie-breaking / dedup policy** in top-k beam maintenance: currently
  arbitrary; may need a defined policy later.
- Confirm/refine the exact semantics of beam state carrying indices vs.
  caching embeddings, once the GPU design is fleshed out further.
