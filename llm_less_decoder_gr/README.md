# llm_less_decoder_gr

Experiment: an "LLM-less decoder" for generative retrieval (GR).

## 1. Problem setup and design (from task.md + discussion)

- There is an input embedding `h` (dim `D`), coming from the last hidden layer
  of prefill. We don't touch how it's produced — we just assume it exists.
- There are `T` layers of semantic codes, each with `S` possible codes per
  layer. One code per layer forms a semantic ID, e.g. `<a_1234><b_3412><c_5571>`
  for `T=3`.
- Each semantic code has its own embedding (dim `D`), so there are `S x T`
  embeddings total.
- We do beam search with beam width `B` to find the top-`B` semantic IDs for
  a given `h`.
- Two implementations are planned:
  - **CPU version** (this PR): correctness-first, deliberately simple —
    plain nested loops / vector-vector dot products, no modularization into
    "GEMM" or "scheduling" components.
  - **GPU version** (future work): efficiency-first, modularized into three
    main compute components: 1) a "scheduled" GEMM, 2) top-k selection of the
    winning semantic code per layer, 3) an algorithm to maintain the `B`
    beam winners.
- Batching across requests is explicitly deferred; both versions currently
  process one request (one `h`) at a time.

### Scoring

- Layer 1 score for code `x`: `h . a_x`
- Layer 2 score for codes `(x, y)`: `h.a_x + h.b_y + a_x.b_y`
- Layer 3 score for codes `(x, y, z)`:
  `h.a_x + h.b_y + a_x.b_y + h.c_z + a_x.c_z + b_y.c_z`
- In general, at layer `t` the score is the sum of pairwise inner products
  among `{h, code_1, ..., code_t}` involving the layer-`t` code, plus
  everything already accumulated from previous layers (cumulative). This is
  "Option 1" from our discussion (full pairwise interaction terms), chosen
  over "Option 2" (independent per-layer scores with no interaction terms)
  because it lets later codes depend on earlier choices, which seems closer
  to the spirit of a hierarchical semantic ID.
- This generalizes to any `T` (not just 3) — verified for `T` up to 4.

### Beam state

- The beam stores chosen code *indices* per layer (not raw embedding
  vectors). Embeddings are looked up from the `S x T x D` table on demand.
  This involves a memcpy per lookup; caching to avoid repeated lookups is a
  known future perf optimization (not done yet).

### "Scheduled" GEMM (GPU version, future work)

- The reason for calling it "scheduled": with batching eventually in the
  picture, there will be many small vector-vector / small matrix-matrix
  multiplies (per beam hypothesis, per candidate code, per request). The
  idea is to *schedule*/aggregate these into fewer, larger GEMMs that are
  big enough to make good use of Tensor Cores, rather than issuing lots of
  tiny ops.
- Not implemented in the CPU version — the CPU version intentionally avoids
  this abstraction and just does plain vec-vec dot products.

## 2. Current implementation (this PR)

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

### Bug found and fixed during development

The initial "exact beam" correctness check assumed beam width `B = S` was
enough to guarantee no pruning, which is only true for `T = 2`. For `T >= 3`,
intermediate layers were still pruning hypotheses before the final
comparison, causing false mismatches at larger `S`/`T` (reproduced with
`--D 32 --S 10 --T 4`). Fixed by using `B = S^(T-1)`, the beam width that
provably prevents pruning at every layer up to and including the last.

## 3. Improvement ideas / future work (not yet implemented)

- **GPU version**: implement the three modularized compute components
  (scheduled GEMM, top-k, beam-winner maintenance) as separate, efficient
  GPU kernels/modules, as opposed to the CPU version's simple loops.
- **Batching across requests**: process many `h`'s at once instead of one
  request at a time, which is what makes the "scheduled" GEMM aggregation
  actually pay off.
- **Embedding lookup caching**: avoid repeated memcpy for embedding lookups
  (currently indices are looked up fresh from the `S x T x D` table every
  time they're needed).
- **Tie-breaking / dedup policy** in top-k beam maintenance: currently
  arbitrary; may need a defined policy later.
- Confirm/refine the exact semantics of beam state carrying indices vs.
  caching embeddings, once the GPU design is fleshed out further.
