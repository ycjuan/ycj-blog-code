# LLM-less Decoder GR

Experiment: an "LLM-less decoder" for generative retrieval (GR).

## Setup

- There is an input embedding `h` (dim `D`), coming from the last hidden
  layer of prefill. We don't touch how it's produced — we just assume it
  exists.
- There are `T` layers of semantic codes, each with `S` possible codes per
  layer. One code per layer forms a semantic ID, e.g. `<a_1234><b_3412><c_5571>`
  for `T=3`.
- Each semantic code has its own embedding (dim `D`), so there are `S x T`
  embeddings total.
- We do beam search with beam width `W` to find the top-`W` semantic IDs for
  a given `h`.

### Scoring

- Layer 1 score for code `x`: `h.a_x`
- Layer 2 score for codes `(x, y)`: `h.a_x + h.b_y + a_x.b_y`
- Layer 3 score for codes `(x, y, z)`:
  `h.a_x + h.b_y + a_x.b_y + h.c_z + a_x.c_z + b_y.c_z`
- In general, at layer `t` the score is the sum of pairwise inner products
  among `{h, code_1, ..., code_t}` involving the layer-`t` code, plus
  everything already accumulated from previous layers (cumulative).

## GPU implementations

We iterate on the GPU implementation in place: each improvement replaces the
previous one in the code (only the current best version is kept in the
repo), rather than keeping every past variant around. The two exceptions are
the sampling-based top-k and the precomputed-pairDot scoring, which are
exposed as runtime switches (see below) rather than full replacements,
because each is a genuine tradeoff rather than a strict win.

Current implementation (`method_decoder_gpu_v0.cuh`, class `GpuDecoderV0`):
all `cudaMalloc`/`cudaFree` happens once in the constructor, sized for the
worst case (`maxW`); `decode()` itself never allocates device memory.

- **mat-mat-mul**: all surviving beams' queries for a layer are aggregated
  into a single mat-mat-mul, instead of one vec-mat-mul per beam. E.g. for
  the first layer, if we select `a0, a1`, we do `[a0, a1] * [b0, ..., bS]`
  as one mat-mat-mul (not two separate vec-mat-muls), via `cublasGemmEx`.
- **GPU top-k**: top-k selection uses `thrust::sort_by_key` on the GPU
  (sort candidates by score, then take the first `W`), instead of copying
  all candidates back to the host and sorting there.
- **Device-resident beam state**: `h` is uploaded to the device once per
  `decode()` call (not once per layer), and the final result is copied back
  to the host once per call. In between, everything a layer needs —
  the running per-beam embedding sum (`embSum`), the per-beam code-index
  history, and the running cumulative score — stays on the device and is
  updated in place by small kernels (`kn_buildQuery`, `kn_gatherEmbSum`,
  `kn_gatherHistory`, `kn_decodeFlatIndex`), so there's no host↔device
  round-trip per layer.
- **Sampling-based top-k**: ported from `topk/topk_gpu_sampling.cuh`.
  `sortTopK()` picks between an exact `thrust::sort_by_key` and an
  approximate sampling-based top-k (sample a subset of scores, estimate a
  threshold, filter candidates above it with `thrust::copy_if`, then sort
  just the filtered set), based on the number of candidates `N` being
  sorted: exact for `N <= kSamplingThreshold_` (2,000,000), sampling
  otherwise (falls back to exact if filtering keeps fewer than `W`
  candidates). This matters because `N` ranges from `S` at layer 0 up to
  `W * S` at later layers, and a full sort only pays off at the smaller end.
- **BF16 gemm**: the embedding table is uploaded in both fp32 (`d_emb_`,
  used for the fp32-accumulated `embSum`) and bf16 (`d_embBf16_`, used only
  as the gemm's matmul operand). Each layer's query (`h + embSum`) is
  rounded to bf16 right before the gemm (`kn_buildQuery`), and
  `cublasGemmEx` runs with bf16 inputs / fp32 accumulate / fp32 output.
  This targets Ampere+ (sm_80+) tensor cores; on this project's test GPU
  (Tesla T4, Turing/sm_75, no bf16 tensor cores) it's currently a
  **performance regression** (bf16 inputs fall back to a slow path), but is
  kept for a future Ampere+ GPU. To keep the CPU reference
  (`method_decoder_cpu.cuh`) and the brute-force oracle
  (`method_brute_force.cuh`) bit-exact comparable, `main.cu` also round-trips
  randomly generated `h`/embeddings through bf16 at generation time, and
  both CPU paths explicitly round their query sum to bf16 before dotting,
  mirroring `kn_buildQuery` + the gemm exactly.
- **Precomputed pairwise dot-product tables** (`decode(..., usePrecomputedPairDot)`):
  an alternative scoring path that trades memory for compute. Since the
  code-code dot products `code_i_x . code_j_y` don't depend on `h`, they can
  be precomputed once, in the constructor, for every layer pair `(i, j)`,
  `i < j`, as `[S x S]` tables (`d_pairDot_`, built via `cublasGemmEx` off
  the bf16 embedding table; a triangular `pairIndex(i, j, T)` helper locates
  each table's offset in one contiguous buffer). Per `decode()` call, only a
  small per-request quantity still depends on `h`: `hDot[t][x] = h . code_t_x`
  for all layers `t` (`d_hDot_`, computed with `T` small gemms). Each
  layer's cumulative score is then built with the kernel
  `kn_computeScoresFromPairDot`, which does `O(layer)` scalar lookups per
  candidate — `hDot[layer][x]` plus `pairDot[i][layer][hist[i]][x]` for each
  previously chosen code at layer `i < layer` — instead of a `D`-dimensional
  dot product, i.e. a gemm. This replaces `kn_buildQuery` + the gemm +
  the cumulative-score `thrust::transform` for this path; the downstream
  top-k/decode-index/gather pipeline is unchanged and shared between both
  scoring paths. On this project's large benchmark config
  (`D=1024, S=8192, T=3, W=5000`), this drops p95 latency from ~66ms
  (recompute/gemm) to ~11ms (precompute/lookup).
  - Memory cost is `O(T^2 * S^2)` floats (e.g. ~805MB for `T=3, S=8192`),
    paid once at construction — something to watch if `S` or `T` grows.
  - This path never materializes the per-layer query (`h + embSum`), so it
    never applies the bf16 rounding step that the recompute/gemm path does
    before its gemm. This means its scores do not bit-exact-match the
    recompute path's bf16-rounded brute-force ground truth (expect the
    exact-beam-vs-brute-force check to report `FAIL` for this path) — it is
    in fact slightly *more* precise, not buggy; rankings and scores still
    closely agree in practice.
  - `main.cu` runs both the recompute and precompute paths side by side in
    every GPU invocation (correctness check, realistic run, and benchmark),
    so they're always directly comparable.

Planned future improvement:
- **batching**: batch across requests. E.g. with batch size 2, do
  `[h1, h2] * [a0, ..., aS]` in the first layer instead of processing `h1`
  and `h2` separately.
- **topk**: check https://arxiv.org/abs/2608.12573 to see if we can get some speedup there
