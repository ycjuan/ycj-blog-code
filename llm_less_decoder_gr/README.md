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
- We do beam search with beam width `B` to find the top-`B` semantic IDs for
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

For GPU implementations, we will do it variant by variant, so that we can learn how each one improvs on one
specific thing over the previous one:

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

Current we only implement **v0**, the rest the planned for the upcoming PRs.
