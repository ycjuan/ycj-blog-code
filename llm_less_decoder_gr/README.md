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

For GPU implementations, we will do it variant by variant, so that we can learn how each one improvs on one
specific thing over the previous one:

- **v1 — mat-mat-mul**: all surviving beams' queries for a layer are
  aggregated into a single mat-mat-mul, instead of one vec-mat-mul per
  beam. E.g. for the first layer, if we select `a0, a1`, we do
  `[a0, a1] * [b0, ..., bS]` as one mat-mat-mul (not two separate
  vec-mat-muls).
- **v2 — batching**: batch across requests. E.g. with batch size 2, do
  `[h1, h2] * [a0, ..., aS]` in the first layer instead of processing `h1`
  and `h2` separately.
- **v3 — top-k improvement**: replace the naive top-k with `thrust::sort`
  (sort candidates by score, then take the first `W`).

Currently only **v3** is implemented (it includes the v1 mat-mat-mul
improvement plus the v3 top-k improvement); v2 (batching) is still planned.
Earlier variants' code is not kept around once superseded by a later one.
