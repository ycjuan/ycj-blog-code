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
repo), rather than keeping every past variant around.

Current implementation (`method_decoder_gpu_v0.cuh`) includes:
- **mat-mat-mul**: all surviving beams' queries for a layer are aggregated
  into a single mat-mat-mul, instead of one vec-mat-mul per beam. E.g. for
  the first layer, if we select `a0, a1`, we do `[a0, a1] * [b0, ..., bS]`
  as one mat-mat-mul (not two separate vec-mat-muls).
- **GPU top-k**: top-k selection uses `thrust::sort_by_key` on the GPU
  (sort candidates by score, then take the first `W`), instead of copying
  all candidates back to the host and sorting there.

Planned future improvement:
- **batching**: batch across requests. E.g. with batch size 2, do
  `[h1, h2] * [a0, ..., aS]` in the first layer instead of processing `h1`
  and `h2` separately.
