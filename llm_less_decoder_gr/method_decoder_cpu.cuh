#pragma once

// -----------------------------------------------------------------------------
// CPU reference implementation of the "LLM-less decoder" for generative
// retrieval (GR).
//
// This is deliberately written in the simplest, most straightforward way
// possible (plain nested loops, vector-vector dot products). Efficiency is
// NOT a goal here -- that is the job of the GPU version. There is no
// modularization into "GEMM" / "scheduling" components; this file is meant
// to be a readable, obviously-correct baseline.
//
// Problem setup:
//   - h: input embedding (dim D), produced elsewhere (e.g. prefill), fixed.
//   - There are T layers of semantic codes. Each layer has S possible codes.
//     A full semantic ID is one code chosen per layer, e.g. <a_12><b_34><c_55>.
//   - Each semantic code has its own embedding (dim D). So there are
//     S x T embeddings total, stored as a flat array of size S * T * D.
//   - We do beam search with beam width W to find the top-W semantic IDs.
//
// Scoring:
//   - Layer 1 score for code x: h . a_x
//   - Layer 2 score for codes (x, y): h.a_x + h.b_y + a_x.b_y
//   - Layer 3 score for codes (x, y, z):
//       h.a_x + h.b_y + a_x.b_y + h.c_z + a_x.c_z + b_y.c_z
//   - In general, at layer t the score is the sum of pairwise inner
//     products among {h, code_1, code_2, ..., code_t} that are "new"
//     at this layer, i.e. every pair involving the layer-t code, plus
//     everything already accumulated from previous layers.
//
// bf16 rounding note:
//   - h and v_emb are generated already rounded through bf16 (see main.cu),
//     so they match what the GPU decoder's bf16 embedding table holds.
//   - The GPU decoder also rounds each layer's query (h + running embSum)
//     to bf16 right before the matmul (embSum itself stays fp32-accumulated
//     across layers; only the transient query is rounded). To keep this
//     CPU reference and the brute-force oracle bit-exact-comparable with
//     the GPU, roundBf16() below is applied to the query the same way,
//     both here and in method_brute_force.cuh.
// -----------------------------------------------------------------------------

#include <algorithm>
#include <cassert>
#include <vector>

#include <cuda_bf16.h>

namespace llm_less_decoder_gr
{

// One beam hypothesis: the sequence of chosen code indices so far (one per
// layer), the cumulative score, and the sum of the chosen embeddings so far
// (kept around purely so we don't have to re-sum them every layer -- this is
// just a convenience, not a perf optimization).
struct Beam
{
    std::vector<int>   v_codeIdx; // chosen code index at each layer so far
    float              score = 0.f;
    std::vector<float> v_embSum; // elementwise sum of chosen embeddings so far (dim D)
};

// A lightweight (beam, candidate-code) pairing considered at one layer,
// before we know which ones survive. We deliberately do NOT carry a full
// D-dim embedding/state here: with W surviving beams and S candidate codes
// per layer, there are W * S of these per layer, so keeping them tiny (a
// couple of ints and a float) matters -- only the W survivors ever get a
// full Beam (with its D-dim v_embSum) built for them.
struct Candidate
{
    int   parentBeamIdx = -1; // index into the previous v_beam, or -1 at layer 0
    int   codeIdx        = 0;
    float score          = 0.f;
};

// Rounds a float down to bf16 and back to fp32, matching the rounding the
// GPU decoder applies to its per-layer query right before the matmul.
inline float roundBf16(float v)
{
    return __bfloat162float(__float2bfloat16(v));
}

inline float dot(const std::vector<float>& a, const std::vector<float>& b, int D)
{
    float s = 0.f;
    for (int d = 0; d < D; d++)
    {
        s += a[d] * b[d];
    }
    return s;
}

inline float dotRaw(const float* a, const float* b, int D)
{
    float s = 0.f;
    for (int d = 0; d < D; d++)
    {
        s += a[d] * b[d];
    }
    return s;
}

// Returns a pointer to the embedding of code `codeIdx` at layer `layer`
// (0-indexed) inside the flat S x T x D embedding table.
inline const float* getEmb(const std::vector<float>& v_emb, int S, int T, int D, int layer, int codeIdx)
{
    (void)T;
    return v_emb.data() + (static_cast<size_t>(layer) * S + codeIdx) * D;
}

// Builds a full Beam for a surviving candidate: appends its code index to
// its parent's code sequence, and updates the running embedding sum. Only
// called for the W candidates that actually survive top-k at a layer.
inline Beam buildBeam(const std::vector<Beam>& v_prevBeam, const Candidate& cand, const float* emb, int D)
{
    Beam beam;
    if (cand.parentBeamIdx < 0)
    {
        beam.v_codeIdx = {cand.codeIdx};
        beam.v_embSum.assign(emb, emb + D);
    }
    else
    {
        const Beam& parent = v_prevBeam[cand.parentBeamIdx];
        beam.v_codeIdx      = parent.v_codeIdx;
        beam.v_codeIdx.push_back(cand.codeIdx);
        beam.v_embSum = parent.v_embSum;
        for (int d = 0; d < D; d++)
        {
            beam.v_embSum[d] += emb[d];
        }
    }
    beam.score = cand.score;
    return beam;
}

// Runs the full T-layer beam search decode for a single request (single h).
//
// v_emb: flat S x T x D embedding table (layer-major: layer, then code, then dim)
// h: input embedding, dim D
// S: number of semantic codes per layer
// T: number of layers
// D: embedding dim
// W: beam width
//
// Returns the final W beams (semantic IDs + scores), sorted best-first.
inline std::vector<Beam> decodeCpu(const std::vector<float>& v_emb,
                                   const std::vector<float>& h,
                                   int                       S,
                                   int                       T,
                                   int                       D,
                                   int                       W)
{
    assert(static_cast<int>(h.size()) == D);
    assert(static_cast<int>(v_emb.size()) == S * T * D);

    std::vector<Beam> v_beam;

    for (int layer = 0; layer < T; layer++)
    {
        std::vector<Candidate> v_candidate;

        if (layer == 0)
        {
            // First layer: score for each code x is just h . a_x.
            for (int x = 0; x < S; x++)
            {
                const float* emb = getEmb(v_emb, S, T, D, layer, x);
                Candidate    cand;
                cand.parentBeamIdx = -1;
                cand.codeIdx       = x;
                cand.score         = dotRaw(h.data(), emb, D);
                v_candidate.push_back(cand);
            }
        }
        else
        {
            // Later layers: for every surviving beam, try every candidate
            // code at this layer. New score contribution is
            // query_t . code_t, where query_t = roundBf16(h + embSum) --
            // embSum being the elementwise sum of all previously chosen
            // embeddings -- matching the GPU decoder's per-layer bf16
            // query rounding (see file header).
            std::vector<float> query(D);
            for (int parentBeamIdx = 0; parentBeamIdx < static_cast<int>(v_beam.size()); parentBeamIdx++)
            {
                const Beam& beam = v_beam[parentBeamIdx];
                for (int d = 0; d < D; d++)
                {
                    query[d] = roundBf16(h[d] + beam.v_embSum[d]);
                }
                for (int x = 0; x < S; x++)
                {
                    const float* emb          = getEmb(v_emb, S, T, D, layer, x);
                    float        newTermScore = dotRaw(query.data(), emb, D);

                    Candidate cand;
                    cand.parentBeamIdx = parentBeamIdx;
                    cand.codeIdx       = x;
                    cand.score         = beam.score + newTermScore;
                    v_candidate.push_back(cand);
                }
            }
        }

        // Top-k (k = W) selection among all candidates produced at this
        // layer. Simple/straightforward: sort descending by score and keep
        // the first W. Ties broken arbitrarily (whatever std::sort gives us).
        std::sort(v_candidate.begin(),
                  v_candidate.end(),
                  [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
        int numToKeep = std::min(W, static_cast<int>(v_candidate.size()));
        v_candidate.resize(numToKeep);

        // Only now (for the W survivors) do we build the full Beam state
        // (code sequence + D-dim embedding sum).
        std::vector<Beam> v_nextBeam;
        v_nextBeam.reserve(v_candidate.size());
        for (const Candidate& cand : v_candidate)
        {
            const float* emb = getEmb(v_emb, S, T, D, layer, cand.codeIdx);
            v_nextBeam.push_back(buildBeam(v_beam, cand, emb, D));
        }
        v_beam = std::move(v_nextBeam);
    }

    return v_beam;
}

} // namespace llm_less_decoder_gr
