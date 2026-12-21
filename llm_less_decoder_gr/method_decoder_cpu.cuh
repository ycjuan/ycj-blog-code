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
// -----------------------------------------------------------------------------

#include <algorithm>
#include <cassert>
#include <vector>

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
        std::vector<Beam> v_candidate;

        if (layer == 0)
        {
            // First layer: score for each code x is just h . a_x.
            for (int x = 0; x < S; x++)
            {
                const float* emb = getEmb(v_emb, S, T, D, layer, x);
                Beam         cand;
                cand.v_codeIdx = { x };
                cand.score     = dotRaw(h.data(), emb, D);
                cand.v_embSum.assign(emb, emb + D);
                v_candidate.push_back(std::move(cand));
            }
        }
        else
        {
            // Later layers: for every surviving beam, try every candidate
            // code at this layer. New score contribution is:
            //   h . code_t  +  sum_{prev layers} (prev_code . code_t)
            // The second term is exactly dot(beam.v_embSum, code_t_emb)
            // since v_embSum is the elementwise sum of all previously chosen
            // embeddings.
            for (const Beam& beam : v_beam)
            {
                for (int x = 0; x < S; x++)
                {
                    const float* emb          = getEmb(v_emb, S, T, D, layer, x);
                    float        newTermScore = dotRaw(h.data(), emb, D) + dotRaw(beam.v_embSum.data(), emb, D);

                    Beam cand;
                    cand.v_codeIdx = beam.v_codeIdx;
                    cand.v_codeIdx.push_back(x);
                    cand.score    = beam.score + newTermScore;
                    cand.v_embSum = beam.v_embSum;
                    for (int d = 0; d < D; d++)
                    {
                        cand.v_embSum[d] += emb[d];
                    }
                    v_candidate.push_back(std::move(cand));
                }
            }
        }

        // Top-k (k = W) selection among all candidates produced at this
        // layer. Simple/straightforward: sort descending by score and keep
        // the first W. Ties broken arbitrarily (whatever std::sort gives us).
        std::sort(v_candidate.begin(),
                  v_candidate.end(),
                  [](const Beam& a, const Beam& b) { return a.score > b.score; });
        int numToKeep = std::min(W, static_cast<int>(v_candidate.size()));
        v_candidate.resize(numToKeep);

        v_beam = std::move(v_candidate);
    }

    return v_beam;
}

} // namespace llm_less_decoder_gr
