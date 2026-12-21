#pragma once

// -----------------------------------------------------------------------------
// GPU decoder, v0 (naive).
//
// v0 improves on exactly one thing relative to the CPU version: the score
// computation against all S candidate embeddings at a layer is done as a
// vector-mat-mul on the GPU (one CUDA kernel launch per surviving beam),
// instead of a CPU loop of scalar dot products.
//
// Everything else is intentionally naive / unoptimized, left for later
// variants:
//   - v1 will aggregate the per-beam vec-mat-muls into a single mat-mat-mul.
//   - v2 will batch across requests.
//   - v3 will replace the naive top-k with thrust::sort.
//
// So in v0: for W_prev surviving beams, we issue W_prev separate kernel
// launches, each computing one query vector against the S x D embedding
// matrix for the current layer (a single vec-mat-mul). Top-k / beam
// maintenance stays on the host, same logic as the CPU version (see
// method_decoder_cpu.cuh's Candidate/buildBeam for why we don't build a
// full D-dim Beam for every candidate before pruning).
// -----------------------------------------------------------------------------

#include <algorithm>
#include <cassert>
#include <vector>

#include "method_decoder_cpu.cuh" // reuses Beam, Candidate, buildBeam, getEmb
#include "util.cuh"

namespace llm_less_decoder_gr
{

// One query vector (dim D) times one S x D embedding matrix -> S scores.
// Naive: one thread per candidate code, each thread loops over D.
__global__ void kn_vecMatMul(const float* d_query, const float* d_embMatrix, int S, int D, float* d_score)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < S)
    {
        const float* emb = d_embMatrix + static_cast<size_t>(x) * D;
        float        s   = 0.f;
        for (int d = 0; d < D; d++)
        {
            s += d_query[d] * emb[d];
        }
        d_score[x] = s;
    }
}

inline std::vector<Beam> decodeGpuV0(const std::vector<float>& v_emb,
                                     const std::vector<float>& h,
                                     int                       S,
                                     int                       T,
                                     int                       D,
                                     int                       W)
{
    assert(static_cast<int>(h.size()) == D);
    assert(static_cast<int>(v_emb.size()) == S * T * D);

    float* d_emb;
    CHECK_CUDA(cudaMalloc(&d_emb, v_emb.size() * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_emb, v_emb.data(), v_emb.size() * sizeof(float), cudaMemcpyHostToDevice));

    float* d_query;
    CHECK_CUDA(cudaMalloc(&d_query, D * sizeof(float)));
    float* d_score;
    CHECK_CUDA(cudaMalloc(&d_score, S * sizeof(float)));

    int threadsPerBlock = 128;
    int numBlocks       = (S + threadsPerBlock - 1) / threadsPerBlock;

    std::vector<Beam>  v_beam;
    std::vector<float> v_score(S);

    for (int layer = 0; layer < T; layer++)
    {
        std::vector<Candidate> v_candidate;
        const float*           embMatrixHost = v_emb.data() + static_cast<size_t>(layer) * S * D;

        if (layer == 0)
        {
            // Single "virtual" empty-prefix beam: query is just h.
            CHECK_CUDA(cudaMemcpy(d_query, h.data(), D * sizeof(float), cudaMemcpyHostToDevice));
            kn_vecMatMul<<<numBlocks, threadsPerBlock>>>(d_query,
                                                         d_emb + static_cast<size_t>(layer) * S * D,
                                                         S,
                                                         D,
                                                         d_score);
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaMemcpy(v_score.data(), d_score, S * sizeof(float), cudaMemcpyDeviceToHost));

            for (int x = 0; x < S; x++)
            {
                Candidate cand;
                cand.parentBeamIdx = -1;
                cand.codeIdx       = x;
                cand.score         = v_score[x];
                v_candidate.push_back(cand);
            }
        }
        else
        {
            std::vector<float> v_query(D);
            for (int parentBeamIdx = 0; parentBeamIdx < static_cast<int>(v_beam.size()); parentBeamIdx++)
            {
                const Beam& beam = v_beam[parentBeamIdx];
                // query = h + embSum (elementwise), so that query . emb_x =
                // h.emb_x + embSum.emb_x in one vec-mat-mul.
                for (int d = 0; d < D; d++)
                {
                    v_query[d] = h[d] + beam.v_embSum[d];
                }
                CHECK_CUDA(cudaMemcpy(d_query, v_query.data(), D * sizeof(float), cudaMemcpyHostToDevice));
                kn_vecMatMul<<<numBlocks, threadsPerBlock>>>(d_query,
                                                             d_emb + static_cast<size_t>(layer) * S * D,
                                                             S,
                                                             D,
                                                             d_score);
                CHECK_CUDA(cudaGetLastError());
                CHECK_CUDA(cudaMemcpy(v_score.data(), d_score, S * sizeof(float), cudaMemcpyDeviceToHost));

                for (int x = 0; x < S; x++)
                {
                    Candidate cand;
                    cand.parentBeamIdx = parentBeamIdx;
                    cand.codeIdx       = x;
                    cand.score         = beam.score + v_score[x];
                    v_candidate.push_back(cand);
                }
            }
        }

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
            const float* emb = embMatrixHost + static_cast<size_t>(cand.codeIdx) * D;
            v_nextBeam.push_back(buildBeam(v_beam, cand, emb, D));
        }
        v_beam = std::move(v_nextBeam);
    }

    CHECK_CUDA(cudaFree(d_emb));
    CHECK_CUDA(cudaFree(d_query));
    CHECK_CUDA(cudaFree(d_score));

    return v_beam;
}

} // namespace llm_less_decoder_gr
