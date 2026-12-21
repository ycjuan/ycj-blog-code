#pragma once

// -----------------------------------------------------------------------------
// GPU decoder, v1.
//
// v1 replaces the per-beam vec-mat-mul kernel launches (one query vector x
// S x D embedding matrix per launch) with a single mat-mat-mul per layer:
// all W_prev surviving beams' queries are stacked into a [W_prev x D]
// matrix and multiplied against the [S x D] embedding matrix in one kernel
// launch, producing the full [W_prev x S] score matrix at once.
//
// This removes the W_prev separate kernel-launch + H2D-copy overheads that
// made v0 slow (v0 is no longer kept around as a variant -- a decoder that
// still does one vec-mat-mul per beam isn't worth shipping).
//
// Remaining naive bits, left for later variants:
//   - v2 will batch across requests.
//   - v3 will replace the naive top-k with thrust::sort.
// -----------------------------------------------------------------------------

#include <algorithm>
#include <cassert>
#include <vector>

#include "method_decoder_cpu.cuh" // reuses Beam, Candidate, buildBeam, getEmb
#include "util.cuh"

namespace llm_less_decoder_gr
{

// [numQueries x D] times [S x D]^T -> [numQueries x S] scores.
// Naive: one thread per (query, candidate code) pair, each thread loops over D.
__global__ void kn_matMatMul(const float* d_query,
                             const float* d_embMatrix,
                             int          numQueries,
                             int          S,
                             int          D,
                             float*       d_score)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x; // candidate code index
    int q = blockIdx.y * blockDim.y + threadIdx.y; // query (beam) index
    if (x < S && q < numQueries)
    {
        const float* query = d_query + static_cast<size_t>(q) * D;
        const float* emb   = d_embMatrix + static_cast<size_t>(x) * D;
        float        s     = 0.f;
        for (int d = 0; d < D; d++)
        {
            s += query[d] * emb[d];
        }
        d_score[static_cast<size_t>(q) * S + x] = s;
    }
}

inline std::vector<Beam> decodeGpuV1(const std::vector<float>& v_emb,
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

    // Query / score buffers are (re)allocated per layer since numQueries
    // (= number of surviving beams) changes: 1 for layer 0, then up to W.
    float* d_query = nullptr;
    float* d_score = nullptr;
    size_t queryCap = 0;
    size_t scoreCap = 0;

    std::vector<Beam> v_beam;

    for (int layer = 0; layer < T; layer++)
    {
        const float* embMatrixHost = v_emb.data() + static_cast<size_t>(layer) * S * D;
        int          numQueries    = (layer == 0) ? 1 : static_cast<int>(v_beam.size());

        // Build the [numQueries x D] query matrix on the host: query = h + embSum.
        std::vector<float> v_query(static_cast<size_t>(numQueries) * D);
        if (layer == 0)
        {
            std::copy(h.begin(), h.end(), v_query.begin());
        }
        else
        {
            for (int q = 0; q < numQueries; q++)
            {
                const Beam& beam = v_beam[q];
                for (int d = 0; d < D; d++)
                {
                    v_query[static_cast<size_t>(q) * D + d] = h[d] + beam.v_embSum[d];
                }
            }
        }

        size_t queryBytes = v_query.size() * sizeof(float);
        if (queryBytes > queryCap)
        {
            if (d_query)
            {
                CHECK_CUDA(cudaFree(d_query));
            }
            CHECK_CUDA(cudaMalloc(&d_query, queryBytes));
            queryCap = queryBytes;
        }
        CHECK_CUDA(cudaMemcpy(d_query, v_query.data(), queryBytes, cudaMemcpyHostToDevice));

        size_t scoreBytes = static_cast<size_t>(numQueries) * S * sizeof(float);
        if (scoreBytes > scoreCap)
        {
            if (d_score)
            {
                CHECK_CUDA(cudaFree(d_score));
            }
            CHECK_CUDA(cudaMalloc(&d_score, scoreBytes));
            scoreCap = scoreBytes;
        }

        dim3 threadsPerBlock(32, 8);
        dim3 numBlocks((S + threadsPerBlock.x - 1) / threadsPerBlock.x,
                       (numQueries + threadsPerBlock.y - 1) / threadsPerBlock.y);
        kn_matMatMul<<<numBlocks, threadsPerBlock>>>(d_query,
                                                     d_emb + static_cast<size_t>(layer) * S * D,
                                                     numQueries,
                                                     S,
                                                     D,
                                                     d_score);
        CHECK_CUDA(cudaGetLastError());

        std::vector<float> v_score(static_cast<size_t>(numQueries) * S);
        CHECK_CUDA(cudaMemcpy(v_score.data(), d_score, scoreBytes, cudaMemcpyDeviceToHost));

        std::vector<Candidate> v_candidate;
        v_candidate.reserve(static_cast<size_t>(numQueries) * S);
        for (int q = 0; q < numQueries; q++)
        {
            float prevScore = (layer == 0) ? 0.f : v_beam[q].score;
            for (int x = 0; x < S; x++)
            {
                Candidate cand;
                cand.parentBeamIdx = (layer == 0) ? -1 : q;
                cand.codeIdx       = x;
                cand.score         = prevScore + v_score[static_cast<size_t>(q) * S + x];
                v_candidate.push_back(cand);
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
    if (d_query)
    {
        CHECK_CUDA(cudaFree(d_query));
    }
    if (d_score)
    {
        CHECK_CUDA(cudaFree(d_score));
    }

    return v_beam;
}

} // namespace llm_less_decoder_gr
