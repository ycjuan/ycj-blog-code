#pragma once

// -----------------------------------------------------------------------------
// GPU decoder, v3.
//
// v3 builds on v1 (single mat-mat-mul per layer) and fixes the remaining
// host-side bottleneck: v1 copied the *entire* [numQueries x S] score matrix
// back to the host and did a plain std::sort over all of it (up to W * S
// candidates) to find the top W. For large W/S that sort dominates runtime.
//
// v3 instead does the top-k entirely on the GPU with thrust::sort_by_key:
//   - keys   = scores (one per (query, candidate code) pair)
//   - values = flat index = query * S + codeIdx
// sorted descending, and only the top W (key, value) pairs are copied back
// to the host. The rest of the beam bookkeeping (building full Beam state
// for the W survivors) stays on the host, same as v1.
//
// To avoid thrust internally cudaMalloc'ing scratch space on every sort
// call, we use a StaticThrustAllocator (see util.cuh) that reserves one
// device buffer up front and reuses it across all layers.
//
// (v2 -- batching across requests -- is skipped for now; this file focuses
// on the top-k/sort improvement instead, per the roadmap in README.md.)
// -----------------------------------------------------------------------------

#include <algorithm>
#include <cassert>
#include <vector>

#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform.h>

#include "method_decoder_cpu.cuh" // reuses Beam, Candidate, buildBeam, getEmb
#include "util.cuh"

namespace llm_less_decoder_gr
{

// [numQueries x D] times [S x D]^T -> [numQueries x S] scores.
// Naive: one thread per (query, candidate code) pair, each thread loops over D.
__global__ void kn_matMatMulV3(const float* d_query,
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

// Sorts d_score/d_index (both length N) descending by score, growing
// `allocator`'s buffer and retrying if thrust's scratch-space need exceeds
// what's currently reserved.
inline void sortByScoreDesc(StaticThrustAllocator& allocator, float* d_score, int* d_index, size_t N)
{
    while (true)
    {
        try
        {
            thrust::sort_by_key(thrust::cuda::par(allocator), d_score, d_score + N, d_index, thrust::greater<float>());
            return;
        }
        catch (const std::runtime_error&)
        {
            // Buffer too small for thrust's scratch space -- grow and retry.
            size_t newSize
                = std::max<size_t>(allocator.numBytesAllocated * 2, N * (sizeof(float) + sizeof(int)) + (1u << 20));
            allocator.malloc(newSize);
        }
    }
}

inline std::vector<Beam> decodeGpuV3(const std::vector<float>& v_emb,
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

    // Query / score / index buffers are (re)allocated per layer since
    // numQueries (= number of surviving beams) changes: 1 for layer 0, then
    // up to W. Max possible N (= numQueries * S) across all layers is W * S.
    float* d_query  = nullptr;
    float* d_score  = nullptr;
    int*   d_index  = nullptr;
    size_t queryCap = 0;
    size_t scoreCap = 0; // also covers d_index (same element count)

    // Reserve the thrust scratch-space buffer once; sortByScoreDesc() will
    // grow it on demand the first time it's too small, and it's reused
    // (no further mallocs) for every subsequent sort of the same or smaller size.
    StaticThrustAllocator sortAllocator;
    size_t                maxN = static_cast<size_t>(W) * S;
    sortAllocator.malloc(maxN * (sizeof(float) + sizeof(int)) + (1u << 20));

    std::vector<Beam> v_beam;

    for (int layer = 0; layer < T; layer++)
    {
        const float* embMatrixHost = v_emb.data() + static_cast<size_t>(layer) * S * D;
        int          numQueries    = (layer == 0) ? 1 : static_cast<int>(v_beam.size());
        size_t       N             = static_cast<size_t>(numQueries) * S;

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

        size_t scoreBytes = N * sizeof(float);
        if (scoreBytes > scoreCap)
        {
            if (d_score)
            {
                CHECK_CUDA(cudaFree(d_score));
            }
            if (d_index)
            {
                CHECK_CUDA(cudaFree(d_index));
            }
            CHECK_CUDA(cudaMalloc(&d_score, scoreBytes));
            CHECK_CUDA(cudaMalloc(&d_index, N * sizeof(int)));
            scoreCap = scoreBytes;
        }

        dim3 threadsPerBlock(32, 8);
        dim3 numBlocks((S + threadsPerBlock.x - 1) / threadsPerBlock.x,
                       (numQueries + threadsPerBlock.y - 1) / threadsPerBlock.y);
        kn_matMatMulV3<<<numBlocks, threadsPerBlock>>>(d_query,
                                                       d_emb + static_cast<size_t>(layer) * S * D,
                                                       numQueries,
                                                       S,
                                                       D,
                                                       d_score);
        CHECK_CUDA(cudaGetLastError());

        // Turn per-(query, code) raw match scores into cumulative beam
        // scores (add each query's running beam.score), and fill d_index
        // with the flat index q * S + x, all in one pass on the GPU.
        //
        // We do the "+= prevScore" step with a small host->device broadcast
        // via thrust::transform since numQueries is small (<= W) relative to N.
        {
            std::vector<float> v_prevScore(numQueries);
            for (int q = 0; q < numQueries; q++)
            {
                v_prevScore[q] = (layer == 0) ? 0.f : v_beam[q].score;
            }
            // Reuse d_query's tail space is not safe (different size); just
            // allocate a tiny buffer for prevScore (numQueries is small).
            float* d_prevScore;
            CHECK_CUDA(cudaMalloc(&d_prevScore, numQueries * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_prevScore, v_prevScore.data(), numQueries * sizeof(float), cudaMemcpyHostToDevice));

            thrust::sequence(thrust::device, d_index, d_index + N);
            thrust::transform(thrust::device,
                              thrust::counting_iterator<size_t>(0),
                              thrust::counting_iterator<size_t>(N),
                              d_score,
                              d_score,
                              [=] __device__(size_t flatIdx, float raw)
                              {
                                  int q = static_cast<int>(flatIdx / S);
                                  return raw + d_prevScore[q];
                              });
            CHECK_CUDA(cudaFree(d_prevScore));
        }

        sortByScoreDesc(sortAllocator, d_score, d_index, N);

        int                numToKeep = std::min(static_cast<int>(N), W);
        std::vector<float> v_topScore(numToKeep);
        std::vector<int>   v_topIndex(numToKeep);
        CHECK_CUDA(cudaMemcpy(v_topScore.data(), d_score, numToKeep * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(v_topIndex.data(), d_index, numToKeep * sizeof(int), cudaMemcpyDeviceToHost));

        std::vector<Beam> v_nextBeam;
        v_nextBeam.reserve(numToKeep);
        for (int i = 0; i < numToKeep; i++)
        {
            int       flatIdx = v_topIndex[i];
            Candidate cand;
            cand.parentBeamIdx = (layer == 0) ? -1 : flatIdx / S;
            cand.codeIdx       = flatIdx % S;
            cand.score         = v_topScore[i];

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
    if (d_index)
    {
        CHECK_CUDA(cudaFree(d_index));
    }
    sortAllocator.free();

    return v_beam;
}

} // namespace llm_less_decoder_gr
