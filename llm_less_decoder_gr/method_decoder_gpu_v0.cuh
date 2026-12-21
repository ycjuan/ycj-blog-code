#pragma once

// -----------------------------------------------------------------------------
// GPU decoder, v0.
//
// This is the current (and only) GPU implementation. It does one mat-mat-mul
// per layer -- all surviving beams' queries are stacked into a
// [numQueries x D] matrix and multiplied against the [S x D] embedding
// matrix for that layer -- using cuBLAS's Sgemm (instead of a hand-written
// kernel), and does the top-k entirely on the GPU with thrust::sort_by_key:
//   - keys   = scores (one per (query, candidate code) pair)
//   - values = flat index = query * S + codeIdx
// sorted descending, and only the top W (key, value) pairs are copied back
// to the host. The rest of the beam bookkeeping (building full Beam state
// for the W survivors) stays on the host.
//
// All device buffers (embeddings, query matrix, score/index arrays, thrust's
// sort scratch space) are sized for the worst case (numQueries == W) and
// allocated exactly once, before the per-layer loop. No cudaMalloc/cudaFree
// happens inside the loop -- only memcpys, the gemm, and the sort.
//
// (Batching across requests is a planned future improvement; see
// README.md.)
// -----------------------------------------------------------------------------

#include <algorithm>
#include <cassert>
#include <vector>

#include <cublas_v2.h>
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

#define CHECK_CUBLAS(func)                                                                                             \
    {                                                                                                                  \
        cublasStatus_t status = (func);                                                                                \
        if (status != CUBLAS_STATUS_SUCCESS)                                                                           \
        {                                                                                                              \
            throw std::runtime_error("[llm_less_decoder_gr] cuBLAS call failed at line " + std::to_string(__LINE__));  \
        }                                                                                                              \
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

    const size_t maxNumQueries = static_cast<size_t>(W); // layer 0 only needs 1, but allocate for the max
    const size_t maxN          = maxNumQueries * S;      // max (query, candidate) pairs in one layer

    // ---- One-time allocations (sized for the worst case) ----
    float* d_emb;
    CHECK_CUDA(cudaMalloc(&d_emb, v_emb.size() * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_emb, v_emb.data(), v_emb.size() * sizeof(float), cudaMemcpyHostToDevice));

    float* d_query;
    CHECK_CUDA(cudaMalloc(&d_query, maxNumQueries * D * sizeof(float)));
    float* d_prevScore;
    CHECK_CUDA(cudaMalloc(&d_prevScore, maxNumQueries * sizeof(float)));
    float* d_score;
    CHECK_CUDA(cudaMalloc(&d_score, maxN * sizeof(float)));
    int* d_index;
    CHECK_CUDA(cudaMalloc(&d_index, maxN * sizeof(int)));

    // Reusable host staging buffers (also sized for the worst case) to avoid
    // repeated vector resizes/reallocations across layers.
    std::vector<float> v_query(maxNumQueries * D);
    std::vector<float> v_prevScore(maxNumQueries);
    std::vector<float> v_topScore(maxNumQueries);
    std::vector<int>   v_topIndex(maxNumQueries);

    cublasHandle_t cublasHandle;
    CHECK_CUBLAS(cublasCreate(&cublasHandle));

    // thrust::sort_by_key scratch space, reserved once up front for the
    // worst-case N = W * S.
    StaticThrustAllocator sortAllocator;
    sortAllocator.malloc(maxN * (sizeof(float) + sizeof(int)) + (16u << 20));

    std::vector<Beam> v_beam;

    for (int layer = 0; layer < T; layer++)
    {
        const float* embMatrixHost = v_emb.data() + static_cast<size_t>(layer) * S * D;
        const float* d_embLayer    = d_emb + static_cast<size_t>(layer) * S * D;
        int          numQueries    = (layer == 0) ? 1 : static_cast<int>(v_beam.size());
        size_t       N             = static_cast<size_t>(numQueries) * S;

        // Build the [numQueries x D] query matrix on the host: query = h + embSum.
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
        CHECK_CUDA(cudaMemcpy(d_query,
                              v_query.data(),
                              static_cast<size_t>(numQueries) * D * sizeof(float),
                              cudaMemcpyHostToDevice));

        // d_score (row-major [numQueries x S]) = d_query (row-major
        // [numQueries x D]) * d_embLayer (row-major [S x D])^T.
        //
        // cuBLAS is column-major. A row-major [p x q] buffer is the same
        // memory as a column-major [q x p] buffer holding its transpose, so:
        //   d_embLayer   -> column-major [D x S], i.e. emb^T
        //   d_query      -> column-major [D x numQueries], i.e. query^T
        //   d_score      -> column-major [S x numQueries], i.e. score^T
        // We want score^T = emb * query^T, i.e. column-major
        //   [S x numQueries] = (emb^T)^T [S x D] * query^T [D x numQueries]
        // so op(emb^T) = transpose, op(query^T) = none.
        float alpha = 1.f;
        float beta  = 0.f;
        CHECK_CUBLAS(cublasSgemm(cublasHandle,
                                 CUBLAS_OP_T,
                                 CUBLAS_OP_N,
                                 S,
                                 numQueries,
                                 D,
                                 &alpha,
                                 d_embLayer,
                                 D,
                                 d_query,
                                 D,
                                 &beta,
                                 d_score,
                                 S));

        // Turn per-(query, code) raw match scores into cumulative beam
        // scores (add each query's running beam.score), and fill d_index
        // with the flat index q * S + x, all in one pass on the GPU.
        for (int q = 0; q < numQueries; q++)
        {
            v_prevScore[q] = (layer == 0) ? 0.f : v_beam[q].score;
        }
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

        thrust::sort_by_key(thrust::cuda::par(sortAllocator), d_score, d_score + N, d_index, thrust::greater<float>());

        int numToKeep = std::min(static_cast<int>(N), W);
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

    CHECK_CUBLAS(cublasDestroy(cublasHandle));
    sortAllocator.free();
    CHECK_CUDA(cudaFree(d_emb));
    CHECK_CUDA(cudaFree(d_query));
    CHECK_CUDA(cudaFree(d_prevScore));
    CHECK_CUDA(cudaFree(d_score));
    CHECK_CUDA(cudaFree(d_index));

    return v_beam;
}

} // namespace llm_less_decoder_gr
