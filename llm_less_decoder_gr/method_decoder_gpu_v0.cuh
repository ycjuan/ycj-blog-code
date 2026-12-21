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
// Implemented as a class so that one-time setup -- uploading the embedding
// table and allocating all device buffers -- happens once in the
// constructor, not on every decode() call (and so it's not counted in
// decode()'s timing). decode() itself does no cudaMalloc/cudaFree; it only
// does memcpys, the gemm, and the sort, reusing the buffers sized at
// construction time for the worst case (numQueries == maxW).
//
// (Batching across requests is a planned future improvement; see
// README.md.)
// -----------------------------------------------------------------------------

#include <algorithm>
#include <cassert>
#include <iostream>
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

class GpuDecoderV0
{
public:
    // Uploads the embedding table and allocates all device/host buffers,
    // sized for the worst case (numQueries == maxW). This is the only place
    // that does cudaMalloc -- decode() calls are malloc-free.
    GpuDecoderV0(const std::vector<float>& v_emb, int S, int T, int D, int maxW)
        : v_emb_(v_emb)
        , S_(S)
        , T_(T)
        , D_(D)
        , maxW_(maxW)
    {
        assert(static_cast<int>(v_emb_.size()) == S_ * T_ * D_);

        const size_t maxNumQueries = static_cast<size_t>(maxW_); // layer 0 only needs 1, but allocate for the max
        const size_t maxN          = maxNumQueries * S_;         // max (query, candidate) pairs in one layer

        CHECK_CUDA(cudaMalloc(&d_emb_, v_emb_.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_emb_, v_emb_.data(), v_emb_.size() * sizeof(float), cudaMemcpyHostToDevice));

        CHECK_CUDA(cudaMalloc(&d_query_, maxNumQueries * D_ * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_prevScore_, maxNumQueries * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_score_, maxN * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_index_, maxN * sizeof(int)));

        v_query_.resize(maxNumQueries * D_);
        v_prevScore_.resize(maxNumQueries);
        v_topScore_.resize(maxNumQueries);
        v_topIndex_.resize(maxNumQueries);

        CHECK_CUBLAS(cublasCreate(&cublasHandle_));

        // Scratch space for all thrust calls (sequence, transform,
        // sort_by_key), reserved once up front for the worst-case
        // N = maxW * S so no thrust call ever triggers its own cudaMalloc.
        thrustAllocator_.malloc(maxN * (sizeof(float) + sizeof(int)) + (16u << 20));
    }

    ~GpuDecoderV0()
    {
        cublasDestroy(cublasHandle_);
        thrustAllocator_.free();
        cudaFree(d_emb_);
        cudaFree(d_query_);
        cudaFree(d_prevScore_);
        cudaFree(d_score_);
        cudaFree(d_index_);
    }

    GpuDecoderV0(const GpuDecoderV0&)            = delete;
    GpuDecoderV0& operator=(const GpuDecoderV0&) = delete;

    // Runs the full T-layer beam search decode for a single request (single
    // h). No cudaMalloc/cudaFree happens in here -- all buffers were
    // allocated in the constructor.
    //
    // If printBreakdown is true, prints a breakdown of time spent in each
    // segment, accumulated across all T layers. Each GPU segment is
    // bracketed with a cudaDeviceSynchronize() so the timing reflects
    // actual device work, not just (async) kernel-launch overhead.
    std::vector<Beam> decode(const std::vector<float>& h, int W, bool printBreakdown = true)
    {
        assert(static_cast<int>(h.size()) == D_);
        assert(W <= maxW_);

        int                S = S_, D = D_;
        std::vector<Beam>& v_beam = v_beamScratch_;
        v_beam.clear();

        float msBuildQuery = 0.f, msH2DQuery = 0.f, msGemm = 0.f, msPrevScoreH2D = 0.f, msSequenceTransform = 0.f,
              msSort = 0.f, msD2DTop = 0.f, msBuildBeam = 0.f;
        Timer timer;

        for (int layer = 0; layer < T_; layer++)
        {
            const float* embMatrixHost = v_emb_.data() + static_cast<size_t>(layer) * S * D;
            const float* d_embLayer    = d_emb_ + static_cast<size_t>(layer) * S * D;
            int          numQueries    = (layer == 0) ? 1 : static_cast<int>(v_beam.size());
            size_t       N             = static_cast<size_t>(numQueries) * S;

            // Build the [numQueries x D] query matrix on the host: query = h + embSum.
            timer.tic();
            if (layer == 0)
            {
                std::copy(h.begin(), h.end(), v_query_.begin());
            }
            else
            {
                for (int q = 0; q < numQueries; q++)
                {
                    const Beam& beam = v_beam[q];
                    for (int d = 0; d < D; d++)
                    {
                        v_query_[static_cast<size_t>(q) * D + d] = h[d] + beam.v_embSum[d];
                    }
                }
            }
            msBuildQuery += timer.tocMs();

            timer.tic();
            CHECK_CUDA(cudaMemcpy(d_query_,
                                  v_query_.data(),
                                  static_cast<size_t>(numQueries) * D * sizeof(float),
                                  cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            msH2DQuery += timer.tocMs();

            // d_score_ (row-major [numQueries x S]) = d_query_ (row-major
            // [numQueries x D]) * d_embLayer (row-major [S x D])^T.
            //
            // cuBLAS is column-major. A row-major [p x q] buffer is the same
            // memory as a column-major [q x p] buffer holding its
            // transpose, so:
            //   d_embLayer -> column-major [D x S], i.e. emb^T
            //   d_query_   -> column-major [D x numQueries], i.e. query^T
            //   d_score_   -> column-major [S x numQueries], i.e. score^T
            // We want score^T = emb * query^T, i.e. column-major
            //   [S x numQueries] = (emb^T)^T [S x D] * query^T [D x numQueries]
            // so op(emb^T) = transpose, op(query^T) = none.
            timer.tic();
            float alpha = 1.f;
            float beta  = 0.f;
            CHECK_CUBLAS(cublasSgemm(cublasHandle_,
                                     CUBLAS_OP_T,
                                     CUBLAS_OP_N,
                                     S,
                                     numQueries,
                                     D,
                                     &alpha,
                                     d_embLayer,
                                     D,
                                     d_query_,
                                     D,
                                     &beta,
                                     d_score_,
                                     S));
            CHECK_CUDA(cudaDeviceSynchronize());
            msGemm += timer.tocMs();

            // Turn per-(query, code) raw match scores into cumulative beam
            // scores (add each query's running beam.score), and fill
            // d_index_ with the flat index q * S + x, all in one pass on
            // the GPU.
            timer.tic();
            for (int q = 0; q < numQueries; q++)
            {
                v_prevScore_[q] = (layer == 0) ? 0.f : v_beam[q].score;
            }
            CHECK_CUDA(
                cudaMemcpy(d_prevScore_, v_prevScore_.data(), numQueries * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaDeviceSynchronize());
            msPrevScoreH2D += timer.tocMs();

            timer.tic();
            float* d_prevScore = d_prevScore_;
            thrust::sequence(thrust::cuda::par(thrustAllocator_), d_index_, d_index_ + N);
            thrust::transform(thrust::cuda::par(thrustAllocator_),
                              thrust::counting_iterator<size_t>(0),
                              thrust::counting_iterator<size_t>(N),
                              d_score_,
                              d_score_,
                              [=] __device__(size_t flatIdx, float raw)
                              {
                                  int q = static_cast<int>(flatIdx / S);
                                  return raw + d_prevScore[q];
                              });
            CHECK_CUDA(cudaDeviceSynchronize());
            msSequenceTransform += timer.tocMs();

            timer.tic();
            thrust::sort_by_key(thrust::cuda::par(thrustAllocator_),
                                d_score_,
                                d_score_ + N,
                                d_index_,
                                thrust::greater<float>());
            CHECK_CUDA(cudaDeviceSynchronize());
            msSort += timer.tocMs();

            timer.tic();
            int numToKeep = std::min(static_cast<int>(N), W);
            CHECK_CUDA(cudaMemcpy(v_topScore_.data(), d_score_, numToKeep * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(v_topIndex_.data(), d_index_, numToKeep * sizeof(int), cudaMemcpyDeviceToHost));
            msD2DTop += timer.tocMs();

            timer.tic();
            std::vector<Beam> v_nextBeam;
            v_nextBeam.reserve(numToKeep);
            for (int i = 0; i < numToKeep; i++)
            {
                int       flatIdx = v_topIndex_[i];
                Candidate cand;
                cand.parentBeamIdx = (layer == 0) ? -1 : flatIdx / S;
                cand.codeIdx       = flatIdx % S;
                cand.score         = v_topScore_[i];

                const float* emb = embMatrixHost + static_cast<size_t>(cand.codeIdx) * D;
                v_nextBeam.push_back(buildBeam(v_beam, cand, emb, D));
            }
            v_beam = std::move(v_nextBeam);
            msBuildBeam += timer.tocMs();
        }

        if (printBreakdown)
        {
            std::cout << "  decode() breakdown (summed over " << T_ << " layers):" << std::endl;
            std::cout << "    buildQuery         : " << msBuildQuery << " ms" << std::endl;
            std::cout << "    H2D(query)         : " << msH2DQuery << " ms" << std::endl;
            std::cout << "    gemm               : " << msGemm << " ms" << std::endl;
            std::cout << "    H2D(prevScore)     : " << msPrevScoreH2D << " ms" << std::endl;
            std::cout << "    sequence+transform : " << msSequenceTransform << " ms" << std::endl;
            std::cout << "    sort               : " << msSort << " ms" << std::endl;
            std::cout << "    D2H(top)           : " << msD2DTop << " ms" << std::endl;
            std::cout << "    buildBeam          : " << msBuildBeam << " ms" << std::endl;
        }

        return v_beam;
    }

private:
    std::vector<float> v_emb_;
    int                S_, T_, D_, maxW_;

    float* d_emb_       = nullptr;
    float* d_query_     = nullptr;
    float* d_prevScore_ = nullptr;
    float* d_score_     = nullptr;
    int*   d_index_     = nullptr;

    std::vector<float> v_query_;
    std::vector<float> v_prevScore_;
    std::vector<float> v_topScore_;
    std::vector<int>   v_topIndex_;
    std::vector<Beam>  v_beamScratch_;

    cublasHandle_t        cublasHandle_;
    StaticThrustAllocator thrustAllocator_;
};

} // namespace llm_less_decoder_gr
