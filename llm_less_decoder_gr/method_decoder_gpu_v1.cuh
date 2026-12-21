#pragma once

// -----------------------------------------------------------------------------
// GPU decoder, v1 -- "true batching".
//
// GpuDecoderV0's concurrency story (see method_decoder_gpu_v0.cuh) fires one
// independent decodeAsync() per request onto its own CUDA stream/buffer, so
// unrelated requests' GPU work *can* overlap -- but each request still does
// its own gemm, its own sort, etc. Benchmarks showed this only helps QPS
// when a single request is too small to saturate the GPU; for a
// GPU-saturating request size, N streams of 1-request-each work gave no QPS
// uplift at all, because the bottleneck is raw compute/memory throughput,
// not scheduling.
//
// GpuDecoderV1 instead does *true batching*: B requests' queries are stacked
// into a single gemm (and single top-k, single gather, etc per layer),
// trading no-extra-work overlap for actually fusing B requests' work into
// fewer, bigger GPU calls. This amortizes per-call launch/sync overhead over
// B requests, and gives the GPU bigger matmuls to schedule efficiently.
//
// Request batchSize is fixed at construction time (all device buffers are
// allocated once for exactly that batch size x maxW). All requests in a
// batch share the same W (per-call) and the same T/D/S/maxW; the beam
// search runs all B requests' layers in lockstep.
//
// Row layout: at layer L, row r (r in [0, batchSize * numQueriesPerBatch))
// belongs to batch index r / numQueriesPerBatch, local within-batch query
// index r % numQueriesPerBatch -- i.e. all of one request's rows are
// contiguous, batches are stacked one after another. This means:
//   - the gemm (and buildQuery, score+prevScore accumulation) are plain,
//     unmodified "flatten all rows into one big matrix" -- no batch-aware
//     logic needed there at all, since they only ever look at a row's own
//     data.
//   - top-k must stay batch-local (each request's top-W must come only from
//     its own S candidates, not mixed with other requests' candidates), so
//     it's done as batchSize separate calls into sortTopK(), each over its
//     own contiguous [b * numQueriesPerBatch * S, (b+1) * numQueriesPerBatch
//     * S) sub-range of the shared d_score/d_index arrays (in place, same
//     as GpuDecoderV0). This is still "batched" in the sense that it reuses
//     one pre-sized scratch buffer and one stream, but it is B separate
//     sort calls, not a single fused segmented sort -- a possible future
//     improvement.
//   - the parentBeamIdx/codeIdx decode step (kn_decodeFlatIndex) is
//     unmodified: it only decodes a *local* flat index (query * S + code,
//     local to the owning batch's S-wide segment) which sortTopK already
//     produced correctly per-segment.
//   - the embSum/history gather step does need to know each row's batch
//     index (to index into the right batch's previous-layer embSum/history),
//     so it uses batch-aware kernels (kn_buildQueryBatched,
//     kn_gatherEmbSumBatched, kn_gatherHistoryBatched below).
//
// Scope: this first cut only implements the plain recompute-every-layer
// (gemm) scoring path -- not GpuDecoderV0's precomputed-pairDot path -- to
// keep the batched rewrite focused. See README.md for batched QPS results
// vs GpuDecoderV0.
// -----------------------------------------------------------------------------

#include <algorithm>
#include <cassert>
#include <iostream>
#include <vector>

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform.h>

#include "method_decoder_cpu.cuh"    // reuses Beam (for the final returned result only)
#include "method_decoder_gpu_v0.cuh" // reuses CHECK_CUBLAS, pairIndex(), AboveThreshold (same macros/helpers)
#include "util.cuh"

namespace llm_less_decoder_gr
{

// query[r * D + d] = bf16(h[batchIdx(r)][d] + embSum[r * D + d]), for row r
// in [0, batchSize * numQueriesPerBatch). batchIdx(r) = r / numQueriesPerBatch.
__global__ void kn_buildQueryBatched(const float*   d_h,
                                     const float*   d_embSum,
                                     int            batchSize,
                                     int            numQueriesPerBatch,
                                     int            D,
                                     __nv_bfloat16* d_query)
{
    int d       = blockIdx.x * blockDim.x + threadIdx.x;
    int r       = blockIdx.y * blockDim.y + threadIdx.y;
    int numRows = batchSize * numQueriesPerBatch;
    if (d < D && r < numRows)
    {
        int b = r / numQueriesPerBatch;
        d_query[static_cast<size_t>(r) * D + d]
            = __float2bfloat16(d_h[static_cast<size_t>(b) * D + d] + d_embSum[static_cast<size_t>(r) * D + d]);
    }
}

// embSumNext[r] = embSumPrev[batchIdx(r) * numQueriesPrevPerBatch + parentBeamIdx[r]] + embLayer[codeIdx[r]],
// for r in [0, batchSize * numToKeepPerBatch). batchIdx(r) = r / numToKeepPerBatch.
__global__ void kn_gatherEmbSumBatched(const int*   d_parentBeamIdx,
                                       const int*   d_codeIdx,
                                       const float* d_embSumPrev,
                                       const float* d_embLayer,
                                       int          batchSize,
                                       int          numToKeepPerBatch,
                                       int          numQueriesPrevPerBatch,
                                       int          D,
                                       float*       d_embSumNext)
{
    int d       = blockIdx.x * blockDim.x + threadIdx.x;
    int r       = blockIdx.y * blockDim.y + threadIdx.y;
    int numRows = batchSize * numToKeepPerBatch;
    if (d < D && r < numRows)
    {
        int    b       = r / numToKeepPerBatch;
        int    parent  = d_parentBeamIdx[r];
        int    code    = d_codeIdx[r];
        size_t prevRow = static_cast<size_t>(b) * numQueriesPrevPerBatch + parent;
        d_embSumNext[static_cast<size_t>(r) * D + d]
            = d_embSumPrev[prevRow * D + d] + d_embLayer[static_cast<size_t>(code) * D + d];
    }
}

// histNext[r] = histPrev[batchIdx(r) * numQueriesPrevPerBatch + parentBeamIdx[r]][0 .. layer) followed by
// codeIdx[r] at index `layer`, for r in [0, batchSize * numToKeepPerBatch).
__global__ void kn_gatherHistoryBatched(const int* d_parentBeamIdx,
                                        const int* d_codeIdx,
                                        const int* d_histPrev,
                                        int        batchSize,
                                        int        numToKeepPerBatch,
                                        int        numQueriesPrevPerBatch,
                                        int        T,
                                        int        layer,
                                        int*       d_histNext)
{
    int r       = blockIdx.x * blockDim.x + threadIdx.x;
    int numRows = batchSize * numToKeepPerBatch;
    if (r < numRows)
    {
        int    b       = r / numToKeepPerBatch;
        int    parent  = d_parentBeamIdx[r];
        size_t prevRow = static_cast<size_t>(b) * numQueriesPrevPerBatch + parent;
        for (int i = 0; i < layer; i++)
        {
            d_histNext[static_cast<size_t>(r) * T + i] = d_histPrev[prevRow * T + i];
        }
        d_histNext[static_cast<size_t>(r) * T + layer] = d_codeIdx[r];
    }
}

// Shared across GpuDecoderV0 and GpuDecoderV1:
//   kn_decodeFlatIndex, kn_sampleScores, AboveThreshold, pairIndex(),
//   CHECK_CUBLAS -- all declared in method_decoder_gpu_v0.cuh and reused
//   as-is here (they only ever operate on a *local*, within-segment flat
//   index/row, so they need no batch-aware variant).

class GpuDecoderV1
{
public:
    // Allocates all device/host buffers once, sized for exactly
    // `batchSize` requests x maxW beams each. decode() always processes a
    // full batch of batchSize requests together (true batching); there is
    // no support for a partial/ragged batch in this first cut -- callers
    // must accumulate batchSize requests before calling decode().
    GpuDecoderV1(const std::vector<float>& v_emb, int S, int T, int D, int maxW, int batchSize)
        : S_(S)
        , T_(T)
        , D_(D)
        , maxW_(maxW)
        , batchSize_(batchSize)
    {
        assert(static_cast<int>(v_emb.size()) == S_ * T_ * D_);
        assert(batchSize_ >= 1);

        CHECK_CUDA(cudaMalloc(&d_emb_, v_emb.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_emb_, v_emb.data(), v_emb.size() * sizeof(float), cudaMemcpyHostToDevice));
        {
            std::vector<__nv_bfloat16> v_embBf16(v_emb.size());
            for (size_t i = 0; i < v_emb.size(); i++)
            {
                v_embBf16[i] = __float2bfloat16(v_emb[i]);
            }
            CHECK_CUDA(cudaMalloc(&d_embBf16_, v_embBf16.size() * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMemcpy(d_embBf16_,
                                  v_embBf16.data(),
                                  v_embBf16.size() * sizeof(__nv_bfloat16),
                                  cudaMemcpyHostToDevice));
        }

        CHECK_CUDA(cudaStreamCreate(&stream_));
        CHECK_CUBLAS(cublasCreate(&cublasHandle_));
        CHECK_CUBLAS(cublasSetStream(cublasHandle_, stream_));

        const size_t maxNumRows = static_cast<size_t>(batchSize_) * maxW_; // worst case: every batch at full width W
        const size_t maxSegmentN
            = static_cast<size_t>(maxW_) * S_;    // one batch segment's worst-case (query, code) pairs
        const size_t maxTotalN = maxNumRows * S_; // all batches' worst-case (query, code) pairs

        CHECK_CUDA(cudaMalloc(&d_h_, static_cast<size_t>(batchSize_) * D_ * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_query_, maxNumRows * D_ * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_prevScore_, maxNumRows * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_score_, maxTotalN * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_index_, maxTotalN * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_parentBeamIdx_, maxNumRows * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_codeIdx_, maxNumRows * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_embSumA_, maxNumRows * D_ * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_embSumB_, maxNumRows * D_ * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_histA_, maxNumRows * T_ * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_histB_, maxNumRows * T_ * sizeof(int)));

        // Sampling-based top-k scratch is sized per-segment (not per
        // whole-batch), since segments are processed one at a time in a
        // loop and reuse the same scratch.
        CHECK_CUDA(cudaMalloc(&d_filteredScore_, maxSegmentN * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_filteredIndex_, maxSegmentN * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_randomIndices_, kNumToSample_ * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_sampledScores_, kNumToSample_ * sizeof(float)));
        {
            std::default_random_engine         generator;
            std::uniform_int_distribution<int> distribution(0, static_cast<int>(maxSegmentN) - 1);
            std::vector<int>                   v_randomIndices(kNumToSample_);
            for (int i = 0; i < kNumToSample_; i++)
            {
                v_randomIndices[i] = distribution(generator);
            }
            CHECK_CUDA(cudaMemcpy(d_randomIndices_,
                                  v_randomIndices.data(),
                                  kNumToSample_ * sizeof(int),
                                  cudaMemcpyHostToDevice));
        }

        CHECK_CUDA(cudaMallocHost(&h_h_, static_cast<size_t>(batchSize_) * D_ * sizeof(float)));
        CHECK_CUDA(cudaMallocHost(&h_topScore_, maxNumRows * sizeof(float)));
        CHECK_CUDA(cudaMallocHost(&h_hist_, maxNumRows * T_ * sizeof(int)));

        thrustAllocator_.malloc(maxTotalN * (sizeof(float) + sizeof(int)) * 2 + (16u << 20));
    }

    ~GpuDecoderV1()
    {
        thrustAllocator_.free();
        cublasDestroy(cublasHandle_);
        cudaStreamDestroy(stream_);
        cudaFree(d_emb_);
        cudaFree(d_embBf16_);
        cudaFree(d_h_);
        cudaFree(d_query_);
        cudaFree(d_prevScore_);
        cudaFree(d_score_);
        cudaFree(d_index_);
        cudaFree(d_parentBeamIdx_);
        cudaFree(d_codeIdx_);
        cudaFree(d_embSumA_);
        cudaFree(d_embSumB_);
        cudaFree(d_histA_);
        cudaFree(d_histB_);
        cudaFree(d_filteredScore_);
        cudaFree(d_filteredIndex_);
        cudaFree(d_randomIndices_);
        cudaFree(d_sampledScores_);
        cudaFreeHost(h_h_);
        cudaFreeHost(h_topScore_);
        cudaFreeHost(h_hist_);
    }

    GpuDecoderV1(const GpuDecoderV1&)            = delete;
    GpuDecoderV1& operator=(const GpuDecoderV1&) = delete;

    int batchSize() const { return batchSize_; }

    // Runs the full T-layer beam search for exactly batchSize_ requests at
    // once (v_h.size() must == batchSize_), stacking every request's
    // queries into one gemm (and other per-layer ops) per layer. Blocks
    // until done and returns one std::vector<Beam> per request, in the
    // same order as v_h.
    std::vector<std::vector<Beam>> decode(const std::vector<std::vector<float>>& v_h, int W)
    {
        assert(static_cast<int>(v_h.size()) == batchSize_);
        assert(W <= maxW_);
        int S = S_, D = D_, B = batchSize_;

        for (int b = 0; b < B; b++)
        {
            assert(static_cast<int>(v_h[b].size()) == D);
            std::copy(v_h[b].begin(), v_h[b].end(), h_h_ + static_cast<size_t>(b) * D);
        }
        CHECK_CUDA(
            cudaMemcpyAsync(d_h_, h_h_, static_cast<size_t>(B) * D * sizeof(float), cudaMemcpyHostToDevice, stream_));
        // embSum of the (virtual) empty beam at layer 0 is all zeros for every batch's row 0.
        CHECK_CUDA(cudaMemsetAsync(d_embSumA_, 0, static_cast<size_t>(B) * D * sizeof(float), stream_));

        float* d_embSumCur  = d_embSumA_;
        float* d_embSumNext = d_embSumB_;
        int*   d_histCur    = d_histA_;
        int*   d_histNext   = d_histB_;

        int numToKeepPerBatch = 1; // per-batch surviving beams after the previous layer (1 virtual beam before layer 0)

        for (int layer = 0; layer < T_; layer++)
        {
            const float*         d_embLayer         = d_emb_ + static_cast<size_t>(layer) * S * D;
            const __nv_bfloat16* d_embLayerBf16     = d_embBf16_ + static_cast<size_t>(layer) * S * D;
            int                  numQueriesPerBatch = numToKeepPerBatch;
            int                  numRows            = B * numQueriesPerBatch;
            size_t segmentN = static_cast<size_t>(numQueriesPerBatch) * S; // per-batch (query, code) pairs
            size_t totalN   = static_cast<size_t>(numRows) * S;            // all batches combined

            // Build the [numRows x D] stacked query matrix across all B batches in one kernel.
            dim3 blockQ(32, 8);
            dim3 gridQ((D + blockQ.x - 1) / blockQ.x, (numRows + blockQ.y - 1) / blockQ.y);
            kn_buildQueryBatched<<<gridQ, blockQ, 0, stream_>>>(d_h_, d_embSumCur, B, numQueriesPerBatch, D, d_query_);

            // One gemm across all B batches' rows: d_score (row-major [numRows x S]) = d_query (row-major
            // [numRows x D]) * d_embLayerBf16 (row-major [S x D])^T. Same row-major-via-column-major trick as
            // GpuDecoderV0 (see its decodeAsync() comment).
            float alpha = 1.f;
            float beta  = 0.f;
            CHECK_CUBLAS(cublasGemmEx(cublasHandle_,
                                      CUBLAS_OP_T,
                                      CUBLAS_OP_N,
                                      S,
                                      numRows,
                                      D,
                                      &alpha,
                                      d_embLayerBf16,
                                      CUDA_R_16BF,
                                      D,
                                      d_query_,
                                      CUDA_R_16BF,
                                      D,
                                      &beta,
                                      d_score_,
                                      CUDA_R_32F,
                                      S,
                                      CUBLAS_COMPUTE_32F,
                                      CUBLAS_GEMM_DEFAULT));

            // Turn raw match scores into cumulative beam scores (+= prevScore[row]) and fill d_index with the
            // *local-to-segment* flat index (globalFlatIdx % segmentN) -- i.e. localQueryIdx * S + code, local to
            // the owning batch's own S-wide block. This must stay local (not the plain global flat index used by
            // GpuDecoderV0's single-batch case) since kn_decodeFlatIndex below decodes idx/S as a *local*
            // parentBeamIdx in [0, numQueriesPerBatch), which kn_gatherEmbSumBatched/kn_gatherHistoryBatched then
            // offset by the owning batch's own row base -- using a global index here would double-count that
            // offset for every batch after the first.
            auto   policy      = thrust::cuda::par(thrustAllocator_).on(stream_);
            float* d_prevScore = d_prevScore_;
            int    segmentNInt = static_cast<int>(segmentN);
            thrust::transform(policy,
                              thrust::counting_iterator<size_t>(0),
                              thrust::counting_iterator<size_t>(totalN),
                              d_index_,
                              [=] __device__(size_t flatIdx) { return static_cast<int>(flatIdx % segmentNInt); });
            thrust::transform(policy,
                              thrust::counting_iterator<size_t>(0),
                              thrust::counting_iterator<size_t>(totalN),
                              d_score_,
                              d_score_,
                              [=] __device__(size_t flatIdx, float raw)
                              {
                                  int row = static_cast<int>(flatIdx / S);
                                  return raw + (layer == 0 ? 0.f : d_prevScore[row]);
                              });

            numToKeepPerBatch = std::min(static_cast<int>(segmentN), W);
            int numToKeepRows = B * numToKeepPerBatch;

            // Top-k must stay batch-local: each batch's top numToKeepPerBatch can only come from its own
            // numQueriesPerBatch * S candidates, so we sort each batch's contiguous segment separately (in
            // place), reusing one pre-sized scratch buffer across the B calls.
            for (int b = 0; b < B; b++)
            {
                size_t offset = static_cast<size_t>(b) * segmentN;
                sortTopK(d_score_ + offset, d_index_ + offset, segmentN, numToKeepPerBatch);
            }

            // Decode every kept row's local flat index into (parentBeamIdx, codeIdx) -- unmodified from
            // GpuDecoderV0, since parentBeamIdx/codeIdx are local to the owning batch's segment already. Rows
            // for kept beams are not contiguous across batches post-sort-in-place (each batch's top
            // numToKeepPerBatch sit at the front of its own segment, not the front of the whole array), so we
            // gather them batch-by-batch into the dense [B * numToKeepPerBatch] arrays used below.
            dim3 block1D(256);
            for (int b = 0; b < B; b++)
            {
                size_t srcOffset = static_cast<size_t>(b) * segmentN;
                size_t dstOffset = static_cast<size_t>(b) * numToKeepPerBatch;
                dim3   grid1D((numToKeepPerBatch + block1D.x - 1) / block1D.x);
                kn_decodeFlatIndex<<<grid1D, block1D, 0, stream_>>>(d_index_ + srcOffset,
                                                                    numToKeepPerBatch,
                                                                    S,
                                                                    d_parentBeamIdx_ + dstOffset,
                                                                    d_codeIdx_ + dstOffset);
                CHECK_CUDA(cudaMemcpyAsync(d_prevScore_ + dstOffset,
                                           d_score_ + srcOffset,
                                           numToKeepPerBatch * sizeof(float),
                                           cudaMemcpyDeviceToDevice,
                                           stream_));
            }

            // Update embSum and the code-index history for all B * numToKeepPerBatch survivors, batch-aware
            // (each row's parentBeamIdx is local to its own batch's previous-layer segment).
            dim3 blockG(32, 8);
            dim3 gridG((D + blockG.x - 1) / blockG.x, (numToKeepRows + blockG.y - 1) / blockG.y);
            kn_gatherEmbSumBatched<<<gridG, blockG, 0, stream_>>>(d_parentBeamIdx_,
                                                                  d_codeIdx_,
                                                                  d_embSumCur,
                                                                  d_embLayer,
                                                                  B,
                                                                  numToKeepPerBatch,
                                                                  numQueriesPerBatch,
                                                                  D,
                                                                  d_embSumNext);
            dim3 grid1DRows((numToKeepRows + block1D.x - 1) / block1D.x);
            kn_gatherHistoryBatched<<<grid1DRows, block1D, 0, stream_>>>(d_parentBeamIdx_,
                                                                         d_codeIdx_,
                                                                         d_histCur,
                                                                         B,
                                                                         numToKeepPerBatch,
                                                                         numQueriesPerBatch,
                                                                         T_,
                                                                         layer,
                                                                         d_histNext);

            std::swap(d_embSumCur, d_embSumNext);
            std::swap(d_histCur, d_histNext);
        }

        int numToKeepRows = B * numToKeepPerBatch;
        CHECK_CUDA(
            cudaMemcpyAsync(h_topScore_, d_prevScore_, numToKeepRows * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CHECK_CUDA(cudaMemcpyAsync(h_hist_,
                                   d_histCur,
                                   static_cast<size_t>(numToKeepRows) * T_ * sizeof(int),
                                   cudaMemcpyDeviceToHost,
                                   stream_));
        CHECK_CUDA(cudaStreamSynchronize(stream_));

        std::vector<std::vector<Beam>> v_result(B);
        for (int b = 0; b < B; b++)
        {
            v_result[b].reserve(numToKeepPerBatch);
            for (int i = 0; i < numToKeepPerBatch; i++)
            {
                size_t row = static_cast<size_t>(b) * numToKeepPerBatch + i;
                Beam   beam;
                beam.score = h_topScore_[row];
                beam.v_codeIdx.assign(h_hist_ + row * T_, h_hist_ + row * T_ + T_);
                v_result[b].push_back(std::move(beam));
            }
        }
        return v_result;
    }

private:
    // Same exact/sampling-based top-k strategy as GpuDecoderV0::sortTopK,
    // operating on one batch's contiguous segment (d_segScore/d_segIndex,
    // length segN) at a time, reusing this decoder's shared scratch
    // buffers (safe since batches are processed one at a time, not
    // concurrently, within a single decode() call).
    void sortTopK(float* d_segScore, int* d_segIndex, size_t segN, int numToKeep)
    {
        auto policy = thrust::cuda::par(thrustAllocator_).on(stream_);

        if (static_cast<long long>(segN) <= kSamplingThreshold_)
        {
            thrust::sort_by_key(policy, d_segScore, d_segScore + segN, d_segIndex, thrust::greater<float>());
            return;
        }

        int  numToSample = std::min(static_cast<int>(segN), kNumToSample_);
        dim3 block1D(256);
        dim3 gridSample((numToSample + block1D.x - 1) / block1D.x);
        kn_sampleScores<<<gridSample, block1D, 0, stream_>>>(d_segScore,
                                                             numToSample,
                                                             d_randomIndices_,
                                                             static_cast<int>(segN),
                                                             d_sampledScores_);
        thrust::sort(policy, d_sampledScores_, d_sampledScores_ + numToSample, thrust::greater<float>());

        int targetSampleIdx
            = static_cast<int>(numToSample * (numToKeep / static_cast<float>(segN)) * (1.f + kOverSamplingRatio_));
        targetSampleIdx = std::min(std::max(targetSampleIdx, 0), numToSample - 1);
        float threshold;
        CHECK_CUDA(cudaMemcpyAsync(&threshold,
                                   d_sampledScores_ + targetSampleIdx,
                                   sizeof(float),
                                   cudaMemcpyDeviceToHost,
                                   stream_));
        CHECK_CUDA(cudaStreamSynchronize(stream_));

        auto d_scoreIndexZipBegin = thrust::make_zip_iterator(thrust::make_tuple(d_segScore, d_segIndex));
        auto d_filteredZipBegin   = thrust::make_zip_iterator(thrust::make_tuple(d_filteredScore_, d_filteredIndex_));
        auto d_filteredZipEnd     = thrust::copy_if(policy,
                                                d_scoreIndexZipBegin,
                                                d_scoreIndexZipBegin + segN,
                                                d_filteredZipBegin,
                                                AboveThreshold(threshold));
        int  numFiltered = static_cast<int>(thrust::get<0>(d_filteredZipEnd.get_iterator_tuple()) - d_filteredScore_);

        if (numFiltered < numToKeep)
        {
            thrust::sort_by_key(policy, d_segScore, d_segScore + segN, d_segIndex, thrust::greater<float>());
            return;
        }

        thrust::sort_by_key(policy,
                            d_filteredScore_,
                            d_filteredScore_ + numFiltered,
                            d_filteredIndex_,
                            thrust::greater<float>());
        CHECK_CUDA(cudaMemcpyAsync(d_segScore,
                                   d_filteredScore_,
                                   numToKeep * sizeof(float),
                                   cudaMemcpyDeviceToDevice,
                                   stream_));
        CHECK_CUDA(
            cudaMemcpyAsync(d_segIndex, d_filteredIndex_, numToKeep * sizeof(int), cudaMemcpyDeviceToDevice, stream_));
    }

    int S_, T_, D_, maxW_, batchSize_;

    static constexpr long long kSamplingThreshold_ = 2'000'000;
    static constexpr int       kNumToSample_       = 10000;
    static constexpr float     kOverSamplingRatio_ = 1.0f;

    cudaStream_t          stream_;
    cublasHandle_t        cublasHandle_;
    StaticThrustAllocator thrustAllocator_;

    float*         d_emb_     = nullptr;
    __nv_bfloat16* d_embBf16_ = nullptr;

    float*         d_h_             = nullptr;
    __nv_bfloat16* d_query_         = nullptr;
    float*         d_prevScore_     = nullptr;
    float*         d_score_         = nullptr;
    int*           d_index_         = nullptr;
    int*           d_parentBeamIdx_ = nullptr;
    int*           d_codeIdx_       = nullptr;
    float*         d_embSumA_       = nullptr;
    float*         d_embSumB_       = nullptr;
    int*           d_histA_         = nullptr;
    int*           d_histB_         = nullptr;
    float*         d_filteredScore_ = nullptr;
    int*           d_filteredIndex_ = nullptr;
    int*           d_randomIndices_ = nullptr;
    float*         d_sampledScores_ = nullptr;

    float* h_h_        = nullptr; // pinned
    float* h_topScore_ = nullptr; // pinned
    int*   h_hist_     = nullptr; // pinned
};

} // namespace llm_less_decoder_gr
