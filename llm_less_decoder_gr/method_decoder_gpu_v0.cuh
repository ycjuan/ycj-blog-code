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
// sorted descending.
//
// All beam state (the running embedding sum embSum, and the chosen-code
// history) lives entirely on the GPU across layers -- not just the top-k
// itself. Building the next layer's query (h + embSum) and updating
// embSum/history for the W survivors both happen via small device kernels,
// indexed by the (parentBeamIdx, codeIdx) pairs decoded from the sorted
// flat index -- no host round-trip, no host-side Beam bookkeeping during
// the layer loop. The only real host<->device traffic per decode() call is:
//   - H2D: h (D floats), once.
//   - D2H: final scores + code-index history (W * (T+1) numbers), once.
//
// Top-k itself uses one of two strategies depending on N = numQueries * S
// (the number of (query, candidate code) pairs to pick the top W from),
// see sortTopK() below:
//   - N <= kSamplingThreshold_: exact thrust::sort_by_key over everything.
//     Cheap enough when N is small (e.g. layer 0, or early layers before
//     the beam has widened to W), and exact.
//   - N >  kSamplingThreshold_: approximate sampling-based top-k (ported
//     from topk/topk_gpu_sampling.cuh): sample a small subset of scores,
//     sort just that subset to estimate a score threshold around the
//     desired percentile (with oversampling for safety margin), filter the
//     full N down to only candidates above that threshold
//     (thrust::copy_if), and sort only the (much smaller) filtered set.
//     This is the regime that matters for perf: once the beam reaches
//     width W, N == W * S every layer, which is where exact sort_by_key
//     cost dominates (see decode() breakdown).
//
// Implemented as a class so that one-time setup -- uploading the embedding
// table and allocating all device buffers -- happens once in the
// constructor, not on every decode() call (and so it's not counted in
// decode()'s timing). decode() itself does no cudaMalloc/cudaFree; it only
// does memcpys, kernel launches, the gemm, and the sort, reusing the buffers
// sized at construction time for the worst case (numQueries == maxW).
//
// Concurrency across requests (first cut, see Buffer below): rather than
// true batching (stacking multiple requests' queries into one gemm), each
// in-flight request is assigned its own Buffer -- its own CUDA stream, own
// cuBLAS handle, own device scratch space, own pinned host staging memory
// -- so that independent decodeAsync() calls on different buffers can have
// their GPU work overlap (and so they never overwrite each other's state).
// decodeAsync()/waitResult() split issuing the work from blocking on it;
// decode() is a synchronous convenience wrapper around the two for
// single-request use. This optimizes for throughput (QPS) across many
// concurrent requests, not single-request latency.
//
// (True batching -- e.g. stacking [h1, h2] into one gemm -- is a possible
// future improvement; see README.md.)
// -----------------------------------------------------------------------------

#include <algorithm>
#include <cassert>
#include <iostream>
#include <memory>
#include <random>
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

#include "method_decoder_cpu.cuh" // reuses Beam (for the final returned result only)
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

// query[w * D + d] = bf16(h[d] + embSum[w * D + d]), for w in [0, numQueries).
// embSum/h stay fp32 (accumulated over up to T layers; we don't want that
// accumulation to lose precision), and we only round down to bf16 at the
// very last step, right before feeding the gemm.
__global__ void kn_buildQuery(const float* d_h, const float* d_embSum, int numQueries, int D, __nv_bfloat16* d_query)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int w = blockIdx.y * blockDim.y + threadIdx.y;
    if (d < D && w < numQueries)
    {
        d_query[static_cast<size_t>(w) * D + d] = __float2bfloat16(d_h[d] + d_embSum[static_cast<size_t>(w) * D + d]);
    }
}

// Casts d_h (fp32, dim D) down to bf16, used only to feed the hDot gemms
// (see precomputePairDot-path in decode()).
__global__ void kn_castToBf16(const float* d_src, int n, __nv_bfloat16* d_dst)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        d_dst[i] = __float2bfloat16(d_src[i]);
    }
}

// Triangular index for pair (i, j), i < j, out of T layers -- used to look
// up the flat offset of the precomputed [S x S] pairDot table for that
// layer pair inside d_pairDot_.
__host__ __device__ inline int pairIndex(int i, int j, int T) { return i * T - i * (i + 1) / 2 + (j - i - 1); }

// Precomputed-pairDot path: builds this layer's (query, candidate)
// cumulative scores directly from lookups into the precomputed pairwise
// code-code dot-product tables, instead of a gemm. For beam w, candidate
// code x:
//   score[w][x] = prevScore[w] (0 at layer 0)
//               + hDot[layer][x]
//               + sum_{i < layer} pairDot[pairIndex(i, layer)][hist[w][i]][x]
// d_pairDot_ stores, for each pair (i, j), i < j, a row-major [S x S]
// table where table[a][b] = dot(code_i_a, code_j_b).
__global__ void kn_computeScoresFromPairDot(const float* d_prevScore,
                                            const float* d_hDot,
                                            const float* d_pairDot,
                                            const int*   d_hist,
                                            int          numQueries,
                                            int          S,
                                            int          T,
                                            int          layer,
                                            float*       d_score)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int w = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < S && w < numQueries)
    {
        float score = (layer == 0) ? 0.f : d_prevScore[w];
        score += d_hDot[static_cast<size_t>(layer) * S + x];
        for (int i = 0; i < layer; i++)
        {
            int          histCode = d_hist[static_cast<size_t>(w) * T + i];
            const float* table    = d_pairDot + static_cast<size_t>(pairIndex(i, layer, T)) * S * S;
            score += table[static_cast<size_t>(histCode) * S + x];
        }
        d_score[static_cast<size_t>(w) * S + x] = score;
    }
}

// Decodes each of the top numToKeep flat indices (q * S + codeIdx) into
// (parentBeamIdx, codeIdx) pairs.
__global__ void kn_decodeFlatIndex(const int* d_flatIndex, int numToKeep, int S, int* d_parentBeamIdx, int* d_codeIdx)
{
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w < numToKeep)
    {
        int idx            = d_flatIndex[w];
        d_parentBeamIdx[w] = idx / S;
        d_codeIdx[w]       = idx % S;
    }
}

// embSumNext[w] = embSumPrev[parentBeamIdx[w]] + embLayer[codeIdx[w]], for w in [0, numToKeep).
__global__ void kn_gatherEmbSum(const int*   d_parentBeamIdx,
                                const int*   d_codeIdx,
                                const float* d_embSumPrev,
                                const float* d_embLayer,
                                int          numToKeep,
                                int          D,
                                float*       d_embSumNext)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int w = blockIdx.y * blockDim.y + threadIdx.y;
    if (d < D && w < numToKeep)
    {
        int parent = d_parentBeamIdx[w];
        int code   = d_codeIdx[w];
        d_embSumNext[static_cast<size_t>(w) * D + d]
            = d_embSumPrev[static_cast<size_t>(parent) * D + d] + d_embLayer[static_cast<size_t>(code) * D + d];
    }
}

// histNext[w] = histPrev[parentBeamIdx[w]][0 .. layer) followed by codeIdx[w] at index `layer`.
__global__ void kn_gatherHistory(const int* d_parentBeamIdx,
                                 const int* d_codeIdx,
                                 const int* d_histPrev,
                                 int        numToKeep,
                                 int        T,
                                 int        layer,
                                 int*       d_histNext)
{
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w < numToKeep)
    {
        int parent = d_parentBeamIdx[w];
        for (int i = 0; i < layer; i++)
        {
            d_histNext[static_cast<size_t>(w) * T + i] = d_histPrev[static_cast<size_t>(parent) * T + i];
        }
        d_histNext[static_cast<size_t>(w) * T + layer] = d_codeIdx[w];
    }
}

// Samples numToSample scores out of d_score[0, N) at the (precomputed,
// reused-mod-N) random indices in d_randomIndices.
__global__ void kn_sampleScores(const float* d_score,
                                int          numToSample,
                                const int*   d_randomIndices,
                                int          N,
                                float*       d_sampledScores)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numToSample)
    {
        d_sampledScores[i] = d_score[d_randomIndices[i] % N];
    }
}

// Predicate used by thrust::copy_if to filter (score, index) pairs down to
// only those above a threshold score, ported from
// topk/topk_gpu_sampling.cuh's ThresholdPredicate.
struct AboveThreshold
{
    float threshold;

    __host__ __device__ AboveThreshold(float threshold)
        : threshold(threshold)
    {
    }

    template <typename Tuple>
    __device__ bool operator()(const Tuple& t) const
    {
        return thrust::get<0>(t) > threshold;
    }
};

class GpuDecoderV0
{
public:
    // Per-request mutable GPU/host state, fully independent across buffers
    // so that multiple in-flight decode() calls (each pinned to its own
    // Buffer) never overwrite each other's data. Each Buffer owns its own
    // CUDA stream and cuBLAS handle (bound to that stream) and its own
    // thrust scratch allocator, so GPU work queued for one buffer can run
    // concurrently with (and independently of) work queued for another.
    //
    // Buffers do not own the embedding table or the precomputed pairDot
    // tables (d_emb_, d_embBf16_, d_pairDot_ on GpuDecoderV0) -- those are
    // read-only after construction and safely shared/read concurrently by
    // every buffer.
    struct Buffer
    {
        Buffer(int S, int T, int D, int maxW)
        {
            const size_t maxNumQueries = static_cast<size_t>(maxW); // layer 0 only needs 1, but allocate for the max
            const size_t maxN          = maxNumQueries * S;         // max (query, candidate) pairs in one layer

            CHECK_CUDA(cudaStreamCreate(&stream));
            CHECK_CUBLAS(cublasCreate(&cublasHandle));
            CHECK_CUBLAS(cublasSetStream(cublasHandle, stream));

            CHECK_CUDA(cudaMalloc(&d_h, D * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_hDot, static_cast<size_t>(T) * S * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_hBf16, D * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_query, maxNumQueries * D * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_prevScore, maxNumQueries * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_score, maxN * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_index, maxN * sizeof(int)));
            CHECK_CUDA(cudaMalloc(&d_parentBeamIdx, maxNumQueries * sizeof(int)));
            CHECK_CUDA(cudaMalloc(&d_codeIdx, maxNumQueries * sizeof(int)));
            CHECK_CUDA(cudaMalloc(&d_embSumA, maxNumQueries * D * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_embSumB, maxNumQueries * D * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_histA, maxNumQueries * T * sizeof(int)));
            CHECK_CUDA(cudaMalloc(&d_histB, maxNumQueries * T * sizeof(int)));

            // Buffers for the sampling-based top-k path (only used when
            // N > kSamplingThreshold_): a filtered-candidates buffer (same
            // worst-case size as d_score/d_index, since in the (rare, but
            // handled) worst case the threshold filters out almost
            // nothing), plus the small sampled-scores scratch space.
            CHECK_CUDA(cudaMalloc(&d_filteredScore, maxN * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_filteredIndex, maxN * sizeof(int)));
            CHECK_CUDA(cudaMalloc(&d_randomIndices, kNumToSample_ * sizeof(int)));
            CHECK_CUDA(cudaMalloc(&d_sampledScores, kNumToSample_ * sizeof(float)));
            {
                // Random indices mod N are used to sample scores each
                // layer; generated once here (against the worst-case maxN
                // range) since generating random numbers at runtime would
                // be wasteful.
                std::default_random_engine         generator;
                std::uniform_int_distribution<int> distribution(0, static_cast<int>(maxN) - 1);
                std::vector<int>                   v_randomIndices(kNumToSample_);
                for (int i = 0; i < kNumToSample_; i++)
                {
                    v_randomIndices[i] = distribution(generator);
                }
                CHECK_CUDA(cudaMemcpy(d_randomIndices,
                                      v_randomIndices.data(),
                                      kNumToSample_ * sizeof(int),
                                      cudaMemcpyHostToDevice));
            }

            // Pinned host scratch, so H2D(h) and D2H(result) can be true
            // async transfers (cudaMemcpyAsync) on this buffer's stream,
            // overlapping with other buffers' GPU work.
            CHECK_CUDA(cudaMallocHost(&h_h, D * sizeof(float)));
            CHECK_CUDA(cudaMallocHost(&h_topScore, maxNumQueries * sizeof(float)));
            CHECK_CUDA(cudaMallocHost(&h_hist, maxNumQueries * T * sizeof(int)));

            // Scratch space for all of this buffer's thrust calls (sequence,
            // transform, sort_by_key, copy_if), reserved once up front for
            // the worst-case N = maxW * S so no thrust call ever triggers
            // its own cudaMalloc.
            thrustAllocator.malloc(maxN * (sizeof(float) + sizeof(int)) * 2 + (16u << 20));
        }

        ~Buffer()
        {
            thrustAllocator.free();
            cublasDestroy(cublasHandle);
            cudaStreamDestroy(stream);
            cudaFree(d_h);
            cudaFree(d_hDot);
            cudaFree(d_hBf16);
            cudaFree(d_query);
            cudaFree(d_prevScore);
            cudaFree(d_score);
            cudaFree(d_index);
            cudaFree(d_parentBeamIdx);
            cudaFree(d_codeIdx);
            cudaFree(d_embSumA);
            cudaFree(d_embSumB);
            cudaFree(d_histA);
            cudaFree(d_histB);
            cudaFree(d_filteredScore);
            cudaFree(d_filteredIndex);
            cudaFree(d_randomIndices);
            cudaFree(d_sampledScores);
            cudaFreeHost(h_h);
            cudaFreeHost(h_topScore);
            cudaFreeHost(h_hist);
        }

        Buffer(const Buffer&)            = delete;
        Buffer& operator=(const Buffer&) = delete;

        cudaStream_t          stream;
        cublasHandle_t        cublasHandle;
        StaticThrustAllocator thrustAllocator;

        float*         d_h             = nullptr;
        float*         d_hDot          = nullptr; // hDot[t][x] = h . code_t_x, recomputed once per decode() call
        __nv_bfloat16* d_hBf16         = nullptr; // bf16 cast of h, used only to build d_hDot
        __nv_bfloat16* d_query         = nullptr;
        float*         d_prevScore     = nullptr;
        float*         d_score         = nullptr;
        int*           d_index         = nullptr;
        int*           d_parentBeamIdx = nullptr;
        int*           d_codeIdx       = nullptr;
        float*         d_embSumA       = nullptr;
        float*         d_embSumB       = nullptr;
        int*           d_histA         = nullptr;
        int*           d_histB         = nullptr;
        float*         d_filteredScore = nullptr;
        int*           d_filteredIndex = nullptr;
        int*           d_randomIndices = nullptr;
        float*         d_sampledScores = nullptr;

        float* h_h        = nullptr; // pinned
        float* h_topScore = nullptr; // pinned
        int*   h_hist     = nullptr; // pinned

        int finalNumToKeep = 0; // set at the end of runDecode(), read by waitResult()
    };

    // Uploads the embedding table, precomputes the pairDot tables, and
    // allocates numBuffers independent Buffers (see Buffer above), each
    // sized for the worst case (numQueries == maxW). This is the only
    // place that does cudaMalloc -- decodeAsync()/decode() calls are
    // malloc-free.
    //
    // numBuffers controls how many decode() calls can be in flight
    // concurrently (one per buffer, round-robin via bufferIdx). This is a
    // "fire async calls into separate buffers" first cut at batching --
    // not a true batched gemm/kernel across requests (see README.md) -- but
    // it lets independent requests' GPU work overlap, which is what
    // matters for QPS rather than single-request latency.
    GpuDecoderV0(const std::vector<float>& v_emb, int S, int T, int D, int maxW, int numBuffers = 1)
        : S_(S)
        , T_(T)
        , D_(D)
        , maxW_(maxW)
    {
        assert(static_cast<int>(v_emb.size()) == S_ * T_ * D_);
        assert(numBuffers >= 1);

        CHECK_CUDA(cudaMalloc(&d_emb_, v_emb.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_emb_, v_emb.data(), v_emb.size() * sizeof(float), cudaMemcpyHostToDevice));

        // bf16 copy of the embedding table, used only as the gemm's input
        // operand (for tensor-core throughput); d_emb_ (fp32) above is kept
        // around for the embSum gather kernel, which accumulates up to T
        // embeddings per beam and should do that in fp32, not bf16.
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

        // --- Precomputed pairwise code-code dot-product tables ---
        // These only depend on the (fixed) embedding table, not on h, so we
        // compute them once here instead of once per decode() call. See
        // kn_computeScoresFromPairDot and decode()'s usePrecomputedPairDot
        // path. One-time cost, not counted in decode()'s timing. Uses a
        // throwaway cuBLAS handle on the default stream since this only
        // runs once, before any buffer exists.
        {
            cublasHandle_t setupHandle;
            CHECK_CUBLAS(cublasCreate(&setupHandle));

            Timer timer;
            timer.tic();
            int numPairs = T_ * (T_ - 1) / 2;
            CHECK_CUDA(cudaMalloc(&d_pairDot_, static_cast<size_t>(numPairs) * S_ * S_ * sizeof(float)));

            float alpha = 1.f;
            float beta  = 0.f;
            for (int i = 0; i < T_; i++)
            {
                for (int j = i + 1; j < T_; j++)
                {
                    const __nv_bfloat16* d_embI  = d_embBf16_ + static_cast<size_t>(i) * S_ * D_;
                    const __nv_bfloat16* d_embJ  = d_embBf16_ + static_cast<size_t>(j) * S_ * D_;
                    float*               d_table = d_pairDot_ + static_cast<size_t>(pairIndex(i, j, T_)) * S_ * S_;
                    // d_table (row-major [S_i x S_j]) = d_embI (row-major
                    // [S_i x D]) @ d_embJ (row-major [S_j x D])^T, same
                    // row-major-via-column-major trick used for the gemm in
                    // decode().
                    CHECK_CUBLAS(cublasGemmEx(setupHandle,
                                              CUBLAS_OP_T,
                                              CUBLAS_OP_N,
                                              S_,
                                              S_,
                                              D_,
                                              &alpha,
                                              d_embJ,
                                              CUDA_R_16BF,
                                              D_,
                                              d_embI,
                                              CUDA_R_16BF,
                                              D_,
                                              &beta,
                                              d_table,
                                              CUDA_R_32F,
                                              S_,
                                              CUBLAS_COMPUTE_32F,
                                              CUBLAS_GEMM_DEFAULT));
                }
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            cublasDestroy(setupHandle);
            std::cout << "[GpuDecoderV0] precomputed " << numPairs << " pairDot tables ([" << S_ << " x " << S_
                      << "] each) in " << timer.tocMs() << " ms" << std::endl;
        }

        v_buffer_.reserve(numBuffers);
        for (int i = 0; i < numBuffers; i++)
        {
            v_buffer_.push_back(std::make_unique<Buffer>(S_, T_, D_, maxW_));
        }
    }

    ~GpuDecoderV0()
    {
        v_buffer_.clear(); // destroys every Buffer first (streams/handles/device memory)
        cudaFree(d_emb_);
        cudaFree(d_embBf16_);
        cudaFree(d_pairDot_);
    }

    GpuDecoderV0(const GpuDecoderV0&)            = delete;
    GpuDecoderV0& operator=(const GpuDecoderV0&) = delete;

    int numBuffers() const { return static_cast<int>(v_buffer_.size()); }

    // Queues the full T-layer beam search decode for a single request
    // (single h) entirely onto v_buffer_[bufferIdx]'s own CUDA stream, and
    // returns immediately without waiting for any of it to finish -- call
    // waitResult(bufferIdx) later to block until it's done and get the
    // result. h is copied into the buffer's own pinned host memory before
    // returning, so it's safe to let h go out of scope immediately after
    // this call (the actual H2D copy is async and reads from that pinned
    // copy, not from the caller's vector).
    //
    // Different bufferIdx values are fully independent (own streams, own
    // device buffers) and their GPU work can run concurrently; the same
    // bufferIdx must not be used for a second decodeAsync() before its
    // result has been collected via waitResult() (its buffers would be
    // overwritten).
    //
    // If printBreakdown is true, every segment is bracketed with a
    // cudaStreamSynchronize(buf.stream) so the timing reflects actual
    // device work; this serializes the segments (within this buffer only)
    // and is meant for single-request diagnostics, not for the
    // concurrent/QPS-oriented path.
    void decodeAsync(const std::vector<float>& h,
                     int                       W,
                     int                       bufferIdx             = 0,
                     bool                      usePrecomputedPairDot = false,
                     bool                      printBreakdown        = false)
    {
        assert(static_cast<int>(h.size()) == D_);
        assert(W <= maxW_);
        assert(bufferIdx >= 0 && bufferIdx < numBuffers());

        Buffer& buf = *v_buffer_[bufferIdx];
        int     S = S_, D = D_;

        float msH2D = 0.f, msBuildQuery = 0.f, msGemm = 0.f, msSequenceTransform = 0.f, msSort = 0.f, msDecodeIdx = 0.f,
              msGather = 0.f, msD2H = 0.f, msHDot = 0.f, msScoreFromPairDot = 0.f;
        Timer timer;

        // h is uploaded once per decode() call (not once per layer). Copy
        // into our own pinned buffer first so the async H2D below doesn't
        // depend on the caller's vector staying alive.
        timer.tic();
        std::copy(h.begin(), h.end(), buf.h_h);
        CHECK_CUDA(cudaMemcpyAsync(buf.d_h, buf.h_h, D * sizeof(float), cudaMemcpyHostToDevice, buf.stream));
        // embSum of the (virtual) empty beam at layer 0 is all zeros; only
        // row 0 is ever read (every layer-0 candidate's parentBeamIdx is 0,
        // since N == S at layer 0).
        CHECK_CUDA(cudaMemsetAsync(buf.d_embSumA, 0, D * sizeof(float), buf.stream));
        if (printBreakdown)
        {
            CHECK_CUDA(cudaStreamSynchronize(buf.stream));
            msH2D += timer.tocMs();
        }

        // Precomputed-pairDot path only: hDot[t][x] = h . code_t_x, for all
        // t in [0, T) and x in [0, S). This is the only per-request
        // quantity that still needs h, so it's computed fresh each call
        // (but cheaply -- T small gemms, not T*S*D work against a query
        // that changes every layer).
        if (usePrecomputedPairDot)
        {
            timer.tic();
            dim3 blockC(256);
            dim3 gridC((D + blockC.x - 1) / blockC.x);
            kn_castToBf16<<<gridC, blockC, 0, buf.stream>>>(buf.d_h, D, buf.d_hBf16);
            float alpha = 1.f;
            float beta  = 0.f;
            for (int t = 0; t < T_; t++)
            {
                const __nv_bfloat16* d_embLayerBf16 = d_embBf16_ + static_cast<size_t>(t) * S * D;
                CHECK_CUBLAS(cublasGemmEx(buf.cublasHandle,
                                          CUBLAS_OP_T,
                                          CUBLAS_OP_N,
                                          S,
                                          1,
                                          D,
                                          &alpha,
                                          d_embLayerBf16,
                                          CUDA_R_16BF,
                                          D,
                                          buf.d_hBf16,
                                          CUDA_R_16BF,
                                          D,
                                          &beta,
                                          buf.d_hDot + static_cast<size_t>(t) * S,
                                          CUDA_R_32F,
                                          S,
                                          CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT));
            }
            if (printBreakdown)
            {
                CHECK_CUDA(cudaStreamSynchronize(buf.stream));
                msHDot += timer.tocMs();
            }
        }

        float* d_embSumCur  = buf.d_embSumA;
        float* d_embSumNext = buf.d_embSumB;
        int*   d_histCur    = buf.d_histA;
        int*   d_histNext   = buf.d_histB;

        int numToKeep = 1; // number of surviving beams after the previous layer (1 virtual beam before layer 0)

        for (int layer = 0; layer < T_; layer++)
        {
            const float*         d_embLayer = d_emb_ + static_cast<size_t>(layer) * S * D; // fp32, for embSum gather
            const __nv_bfloat16* d_embLayerBf16 = d_embBf16_ + static_cast<size_t>(layer) * S * D; // bf16, for the gemm
            int                  numQueries     = numToKeep;
            size_t               N              = static_cast<size_t>(numQueries) * S;

            if (usePrecomputedPairDot)
            {
                // Scoring via precomputed pairDot/hDot table lookups --
                // replaces buildQuery + gemm + sequence+transform in one
                // kernel (it writes the final cumulative score directly).
                timer.tic();
                dim3 blockS(32, 8);
                dim3 gridS((S + blockS.x - 1) / blockS.x, (numQueries + blockS.y - 1) / blockS.y);
                kn_computeScoresFromPairDot<<<gridS, blockS, 0, buf.stream>>>(buf.d_prevScore,
                                                                              buf.d_hDot,
                                                                              d_pairDot_,
                                                                              d_histCur,
                                                                              numQueries,
                                                                              S,
                                                                              T_,
                                                                              layer,
                                                                              buf.d_score);
                thrust::sequence(thrust::cuda::par(buf.thrustAllocator).on(buf.stream), buf.d_index, buf.d_index + N);
                if (printBreakdown)
                {
                    CHECK_CUDA(cudaStreamSynchronize(buf.stream));
                    msScoreFromPairDot += timer.tocMs();
                }
            }
            else
            {
                // Build the [numQueries x D] query matrix on the device: query = bf16(h + embSum).
                timer.tic();
                dim3 blockQ(32, 8);
                dim3 gridQ((D + blockQ.x - 1) / blockQ.x, (numQueries + blockQ.y - 1) / blockQ.y);
                kn_buildQuery<<<gridQ, blockQ, 0, buf.stream>>>(buf.d_h, d_embSumCur, numQueries, D, buf.d_query);
                if (printBreakdown)
                {
                    CHECK_CUDA(cudaStreamSynchronize(buf.stream));
                    msBuildQuery += timer.tocMs();
                }

                // d_score (row-major [numQueries x S], fp32) = d_query
                // (row-major [numQueries x D], bf16) * d_embLayerBf16 (row-major
                // [S x D], bf16)^T, accumulated in fp32.
                //
                // cuBLAS is column-major. A row-major [p x q] buffer is the same
                // memory as a column-major [q x p] buffer holding its
                // transpose, so:
                //   d_embLayerBf16 -> column-major [D x S], i.e. emb^T
                //   d_query        -> column-major [D x numQueries], i.e. query^T
                //   d_score        -> column-major [S x numQueries], i.e. score^T
                // We want score^T = emb * query^T, i.e. column-major
                //   [S x numQueries] = (emb^T)^T [S x D] * query^T [D x numQueries]
                // so op(emb^T) = transpose, op(query^T) = none.
                timer.tic();
                float alpha = 1.f;
                float beta  = 0.f;
                CHECK_CUBLAS(cublasGemmEx(buf.cublasHandle,
                                          CUBLAS_OP_T,
                                          CUBLAS_OP_N,
                                          S,
                                          numQueries,
                                          D,
                                          &alpha,
                                          d_embLayerBf16,
                                          CUDA_R_16BF,
                                          D,
                                          buf.d_query,
                                          CUDA_R_16BF,
                                          D,
                                          &beta,
                                          buf.d_score,
                                          CUDA_R_32F,
                                          S,
                                          CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT));
                if (printBreakdown)
                {
                    CHECK_CUDA(cudaStreamSynchronize(buf.stream));
                    msGemm += timer.tocMs();
                }

                // Turn per-(query, code) raw match scores into cumulative beam
                // scores (add each query's running beam score, held in
                // d_prevScore, zero for the virtual layer-0 beam), and fill
                // d_index with the flat index q * S + x, all on the GPU.
                timer.tic();
                float* d_prevScore = buf.d_prevScore;
                thrust::sequence(thrust::cuda::par(buf.thrustAllocator).on(buf.stream), buf.d_index, buf.d_index + N);
                thrust::transform(thrust::cuda::par(buf.thrustAllocator).on(buf.stream),
                                  thrust::counting_iterator<size_t>(0),
                                  thrust::counting_iterator<size_t>(N),
                                  buf.d_score,
                                  buf.d_score,
                                  [=] __device__(size_t flatIdx, float raw)
                                  {
                                      int q = static_cast<int>(flatIdx / S);
                                      return raw + (layer == 0 ? 0.f : d_prevScore[q]);
                                  });
                if (printBreakdown)
                {
                    CHECK_CUDA(cudaStreamSynchronize(buf.stream));
                    msSequenceTransform += timer.tocMs();
                }
            }

            numToKeep = std::min(static_cast<int>(N), W);

            timer.tic();
            sortTopK(buf, N, numToKeep);
            if (printBreakdown)
            {
                CHECK_CUDA(cudaStreamSynchronize(buf.stream));
                msSort += timer.tocMs();
            }

            // Decode the top numToKeep flat indices into (parentBeamIdx,
            // codeIdx) pairs, and stash this layer's top scores as the next
            // layer's running beam scores -- all on the device.
            timer.tic();
            dim3 block1D(256);
            dim3 grid1D((numToKeep + block1D.x - 1) / block1D.x);
            kn_decodeFlatIndex<<<grid1D, block1D, 0, buf.stream>>>(buf.d_index,
                                                                   numToKeep,
                                                                   S,
                                                                   buf.d_parentBeamIdx,
                                                                   buf.d_codeIdx);
            CHECK_CUDA(cudaMemcpyAsync(buf.d_prevScore,
                                       buf.d_score,
                                       numToKeep * sizeof(float),
                                       cudaMemcpyDeviceToDevice,
                                       buf.stream));
            if (printBreakdown)
            {
                CHECK_CUDA(cudaStreamSynchronize(buf.stream));
                msDecodeIdx += timer.tocMs();
            }

            // Update embSum and the code-index history for the numToKeep
            // survivors directly from the embedding table -- no host
            // round-trip.
            timer.tic();
            dim3 blockG(32, 8);
            dim3 gridG((D + blockG.x - 1) / blockG.x, (numToKeep + blockG.y - 1) / blockG.y);
            kn_gatherEmbSum<<<gridG, blockG, 0, buf.stream>>>(buf.d_parentBeamIdx,
                                                              buf.d_codeIdx,
                                                              d_embSumCur,
                                                              d_embLayer,
                                                              numToKeep,
                                                              D,
                                                              d_embSumNext);
            kn_gatherHistory<<<grid1D, block1D, 0, buf.stream>>>(buf.d_parentBeamIdx,
                                                                 buf.d_codeIdx,
                                                                 d_histCur,
                                                                 numToKeep,
                                                                 T_,
                                                                 layer,
                                                                 d_histNext);
            if (printBreakdown)
            {
                CHECK_CUDA(cudaStreamSynchronize(buf.stream));
                msGather += timer.tocMs();
            }

            std::swap(d_embSumCur, d_embSumNext);
            std::swap(d_histCur, d_histNext);
        }

        // Only now (once, not per layer) do we queue copying the final
        // result back to the host: scores and code-index history for the
        // W survivors, into this buffer's own pinned host memory.
        // waitResult() is what actually blocks on this.
        timer.tic();
        buf.finalNumToKeep = numToKeep;
        CHECK_CUDA(cudaMemcpyAsync(buf.h_topScore,
                                   buf.d_prevScore,
                                   numToKeep * sizeof(float),
                                   cudaMemcpyDeviceToHost,
                                   buf.stream));
        CHECK_CUDA(cudaMemcpyAsync(buf.h_hist,
                                   d_histCur,
                                   static_cast<size_t>(numToKeep) * T_ * sizeof(int),
                                   cudaMemcpyDeviceToHost,
                                   buf.stream));
        if (printBreakdown)
        {
            CHECK_CUDA(cudaStreamSynchronize(buf.stream));
            msD2H += timer.tocMs();

            std::cout << "  decode() breakdown (summed over " << T_
                      << " layers, except H2D(h)/D2H(result)):" << std::endl;
            std::cout << "    H2D(h)+memset      : " << msH2D << " ms" << std::endl;
            if (usePrecomputedPairDot)
            {
                std::cout << "    hDot               : " << msHDot << " ms" << std::endl;
                std::cout << "    scoreFromPairDot   : " << msScoreFromPairDot << " ms" << std::endl;
            }
            else
            {
                std::cout << "    buildQuery         : " << msBuildQuery << " ms" << std::endl;
                std::cout << "    gemm               : " << msGemm << " ms" << std::endl;
                std::cout << "    sequence+transform : " << msSequenceTransform << " ms" << std::endl;
            }
            std::cout << "    sort               : " << msSort << " ms" << std::endl;
            std::cout << "    decodeIdx+prevScore: " << msDecodeIdx << " ms" << std::endl;
            std::cout << "    gather(embSum/hist): " << msGather << " ms" << std::endl;
            std::cout << "    D2H(result)        : " << msD2H << " ms" << std::endl;
        }
    }

    // Blocks until the decodeAsync() queued on v_buffer_[bufferIdx] has
    // finished, and returns its result. Must be called exactly once per
    // decodeAsync() call on that bufferIdx before reusing it.
    std::vector<Beam> waitResult(int bufferIdx = 0)
    {
        assert(bufferIdx >= 0 && bufferIdx < numBuffers());
        Buffer& buf = *v_buffer_[bufferIdx];
        CHECK_CUDA(cudaStreamSynchronize(buf.stream));

        int                numToKeep = buf.finalNumToKeep;
        std::vector<Beam>& v_beam    = v_beamScratch_;
        v_beam.clear();
        v_beam.reserve(numToKeep);
        for (int i = 0; i < numToKeep; i++)
        {
            Beam beam;
            beam.score = buf.h_topScore[i];
            beam.v_codeIdx.assign(buf.h_hist + static_cast<size_t>(i) * T_,
                                  buf.h_hist + static_cast<size_t>(i) * T_ + T_);
            // v_embSum is intentionally left empty: it stays entirely on the
            // device during decode() and nothing downstream (scoring
            // checks, printing) needs it on the host.
            v_beam.push_back(std::move(beam));
        }
        return v_beam;
    }

    // Convenience synchronous wrapper around decodeAsync()+waitResult(),
    // for single-request use (the exact-beam correctness check, the
    // original single-request benchmark, etc). Uses bufferIdx 0 by default.
    std::vector<Beam> decode(const std::vector<float>& h,
                             int                       W,
                             bool                      printBreakdown        = true,
                             bool                      usePrecomputedPairDot = false,
                             int                       bufferIdx             = 0)
    {
        decodeAsync(h, W, bufferIdx, usePrecomputedPairDot, printBreakdown);
        return waitResult(bufferIdx);
    }

private:
    // Ensures the top numToKeep (score, index) pairs out of
    // buf.d_score[0, N) / buf.d_index[0, N) end up sorted descending at
    // the front of buf.d_score / buf.d_index. Dispatches to an exact full
    // sort for small N, or an approximate sampling-based top-k (see file
    // header) for large N. All thrust calls run on buf.stream via buf's
    // own thrust allocator.
    void sortTopK(Buffer& buf, size_t N, int numToKeep)
    {
        auto policy = thrust::cuda::par(buf.thrustAllocator).on(buf.stream);

        if (static_cast<long long>(N) <= kSamplingThreshold_)
        {
            thrust::sort_by_key(policy, buf.d_score, buf.d_score + N, buf.d_index, thrust::greater<float>());
            return;
        }

        // --- Approximate sampling-based top-k ---
        // 1) Sample kNumToSample_ scores and sort just those, to estimate
        //    a score threshold near the desired percentile.
        int  numToSample = std::min(static_cast<int>(N), kNumToSample_);
        dim3 block1D(256);
        dim3 gridSample((numToSample + block1D.x - 1) / block1D.x);
        kn_sampleScores<<<gridSample, block1D, 0, buf.stream>>>(buf.d_score,
                                                                numToSample,
                                                                buf.d_randomIndices,
                                                                static_cast<int>(N),
                                                                buf.d_sampledScores);
        thrust::sort(policy, buf.d_sampledScores, buf.d_sampledScores + numToSample, thrust::greater<float>());

        int targetSampleIdx
            = static_cast<int>(numToSample * (numToKeep / static_cast<float>(N)) * (1.f + kOverSamplingRatio_));
        targetSampleIdx = std::min(std::max(targetSampleIdx, 0), numToSample - 1);
        float threshold;
        CHECK_CUDA(cudaMemcpyAsync(&threshold,
                                   buf.d_sampledScores + targetSampleIdx,
                                   sizeof(float),
                                   cudaMemcpyDeviceToHost,
                                   buf.stream));
        CHECK_CUDA(cudaStreamSynchronize(buf.stream)); // threshold is read on the host right below, must wait for it

        // 2) Filter the full N candidates down to only those above the
        //    threshold.
        auto d_scoreIndexZipBegin = thrust::make_zip_iterator(thrust::make_tuple(buf.d_score, buf.d_index));
        auto d_filteredZipBegin
            = thrust::make_zip_iterator(thrust::make_tuple(buf.d_filteredScore, buf.d_filteredIndex));
        auto d_filteredZipEnd = thrust::copy_if(policy,
                                                d_scoreIndexZipBegin,
                                                d_scoreIndexZipBegin + N,
                                                d_filteredZipBegin,
                                                AboveThreshold(threshold));
        int numFiltered = static_cast<int>(thrust::get<0>(d_filteredZipEnd.get_iterator_tuple()) - buf.d_filteredScore);

        if (numFiltered < numToKeep)
        {
            // Sampling threshold came out too strict (rare); fall back to
            // an exact full sort to guarantee numToKeep survivors.
            thrust::sort_by_key(policy, buf.d_score, buf.d_score + N, buf.d_index, thrust::greater<float>());
            return;
        }

        // 3) Sort only the (much smaller) filtered set, and copy the top
        //    numToKeep back to the front of buf.d_score/buf.d_index.
        thrust::sort_by_key(policy,
                            buf.d_filteredScore,
                            buf.d_filteredScore + numFiltered,
                            buf.d_filteredIndex,
                            thrust::greater<float>());
        CHECK_CUDA(cudaMemcpyAsync(buf.d_score,
                                   buf.d_filteredScore,
                                   numToKeep * sizeof(float),
                                   cudaMemcpyDeviceToDevice,
                                   buf.stream));
        CHECK_CUDA(cudaMemcpyAsync(buf.d_index,
                                   buf.d_filteredIndex,
                                   numToKeep * sizeof(int),
                                   cudaMemcpyDeviceToDevice,
                                   buf.stream));
    }

    int S_, T_, D_, maxW_;

    // Top-k strategy switch: N = numQueries * S (see sortTopK()). Once the
    // beam reaches width W, N == W * S every layer; for the configs we
    // care about (W in the thousands, S in the thousands+) that's tens of
    // millions, where sampling-based top-k meaningfully beats a full sort
    // (see topk/log.txt). Small N (e.g. layer 0, where N == S) stays exact.
    static constexpr long long kSamplingThreshold_ = 2'000'000;
    static constexpr int       kNumToSample_       = 10000;
    static constexpr float     kOverSamplingRatio_ = 1.0f;

    // Shared, read-only after construction: the embedding table (fp32 and
    // bf16 copies) and the precomputed pairwise code-code dot-product
    // tables. Safe for every Buffer to read concurrently.
    float*         d_emb_     = nullptr;
    __nv_bfloat16* d_embBf16_ = nullptr;
    float*         d_pairDot_ = nullptr; // precomputed pairwise code-code dot tables, see kn_computeScoresFromPairDot

    std::vector<std::unique_ptr<Buffer>> v_buffer_;
    std::vector<Beam>                    v_beamScratch_;
};

} // namespace llm_less_decoder_gr
