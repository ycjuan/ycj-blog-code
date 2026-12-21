#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cuda_bf16.h>

#include "method_brute_force.cuh"
#include "method_decoder_cpu.cuh"
#include "method_decoder_gpu_v0.cuh"
#include "method_decoder_gpu_v1.cuh"
#include "util.cuh"

using namespace llm_less_decoder_gr;

// --------------
// Command-line options:
//   --D <int>          embedding dim (default 16)
//   --S <int>          number of semantic codes per layer (default 6)
//   --T <int>          number of layers (default 3)
//   --W <int>          beam width for the realistic run (default 3)
//   --trials <int>     number of times to repeat the realistic GPU run,
//                       reporting p95 latency (default 1)
//   --concurrency <ints> comma-separated list of concurrency levels to run
//                       the QPS benchmark at in the same invocation, e.g.
//                       "1,2,4,8" (default "1"). Buffers are allocated once
//                       up front for the max level in the list, and reused
//                       (a prefix of them) for each smaller level.
//   --runCpu <0|1>     run the CPU beam search decoder (default 1)
//   --runGpu <0|1>     run all GPU beam search decoder variants (default 1)
//   --runBruteForce <0|1>  run the brute-force correctness check (default 1)
struct Options
{
    int              D             = 16;
    int              S             = 6;
    int              T             = 3;
    int              W             = 3;
    int              trials        = 1;
    std::vector<int> v_concurrency = { 1 };
    bool             runCpu        = true;
    bool             runGpu        = true;
    bool             runBruteForce = true;
};

std::vector<int> parseIntList(const std::string& s)
{
    std::vector<int> v;
    size_t           start = 0;
    while (start <= s.size())
    {
        size_t comma = s.find(',', start);
        size_t end   = (comma == std::string::npos) ? s.size() : comma;
        v.push_back(std::stoi(s.substr(start, end - start)));
        if (comma == std::string::npos)
        {
            break;
        }
        start = comma + 1;
    }
    return v;
}

Options parseArgs(int argc, char** argv)
{
    Options opt;
    for (int i = 1; i < argc; i++)
    {
        std::string arg = argv[i];
        if (i + 1 >= argc)
        {
            throw std::runtime_error("Missing value for option: " + arg);
        }
        std::string val = argv[i + 1];
        if (arg == "--D")
        {
            opt.D = std::stoi(val);
        }
        else if (arg == "--S")
        {
            opt.S = std::stoi(val);
        }
        else if (arg == "--T")
        {
            opt.T = std::stoi(val);
        }
        else if (arg == "--W")
        {
            opt.W = std::stoi(val);
        }
        else if (arg == "--trials")
        {
            opt.trials = std::stoi(val);
        }
        else if (arg == "--concurrency")
        {
            opt.v_concurrency = parseIntList(val);
        }
        else if (arg == "--runCpu")
        {
            opt.runCpu = std::stoi(val) != 0;
        }
        else if (arg == "--runGpu")
        {
            opt.runGpu = std::stoi(val) != 0;
        }
        else if (arg == "--runBruteForce")
        {
            opt.runBruteForce = std::stoi(val) != 0;
        }
        else
        {
            throw std::runtime_error("Unknown option: " + arg);
        }
        i++;
    }
    return opt;
}

// Checks that v_beam's scores (assumed sorted best-first, one per final
// beam) match the top len(v_beam) brute-force scores, within tolerance.
bool matchesBruteForce(const std::vector<Beam>& v_beam, const std::vector<float>& v_bruteScore)
{
    if (v_beam.size() != v_bruteScore.size())
    {
        return false;
    }
    for (size_t i = 0; i < v_beam.size(); i++)
    {
        if (std::abs(v_beam[i].score - v_bruteScore[i]) > 1e-3f)
        {
            return false;
        }
    }
    return true;
}

// Returns the p95 value of v (not modified in-place; takes a copy to sort).
float computeP95(std::vector<float> v)
{
    std::sort(v.begin(), v.end());
    int idx = static_cast<int>(std::ceil(0.95 * v.size())) - 1;
    idx     = std::min(std::max(idx, 0), static_cast<int>(v.size()) - 1);
    return v[idx];
}

void printBeams(const std::string& label, const std::vector<Beam>& v_beam, float timeMs)
{
    int numToPrint = std::min(static_cast<int>(v_beam.size()), 10);
    std::cout << "\nTop " << numToPrint << " of " << v_beam.size() << " semantic IDs (" << label << " took " << timeMs
              << " ms):" << std::endl;
    for (int i = 0; i < numToPrint; i++)
    {
        const Beam& beam = v_beam[i];
        std::cout << "  score=" << beam.score << "  codes=<";
        for (size_t t = 0; t < beam.v_codeIdx.size(); t++)
        {
            std::cout << beam.v_codeIdx[t];
            if (t + 1 < beam.v_codeIdx.size())
            {
                std::cout << ",";
            }
        }
        std::cout << ">" << std::endl;
    }
}

int main(int argc, char** argv)
{
    Options opt = parseArgs(argc, argv);

    std::default_random_engine            generator(42);
    std::uniform_real_distribution<float> distribution(-1.0, 1.0);

    int D = opt.D;
    int S = opt.S;
    int T = opt.T;

    std::vector<float> h(D);
    for (float& v : h)
    {
        v = distribution(generator);
    }

    std::vector<float> v_emb(static_cast<size_t>(S) * T * D);
    for (float& v : v_emb)
    {
        v = distribution(generator);
    }

    // Round-trip h and v_emb through bf16 (cast down, then back up to
    // fp32) right after generation. The GPU decoder's gemm runs in bf16
    // (for tensor-core throughput on hardware that supports it), so its
    // dot products are computed on bf16-rounded embeddings. Baking that
    // same rounding into the values used by the CPU reference and the
    // brute-force oracle means all three operate on identical numbers, so
    // exact-match correctness checks stay meaningful instead of failing on
    // bf16 rounding noise.
    for (float& v : h)
    {
        v = __bfloat162float(__float2bfloat16(v));
    }
    for (float& v : v_emb)
    {
        v = __bfloat162float(__float2bfloat16(v));
    }

    // --------------
    // Correctness check: beam search with a wide enough beam must never
    // prune away a hypothesis, so its result must exactly match
    // brute-force enumeration of all S^T semantic IDs. No pruning happens
    // at layer t (1-indexed) as long as the beam width is >= S^(t-1), so
    // S^(T-1) is sufficient for every layer up to (and including) the last.
    int WExact = 1;
    for (int t = 0; t < T - 1; t++)
    {
        WExact *= S;
    }
    Timer timer;

    // Constructed once (if needed) so embedding-table upload and device
    // buffer allocation aren't counted in decode() timing and aren't
    // repeated across calls.
    std::unique_ptr<GpuDecoderV0> gpuDecoder;
    if (opt.runGpu)
    {
        int maxW      = opt.runBruteForce ? std::max(WExact, opt.W) : opt.W;
        int maxBuffer = *std::max_element(opt.v_concurrency.begin(), opt.v_concurrency.end());
        gpuDecoder    = std::make_unique<GpuDecoderV0>(v_emb, S, T, D, maxW, maxBuffer);
    }

    std::vector<float> v_bruteScore;
    bool               haveBruteScore = false;
    if (opt.runBruteForce)
    {
        timer.tic();
        v_bruteScore      = bruteForceTopScores(v_emb, h, S, T, D, WExact);
        float timeMsBrute = timer.tocMs();
        haveBruteScore    = true;
        std::cout << "bruteForceTopScores took " << timeMsBrute << " ms" << std::endl;
    }

    if (opt.runCpu && haveBruteScore)
    {
        timer.tic();
        std::vector<Beam> v_beamExact = decodeCpu(v_emb, h, S, T, D, WExact);
        float             timeMsExact = timer.tocMs();
        std::cout << "decodeCpu (exact, W=S^(T-1)) took " << timeMsExact << " ms" << std::endl;
        std::cout << "decodeCpu exact-beam vs brute-force match: "
                  << (matchesBruteForce(v_beamExact, v_bruteScore) ? "PASS" : "FAIL") << std::endl;
    }

    // All GPU scoring methods to run and compare, side by side, in this
    // same invocation: (usePrecomputedPairDot, label).
    const std::vector<std::pair<bool, std::string>> v_gpuMethod = {
        { false, "decodeGpuV0 (recompute)" },
        { true, "decodeGpuV0 (precompute)" },
    };

    if (opt.runGpu && haveBruteScore)
    {
        for (const auto& [usePrecompute, label] : v_gpuMethod)
        {
            timer.tic();
            std::vector<Beam> v_beamExact = gpuDecoder->decode(h, WExact, /*printBreakdown=*/true, usePrecompute);
            float             timeMsExact = timer.tocMs();
            std::cout << label << " (exact, W=S^(T-1)) took " << timeMsExact << " ms" << std::endl;
            std::cout << label << " exact-beam vs brute-force match: "
                      << (matchesBruteForce(v_beamExact, v_bruteScore) ? "PASS" : "FAIL") << std::endl;
        }
    }

    // --------------
    // Realistic run with a narrower beam.
    if (opt.runCpu)
    {
        timer.tic();
        std::vector<Beam> v_beam = decodeCpu(v_emb, h, S, T, D, opt.W);
        float             timeMs = timer.tocMs();
        printBeams("decodeCpu", v_beam, timeMs);
    }

    if (opt.runGpu)
    {
        for (const auto& [usePrecompute, label] : v_gpuMethod)
        {
            int                trials = std::max(opt.trials, 1);
            std::vector<float> v_timeMs;
            v_timeMs.reserve(trials);
            std::vector<Beam> v_beam;
            for (int trial = 0; trial < trials; trial++)
            {
                timer.tic();
                // Only print the per-segment breakdown on the last trial, to
                // avoid spamming output when benchmarking many trials.
                v_beam       = gpuDecoder->decode(h, opt.W, /*printBreakdown=*/trial == trials - 1, usePrecompute);
                float timeMs = timer.tocMs();
                v_timeMs.push_back(timeMs);
            }
            if (trials == 1)
            {
                printBeams(label, v_beam, v_timeMs[0]);
            }
            else
            {
                float p95 = computeP95(v_timeMs);
                std::cout << label << " ran " << trials << " trials, p95 = " << p95 << " ms" << std::endl;
                printBeams(label, v_beam, v_timeMs.back());
            }
        }

        // --------------
        // QPS benchmark: for each requested concurrency level, pipeline
        // `trials` decodeAsync() calls round-robin across that many
        // buffers (see GpuDecoderV0::Buffer), so GPU work for different
        // in-flight requests can overlap, instead of the fully-sequential
        // single buffer used above. This is what matters for throughput
        // rather than single-request latency. All buffers were already
        // allocated up front (sized for max(v_concurrency)), so we just
        // reuse a prefix of them for each smaller concurrency level.
        for (int concurrency : opt.v_concurrency)
        {
            if (concurrency <= 1)
            {
                continue; // concurrency 1 is identical to the p95 benchmark above
            }
            for (const auto& [usePrecompute, label] : v_gpuMethod)
            {
                int               trials = std::max(opt.trials, 1);
                std::vector<Beam> v_beam;
                timer.tic();
                for (int trial = 0; trial < trials; trial++)
                {
                    int bufferIdx = trial % concurrency;
                    if (trial >= concurrency)
                    {
                        // Reusing this buffer slot -- collect its previous
                        // occupant's result first (otherwise we'd clobber
                        // state it's still using).
                        gpuDecoder->waitResult(bufferIdx);
                    }
                    gpuDecoder->decodeAsync(h, opt.W, bufferIdx, usePrecompute, /*printBreakdown=*/false);
                }
                // Drain whatever's still in flight (the last min(trials, concurrency) calls).
                for (int trial = std::max(0, trials - concurrency); trial < trials; trial++)
                {
                    v_beam = gpuDecoder->waitResult(trial % concurrency);
                }
                float totalMs = timer.tocMs();
                float qps     = trials / (totalMs / 1000.f);
                std::cout << label << " (QPS, concurrency=" << concurrency << ") ran " << trials << " trials in "
                          << totalMs << " ms, QPS = " << qps << std::endl;
                printBeams(label, v_beam, totalMs / trials);
            }
        }

        // --------------
        // GpuDecoderV1 "true batching" QPS benchmark: for each requested
        // concurrency level c (> 1), stack c requests into a single
        // decode() call (one gemm/top-k/gather per layer across all c
        // requests at once), repeated trials/c times, instead of firing c
        // independent decodeAsync() calls like the GpuDecoderV0 QPS
        // benchmark above. Same h repeated across the batch (a real
        // workload would of course have distinct h per request; the
        // decoder itself has no special-casing for identical inputs).
        // Only the recompute (gemm) scoring path is implemented for V1
        // (see method_decoder_gpu_v1.cuh).
        for (int concurrency : opt.v_concurrency)
        {
            if (concurrency <= 1)
            {
                continue;
            }
            int          maxW = opt.runBruteForce ? std::max(WExact, opt.W) : opt.W;
            GpuDecoderV1 gpuDecoderV1(v_emb, S, T, D, maxW, concurrency);

            if (haveBruteScore)
            {
                std::vector<std::vector<float>> v_hExactBatch(concurrency, h);
                std::vector<std::vector<Beam>>  v_resultExact = gpuDecoderV1.decode(v_hExactBatch, WExact);
                bool                            allMatch      = true;
                for (const auto& v_beamExact : v_resultExact)
                {
                    allMatch = allMatch && matchesBruteForce(v_beamExact, v_bruteScore);
                }
                std::cout << "decodeGpuV1 (true batch, batchSize=" << concurrency
                          << ") exact-beam vs brute-force match: " << (allMatch ? "PASS" : "FAIL") << std::endl;
            }

            int                             trials     = std::max(opt.trials, 1);
            int                             numBatches = std::max(trials / concurrency, 1);
            std::vector<std::vector<float>> v_hBatch(concurrency, h);
            std::vector<std::vector<Beam>>  v_result;
            timer.tic();
            for (int i = 0; i < numBatches; i++)
            {
                v_result = gpuDecoderV1.decode(v_hBatch, opt.W);
            }
            float totalMs       = timer.tocMs();
            int   totalRequests = numBatches * concurrency;
            float qps           = totalRequests / (totalMs / 1000.f);
            std::cout << "decodeGpuV1 (true batch, batchSize=" << concurrency << ") ran " << numBatches << " batches ("
                      << totalRequests << " requests) in " << totalMs << " ms, QPS = " << qps << std::endl;
            if (!v_result.empty())
            {
                printBeams("decodeGpuV1 (true batch)", v_result[0], totalMs / totalRequests);
            }
        }
    }

    return 0;
}
