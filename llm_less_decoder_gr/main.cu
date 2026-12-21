#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "method_brute_force.cuh"
#include "method_decoder_cpu.cuh"
#include "method_decoder_gpu_v0.cuh"
#include "util.cuh"

using namespace llm_less_decoder_gr;

// --------------
// Command-line options:
//   --D <int>          embedding dim (default 16)
//   --S <int>          number of semantic codes per layer (default 6)
//   --T <int>          number of layers (default 3)
//   --B <int>          beam width for the realistic run (default 3)
//   --runCpu <0|1>     run the CPU beam search decoder (default 1)
//   --runGpuV0 <0|1>   run the GPU v0 (naive) beam search decoder (default 1)
//   --runBruteForce <0|1>  run the brute-force correctness check (default 1)
struct Options
{
    int  D             = 16;
    int  S             = 6;
    int  T             = 3;
    int  B             = 3;
    bool runCpu        = true;
    bool runGpuV0      = true;
    bool runBruteForce = true;
};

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
        else if (arg == "--B")
        {
            opt.B = std::stoi(val);
        }
        else if (arg == "--runCpu")
        {
            opt.runCpu = std::stoi(val) != 0;
        }
        else if (arg == "--runGpuV0")
        {
            opt.runGpuV0 = std::stoi(val) != 0;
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

void printBeams(const std::string& label, const std::vector<Beam>& v_beam, float timeMs)
{
    std::cout << "\nTop " << v_beam.size() << " semantic IDs (" << label << " took " << timeMs << " ms):" << std::endl;
    for (const Beam& beam : v_beam)
    {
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

    // --------------
    // Correctness check: beam search with a wide enough beam must never
    // prune away a hypothesis, so its result must exactly match
    // brute-force enumeration of all S^T semantic IDs. No pruning happens
    // at layer t (1-indexed) as long as the beam width is >= S^(t-1), so
    // S^(T-1) is sufficient for every layer up to (and including) the last.
    int BExact = 1;
    for (int t = 0; t < T - 1; t++)
    {
        BExact *= S;
    }
    Timer timer;

    std::vector<float> v_bruteScore;
    bool               haveBruteScore = false;
    if (opt.runBruteForce)
    {
        timer.tic();
        v_bruteScore      = bruteForceTopScores(v_emb, h, S, T, D, BExact);
        float timeMsBrute = timer.tocMs();
        haveBruteScore    = true;
        std::cout << "bruteForceTopScores took " << timeMsBrute << " ms" << std::endl;
    }

    if (opt.runCpu)
    {
        timer.tic();
        std::vector<Beam> v_beamExact = decodeCpu(v_emb, h, S, T, D, BExact);
        float             timeMsExact = timer.tocMs();
        std::cout << "decodeCpu (exact, B=S^(T-1)) took " << timeMsExact << " ms" << std::endl;
        if (haveBruteScore)
        {
            std::cout << "decodeCpu exact-beam vs brute-force match: "
                      << (matchesBruteForce(v_beamExact, v_bruteScore) ? "PASS" : "FAIL") << std::endl;
        }
    }

    if (opt.runGpuV0)
    {
        timer.tic();
        std::vector<Beam> v_beamExact = decodeGpuV0(v_emb, h, S, T, D, BExact);
        float             timeMsExact = timer.tocMs();
        std::cout << "decodeGpuV0 (exact, B=S^(T-1)) took " << timeMsExact << " ms" << std::endl;
        if (haveBruteScore)
        {
            std::cout << "decodeGpuV0 exact-beam vs brute-force match: "
                      << (matchesBruteForce(v_beamExact, v_bruteScore) ? "PASS" : "FAIL") << std::endl;
        }
    }

    // --------------
    // Realistic run with a narrower beam.
    if (opt.runCpu)
    {
        timer.tic();
        std::vector<Beam> v_beam = decodeCpu(v_emb, h, S, T, D, opt.B);
        float             timeMs = timer.tocMs();
        printBeams("decodeCpu", v_beam, timeMs);
    }

    if (opt.runGpuV0)
    {
        timer.tic();
        std::vector<Beam> v_beam = decodeGpuV0(v_emb, h, S, T, D, opt.B);
        float             timeMs = timer.tocMs();
        printBeams("decodeGpuV0", v_beam, timeMs);
    }

    return 0;
}
