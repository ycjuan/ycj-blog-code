#include <iostream>
#include <random>
#include <vector>

#include "method_brute_force.cuh"
#include "method_decoder_cpu.cuh"
#include "util.cuh"

using namespace llm_less_decoder_gr;

int main()
{
    std::default_random_engine            generator(42);
    std::uniform_real_distribution<float> distribution(-1.0, 1.0);

    int D = 16;
    int S = 6;
    int T = 3;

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
    // Correctness check: with B == S, beam search keeps every hypothesis
    // at every layer, so its result must exactly match brute-force
    // enumeration of all S^T semantic IDs.
    int   BExact = S;
    Timer timer;
    timer.tic();
    std::vector<Beam> v_beamExact = decodeCpu(v_emb, h, S, T, D, BExact);
    float             timeMsExact = timer.tocMs();

    std::vector<float> v_bruteScore = bruteForceTopScores(v_emb, h, S, T, D, BExact);

    bool ok = v_beamExact.size() == v_bruteScore.size();
    for (size_t i = 0; ok && i < v_beamExact.size(); i++)
    {
        if (std::abs(v_beamExact[i].score - v_bruteScore[i]) > 1e-3f)
        {
            ok = false;
        }
    }
    std::cout << "Exact-beam vs brute-force match: " << (ok ? "PASS" : "FAIL") << " (decodeCpu took " << timeMsExact
              << " ms)" << std::endl;

    // --------------
    // Realistic run with a narrower beam.
    int B = 3;
    timer.tic();
    std::vector<Beam> v_beam = decodeCpu(v_emb, h, S, T, D, B);
    float             timeMs = timer.tocMs();

    std::cout << "\nTop " << B << " semantic IDs (decodeCpu took " << timeMs << " ms):" << std::endl;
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

    return ok ? 0 : 1;
}
