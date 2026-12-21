#pragma once

// -----------------------------------------------------------------------------
// Brute-force reference scorer, used purely as a correctness oracle for
// decodeCpu (see method_decoder_cpu.cuh). Enumerates all S^T semantic IDs and scores
// each one directly from scratch (no incremental reuse, no beam pruning).
// -----------------------------------------------------------------------------

#include <algorithm>
#include <vector>

#include "method_decoder_cpu.cuh"

namespace llm_less_decoder_gr
{

inline float bruteForceScore(const std::vector<float>& v_emb,
                             const std::vector<float>& h,
                             int                       S,
                             int                       D,
                             const std::vector<int>&   v_codeIdx)
{
    int                       T = static_cast<int>(v_codeIdx.size());
    std::vector<const float*> v_chosenEmb(T);
    for (int t = 0; t < T; t++)
    {
        v_chosenEmb[t] = getEmb(v_emb, S, T, D, t, v_codeIdx[t]);
    }

    float score = 0.f;
    for (int t = 0; t < T; t++)
    {
        score += dotRaw(h.data(), v_chosenEmb[t], D);
    }
    for (int t1 = 0; t1 < T; t1++)
    {
        for (int t2 = t1 + 1; t2 < T; t2++)
        {
            score += dotRaw(v_chosenEmb[t1], v_chosenEmb[t2], D);
        }
    }
    return score;
}

inline std::vector<float> bruteForceTopScores(const std::vector<float>& v_emb,
                                              const std::vector<float>& h,
                                              int                       S,
                                              int                       T,
                                              int                       D,
                                              int                       W)
{
    std::vector<float> v_allScore;

    std::vector<int> v_idx(T, 0);
    while (true)
    {
        v_allScore.push_back(bruteForceScore(v_emb, h, S, D, v_idx));

        int t = T - 1;
        while (t >= 0)
        {
            v_idx[t]++;
            if (v_idx[t] < S)
            {
                break;
            }
            v_idx[t] = 0;
            t--;
        }
        if (t < 0)
        {
            break;
        }
    }

    std::sort(v_allScore.begin(), v_allScore.end(), std::greater<float>());
    int numToKeep = std::min(W, static_cast<int>(v_allScore.size()));
    v_allScore.resize(numToKeep);
    return v_allScore;
}

} // namespace llm_less_decoder_gr
