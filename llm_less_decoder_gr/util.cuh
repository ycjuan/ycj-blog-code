#pragma once

#include <chrono>
#include <stdexcept>
#include <string>

#define CHECK_CUDA(func)                                                                                               \
    {                                                                                                                  \
        cudaError_t status = (func);                                                                                   \
        if (status != cudaSuccess)                                                                                     \
        {                                                                                                              \
            std::string error = "[llm_less_decoder_gr] CUDA API failed at line " + std::to_string(__LINE__)            \
                                + " with error: " + cudaGetErrorString(status) + "\n";                                 \
            throw std::runtime_error(error);                                                                           \
        }                                                                                                              \
    }

class Timer
{
public:
    void tic() { start_ = std::chrono::high_resolution_clock::now(); }

    float tocMs()
    {
        auto                      stop     = std::chrono::high_resolution_clock::now();
        std::chrono::microseconds duration = std::chrono::duration_cast<std::chrono::microseconds>(stop - start_);
        float                     timeMs   = duration.count() / 1000.0;
        return timeMs;
    }

private:
    std::chrono::high_resolution_clock::time_point start_;
};
