#pragma once

#include <chrono>
#include <sstream>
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

// A thrust execution-policy allocator that preallocates one fixed-size
// device buffer up front and hands it out for every subsequent
// thrust::sort/sort_by_key etc. call, instead of letting thrust cudaMalloc
// temp storage on every call. Grow (reallocate) explicitly via malloc() if a
// bigger buffer is ever needed; allocate() throws if the request exceeds
// what's been reserved.
// Adapted from thrust_custom_allocator/run_thrust_sort_with_custom_allocator.cu
struct StaticThrustAllocator
{
    using value_type = char;

    void malloc(size_t numBytes)
    {
        free();
        CHECK_CUDA(cudaMalloc(&d_arr, numBytes));
        numBytesAllocated = numBytes;
    }

    void free()
    {
        if (d_arr != nullptr)
        {
            cudaFree(d_arr);
            d_arr             = nullptr;
            numBytesAllocated = 0;
        }
    }

    char* allocate(std::ptrdiff_t numBytesAsked)
    {
        if (static_cast<size_t>(numBytesAsked) > numBytesAllocated)
        {
            std::ostringstream errorMsg;
            errorMsg << "[StaticThrustAllocator::allocate] numBytesAsked > numBytesAllocated: "
                     << "numBytesAsked = " << numBytesAsked << ", numBytesAllocated = " << numBytesAllocated;
            throw std::runtime_error(errorMsg.str());
        }
        return d_arr;
    }

    void deallocate(char*, size_t) { }

    char*  d_arr             = nullptr;
    size_t numBytesAllocated = 0;
};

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
