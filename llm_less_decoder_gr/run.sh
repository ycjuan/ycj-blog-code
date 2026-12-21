#!/bin/bash

set -e

REBUILD=0
while getopts "a" opt; do
    case $opt in
        a) REBUILD=1 ;;
    esac
done

if [ "$REBUILD" -eq 1 ] || [ ! -d build ]; then
    rm -rf build
    mkdir -p build
    cd build
    cmake ..
    make -j 4
    cd ..
fi

echo "=== Run 0: small config with brute-force correctness check (CPU + GPU) ==="
./build/test_decoder_cpu --D 16 --S 6 --T 3 --W 3 --concurrency 1,4 --runCpu 1 --runGpu 1 --runBruteForce 1

echo ""
echo "=== Run 1: GPU only (no CPU, no brute-force) ==="
./build/test_decoder_cpu --D 1024 --S 8192 --T 3 --W 5000 --trials 100 --concurrency 1,2,4,8 --runCpu 0 --runGpu 1 --runBruteForce 0
