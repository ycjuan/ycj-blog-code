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

./build/test_decoder_cpu --D 16 --S 6 --T 3 --B 3 --runCpu 1 --runGpuV0 1 --runBruteForce 1
