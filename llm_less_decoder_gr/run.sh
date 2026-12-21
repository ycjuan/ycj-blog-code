#!/bin/bash

set -e

rm -rf build
mkdir -p build
cd build
cmake ..
make -j 4
./test_decoder_cpu --D 16 --S 6 --T 3 --B 3 --runCpu 1 --runBruteForce 1
