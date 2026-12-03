#!/bin/bash
# Builds the C++ solvers the benchmark compares with, from their public sources, into external/,
# and copies the problem files from APPL's examples into problems/. Needs git, a C++ compiler,
# cmake, make, bison and flex (ZMDP), curl.
#
#   bash benchmark/build_external.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p external problems
cd external
clone() {  # repository, commit
  local dir; dir=$(basename "$1" .git)
  [ -d "$dir" ] || git clone -q "$1" "$dir"
  git -C "$dir" checkout -q "$2"
}
clone https://github.com/AdaCompNUS/sarsop.git d914110   # APPL: pomdpsol, pomdpconvert
clone https://github.com/trey0/zmdp.git d07d4f9          # ZMDP: HSVI2
clone https://github.com/AdaCompNUS/despot.git 37a3e21   # DESPOT and POMCP (pomdpx models)

(cd sarsop/src && make -j4 > ../../sarsop_make.log 2>&1) && echo "APPL built"
(cd zmdp/src && make install -j1 > ../../zmdp_make.log 2>&1) && echo "ZMDP built"  # ZMDP builds serially
(cd despot && mkdir -p build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release > ../../despot_cmake.log 2>&1 \
  && make -j4 > ../../despot_make.log 2>&1) && echo "DESPOT built"
(cd despot/examples/pomdpx_models && make -j4 > ../../../despot_pomdpx.log 2>&1) && echo "DESPOT pomdpx built"

for f in Tiger Hallway Hallway2 TagAvoid RockSample_7_8; do cp sarsop/examples/POMDP/$f.pomdp ../problems/; done
echo "problems copied"
