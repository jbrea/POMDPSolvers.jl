#!/bin/bash
# Runs the whole comparison, JOBS runs at a time, each on one core, into results/, then writes
# docs/src/benchmarks.md. About 3 hours with JOBS=10.
#
#   JOBS=10 bash benchmark/run_all.sh
#
# Needs: build_external.sh done; Julia 1.13 with benchmark/ and benchmark/pomdpsjl/ instantiated;
# uv (the Python side runs pomdp_solvers from python/ with the library in build/bundle).
set -uo pipefail
cd "$(dirname "$0")"
JOBS=${JOBS:-10}
R=results
mkdir -p $R/logs
export JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
JULIA=${JULIA:-julia}
# the Python side: pomdp_solvers from python/ (library in build/bundle), or PY set to an environment
# with a wheel, e.g. PY="uv run --no-project --with numpy --with <wheel URL> python"
PY=${PY:-"uv run --project ../python --with numpy python"}
JL="$JULIA --project=. --startup-file=no"
JLP="$JULIA --project=pomdpsjl --startup-file=no"
PROBLEMS="tiger hallway hallway2 tag rocksample78"
CAP=${CAP:-10800}  # seconds: a run that takes longer is stopped and reported missing

$PY external.py prepare
$PY external.py machine $R

# offline: a fresh run per budget
for p in $PROBLEMS; do for b in 10 100 600; do
  echo "$JL offline.jl sarsop $p $b $R/offline/$p/ours_sarsop_$b.json"
  echo "$JL offline.jl hsvi $p $b $R/offline/$p/ours_hsvi_$b.json"
  echo "$PY external.py appl $p $b $R/offline/$p/appl_$b.json"
  echo "$PY external.py zmdp $p $b $R/offline/$p/zmdp_$b.json"
  echo "$JLP pomdpsjl/pomdpsjl.jl sarsop $p $b $R/offline/$p/nativesarsop_$b.json"
  echo "$JLP pomdpsjl/pomdpsjl.jl sarsop_full $p $b $R/offline/$p/nativesarsop_full_$b.json"
done; done | xargs -P "$JOBS" -I{} bash -c "timeout $CAP {} >> $R/logs/offline.log 2>&1 || echo 'FAILED: {}' >> $R/logs/failed.log"
$PY external.py evaluate $R >> $R/logs/evaluate.log 2>&1

# online: a time budget per step
EPISODES=${EPISODES:-200}
for p in $PROBLEMS; do for t in 0.01 0.1; do
  for k in pomcp despot vopp; do echo "$JL online.jl $k $p $t $EPISODES $R/online/$p/ours_${k}_$t.json"; done
  for k in cpp_despot cpp_pomcp; do echo "$PY external.py $k $p $t $EPISODES $R/online/$p/${k}_$t.json"; done
  for k in pomcp despot; do echo "$JLP pomdpsjl/pomdpsjl.jl $k $p $t $EPISODES $R/online/$p/pomdpsjl_${k}_$t.json"; done
done; done | xargs -P "$JOBS" -I{} bash -c "timeout $CAP {} >> $R/logs/online.log 2>&1 || echo 'FAILED: {}' >> $R/logs/failed.log"

$PY external.py report $R ../docs/src/benchmarks.md > /dev/null
echo "done $(date)"
