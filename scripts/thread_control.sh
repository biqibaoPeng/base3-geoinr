#!/usr/bin/env bash
# Matched pairs, fixed Table 3 settings. Use only the original CPU environment.
set -euo pipefail
base="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$base:$base/work" LD_LIBRARY_PATH="$base/legacy/env/lib:${LD_LIBRARY_PATH:-}"
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
for n in 6 4 2 8 3 5 7
do
    mkdir -p "$base/legacy_threads$n"
    cd "$base/legacy_threads$n"
    if test -f cpu_legacy/normal0_loss32/metrics.json && test -f cpu_legacy/normal1_loss32/metrics.json; then continue; fi
    export MKL_NUM_THREADS=$n OMP_NUM_THREADS=$n
    "$base/legacy/env/bin/python" -u -c "from geoinr_repro.training import cpu_check as c; c.torch.set_num_threads($n); print('torch',c.torch.__version__); print('threads',c.torch.get_num_threads()); c.run(False,False); c.run(True,False)" >cpu_legacy.log 2>&1
    tail -1 cpu_legacy.log
done
