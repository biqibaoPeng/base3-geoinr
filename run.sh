#!/usr/bin/env bash
# Prepare the input and run both article cases on Linux + CUDA.
set -euo pipefail
cd "$(dirname "$0")"
bash setup.sh
source .venv/bin/activate
export PYTHONPATH="$PWD/work" OMP_NUM_THREADS=4 MPLBACKEND=Agg
unset OUT UNITS SEED GEOINR_ARCHIVE
if [ ! -f refs/SK_2km_10m_2022SK_vo_2km_10m_2022_Strat_code@@ ]; then python -u reference.py; fi
python -u outcrop.py | tee outcrop.log
python -u precision.py | tee precision.log
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -u precision.py independent double deterministic | tee precision2.log
python -u precision.py batch batch_historical | tee precision3.log
UNITS=units.vtp python -u basin.py i iu | tee basin2.log
UNITS=units.vtp python -u evaluate.py i iu | tee eval_iu.log
export OUT=paper
mkdir -p paper
if [ ! -d paper/i ]; then cp -r results/i paper/; fi
python -u basin.py iu | tee train_paper.log
python -u evaluate.py i iu | tee eval_paper.log
python -u cv.py | tee cv.log
python -u extended.py | tee extension.log
OUT=archive GEOINR_ARCHIVE=1 python -u cv.py 2 | tee archive.log
OUT=grid5000 python -u grid5000.py 2 | tee grid5000.log
python diagnose.py >diag.log
python profile_edge.py >profile2.log
python report.py
