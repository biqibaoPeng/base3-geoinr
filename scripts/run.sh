#!/usr/bin/env bash
# Prepare the input and run both article cases on Linux + CUDA.
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/setup.sh
source .venv/bin/activate
export PYTHONPATH="$PWD:$PWD/work" OMP_NUM_THREADS=4 MPLBACKEND=Agg
unset OUT UNITS SEED GEOINR_ARCHIVE
if [ ! -f refs/SK_2km_10m_2022SK_vo_2km_10m_2022_Strat_code@@ ]; then python -u -m geoinr_repro.data.reference; fi
python -u -m geoinr_repro.training.outcrop | tee outcrop.log
python -u -m geoinr_repro.training.precision | tee precision.log
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -u -m geoinr_repro.training.precision independent double deterministic | tee precision2.log
python -u -m geoinr_repro.training.precision batch batch_historical | tee precision3.log
UNITS=units.vtp python -u -m geoinr_repro.training.basin i iu | tee basin2.log
UNITS=units.vtp python -u -m geoinr_repro.evaluation.evaluate i iu | tee eval_iu.log
export OUT=paper
mkdir -p paper
if [ ! -d paper/i ]; then cp -r results/i paper/; fi
python -u -m geoinr_repro.training.basin iu | tee train_paper.log
python -u -m geoinr_repro.evaluation.evaluate i iu | tee eval_paper.log
python -u -m geoinr_repro.experiments.cv | tee cv.log
python -u -m geoinr_repro.evaluation.extended | tee extension.log
OUT=archive GEOINR_ARCHIVE=1 python -u -m geoinr_repro.experiments.cv 2 | tee archive.log
OUT=grid5000 python -u -m geoinr_repro.experiments.grid5000 2 | tee grid5000.log
python -m geoinr_repro.experiments.diagnose >diag.log
python -m geoinr_repro.experiments.profile_edge >profile2.log
python -m geoinr_repro.reporting.report
