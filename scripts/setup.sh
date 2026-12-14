#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

echo 'bebded85c6d6dbb3bb11290bec075aca604e83b46344cf29fb8a6f2cdf0e3032  data/geoinr-upstream.tar.gz' | sha256sum -c -
if [ ! -d orig/geoinr ]; then
    mkdir -p orig
    tar xzf data/geoinr-upstream.tar.gz -C orig
fi
if [ ! -d work/geoinr ]; then cp -r orig work; fi
sed -i 's/"TkAgg"/"Agg"/' work/geoinr/utils/plot_utils.py
sed -i 's/units = torch.ones(n_grid).long()/units = torch.ones(n_grid, device=scalar_fields.device).long()/' work/geoinr/utils/model_processing.py

if [ ! -e .venv/bin/activate ]; then python -m venv --system-site-packages .venv; fi
source .venv/bin/activate
python -c 'import torch; assert torch.cuda.is_available(), "Install CUDA-enabled PyTorch according to README.md"; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())'
python -m pip install -r requirements/train.txt
export PYTHONPATH="$PWD:$PWD/work" OMP_NUM_THREADS=4 MPLBACKEND=Agg
python -m geoinr_repro.data.audit_inputs >audit.log
python -m geoinr_repro.data.wells >wells.log
python -m geoinr_repro.data.prepare
