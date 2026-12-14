#!/usr/bin/env bash
# Recreate the historical environment inside the run directory. Host python >=3.11.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH="$PWD:$PWD/work" OMP_NUM_THREADS=4 MPLBACKEND=Agg
export UV_PYTHON_INSTALL_DIR="$PWD/legacy/python" UV_CACHE_DIR="$PWD/legacy/cache" UV_HTTP_TIMEOUT=120
mkdir -p legacy
python -m pip install uv==0.13.14 zstandard
if [ ! -e legacy/env/bin/python ]; then uv venv --python 3.8 legacy/env; fi
uv pip install --python legacy/env/bin/python numpy==1.22.4 pandas==1.4.0 scikit-learn==1.0.2 matplotlib==3.5.1 vtk==9.1.0 pyvista==0.33.2 scipy==1.8.1 seaborn==0.11.2 typing_extensions pillow==9.5.0 protobuf==3.20.3 tensorboard==2.2.1
python -m geoinr_repro.environment.legacy_setup
export LD_LIBRARY_PATH="$PWD/legacy/env/lib:${LD_LIBRARY_PATH:-}"
legacy/env/bin/python -u -m geoinr_repro.training.legacy_outcrop | tee legacy_outcrop.log
