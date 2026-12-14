"""Repeat the paper's KFold protocol with seed 0 under the uniform 5% buffer."""
from pathlib import Path
import gc, json, sys
import numpy as np
import torch
from geoinr_repro.training import basin
from geoinr_repro.experiments.buffer_cv import enlarged
from geoinr_repro.evaluation.evaluate import evaluate

def run(kind, k):
    data = enlarged(kind)
    _, interface, units, *_ = data
    rng = np.random.RandomState(0)
    interface_splits = basin.indices(len(interface.coords), k, rng)
    unit_splits = (basin.indices(len(units.coords), k, rng) if units is not None
                   else [(np.empty(0, int), np.empty(0, int))] * k)
    distances = []
    for fold, (markers, samples) in enumerate(zip(interface_splits, unit_splits)):
        indices = (*markers, *samples)
        out = Path('buffer05_seed0') / f'{kind}_k{k:02d}_{fold:02d}'
        if not (out / 'train.json').exists():
            basin.train(data, k, fold, *indices, out)
        with np.load(out / 'split.npz') as saved:
            for name, index in zip(('it', 'iv', 'ut', 'uv'), indices):
                np.testing.assert_array_equal(saved[name], index)
        if not (out / 'eval.json').exists():
            evaluate(out, data)
        m = json.loads((out / 'eval.json').read_text())
        distances.append(m['d_test_m'])
        interface.series.set_mean_scalar_values_for_series(None)
        gc.collect()
    print('COMPLETE', kind, k, np.mean(distances), min(distances), max(distances), flush=True)

if __name__ == '__main__':
    # SEED also seeds model initialization. The pretrained weights are fixed.
    assert basin.SEED == 0 and not basin.ARCHIVE
    counts = tuple(map(int, sys.argv[1:])) or (2, 5)
    with torch.cuda.stream(torch.cuda.Stream()):
        for k in counts:
            for kind in ('i', 'iu'):
                run(kind, k)
