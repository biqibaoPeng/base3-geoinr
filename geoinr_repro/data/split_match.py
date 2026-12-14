"""Test exact membership only. This script has no access to model results."""
import numpy as np
from pathlib import Path
from geoinr_repro.data.split_audit import read_vtp
import json

def search():
    with np.load(Path(__file__).resolve().parents[2]/'data/published_split.npz') as split:
        iv=split['iv']
        uv=split['uv']
    m=read_vtp(Path('orig/geoinr/data/unconformities/markers.vtp').read_bytes())
    full=m['vtkOriginalPointIds'][iv]
    matches=[]
    for total,test in ((4708,iv),(4712,full)):
        mask=np.zeros(total,dtype=bool)
        mask[test]=True
        # Only folds with exactly 236 withheld points qualify for comparison.
        n=total%20
        for seed in [*range(10000),12345,123456,1234567,12345678,123456789,314159,271828,20230101]:
            rng=np.random.RandomState(seed)
            order=rng.permutation(total)
            for fold in np.flatnonzero(mask[order[:n*236:236]]):
                if np.all(mask[order[fold*236:(fold+1)*236]]):
                    unit_split=np.array_split(rng.permutation(11270),20)[fold]
                    matches.append(dict(count=total,fold=int(fold),seed=seed,unit_match=np.array_equal(np.sort(unit_split),uv)))
    result=dict(seed_range=[0,9999],extra=[12345,123456,1234567,12345678,123456789,314159,271828,20230101],exact_matches=matches)
    print(result)
    Path('split_match.json').write_text(json.dumps(result))
if __name__=='__main__': search()
