"""Evaluate only the externally recoverable holdout, separate from k-fold means."""
from pathlib import Path
import json
import numpy as np
from geoinr_repro.data.split_audit import derive

def train():
    import torch
    from geoinr_repro.training import basin
    from geoinr_repro.evaluation.evaluate import evaluate
    assert torch.cuda.is_available() and not basin.ARCHIVE
    direct=derive()
    with np.load(Path(__file__).resolve().parents[2]/'data/published_split.npz') as split:
        for name in ('it','iv','ut','uv'):
            np.testing.assert_array_equal(split[name],direct[name])
    for case in ['i','iu']:
        data=basin.load(case=='iu')
        idx=[direct[key] if key[0]=='i' or case=='iu' else np.array([],dtype=int) for key in ('it','iv','ut','uv')]
        dst=Path('published')/case
        if not (dst/'train.json').exists():
            with torch.cuda.stream(torch.cuda.Stream()):
                basin.train(data,20,-1,*idx,dst)
            torch.cuda.synchronize()
            info=json.loads((dst/'train.json').read_text())
            info.update(split_source='marker_subset and unit_subset',fold=None,k=None,seed_use='initialization only')
            (dst/'train.json').write_text(json.dumps(info))
        with np.load(dst/'split.npz') as saved:
            for name,value in zip(('it','iv','ut','uv'),idx):
                np.testing.assert_array_equal(value,saved[name])
        if not (dst/'eval.json').exists():
            evaluate(dst,data)
        with np.load(dst/'distances.npz') as scores:
            np.testing.assert_array_equal(scores['index'],direct['iv'])
            h,r=scores['horizon'],scores['residual']
            assert np.isfinite(r).all() and np.array_equal(np.unique(h),np.arange(7))
            score=np.mean([r[h==level].mean() for level in range(7)])
        np.testing.assert_allclose(score,json.loads((dst/'eval.json').read_text())['d_test_m'])
        print(case,'single subset holdout only',score,flush=True)
        del data
if __name__=='__main__':train()
