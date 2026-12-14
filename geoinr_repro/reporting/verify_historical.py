"""Recompute the two-fold results for the legacy training comparisons."""
import csv
import json
from pathlib import Path
import sys
import zipfile
import numpy as np

METRICS_ONLY = '--metrics-only' in sys.argv

def fold_scores(root,kind):
    scores=[]
    for fold in range(2):
        stem=f'{kind}_k02_{fold:02d}'
        folder=Path(root)/stem
        with np.load(Path('paper')/stem/'split.npz') as reference,np.load(folder/'split.npz') as split:
            for key in ('it','iv','ut','uv'):
                expected=reference[key]
                if root=='full_units_buffer05' and key.startswith('u'):
                    extra=np.loadtxt('excluded.csv',delimiter=',',skiprows=1,usecols=0,dtype=int)
                    keep=np.setdiff1d(np.arange(11320),extra)
                    parts=np.array_split(np.random.RandomState(42).permutation(extra),2)
                    expected=np.sort(np.r_[keep[expected],parts[fold if key=='uv' else 1-fold]])
                np.testing.assert_array_equal(split[key],expected)
            test_index=reference['iv']
        training=json.loads((folder/'train.json').read_text())
        if root not in ('full_units_buffer05','buffer05_5000'):
            software=(json.loads((folder/'software.json').read_text()) if root=='legacy_graph' else training)
            assert software['torch'].startswith('1.10.2') and software['cuda']=='11.3'
        assert training['epochs']==5000 and training['n_grid']==(5000 if root=='buffer05_5000' else 4914)
        if root=='buffer05_5000':
            bounds=json.loads((folder/'domain.json').read_text())
            assert bounds['n_grid']==5000 and bounds['xy_buffer']==bounds['z_buffer']==.05
        assert len(test_index)==2354 and training['n_i']==2354
        expected_units=5660 if root=='full_units_buffer05' else 5635 if kind=='iu' else 0
        assert training['n_u']==expected_units
        curve=np.load(folder/'curve.npy')
        assert np.all(np.isfinite(curve)) and curve.shape==(5000,3)
        np.testing.assert_array_equal(curve[-1],[training['LI'],training.get('LU',0),training['Lglobal']])
        if not METRICS_ONLY or (folder/'weights.pt').is_file():
            with zipfile.ZipFile(folder/'weights.pt') as archive:
                assert archive.testzip() is None
        with np.load(folder/'distances.npz') as dist:
            np.testing.assert_array_equal(dist['index'],test_index)
            labels,residual=dist['horizon'],dist['residual']
            assert np.all(np.isfinite(residual)) and (residual>=0).all()
            assert np.array_equal(np.unique(labels),np.arange(7))
            mean=np.mean([residual[labels==layer].mean() for layer in range(7)])
        np.testing.assert_allclose(mean,json.loads((folder/'eval.json').read_text())['d_test_m'],rtol=1e-10)
        scores.append(mean)
    return scores

def main(partial=False):
    assert __debug__
    rows=[]
    for root in ('legacy_graph','upstream/default','upstream/buffer05','full_units_buffer05','buffer05_5000'):
        for kind in ('i','iu'):
            if root=='full_units_buffer05' and kind=='i':
                continue
            if partial and not all((Path(root)/f'{kind}_k02_{fold:02d}'/'eval.json').exists() for fold in range(2)):
                continue
            scores=fold_scores(root,kind)
            rows.append([root,kind,np.mean(scores),min(scores),max(scores)])
    if not partial:assert len(rows)==9
    with open('historical_cv.csv','w',encoding='utf-8-sig',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(['source','case','mean_m','min_m','max_m'])
        writer.writerows(rows)
    print(*rows,sep='\n')
if __name__=='__main__':main('--partial' in sys.argv)
