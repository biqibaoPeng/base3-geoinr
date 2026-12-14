"""Trace the reported CV means to the individual held-out distances. Run inside verified."""
from pathlib import Path
import csv
import numpy as np

def rows(path):
    with open(path,encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

layers = (0,10,20)
source=rows('cross_validation.csv')+rows('extension.csv')
refs={(x['case'],int(x['k']),int(x.get('extra_layers_each_side',0))): x for x in source}
assert len(refs)==24
records=[]
for case in ('i','iu'):
    for k in (2,5,10,20):
        contrib=np.zeros((3,4708))
        splits=np.full(4708,-1)
        scores=[]
        for fold in range(k):
            d=Path('paper')/f'{case}_k{k:02d}_{fold:02d}'
            with np.load(d/'distances.npz') as raw,np.load(d/'extension.npz') as extra:
                idx,h=raw['index'],raw['horizon']
                a=np.vstack([raw['residual'],extra['layers10'],extra['layers20']])
            assert np.all(splits[idx]==-1)
            splits[idx]=fold
            counts=np.bincount(h)
            assert len(counts)==7 and np.all(counts>0)
            assert np.all(np.diff(a,axis=0)<=1e-5)
            weights=1/(7*counts[h])
            contrib[:,idx]=a*weights/k
            scores.append((a*weights).sum(axis=1))
        assert np.all(splits>=0)
        for j,pad in enumerate(layers):
            s=np.array(scores)[:,j]
            r=refs[case,k,pad]
            np.testing.assert_allclose([s.mean(),s.min(),s.max()],[float(r[x+'_m']) for x in ('mean','min','max')],rtol=1e-10)
            np.testing.assert_allclose(contrib[j].sum(),s.mean(),rtol=1e-10)
            top=contrib[j].argmax()
            records.append([case,k,pad,s.mean(),s.min(),s.max(),top,splits[top],contrib[j,top],splits[3519],contrib[j,3519],contrib[j,291]])
with open('influence.csv','w',encoding='utf-8-sig',newline='') as f:
    writer=csv.writer(f)
    writer.writerow('case k layers mean_m min_m max_m largest_index largest_fold largest_contribution_m fold_3519 contribution_3519_m contribution_291_m'.split())
    writer.writerows(records)
for row in records[::3]:
    print(row[0],row[1], 'max contributor',int(row[6]),'contribution to mean',round(float(row[8]),3), 'of',round(float(row[3]),3))
