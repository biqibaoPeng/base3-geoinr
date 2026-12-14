"""Attribute the reported group means and maximum folds to individual test points."""
from pathlib import Path
import csv
import numpy as np

def collect(root, k, case):
    folds=[]
    positions={}
    for fold in range(k):
        with np.load(Path(root)/f'{case}_k{k:02d}_{fold:02d}'/'distances.npz') as archive:
            scores=archive['residual']
            h=archive['horizon']
            index=archive['index']
        contributions=scores/(7*np.bincount(h)[h])
        folds.append((float(contributions.sum()),fold))
        for j,ix in enumerate(index):
            assert ix not in positions
            positions[ix]=(float(contributions[j]),float(scores[j]),fold)
    assert len(positions)==4708
    maximum,max_fold=max(folds)
    biggest=max((w,ix,d,f) for ix,(w,d,f) in positions.items() if f==max_fold)
    share,point,distance,_=biggest
    edge,edge_dist,edge_fold=positions[3519]
    with open('cross_validation.csv' if root=='paper' else 'buffer_cv.csv' if root=='buffer05' else 'seed0_cv.csv',
              encoding='utf-8-sig') as file:
        rule=next(r for r in csv.DictReader(file) if r['case']==case and int(r['k'])==k)
    mean=np.mean([f[0] for f in folds])
    np.testing.assert_allclose([mean,maximum],[float(rule['mean_m']),float(rule['max_m'])],rtol=1e-11)
    return [root,case,k,mean,maximum,max_fold,point,distance,share,edge_fold,edge_dist,edge/k]

def main():
    header='source case k mean_m max_m max_fold max_fold_top_point max_fold_top_distance_m max_fold_top_contribution_m fold_3519 distance_3519_m mean_contribution_3519_m'
    with open('cv_dominant.csv','w',encoding='utf-8-sig',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(header.split())
        for source,sizes in [('paper',(2,5,10,20)),('buffer05',(2,5,10,20)),('buffer05_seed0',(2,5))]:
            for case in ('i','iu'):
                for k in sizes:
                    writer.writerow(collect(source,k,case))
if __name__=='__main__':main()
