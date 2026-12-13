"""Recompute article metrics for the terrain-clipped replay."""
import csv
import json
from pathlib import Path
import numpy as np

def main():
    rows=[]
    for case in ('i','iu'):
        for count in (2,5,10,20):
            distances=[]
            for fold in range(count):
                name=f'{case}_k{count:02d}_{fold:02d}'
                result=Path('topography')/name
                with np.load(Path('buffer05')/name/'distances.npz') as reference, np.load(result/'distances.npz') as data:
                    for key in ('index','horizon','iso'):
                        np.testing.assert_array_equal(reference[key],data[key])
                    assert np.all(np.isfinite(data['residual'])) and np.all(data['residual']>=0)
                    value=np.mean([data['residual'][data['horizon']==h].mean() for h in range(7)])
                np.testing.assert_allclose(value,json.loads((result/'eval.json').read_text())['d_test_m'],rtol=1e-10)
                distances.append(value)
            rows.append([case,count,np.mean(distances),min(distances),max(distances)])
    assert len(rows)==8
    with open('topography_cv.csv','w',encoding='utf-8-sig',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(['case','k','mean_m','min_m','max_m'])
        writer.writerows(rows)
    print(*rows,sep='\n')

if __name__=='__main__':main()
