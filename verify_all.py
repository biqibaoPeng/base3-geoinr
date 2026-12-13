"""Extra checks for the full run, including legacy replay and Table 3 controls."""
from pathlib import Path
import json,csv
import numpy as np
def read(path):
    return json.loads(path.read_text())

cases=sorted(p.parent for p in Path('paper').glob('*/eval.json'))
assert len(cases)==76
rows=[]
for d in cases:
    other=read(d/'recheck.json')
    primary=read(d/'eval.json')
    field='d_test_m' if '_k' in d.name else 'd_train_m'
    original=other['meters']
    assert other['torch'].startswith('1.10.2') and other['pyvista']=='0.33.2'
    np.testing.assert_allclose(original,primary[field],atol=0.01,rtol=0)
    rows.append([d.name,field,primary[field],original])
with open('recheck.csv','w',encoding='utf-8-sig',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['case','metric','current_m','legacy_m'])
    writer.writerows(rows)
for tag in ('0','1'):
    for variant in ('legacy','base'):
        d=Path('results')/f'cbaf_6_{tag}_{variant}'
        r=read(d/'metrics.json')
        curve=read(d/'curve.json')
        assert len(curve)==2000 and r['epoch']==2000
        for key in ['LI','LU']+(['LO'] if tag=='1' else []):
            assert r[key]==curve[-1][key] and np.isfinite(r[key])
for k in ('i','iu'):
    for v in ('','_k02_00','_k02_01'):
        d=Path('grid5000')/(k+v)
        tr=read(d/'train.json')
        assert tr['n_grid']==5000 and tr['epochs']==5000
        assert np.isfinite(list(read(d/'eval.json').values())).all()
print('Rechecked 76 models. Maximum absolute difference in metres:',max(abs(a-b) for _,_,a,b in rows))
