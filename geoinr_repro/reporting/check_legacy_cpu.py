"""Verify the PyTorch 1.10.2 CPU repeat of Table 3 from within verified/."""
import csv,json,sys,zipfile
from pathlib import Path
import numpy as np
def check():
    assert __debug__
    rows=[]
    log=Path('cpu_legacy.log').read_text()
    assert log.splitlines()[0]=='torch 1.10.2'
    for n in (0,1):
        d=Path('cpu_legacy')/f'normal{n}_loss32'
        curve=np.load(d/'curve.npy')
        metrics=json.loads((d/'metrics.json').read_text())
        assert curve.shape==(2000,3) and np.isfinite(curve).all() and metrics['epoch']==len(curve)
        np.testing.assert_array_equal(curve[-1],[metrics['LI'],metrics['LU'],metrics.get('LO',0)])
        base=json.loads((Path('results')/f'cbaf_6_{n}_legacy'/'curve.json').read_text())[0]
        np.testing.assert_allclose(curve[0],[base['LI'],base['LU'],base.get('LO',0)],rtol=3e-5,atol=1e-6)
        assert f'{d.as_posix()} 2000' in log
        if '--metrics-only' not in sys.argv:
            with zipfile.ZipFile(d/'weights.pt') as z:
                assert z.testzip() is None
        rows.append([n,metrics['LI'],metrics['LU'],metrics.get('LO',''),metrics['seconds_epoch']])
    with open('cpu_legacy.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['normal','LI','LU','LO','seconds_epoch'])
        w.writerows(rows)
    print('Validated CPU PyTorch 1.10.2',rows)
if __name__=='__main__':check()
