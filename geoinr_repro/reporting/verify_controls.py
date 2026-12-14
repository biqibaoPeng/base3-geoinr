"""Run from the verified directory after extracting cpu_check.tar.gz."""
from pathlib import Path
import csv, json, sys, zipfile
import numpy as np
from geoinr_repro.artifacts.restore_weights import ARTIFACTS, manifest, sha256
from geoinr_repro.data.split_audit import derive

def read(p):
    return json.loads(Path(p).read_text())

def main():
    assert __debug__
    with np.load('published_split.npz') as split:
        direct=derive()
        for key in direct:
            np.testing.assert_array_equal(direct[key],split[key])
    vol=read('volume.json')
    assert vol['same_m3']/vol['valid_m3']==vol['volume_similarity']
    assert vol['node_similarity']==read('paper/iu/eval.json')['similarity']
    rows=[]
    weights=manifest(ARTIFACTS/'weights.sha256')
    metrics_only='--metrics-only' in sys.argv
    for normal in (0,1):
        for precision in (32,64):
            folder=Path('cpu_check')/f'normal{normal}_loss{precision}'
            curve=np.load(folder/'curve.npy')
            m=read(folder/'metrics.json')
            assert curve.shape==(2000,3) and m['epoch']==2000 and np.isfinite(curve).all()
            assert (curve[:,2]==0).all() if normal==0 else (curve[:,2]>0).all()
            np.testing.assert_array_equal(curve[-1],[m['LI'],m['LU'],m.get('LO',0)])
            weight=folder/'weights.pt'
            digest=weights[weight.as_posix()]
            if not metrics_only:
                with zipfile.ZipFile(weight) as z:
                    assert z.testzip() is None and any(name.endswith('data.pkl') for name in z.namelist())
                assert sha256(weight)==digest
            rows.append([normal,precision,m['LI'],m['LU'],m.get('LO',''),m['seconds_epoch'],digest])
    with open('cpu_check.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['normal','scalar_bits','LI','LU','LO','seconds_epoch','weights_sha256'])
        w.writerows(rows)
    with open('terminal.csv',encoding='utf-8-sig') as f:
        replay=list(csv.DictReader(f))
    assert len(replay)==24 and {(int(r['normal']),r['model'],int(r['evaluation_bits'])) for r in replay}=={
        (n,model,bits) for n in (0,1) for model in ('base','legacy','graph','double','loss32','loss64') for bits in (32,64)}
    for r in replay:
        assert bool(r['LO'])==bool(int(r['normal']))
        keys=['LI','LU']+(['LO'] if r['LO'] else [])
        assert all(np.isfinite(float(r[k])) and float(r[k])>=0 for k in keys)
    print('Verified 4 CPU curves, 24 fixed-weight metric records, split membership and volume fractions.')
if __name__=='__main__':main()
