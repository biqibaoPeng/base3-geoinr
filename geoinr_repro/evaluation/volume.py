"""Fig 11, nearest-neighbour labels integrated over the common valid volume."""
import json
from pathlib import Path
import numpy as np
from geoinr_repro.data.split_audit import read_vtp

def axis(source,ref):
    mid_s=(source[1:]+source[:-1])/2
    mid_r=(ref[1:]+ref[:-1])/2
    assert ref[0]<=source[0]<source[-1]<=ref[-1]
    edges=np.unique(np.r_[source[0],source[-1],mid_s,mid_r[(mid_r>source[0])&(mid_r<source[-1])]])
    centers=(edges[1:]+edges[:-1])/2
    width=np.diff(edges)
    np.testing.assert_allclose(width.sum(),source[-1]-source[0])
    return np.searchsorted(mid_s,centers),np.searchsorted(mid_r,centers),width

def run():
    src=Path('orig/geoinr/data/unconformities')
    pts=np.vstack([read_vtp((src/(name+'.vtp')).read_bytes())['Points'] for name in ('markers','units')])
    geo=[np.linspace(x,y,n) for x,y,n in zip(pts.min(0),pts.max(0),(124,196,174))]
    ref=[o+np.arange(n)*h for o,n,h in zip([119000,5406000,-4500],[335,525,699],[2000,2000,10])]
    array=np.memmap(next(Path('refs').glob('*Strat_code@@')),dtype='>f4',mode='r',shape=(525,335,699))
    labels=np.load('paper/iu/units.npy').reshape(174,196,124).transpose(1,2,0)
    x,y,z=[np.rint((a-b[0])/(b[1]-b[0])).astype(int) for a,b in zip(geo,ref)]
    raw=array[np.ix_(y,x,z)]
    valid=(raw>=1)&(raw<=51)
    agree=(np.maximum(raw-44,0)==labels)&valid
    prior=json.loads(Path('paper/iu/eval.json').read_text())
    assert valid.sum()==prior['n_compared'] and agree.sum()==prior['n_same']
    (gx,rx,dx),(gy,ry,dy),(gz,rz,dz)=[axis(a,b) for a,b in zip(geo,ref)]
    areas=np.outer(dx,dz)
    total=same=0.
    for i,j,w in zip(gy,ry,dy):
        r=array[j][np.ix_(rx,rz)]
        v=(r>=1)&(r<=51)
        a=(np.maximum(r-44,0)==labels[i][np.ix_(gx,gz)])&v
        total+=w*areas[v].sum()
        same+=w*areas[a].sum()
    assert 0<same<=total<=np.prod(pts.max(0)-pts.min(0))
    data=dict(node_similarity=prior['similarity'],volume_similarity=same/total,valid_m3=total,same_m3=same)
    print(data,flush=True)
    Path('volume.json').write_text(json.dumps(data,allow_nan=False))
if __name__=='__main__': run()
