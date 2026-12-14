from pathlib import Path
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree
i=pv.read('orig/geoinr/data/unconformities/markers.vtp')
for file in sorted(Path('paper').glob('*_k*/distances.npz')):
    with np.load(file) as a:
        d,h,idx=a['residual'],a['horizon'],a['index']
    with np.load(file.parent/'split.npz') as z:
        it=z['it']
    m=np.array([d[h==j].mean() for j in range(7)])
    if d.max()<500:continue
    j=d.argmax()
    k=idx[j]
    train=it[i['level'][it]==h[j]+45]
    print(file.parent.name,round(m.mean(),2),k,int(i['level'][k]),np.round(i.points[k],1),int(d[j]),int(cKDTree(i.points[train]).query(i.points[k])[0]),len(d[h==h[j]]),np.round(m,1))
for code in range(45,52):
    ids=np.flatnonzero(i['level']==code)
    d=cKDTree(i.points[ids]).query(i.points[ids],k=2)[0][:,1]
    print(code,ids[d.argmax()],np.round(i.points[ids[d.argmax()]],1),int(d.max()))
