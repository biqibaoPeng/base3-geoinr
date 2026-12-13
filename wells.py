"""Audit correspondence to adjacent formations and the author's published unit subset."""
from pathlib import Path
import numpy as np, pyvista as pv
from scipy.spatial import cKDTree
from collections import Counter
root=Path('orig/geoinr/data/unconformities')
i=pv.read(root/'markers.vtp')
u=pv.read(root/'units.vtp')
b=pv.read(root/'unit_subset.vtp')
xy=np.unique(i.points[:,:2],axis=0)
d,j=cKDTree(xy).query(u.points[:,:2])
print(len(xy),np.quantile(d,[0,.5,.99,1]))
labels=u[u.array_names[0]]
missing=np.ones(u.n_points,bool)
missing[cKDTree(u.points).query(b.points)[1]]=False
invalid=[]
reasons=Counter()
for well in np.unique(j):
    picks=i.points[(i.points[:,:2]==xy[well]).all(1),2]
    levels=i['level'][(i.points[:,:2]==xy[well]).all(1)]
    for code in np.unique(labels[j==well]):
        idx=np.flatnonzero((j==well)&(labels==code))
        z=u.points[idx,2]
        above=picks[levels==code]; below=picks[levels==code+1]
        if len(above)==1 and len(below)==1 and above[0]>max(z) and below[0]<min(z):
            continue
        invalid.extend(idx)
        reasons[(int(code),len(above),len(below))]+=len(idx)
        if code==50 or len(invalid)<=12:
            print(idx[0],len(idx),int(code),min(z),max(z),above,below,missing[idx].sum())
print('excluded by adjacency',len(invalid),reasons,'in subset',sum(~missing[invalid]))
print('missing full intervals with >1 point')
for key,n in Counter(zip(j,labels)).items():
    if n>1:
        ids=np.flatnonzero((j==key[0])&(labels==key[1]))
        if missing[ids].all():
            print(ids[0],n,key[1],xy[key[0]])
