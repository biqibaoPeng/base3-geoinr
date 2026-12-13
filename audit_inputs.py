from pathlib import Path
import numpy as np, pyvista as pv
from scipy.spatial import cKDTree
root=Path('orig/geoinr/data/unconformities')
for stem in ('marker','unit'):
    a=pv.read(root/(stem+'s.vtp'))
    b=pv.read(root/(stem+'_subset.vtp'))
    print(stem,a.array_names,b.array_names,a.points.dtype,b.points.dtype,len(a.points),len(b.points))
    d,ia=cKDTree(a.points).query(b.points)
    print('match',np.quantile(d,[0,.5,.9,1]),len(np.unique(ia)),np.all(np.diff(ia)>0),ia[:10])
    if stem=='marker':
        print('ids',a['vtkOriginalPointIds'][:10],b['vtkOriginalPointIds'][:10])
        print('subset levels',np.unique(b['level'],return_counts=True))
        print('held out',np.setdiff1d(np.arange(a.n_points),ia)[:25])
    else:
        print('units',np.unique(a[a.array_names[0]],return_counts=True),np.unique(b[b.array_names[0]],return_counts=True))
        print('last mapped',ia[-12:])
        print('xy ranges',np.unique(a.points[:,:2],axis=0).shape,np.unique(b.points[:,:2],axis=0).shape)
        rem=np.setdiff1d(np.arange(a.n_points),ia)
        print('rem',rem[:15],rem[-15:])
        print('longest consecutive',max(len(q) for q in np.split(rem,np.flatnonzero(np.diff(rem)!=1)+1)))
