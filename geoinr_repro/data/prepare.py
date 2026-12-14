"""Reconstruct the 11,270-unit sample set without using model predictions."""
from pathlib import Path
import pyvista as pv
import numpy as np
from scipy.spatial import cKDTree
root=Path('work/geoinr/data/unconformities')
i,u,b=[pv.read(root/(n+'.vtp')) for n in ('markers','units','unit_subset')]
labels=np.asarray(u[u.array_names[0]])
# Deep units without either of the two corresponding deep markers at the well.
nearest=cKDTree(i.points[i['level']>=50,:2]).query(u.points[:,:2])[0]
bad=(labels>=50)&(nearest>20)
assert np.array_equal(bad,(labels>=50)&(nearest>5000))
assert bad.sum()==50 and np.unique(u.points[bad,:2],axis=0).shape[0]==4
assert (np.unique(labels[bad],return_counts=True)[1]==[46,4]).all()
d,source=cKDTree(u.points).query(b.points)
assert (d==0).all() and len(np.unique(source))==10706 and not bad[source].any()
assert np.all(labels[source]==b[b.array_names[0]])
assert i.n_points==4708 and u.n_points==11320
data=pv.PolyData(u.points[~bad])
data['unit']=labels[~bad]
data.save(root/'units_paper.vtp')
np.savetxt('excluded.csv',np.c_[np.flatnonzero(bad),u.points[bad],labels[bad],nearest[bad]],fmt=['%d','%.7f','%.7f','%.10f','%d','%.5f'],delimiter=',',header='index,x,y,z,unit,nearest_deep_xy_m',comments='')
print(data.n_points,nearest[bad].min(),nearest[~bad & (labels>=50)].max())
