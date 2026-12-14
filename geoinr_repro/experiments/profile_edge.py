"""Diagnose mesh truncation without changing any held-out sample."""
import numpy as np
from geoinr_repro.training.basin import SeriesMLP, load, tensor
from pathlib import Path
import pyvista as pv
import torch

@torch.no_grad()
def check():
    for kind in ('i','iu'):
        p,i,u,scaler,grid,_=load(kind=='iu')
        s=i.series
        model=SeriesMLP(3,p,len(s.series_dict)).cuda()
        print(kind,grid.dims,grid.grid_vtk.GetBounds())
        for d in sorted(Path('paper').glob(kind+'_k*')):
            if not (d/'distances.npz').exists():continue
            a=np.load(d/'distances.npz')
            if a['residual'].max()<500: continue
            model.load_state_dict(torch.load(d/'weights.pt',weights_only=True))
            for n in np.where(a['residual']>500)[0]:
                k=a['index'][n]; h=a['horizon'][n]; j=next(j for j,hs in s.series_dict.items() if h in hs)
                xx=np.tile(i.coords[k],(601,1))
                xx[:,2]=np.arange(-300,301)+xx[:,2]
                f=model(tensor(scaler.transform(xx)))[0][:,j].cpu().numpy()-a['iso'][h]
                z=xx[abs(f).argmin(),2]
                print(d.name,k,h,round(a['residual'][n]),'z',round(i.coords[k,2],1),round(z,1),'above grid',round(z-grid.grid_vtk.GetBounds()[-1],1))
    b=pv.read('orig/geoinr/data/unconformities/marker_subset.vtp')
    mask=np.zeros(4708,bool)
    from scipy.spatial import cKDTree
    dist, ids=cKDTree(i.coords).query(b.points)
    assert not dist.any()
    print(np.unique(b['vtkOriginalPointIds']-ids,return_counts=True))
    mask[ids]=True
    print('missing 3519?',not mask[3519])
    for seed in range(10000):
        shuffled=np.random.RandomState(seed).permutation(len(mask))
        if mask[shuffled[:236]].sum()==0 or mask[shuffled[-236:]].sum()==0:print('seed',seed)
if __name__=='__main__':check()
