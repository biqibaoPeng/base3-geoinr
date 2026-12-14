"""Evaluate sensitivity to z truncation with all folds and the exact trained weights.
Append 10 (200 m) and 20 (400 m) VTK layers on both sides; keep the original nodes.
Distances in the central slab remain eligible. No extrapolation of measurements.
"""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from geoinr_repro.training.basin import load, SeriesMLP, tensor
from geoinr.output import extract_iso_surfaces_from_grid
from vtkmodules.util.numpy_support import numpy_to_vtk
import pyvista as pv

@torch.no_grad()
def extend(d,data):
    out=d/'extension.npz'
    if out.is_file(): return
    p,i,u,scaler,grid,_=data
    with np.load(d/'distances.npz') as src:
        index,h,base,iso=(src[n] for n in ('index','horizon','residual','iso'))
    model=SeriesMLP(3,p,len(i.series.series_dict)).cuda()
    model.load_state_dict(torch.load(d/'weights.pt',weights_only=True))
    model.eval()
    nx,ny,nz=grid.dims
    dz=(grid.grid_vtk.GetBounds()[5]-grid.grid_vtk.GetBounds()[4])/(nz-1)
    slabs=[]
    for sign in [-1,1]:
        layer=grid.coords[:nx*ny] if sign<0 else grid.coords[-nx*ny:]
        coords=np.concatenate([layer+[0,0,sign*j*dz] for j in range(21)])
        pred=np.concatenate([model(tensor(scaler.transform(b)))[0].cpu().numpy()
                             for b in np.array_split(coords,5)])
        slabs.append((coords,pred))
    results={}
    for n in (10,20):
        new=base.copy()
        for coords,pred in slabs:
            count=(n+1)*nx*ny
            sub=pv.StructuredGrid()
            sub.points=coords[:count].copy()
            sub.dimensions=nx,ny,n+1
            # A point further from this slab than its original distance cannot improve.
            possible=np.abs(i.coords[index,2]-coords[0,2]) <= base+1e-6
            if not possible.any():continue
            for j,hs in i.series.series_dict.items():
                a=numpy_to_vtk(pred[:count,j].copy(),deep=True)
                a.SetName('scalar')
                sub.GetPointData().SetScalars(a)
                for level in hs:
                    mask=(h==level)&possible
                    if not mask.any():continue
                    _,surfaces=extract_iso_surfaces_from_grid(sub,'scalar',iso[[level]])
                    if not surfaces[0].n_cells: continue
                    points=pv.PolyData(i.coords[index[mask]])
                    points.compute_implicit_distance(surfaces[0],inplace=True)
                    new[mask]=np.minimum(new[mask],np.abs(points['implicit_distance']))
        assert np.isfinite(new).all()
        results['layers'+str(n)]=new
    np.savez_compressed(out,**results)
    print(d,*(round(np.mean([v[h==j].mean() for j in range(7)]),3) for v in (base,*results.values())),flush=True)
def main():
    for name in ('i','iu'):
        ds=[p.parent for p in sorted(Path('paper').glob(name+'_k*/distances.npz')) if not (p.parent/'extension.npz').exists()]
        if not ds: continue
        data=load(name=='iu')
        for d in ds: extend(d,data)
if __name__=='__main__':main()
