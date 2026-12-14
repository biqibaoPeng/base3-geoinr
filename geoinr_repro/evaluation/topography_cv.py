"""Measure the test distance after clipping predicted surfaces to the public Gocad top."""
from pathlib import Path
import json
import numpy as np
import pyvista as pv
import torch
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt
from vtkmodules.util.numpy_support import numpy_to_vtk
from geoinr_repro.training import basin
from geoinr_repro.experiments.buffer_cv import enlarged
from geoinr.output import extract_iso_surfaces_from_grid

def terrain():
    path=next(Path('refs').glob('*Strat_code@@'))
    voxels=np.memmap(path,dtype='>f4',mode='r',shape=(525,335,699))
    elevations=np.full(voxels.shape[:2],np.nan)
    for row in range(voxels.shape[0]):
        reversed_row=voxels[row,:,::-1]
        valid=(reversed_row>=1)&(reversed_row<=51)
        present=valid.any(axis=1)
        elevations[row,present]=2480-10*valid[present].argmax(axis=1)
    missing=~np.isfinite(elevations)
    nearest=distance_transform_edt(missing,return_distances=False,return_indices=True)
    filled=elevations[tuple(nearest)]
    print('Gocad top',float(filled.min()),float(filled.max()),'source columns',int((~missing).sum()),flush=True)
    return RegularGridInterpolator((5406000+2000*np.arange(525),119000+2000*np.arange(335)),
                                   filled,bounds_error=True)

@torch.no_grad()
def measure(d,data,top,coords,grid):
    name=d.name
    folder=Path('topography')/name
    if (folder/'eval.json').exists():return
    p,i,_,scaler,_,_=data
    series=i.series.series_dict
    model=basin.SeriesMLP(3,p,len(series)).cuda()
    model.load_state_dict(torch.load(d/'weights.pt',weights_only=True))
    model.eval()
    with np.load(d/'distances.npz') as ref:
        ids,h,iso=(ref[key] for key in ('index','horizon','iso'))
    original=torch.as_tensor(scaler.transform(coords),dtype=torch.float32)
    output=np.concatenate([model(x.cuda())[0].cpu().numpy() for x in torch.split(original,65536)])
    distances=np.empty(len(ids))
    for j,levels in series.items():
        array=numpy_to_vtk(np.ascontiguousarray(output[:,j]),deep=True)
        array.SetName('scalar')
        grid.GetPointData().SetScalars(array)
        _,surfaces=extract_iso_surfaces_from_grid(grid,'scalar',iso[levels])
        for index,surface in zip(levels,surfaces):
            surface.point_data['clearance']=top(surface.points[:,[1,0]])-surface.points[:,2]
            clipped=surface.clip_scalar(scalars='clearance',value=0.0,invert=False)
            assert clipped.n_cells>0 and clipped.point_data['clearance'].min()>-1e-4
            mask=h==index
            points=pv.PolyData(i.coords[ids[mask]])
            points.compute_implicit_distance(clipped,inplace=True)
            distances[mask]=np.abs(points['implicit_distance'])
    score=np.mean([distances[h==j].mean() for j in range(7)])
    assert np.isfinite(score)
    print(name,float(score),flush=True)
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/'distances.npz',index=ids,horizon=h,residual=distances,iso=iso)
    (folder/'eval.json').write_text(json.dumps(dict(d_test_m=float(score)),allow_nan=False))

def main():
    top=terrain()
    for case in ('i','iu'):
        data=enlarged(case)
        old=data[4]
        nx,ny,nz=old.dims
        side=nx*ny
        bounds=old.grid_vtk.GetBounds()
        if not (bounds[0]>=119000 and bounds[1]<=787000 and bounds[2]>=5406000 and bounds[3]<=6454000):
            # Start from the original site's horizontal coverage, strictly inside the reference extent.
            original=basin.load(case=='iu')[4]
            old=original
            nx,ny,nz=old.dims
            side=nx*ny
            bounds=old.grid_vtk.GetBounds()
        dz=(bounds[-1]-bounds[-2])/(nz-1)
        xy=old.coords[-side:]
        limit=top(xy[:,[1,0]]).max()
        n=max(0,int(np.ceil((limit-bounds[-1])/dz)))
        coords=np.concatenate([old.coords,*[xy+[0,0,j*dz] for j in range(1,n+1)]])
        grid=pv.StructuredGrid()
        grid.points=coords
        grid.dimensions=(nx,ny,nz+n)
        for k in (2,5,10,20):
            for j in range(k):
                measure(Path('buffer05')/f'{case}_k{k:02d}_{j:02d}',data,top,coords,grid)
            print('DONE',case,k,flush=True)

if __name__=='__main__':main()
