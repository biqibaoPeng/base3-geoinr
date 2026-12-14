"""Replay trained models with the author's original PyVista measurement function."""
import json
import numpy as np
import torch
import pyvista as pv
from pathlib import Path
from geoinr_repro.training.basin import load,SeriesMLP,InterfaceData
from geoinr.utils.vtk_utils import create_vtk_polydata_from_coords_and_property
from geoinr.output import extract_iso_surfaces_from_grid,compute_distance_metrics_between_constraints_and_modelled_surfaces
from vtkmodules.util.numpy_support import numpy_to_vtk

def subset(i,idx):
    s=InterfaceData(i.coords[idx],i.interface_data[idx],3)
    s.interface_vtk=create_vtk_polydata_from_coords_and_property(s.coords,s.interface_data,'level')
    return s

@torch.no_grad()
def check(d,ds):
    p,i,_,scaler,grid,_=ds
    se=i.series.series_dict
    model=SeriesMLP(3,p,len(se)).cuda()
    model.load_state_dict(torch.load(str(d/'weights.pt'),map_location='cuda:0'))
    model.eval()
    with np.load(d/'split.npz') as part:
        it,iv=part['it'],part['iv']
    train=subset(i,it)
    test=subset(i,iv) if len(iv) else None
    pred=model(torch.from_numpy(scaler.transform(train.coords)).float().cuda())[0]
    values=torch.stack([pred[train.horizon_interface_indices[h],j].mean() for j,hs in se.items() for h in hs]).cpu().numpy()
    raw=np.concatenate([model(torch.from_numpy(x).float().cuda())[0].cpu().numpy()
                        for x in np.array_split(scaler.transform(grid.coords),32)])
    surfaces=[]
    for j,hs in se.items():
        arr=numpy_to_vtk(np.ascontiguousarray(raw[:,j]),deep=True)
        arr.SetName('scalar')
        grid.grid_vtk.GetPointData().SetScalars(arr)
        _,single=extract_iso_surfaces_from_grid(grid.grid_vtk,'scalar',values[hs])
        surfaces.extend(single)
    compute_distance_metrics_between_constraints_and_modelled_surfaces(train,surfaces,test)
    dist=float((test if test is not None else train).horizon_dist_residuals.mean())
    primary=json.loads((d/'eval.json').read_text())['d_test_m' if len(iv) else 'd_train_m']
    print(d,primary,dist,flush=True)
    (d/'recheck.json').write_text(json.dumps(dict(torch=str(torch.__version__),pyvista=pv.__version__,meters=dist),allow_nan=False))

if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=False
    for name in ['i','iu']:
        folders=[d.parent for d in sorted(Path('paper').glob('*/eval.json')) if d.parent.name.split('_')[0]==name and not (d.parent/'recheck.json').exists()]
        if not folders: continue
        ds=load(name=='iu')
        for d in folders:check(d,ds)
