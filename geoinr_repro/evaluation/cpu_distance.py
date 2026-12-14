"""Full-grid CPU measurement for the public holdout. No resampling or clipping."""
import distutils.version
from pathlib import Path
import json,sys
import numpy as np
import torch
import pyvista as pv
from vtkmodules.util.numpy_support import numpy_to_vtk
from geoinr.output import extract_iso_surfaces_from_grid
from geoinr_repro.training import basin as b
from geoinr_repro.data.split_audit import derive

@torch.no_grad()
def measure(directory):
    p=b.params()
    kind=directory.name
    direct=derive()
    with np.load(directory/'split.npz') as split:
        for name in ('it','iv','ut','uv'):
            if name.startswith('u') and kind=='i':
                assert not len(split[name])
                continue
            np.testing.assert_array_equal(split[name],direct[name])
    it,iv=direct['it'],direct['iv']
    i=b.InterfaceData(str(b.DATA/p.interface_file),2,str(b.DATA/p.metadata_file),False,False)
    coords=i.coords
    if kind=='iu':
        u=b.UnitData(str(b.DATA/'units_paper.vtp'),i.series)
        coords=np.vstack((coords,u.coords))
    sc=b.get_scaler(p.scale_method,coords,p.scale_range)
    grid_pts,grid=b.generate_vtk_structure_grid_and_grid_points(b.get_bounds_from_coords(coords,0,0),5000,20)
    se=i.series.series_dict
    model=b.SeriesMLP(3,p,len(se))
    model.load_state_dict(torch.load(directory/'weights.pt',map_location='cpu',
                         **({} if torch.__version__.startswith('1.10.') else {'weights_only':True})))
    model.eval()
    levels=np.empty(7,np.float32)
    dist=np.empty(len(iv))
    h=i.interface_horizon_index
    xi=torch.from_numpy(sc.transform(i.coords[it])).float()
    field=np.empty(len(grid_pts),np.float32)
    for j,hs in se.items():
        layer=model.series_mlp[j].net
        f=layer(xi).flatten()
        for level in hs:levels[level]=float(f[h[it]==level].mean())
        for lo in range(0,len(field),8192):
            block=slice(lo,lo+8192)
            x=torch.from_numpy(sc.transform(grid_pts[block])).float()
            field[block]=layer(x).flatten().numpy()
        assert np.isfinite(field).all()
        arr=numpy_to_vtk(field,deep=True)
        arr.SetName('scalar')
        grid.GetPointData().SetScalars(arr)
        _,pieces=extract_iso_surfaces_from_grid(grid,'scalar',levels[hs])
        for level,piece in zip(hs,pieces):
            mask=h[iv]==level
            assert mask.any() and piece.n_cells>0
            test=pv.PolyData(i.coords[iv[mask]])
            test.compute_implicit_distance(piece,inplace=True)
            dist[mask]=np.abs(test['implicit_distance'])
        print(directory,'series',j,flush=True)
    assert np.isfinite(dist).all()
    result=dict(d_test_m=float(np.mean([dist[h[iv]==m].mean() for m in range(7)])))
    print(directory,result)
    np.savez_compressed(directory/'distances.npz',index=iv,horizon=h[iv],residual=dist,iso=levels)
    (directory/'eval.json').write_text(json.dumps(result,allow_nan=False))

if __name__=='__main__':
    torch.set_num_threads(1)
    for path in sys.argv[1:]:
        folder=Path(path)
        assert folder.parent.name in ('published_cpu','published_cpu_ftz') and folder.name in ('i','iu')
        assert json.loads((folder/'train.json').read_text())['epochs']==5000
        if not (folder/'eval.json').exists():measure(folder)
