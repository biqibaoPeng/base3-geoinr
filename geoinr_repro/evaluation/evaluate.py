"""Table 2 and Fig 11. All iso-values are computed on training data only."""
import time, json, sys
import numpy as np
import torch
from geoinr_repro.training.basin import ROOT,load,SeriesMLP,args,group,tensor
from geoinr.output import extract_iso_surfaces_from_grid
from geoinr.utils.model_processing import cut_series_by_boundary_surfaces
from vtkmodules.util.numpy_support import numpy_to_vtk
import pyvista as pv
from pathlib import Path

def similarity(coords,units):
    # GSC OF8969, axes U,V,W = z,x,y. Same physical bounds as the GeoINR grid.
    raw=np.memmap(next(Path('refs').glob('*Strat_code@@')),dtype='>f4',mode='r',shape=(525,335,699))
    x,y,z=np.rint((coords-[119000,5406000,-4500])/[2000,2000,10]).astype(int).T
    values=np.asarray(raw[y,x,z],dtype=float)
    valid=(values>=1)&(values<=51)
    # All younger formations above the top of Interlake are class 0.
    reference=np.maximum(0,values[valid]-44)
    match=units[valid]==reference
    return dict(similarity=float(match.mean()),n_compared=int(valid.sum()),n_same=int(match.sum()))

@torch.no_grad()
def evaluate(out,dataset,compare_reference=True):
    p,i,u,scaler,grid,_=dataset
    s=i.series
    model=SeriesMLP(3,p,len(s.series_dict)).cuda()
    model.load_state_dict(torch.load(out/'weights.pt',weights_only=True))
    model.eval()
    splits=np.load(out/'split.npz')
    it,iv=splits['it'],splits['iv']
    h=i.interface_horizon_index
    hi=group(h[it],s.n_horizons)
    f,_=model(tensor(scaler.transform(i.coords[it])))
    means=torch.stack([f[hi[t],j].mean() for j,hs in s.series_dict.items() for t in hs])
    s.set_mean_scalar_values_for_series(means)
    levels=means.cpu().numpy()
    chunks=[torch.from_numpy(x).float() for x in np.array_split(scaler.transform(grid.coords),32)]
    torch.cuda.synchronize()
    start=time.perf_counter()
    fs=[]; us=[]
    for chunk in chunks:
        field,_=model(chunk.cuda())
        if not len(iv):
            resultant,field,unit=cut_series_by_boundary_surfaces(field,s)
            us.append(unit.cpu().numpy())
            resultant.cpu()
        fs.append(field.cpu().numpy())
    torch.cuda.synchronize()
    inference=time.perf_counter()-start
    fields=np.concatenate(fs)
    measures={}
    if not len(iv):
        measures['inference_s']=inference
        if u is not None:
            units=np.concatenate(us)
            assert np.array_equal(list(s.unit_level_code.values()),np.arange(44,52))
            np.save(out/'units.npy',units.astype(np.uint8))
            if compare_reference and list(Path('refs').glob('*Strat_code@@')):
                measures.update(similarity(grid.coords,units))
    ids=iv if len(iv) else it
    surfaces=[]
    for j,hs in s.series_dict.items():
        array=numpy_to_vtk(np.ascontiguousarray(fields[:,j]),deep=True)
        array.SetName('scalar')
        grid.grid_vtk.GetPointData().SetScalars(array)
        _,separate=extract_iso_surfaces_from_grid(grid.grid_vtk,'scalar',levels[hs])
        surfaces.extend(separate)
    assert len(surfaces)==7
    residual=np.empty(len(ids))
    distances=[]
    for j,surface in enumerate(surfaces):
        assert surface.n_cells>0
        mask=h[ids]==j
        assert mask.any()
        points=pv.PolyData(i.coords[ids[mask]])
        points.compute_implicit_distance(surface,inplace=True)
        residual[mask]=np.abs(points['implicit_distance'])
        distances.append(float(residual[mask].mean()))
    assert np.isfinite(residual).all()
    measures['d_test_m' if len(iv) else 'd_train_m']=float(np.mean(distances))
    np.savez_compressed(out/'distances.npz',index=ids,horizon=h[ids],residual=residual,iso=levels)
    print(out,measures,distances,flush=True)
    (out/'eval.json').write_text(json.dumps(measures,allow_nan=False))

def main(jobs):
    for kind in ('i','iu'):
        dirs=[d for d in sorted(ROOT.glob(kind+'*')) if d.name.split('_')[0]==kind and (not jobs or d.name in jobs)
              and (d/'train.json').is_file() and (jobs or not (d/'eval.json').exists())]
        if not dirs: continue
        dataset=load(kind=='iu')
        for d in dirs: evaluate(d,dataset)

if __name__=='__main__': main(sys.argv[1:])
