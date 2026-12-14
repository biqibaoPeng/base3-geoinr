"""Joint 5% domain extension for training samples and inference. One fixed setting for all folds."""
import sys, time, gc, json, os
from pathlib import Path
import torch,numpy as np
from geoinr_repro.training import basin as b
from geoinr_repro.evaluation.evaluate import evaluate

EXACT_GRID=os.getenv('GEOINR_EXACT_GRID')=='1'
ROOT=Path('buffer05_5000' if EXACT_GRID else 'buffer05')
BUFFER=.05

def enlarged(kind):
    p=b.params()
    p.xy_buffer=p.z_buffer=BUFFER
    i=b.InterfaceData(str(b.DATA/p.interface_file),2,str(b.DATA/p.metadata_file),False,False)
    u=b.UnitData(str(b.DATA/'units_paper.vtp'),i.series) if kind=='iu' else None
    xyz=np.concatenate([i.coords,u.coords]) if u is not None else i.coords
    scaler=b.get_scaler(p.scale_method,xyz,p.scale_range)
    bounds=b.get_bounds_from_coords(xyz,p.xy_buffer,p.z_buffer)
    pts,vtk=b.generate_vtk_structure_grid_and_grid_points(bounds,p.xy_resolution,p.z_resolution)
    grid=b.Grid(pts,vtk,i.series)
    grid.uniformly_sample_grid_for_points(5000)
    return p,i,u,scaler,grid,b.tensor(scaler.transform(grid.sampled_grid_points))

def run(kind,ks):
    data=enlarged(kind)
    if EXACT_GRID:
        from geoinr_repro.experiments.grid5000 import exact_grid
        data=exact_grid(data)
    g=data[4]
    config=dict(kind=kind,bounds=list(g.grid_vtk.GetBounds()),dims=list(g.dims),
                xy_buffer=BUFFER,z_buffer=BUFFER,n_grid=len(data[-1]))
    print(time.ctime(),config,flush=True)
    for k in ks:
        values=[]
        for fold in range(k or 1):
            name=kind+(f'_k{k:02d}_{fold:02d}' if k else '')
            out=ROOT/name
            with np.load(Path('paper')/name/'split.npz') as split:
                indices=[split[key] for key in ('it','iv','ut','uv')]
            if not (out/'train.json').exists():
                b.train(data,k,fold,*indices,out)
                (out/'domain.json').write_text(json.dumps(config))
            assert json.loads((out/'domain.json').read_text())==config
            with np.load(out/'split.npz') as split:
                for key,x in zip(('it','iv','ut','uv'),indices):
                    np.testing.assert_array_equal(split[key],x)
            if not (out/'eval.json').exists():
                evaluate(out,data,compare_reference=False)
            r=json.loads((out/'eval.json').read_text())
            values.append(r['d_test_m' if k else 'd_train_m'])
            data[1].series.set_mean_scalar_values_for_series(None)
            gc.collect()
        print(time.ctime(),'COMPLETE',kind,k,float(np.mean(values)),min(values),max(values),flush=True)
    del data
    gc.collect()

if __name__=='__main__':
    assert not b.ARCHIVE and b.SEED==42
    modes=sys.argv[1:] or ['i','iu']
    counts=tuple(map(int,os.getenv('GEOINR_FOLD_COUNTS','2,0,5,10,20').split(',')))
    with torch.cuda.stream(torch.cuda.Stream()):
        for k in counts:
            for kind in modes:
                assert kind in ('i','iu')
                run(kind,[k])
