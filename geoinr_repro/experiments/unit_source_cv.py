"""Keep interface folds fixed while checking the effect of 50 original unit records."""
from pathlib import Path
import json
import numpy as np
import torch
from geoinr_repro.training import basin as b
from geoinr_repro.experiments.buffer_cv import BUFFER
from geoinr_repro.evaluation.evaluate import evaluate

def load_full_units():
    p=b.params()
    p.xy_buffer=p.z_buffer=BUFFER
    i=b.InterfaceData(str(b.DATA/p.interface_file),2,str(b.DATA/p.metadata_file),False,False)
    units=b.UnitData(str(b.DATA/'units.vtp'),i.series)
    coordinates=np.concatenate([i.coords,units.coords])
    scaler=b.get_scaler(p.scale_method,coordinates,p.scale_range)
    bounds=b.get_bounds_from_coords(coordinates,BUFFER,BUFFER)
    xyz,vtk=b.generate_vtk_structure_grid_and_grid_points(bounds,p.xy_resolution,p.z_resolution)
    grid=b.Grid(xyz,vtk,i.series)
    grid.uniformly_sample_grid_for_points(5000)
    return p,i,units,scaler,grid,b.tensor(scaler.transform(grid.sampled_grid_points))

def run():
    assert b.SEED==42 and not b.ARCHIVE
    original=np.arange(11320)
    extra=np.loadtxt('excluded.csv',delimiter=',',skiprows=1,usecols=0,dtype=int)
    keep=np.setdiff1d(original,extra)
    assert len(keep)==11270
    parts=np.array_split(np.random.RandomState(42).permutation(extra),2)
    data=load_full_units()
    assert len(data[2].coords)==11320
    values=[]
    for fold in range(2):
        name=f'iu_k02_{fold:02d}'
        dest=Path('full_units_buffer05')/name
        with np.load(Path('buffer05')/name/'split.npz') as retained:
            it,iv=retained['it'],retained['iv']
            ut=np.sort(np.r_[keep[retained['ut']],parts[1-fold]])
            uv=np.sort(np.r_[keep[retained['uv']],parts[fold]])
        np.testing.assert_array_equal(np.sort(np.r_[ut,uv]),original)
        assert len(ut)==len(uv)==5660
        if not (dest/'train.json').is_file():
            b.train(data,2,fold,it,iv,ut,uv,dest)
        with np.load(dest/'split.npz') as saved:
            for key,want in zip(('it','iv','ut','uv'),(it,iv,ut,uv)):
                np.testing.assert_array_equal(saved[key],want)
        if not (dest/'eval.json').is_file():
            evaluate(dest,data)
        values.append(json.loads((dest/'eval.json').read_text())['d_test_m'])
        data[1].series.set_mean_scalar_values_for_series(None)
    print('COMPLETE iu 2',np.mean(values),min(values),max(values),flush=True)
if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        run()
