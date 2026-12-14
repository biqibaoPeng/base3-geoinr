"""Sensitivity experiment. Factor 5000 into a uniform lattice closest in aspect to the voxel grid."""
import os
from pathlib import Path
import itertools
import numpy as np
import torch
from geoinr_repro.training import basin
from geoinr_repro.evaluation.evaluate import evaluate
from geoinr_repro.experiments import cv

def exact_grid(data):
    p,i,u,scaler,grid,original=data
    sizes=np.array(grid.dims)
    goal=sizes*np.cbrt(5000/np.prod(sizes))
    divisors=[v for v in range(2,5001) if 5000%v==0]
    nx,ny,nz=min((v for v in itertools.product(divisors,repeat=3) if np.prod(v)==5000),
                 key=lambda v:np.linalg.norm(np.log(v/goal)))
    bounds=np.array(grid.grid_vtk.GetBounds()).reshape(3,2)
    x,y,z=[np.linspace(lo,hi,n) for (lo,hi),n in zip(bounds,[nx,ny,nz])]
    zz,yy,xx=np.meshgrid(z,y,x,indexing='ij')
    grid.sampled_grid_points=np.stack([xx,yy,zz],axis=-1).reshape(-1,3)
    assert len(grid.sampled_grid_points)==5000
    print('lattice',nx,ny,nz,'original',len(original))
    return p,i,u,scaler,grid,basin.tensor(scaler.transform(grid.sampled_grid_points))

if __name__=='__main__':
    assert basin.ROOT==Path('grid5000') and not basin.ARCHIVE
    base=basin.load
    basin.load=lambda with_units:exact_grid(base(with_units))
    with torch.cuda.stream(torch.cuda.Stream()):
        basin.main(['i','iu'])
        for key in ('i','iu'):
            evaluate(basin.ROOT/key,basin.load(key=='iu'))
        cv.run()
