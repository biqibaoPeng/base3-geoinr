"""Reproduce Table 2. Pass jobs as i, iu, i:2, iu:2, etc. Optional :fold is zero-based."""
import sys, os, json, time, gc
from pathlib import Path
import numpy as np
import torch
from sklearn.model_selection import KFold
import geoinr.args as args
from geoinr.input.constraints.interface import InterfaceData
from geoinr.input.constraints.unit import UnitData
from geoinr.input.grids import Grid, generate_vtk_structure_grid_and_grid_points
from geoinr.input.points import get_bounds_from_coords
from geoinr.input.scalers import get_scaler
from geoinr.model.mlp.model import SeriesMLP
import geoinr.loss.horizon as hloss
import geoinr.loss.orientation as oloss
import geoinr.loss.unit as uloss
from geoinr.utils.derivatives import gradient

ROOT = Path(os.getenv('OUT','results'))
SEED = int(os.getenv('SEED','42'))
ARCHIVE = os.getenv('GEOINR_ARCHIVE','0')=='1'
DATA = Path(args.ROOT_DIR)/'data/unconformities'
def params():
    old = sys.argv
    sys.argv = [old[0], '--dataset=unconformities','--interface_file=markers.vtp','--unit_file=units.vtp',
        '--beta=100','--lambda_g=0.1','--num_epocs=5000','--scale_method=custom3',
        '--xy_resolution=5000','--z_resolution=20','--xy_buffer=0','--z_buffer=0']
    p = args.arg_parse()
    sys.argv = old
    return p

def tensor(x):
    return torch.as_tensor(x,device='cuda',dtype=torch.float32).contiguous()

def load(with_units):
    p=params()
    i=InterfaceData(str(DATA/p.interface_file),2,str(DATA/p.metadata_file),False,False)
    unit_file=os.getenv('UNITS','units_paper.vtp')
    u=UnitData(str(DATA/unit_file), i.series) if with_units else None
    xyz=np.concatenate([i.coords,u.coords]) if with_units else i.coords
    scaler=get_scaler(p.scale_method,i.coords if ARCHIVE else xyz,p.scale_range)
    coords,vtk=generate_vtk_structure_grid_and_grid_points(get_bounds_from_coords(xyz,0,0),5000,20)
    grid=Grid(coords,vtk,i.series)
    grid.uniformly_sample_grid_for_points(5000)
    global_x=tensor(scaler.transform(grid.sampled_grid_points))
    return p,i,u,scaler,grid,global_x

def indices(n,k,rng):
    if k==0:
        return [(np.arange(n),np.array([],dtype=int))]
    splits=list(KFold(n_splits=k,shuffle=True,random_state=rng).split(np.arange(n)))
    assert np.array_equal(np.sort(np.concatenate([b for a,b in splits])), np.arange(n))
    return splits

def group(labels,n):
    return [torch.tensor(np.flatnonzero(labels==j),device='cuda') for j in range(n)]

def relations(idx,table):
    result=[]
    for j,points in enumerate(idx):
        if not len(points): continue
        d=table[j]
        def ids(side):
            if d[side+'_horizons'] is None: return None
            return tuple(torch.tensor(d[side+'_'+key],device='cuda',dtype=torch.long) for key in ('series','horizons'))
        a,b=ids('above'),ids('below')
        if a is not None or b is not None:
            result.append((points,a,b))
    return result

def relation_loss(f,g,means,edges):
    total=[]
    zero=f.new_zeros(())
    for points,a,b in edges:
        def penalty(pair,above):
            s,h=pair
            errors=(f[points[:,None],s]-means[h])/g[points[:,None],s]
            return (torch.maximum(errors,zero) if above else torch.minimum(errors,zero).abs()).sum(1)
        loss=penalty(a,True) if a is not None else 0.
        if b is not None: loss=loss+penalty(b,False)
        total.append(loss.mean())
    return torch.stack(total).sum()

def train(dataset,k,fold,it,iv,ut,uv,out):
    p,i,u,scaler,grid,global_x=dataset
    s=i.series
    torch.manual_seed(SEED)
    model=SeriesMLP(3,p,len(s.series_dict),args.get_pretrained_model_file('plane',p)).cuda()
    xi=tensor(scaler.transform(i.coords[it]))
    hi=group(i.interface_horizon_index[it],s.n_horizons)
    assert min(map(len,hi))>1
    ei=relations(hi,s.above_below_horizons_and_series_for_horizons)
    if u is not None:
        xu=tensor(scaler.transform(u.coords[ut]))
        ui=group(u.unit_data[ut],s.n_unit_classes)
        eu=relations(ui,s.above_below_horizons_and_series_for_units)
    else: xu=xi[:0]
    # In strat_rel_w_global.py:214, the full-data model receives the
    # eikonal gradient and optimizer_k updates only model_k. The two parameter
    # sets are disjoint. Omitting that backward pass gives the same update.
    use_grid=not (ARCHIVE and k and u is None)
    x=torch.cat([xi,xu,global_x if use_grid else xi[:0]]).requires_grad_(True)
    ni,nu=len(xi),len(xu)
    def fast():
        # Different series are independent networks. Obtain each spatial gradient once.
        fields=[]; norms=[]; res=[]; var=[]; means=[]
        for j,hs in s.series_dict.items():
            f=model.series_mlp[j].net(x).flatten()
            g=gradient(f,x)
            r,v,m=hloss.horizon_loss(f[:ni],[hi[h] for h in hs],g[:ni])
            fields.append(f); norms.append(g.norm(dim=1))
            res.append(r); var.append(v); means.append(m)
        f=torch.stack(fields,1); g=torch.stack(norms,1); means=torch.cat(means)
        li=torch.cat(res).sum()+torch.cat(var).sum()+relation_loss(f[:ni],g[:ni],means,ei)
        lu=relation_loss(f[ni:ni+nu],g[ni:ni+nu],means,eu) if nu else f.new_zeros(())
        lg=p.lambda_g*(g[ni+nu:]-1).abs().mean(0).sum() if use_grid else f.new_zeros(())
        return torch.stack((li,lu,lg))
    def reference():
        f,y=model(xi)
        r,v,_,m=hloss.horizon_loss_multiple_series(f,y,hi,s.series_dict)
        s.set_mean_scalar_values_for_series(m)
        li=r.sum()+v.sum()+hloss.stratigraphic_above_below_losses(f,y,hi,s).sum()
        lu=uloss.unit_losses(*model(xu),ui,s).sum() if nu else f.new_zeros(())
        lg=p.lambda_g*oloss.norm_loss_multiple_series(*model(global_x),s.series_dict).sum()
        return torch.stack((li,lu,lg))
    weights=list(model.parameters())
    if not k:
        ref=reference()
        dref=torch.autograd.grad(ref.sum(),weights)
        val=fast()
        dif=torch.autograd.grad(val.sum(),weights)
        err=max(float((a-b).abs().max()) for a,b in zip(dref,dif))
        print('check',out,ref.tolist(),val.tolist(),err,ni,nu,len(global_x))
        torch.testing.assert_close(val,ref,rtol=1e-5,atol=1e-7)
        for a,b in zip(dref,dif): torch.testing.assert_close(a,b,rtol=2e-4,atol=2e-5)
        s.set_mean_scalar_values_for_series(None)
    opt=torch.optim.AdamW(weights,lr=p.learning_rate,weight_decay=p.weight_decay,amsgrad=True)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,p.num_epocs)
    def step():
        opt.zero_grad(set_to_none=True)
        vals=fast()
        torch.autograd.backward(vals.sum(),inputs=weights)
        return vals.detach()
    stream=torch.cuda.current_stream()
    for _ in range(3): step()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        vals=step()
    torch.cuda.synchronize()
    start=time.perf_counter()
    history=torch.empty((p.num_epocs,3),device='cuda')
    for ep in range(p.num_epocs):
        graph.replay()
        opt.step()
        sch.step()
        history[ep].copy_(vals)
        if ep in (0,99,999,2499,4999):
            print(out,ep+1,vals.tolist(),round(time.perf_counter()-start,2))
    torch.cuda.synchronize()
    seconds=(time.perf_counter()-start)/p.num_epocs
    hist=history.cpu().numpy()
    assert np.isfinite(hist).all()
    out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/'split.npz',it=it,iv=iv,ut=ut,uv=uv)
    torch.save(model.state_dict(),out/'weights.pt')
    np.save(out/'curve.npy',hist)
    info=dict(k=k,fold=fold,seed=SEED,n_i=ni,n_u=nu,n_grid=len(global_x),seconds_epoch=seconds,
              LI=float(hist[-1,0]),Lglobal=float(hist[-1,2]),epochs=p.num_epocs)
    if nu: info['LU']=float(hist[-1,1])
    if ARCHIVE:
        info.update(archive=True,grid_gradient=use_grid,scale_on='interface')
        if not use_grid: info['n_grid']=0
    (out/'train.json').write_text(json.dumps(info,allow_nan=False))
    print('trained',out,info)

def main(jobs):
    for job in jobs:
        key,*numbers=job.split(':')
        k=int(numbers[0]) if numbers else 0
        data=load(key=='iu')
        p,i,u,*_=data
        rng=np.random.RandomState(SEED)
        istr=indices(len(i.coords),k,rng)
        ustr=indices(len(u.coords),k,rng) if u else [(np.array([],int),)*2]*len(istr)
        for fold,((it,iv),(ut,uv)) in enumerate(zip(istr,ustr)):
            if len(numbers)>1 and int(numbers[1])!=fold: continue
            out=ROOT/(key if not k else f'{key}_k{k:02d}_{fold:02d}')
            if not (out/'train.json').exists():
                train(data,k,fold,it,iv,ut,uv,out)
                gc.collect()
        del data
        gc.collect()
if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        main(sys.argv[1:] or ['i','iu'])
