"""Memory-bounded full-batch Table 2 training with independent field backpropagation."""
import distutils.version
import torch, numpy as np, json, time, resource, sys, os
from pathlib import Path
from geoinr_repro.training import basin as b
from geoinr_repro.data.split_audit import derive

def idx(x):
    return torch.from_numpy(np.flatnonzero(x))

def inputs(kind,split):
    p=b.params()
    i=b.InterfaceData(str(b.DATA/p.interface_file),2,str(b.DATA/p.metadata_file),False,False)
    u=b.UnitData(str(b.DATA/'units_paper.vtp'),i.series) if kind=='iu' else None
    xyz=np.vstack([i.coords,u.coords]) if u is not None else i.coords
    scale=b.get_scaler(p.scale_method,xyz,p.scale_range)
    bounds=b.get_bounds_from_coords(xyz,0,0)
    dims=tuple(int((hi-lo)/step)+1 for lo,hi,step in zip(bounds[::2],bounds[1::2],(5000,5000,20)))
    class Geometry:
        def GetDimensions(self):return dims
        def GetBounds(self):return bounds
    grid=b.Grid(np.empty((0,3)),Geometry(),i.series)
    grid.uniformly_sample_grid_for_points(5000)
    def as_tensor(xx):return torch.as_tensor(scale.transform(xx),dtype=torch.float32).contiguous()
    xg=as_tensor(grid.sampled_grid_points)
    it,ut=split['it'],split['ut']
    xi,hi=as_tensor(i.coords[it]),i.interface_horizon_index[it]
    if u is not None:
        xu,hu=as_tensor(u.coords[ut]),u.unit_data[ut]
    else:
        xu,hu=xi[:0],hi[:0]
    assert len(xg)==4914
    return p,i.series,xi,hi,xu,hu,xg

def model(p,s):
    torch.manual_seed(42)
    net=b.SeriesMLP(3,p,len(s.series_dict))
    state=torch.load(b.args.get_pretrained_model_file('plane',p),map_location='cpu',
                     **({} if torch.__version__.startswith('1.10.') else {'weights_only':True}))
    for layer in net.series_mlp:layer.load_state_dict(state)
    return net

def compile_edges(labels,relations,series,hs,include_self):
    terms=[]
    needed=np.isin(labels,hs) if include_self else np.zeros(len(labels),bool)
    for tag in np.unique(labels):
        rows=labels==tag
        entry=relations[int(tag)]
        for side in ['above','below']:
            if entry[side+'_horizons'] is None:continue
            for j,h in zip(entry[side+'_series'],entry[side+'_horizons']):
                if j!=series:continue
                assert h in hs
                terms.append((rows,hs.index(h),side=='above'))
                needed |= rows
    return needed,[(idx(rows[needed]),h,above) for rows,h,above in terms]

def compile_data(data):
    p,s,xi,hi,xu,hu,xg=data
    blocks=[]
    for j,hs in s.series_dict.items():
        hs=list(hs)
        mi,ei=compile_edges(hi,s.above_below_horizons_and_series_for_horizons,j,hs,True)
        mu,eu=compile_edges(hu,s.above_below_horizons_and_series_for_units,j,hs,False)
        ids=[idx(hi[mi]==h) for h in hs]
        assert all(len(a)>1 for a in ids)
        x=xi[idx(mi)].clone().requires_grad_(True)
        u=xu[idx(mu)].clone().requires_grad_(True)
        blocks.append((j,x,u,ids,ei,eu))
    return blocks,xg.detach().requires_grad_(True),p.lambda_g

def strat(f,g,means,edges):
    zero=f.new_zeros(())
    result=zero
    for ids,h,above in edges:
        a=(f[ids]-means[h])/g[ids]
        result=result+(torch.maximum(a,zero) if above else torch.minimum(a,zero).abs()).mean()
    return result

def field(layer,x):
    f=layer.net(x).flatten()
    grad=b.gradient(f,x)
    return f,grad,grad.norm(dim=1)

def full_step(net,compiled,chunk=3072):
    net.zero_grad(set_to_none=True)
    blocks,xg,lam=compiled
    values=torch.zeros(3)
    # Every constraint compares one scalar field to a horizon mean of the same
    # field. Gradients from all chunks accumulate before the sole optimizer step.
    for j,x,u,ids,ei,eu in blocks:
        layer=net.series_mlp[j]
        params=list(layer.parameters())
        f,d,g=field(layer,x)
        r,v,m=b.hloss.horizon_loss(f,ids,d)
        li=r.sum()+v.sum()+strat(f,g,m,ei)
        proxy=m.detach().requires_grad_(True)
        for start in range(0,len(u),chunk):
            end=start+chunk
            part=u[start:end]
            fu,_,gu=field(layer,part)
            lu=fu.new_zeros(())
            for indexes,h,above in eu:
                sub=indexes[(indexes>=start)&(indexes<end)]-start
                if not len(sub):continue
                lu=lu+strat(fu,gu,proxy,[(sub,h,above)])*(len(sub)/len(indexes))
            torch.autograd.backward(lu,inputs=params+[proxy])
            values[1]+=lu.detach()
        if len(u):
            torch.autograd.backward([li,m],[torch.ones_like(li),proxy.grad],inputs=params)
        else:
            torch.autograd.backward(li,inputs=params)
        values[0]+=li.detach()
        _,_,ng=field(layer,xg)
        lg=lam*(ng-1.).abs().mean()
        torch.autograd.backward(lg,inputs=params)
        values[2]+=lg.detach()
    return values

def check(data,net):
    p,s,xi,hi,xu,hu,xg=data
    mi=np.concatenate([np.flatnonzero(hi==j)[:10] for j in np.unique(hi)])
    mu=np.concatenate([np.flatnonzero(hu==j)[:12] for j in np.unique(hu)]) if len(hu) else np.array([],int)
    small=p,s,xi[mi],hi[mi],xu[mu],hu[mu],xg[:43]
    it=[idx(hi[mi]==a) for a in range(s.n_horizons)]
    ut=[idx(hu[mu]==a) for a in range(s.n_unit_classes)]
    y,c=net(xi[mi])
    r,v,_,m=b.hloss.horizon_loss_multiple_series(y,c,it,s.series_dict)
    s.set_mean_scalar_values_for_series(m)
    li=r.sum()+v.sum()+b.hloss.stratigraphic_above_below_losses(y,c,it,s).sum()
    lu=b.uloss.unit_losses(*net(xu[mu]),ut,s).sum() if len(mu) else li.new_zeros(())
    lg=p.lambda_g*b.oloss.norm_loss_multiple_series(*net(xg[:43]),s.series_dict).sum()
    ref=torch.stack([li,lu,lg])
    grads=torch.autograd.grad(ref.sum(),list(net.parameters()))
    s.set_mean_scalar_values_for_series(None)
    new=full_step(net,compile_data(small),17)
    err=max((a-w.grad).abs().max().item() for a,w in zip(grads,net.parameters()))
    print('reference',ref.tolist(),'split',new.tolist(),'gradient max abs',err,flush=True)
    np.testing.assert_allclose(ref.detach(),new,rtol=1e-5,atol=1e-6)
    for a,w in zip(grads,net.parameters()):np.testing.assert_allclose(a,w.grad,rtol=2e-4,atol=3e-5)

def train(kind,bench=False,flush=False):
    split=derive()
    data=inputs(kind,split)
    p,s=data[:2]
    net=model(p,s)
    check(data,net)
    compiled=compile_data(data)
    print('active rows by series',[(len(x),len(u)) for j,x,u,*_ in compiled[0]],flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=p.learning_rate,weight_decay=p.weight_decay,amsgrad=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,p.num_epocs)
    history=[]
    out=Path('published_cpu_ftz' if flush else 'published_cpu')/kind
    resume=out/'resume.pt'
    elapsed=0.
    if not bench:
        out.mkdir(parents=True,exist_ok=True)
        if (out/'train.json').exists():return
        if resume.exists():
            # The first revision stored the indices as NumPy int64 arrays.
            if hasattr(torch.serialization,'safe_globals'):
                allowed=[np.core.multiarray._reconstruct,np.ndarray,np.dtype,type(np.dtype(np.int64))]
                with torch.serialization.safe_globals(allowed):
                    saved=torch.load(resume,map_location='cpu',weights_only=True)
            else:
                saved=torch.load(resume,map_location='cpu')
            assert saved['torch']==str(torch.__version__)
            for name in split: np.testing.assert_array_equal(saved['split'][name],split[name])
            history=saved['history']
            net.load_state_dict(saved['model'])
            opt.load_state_dict(saved['opt'])
            sched.load_state_dict(saved['sched'])
            elapsed=saved['elapsed']
            assert sched.last_epoch==len(history)<=p.num_epocs
            print('resuming',kind,len(history),flush=True)
    t,total=len(history),elapsed
    start=time.monotonic()
    for t in range(len(history)+1, (2 if bench else p.num_epocs)+1):
        vals=full_step(net,compiled)
        assert torch.isfinite(vals).all()
        opt.step()
        sched.step()
        history.append(vals.tolist())
        if bench or t==1 or t%50==0:
            total=elapsed+time.monotonic()-start
            print(kind,t,history[-1],'sec/epoch',total/t,'peak KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
            if not bench:
                torch.save(dict(torch=str(torch.__version__),model=net.state_dict(),history=history,
                                split={k:torch.as_tensor(v) for k,v in split.items()},
                                opt=opt.state_dict(),sched=sched.state_dict(),elapsed=total),out/'resume.tmp')
                os.replace(out/'resume.tmp',resume)
    if bench:return
    assert t==5000
    np.save(out/'curve.npy',history)
    if kind=='i':split['ut']=split['uv']=np.array([],int)
    np.savez_compressed(out/'split.npz',**split)
    torch.save(net.state_dict(),out/'weights.pt')
    (out/'train.json').write_text(json.dumps(dict(epochs=t,seconds_epoch=total/t,LI=history[-1][0],
        LU=history[-1][1],Lglobal=history[-1][2],n_i=len(split['it']),n_u=len(split['ut']),n_grid=4914,
        split_source='public subsets',torch=str(torch.__version__)),allow_nan=False))

if __name__=='__main__':
    options=sys.argv[1:];sys.argv=sys.argv[:1]
    flush='ftz' in options
    if flush: assert torch.set_flush_denormal(True)
    print('torch',torch.__version__,'flush_denormal',flush)
    torch.set_num_threads(int(os.environ.get('BASIN_CPU_THREADS','1')))
    print('CPU threads',torch.get_num_threads(),flush=True)
    for mode in ('i','iu'):
        if mode in options:train(mode,'bench' in options,flush)
