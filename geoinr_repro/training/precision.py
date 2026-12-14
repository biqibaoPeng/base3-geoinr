"""CBAF numerical sensitivity at fixed Table 1 parameters, same terminal epoch."""
from pathlib import Path
import torch, numpy as np, json, sys, time
from geoinr_repro.training.basin import args, InterfaceData,UnitData,SeriesMLP,DATA,group,relations,relation_loss,hloss,oloss,get_scaler
from geoinr.input.constraints.orientation import NormalData

def trial(normals,variant):
    torch.use_deterministic_algorithms(variant=='deterministic')
    out=Path('results')/f'cbaf_6_{int(normals)}_{variant}'
    out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(42)
    p=args.arg_parse()
    root=DATA.parent/'cbaf'
    i=InterfaceData(str(root/'markers_6.vtp'),2,str(root/'marker_info.csv'),True,True)
    u=UnitData(str(root/'intraformational.vtp'),i.series)
    n=NormalData(str(root/'normals2.vtp'))
    scaler=get_scaler('custom1',np.concatenate([i.coords,u.coords]),[-1,1])
    s=i.series
    ui=group(u.unit_data,s.n_unit_classes)
    for dataset in [i,u,n]:
        dataset.transform(scaler)
        dataset.convert_to_torch()
        dataset.send_to_gpu(0)
    hi=i.horizon_interface_indices
    ei=relations(hi,s.above_below_horizons_and_series_for_horizons)
    eu=relations(ui,s.above_below_horizons_and_series_for_units)
    model=SeriesMLP(3,p,len(s.series_dict),args.get_pretrained_model_file('plane',p)).cuda()
    if variant=='double':
        model.double()
        i.coords,u.coords,n.coords,n.normal_data=[x.double() for x in [i.coords,u.coords,n.coords,n.normal_data]]
    weights=list(model.parameters())
    opt=torch.optim.AdamW(weights,lr=p.learning_rate,weight_decay=p.weight_decay,amsgrad=True,
                          fused=variant=='fused')
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,2000)
    def fields(x):
        if variant=='independent':
            vals=[]; grads=[]
            for net in model.series_mlp:
                y,c=net(x)
                vals.append(y)
                grads.append(torch.autograd.grad(y.sum(),c,create_graph=True)[0])
            return torch.cat(vals,1),torch.stack(grads,1)
        y,c=model(x)
        grad=torch.stack([torch.autograd.grad(v.sum(),c,create_graph=True)[0] for v in y.unbind(1)],1)
        return y,grad
    def step():
        opt.zero_grad(set_to_none=True)
        if variant.startswith('batch'):
            inputs=[i.coords,u.coords]+([n.coords] if normals else [])
            lengths=[len(t) for t in inputs]
            f_all,g_all=fields(torch.cat(inputs))
            f,fu,*_=f_all.split(lengths)
            g,gu,*gn=g_all.split(lengths)
        else:
            f,g=fields(i.coords)
            fu,gu=fields(u.coords)
        rv=[hloss.horizon_loss(f[:,j],[hi[j]],g[:,j]) for j in range(2)]
        r,v,m=[torch.cat(vals) for vals in zip(*rv)]
        ab=relation_loss(f,g.norm(dim=2),m,ei)
        lu=relation_loss(fu,gu.norm(dim=2),m,eu)
        if normals and variant.startswith('batch'):
            cosines=(gn[0]*n.normal_data[:,None]).sum(2)/gn[0].norm(dim=2)
            lo=(1-cosines).mean(0).sum()
        else:
            lo=oloss.normal_loss_multiple_series(*model(n.coords),n.normal_data) if normals else f.new_zeros(())
        (r.sum()+v.sum()+lu+lo+ab).backward()
        return torch.stack([r.sum()+v.sum()+ab,lu,lo]).detach()
    for _ in range(3): step()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        values=step()
    # Historical AdamW first moment update used mul + add. Use identical order
    # and bias corrections without changing betas, epsilon, or the LR schedule.
    avg,sq,mx=[[torch.zeros_like(w) for w in weights] for _ in range(3)]
    @torch.no_grad()
    def historical(t):
        grads=[w.grad for w in weights]
        torch._foreach_mul_(avg,0.9)
        torch._foreach_add_(avg,grads,alpha=1-0.9)
        torch._foreach_mul_(sq,0.999)
        torch._foreach_addcmul_(sq,grads,grads,value=1-0.999)
        torch._foreach_maximum_(mx,sq)
        denom=torch._foreach_sqrt(mx)
        torch._foreach_div_(denom,(1-0.999**t)**0.5)
        torch._foreach_add_(denom,1e-8)
        torch._foreach_addcdiv_(weights,avg,denom,value=-opt.param_groups[0]['lr']/(1-0.9**t))
        opt._opt_called=True
    history=torch.empty((2000,3),device='cuda',dtype=weights[0].dtype)
    torch.cuda.synchronize()
    start=time.perf_counter()
    for t in range(1,2001):
        graph.replay()
        if variant.endswith('historical'): historical(t)
        else: opt.step()
        sched.step()
        history[t-1].copy_(values)
    torch.cuda.synchronize()
    sec=(time.perf_counter()-start)/2000
    history=history.cpu().numpy()
    assert np.isfinite(history).all()
    info=dict(LI=float(history[-1,0]),LU=float(history[-1,1]),epoch=2000,seconds_epoch=sec)
    if normals: info['LO']=float(history[-1,2])
    print(out,history[0],info,flush=True)
    np.save(out/'curve.npy',history)
    torch.save(model.state_dict(),out/'weights.pt')
    (out/'metrics.json').write_text(json.dumps(info,allow_nan=False))

if __name__=='__main__':
    variants=sys.argv[1:] or ['historical','fused','graph']
    sys.argv=sys.argv[:1]
    with torch.cuda.stream(torch.cuda.Stream()):
        for variant in variants:
            for used in (False,True): trial(used,variant)
