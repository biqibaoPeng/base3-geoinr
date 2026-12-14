"""Table 3 control on the same AutoDL instance. Retain paper hyperparameters."""
import distutils.version
from pathlib import Path
import numpy as np
import torch
import time, json
from geoinr_repro.training.basin import args,InterfaceData,UnitData,SeriesMLP,DATA,hloss,uloss,oloss,get_scaler
from geoinr.input.constraints.orientation import NormalData

def run(normal,fp64):
    torch.manual_seed(42)
    p=args.arg_parse()
    root=DATA.parent/'cbaf'
    legacy=torch.__version__.startswith('1.10.2')
    folder=Path('cpu_legacy' if legacy else 'cpu_check')/f'normal{int(normal)}_loss{64 if fp64 else 32}'
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'metrics.json').is_file():return
    i=InterfaceData(str(root/'markers_6.vtp'),2,str(root/'marker_info.csv'),True,True)
    u=UnitData(str(root/'intraformational.vtp'),i.series)
    n=NormalData(str(root/'normals2.vtp'))
    scale=get_scaler('custom1',np.concatenate([i.coords,u.coords]),[-1,1])
    for data in (i,u,n):
        data.transform(scale)
        data.convert_to_torch()
    series=i.series
    net=SeriesMLP(3,p,len(series.series_dict))
    state=torch.load(args.get_pretrained_model_file('plane',p),map_location='cpu',
                     **({} if legacy else {'weights_only':True}))
    for model in net.series_mlp: model.load_state_dict(state)
    opt=torch.optim.AdamW(net.parameters(),lr=p.learning_rate,weight_decay=0,amsgrad=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,p.num_epocs)
    history=[]
    def predict(x):
        pred,c=net(x)
        return pred.double() if fp64 else pred,c
    start=time.perf_counter()
    for t in range(1,p.num_epocs+1):
        opt.zero_grad()
        y,c=predict(i.coords)
        r,v,_,means=hloss.horizon_loss_multiple_series(y,c,i.horizon_interface_indices,series.series_dict)
        series.set_mean_scalar_values_for_series(means)
        ab=hloss.stratigraphic_above_below_losses(y,c,i.horizon_interface_indices,series).sum()
        lu=uloss.unit_losses(*predict(u.coords),u.unit_indices,series).sum()
        lo=oloss.normal_loss_multiple_series(*predict(n.coords),n.normal_data) if normal else y.new_zeros(())
        (r.sum()+v.sum()+lu+lo+ab).backward()
        opt.step()
        sched.step()
        history.append([(r.sum()+v.sum()+ab).item(),lu.item(),lo.item()])
        if t in (1,100,1000,2000): print(folder,t,history[-1],time.perf_counter()-start,flush=True)
    sec=(time.perf_counter()-start)/p.num_epocs
    assert len(history)==2000 and np.isfinite(history).all()
    info=dict(epoch=t,seconds_epoch=sec,LI=history[-1][0],LU=history[-1][1])
    if normal: info['LO']=history[-1][2]
    np.save(folder/'curve.npy',history)
    torch.save(net.state_dict(),folder/'weights.pt')
    (folder/'metrics.json').write_text(json.dumps(info,allow_nan=False))

if __name__=='__main__':
    torch.set_num_threads(1)
    print('torch',torch.__version__,flush=True)
    for precision in ((False,) if torch.__version__.startswith('1.10.2') else (False,True)):
        for orient in (False,True):
            run(orient,precision)
