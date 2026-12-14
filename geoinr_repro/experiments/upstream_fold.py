"""Historical PyTorch and original separate backward passes, fixed 2-fold splits."""
from pathlib import Path
import json
import sys
import time
import numpy as np
import torch
from geoinr_repro.training import basin as b
from geoinr_repro.experiments.buffer_cv import enlarged
from geoinr_repro.evaluation.evaluate import evaluate

def train(folder,data,it,iv,ut,uv):
    p,i,u,_,_,xg=data
    series=i.series
    series_ids=series.series_dict
    torch.manual_seed(42)
    net=b.SeriesMLP(3,p,len(series_ids),b.args.get_pretrained_model_file('plane',p)).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=p.learning_rate,weight_decay=p.weight_decay,amsgrad=True)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,p.num_epocs)
    scale=data[3]
    xi=b.tensor(scale.transform(i.coords[it]))
    hi=b.group(i.interface_horizon_index[it],series.n_horizons)
    if u is not None:
        xu=b.tensor(scale.transform(u.coords[ut]))
        ui=b.group(u.unit_data[ut],series.n_unit_classes)
    history=[]
    start=time.perf_counter()
    for epoch in range(1,p.num_epocs+1):
        yi,ci=net(xi)
        residual,variance,_,average=b.hloss.horizon_loss_multiple_series(yi,ci,hi,series_ids)
        series.set_mean_scalar_values_for_series(average)
        relations=b.hloss.stratigraphic_above_below_losses(yi,ci,hi,series).sum()
        li=residual.sum()+variance.sum()+relations
        lu=b.uloss.unit_losses(*net(xu),ui,series).sum() if u is not None else li.new_zeros(())
        opt.zero_grad()
        (residual.sum()+variance.sum()+lu+relations).backward()
        lg=(p.lambda_g*b.oloss.norm_loss_multiple_series(*net(xg),series_ids)).sum()
        lg.backward()
        opt.step()
        schedule.step()
        history.append([li.item(),lu.item(),lg.item()])
        if epoch in (1,100,1000,2500,5000):
            print(folder,epoch,history[-1],time.perf_counter()-start,flush=True)
    assert epoch==5000 and np.isfinite(history).all()
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/'split.npz',it=it,iv=iv,ut=ut,uv=uv)
    np.save(folder/'curve.npy',history)
    torch.save(net.state_dict(),folder/'weights.pt')
    record=dict(epochs=epoch,LI=history[-1][0],LU=history[-1][1],Lglobal=history[-1][2],
                seconds_epoch=(time.perf_counter()-start)/epoch,
                n_i=len(it),n_u=len(ut),n_grid=len(xg),torch=torch.__version__,cuda=torch.version.cuda,
                xy_buffer=p.xy_buffer,z_buffer=p.z_buffer)
    (folder/'train.json').write_text(json.dumps(record,allow_nan=False))

def main(stage,kind):
    torch.backends.cuda.matmul.allow_tf32=False
    for mode in ('default','buffer05'):
        dataset=b.load(kind=='iu') if mode=='default' else enlarged(kind)
        distances=[]
        for fold in range(2):
            name=f'{kind}_k02_{fold:02d}'
            dest=Path('upstream')/mode/name
            with np.load(Path('paper')/name/'split.npz') as split:
                indices=[split[x] for x in ('it','iv','ut','uv')]
            if stage=='train' and not (dest/'train.json').is_file():
                train(dest,dataset,*indices)
            with np.load(dest/'split.npz') as saved:
                for key,idx in zip(('it','iv','ut','uv'),indices):
                    np.testing.assert_array_equal(saved[key],idx)
            if stage=='eval':
                if not (dest/'eval.json').is_file():
                    evaluate(dest,dataset)
                distances.append(json.loads((dest/'eval.json').read_text())['d_test_m'])
            dataset[1].series.set_mean_scalar_values_for_series(None)
        if distances:
            print('COMPLETE',mode,kind,np.mean(distances),min(distances),max(distances),flush=True)

if __name__=='__main__':
    step,case=sys.argv[1:]
    assert step in ('train','eval') and case in ('i','iu')
    if step=='train':
        assert torch.__version__.startswith('1.10.2') and torch.version.cuda=='11.3'
    main(step,case)
