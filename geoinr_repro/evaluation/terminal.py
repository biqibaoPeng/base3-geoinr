"""Recompute Table 3 losses on unchanged final weights after the last AdamW step."""
from pathlib import Path
import numpy as np, torch, csv
from geoinr_repro.training.cpu_check import (args,DATA,InterfaceData,UnitData,NormalData,get_scaler,SeriesMLP,
                       hloss,uloss,oloss)

def replay(normal,folder,bits):
    p=args.arg_parse()
    root=DATA.parent/'cbaf'
    i=InterfaceData(str(root/'markers_6.vtp'),2,str(root/'marker_info.csv'),True,True)
    u=UnitData(str(root/'intraformational.vtp'),i.series)
    n=NormalData(str(root/'normals2.vtp'))
    scale=get_scaler('custom1',np.concatenate([i.coords,u.coords]),[-1,1])
    series=i.series
    net=SeriesMLP(3,p,len(series.series_dict))
    if bits==64: net.double()
    net.load_state_dict(torch.load(folder/'weights.pt',map_location='cpu',weights_only=True))
    net.eval()
    for ds in [i,u,n]:
        ds.transform(scale)
        ds.convert_to_torch()
        if bits==64:ds.coords=ds.coords.double()
    if bits==64:
        n.normal_data=n.normal_data.double()
    y,c=net(i.coords)
    r,v,_,m=hloss.horizon_loss_multiple_series(y,c,i.horizon_interface_indices,series.series_dict)
    series.set_mean_scalar_values_for_series(m)
    ab=hloss.stratigraphic_above_below_losses(y,c,i.horizon_interface_indices,series).sum()
    lu=uloss.unit_losses(*net(u.coords),u.unit_indices,series).sum()
    lo=oloss.normal_loss_multiple_series(*net(n.coords),n.normal_data).item() if normal else None
    return [(r.sum()+v.sum()+ab).item(),lu.item(),lo]

def run():
    torch.set_num_threads(1)
    with open('terminal.csv','w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('normal model evaluation_bits LI LU LO'.split())
        for n in (0,1):
            for tag in ('base','legacy','graph','double','loss32','loss64'):
                path=(Path('cpu_check')/f'normal{n}_{tag}' if tag.startswith('loss') else
                      Path('results')/f'cbaf_6_{n}_{tag}')
                if not (path/'weights.pt').is_file(): raise FileNotFoundError(path)
                for bits in (32,64):
                    v=replay(n,path,bits)
                    assert np.isfinite(v[:2+n]).all()
                    writer.writerow([n,tag,bits,*v])
                    print(n,tag,bits,*v)
if __name__=='__main__':run()
