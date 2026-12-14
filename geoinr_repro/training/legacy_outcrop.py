"""Run the Table 3 scripts in the 2022 PyTorch environment. Retain the original loss terms."""
import distutils.version
import torch
import sys
from pathlib import Path
import time, json
import geoinr.args as args

def run(oriented):
    # RTX 2080 Ti has no TF32. Disable Ampere's TF32 mode on the RTX 3090.
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(42)
    script = 'strat_units_normals' if oriented else 'strat_rel_w_units_global'
    code = (Path(args.ROOT_DIR)/'train/mlp/implicit'/(script+'.py')).read_text()
    sys.argv=[script,'--dataset=cbaf','--interface_file=markers_6.vtp','--unit_file=intraformational.vtp',
        '--normal_file=normals2.vtp','--metadata_file=marker_info.csv','--beta=20','--lambda_g=0.0',
        '--num_epocs=2000','--scale_method=custom1','--xy_resolution=100','--z_resolution=10',
        '--xy_buffer=0.0001','--z_buffer=13','--efficient','--youngest_unit_sampled']
    out=Path('results')/('cbaf_6_%d_legacy'%oriented)
    out.mkdir(parents=True,exist_ok=True)
    env={}
    start_code=code.split('current_time =')[0]
    # Skip TensorBoard file output only. Include zero-weight smoothness term.
    pre=start_code+'\nweights_file = '+code.split('weights_file = ',1)[1].split('dur = []')[0]
    exec(pre,env)
    body=code.split('for epoch in range(prog_args.num_epocs):',1)[1].split('    dur.append')[0]
    step=compile('if True:\n'+body,script,'exec')
    rows=[]
    torch.cuda.synchronize()
    t0=time.perf_counter()
    for epoch in range(2000):
        env['epoch']=epoch
        exec(step,env)
        row=dict(epoch=epoch+1,LI=sum(env[k].sum().item() for k in ('loss_h_residuals','loss_h_var','loss_strati_above_below')),
                 LU=env['loss_units'].sum().item())
        if oriented: row['LO']=env['loss_normals'].item()
        rows.append(row)
        if epoch in [0,99,999,1999]: print(out,row,flush=True)
    torch.cuda.synchronize()
    result=dict(rows[-1],seconds_epoch=(time.perf_counter()-t0)/2000)
    torch.save(env['model'].state_dict(),out/'weights.pt')
    (out/'curve.json').write_text(json.dumps(rows,allow_nan=False))
    (out/'metrics.json').write_text(json.dumps(result,allow_nan=False))
    print(result,flush=True)
if __name__=='__main__':
    print(sys.version,torch.__version__,torch.version.cuda,torch.cuda.get_device_name())
    for use in [False,True]:
        run(use)
