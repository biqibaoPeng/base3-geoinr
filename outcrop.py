"""Table 3 and Fig D1. Execute upstream loading and optimization blocks unchanged."""
import sys, json, time
from pathlib import Path
import torch
import geoinr.args as args

def run(n, oriented, variant):
    tag = f'cbaf_{n}_{int(oriented)}_{variant}'
    out = Path('results') / tag
    out.mkdir(exist_ok=True, parents=True)
    script = 'strat_units_normals' if oriented else 'strat_rel_w_units_global'
    code = (Path(args.ROOT_DIR) / 'train/mlp/implicit' / (script + '.py')).read_text()
    sys.argv = [script, '--dataset=cbaf', f'--interface_file=markers_{n}.vtp',
        '--unit_file=intraformational.vtp', '--metadata_file=marker_info.csv',
        '--normal_file=normals2.vtp', '--beta=20', '--lambda_g=0.0', '--num_epocs=2000',
        '--scale_method=custom1', '--xy_resolution=100','--z_resolution=10',
        '--xy_buffer=0.0001','--z_buffer=13','--efficient','--youngest_unit_sampled']
    # No voxel exports needed. With lambda_g=0 the global term and gradient vanish.
    pre = code.split('# Get Grid Point Data')[0]
    setup = 'weights_file = ' + code.split('weights_file = ',1)[1].split('dur = []')[0]
    setup = setup.replace(', verbose=False','')
    loop = code.split('for epoch in range(prog_args.num_epocs):',1)[1].split('    dur.append')[0]
    if not oriented:
        loop = loop.split('    grid_scalar_pred')[0] + '    optimizer.step()\n    scheduler.step()\n'
    if variant == 'single':
        setup = setup.replace('amsgrad=True', 'amsgrad=True, foreach=False')
    env = {}
    torch.manual_seed(42)
    exec(pre + '\n' + setup, env)
    it = compile('if True:\n'+loop, script, 'exec')
    rows = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    for epoch in range(2000):
        env['epoch'] = epoch
        exec(it, env)
        row = dict(epoch=epoch+1,
            LI=sum(env[key].detach().sum().item() for key in ('loss_h_residuals','loss_h_var','loss_strati_above_below')),
            LU=env['loss_units'].detach().sum().item())
        if oriented:
            row['LO'] = env['loss_normals'].detach().sum().item()
        rows.append(row)
        if epoch in [0, 99, 999, 1999]:
            print(tag,row,flush=True)
    torch.cuda.synchronize()
    result = dict(rows[-1], seconds_epoch=(time.perf_counter()-start)/2000)
    print(tag,result,flush=True)
    torch.save(env['model'].state_dict(), out/'weights.pt')
    (out/'curve.json').write_text(json.dumps(rows,allow_nan=False))
    (out/'metrics.json').write_text(json.dumps(result,allow_nan=False))

if __name__ == '__main__':
    names = sys.argv[1:] or ['6','6n','16n','26n','45n']
    for name in names:
        run(int(name.split('n')[0].split('_')[0]),'n' in name.split('_')[0], name.split('_')[-1] if '_' in name else 'base')
