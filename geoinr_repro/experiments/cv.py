"""Run every split. Reuse completed folds, verify split indices and training configuration."""
import json, time, gc, sys
import numpy as np
import torch
from geoinr_repro.training import basin
from geoinr_repro.evaluation.evaluate import evaluate
from pathlib import Path
from geoinr_repro.training.basin import ROOT, SEED

def run():
    for k in (list(map(int,sys.argv[1:])) or [2,5,10,20]):
        for kind in ('i','iu'):
            data=basin.load(kind=='iu')
            p,i,u,*_=data
            rng=np.random.RandomState(SEED)
            isplits=basin.indices(len(i.coords),k,rng)
            usplits=basin.indices(len(u.coords),k,rng) if u else [(np.array([],int),)*2]*k
            errors=[]
            for fold,((it,iv),(ut,uv)) in enumerate(zip(isplits,usplits)):
                out=ROOT/f'{kind}_k{k:02d}_{fold:02d}'
                if basin.ARCHIVE:
                    assert ROOT != Path('paper')
                    with np.load(Path('paper')/out.name/'split.npz') as primary:
                        for key,idx in zip(['it','iv','ut','uv'],[it,iv,ut,uv]):
                            np.testing.assert_array_equal(primary[key],idx)
                print(time.strftime('%F %T'),out,flush=True)
                if not (out/'train.json').is_file():
                    basin.train(data,k,fold,it,iv,ut,uv,out)
                    gc.collect()
                meta=json.loads((out/'train.json').read_text())
                assert bool(meta.get('archive'))==basin.ARCHIVE
                assert meta['seed']==SEED and meta['epochs']==5000
                with np.load(out/'split.npz') as check:
                    for key,idx in zip(['it','iv','ut','uv'],[it,iv,ut,uv]):
                        np.testing.assert_array_equal(check[key],idx)
                if not (out/'eval.json').is_file():
                    evaluate(out,data)
                errors.append(json.loads((out/'eval.json').read_text())['d_test_m'])
                i.series.set_mean_scalar_values_for_series(None)
                gc.collect()
            print('COMPLETE',kind,k,np.mean(errors),min(errors),max(errors),flush=True)
            del data
            gc.collect()
if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        run()
