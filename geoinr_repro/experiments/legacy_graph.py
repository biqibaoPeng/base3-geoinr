"""Isolate the PyTorch version on the expanded-domain two-fold experiment."""
from pathlib import Path
import json, sys
import numpy as np
import torch
from geoinr_repro.training import basin
from geoinr_repro.experiments.buffer_cv import enlarged
from geoinr_repro.evaluation.evaluate import evaluate

def run(stage):
    torch.backends.cuda.matmul.allow_tf32=False
    assert basin.SEED==42 and not basin.ARCHIVE
    for case in ('iu','i'):
        data=enlarged(case)
        values=[]
        for fold in range(2):
            name=f'{case}_k02_{fold:02d}'
            target=Path('legacy_graph')/name
            with np.load(Path('paper')/name/'split.npz') as source:
                part=[source[key] for key in ('it','iv','ut','uv')]
            if stage=='train' and not (target/'train.json').is_file():
                with torch.cuda.stream(torch.cuda.Stream()):
                    basin.train(data,2,fold,*part,target)
                torch.cuda.synchronize()
                (target/'software.json').write_text(json.dumps(dict(torch=str(torch.__version__),cuda=torch.version.cuda)))
            with np.load(target/'split.npz') as saved:
                for key,expected in zip(('it','iv','ut','uv'),part):
                    np.testing.assert_array_equal(saved[key],expected)
            if stage=='eval':
                if not (target/'eval.json').is_file():
                    evaluate(target,data)
                values.append(json.loads((target/'eval.json').read_text())['d_test_m'])
            data[1].series.set_mean_scalar_values_for_series(None)
        if values: print('COMPLETE',case,np.mean(values),min(values),max(values),flush=True)
if __name__=='__main__':
    stage=sys.argv[1]
    assert stage in ('train','eval')
    if stage=='train':
        assert torch.__version__.startswith('1.10.2') and torch.version.cuda=='11.3'
    run(stage)
