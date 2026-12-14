"""Verify new holdouts and the unified enlarged-domain experiment in verified/."""
import csv,json,sys,zipfile
from pathlib import Path
import numpy as np

METRICS_ONLY = '--metrics-only' in sys.argv

def rows(path):
    with open(path,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(path,header,items):
    with open(path,'w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(header.split());w.writerows(items)
def check(d,kind,published=False,repeat=None):
    def js(n):return json.loads((d/(n+'.json')).read_text())
    m=js('train')
    assert m['epochs']==5000
    if not METRICS_ONLY or (d/'weights.pt').is_file():
        with zipfile.ZipFile(d/'weights.pt') as z:
            assert z.testzip() is None
    a=np.load(d/'curve.npy')
    assert a.shape==(5000,3) and np.isfinite(a).all()
    np.testing.assert_array_equal(a[-1],[m['LI'],m.get('LU',0),m['Lglobal']])
    if repeat is None:
        ref=Path('published_split.npz') if published else Path('paper')/d.name/'split.npz'
        with np.load(ref) as expected:
            source={name:expected[name] for name in expected.files}
    else:
        k,fold=repeat
        rng=np.random.RandomState(0)
        source={}
        for name,total in [('i',4708),('u',11270 if kind=='iu' else 0)]:
            validation=np.sort(np.array_split(rng.permutation(total),k)[fold])
            source[name+'v']=validation
            source[name+'t']=np.setdiff1d(np.arange(total),validation)
    with np.load(d/'split.npz') as split:
        for name in ('it','iv','ut','uv'):
            if name.startswith('u') and kind=='i':assert len(split[name])==0
            else:np.testing.assert_array_equal(split[name],source[name])
        assert (len(split['it']),len(split['ut']))==(m['n_i'],m['n_u'])
        ids=split['iv'] if len(split['iv']) else split['it']
        key='d_test_m' if len(split['iv']) else 'd_train_m'
    with np.load(d/'distances.npz') as dist:
        np.testing.assert_array_equal(ids,dist['index'])
        h,r=dist['horizon'],dist['residual']
        assert np.array_equal(np.unique(h),np.arange(7)) and np.isfinite(r).all() and (r>=0).all()
        val=np.mean([r[h==j].mean() for j in range(7)])
        np.testing.assert_allclose(js('eval')[key],val,rtol=1e-10)
    if published:
        assert len(ids)==236 and m['n_grid']==4914 and 3519 not in ids
    elif repeat is not None:
        assert m['seed']==0 and (m['k'],m['fold'])==repeat and m['n_grid']==4914
    else:
        domain=js('domain')
        assert domain['kind']==kind and domain['xy_buffer']==domain['z_buffer']==0.05
        assert m['n_grid']==domain['n_grid'] and m['seed']==42
        assert tuple(domain['dims'])==((136,216,190) if kind=='i' else (136,216,191))
    return [m['LI'],m.get('LU','') if kind=='iu' else '',m['Lglobal'],float(val)]

def main(partial):
    assert __debug__
    public=[]
    for model,kind in [('published','i'),('published','iu'),('published_cpu_ftz','i')]:
        d=Path(model)/kind
        if partial and not (d/'eval.json').exists():continue
        public.append([model,kind,*check(d,kind,True)])
    save('published.csv','source case LI LU Lglobal d_test_m',public)
    print('public',public)
    vals=[]
    for threads in range(2,9):
        path=Path(f'legacy_threads{threads}')
        if partial and not (path/'cpu_legacy/normal1_loss32/metrics.json').is_file():continue
        assert (path/'cpu_legacy.log').read_text().splitlines()[:2]==['torch 1.10.2',f'threads {threads}']
        for n in (0,1):
            d=path/'cpu_legacy'/f'normal{n}_loss32'
            m=json.loads((d/'metrics.json').read_text())
            a=np.load(d/'curve.npy')
            assert m['epoch']==2000 and np.isfinite(a).all() and a.shape==(2000,3)
            np.testing.assert_array_equal(a[-1],[m['LI'],m['LU'],m.get('LO',0.)])
            np.testing.assert_allclose(a[0],np.load(Path('cpu_legacy')/d.name/'curve.npy')[0],rtol=1e-5,atol=1e-6)
            vals.append([threads,n,m['LI'],m['LU'],m.get('LO',''),m['seconds_epoch']])
    save('legacy_threads.csv','threads normal LI LU LO seconds_epoch',vals)
    print('thread controls',len(vals))
    full=[];folds=[];groups=[]
    for kind in ('i','iu'):
        d=Path('buffer05')/kind
        if not partial or (d/'eval.json').is_file():full.append([kind,*check(d,kind)])
    for r in rows('cross_validation.csv'):
        kind,k=r['case'],int(r['k'])
        vals=[]
        for j in range(k):
            d=Path('buffer05')/f'{kind}_k{k:02d}_{j:02d}'
            if partial and not (d/'eval.json').is_file(): continue
            a=check(d,kind)
            vals.append(a[-1]);folds.append([kind,k,j,a[-1]])
        if len(vals)==k:
            groups.append([kind,k,*[r['paper_'+n+'_m'] for n in ('mean','min','max')],np.mean(vals),min(vals),max(vals)])
    if not partial:assert (len(public),len(full),len(folds),len(groups))==(3,2,74,8)
    save('buffer_full.csv','case LI LU Lglobal d_train_m',full)
    save('buffer_folds.csv','case k fold d_test_m',folds)
    save('buffer_cv.csv','case k paper_mean_m paper_min_m paper_max_m mean_m min_m max_m',groups)
    print('checked',len(folds),'folds,',len(groups),'complete groups',len(full),'full models')
    repeat_groups=[];repeat_folds=[]
    for r in rows('cross_validation.csv'):
        kind,k=r['case'],int(r['k'])
        if k not in (2,5):continue
        scores=[]
        for fold in range(k):
            d=Path('buffer05_seed0') / f'{kind}_k{k:02d}_{fold:02d}'
            if partial and not (d/'eval.json').is_file():continue
            score=check(d,kind,repeat=(k,fold))[-1]
            scores.append(score);repeat_folds.append([kind,k,fold,score])
        if len(scores)==k:
            repeat_groups.append([kind,k,*[r['paper_'+n+'_m'] for n in ('mean','min','max')],np.mean(scores),min(scores),max(scores)])
    if not partial:assert len(repeat_groups)==4 and len(repeat_folds)==14
    save('seed0_folds.csv','case k fold d_test_m',repeat_folds)
    save('seed0_cv.csv','case k paper_mean_m paper_min_m paper_max_m mean_m min_m max_m',repeat_groups)

if __name__=='__main__':
    main('--partial' in sys.argv)
