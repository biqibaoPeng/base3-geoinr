"""Verify final metrics directly from point distances, folds and training logs.
Usage: python report.py [--partial] [--root verified]
"""
import argparse, csv, json, os
from pathlib import Path
import numpy as np
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
parser.add_argument('--partial',action='store_true')
options=parser.parse_args()
os.chdir(options.root)
paper=Path('paper')
results=Path('results')
partial=options.partial
def read(p):
    return json.loads(p.read_text())
def table(path,header,rows):
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
def verify(d):
    meta=read(d/'train.json')
    metrics=read(d/'eval.json')
    curve=np.load(d/'curve.npy')
    assert curve.shape==(5000,3) and meta['epochs']==5000 and np.isfinite(curve).all()
    np.testing.assert_array_equal(curve[-1],[meta['LI'],meta.get('LU',0.),meta['Lglobal']])
    with np.load(d/'split.npz') as z:
        it,iv,ut,uv=[z[x] for x in ('it','iv','ut','uv')]
    with np.load(d/'distances.npz') as z:
        ind,labels,dist=[z[x] for x in ('index','horizon','residual')]
    assert len(it)==meta['n_i'] and len(ut)==meta['n_u'] and meta['seed']==42
    if d.parent.name=='grid5000':
        assert meta['n_grid']==5000
    if d.parent==paper:
        assert meta['n_grid']==4914 and not meta.get('archive')
    rng=np.random.RandomState(meta['seed'])
    for total,test in [(4708,iv),(11320 if d.parent==results else 11270,uv)]:
        if meta['k'] and (test is iv or d.name.startswith('iu')):
            expected=np.array_split(rng.permutation(total),meta['k'])[meta['fold']]
            np.testing.assert_array_equal(np.sort(expected),test)
    assert np.array_equal(np.sort(np.r_[it,iv]),np.arange(4708))
    if d.name.startswith('iu'):
        assert np.array_equal(np.sort(np.r_[ut,uv]),np.arange(11320 if d.parent==results else 11270))
    assert np.array_equal(ind,iv if meta['k'] else it)
    assert dist.shape==labels.shape==ind.shape and np.array_equal(np.unique(labels),np.arange(7))
    assert (dist>=0).all() and np.isfinite(dist).all()
    means=[dist[labels==h].mean() for h in range(7)]
    np.testing.assert_allclose(np.mean(means),metrics['d_test_m' if meta['k'] else 'd_train_m'],rtol=1e-10)
    return {**meta,**metrics},iv,uv

rows=[]
def compare(tag,name,ref,val,unit=''):
    rows.append([tag,name,unit,ref,val])
for name,li,lg,dist,sec in [('i',.0122,.0046,6.7,.2),('iu',.0119,.0059,6.4,.4)]:
    d=paper/name
    if partial and not (d/'eval.json').exists(): continue
    r,_,_=verify(d)
    for key,ref,unit in [('LI',li,''),('Lglobal',lg,''),('d_train_m',dist,'m'),('seconds_epoch',sec,'s'),('inference_s',1.4,'s')]:
        compare(name,key,ref,r[key],unit)
    if name=='iu':
        compare(name,'LU',.001,r['LU'])
        assert r['n_compared']>0 and r['n_same']/r['n_compared']==r['similarity']
        compare(name,'Fig11',96,100*r['similarity'],'%')
if (results/'iu/eval.json').exists(): verify(results/'iu')
targets={'i':{2:(15.6,15.5,15.7),5:(16.2,12.1,27.7),10:(17.5,10.8,58.1),20:(21.7,10.1,191.4)},
         'iu':{2:(13,12.8,13.1),5:(18.5,10.4,47.8),10:(27,10,170.2),20:(31,7.8,412.1)}}
folds=[]; groups=[]; sensitivity=[]; archived=[]
for kind,ks in targets.items():
    for k,ref in ks.items():
        ds=[]; test_i=[]; test_u=[]; padded=[]; older=[]
        for fold in range(k):
            d=paper/f'{kind}_k{k:02d}_{fold:02d}'
            if partial and not (d/'eval.json').exists(): continue
            r,iv,uv=verify(d)
            assert (r['k'],r['fold'])==(k,fold)
            test_i.extend(iv); test_u.extend(uv)
            ds.append(r['d_test_m'])
            folds.append([kind,k,fold,len(iv),len(uv),ds[-1]])
            if (d/'extension.npz').exists():
                with np.load(d/'extension.npz') as ext, np.load(d/'distances.npz') as src:
                    h=src['horizon']
                    a,b=ext['layers10'],ext['layers20']
                    assert (a<=src['residual']+1e-6).all() and (b<=a+1e-5).all()
                    padded.append([np.mean([v[h==t].mean() for t in range(7)]) for v in (a,b)])
            alt=Path('archive')/d.name
            if (alt/'eval.json').exists():
                other,ai,au=verify(alt)
                assert other['archive'] and other['grid_gradient']==(kind=='iu')
                np.testing.assert_array_equal(ai,iv)
                np.testing.assert_array_equal(au,uv)
                older.append(other['d_test_m'])
        if len(ds)==k:
            np.testing.assert_array_equal(np.sort(test_i),np.arange(4708))
            np.testing.assert_array_equal(np.sort(test_u),np.arange(11270 if kind=='iu' else 0))
            values=(np.mean(ds),min(ds),max(ds))
            groups.append([kind,k,*ref,*values])
            if len(padded)==k:
                for extent,v in zip([10,20],np.array(padded).T):
                    sensitivity.append([kind,k,extent,*ref,np.mean(v),min(v),max(v)])
            if len(older)==k:
                archived.append([kind,k,*ref,np.mean(older),min(older),max(older)])
            print(kind,k,ref,values)
table('folds.csv',['case','k','fold','interface_test_n','unit_test_n','d_test_m'],folds)
table('cross_validation.csv',['case','k','paper_mean_m','paper_min_m','paper_max_m','mean_m','min_m','max_m'],groups)
table('extension.csv',['case','k','extra_layers_each_side','paper_mean_m','paper_min_m','paper_max_m','mean_m','min_m','max_m'],sensitivity)
table('archive.csv',['case','k','paper_mean_m','paper_min_m','paper_max_m','mean_m','min_m','max_m'],archived)
grid_rows=[]
for kind in ['i','iu']:
    for tag in (kind,kind+'_k02_00',kind+'_k02_01'):
        d=Path('grid5000')/tag
        if not (d/'eval.json').is_file(): continue
        r,ai,au=verify(d)
        with np.load(paper/tag/'split.npz') as z:
            np.testing.assert_array_equal(z['iv'],ai)
            np.testing.assert_array_equal(z['uv'],au)
        grid_rows.append([tag,r['LI'],r.get('LU',''),r['Lglobal'],r.get('d_train_m',''),r.get('d_test_m','')])
table('grid5000.csv',['trial','LI','LU','Lglobal','d_train_m','d_test_m'],grid_rows)
trials=[]
for d in sorted(results.glob('cbaf_6_*')):
    if not (d/'metrics.json').is_file(): continue
    r=read(d/'metrics.json')
    if (d/'curve.npy').is_file():
        a=np.load(d/'curve.npy')
        assert a.shape==(2000,3) and np.isfinite(a).all()
        np.testing.assert_allclose(a[-1],[r['LI'],r['LU'],r.get('LO',0)])
    else:
        a=read(d/'curve.json')
        assert len(a)==2000 and all(a[-1][key]==r[key] for key in a[-1])
        assert all(t['epoch']==j+1 and all(np.isfinite(list(t.values()))) for j,t in enumerate(a))
    assert r['epoch']==2000
    trials.append([d.name,r['LI'],r['LU'],r.get('LO',''),r['seconds_epoch']])
table('cbaf_variants.csv',['trial','LI','LU','LO','seconds_epoch'],trials)
for normal,li,lu,sec in [(0,2e-7,3.4e-5,.028),(1,4.8e-7,7.1e-5,.061)]:
    tag=f'cbaf_6_{normal}_base'
    r=read(results/tag/'metrics.json')
    for key,ref in [('LI',li),('LU',lu),('seconds_epoch',sec)]:
        compare(tag,key,ref,r[key],'s' if key=='seconds_epoch' else '')
    if normal: compare(tag,'LO',4.2e-4,r['LO'])
table('comparison.csv',['case','metric','unit','paper','reproduced'],rows)
if not partial:
    assert len(groups)==8 and len(folds)==74 and len(rows)==19
    assert len(sensitivity)==16 and len(archived)>=2
    for n in [16,26,45]:
        d=results/f'cbaf_{n}_1_base'
        assert len(read(d/'curve.json'))==2000
print('verified',len(rows),'direct comparisons and',len(folds),'folds')
