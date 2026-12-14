"""Recover the only two published subsets directly from coordinates, labels and row IDs."""
from pathlib import Path
import re,tarfile,numpy as np

def read_vtp(raw):
    head,data=raw.split(b'<AppendedData',1)
    assert b'LittleEndian' in head and b'UInt64' in head and b'encoding="raw"' in data[:80]
    data=data.split(b'_',1)[1]
    out={}
    for kind,name,off in re.findall(b'<DataArray type="(.*?)".*?Name="(.*?)".*?offset="([0-9]+)"',head.split(b'</Points>')[0]):
        pos=int(off)
        length=int.from_bytes(data[pos:pos+8],'little')
        val=np.frombuffer(data[pos+8:pos+8+length],dtype={b'Float64':'<f8',b'Int32':'<i4',b'Int64':'<i8'}[kind])
        out[name.decode()]=val.reshape(-1,3) if name==b'Points' else val
    return out

def derive():
    root = Path(__file__).resolve().parents[2]
    with tarfile.open(root/'data/geoinr-upstream.tar.gz','r:gz') as src:
        raw={Path(p.name).stem:read_vtp(src.extractfile(p).read()) for p in src if '/unconformities/' in p.name and p.name.endswith('.vtp')}
    removed=np.loadtxt(Path('excluded.csv') if Path('excluded.csv').is_file() else root/'reports/excluded.csv',delimiter=',',skiprows=1,usecols=0,dtype=int)
    assert len(removed)==50
    output={}
    for name,key in [('marker','i'),('unit','u')]:
        full,partial=raw[name+'s'],raw[name+'_subset']
        lut={p.tobytes():j for j,p in enumerate(full['Points'])}
        train=np.array([lut[p.tobytes()] for p in partial['Points']])
        assert len(lut)==len(full['Points']) and np.all(np.diff(train)>0)
        np.testing.assert_array_equal(full[next(iter(full))][train],partial[next(iter(partial))])
        ids=partial['vtkOriginalPointIds']
        if key=='i':
            np.testing.assert_array_equal(full['vtkOriginalPointIds'][train],ids)
            universe=np.arange(4708)
        else:
            universe=np.delete(np.arange(11320),removed)
        print(key,'source indices minus vtkOriginalPointIds',np.unique(train-ids,return_counts=True))
        test=np.setdiff1d(universe,train)
        assert len(test)==(236 if key=='i' else 564)
        mapped=np.searchsorted(universe,train)
        np.testing.assert_array_equal(universe[mapped],train)
        output[key+'t']=mapped
        output[key+'v']=np.searchsorted(universe,test)
        print('held out',name,len(test),'including 3519?',3519 in test,'including 291?',291 in test)
        if key=='i':
            gaps=np.setdiff1d(np.arange(4712),full['vtkOriginalPointIds'])
            print('excluded marker IDs in pre-processing',gaps)
            print('held-out by level',np.unique(full['level'][test],return_counts=True))
        else:
            # Four absent basement markers correspond to absent unit-51 records.
            label=full[next(iter(full))]
            absent=removed[label[removed]==51]
            assert len(absent)==len(gaps)==4
            np.testing.assert_array_equal(train-np.searchsorted(absent,train),ids)
            print('original unit IDs agree for all 10706 retained points')
    return output

if __name__=='__main__':
    original = derive()
    path = Path(__file__).resolve().parents[2]/'data/published_split.npz'
    with np.load(path) as saved:
        assert set(saved.files)==set(original)
        for key, indexes in original.items():
            np.testing.assert_array_equal(saved[key],indexes)
    print('Published split verified')
