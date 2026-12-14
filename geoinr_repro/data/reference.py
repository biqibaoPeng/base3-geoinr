"""Download only the public voxet and stratigraphic codes from NRCan Open File 8969."""
import zipfile,requests,os
from pathlib import Path
from requests.adapters import HTTPAdapter
base='https://ostr-backend-prod.azure.cloud.nrcan-rncan.gc.ca/server/api/core/bitstreams/95d7f2ed-1233-4ea0-974d-4aefe5898d34/content'
dest=Path('refs')
dest.mkdir(exist_ok=True)
session=requests.Session()
session.mount('https://',HTTPAdapter(max_retries=3))
def fetch(a,b):
    response=session.get(base,headers={'Range':f'bytes={a}-{b}'},timeout=90)
    response.raise_for_status()
    assert response.status_code==206 and len(response.content)==b-a+1
    return response.content
length=1692014552
tail=262144
with open(dest/'partial.zip','w+b') as f:
    f.seek(length-tail)
    f.write(fetch(length-tail,length-1))
    f.flush()
    with zipfile.ZipFile(f) as z:
        targets=[v for v in z.infolist() if '/Gocad/Voxet/' in v.filename and v.filename.endswith(('.vo','Strat_code@@'))]
        assert len(targets)==2
        start=min(t.header_offset for t in targets)
        end=max(t.header_offset+t.compress_size+1024 for t in targets)
        print(start,end)
        for t in targets:
            f.seek(t.header_offset)
            f.write(fetch(t.header_offset,t.header_offset+t.compress_size+1024))
            f.flush()
            data=z.read(t)
            print(t.filename,len(data),hex(t.CRC))
            (dest/Path(t.filename).name).write_bytes(data)
(dest/'partial.zip').unlink()
