"""Install the PyTorch 1.10.2, CUDA 11.3 build in a private Linux environment."""
import bz2, hashlib, json, subprocess, os, zipfile, zstandard
from pathlib import Path
os.chdir('legacy')
base='https://mirrors.tuna.tsinghua.edu.cn/anaconda/'
def fetch(url,file):
    subprocess.run(['curl','-fLsS','--max-time','1600','--retry','2',base+url,'-o',str(file)],check=True)
def install(channel,index,packages):
    if not Path(index).exists(): fetch(channel+'repodata.json.bz2',index)
    conda=index=='main.bz2'
    records=json.load(bz2.open(index))['packages.conda' if conda else 'packages']
    for stem in packages:
        name=stem+('.conda' if conda else '.tar.bz2')
        entry=records[name]
        target=Path('pytorch.tar.bz2' if stem.startswith('pytorch-') else name)
        if not target.is_file() or target.stat().st_size!=entry['size']:
            fetch(channel+name,target)
        with target.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==entry['sha256']
        print('verified',name,entry['sha256'],flush=True)
        if conda:
            with zipfile.ZipFile(target) as archive, archive.open('pkg-'+stem+'.tar.zst') as data:
                with subprocess.Popen(['tar','xf','-','-C','env','--wildcards','lib/*'],stdin=subprocess.PIPE) as tar:
                    zstandard.ZstdDecompressor().copy_stream(data,tar.stdin)
                assert tar.returncode==0
        else:
            subprocess.run(['tar','xjf',str(target),'-C','env','--wildcards','lib/*'],check=True)
install('pkgs/main/linux-64/','main.bz2',['libuv-1.44.2-h5eee18b_0','intel-openmp-2021.4.0-h06a4308_3561','mkl-2021.4.0-h06a4308_640','cudatoolkit-11.3.1-h2bc3f7f_2'])
install('cloud/pytorch/linux-64/','repo.bz2',['pytorch-1.10.2-py3.8_cuda11.3_cudnn8.2.0_0'])
