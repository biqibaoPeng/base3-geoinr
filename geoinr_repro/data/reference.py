"""Download and verify the two reference voxet files from NRCan Open File 8969."""
import argparse
from pathlib import Path
import shutil
import zipfile

from geoinr_repro.artifacts.restore_weights import ROOT, manifest, sha256

URL = ('https://ostr-backend-prod.azure.cloud.nrcan-rncan.gc.ca/server/api/core/'
       'bitstreams/95d7f2ed-1233-4ea0-974d-4aefe5898d34/content')
ARCHIVE_SIZE = 1692014552
ZIP_TAIL_SIZE = 262144
STRATIGRAPHY = 'SK_2km_10m_2022SK_vo_2km_10m_2022_Strat_code@@'


def check_file(path, digest):
    if sha256(path) != digest:
        raise ValueError(f'Reference checksum differs: {path}')


def reference_manifest():
    return manifest(ROOT / 'data/gocad.sha256')


def download(directory, wanted):
    import requests
    from requests.adapters import HTTPAdapter

    with requests.Session() as session:
        session.mount('https://', HTTPAdapter(max_retries=3))

        def fetch(start, end):
            with session.get(URL, headers={'Range': f'bytes={start}-{end}'}, timeout=90) as response:
                response.raise_for_status()
                expected = f'bytes {start}-{end}/{ARCHIVE_SIZE}'
                if response.status_code != 206 or response.headers.get('Content-Range') != expected:
                    raise ValueError('Reference server did not return the requested byte range. See data/README.md.')
                if len(response.content) != end - start + 1:
                    raise ValueError('Truncated reference download')
                return response.content

        directory.mkdir(parents=True, exist_ok=True)
        with (directory / 'partial.zip').open('w+b') as stream:
            stream.seek(ARCHIVE_SIZE - ZIP_TAIL_SIZE)
            stream.write(fetch(ARCHIVE_SIZE - ZIP_TAIL_SIZE, ARCHIVE_SIZE - 1))
            stream.flush()
            with zipfile.ZipFile(stream) as archive:
                entries = {Path(item.filename).name: item for item in archive.infolist()
                           if '/Gocad/Voxet/' in item.filename}
                for name, digest in wanted.items():
                    item = entries[name]
                    stream.seek(item.header_offset)
                    stream.write(fetch(item.header_offset, item.header_offset + item.compress_size + 1024))
                    stream.flush()
                    partial = directory / (name + '.part')
                    with archive.open(item) as packed, partial.open('wb') as output:
                        shutil.copyfileobj(packed, output)
                    check_file(partial, digest)
                    partial.replace(directory / name)
        (directory / 'partial.zip').unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=Path('refs'))
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    missing = {}
    for name, digest in reference_manifest().items():
        path = args.directory / name
        if path.exists() or args.verify_only:
            check_file(path, digest)
        else:
            missing[name] = digest
    if missing:
        download(args.directory, missing)
    print('Verified both Open File 8969 reference files')


if __name__ == '__main__':
    main()
