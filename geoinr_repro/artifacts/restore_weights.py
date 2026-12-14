"""Download and verify the published GeoINR checkpoint archives."""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
VERIFIED = ROOT / "verified"
RELEASE = "https://github.com/biqibaoPeng/base3-geoinr/releases/download/geo-inr-reproduction-v1/"


def manifest(path):
    return {name: digest for digest, name in (line.split(maxsplit=1) for line in path.read_text(encoding="utf-8").splitlines())}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def obtain(path, digest, offline):
    if not path.is_file():
        if offline:
            raise FileNotFoundError(path)
        partial = path.with_suffix(".part")
        print(f"Downloading {path.name}", flush=True)
        with urlopen(RELEASE + path.name, timeout=90) as source, partial.open("wb") as target:
            shutil.copyfileobj(source, target)
        if sha256(partial) != digest:
            raise ValueError(f"Archive checksum differs: {path.name}")
        partial.replace(path)
    if sha256(path) != digest:
        raise ValueError(f"Archive checksum differs: {path}")
    return path


def restore(path, expected, seen):
    with tarfile.open(path) as archive:
        for item in archive:
            relative = PurePosixPath(item.name)
            if (relative.is_absolute() or ".." in relative.parts or not item.isfile()
                    or item.name not in expected or item.name in seen):
                raise ValueError(f"Unexpected archive member: {item.name}")
            target = VERIFIED.joinpath(*relative.parts)
            if not target.resolve().is_relative_to(VERIFIED.resolve()):
                raise ValueError(f"Checkpoint path escapes verified/: {item.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists() or sha256(target) != expected[item.name]:
                partial = target.with_suffix(".part")
                with archive.extractfile(item) as source, partial.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                if sha256(partial) != expected[item.name]:
                    raise ValueError(f"Checkpoint checksum differs: {item.name}")
                partial.replace(target)
            seen.add(item.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "release-assets")
    parser.add_argument("--offline", action="store_true", help="Use archives already in --cache")
    parser.add_argument("--verify-only", action="store_true", help="Verify weights already restored under verified/")
    args = parser.parse_args()
    expected = manifest(ARTIFACTS / "weights.sha256")
    if len(expected) != 242:
        raise ValueError("The archived experiment contains exactly 242 checkpoints.")
    if args.verify_only:
        for name, digest in expected.items():
            if sha256(VERIFIED / name) != digest:
                raise ValueError(f"Checkpoint checksum differs: {name}")
    else:
        args.cache.mkdir(parents=True, exist_ok=True)
        seen = set()
        for name, digest in manifest(ARTIFACTS / "release-assets.sha256").items():
            restore(obtain(args.cache / name, digest, args.offline), expected, seen)
        if seen != expected.keys():
            raise ValueError("The release is missing one or more checkpoints.")
    print(f"Verified {len(expected)} checkpoints")


if __name__ == "__main__":
    main()
