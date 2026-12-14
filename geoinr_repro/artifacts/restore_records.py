"""Restore the bundled raw metrics and curves into verified/."""
from pathlib import Path, PurePosixPath
import shutil
import tarfile

from geoinr_repro.artifacts.restore_weights import ARTIFACTS, VERIFIED, manifest, sha256


def main():
    archives = manifest(ARTIFACTS / "experiment-records.sha256")
    files = set()
    VERIFIED.mkdir(exist_ok=True)
    for name, digest in archives.items():
        path = ARTIFACTS / name
        if sha256(path) != digest:
            raise ValueError(f"Archive checksum differs: {name}")
        with tarfile.open(path) as archive:
            for item in archive:
                relative = PurePosixPath(item.name)
                target = VERIFIED.joinpath(*relative.parts)
                if (relative.is_absolute() or ".." in relative.parts or not item.isfile()
                        or item.name in files or target.suffix in (".pt", ".part")
                        or not target.resolve().is_relative_to(VERIFIED.resolve())):
                    raise ValueError(f"Unexpected record: {item.name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                partial = target.with_suffix(target.suffix + ".part")
                with archive.extractfile(item) as source, partial.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                partial.replace(target)
                files.add(item.name)
    print(f"Verified and restored {len(files)} records")


if __name__ == "__main__":
    main()
