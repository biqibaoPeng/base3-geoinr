# Inputs and provenance

| Input | Source and use |
| --- | --- |
| `geoinr-upstream.tar.gz` | Unmodified snapshot of the authors' public GeoINR package used for training. It contains source code, VTK input data, formation metadata, and the supplied planar initialization checkpoints. Original notices are retained in the archive and in [licenses](../licenses/). |
| `published_split.npz` | Recovered membership of the publicly supplied training subset. Keys `it` and `iv` index interface training and holdout rows. Keys `ut` and `uv` index the corresponding unit rows in the 11,270-point reconstructed file. All row indices are zero-based. |
| `gocad.sha256` | Expected contents of the two Open File 8969 reference files. They are retrieved from the publisher for the Fig. 11 comparison and the terrain-clipping control. |

The upstream archive SHA-256 is `bebded85c6d6dbb3bb11290bec075aca604e83b46344cf29fb8a6f2cdf0e3032`. The public project and its archived release describe the method and input provenance. [Upstream repository](https://github.com/MichaelHillier/GeoINR) · [Zenodo archive](https://doi.org/10.5281/zenodo.8352541)

## Case 1

The VTK files under `geoinr/data/unconformities/` contain the 4,708 interface points and the original 11,320 unit records. The main reproduction removes 50 deep records at four wells to match the paper's count of 11,270. The same reconstruction is applied each time by `scripts/setup.sh`. The paper's original row selection and split indices are unavailable. The repository documents the exact exclusions and the seed-42 test assignment used for the reproduction. [Excluded records](../reports/excluded.csv) · [Split derivation](../geoinr_repro/data/split_audit.py)

## Case 2

The VTK files under `geoinr/data/cbaf/` contain the interface, unit, and orientation observations. Table 3 uses `markers_6.vtp`, `intraformational.vtp`, and, for the orientation case, `normals2.vtp`. Appendix D uses the supplied interface subsets with 16, 26, and 45 points.

## Open File 8969 reference

Run `python -m geoinr_repro.data.reference` from the repository root after installing the training dependencies. The downloader retrieves the two Voxet files from the published model archive, verifies their ZIP CRC and SHA-256, and writes them to `refs/`. If the download endpoint does not support byte ranges, download the model archive from its publisher and extract these two files from `3D/Objects/Gocad/Voxet/`.

- `SK_2km_10m_2022.vo`
- `SK_2km_10m_2022SK_vo_2km_10m_2022_Strat_code@@`

Keep the original filenames in `refs/` and run `python -m geoinr_repro.data.reference --verify-only`. These files are maintained by the Geological Survey of Canada under the terms of that publication. [Open File 8969](https://doi.org/10.4095/331747)
