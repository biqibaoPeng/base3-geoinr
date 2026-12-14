# Reproduction artifacts

The record archive contains 1,498 files, including model settings, epoch-level losses, train/test memberships, horizon numbers, distance residuals, and validation logs used by the reporting scripts. Run `python -m geoinr_repro restore-records` to unpack these files under `verified/`. Run `python -m geoinr_repro verify` to recompute the tables and the Chinese results report.

Model checkpoints are available as 32 archives totaling about 801 MB in the [checkpoint release](https://github.com/biqibaoPeng/base3-geoinr/releases/tag/geo-inr-reproduction-v1). The volume manifest records archive digests, and the checkpoint manifest records the SHA-256 of each of the 242 files. The [volume index](weight-volumes.csv) maps a checkpoint path to its download volume. `paper/i/` is the main interface-only model and `paper/iu/` is the main model with unit constraints. Paths containing `_kNN_FF` use `NN` folds and zero-based fold number `FF`.

```bash
# Restore the two full basin models without downloading the complete checkpoint set.
python -m geoinr_repro.artifacts.restore_weights --model paper/i/weights.pt --model paper/iu/weights.pt

# Restore all models and verify both the metrics and the complete checkpoint set.
python -m geoinr_repro.artifacts.restore_weights
python -m geoinr_repro verify --weights
```

The checkpoint contents are PyTorch state dictionaries. Model definitions and the required source input snapshot are included with the repository. The archive and Release contain outputs from the reported runs. Recomputed values and known differences with the published paper are in the [results report](../reports/RESULTS.md).
