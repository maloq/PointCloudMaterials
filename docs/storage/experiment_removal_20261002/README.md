# Experiment removal — 2 October 2026

The user-authorized cleanup removed 13 reviewed result folders. Their reports,
tables, plots and text provenance (48,774 files) are preserved in one archive:

`/work/PERSO/vmorozov/archives/docs-storage-20261023/experiment_removal_20261002-results.tar.zst`

The loose copy under `results/` was removed on 2026-10-24 after every file was
verified against the archive; see the [archive receipt](archive.json).
[preserved.json](preserved.json) still lists original sources and SHA-256 checksums;
its `saved` paths are now archive members under `payload/`. Move the archive to
STORE once quota allows and update the receipt.

Restore one folder (or omit the member path to restore everything):

```sh
zstd -dc /work/PERSO/vmorozov/archives/docs-storage-20261023/experiment_removal_20261002-results.tar.zst \
  | tar -x -C docs/storage/experiment_removal_20261002/results --strip-components=1 \
    payload/11-spatial_vicreg_bias
```

`configs/analysis/response_cluster_comparison_20261003.json` (`viewer_archive`) and
`configs/relaxation_index.json` (`liquid-full` plan) point into `results/`; restore
those folders first before rerunning their workflows.
See also the [cleanup receipt](receipt.json) and [inventory](inventory.csv).
