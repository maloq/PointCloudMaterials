# Git object store compaction — 24–28 October 2026

`.git` went from 3.1 GB to about 0.5 GB without rewriting history or changing any
commit ID. No branch was force-pushed.

1. **2026-10-24.** Expired reflogs and ran `git gc --prune=1.hour.ago`. This dropped
   about 2.75 GB of unreachable objects, mostly ~25 superseded copies of
   `docs/datasets/registry.json`.
2. **2026-10-28.** Moved the orphaned local commit `7b89a724` ("png upload",
   teshbek, 2026-09-18) out of the repository. Its 1,444 changed files are
   mostly raytraced snapshot PNGs under `output/factor_vae_archive`, `output/mace*`
   and `output/mace_vicreg_*_20260910`. The commit was on no branch and was never
   pushed. Only the pin `refs/backup/png-upload-20260918` kept its 1.8 GB alive.
   The commit and its full ancestry are kept in one bundle; see the
   [receipt](receipt.json):

   `/work/PERSO/vmorozov/archives/git-png-upload-20260918/png-upload-20260918.bundle`

Restore the commit into a clone:

```sh
git fetch /work/PERSO/vmorozov/archives/git-png-upload-20260918/png-upload-20260918.bundle \
  'refs/backup/png-upload-20260918:refs/backup/png-upload-20260918'
```

Move the bundle to STORE once quota allows and update the receipt.
