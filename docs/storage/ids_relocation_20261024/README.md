# IDS relocation, 24 October 2026

The user authorized moving selected small-file-heavy historical STORE folders to IDS and removing the verified originals. This batch is limited to the ten explicit roots in `/work/PERSO/vmorozov/ids-relocation-20261024/plan.json`.

The directly readable destination is `/home/ids/vmorozov/store-relocated-20261023/<original relative path>`. Each completed STORE directory is replaced by a compatibility symlink. Main catalogue entries use the `retained` root and machine legacy paths resolve to IDS. Historical scientific states are preserved.

`status.json` records durable per-folder receipts. A folder is complete only when its state is `relocated_to_ids`. Planned or verified copies may still have originals on STORE. Recovery archives, full SHA-256 manifests and receipts are under `/work/PERSO/vmorozov/ids-relocation-20261024/`. The archive contains `payload/` and its embedded `ARCHIVE-MANIFEST.json`. Relative symlinks that leave a moved tree are rewritten in the readable copy to preserve their original destination; exact original links remain in the archive and rewrites are recorded.

Packing and source retirement run serially, sharing the earlier repacking lock. The worker hashes every source file while packing, verifies archive extraction and persisted destination bytes, checks source signatures and active processes, and removes only manifest-listed originals. Unknown or changed files stop removal. No STORE-wide discovery is performed.

The gateway controller is `/work/PERSO/vmorozov/ni-relocation-20261024/coordinate-remote.py`. Its log is `coordinator.log` in that directory. It first finishes this IDS batch, then transfers Ni. Read `current.json` in this batch directory for the active file operation. Do not start another controller while it is alive.

To restore a recovery archive, choose a NEW physical directory on WORK or IDS with adequate quota, then use the existing `src.project_runtime.packed_archive.restore(archive, destination, manifest)` helper from the main repository. It refuses to merge or overwrite an existing tree and verifies all persisted file hashes. The explicit archive and manifest paths are in the receipt. Do not restore loose files onto STORE.
