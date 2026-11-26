# Lossless repacking — 23 October 2026

This operation packs two lower-priority Al million-atom sets, six native 0.30-ps
shooting campaigns (680 catalogue sources), and four historical repository sets.
The user subsequently requested moving small-file-heavy STORE folders to IDS.
The four historical repository sets are therefore relocated as directly readable
trees to `/home/ids/vmorozov/store-relocated-20261023/projects/`, retaining verified
archive backups on WORK. They are not queued for publication back to STORE.
The native 0.10-ps campaigns and the four separately preserved 0.10-ps views are
outside the plan. Scientific states, including failed/partially complete runs,
cadences, source identities, label databases and frozen recipes remain unchanged.

See [current receipts](status.json). Only `archived` means that STORE publication,
archive read-back verification and removal of the corresponding loose originals
have all completed. `verified_staged_copy` still has its original loose data.
`fast_tier_recovery_pending_store_publication` has two verified fast-tier copies
and awaits archive capacity. Do not mistake planned archive names for existing files.
`relocated_to_ids` means the complete IDS tree was verified and its STORE originals
were removed. Live dataset locations and machine aliases point to the `retained`
storage root on IDS. Compatibility symlinks at old STORE paths are added when the
quota permits; the maintained path resolver does not depend on those symlinks.

## Locations and safeguards

- Plan, manifests, receipts and logs:
  `/work/PERSO/vmorozov/storage-repack-20261023/`
- Completed STORE archive destination:
  `/store/PERSO/vmorozov/archives/20261023/`
- Temporary restored verification trees:
  `/scratch/PERSO/vmorozov/storage-repack-20261023/`
- Permanent directly readable historical trees selected for IDS relocation:
  `/home/ids/vmorozov/store-relocated-20261023/projects/`

SCRATCH has a 30-day purge policy. No data is left solely there: each verified
tree has a checksummed archive on WORK. Keep the WORK archives until STORE
publication is verified; this pass also retains them as a second archive copy.

The first set uses `.tar.gz`; subsequent sets use `.tar.zst` with one compression
worker. Packing traverses each explicitly selected source once, reads regular
files without following symlinks, and hashes bytes as they enter the archive.
The complete manifest is embedded as `ARCHIVE-MANIFEST.json`; tree members live
under `payload/`. Symlink text, file modes and nanosecond mtimes are recorded.
Hard-linked files are stored as independent byte-identical files; original link
counts are recorded. No precision conversion, frame thinning or regeneration occurs.

The archive is fully restored on SCRATCH, and every restored regular file is read
back and checked against its SHA-256. Source metadata must still match before
retirement. Only manifest-listed files are unlinked, and directories are removed
only when empty. New or changed content stops retirement. There is no recursive
`du`, `find`, `ls -R`, discovery scan or recursive blanket deletion on STORE.

Publication is sequential, capped at 32 MiB/s, and checked by reading back the
archive SHA-256. A failed partial upload is removed while both verified staging
copies remain. Source trees already on WORK are retained until STORE publication
succeeds. Existing STORE trees can be retired after both fast-tier copies are
verified, because the hard quota initially prevented even tiny STORE writes.

The supervisor audits user process references on gpu-gw and any reviewed active
node61 allocation before retirement, and checks the Slurm queue. With no active
allocation, cluster policy denies node61 access; this is recorded rather than
requiring a new allocation solely for storage maintenance. System login processes have protected `/proc` entries;
these exceptions are recorded. A new job or possible dataset reader stops the
queue for dependency review. It never stops another chat's jobs.

## Restore a set

Run from the maintained repository in conda `pointnet-torch214`:

```bash
python -m src.project_runtime.packed_archive restore \
  /store/PERSO/vmorozov/archives/20261023/SET.tar.zst \
  /work/PERSO/vmorozov/restored-archives/SET \
  /work/PERSO/vmorozov/storage-repack-20261023/manifests/SET.json
```

Substitute the exact archive and manifest from the receipt, using `.tar.gz` for
the velocity replay. The destination must not exist. For a campaign originally
on WORK, restoring to its original `/work/PERSO/vmorozov/simulations/SET` path
reactivates its existing catalogue references. Restore million-atom data and
historical snapshots to WORK, then update the relevant live dataset location or
machine alias; do not resume training directly from STORE. Frozen scientific
recipes remain historical records and should not be edited.

If STORE publication is pending, use the receipt's `target.stage` archive instead.
The same verified restore command works. For independent recovery, standard
GNU tar can read either archive format; obtain the embedded manifest first and
restore into a fresh fast-tier directory, taking care with preserved external
symlinks. The maintained restore command avoids following links while writing
and checks every file before reporting success.

Historical links into the four old snapshot trees require restoration of the
corresponding set. External symlink targets are references and are not included
as duplicate backups. The September 13 snapshot retains its originally documented
non-atomic creation history; repacking does not change that scientific provenance.

## Monitoring and interruption

Read `status.json`, `current.json`, and the per-set phase logs in the WORK root.
Use `myquota` for storage usage. Do not refresh the old recursive dataset-size
inventory while the array is degraded. A stopped supervisor does not invalidate
completed receipts. Review its failure, the source state and active jobs before
resuming; never manually discard an archive or recovery tree to get past a check.


### Completed IDS relocation and autonomous queue

All four selected historical folders are now directly readable below
`/home/ids/vmorozov/store-relocated-20261023/projects/`. The 28,929 regular files
(14,578,620,699 bytes) were verified before their STORE originals were removed.
All 612 symlinks retain their original targets. Live catalogue entries and machine
aliases resolve to IDS. The previously deleted `portability-smoke-forecast`
fixture remains deliberately absent; it was not recreated by this move.

The remaining serial queue is supervised on gpu-gw and survives a local PC
disconnect. Its live status is
`/work/PERSO/vmorozov/storage-repack-20261023/supervisor/outputs/repacking-status.json`;
its log is the adjacent supervisor directory's `supervisor.log`. Receipts remain
under the original WORK root. Local exported reports are timestamped snapshots.
The queue stops on a new unreviewed job, changed source, checksum mismatch or
insufficient staging capacity. STORE quota shortages keep verified archives on
WORK; pending raw WORK campaigns keep their original files.
