# Al 0.01 ps retirement with exact 0.1 ps preservation

Status: complete. Four verified 0.1 ps copies remain usable on WORK. Exactly 30 original payload files were removed: 96.448920 GiB logical bytes and 128.941055 GiB reported file allocation. Quota monitoring may lag; this does not establish that STORE is below its hard quota.

The user requested deletion of the Al 0.01 ps simulations, explicitly protecting
native 0.1 ps simulations. The user then chose to preserve the four existing
0.1 ps catalogue views before deletion. The scope is the 30 files in `plan.json`:
seven arrays in each of two completed trajectories and two archived prefixes,
plus the two archived incomplete-frame tails. Restarts, prepared liquids,
manifests, logs, monitoring snapshots and scientific results remain.

The four copies contain 3,811, 3,661, 2,359 and 2,445 frames (12,276 total).
They live under `${storage:simulations}/al001-preserved010-20261023` on WORK.
Their original native cadence remains 0.01 ps in scientific provenance; their
stored cadence is exactly 0.1 ps. Positions and velocities retain float16,
boxes retain float32, and atom IDs, types and timesteps retain their original
integer types. Every selected payload byte is hashed when read and compared
with the reopened output. No interpolation, requantization or new MD occurs.

`configs/data/trajectory_storage.json` maps each original part manifest checksum
to its checksummed preserved copy. `src/postprocessing/io.py` resolves every
frozen (part, raw row) read through this index: geometry, velocities, atom IDs
and input verification. Source payloads, the logical timeline and view frame
indices are never rewritten, so pinned payload digests still match; only the
physical part and row change. Reads of unretained raw rows fail. Every copy
includes its complete original source payload and original trajectory
manifest. Catalogue SQLite, event records, scientific fingerprint, ancestry and
original roles are not rewritten. New catalogue pins record the relocation
entries. Historical frozen recipes retain their bytes; requests for removed
fine-cadence observations are no longer available. Readers outside `io` that
open the original part paths directly fail on the deleted arrays rather than
reading other rows.

The verification receipts recorded the first index layout (schema 1, keyed by
source input identity, SHA-256 `6d6b6778…6fb27`), which applied the same
mapping by rewriting payloads at load time. Schema 2 is keyed by the original
part manifest checksum and points to the same four copies and manifest
checksums; the per-frame mapping was rechecked as identical for all frames.

Verification uses the actual catalogue and motion readers for all four views,
checks every retained timestamp, compares representative full-cell positions,
velocities and boxes with the original files, and checks unchanged view/task/
event identities. The copy receipts cover all values in every retained array.
Deletion is permitted only after successful copy and reader verification,
fresh checks of the exact file identities and active-use checks on the gateway
and the user's allocated node. No simulation or Slurm job is stopped.

The administrator's October 23 storage guidance applies: no `du`, `find`,
`ls -R` or equivalent recursive scans on STORE; use `myquota`. STORE has a 1 TB
hard quota and a failed disk. Copying is serial with a 20 MiB/s selected-data
read cap, using whole-frame reads. Active data belongs on WORK or SCRATCH.
Finished batches should be packed into one archive per set on STORE. This
specific user-authorized cleanup does not solve the wider loose-file/archive
problem. No broad registry refresh is run because it would scan STORE.
