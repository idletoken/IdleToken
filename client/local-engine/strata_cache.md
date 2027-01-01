# Strata conversion storage

Qwen4 and Flash Next store derived weights and conversion scratch space on
the model volume. The storage scanner can count a marked `M.it-cache`
beside a main file `M`. The shared marker `IdleToken-Qwen4-v1` identifies
the directory format only. It never authorizes reuse or recursive deletion.
Existing v1 outputs are never loaded or automatically removed by the adapter.

On a miss reserve the catalog's `prepare` MiB on the model volume, including
scratch. No separate conversion reservation on the system temporary volume
is needed. A metadata hit from `prepared_hit(opts, profile, paths)` may waive
this estimate. It requires ordered absolute source paths and the same
manager-provided private `opts.cache` at preflight and launch. Reuse still
requires a full SHA-256 scan of the derived tree at launch. If it fails,
the adapter checks disk again before rebuilding. Rust must verify the
original assets against the pinned catalog before calling the launcher.

## Independent builds

Only a completed per-user receipt under `opts.cache/strata` authorizes reuse.
It binds the inventory to the ordered source paths, catalog SHA-256 hashes,
filesystem identities, profile, adapter recipe, backend, target, compute
capability and memory architecture. It also binds the converter source,
interpreter, wheels, selected program and its own shared library package.
An unrelated program update leaves this identity unchanged. Context and
runtime tuning are applied anew at launch.

Each identity has a separate schema 3 receipt named `<cache>-<identity>`.
The first digest is SHA-256 of the normalized absolute cache directory
encoded as UTF-8. Windows drops the extended path prefix for this digest.
The second digest identifies the conversion. A generation name starts with
`v3-`, the first 12 hex digits of the identity and 12 random hex digits.
The converter creates its directory exclusively and keeps the absolute path
stable because the derived files can embed paths.

When build B first uses the same weights as A, it has its own receipt and
must fit in the remaining space on the model volume. Insufficient space,
interruption or a failed trial leaves A's completed conversion available
for a verified rollback. The converter takes the per-model lock and the
legacy lock, in that order, and holds both through serving. It atomically
publishes a pending receipt before conversion and a completed receipt after
rechecking the source identities and hashing all outputs. The next attempt
for this exact identity can reclaim an interrupted tree only when it has
the corresponding pending receipt and matching in-progress marker. A bad
completed tree is quarantined before conversion. Unsafe links and mismatched
receipts halt processing.

## Migration and cleanup

An existing v2 receipt uses SHA-256 of the original JSON-encoded, normalized
path. The adapter can read this receipt and reuse its generation when the
entire original identity, including its full lockfile, still matches. It
checks the output digest at launch and leaves the old receipt and generation
untouched. A changed legacy lock may therefore need one new conversion even
if the selected program is unchanged. Keep the original inputs and allow
room for both generations.

Stop the service before deleting a model in the desktop weights manager.
Cleanup requires the private receipts and exclusive locks. It removes
only the corresponding managed generations. Missing receipts, orphaned generations,
unrelated files and shared dependencies can leave disk usage behind.
A forced kill can also leave the outer server temporary directory managed
by `serve_local.py` separately from conversion scratch.

Use a local model directory protected against concurrent writes by other
principals. Link checks and receipts cannot prevent a process with the
user's own permissions from replacing files after validation. The adapter
does not execute code from model or conversion directories.

Run the small offline checks with Python 3.11 or newer from the source root.

```sh
python3 -IB -X utf8 scripts/strata_cache_test.py
python3 -IB -X utf8 scripts/strata_cache_generations_test.py
```

The tests use synthetic files. They exercise receipt migration, free-space
limits, lock ownership, interrupted conversions, source changes and rollback.
They do not run an inference engine or load real weights.
