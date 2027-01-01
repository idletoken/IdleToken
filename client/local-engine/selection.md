# Choosing a local inference service

The [Rust selector](../src-tauri/src/local_package/selection.rs) ranks
the same candidates for preview and startup. The
[deployment task](../src-tauri/src/local_package/deployment.rs) owns
the catalog, attempts, transfer budget, launch and health checks. A preview
cannot grant permission to fetch files or run code. Browsing, resource
sampling and catalog refreshes never run benchmarks or replace a live service.

## From preferences to an eligible plan

1. Keep the origin of each setting (`auto`, `explicit` or
   `legacy-preserved`). Empty automatic model and precision fields allow
   the selector to compare reviewed profiles. An explicit or preserved
   value requires an exact match. A successful automatic decision goes into
   local history. It leaves these preferences unchanged.
2. Use one immutable catalog, device snapshot and generation per batch.
   Filter profiles by target, host contract, model, precision, capabilities,
   context and hard resource constraints. Enumerate in catalog order. Plan
   each eligible model serially within that generation. A cancellation
   invalidates only that generation and waits for the planner to exit.
3. Use the precise token count in both planning and launch. A new
   configuration starts at 32K (32768). 400K means 409600 and 1M means
   1048576. A smaller advertised context or a lost feature rejects the plan.
   A nonzero hard memory limit requires a signed `enforcesLimits` declaration,
   matching `maxVramMb` and `maxRamMb` values in MiB, and
   `limitsEnforced: true` in the planner response. The original built-in
   adapters cannot guarantee hard process limits. The host reports
   `RESOURCE_LIMIT_UNSUPPORTED` for those combinations.
4. Use bytes from the selected target's usable memory pool. A CPU-only
   plan has null `gpuBytes`. A unified-memory plan reports the combined
   amount once in `gpuBytes` with null `ramBytes`. A discrete GPU plan
   accounts for both pools. On a unified host the stricter nonzero limit
   applies to the same physical memory even when the CPU is the compute
   target. The host supplies this limit to both fields during deployment
   and retains the original preferences. Catalog size hints can guide
   initial preparation. They cannot establish fit. Missing estimates stay unknown.
5. Separate CPU draft selection from feed-forward or expert computation.
   Keep direct table reads and nonresident experts distinct. Their sum is
   the model data read from SSD. The installer accounts separately for
   verified files, reusable parts, shared dependencies and peak space per
   volume. It never adds those read-only ranges as new installation space.
6. Inspect the proposed component and repeat the plan before transferring
   weights. Repeat the review with the verified full package before launch.
   Reject stale targets, changed builds, inconsistent layouts, unsupported
   settings and native refusals. Only the known built-in Strata partial fits
   may defer a final allocation check to their reviewed loader. They retain
   `unknown` status, require the exact context and forbid hard memory caps.

For example, a Metal Muse plan for `UD-IQ2_XXS` can return
`MUSE_BUILD_UNMEASURED`. The pinned loader recognizes this precision but
the upstream fit table has no estimate for it. Both memory values stay
unknown. `MUSE_COARSE_FIT` denotes a reference estimate for other builds.
Available disk space covers the required files and scratch space only.
A 32K plan still needs verified model and draft files, a fresh 32768-token
review and a native ready report with that exact window, matching draft
mode, one GPU, one slot and images disabled. The host must verify the
running instance and complete any required trial before publishing it.

The [placement policy](../src-tauri/src/local_package/selection/placement.rs)
first compares eligible packages of each model. A missing program or a
verified planner awaiting a small model header can receive provisional
priority. This lets a first run consider backends whose planner must be
installed. Preparation still requires an eligible fresh plan before weights
can be downloaded.

Without a complete performance comparison, the selector considers confidence,
prior success, placement, cold expert bytes, reviewed precision tiers within
a model, expert residency, installation state, headroom and incremental
download cost. Catalog order and package key break ties. It then compares
the leading models. A backend win within one model alone cannot establish
a measured cross-model win.

### Reusing local files

The host inventories the selected model directory on each attempt. In a
preview, `plan.installed` means that every required model file has a current
verification receipt. An executable or its dependencies may still be
missing. A zero remaining transfer can also mean that a complete partial
file awaits hashing or a local alias needs copying. Neither condition
establishes readiness.

Prefer an available model with a successful local history even if a new
placement or a missing program requires another review. If its files have
moved or the proposed allocation exceeds the live pool, the prior model
name alone cannot impose a fresh download. A manual model choice and an
existing application integration still constrain model identity.

Without a success record or a matched timing comparison, prefer reusable
weights over another transfer among equally credible plans. A promising
pending planner may be installed first. An untested coarse estimate
remains behind a complete native fit. The host checks available space on
each destination, including conversion scratch, before accepting either.
An earlier failed trial or a known conflict with the current memory
snapshot cannot hide another candidate's disk deficit. If every remaining
candidate lacks space, the preview shows the shortfall for the proposed
plan. Starting keeps the same space check before any transfer.

## What each limit controls

The [catalog](catalog.json) contains 55 profiles and 414 combinations of
profile and context. A listed context is a candidate for planning. The
selected build, device and free memory still have to support it.

| Reviewed path | Profiles | 400K candidates | Memory controls and boundaries |
| --- | ---: | ---: | --- |
| Basalt, all four models | 16 | 13 | Reserve flags leave headroom. The residency budget covers selected weights only. Neither control bounds total process allocation. |
| Strata Qwen4 | 14 | 12 | Expert and table budgets cover only part of the allocation. A simulated smaller GPU can itself reserve memory. |
| Strata Muse | 14 | 14 | The capacity simulation and fit table guide placement. The loader and runtime can allocate additional memory. |
| Strata Flash Next | 8 | 0 | Parking and lookup table choices use available memory. They do not impose a process limit. |
| Strata DeepSeek | 3 | 3 | The expert partition controls residency. It excludes other allocations such as the context and workspace. |
| Reviewed API 2 extension | Separate release | Per profile | Require signed support, matching plan and launch receipts, and sufficient live memory in each pool. |

The 55 bundled profiles refuse any positive hard RAM or VRAM ceiling
before component preparation. A smaller estimate does not prove a bound
across model loading, conversion, context allocation and generation.
Keep a required ceiling set. The service can start once the selector
finds an approved build that enforces it. To allow automatic planning
without a hard ceiling, explicitly clear that limit.
When an otherwise supported plan runs out of
memory, close other applications or choose a smaller precision, context or
model. The service never changes those choices to obtain a fit.

The per-reply token ceiling applies on **all local generation paths**,
independently of the memory controls. The desktop setting `maxTokens`
maps to `maxDecode` and the coordinator's `--max-decode`. Configuration
versions 1 and later preserve it. Only the original version 0 placeholder
uses the existing one-time migration to the desktop default of zero.
Zero keeps the context bound only. A positive ceiling applies to both
streaming and non-streaming calls before queueing or generation.

Pass each launch option once. The [argument parser](../../include/idletoken_local_arguments.h)
accepts unsigned decimal digits in the range 0 through 2147483647 for
`--max-decode`, `--max-vram-mb` and `--max-ram-mb`. Repeating a memory
limit in a device probe is also an error. Both the launcher and the probe
reject malformed input instead of silently removing a cap.

| Local request | Effective reply limit |
| --- | --- |
| No limit, `null`, `0` or `-1` | Use the service ceiling. |
| Positive integer `max_tokens` | Use the smaller positive limit from the request and the service. |
| OpenAI `max_completion_tokens` | Same as `max_tokens`. The adapter receives one canonical field. |
| Duplicate top-level limits, both names, unsupported aliases or malformed values | HTTP 400 before admission. Integer inputs must fit a signed 32-bit value. |

The rules cover OpenAI chat completions and Anthropic messages on both
the direct loopback endpoints and the application integration paths.
Nested tool schemas and metadata do not set a reply limit. The built-in
chat can request a lower value immediately. Changing the service ceiling
for all applications takes effect on the next launch and invalidates
the old binding.

## Performance records

The performance role supplies `evidence` and optional resource references.
The [bundled evidence](performance.json) uses the same shape. The
[matcher](../src-tauri/src/local_package/selection/evidence.rs) reads
`workload`, `records` and legacy `researchPairs`. Legacy pairs can guide
placement in their original scenarios. They cannot certify an upgrade.
All SHA-256 fields are 64 lowercase hexadecimal characters.

| Input | Required match |
| --- | --- |
| Workload | One scenario or `{ "mix": [{ "workload": scenario, "requests": count }] }`. Distinct scenarios share the same path and concurrency. Counts are positive safe integers. |
| Scenario | `path` is `desktop`, `local-api` or `engine`. Positive integers `concurrency`, `inputTokens`, `outputTokens` must fit the requested context and output limit. Include `corpusSha256` and `cache` set to `cold`, `warm` or `hit`. Optional `cachedTokens` must fit the input, positive only for a hit. Missing differs from zero. |
| Group | `source` is `production` or `research`. Include a bounded `comparisonId`, RFC 3339 `measuredAt` and the exact scenario as `workload`. |
| Package | `packageId` is the unique profile key, `quant` its exact precision, and `assets` the ordered list of `revision/sha256` strings for its files. An optional `modelId` must match. |
| Execution | Match `device`, `buildSha256`, `configurationSha256`, `ctx`, `maxVramMb` and `maxRamMb`. Optional `runtimeTarget` must match. Extensions and profiles with custom parameters or an adapter override require the current inventory fingerprint and `runtimeSha256`. A target-specific plan requires the exact `targetId`. |
| Request capabilities | Optional `requiredFeatures` on each record is an array of at most 64 distinct feature identifiers. Text is implicit. Omitted, empty and `["text"]` describe plain text only. In every scenario, both sides must cover exactly the active extra requirements, including observed use of tools or images. The full list of capabilities supported by a program is a separate field. |
| Placement | Match `placementSha256` whenever present on either side. Require it for CPU work, host tables, mixed placement, disk access and partial fits. A partial fit also requires an exact reviewed reference and complete pool estimates within current budgets. |
| Quality | For cross-model comparisons every record includes `quality` with the same `taskSetSha256` and four passing booleans `completion`, `tools`, `format` and `longInput`. An explicit failed quality assessment invalidates a same-model comparison too. |
| Measurements | `samples` at least 5, `failures` zero, `stable` true, `0 < ttftP50Ms <= e2eP50Ms <= e2eP95Ms`, `uncertaintyMs >= 0`. |

A complete group contributes exactly one matching record for every
candidate and scenario. Never combine sources, paths or comparison IDs.
Prefer complete production groups. For groups of the same source, compare
their earliest timestamps and prefer the most recent one. Weight each
scenario's median full-request latency by its
share of requests. Sample counts do not affect the frequencies. The full
request already includes time to the first token. Use tail latency and then
first-token latency to break ties among overlapping uncertainty intervals.
Throughput across different tokenizers cannot establish task quality.

### Reading a local decision

Each deployment attempt records two separate lists. A package in
`rejected` failed an admission check such as target support, exact user
requirements, authorization, current resources or prior trial status.
`excludedEvidence` explains discarded timing comparisons. Each entry
identifies a package and a fixed code. It never removes the package from
the eligible set. A complete independent comparison can still win.

| Code | Evidence excluded |
| --- | --- |
| `EVIDENCE_FEATURE_MISMATCH` | The request requires different features. |
| `EVIDENCE_QUALITY_MISSING` | A cross-model record lacks the required task assessment. |
| `EVIDENCE_QUALITY_FAILED` | An assessment is malformed or did not pass all checks. |
| `EVIDENCE_QUALITY_MISMATCH` | The compared arms use different task sets. |
| `EVIDENCE_INCOMPLETE` | A matching group lacks a scenario, contains duplicate records or has insufficient samples or timing data. |
| `EVIDENCE_UNSTABLE` | A record reports failures, unstable behavior or inconsistent timings. |

The host keeps the reviewed program, runtime, weights, configuration,
placement and device digests when available. It drops free-form adapter
messages and comparison identifiers. Diagnostics do not confer trust,
restore prior eligibility or authorize execution.

### Reproducing identities

For a target-specific or pending build use the stable
`inventory.fingerprint` as `device`. A performance upgrade requires both
this fingerprint and `runtimeSha256` on every comparison arm. For an
initial recommendation, earlier built-in GPU records can still use the
compact JSON string of this ordered array of probe fields.

```text
[os,gpu_name,cc_major,cc_minor,driver_version,unified_memory,vram_total,
 ram_total,cpu_count,memory_bus_bits,memory_clock_max_mhz]
```

For a signed release, compute `runtimeSha256` as SHA-256 of the compact UTF-8
JSON array `["build-v1",target,manifest,ids,adapter]`.

* `target` is the actual runtime target. `manifest` is the release's
  signed manifest digest for this exact profile key.
* `ids` is the lexically sorted, deduplicated set from
  `Index::stable_identities`. It includes the program pack, any referenced
  shared pack, their individual files and the view digest. For that view,
  hash the ASCII shared pack digest if present, followed by the ASCII
  program pack digest without a separator.
* `adapter` is JSON null for an extension whose files are in the pack.
  For a built-in adapter, iterate the sorted Python names in
  `bootstrap.list`. Feed each filename's bytes followed by the raw 32-byte
  SHA-256 of its file into one SHA-256 hash and use the resulting hex string.

The authorization check includes the signed index and all referenced
components, manifests and weights. The history key omits the global index
sequence and unrelated programs. Adding a build for another device cannot
erase an existing success or failure. The key also binds the device, actual
program and dependencies, profile, assets, requested limits and features,
target, configuration and placement. Two builds can share one set of
verified weights and still have separate histories. Do not include tokens,
paths, prompts, hostnames or live free memory in a performance record.

## Launch review for built-in adapters

For a desktop launch, the host binds the last verified full-weight plan
to the current device. The adapter calculates a launch recipe during
preflight and again before loading. It includes the program and dependency
identities, public adapter code, model and parameters, device capacities,
window, effective decode options, CPU role and placement decisions.
It excludes current free bytes, paths and conversion cache hits.

An elastic cache can produce slightly different byte estimates with identical
settings. An unmeasured Strata plan binds the selected layout, slot count,
residency transitions and actual options. Basalt native plans, measured
comparisons and performance upgrades also bind the exact configuration
and byte allocation. A separate placement receipt is mandatory for a mixed
measured plan, including host allocations with no lookup table breakdown.
A launch recipe cannot serve as performance evidence.

The adapter consumes the reviewed plan once. The coordinator checks the
device fingerprint and the child's launch digest, PID and capabilities
before opening the API. A changed plan can produce `REVIEW_CHANGED` only
through a dedicated process exit for the current supervised instance.
No log text can trigger a retry. Signed extension protocols and unmanaged
v1 launches keep their original contracts.

Run `python3 -IB client/tests/test_local_review.py <coordinator>` to
check the wire format, change detection, and loopback receipts with
synthetic data. The loopback portion needs an eligible v1 device for its
probe. It does not load model weights or measure GPU performance.

## Service continuity and upgrades

Reuse the healthy local choice when the service contract and evidence are
unchanged. An elastic cache can change the layout even on an ordinary
restart. In that case prefer the same installed build for a fresh review
(`history:build`) when the catalog is current and the earlier success
is still eligible. This weaker preference binds the device, target,
approved build and dependencies, model and parameters, input constraints,
features, port and whether the service requires authentication. It carries
no token, credential digest, timing result or authorization. A different
layout still requires its own first-use checks and fresh timing evidence.
Older records without this preference can still retain the same model.

When a local application first uses a tool or image, the journal records
the new requirement separately from the original launch constraints. An
automatic restart may retain the same reviewed build if it still supports
every required feature and the original contract matches. This change
requires a new binding and trial. A performance record for plain text
cannot justify a tool or image workload upgrade. An explicit feature
change begins a new comparison.

A proposed performance upgrade needs known component cost,
zero new weight bytes and a lower end-to-end latency interval that clears
the incumbent's uncertainty. Compare builds sharing weights first.
An approved runtime can also list the exact previous program digest in
`fixedBuilds` for a reviewed same-weight, same-precision repair. Both
types of replacement keep the zero-weight-transfer rule during rechecks.
If the local model files change, defer the upgrade and re-evaluate the
available recovery options under a fresh attempt.

An initially missing build can earn `review:component` from a complete
comparison bound to its signed runtime, live device and program. This permits
component inspection only. A measured win must survive review against the
actual configuration and placement. Preserve a viable incumbent for fallback.
Choosing a different model explicitly starts a fresh comparison that keeps
the requested precision, context, required features, limits and API settings.
Changed evidence alone never clears a recorded failure. Revocation and the
current authorization checks take precedence over history.

## Offline checks

From the repository root with the local build prerequisites cached, run

```sh
cargo test --offline --locked --manifest-path client/src-tauri/Cargo.toml \
  local_package::selection::tests -- --test-threads=1
python3 -IB client/tests/reply-limits.py /path/to/idletoken-coord
python3 -IB client/tests/backend-v2-host.py /path/to/idletoken-coord \
  --fault none --fault over-cap --fault wrong-limit
```

The Python checks use a disposable synthetic CPU adapter and loopback
ports. They verify launch argument order, duplicate and malformed limits,
the envelope received by the adapter, refusal before generation and
readiness checks. They do not measure model quality or
memory use on a physical GPU.

The test-only `replay_recorded_native_plans` case accepts
`IDLETOKEN_SELECTION_REPLAY` pointing to a local JSON array up to 16 MiB.
Each entry contains a sanitized `device` snapshot, `modelId`, `ctx`,
planner `rows` and optional `quant` and `evidence`. For checkouts containing
the historical summaries and comparison utility, run

```sh
node scripts/selection-replay.mjs --historical --compare --batches
```

This compares selected keys and confidence states against the original
single-model replay. With `--batches` it also combines the four model plans
from each matching device snapshot, build phase and context, then checks
that reversing their input order preserves every rank and binding.
It does not launch a model, fetch components or certify
hardware performance. Keep real-device, installation and release testing
separate.
