import { readFileSync } from "node:fs";
import {
  clusterCapacityVerdict,
  computeBytesFor,
  MODELS,
  estimateClusterCapacity,
  getManifest,
  getVariant,
  hybridRequirements,
  kvBytesForContext,
  poolRam,
  plannerNodesSpec,
  plannerRefusalTelemetryComplete,
  resourceCardRamPools,
} from "../src/models";
import { PRODUCT_CONTEXT_CAP, modelCtxMax, runtimeResourceBudget } from "../src/settings";

interface OracleCase {
  model: string;
  quant: string;
  ctx: number;
  nodes: number;
  /** "cuda" | "metal". The measured workspace differs between them by up to
   *  22x, so a case is only meaningful with its backend attached. */
  backend: "cuda" | "metal";
  weights: number;
  engram_table_bytes: number;
  kv: number;
  overhead: number;
  need: number;
}

const oraclePath = process.argv[2];
if (!oraclePath) throw new Error("usage: resource_estimate_check <C-oracle.json>");
interface WddmCase {
  ram_total: number;
  budget: number;
}

const oracle = JSON.parse(readFileSync(oraclePath, "utf8")) as {
  cases: OracleCase[];
  wddm_cases: WddmCase[];
};
const models = new Map(MODELS.map((m) => [m.id, m]));
let failures = 0;

// Architecture floors validate backend dry-run totals; they are not a second
// allocation. Keep this synthetic control outside the curated catalogue so a
// draft model does not have to become product-visible merely to exercise the
// TypeScript refusal path.
{
  const baseline = getManifest("qwen3-8b");
  const belowFloor = {
    ...baseline,
    candidate_mask_workspace_floor_128k: 1000,
    compute_bytes_128k_cuda: [999, 999, 999],
    compute_bytes_128k_metal: [1000, 1000, 1000],
  };
  const aboveFloor = {
    ...belowFloor,
    compute_bytes_128k_cuda: [1001, 1001, 1001],
  };
  if (
    computeBytesFor(belowFloor, 131072, "cuda", "Q4_K_M") !== 0 ||
    computeBytesFor(belowFloor, 131072, "metal", "Q4_K_M") !== 1000 ||
    computeBytesFor(belowFloor, 131072, "unknown", "Q4_K_M") !== 0 ||
    computeBytesFor(aboveFloor, 131072, "cuda", "Q4_K_M") !== 1001
  ) {
    console.error(
      "RESOURCE_ESTIMATE_MISMATCH candidate-mask workspace floor was ignored or double-counted",
    );
    failures++;
  }

  /* Exercise the aggregate consumer too. A 0-byte sentinel is only safe if it
   * survives as an incomplete estimate and the final visual verdict cannot be
   * "fits", even with effectively unlimited reported VRAM. Restore the shared
   * manifest immediately so the 4,902 catalogue parity cases stay untouched. */
  const model = models.get("qwen3-8b");
  const ordinaryEstimate = model
    ? estimateClusterCapacity(model, { vram_usable: Number.MAX_SAFE_INTEGER },
                              131072, 1, "Q4_K_M", "cuda")
    : undefined;
  const hadFloor = Object.prototype.hasOwnProperty.call(
    baseline, "candidate_mask_workspace_floor_128k",
  );
  const savedFloor = baseline.candidate_mask_workspace_floor_128k;
  const savedCuda = baseline.compute_bytes_128k_cuda;
  let incompleteEstimate: ReturnType<typeof estimateClusterCapacity> | undefined;
  try {
    baseline.candidate_mask_workspace_floor_128k = 1000;
    baseline.compute_bytes_128k_cuda = [999, 999, 999];
    incompleteEstimate = model
      ? estimateClusterCapacity(model, { vram_usable: Number.MAX_SAFE_INTEGER },
                                131072, 1, "Q4_K_M", "cuda")
      : undefined;
  } finally {
    if (hadFloor) baseline.candidate_mask_workspace_floor_128k = savedFloor;
    else delete baseline.candidate_mask_workspace_floor_128k;
    baseline.compute_bytes_128k_cuda = savedCuda;
  }
  const incompleteVerdict = incompleteEstimate
    ? clusterCapacityVerdict(incompleteEstimate.needBytes, Number.MAX_SAFE_INTEGER,
                             0, false, true, true,
                             incompleteEstimate.workspaceComplete)
    : "fits";
  if (!ordinaryEstimate?.workspaceComplete || !incompleteEstimate ||
      incompleteEstimate.workspaceComplete ||
      incompleteVerdict !== "unknown") {
    console.error(
      "RESOURCE_ESTIMATE_MISMATCH sub-floor workspace became a finite aggregate fit",
    );
    failures++;
  }
}

// Host workspace needs physical RAM while expert spill also obeys the
// separately measured page-lock ceiling. Missing expert telemetry must not
// turn the native zero (= unconstrained) convention into optimistic admission.
if (plannerNodesSpec([{ vramFree: 16, ramFree: 64, ramExpertFree: 40 }], "cuda")
      !== "16:64:40:0:1:node0" ||
    plannerNodesSpec([{ vramFree: 16, ramFree: 64 }], "cuda")
      !== "16:64:1:0:1:node0" ||
    plannerNodesSpec([{ vramFree: 16, ramExpertFree: 40 }], "cuda")
      !== "16:0:40:0:1:node0") {
  console.error("RESOURCE_ESTIMATE_MISMATCH physical RAM and expert ceiling were conflated");
  failures++;
}

// MTP/Engram Host allocations are a coordinator-local physical-RAM gate. They
// must not borrow worker RAM or the coordinator's page-lock-only expert
// ceiling. The same combined reservation also reduces only the coordinator's
// expert contribution; workers retain their own owner-local budgets.
{
  const single = resourceCardRamPools([{
    ramFree: 64,
    ramExpertFree: 40,
    unifiedMemory: false,
  }], 0, 16);
  const cluster = resourceCardRamPools([
    { ramFree: 24, ramExpertFree: 20, unifiedMemory: false },
    { ramFree: 128, ramExpertFree: 96, unifiedMemory: false },
  ], 0, 16);
  const coordinatorShortWorkerRich = resourceCardRamPools([
    { ramFree: 8, ramExpertFree: 8, unifiedMemory: false },
    { ramFree: 512, ramExpertFree: 400, unifiedMemory: false },
  ], 0, 16);
  if (
    !single.coordinatorComplete || !single.expertComplete ||
    single.coordinatorRamBytes !== 64 || single.expertRamBytes !== 40 ||
    !cluster.coordinatorComplete || !cluster.expertComplete ||
    cluster.coordinatorRamBytes !== 24 || cluster.expertRamBytes !== 104 ||
    coordinatorShortWorkerRich.coordinatorRamBytes !== 8 ||
    coordinatorShortWorkerRich.expertRamBytes !== 400
  ) {
    console.error(
      "RESOURCE_ESTIMATE_MISMATCH coordinator Host RAM borrowed a worker or bypassed expert limits",
    );
    failures++;
  }

  const missingCoordinatorPhysical = resourceCardRamPools([
    { ramExpertFree: 20, unifiedMemory: false },
    { ramFree: 128, ramExpertFree: 96, unifiedMemory: false },
  ], 0, 16);
  const missingWorkerExpert = resourceCardRamPools([
    { ramFree: 64, ramExpertFree: 40, unifiedMemory: false },
    { ramFree: 128, unifiedMemory: false },
  ], 0, 16);
  if (
    missingCoordinatorPhysical.coordinatorComplete ||
    missingCoordinatorPhysical.expertComplete ||
    missingWorkerExpert.expertComplete ||
    plannerRefusalTelemetryComplete({
      requirementsComplete: true,
      ramNeedBytes: 112,
      budgetOwnerExpertRamNeedBytes: 96,
      budgetCoordinatorHostRamNeedBytes: 16,
    }, true, missingCoordinatorPhysical) ||
    plannerRefusalTelemetryComplete({
      requirementsComplete: true,
      ramNeedBytes: 112,
      budgetOwnerExpertRamNeedBytes: 96,
      budgetCoordinatorHostRamNeedBytes: 16,
    }, true, missingWorkerExpert) ||
    !plannerRefusalTelemetryComplete({
      requirementsComplete: true,
      ramNeedBytes: 56,
      budgetOwnerExpertRamNeedBytes: 40,
      budgetCoordinatorHostRamNeedBytes: 16,
    }, true, single) ||
    plannerRefusalTelemetryComplete({
      requirementsComplete: false,
      // Early native workspace refusals leave these zero-filled. They are not
      // a measured zero-byte hardware requirement.
      ramNeedBytes: 0,
      budgetOwnerExpertRamNeedBytes: 0,
      budgetCoordinatorHostRamNeedBytes: 0,
    }, true, single)
  ) {
    console.error(
      "RESOURCE_ESTIMATE_MISMATCH incomplete RAM/workspace telemetry became a hardware-short capacity",
    );
    failures++;
  }

  /* This is the crossing-context shape that made aggregate subtraction
   * invalid. The native worker now publishes the two component maxima
   * directly: max(owner)=96 and max(host)=64. max(total)-selectedHost would
   * incorrectly publish only 64 bytes of owner need. */
  const contextPlans = [
    { owner: 96, host: 16 },
    { owner: 64, host: 64 },
  ];
  const legacyTotal = Math.max(...contextPlans.map((p) => p.owner + p.host));
  const ownerEnvelope = Math.max(...contextPlans.map((p) => p.owner));
  const hostEnvelope = Math.max(...contextPlans.map((p) => p.host));
  if (legacyTotal - contextPlans[1].host === ownerEnvelope ||
      ownerEnvelope !== 96 || hostEnvelope !== 64) {
    console.error(
      "RESOURCE_ESTIMATE_MISMATCH crossing-context RAM components collapsed into one aggregate",
    );
    failures++;
  }
}

// Three product windows since 2026-09-02 (docs/ctx-tiers-2026-09.md), 128K the
// default. qwen3-8b is the between-tiers case: its ceiling is 163840, so asking
// for 256K clamps to the ceiling while asking for 128K does not.
if (
  PRODUCT_CONTEXT_CAP !== 1048576 ||
  modelCtxMax("qwen3.8-27b") !== 131072 ||
  modelCtxMax("qwen3.8-27b", 262144) !== 262144 ||
  modelCtxMax("qwen3.8-27b", 1048576) !== 1048576 ||
  modelCtxMax("deepseek-v4-flash") !== 131072 ||
  modelCtxMax("deepseek-v4-flash", 1048576) !== 1048576 ||
  modelCtxMax("qwen3-8b") !== 131072 ||
  modelCtxMax("qwen3-8b", 262144) !== 163840
) {
  console.error(
    "RESOURCE_ESTIMATE_MISMATCH exact 128K/256K/1M product contexts do not respect model ability",
  );
  failures++;
}

// The hardware strip and the runtime-capacity rows intentionally answer two
// different questions. These fixtures pin the second one to the exact cap
// semantics used by DGX/unified Linux, Apple Silicon and discrete Windows.
{
  const GiB = 1024 ** 3;
  const cases = [
    {
      label: "DGX unified balanced budget",
      resources: {
        os: "linux" as const,
        unified_memory: true,
        vram_usable: 115545133056,
        ram_usable: 115545133056,
        ram_expert_usable: 0,
      },
      caps: { maxVramMb: 91860, maxRamMb: 91860 },
      want: { vram_usable: 96322191360, ram_usable: 96322191360, ram_expert_usable: 0 },
    },
    {
      label: "Mac unified custom budget",
      resources: {
        os: "macos" as const,
        unified_memory: true,
        vram_usable: 40 * GiB,
        ram_usable: 40 * GiB,
        // A stale sidecar value still cannot create a second unified pool.
        ram_expert_usable: 20 * GiB,
      },
      caps: { maxVramMb: 32 * 1024, maxRamMb: 32 * 1024 },
      want: { vram_usable: 32 * GiB, ram_usable: 32 * GiB, ram_expert_usable: 0 },
    },
    {
      label: "Windows discrete GPU and expert-RAM budgets",
      resources: {
        os: "windows" as const,
        unified_memory: false,
        vram_usable: 24 * GiB,
        ram_usable: 60 * GiB,
        ram_expert_usable: 32 * GiB,
      },
      caps: { maxVramMb: 20 * 1024, maxRamMb: 28 * 1024 },
      want: { vram_usable: 20 * GiB, ram_usable: 28 * GiB, ram_expert_usable: 28 * GiB },
    },
  ];
  for (const c of cases) {
    const got = runtimeResourceBudget(c.resources, c.caps);
    if (
      got.vram_usable !== c.want.vram_usable ||
      got.ram_usable !== c.want.ram_usable ||
      got.ram_expert_usable !== c.want.ram_expert_usable
    ) {
      console.error(
        `RESOURCE_ESTIMATE_MISMATCH ${c.label}: ` +
        `want=${JSON.stringify(c.want)} client=${JSON.stringify(got)}`,
      );
      failures++;
    }
  }
}

function same(label: string, expected: number, actual: number, c: OracleCase): void {
  if (!Number.isSafeInteger(expected) || !Number.isSafeInteger(actual) || expected !== actual) {
    console.error(
      `RESOURCE_ESTIMATE_MISMATCH ${c.model}/${c.quant || "implicit"} ` +
      `ctx=${c.ctx} nodes=${c.nodes} backend=${c.backend} ${label}: ` +
      `C=${expected} client=${actual}`,
    );
    failures++;
  }
}

for (const c of oracle.cases) {
  const model = models.get(c.model);
  if (!model) {
    console.error(`RESOURCE_ESTIMATE_MISMATCH C registry model absent from client: ${c.model}`);
    failures++;
    continue;
  }
  const manifest = getManifest(c.model);
  const variant = getVariant(c.model, c.quant);
  const weights = variant
    ? variant.layer_weight_bytes + variant.shared_weight_bytes
    : manifest.layer_weight_bytes + manifest.shared_weight_bytes;
  const kv = kvBytesForContext(manifest, c.ctx, c.quant);
  const estimate = estimateClusterCapacity(
    model,
    { vram_usable: 0, ram_usable: 0, unified_memory: false },
    c.ctx,
    c.nodes,
    c.quant,
    c.backend,
  );
  same("weights", c.weights, weights, c);
  same("engram_table_bytes", c.engram_table_bytes,
       variant?.engram_table_bytes ?? 0, c);
  same("kv", c.kv, kv, c);
  same("overhead", c.overhead, estimate.needBytes - weights - kv, c);
  same("need", c.need, estimate.needBytes, c);
}

// Both backends must actually appear, or the loop above could be checking one
// of them twice and calling the matrix complete.
for (const want of ["cuda", "metal"]) {
  if (!oracle.cases.some((c) => c.backend === want)) {
    console.error(`RESOURCE_ESTIMATE_MISMATCH oracle has no ${want} cases`);
    failures++;
  }
}
// The native side owns the Windows formula and publishes the per-node result.
// The client must consume that field rather than raw free RAM, and must apply
// it independently to every member before summing the cluster.
if (!Array.isArray(oracle.wddm_cases) || oracle.wddm_cases.length < 14) {
  console.error("RESOURCE_ESTIMATE_MISMATCH native oracle lacks low-RAM or WDDM boundary cases");
  failures++;
} else {
  for (const c of oracle.wddm_cases) {
    const one = poolRam([{
      ramFree: c.ram_total,
      ramExpertFree: c.budget,
      unifiedMemory: false,
    }]);
    if (!one.complete || one.bytes !== c.budget) {
      console.error(
        `RESOURCE_ESTIMATE_MISMATCH WDDM per-node budget: total=${c.ram_total} ` +
        `native=${c.budget} client=${one.bytes} complete=${one.complete}`,
      );
      failures++;
    }
  }
  const a = oracle.wddm_cases.find((c) => c.ram_total === 48 * 1024 ** 3);
  const b = oracle.wddm_cases.find((c) => c.ram_total === 64 * 1024 ** 3);
  if (!a || !b) {
    console.error("RESOURCE_ESTIMATE_MISMATCH native oracle lacks 48/64-GiB WDDM cases");
    failures++;
  } else {
    const pair = poolRam([
      { ramFree: a.ram_total, ramExpertFree: a.budget, unifiedMemory: false },
      { ramFree: b.ram_total, ramExpertFree: b.budget, unifiedMemory: false },
    ]);
    if (!pair.complete || pair.bytes !== a.budget + b.budget) {
      console.error("RESOURCE_ESTIMATE_MISMATCH WDDM reserve was not applied per node");
      failures++;
    }
    const oldWindowsPeer = poolRam([{
      ramFree: a.ram_total,
      unifiedMemory: false,
    }]);
    if (oldWindowsPeer.complete || oldWindowsPeer.bytes !== 0) {
      console.error("RESOURCE_ESTIMATE_MISMATCH missing ramExpertFree was treated as usable RAM");
      failures++;
    }
  }
}
if (clusterCapacityVerdict(88.7, 31.3, 77.3, true) !== "hybrid-check") {
  console.error("RESOURCE_ESTIMATE_MISMATCH pooled MoE RAM was treated as a proved fit");
  failures++;
}
if (clusterCapacityVerdict(88.7, 31.3, 50, true) !== "short") {
  console.error("RESOURCE_ESTIMATE_MISMATCH definite MoE aggregate shortfall was hidden");
  failures++;
}
if (clusterCapacityVerdict(30, 31.3, 0, false) !== "fits") {
  console.error("RESOURCE_ESTIMATE_MISMATCH GPU-only fit became uncertain");
  failures++;
}
if (clusterCapacityVerdict(88.7, 31.3, 0, true, true, false) !== "unknown") {
  console.error("RESOURCE_ESTIMATE_MISMATCH missing expert-RAM report was treated as a shortfall");
  failures++;
}

// Hybrid is two independent requirements. This is the measured DSv4-shaped
// boundary from the Windows pair: 77.340027 GiB page-lockable versus
// 77.265625 GiB of expert weights (about 76 MiB spare). The old card added RAM
// to VRAM and compared that made-up pool with 88.7 GiB; the new calculation
// must retain the complete expert store as the RAM requirement and charge the
// model's own active expert count on the VRAM side.
{
  const GiB = 1024 ** 3;
  const fullGpu = Math.round(88.7 * GiB);
  const experts = Math.round(77.265625 * GiB);
  for (const active of [4, 6, 8, 10]) {
    const hybrid = hybridRequirements(fullGpu, {
      expertBytesTotal: experts,
      nExpert: 256,
      nExpertUsed: active,
      complete: true,
    });
    const transfer = Math.ceil((experts * active) / 256);
    if (
      !hybrid ||
      hybrid.ramNeedBytes !== experts ||
      hybrid.transferBytes !== transfer ||
      hybrid.poolExperts !== active ||
      hybrid.vramNeedBytes !== fullGpu - experts + transfer
    ) {
      console.error(
        `RESOURCE_ESTIMATE_MISMATCH top-${active} Hybrid VRAM/RAM requirements drifted`,
      );
      failures++;
    }
  }
  if (hybridRequirements(fullGpu, {
    expertBytesTotal: experts,
    nExpert: 256,
    nExpertUsed: 6,
    complete: false,
  }) !== null) {
    console.error("RESOURCE_ESTIMATE_MISMATCH incomplete GGUF expert layout was guessed");
    failures++;
  }
}
if (oracle.cases.length < 100) {
  console.error(`RESOURCE_ESTIMATE_MISMATCH oracle is unexpectedly small: ${oracle.cases.length}`);
  failures++;
}
if (failures) {
  console.error(`RESOURCE_ESTIMATE_CHECK_FAIL ${failures}`);
  process.exit(1);
}
console.log(`RESOURCE_ESTIMATE_CHECK_OK ${oracle.cases.length} exact cases`);
