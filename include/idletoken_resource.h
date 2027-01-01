/* IdleToken Cluster — resource probe.
 *
 * Reports usable VRAM and RAM, per docs/architecture.md §5.1. The numbers map
 * 1:1 to the RESOURCE_REPORT wire message (docs/wire-protocol.md).
 *
 * VRAM is MEASURED, not budgeted: total minus what other processes already
 * hold, with no discount on top (see the retirement note below). Inference
 * overhead is charged once, by the scheduler, on the need side. RAM still keeps
 * a safety floor — it backs the OS itself, which VRAM does not.
 *
 * GPU via NVML (Linux: libnvidia-ml.so.1 loaded from the driver at runtime;
 * Windows: nvml.dll loaded the same way). RAM via /proc/meminfo (Linux) or
 * GlobalMemoryStatusEx (Windows). */

#ifndef IDLETOKEN_RESOURCE_H
#define IDLETOKEN_RESOURCE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* RETIRED 2026-09-01 — deliberately left as a comment, not deleted, because
 * the reason they existed is the reason they must not come back.
 *
 * The CUDA probe used to subtract IDLETOKEN_VRAM_SAFETY_BYTES (1.0 GiB, "CUDA
 * context") + IDLETOKEN_VRAM_WORKSPACE_BYTES (1.5 GiB, "inference workspace")
 * from vram_usable. Both are ALSO charged by the scheduler on the need side —
 * plan.c budgets 768 MiB fixed (documented there as "CUDA context + small-model
 * buffers", measured at ~550 MiB) + weights/64 (the width-scaled compute
 * buffers) per node. So a discrete card paid for its CUDA context twice and an
 * otherwise idle 16 GiB card advertised ~13.2 GiB usable, a number that looks
 * like a lie next to any GPU monitor.
 *
 * This is the exact bug fixed on the Metal side on 2026-08-15
 * (results/resource-calibration-20260815.md: a ~2.3 GiB double reservation on a
 * 16 GiB Mac). That report left the CUDA constants alone for one stated reason:
 * "the frozen ds4 line still budgets against them". ds4 stopped being compiled
 * into any binary on 2026-08-16, so the reason expired with it.
 *
 * The rule now: vram_usable is MEASURED (total - what other processes hold) and
 * every inference cost is charged exactly once, on the need side. If a real
 * shortfall shows up, raise the plan.c overhead term — do not reintroduce a
 * discount here, or the two will silently disagree about what "fits" means. */
/* Metal working-set reserve, CALIBRATED 2026-08-15 (M4 16 GiB; the llamacpp
 * engine's whole non-weight footprint measured ~133 MiB, and the scheduler
 * charges width-scaled engine buffers separately — plan.c). The old value
 * reused the 1.5 GiB CUDA workspace guess, which double-reserved ~2.3 GiB on
 * a 16 GiB Mac and pushed fitting models into refusals.
 * results/resource-calibration-20260815.md. */
#define IDLETOKEN_METAL_WORKSPACE_BYTES (512ull * 1024ull * 1024ull)          /* 0.5 GB */
#define IDLETOKEN_RAM_SAFETY_BYTES      (4ull * 1024ull * 1024ull * 1024ull)  /* 4.0 GB */

/* Windows WDDM limits each process's NON-LOCAL video-memory budget. For the
 * CUDA host buffers used by MoE Hybrid, cudaHostAlloc stops succeeding near
 * this line even when ordinary system RAM is still free. Microsoft's graphics-
 * memory formula ("Total system memory available for graphics") is:
 *
 *   shared = min(RAM * 80%, max(RAM - 16 GiB, RAM * 50%))
 *
 * In piecewise form: <=32 GiB uses half of RAM, 32..80 GiB reserves a fixed
 * 16 GiB, and >80 GiB uses 80%. The additional 0.75 GiB below is NOT part of
 * Microsoft's formula. It is IdleToken's measured gap/headroom between that
 * graphics-memory ceiling and the largest reliable cudaHostAlloc working set,
 * confirmed against QueryVideoMemoryInfo and cudaHostAlloc on both Windows
 * test nodes (2026-09-07):
 *
 *   budget = shared - 0.75 GiB
 *
 * Keep this helper platform-independent so the native/client parity gate can
 * exercise the exact byte arithmetic on macOS/Linux. A live engine probe is
 * still preferred because a driver may lower the OS budget; this is the cheap
 * pre-flight estimate and the fail-safe fallback when that probe cannot run. */
#define IDLETOKEN_WDDM_FIXED_RESERVE_BYTES (16ull * 1024ull * 1024ull * 1024ull)
#define IDLETOKEN_WDDM_BUDGET_MARGIN_BYTES ( 3ull * 1024ull * 1024ull * 1024ull / 4ull)

static inline uint64_t idletoken_windows_pinnable_budget(uint64_t ram_total) {
    /* floor(4 * RAM / 5), written without a potentially overflowing multiply. */
    const uint64_t eighty_pct = (ram_total / 5ull) * 4ull +
                                 ((ram_total % 5ull) * 4ull) / 5ull;
    const uint64_t half = ram_total / 2ull;
    const uint64_t minus_fixed = ram_total > IDLETOKEN_WDDM_FIXED_RESERVE_BYTES
        ? ram_total - IDLETOKEN_WDDM_FIXED_RESERVE_BYTES : 0;
    const uint64_t lower_bound = minus_fixed > half ? minus_fixed : half;
    const uint64_t shared = eighty_pct < lower_bound ? eighty_pct : lower_bound;
    return shared > IDLETOKEN_WDDM_BUDGET_MARGIN_BYTES
        ? shared - IDLETOKEN_WDDM_BUDGET_MARGIN_BYTES : 0;
}

/* Host RAM that can be advertised as the fast, RAM-resident expert tier in a
 * pre-launch UI. The normal ram_usable subtraction and the WDDM ceiling are
 * independent gates, so Windows takes their minimum. Unified-memory machines
 * have no second pool and contribute zero here. */
static inline uint64_t idletoken_ram_expert_usable(uint64_t ram_total,
                                                   uint64_t ram_usable,
                                                   uint64_t ram_pinnable,
                                                   bool is_windows,
                                                   bool unified_memory) {
    if (unified_memory) return 0;
    if (!is_windows) return ram_usable;
    /* A cached engine probe is the measured lower bound and therefore wins.
     * The closed form is only the pre-measurement fallback. */
    const uint64_t pinnable = ram_pinnable > 0
        ? ram_pinnable : idletoken_windows_pinnable_budget(ram_total);
    return pinnable < ram_usable ? pinnable : ram_usable;
}

/* Headroom the machine keeps for itself, as an ABSOLUTE amount — applied on
 * top of the "total − used_other − safety" subtraction, and only ever as a
 * backstop.
 *
 * HISTORY, because the shape of this rule changed for a reason (2026-08-16).
 * It used to be a proportional ceiling (70% of RAM), introduced after two
 * hangs on win-a: available memory sat at 128–730 MiB for a whole run while
 * the subtraction believed ~10 GiB would be left over. That was measured
 * against **ds4**, which ALLOCATED the weights — unreclaimable memory, so
 * planning to the last byte really did starve the machine.
 *
 * llama.cpp mmaps the weights instead: they are page cache, and the kernel
 * evicts them under pressure. Measured 2026-08-16 on a unified-memory Linux
 * node (119.6 GiB RAM, GLM-5.2 IQ2_XXS = 222 GiB — nearly 2x physical): the
 * model loaded, served,
 * and generated at 0.91 tok/s, RSS plateaued at physical RAM, and
 * **MemAvailable never fell below 113 GiB** across 245 samples. The failure
 * the proportional ceiling defends against does not occur on this engine.
 * (docs/resource-budget-rethink-2026-08.md §5.)
 *
 * Two problems with the old shape, both real:
 *   - it BOUND on 2 of 3 testbed machines, i.e. one hardcoded percentage —
 *     not the careful subtraction under it — decided the whole product's
 *     memory budget;
 *   - the risk it guards (the OS being starved) needs a roughly FIXED reserve,
 *     while a proportion wastes 36 GiB on a 119 GiB box and leaves a 16 GiB
 *     laptop only 4.8.
 *
 * So: leave a mostly-fixed amount and let the subtraction (which measures what
 * is actually in use) govern normally.
 *
 * `total/8` clamped to [4, 12] GiB rather than a flat number, because both
 * extremes are wrong at one end: a flat 8 GiB takes HALF of a 16 GiB laptop,
 * while a flat 4 GiB is thin on a 119 GiB box hosting a 200 GiB working set.
 * The clamp keeps it within a range a human can sanity-check:
 *     16 GiB → 4    64 GiB → 8    119 GiB → 12
 * Override with IDLETOKEN_OS_HEADROOM_GIB for measurement; values outside
 * 1..64 are ignored, so a typo cannot disable the backstop. */
#define IDLETOKEN_OS_HEADROOM_MIN_BYTES (4ull * 1024ull * 1024ull * 1024ull)
#define IDLETOKEN_OS_HEADROOM_MAX_BYTES (12ull * 1024ull * 1024ull * 1024ull)

/* CUDA 13 builds start at Turing. Older discrete x64 devices use separately
 * packaged CUDA 12.9 components, selected by exact SM, not by marketing name.
 * Keep their published driver floor independent of the probe build host. */
#ifdef _WIN32
  #define IDLETOKEN_CUDA12_DRIVER_MAJOR 576
  #define IDLETOKEN_CUDA12_DRIVER_MINOR 2
#else
  #define IDLETOKEN_CUDA12_DRIVER_MAJOR 575
  #define IDLETOKEN_CUDA12_DRIVER_MINOR 51
#endif
#define IDLETOKEN_MIN_CC_MAJOR   7
#define IDLETOKEN_MIN_CC_MINOR   5

/* CUDART_VERSION comes from the CUDA headers; include them when this machine
 * has them. Guarded by __has_include because the macOS build has no CUDA at
 * all, and the header is not on the include path of every target. */
#if defined(__has_include)
#  if __has_include(<cuda_runtime_api.h>)
#    include <cuda_runtime_api.h>
#  endif
#endif

#if defined(CUDART_VERSION) && CUDART_VERSION < 12000
  /* Fail loudly rather than hand back a 12.x floor that is simply wrong for an
   * older toolkit (it would refuse machines that work). No silent fallback. */
  #error "IdleToken needs CUDA 12 or newer; this build sees an older CUDART_VERSION"
#endif

#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
  /* CUDA 13.x. Linux figure verified on a DGX Spark (driver 580.126.09). */
  #ifdef _WIN32
    #define IDLETOKEN_MIN_DRIVER_MAJOR 580
    #define IDLETOKEN_MIN_DRIVER_MINOR 88
  #else
    #define IDLETOKEN_MIN_DRIVER_MAJOR 580
    #define IDLETOKEN_MIN_DRIVER_MINOR 65
  #endif
#else
  /* CUDA 12.x, and the fallback when no CUDA header is visible (macOS, or a
   * target built without the CUDA include path). Falling back to the LOWER
   * floor is the deliberate direction: the higher floor's only justification
   * is a CUDA 13 build, and a translation unit that cannot see the CUDA
   * headers is not one. The Windows figure is the one verified in practice --
   * a 555.85 laptop runs the 12.8 build. */
  #ifdef _WIN32
    #define IDLETOKEN_MIN_DRIVER_MAJOR 527
    #define IDLETOKEN_MIN_DRIVER_MINOR 41
  #else
    #define IDLETOKEN_MIN_DRIVER_MAJOR 525
    #define IDLETOKEN_MIN_DRIVER_MINOR 60
  #endif
#endif
/* The product floor is 8 GB of reported device capacity. A nominal
 * 8 GiB board may expose slightly less than 8192 MiB after reservations.
 * Never round up the actual bytes passed to an engine. */
#define IDLETOKEN_MIN_VRAM_BYTES 8000000000ULL

/* Apple Silicon floor. Metal has its own working-set check.
 * The number it is applied to is Metal's recommendedMaxWorkingSetSize, which
 * on the machines measured so far sits near 74% of physical RAM — so this
 * admits an 8 GB Mac and refuses anything smaller. Same reasoning as the CUDA
 * floor: enough for the runtime's own state plus at least one model layer. */
#define IDLETOKEN_MIN_APPLE_WORKING_SET_BYTES (4ull * 1024ull * 1024ull * 1024ull)

/* Which GPU stack this node runs. Decides which hardware floor applies:
 * compute capability and driver version are CUDA-only concepts and are left
 * zero on Apple Silicon, so idletoken_hw_check must dispatch on this BEFORE
 * it reads them.
 *
 * Deliberately NOT on the wire. RESOURCE_REPORT (docs/wire-protocol.md) is
 * unchanged: the hardware floor is checked locally by the worker before it
 * even sends HELLO, so the coordinator never needs the vendor to decide
 * whether a node may join. What the coordinator DOES need — `unified_memory`
 * and the byte counts — it already gets. This becomes a wire field the day a
 * heterogeneous cluster has to plan around per-vendor throughput rather than
 * per-node bytes. */
typedef enum {
    IDLETOKEN_GPU_VENDOR_UNKNOWN = 0,
    IDLETOKEN_GPU_VENDOR_NVIDIA  = 1,
    IDLETOKEN_GPU_VENDOR_APPLE   = 2,   /* Apple Silicon, Metal, unified memory */
} idletoken_gpu_vendor;

typedef struct {
    /* GPU */
    char     gpu_name[64];
    idletoken_gpu_vendor gpu_vendor;
    uint8_t  cc_major;          /* CUDA only; 0 on Metal */
    uint8_t  cc_minor;          /* CUDA only; 0 on Metal */
    char     driver_version[32]; /* NVML driver or Metal macOS ProductVersion, empty if unreadable */
    bool     unified_memory;     /* DGX Spark / Grace: 1, discrete VRAM: 0 */
    uint64_t vram_total;
    uint64_t vram_used_other;    /* in use by *other* processes */
    uint64_t vram_usable;        /* total - used_other - safety - workspace */

    /* Host */
    char     hostname[64];
    uint64_t ram_total;
    uint64_t ram_used_other;     /* MemTotal - MemAvailable */
    uint64_t ram_usable;         /* platform-safe currently available bytes */
    /* Measured ceiling on pinned (cudaHostAlloc) host memory; 0 = unknown.
     * Since 2026-09-07 the llama.cpp MoE Hybrid planner caps the routed
     * experts it keeps in a node's RAM at min(ram_usable, ram_pinnable): the
     * engine stores them in the GPU's page-locked host buffers and silently
     * drops to pageable memory, several times slower over PCIe, when the lock
     * fails. Clusters never add either host pool to GPU capacity.
     *
     * What the number is (2026-09-07, DXGI QueryVideoMemoryInfo on both
     * testbed boxes + Microsoft "Calculating Graphics Memory"): on Windows it
     * is WDDM's per-process NON-LOCAL memory budget,
     *   SharedSystemMemory = MIN(RAM * 80 %, MAX(RAM - 16 GiB, RAM * 50 %)),
     *   budget = SharedSystemMemory - 0.75 GiB,
     * and cudaHostAlloc fails exactly where the process's non-local usage
     * would cross the budget (63.66 GiB RAM -> 46.91 GiB; 47.75 -> 31.00,
     * both measured to the GiB). The 16 GiB is the fixed-reserve term in the
     * middle branch, not the card's VRAM; below 32 GiB the 50% branch wins.
     * The budget is not configurable (the OS sets it, and a driver may only
     * lower it); Linux has no such budget. Neither free RAM,
     * commit limit nor pagefile size enters. The probe remains the source of
     * truth (a Windows build could change the formula); the formula is the
     * cross-check. An older 23.5 GiB reading on the 48 GiB box predates the
     * idle-machine rule and is not reproduced by an idle probe (31.3 GiB).
     *
     * Measuring means allocating until failure on an IDLE machine, so it is
     * cached per machine (see idletoken_engine_pinned_ceiling). 0 means "not
     * measured"; Windows callers must substitute the formula above rather
     * than treating the host side as unconstrained. */
    uint64_t ram_pinnable;
    uint32_t cpu_count;

    /* Storage at the configured GGUF dir */
    uint64_t disk_avail;

    /* Optional local ranking hints, never a capacity or wire-protocol input.
     * Zero means the driver did not expose the value. */
    uint32_t memory_bus_bits;
    uint32_t memory_clock_max_mhz;
    /* Local probe metadata. NVML indices are not CUDA runtime ordinals.
     * Never serialize this field on the historical worker wire. */
    uint32_t cuda_device_count;
    /* Local Metal evidence only. A macOS patch can change its build without
     * changing the ProductVersion. Never expose this as a numeric driver. */
    char metal_build[32];
} idletoken_resource_report;

/* Run the probe. `gguf_dir` may be NULL to skip disk probing. Returns 0 on
 * success, -1 on error (errno or fprintf'd diagnostic). Partial fields may
 * be left at zero if a sub-probe fails. */
int idletoken_resource_probe(idletoken_resource_report *out, const char *gguf_dir);

/* Admission for the original CUDA/Metal builds only. Other approved
 * backends have independent device and driver requirements. */
typedef enum {
    IDLETOKEN_HW_OK = 0,
    IDLETOKEN_HW_NO_GPU,          /* no visible candidate for these builds */
    IDLETOKEN_HW_CC_TOO_LOW,      /* excludes the supported CUDA 12 targets */
    IDLETOKEN_HW_DRIVER_TOO_OLD,  /* driver older than the shipped CUDA needs */
    IDLETOKEN_HW_VRAM_TOO_SMALL,  /* < IDLETOKEN_MIN_VRAM_BYTES */
    IDLETOKEN_HW_GPU_UNSUPPORTED, /* a GPU, but not one we have a backend for
                                   * (e.g. an Intel Mac's AMD card: Metal is
                                   * present, unified memory is not) */
    /* Append-only: the client mirrors these numbers (client/src/types.ts) and
     * old builds keep sending the old ones. Inserting in the middle would
     * relabel every refusal already in the field. */
    IDLETOKEN_HW_MACOS_SEALED,    /* Reserved for archived worker records. */
} idletoken_hw_status;

/* --- "this machine will not join, and retrying will not help" contract -----
 *
 * Two refusals are deterministic: the hardware floor (idletoken_hw_check) and the
 * coordinator turning this node away at HELLO (wrong OS family, say). Both are
 * decisions, not crashes — restarting the worker just repeats them.
 *
 * The worker therefore exits with IDLETOKEN_EXIT_JOIN_REFUSED and prints ONE
 * line carrying the reason:
 *
 *     idletoken-worker: JOIN_REFUSED: <one-line reason>
 *
 * The client's sidecar supervisor (client/src-tauri/src/engine.rs) scans stderr
 * for that marker, shows the reason in the UI, and does NOT restart. Without it
 * a refused machine burned five backoff restarts and ended as "crashed" with the
 * reason buried in a log ring buffer nobody opens.
 *
 * Change the marker here and in engine.rs together; the gate that covers this
 * is G_HOMO (see scripts/acceptance.sh). */
#define IDLETOKEN_JOIN_REFUSED_MARK "JOIN_REFUSED: "
#define IDLETOKEN_EXIT_JOIN_REFUSED 2

/* Existing CUDA/Metal runtime verdict. Other reviewed adapters independently
 * bind an exact inventory target. IDLETOKEN_FORCE_NO_NVML can only hide the
 * GPU. Synthetic hardware values require a separate test binary compiled
 * with IDLETOKEN_TEST_HARDWARE_OVERRIDES=1. */
idletoken_hw_status idletoken_hw_check(const idletoken_resource_report *r,
                                 char *reason, size_t cap);

/* Apply user-configured usage limits (from the client's settings panel):
 * clamp `vram_usable`/`ram_usable` down so we never plan to use more than the
 * machine's owner allows. A limit of 0 means "no limit" and is ignored. This
 * is what makes the "max VRAM / RAM" setting really take effect (it flows into
 * RESOURCE_REPORT and therefore into the coordinator's layer split). */
void idletoken_resource_apply_caps(idletoken_resource_report *r,
                                uint64_t max_vram_bytes,
                                uint64_t max_ram_bytes);

/* Pretty-print for diagnostics. */
void idletoken_resource_print(const idletoken_resource_report *r);

/* Machine-readable single-line JSON of the same fields, for the desktop
 * client's Rust sidecar (and any other tooling) to consume without scraping
 * the human-formatted output. All byte counts are raw integers. */
void idletoken_resource_print_json(const idletoken_resource_report *r);

#endif /* IDLETOKEN_RESOURCE_H */
