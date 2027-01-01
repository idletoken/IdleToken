/* IdleToken local resource probe (Linux/Windows runtime NVML + macOS Metal).
 *
 * Numbers report what's available locally after deducting what
 * the system and other processes already use. VRAM carries no margin on top of
 * that measurement (retired 2026-09-01 — idletoken_resource.h says why).
 * Windows/Linux host RAM keeps its separate OS reserve. On macOS the kernel's
 * pressure-aware available percentage already excludes the live working set;
 * Metal then applies its own working-set ceiling and 512 MiB reserve. */

/* _GNU_SOURCE comes via Makefile. */

#include "idletoken_resource.h"
#include "idletoken_device.h"
#include "idletoken_sha256.h"
#include <errno.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__x86_64__) && !defined(_MSC_VER) && (defined(__GNUC__) || defined(__clang__))
  #include <cpuid.h>
#elif defined(_M_X64) && defined(_MSC_VER)
  #include <intrin.h>
#endif
#if defined(__linux__) && defined(__aarch64__)
  #include <sys/auxv.h>
  #include <asm/hwcap.h>
#endif

#ifdef _WIN32
  #include <windows.h>
#else
  #include <sys/statvfs.h>
  #include <sys/utsname.h>
  #include <unistd.h>
#if !defined(__APPLE__)
  #include <dlfcn.h>
#endif
#endif

#ifdef __APPLE__
  #include <mach/mach.h>
  #include <mach/mach_host.h>
  #include <sys/sysctl.h>
  #include "idletoken_mac_gpu.h"
#endif

/* GPU probe backends:
 *   - Linux: load libnvidia-ml.so.1 from the installed driver. Prefer the
 *     Toolkit header on a CUDA build host. A local-only source build has
 *     the same driver probe on a bare compiler installation.
 *   - Windows: load nvml.dll from the NVIDIA driver at *runtime* (see the
 *     _WIN32 probe_gpu below), so a driver-only machine with no CUDA toolkit
 *     can still report its GPU (driver-only one-click start, architecture.md §2). No nvml.h needed.
 *   - macOS: Metal via src/platform/mac/mac_gpu.m. No NVML equivalent exists
 *     and none is needed — see the Darwin probe_gpu below.
 * Neither runtime path needs the CUDA Toolkit on the user's machine. */
#if defined(__linux__) && !defined(IDLETOKEN_CPU_PROBE_ONLY)
  #define IDLETOKEN_HAVE_NVML 1
  #if defined(__has_include)
    #if __has_include(<nvml.h>)
      #include <nvml.h>
      #define IDLETOKEN_NVML_HEADER 1
    #endif
  #endif
  #ifndef IDLETOKEN_NVML_HEADER
    /* The two versioned Linux driver calls below use the 64-bit memory-v2
     * and process-v2 layouts. The *function* querying processes is v3. */
    typedef void *nvmlDevice_t;
    typedef int nvmlReturn_t;
    typedef int nvmlClockType_t;
    typedef struct {
        unsigned int version;
        unsigned long long total, reserved, free, used;
    } nvmlMemory_v2_t;
    typedef struct {
        unsigned int pid;
        unsigned long long usedGpuMemory;
        unsigned int gpuInstanceId, computeInstanceId;
    } nvmlProcessInfo_t;
    enum { NVML_SUCCESS = 0, NVML_CLOCK_MEM = 2, NVML_DEVICE_NAME_BUFFER_SIZE = 64 };
    #define nvmlMemory_v2 ((unsigned int)sizeof(nvmlMemory_v2_t) | (2U << 24))
  #endif
  _Static_assert(sizeof(nvmlMemory_v2_t) == 40 && nvmlMemory_v2 == 0x02000028U &&
                 offsetof(nvmlMemory_v2_t, total) == 8 && offsetof(nvmlMemory_v2_t, free) == 24,
                 "unexpected NVML memory ABI");
  _Static_assert(sizeof(nvmlProcessInfo_t) == 24 && offsetof(nvmlProcessInfo_t, usedGpuMemory) == 8,
                 "unexpected NVML process ABI");
#endif

/* OS headroom backstop: see IDLETOKEN_OS_HEADROOM_BYTES in
 * idletoken_resource.h for why this is an absolute amount and no longer a
 * percentage (2026-08-16, measured).
 * WARNING: this must sit **before** `#if defined(_WIN32)` -- both the Windows
 * and the Linux probe call it. The first version put it inside the Windows
 * branch, which compiled fine on Windows and only blew up at link time on
 * Linux (undefined reference).
 * Combined with the subtraction by taking the smaller of the two, so the
 * subtraction wins whenever it is the more conservative bound — which, unlike
 * under the old proportional rule, is now the normal case. */
static void ram_apply_os_headroom(idletoken_resource_report *r) {
    uint64_t headroom = r->ram_total / 8;
    if (headroom < IDLETOKEN_OS_HEADROOM_MIN_BYTES) headroom = IDLETOKEN_OS_HEADROOM_MIN_BYTES;
    if (headroom > IDLETOKEN_OS_HEADROOM_MAX_BYTES) headroom = IDLETOKEN_OS_HEADROOM_MAX_BYTES;
    const char *e = getenv("IDLETOKEN_OS_HEADROOM_GIB");
    if (e && e[0]) {
        unsigned long v = strtoul(e, NULL, 10);
        /* out-of-range values are ignored: a typo must not disable the backstop */
        if (v >= 1 && v <= 64) headroom = (uint64_t)v * 1024ull * 1024ull * 1024ull;
    }
    uint64_t ceiling = r->ram_total > headroom ? r->ram_total - headroom : 0;
    if (r->ram_usable > ceiling) r->ram_usable = ceiling;
}

#if defined(_WIN32) && !defined(IDLETOKEN_CPU_PROBE_ONLY)
/* ---- Windows GPU probe via runtime-loaded nvml.dll -----------------------
 * nvml.dll installs into System32 with the NVIDIA display driver, so a box
 * that has *only* the driver — no CUDA toolkit — can still probe its GPU.
 * We declare the tiny slice of the NVML ABI we call here instead of pulling
 * in nvml.h (which only exists with the toolkit). x86_64 has a single calling
 * convention, so these plain typedefs are ABI-correct against the shipped DLL. */

typedef int   nvmlReturn_t;
#define HAI_NVML_SUCCESS 0
typedef void *nvmlDevice_t;
typedef struct { unsigned long long total, free, used; } hai_nvmlMemory_t;

typedef nvmlReturn_t (*fn_nvmlInit)(void);
typedef nvmlReturn_t (*fn_nvmlShutdown)(void);
typedef const char  *(*fn_nvmlErrorString)(nvmlReturn_t);
typedef nvmlReturn_t (*fn_nvmlGetCount)(unsigned int *);
typedef nvmlReturn_t (*fn_nvmlGetHandle)(unsigned int, nvmlDevice_t *);
typedef nvmlReturn_t (*fn_nvmlGetName)(nvmlDevice_t, char *, unsigned int);
typedef nvmlReturn_t (*fn_nvmlGetCC)(nvmlDevice_t, int *, int *);
typedef nvmlReturn_t (*fn_nvmlGetMem)(nvmlDevice_t, hai_nvmlMemory_t *);
typedef nvmlReturn_t (*fn_nvmlGetDriver)(char *, unsigned int);
typedef nvmlReturn_t (*fn_nvmlBusWidth)(nvmlDevice_t, unsigned int *);
typedef nvmlReturn_t (*fn_nvmlMaxClock)(nvmlDevice_t, int, unsigned int *);

static HMODULE nvml_load(void) {
    /* Test hook: pretend the driver is absent, so the "no driver" path can be
     * exercised on a machine that does have one (G-HW gate). */
    if (getenv("IDLETOKEN_FORCE_NO_NVML")) {
        fprintf(stderr, "idletoken-probe: *** TEST OVERRIDE ACTIVE *** "
                        "NVML unavailable (forced by IDLETOKEN_FORCE_NO_NVML)\n");
        return NULL;
    }
    /* Do not search the application directory, working directory or PATH
     * for a driver DLL. Older installations may use the protected NVSMI path. */
    HMODULE h = LoadLibraryExW(L"nvml.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!h) h = LoadLibraryExW(
        L"C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll", NULL,
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    return h;
}

static int probe_gpu(idletoken_resource_report *r) {
    HMODULE nv = nvml_load();
    if (!nv) {
        fprintf(stderr, "idletoken-probe: nvml.dll not found — is the NVIDIA "
                        "driver installed?\n");
        return -1;
    }

    fn_nvmlInit        init  = (fn_nvmlInit)(void *)GetProcAddress(nv, "nvmlInit_v2");
    fn_nvmlShutdown    down  = (fn_nvmlShutdown)(void *)GetProcAddress(nv, "nvmlShutdown");
    fn_nvmlErrorString estr  = (fn_nvmlErrorString)(void *)GetProcAddress(nv, "nvmlErrorString");
    fn_nvmlGetCount    cnt   = (fn_nvmlGetCount)(void *)GetProcAddress(nv, "nvmlDeviceGetCount_v2");
    fn_nvmlGetHandle   hnd   = (fn_nvmlGetHandle)(void *)GetProcAddress(nv, "nvmlDeviceGetHandleByIndex_v2");
    fn_nvmlGetName     gname = (fn_nvmlGetName)(void *)GetProcAddress(nv, "nvmlDeviceGetName");
    fn_nvmlGetCC       gcc   = (fn_nvmlGetCC)(void *)GetProcAddress(nv, "nvmlDeviceGetCudaComputeCapability");
    fn_nvmlGetMem      gmem  = (fn_nvmlGetMem)(void *)GetProcAddress(nv, "nvmlDeviceGetMemoryInfo");
    fn_nvmlGetDriver   gdrv  = (fn_nvmlGetDriver)(void *)GetProcAddress(nv, "nvmlSystemGetDriverVersion");

    if (!init || !down || !cnt || !hnd || !gname || !gcc || !gmem) {
        fprintf(stderr, "idletoken-probe: nvml.dll is missing expected symbols "
                        "(driver too old?)\n");
        FreeLibrary(nv);
        return -1;
    }
    #define ESTR(s) (estr ? estr(s) : "nvml error")

    nvmlReturn_t st = init();
    if (st != HAI_NVML_SUCCESS) {
        fprintf(stderr, "idletoken-probe: nvmlInit failed: %s\n", ESTR(st));
        FreeLibrary(nv);
        return -1;
    }

    unsigned int count = 0;
    st = cnt(&count);
    if (st != HAI_NVML_SUCCESS || count == 0) {
        fprintf(stderr, "idletoken-probe: no NVIDIA GPU found (%s)\n",
                st == HAI_NVML_SUCCESS ? "count=0" : ESTR(st));
        down(); FreeLibrary(nv);
        return -1;
    }
    r->cuda_device_count = count;
    if (count > 1) {
        /* The bundled adapters use CUDA ordinal zero in PCI order. NVML
         * index zero need not refer to the same physical accelerator. */
        fprintf(stderr, "idletoken-probe: %u CUDA devices, ambiguous ordinal\n", count);
        down(); FreeLibrary(nv);
        return -1;
    }

    nvmlDevice_t dev = NULL;
    st = hnd(0, &dev);
    if (st != HAI_NVML_SUCCESS) {
        fprintf(stderr, "idletoken-probe: nvmlDeviceGetHandleByIndex: %s\n", ESTR(st));
        down(); FreeLibrary(nv);
        return -1;
    }

    char name[96] = {0};
    if (gname(dev, name, sizeof(name)) == HAI_NVML_SUCCESS)
        snprintf(r->gpu_name, sizeof(r->gpu_name), "%s", name);

    /* Driver version decides whether the shipped CUDA runtime can load at all
     * (see IDLETOKEN_MIN_DRIVER_* ) — probe it here rather than discovering the
     * mismatch as a cudaErrorInsufficientDriver deep inside model load. */
    if (gdrv) {
        char drv[80] = {0};
        if (gdrv(drv, (unsigned)sizeof(drv)) == HAI_NVML_SUCCESS)
            snprintf(r->driver_version, sizeof(r->driver_version), "%s", drv);
    }

    int major = 0, minor = 0;
    if (gcc(dev, &major, &minor) == HAI_NVML_SUCCESS) {
        r->cc_major = (uint8_t)major;
        r->cc_minor = (uint8_t)minor;
    }

    /* NVML answered, so this is an NVIDIA card whatever else fails below. */
    r->gpu_vendor = IDLETOKEN_GPU_VENDOR_NVIDIA;

    /* Optional facts from the already-open driver. No CUDA context or
     * memory benchmark. NVML_CLOCK_MEM has ABI value 2. */
    fn_nvmlBusWidth width = (fn_nvmlBusWidth)(void *)GetProcAddress(nv, "nvmlDeviceGetMemoryBusWidth");
    fn_nvmlMaxClock clock_max = (fn_nvmlMaxClock)(void *)GetProcAddress(nv, "nvmlDeviceGetMaxClockInfo");
    unsigned int bits = 0, mhz = 0;
    if (width && width(dev, &bits) == HAI_NVML_SUCCESS) r->memory_bus_bits = bits;
    if (clock_max && clock_max(dev, 2, &mhz) == HAI_NVML_SUCCESS) r->memory_clock_max_mhz = mhz;

    /* Discrete Windows GPUs (RTX 5060 Ti / 2070) are never unified memory. */
    r->unified_memory = false;

    hai_nvmlMemory_t mem = {0};
    st = gmem(dev, &mem);
    if (st == HAI_NVML_SUCCESS) {
        r->vram_total = mem.total;
        /* At probe time our worker has not allocated yet, so NVML's "used" is
         * exactly what *other* processes (compositor, browser, ...) hold. */
        r->vram_used_other = mem.used;
        /* NVML's own `free`, NOT `total - used` (2026-09-01). MEASURED on
         * a 16 GB discrete GPU the same instant: total 16311, used 0,
         * free 16050 MiB. Those
         * do not reconcile — 261 MiB is held by the driver/display and shows
         * up in neither — so reconstructing `free` by subtraction overstates
         * what a process can actually get. This is the "have" side and the
         * rule is that it reports what is really remaining, nothing else. */
        r->vram_usable = mem.free;
    } else {
        fprintf(stderr, "idletoken-probe: nvmlDeviceGetMemoryInfo: %s\n", ESTR(st));
    }

    #undef ESTR
    down();
    FreeLibrary(nv);
    return 0;
}
#elif defined(__APPLE__) && !defined(IDLETOKEN_CPU_PROBE_ONLY)
/* ---- macOS GPU probe via Metal -------------------------------------------
 * Everything NVML answers on the other two platforms is either unavailable or
 * meaningless here, and the reasons differ per field:
 *
 *   "how much VRAM"        — there is none. The GPU reads host RAM. What binds
 *                            us instead is recommendedMaxWorkingSetSize: the
 *                            bytes Apple says we may keep resident before the
 *                            system starts evicting our resources.
 *   "how much do OTHER
 *    processes hold"       — no such query, and charging it here would
 *                            DOUBLE-COUNT: another app's Metal buffers are host
 *                            RAM, so probe_host has already subtracted them in
 *                            ram_used_other. Left at 0 deliberately.
 *   compute capability     — CUDA only, left at 0.
 *   driver version         — Metal ships with the OS. Approved Metal rules
 *                            compare the numeric macOS ProductVersion. The
 *                            kernel's build also binds measured results.
 *
 * Measured on the M4 / 16 GiB test machine (macOS 26.5):
 *   recommendedMaxWorkingSetSize = 11.84 GiB (74% of physical)
 *   maxBufferLength              =  8.88 GiB (55% of physical — a per-buffer
 *                                   cap, which is why ds4_metal.m splits the
 *                                   mapped model into views) */
static void metal_release(char *out, size_t capacity, const char *key, bool product) {
    size_t length = capacity;
    if (sysctlbyname(key, out, &length, NULL, 0) || length < 2 || length > capacity ||
        out[length - 1] || strlen(out) + 1 != length) {
        out[0] = 0;
        return;
    }
    if (!product) {
        if (strspn(out, "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz") != length - 1)
            out[0] = 0;
        return;
    }
    /* Match the host's four numeric components. Never interpret Darwin's
     * kernel release or its alphanumeric build as a macOS version. */
    const char *at = out;
    for (unsigned part = 0; part < 4; ++part) {
        size_t digits = strspn(at, "0123456789");
        if (!digits || digits > 5) break;
        at += digits;
        if (!*at) return;
        if (*at++ != '.') break;
    }
    out[0] = 0;
}

static int probe_gpu(idletoken_resource_report *r) {
    /* Same test hook as the NVML paths: pretend the GPU is absent. */
    if (getenv("IDLETOKEN_FORCE_NO_NVML")) {
        fprintf(stderr, "idletoken-probe: no Metal device (forced)\n");
        return -1;
    }

    idletoken_mac_gpu_info g;
    if (idletoken_mac_gpu_probe(&g) != 0) {
        fprintf(stderr, "idletoken-probe: no Metal device found. IdleToken "
                        "needs a GPU to serve layers.\n");
        return -1;
    }

    snprintf(r->gpu_name, sizeof(r->gpu_name), "%s", g.name);
    r->unified_memory = g.unified_memory ? true : false;

    /* An Intel Mac's AMD/Intel GPU reports a Metal device but not Apple7 and
     * not unified memory. Record it as UNKNOWN so hw_check refuses with a
     * specific sentence instead of letting it join and produce garbage: the
     * ds4 Metal kernels are written against unified memory. */
    r->gpu_vendor = (g.apple_silicon && g.unified_memory)
                        ? IDLETOKEN_GPU_VENDOR_APPLE
                        : IDLETOKEN_GPU_VENDOR_UNKNOWN;
    if (r->gpu_vendor == IDLETOKEN_GPU_VENDOR_APPLE) {
        metal_release(r->driver_version, sizeof r->driver_version, "kern.osproductversion", true);
        metal_release(r->metal_build, sizeof r->metal_build, "kern.osversion", false);
    }

    r->vram_total      = g.recommended_working_set;
    r->vram_used_other = 0;   /* see the double-counting note above */

    /* The GPU may not keep more resident than Apple recommends, and it may not
     * use memory the pressure-aware host probe says is currently available.
     * Take the smaller.
     *
     * The Metal workspace reserve is the ONE reserve left in this file, and it
     * is not the CUDA-style discount that was retired on 2026-09-01 (see
     * idletoken_resource.h): `recommendedMaxWorkingSetSize` is ADVISORY, so
     * this hedges an API that can be wrong, rather than re-charging an
     * inference cost the scheduler already bills. CALIBRATED 2026-08-15 on this
     * machine — the llamacpp engine's whole non-weight footprint is ~133 MiB
     * and the width-scaled part is charged by the scheduler, so 512 MiB keeps
     * a 3.7x margin without stacking into the ~2.3 GiB double reservation the
     * earlier CUDA-derived 1.5 GiB guess produced on a 16 GiB Mac. */
    uint64_t budget = g.recommended_working_set;
    if (r->ram_usable < budget) budget = r->ram_usable;
    r->vram_usable = budget > IDLETOKEN_METAL_WORKSPACE_BYTES
                         ? budget - IDLETOKEN_METAL_WORKSPACE_BYTES
                         : 0;
    /* No `ram_usable > 0` guard on that clamp, deliberately. The first version
     * had one — meaning "only clamp if the host probe produced something" — and
     * it inverted the worst case into the best one: on a Mac with no free
     * memory (ram_usable == 0) the clamp was skipped and the node advertised
     * the full 10.3 GiB it definitely did not have. A failed host probe must
     * report zero usable, not unlimited. */
    return 0;
}
#elif defined(IDLETOKEN_HAVE_NVML)
typedef nvmlReturn_t (*fn_linux_nvml_init)(void);
typedef nvmlReturn_t (*fn_linux_nvml_shutdown)(void);
typedef const char *(*fn_linux_nvml_error_string)(nvmlReturn_t);
typedef nvmlReturn_t (*fn_linux_nvml_get_count)(unsigned int *);
typedef nvmlReturn_t (*fn_linux_nvml_get_handle)(unsigned int, nvmlDevice_t *);
typedef nvmlReturn_t (*fn_linux_nvml_get_name)(nvmlDevice_t, char *, unsigned int);
typedef nvmlReturn_t (*fn_linux_nvml_get_cc)(nvmlDevice_t, int *, int *);
typedef nvmlReturn_t (*fn_linux_nvml_get_driver)(char *, unsigned int);
typedef nvmlReturn_t (*fn_linux_nvml_get_mem)(nvmlDevice_t, nvmlMemory_v2_t *);
typedef nvmlReturn_t (*fn_linux_nvml_get_procs)(nvmlDevice_t, unsigned int *,
                                                nvmlProcessInfo_t *);

typedef struct {
    void *library;
    fn_linux_nvml_init init;
    fn_linux_nvml_shutdown shutdown;
    fn_linux_nvml_error_string error_string;
    fn_linux_nvml_get_count get_count;
    fn_linux_nvml_get_handle get_handle;
    fn_linux_nvml_get_name get_name;
    fn_linux_nvml_get_cc get_cc;
    fn_linux_nvml_get_driver get_driver;
    fn_linux_nvml_get_mem get_mem;
    fn_linux_nvml_get_procs get_procs;
} idletoken_nvml_api;

static void linux_nvml_close(idletoken_nvml_api *api) {
    if (api->library) dlclose(api->library);
    memset(api, 0, sizeof(*api));
}

static int linux_nvml_load(idletoken_nvml_api *api) {
    memset(api, 0, sizeof(*api));
    if (getenv("IDLETOKEN_FORCE_NO_NVML")) {
        fprintf(stderr, "idletoken-probe: *** TEST OVERRIDE ACTIVE *** "
                        "NVML unavailable (forced by IDLETOKEN_FORCE_NO_NVML)\n");
        return -1;
    }

    api->library = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!api->library) {
        fprintf(stderr, "idletoken-probe: libnvidia-ml.so.1 not found — is the "
                        "NVIDIA driver installed?\n");
        return -1;
    }

    api->init = (fn_linux_nvml_init)(void *)dlsym(api->library, "nvmlInit_v2");
    api->shutdown = (fn_linux_nvml_shutdown)(void *)dlsym(api->library, "nvmlShutdown");
    api->error_string = (fn_linux_nvml_error_string)(void *)dlsym(api->library, "nvmlErrorString");
    api->get_count = (fn_linux_nvml_get_count)(void *)dlsym(api->library, "nvmlDeviceGetCount_v2");
    api->get_handle = (fn_linux_nvml_get_handle)(void *)dlsym(api->library, "nvmlDeviceGetHandleByIndex_v2");
    api->get_name = (fn_linux_nvml_get_name)(void *)dlsym(api->library, "nvmlDeviceGetName");
    api->get_cc = (fn_linux_nvml_get_cc)(void *)dlsym(api->library, "nvmlDeviceGetCudaComputeCapability");
    api->get_driver = (fn_linux_nvml_get_driver)(void *)dlsym(api->library, "nvmlSystemGetDriverVersion");
    api->get_mem = (fn_linux_nvml_get_mem)(void *)dlsym(api->library, "nvmlDeviceGetMemoryInfo_v2");
    /* Process accounting improves used-by-others reporting, but old drivers
     * may not export the v3 entry point. The total/free measurement remains
     * authoritative, so this one symbol is deliberately optional. */
    api->get_procs = (fn_linux_nvml_get_procs)(void *)dlsym(
        api->library, "nvmlDeviceGetComputeRunningProcesses_v3");

    if (!api->init || !api->shutdown || !api->error_string || !api->get_count ||
        !api->get_handle || !api->get_name || !api->get_cc || !api->get_driver ||
        !api->get_mem) {
        fprintf(stderr, "idletoken-probe: libnvidia-ml.so.1 is missing expected "
                        "symbols (driver too old?)\n");
        linux_nvml_close(api);
        return -1;
    }
    return 0;
}

static int probe_gpu(idletoken_resource_report *r) {
    idletoken_nvml_api api;
    if (linux_nvml_load(&api) != 0) return -1;

    #define ESTR(s) api.error_string(s)
    nvmlReturn_t st = api.init();
    if (st != NVML_SUCCESS) {
        fprintf(stderr, "idletoken-probe: nvmlInit_v2 failed: %s\n", ESTR(st));
        linux_nvml_close(&api);
        return -1;
    }

    unsigned int count = 0;
    st = api.get_count(&count);
    if (st != NVML_SUCCESS || count == 0) {
        fprintf(stderr, "idletoken-probe: no NVIDIA GPU found (%s)\n",
                st == NVML_SUCCESS ? "count=0" : ESTR(st));
        api.shutdown();
        linux_nvml_close(&api);
        return -1;
    }
    r->cuda_device_count = count;
    if (count > 1) {
        fprintf(stderr, "idletoken-probe: %u CUDA devices, ambiguous ordinal\n", count);
        api.shutdown();
        linux_nvml_close(&api);
        return -1;
    }

    nvmlDevice_t dev;
    st = api.get_handle(0, &dev);
    if (st != NVML_SUCCESS) {
        fprintf(stderr, "idletoken-probe: nvmlDeviceGetHandleByIndex_v2: %s\n",
                ESTR(st));
        api.shutdown();
        linux_nvml_close(&api);
        return -1;
    }

    /* NVML answered, so this is an NVIDIA card whatever else fails below. */
    r->gpu_vendor = IDLETOKEN_GPU_VENDOR_NVIDIA;

    char name[NVML_DEVICE_NAME_BUFFER_SIZE] = {0};
    if (api.get_name(dev, name, sizeof(name)) == NVML_SUCCESS) {
        snprintf(r->gpu_name, sizeof(r->gpu_name), "%s", name);
    }

    int major = 0, minor = 0;
    if (api.get_cc(dev, &major, &minor) == NVML_SUCCESS) {
        r->cc_major = (uint8_t)major;
        r->cc_minor = (uint8_t)minor;
    }

    /* Driver version decides whether the shipped CUDA runtime can load at all
     * (see IDLETOKEN_MIN_DRIVER_*). */
    {
        char drv[80] = {0};
        if (api.get_driver(drv, (unsigned)sizeof(drv)) == NVML_SUCCESS)
            snprintf(r->driver_version, sizeof(r->driver_version), "%s", drv);
    }

    /* As on Windows, these calls are optional even on a supported GPU. */
    typedef nvmlReturn_t (*bus_fn)(nvmlDevice_t, unsigned int *);
    typedef nvmlReturn_t (*clock_fn)(nvmlDevice_t, nvmlClockType_t, unsigned int *);
    bus_fn width = (bus_fn)dlsym(api.library, "nvmlDeviceGetMemoryBusWidth");
    clock_fn clock_max = (clock_fn)dlsym(api.library, "nvmlDeviceGetMaxClockInfo");
    unsigned int bits = 0, mhz = 0;
    if (width && width(dev, &bits) == NVML_SUCCESS) r->memory_bus_bits = bits;
    if (clock_max && clock_max(dev, NVML_CLOCK_MEM, &mhz) == NVML_SUCCESS) r->memory_clock_max_mhz = mhz;

    /* Unified-memory detection: NVML doesn't expose this directly. Heuristic:
     * if the device name contains "GB10" (Grace-Blackwell) or if memory_total
     * matches host RAM order-of-magnitude AND nvmlDeviceGetMemoryInfo returns
     * 0 used despite there clearly being device-tied processes, treat as unified.
     * For v0.1 we just look at the device name. */
    r->unified_memory = (strstr(r->gpu_name, "GB10") != NULL ||
                         strstr(r->gpu_name, "GH200") != NULL ||
                         strstr(r->gpu_name, "Grace") != NULL);

    nvmlMemory_v2_t mem = {0};
    mem.version = nvmlMemory_v2;
    st = api.get_mem(dev, &mem);
    if (st == NVML_SUCCESS) {
        r->vram_total = mem.total;
        /* "used" reported by NVML is total - free, which includes our own
         * future allocations. For "used by *other* processes", we sum the
         * per-process memory used reported by NVML and subtract anything
         * tagged with our PID. v0.1 approximation: use NVML's "used". */
        uint64_t used_others = mem.used;
        pid_t self = getpid();
        /* try to remove our own usage from "used_others" */
        unsigned int n_procs = 64;
        nvmlProcessInfo_t procs[64];
        if (api.get_procs && api.get_procs(dev, &n_procs, procs) == NVML_SUCCESS) {
            for (unsigned int i = 0; i < n_procs; i++) {
                if ((pid_t)procs[i].pid == self) {
                    if (used_others >= procs[i].usedGpuMemory) used_others -= procs[i].usedGpuMemory;
                }
            }
        }
        r->vram_used_other = used_others;

        /* Same as the Windows branch above (2026-09-01): report NVML's own
         * `free`, and charge every inference cost once, on the need side. */
        r->vram_usable = mem.free;
    } else {
        fprintf(stderr, "idletoken-probe: nvmlDeviceGetMemoryInfo_v2: %s\n", ESTR(st));
    }

    api.shutdown();
    linux_nvml_close(&api);
    #undef ESTR
    return 0;
}
#else  /* neither Windows nor Linux/NVML — no known GPU probe backend */
static int probe_gpu(idletoken_resource_report *r) {
    /* Every supported platform (Linux w/ NVML, Windows w/ nvml.dll) has a real
     * probe above; this branch is a safety net for an unexpected build config. */
    (void)r;
    fprintf(stderr, "idletoken-probe: GPU probe unavailable in this build "
                    "(no NVML backend); host + disk only.\n");
    return -1;
}
#endif /* GPU probe backend */

/* Host RAM + CPU + hostname. Returns 0 on success. */
static int probe_host(idletoken_resource_report *r) {
#ifdef _WIN32
    char cname[MAX_COMPUTERNAME_LENGTH + 1] = {0};
    DWORD clen = sizeof(cname);
    if (GetComputerNameA(cname, &clen)) {
        snprintf(r->hostname, sizeof(r->hostname), "%s", cname);
    }

    SYSTEM_INFO si;
    GetSystemInfo(&si);
    r->cpu_count = (uint32_t)si.dwNumberOfProcessors;

    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) {
        fprintf(stderr, "idletoken-probe: GlobalMemoryStatusEx failed\n");
        return -1;
    }
    r->ram_total = (uint64_t)ms.ullTotalPhys;
    uint64_t ram_avail = (uint64_t)ms.ullAvailPhys;
    if (ram_avail > r->ram_total) ram_avail = r->ram_total;
    r->ram_used_other = r->ram_total - ram_avail;

    if (r->ram_total > r->ram_used_other + IDLETOKEN_RAM_SAFETY_BYTES) {
        r->ram_usable = r->ram_total - r->ram_used_other - IDLETOKEN_RAM_SAFETY_BYTES;
    } else {
        r->ram_usable = 0;
    }
    ram_apply_os_headroom(r);
    return 0;
#elif defined(__APPLE__)
    struct utsname un;
    if (uname(&un) == 0) {
        size_t n = strnlen(un.nodename, sizeof(un.nodename));
        if (n >= sizeof(r->hostname)) n = sizeof(r->hostname) - 1;
        memcpy(r->hostname, un.nodename, n);
        r->hostname[n] = '\0';
    }

    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    r->cpu_count = ncpu > 0 ? (uint32_t)ncpu : 0;

    {
        uint64_t memsize = 0;
        size_t len = sizeof(memsize);
        if (sysctlbyname("hw.memsize", &memsize, &len, NULL, 0) != 0 || memsize == 0) {
            fprintf(stderr, "idletoken-probe: sysctl hw.memsize: %s\n", strerror(errno));
            return -1;
        }
        r->ram_total = memsize;
    }

    /* macOS has no Linux-style MemAvailable. `kern.memorystatus_level` is the
     * system-wide available percentage reported by Apple's `memory_pressure
     * -Q`: it credits reclaimable file/inactive/purgeable pages and the space
     * saved by compression. Counting compressed application pages as wholly
     * occupied, then subtracting another fixed 4 GiB reserve, made a healthy
     * 16 GiB Mac with 56% available report zero bytes to Metal.
     *
     * The fixed reserve is not needed on this branch. The percentage already
     * accounts for the live system/other-process working set; the Metal probe
     * separately caps it at recommendedMaxWorkingSetSize (11.8 GiB on the M4,
     * leaving about 4 GiB outside the GPU budget) and reserves 512 MiB more.
     * If the sysctl ever disappears, reconstruct the same reclaimable classes
     * from public Mach counters and say so rather than silently reverting to
     * the old "compressed means unavailable" calculation. */
    uint64_t ram_available = 0;
    {
        unsigned int available_pct = 0;
        size_t pct_len = sizeof(available_pct);
        if (sysctlbyname("kern.memorystatus_level", &available_pct, &pct_len,
                         NULL, 0) == 0 && pct_len == sizeof(available_pct) &&
            available_pct <= 100) {
            ram_available = (r->ram_total / 100) * available_pct +
                            ((r->ram_total % 100) * available_pct) / 100;
        } else {
            vm_size_t page_size = 0;
            if (host_page_size(mach_host_self(), &page_size) != KERN_SUCCESS ||
                page_size == 0)
                page_size = 16384;   /* Apple Silicon default */

            vm_statistics64_data_t vm;
            mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
            if (host_statistics64(mach_host_self(), HOST_VM_INFO64,
                                  (host_info64_t)&vm, &count) != KERN_SUCCESS) {
                fprintf(stderr, "idletoken-probe: host_statistics64 failed\n");
                return -1;
            }

            uint64_t compressed_savings =
                vm.total_uncompressed_pages_in_compressor > vm.compressor_page_count
                    ? vm.total_uncompressed_pages_in_compressor - vm.compressor_page_count
                    : 0;
            uint64_t available_pages = (uint64_t)vm.free_count +
                                       (uint64_t)vm.inactive_count +
                                       (uint64_t)vm.purgeable_count +
                                       compressed_savings;
            uint64_t physical_pages = r->ram_total / (uint64_t)page_size;
            if (available_pages > physical_pages) available_pages = physical_pages;
            ram_available = available_pages * (uint64_t)page_size;
            fprintf(stderr, "idletoken-probe: kern.memorystatus_level unavailable; "
                            "using Mach reclaimable-page fallback\n");
        }
    }

    if (ram_available > r->ram_total) ram_available = r->ram_total;
    r->ram_used_other = r->ram_total - ram_available;
    r->ram_usable = ram_available;
    ram_apply_os_headroom(r);
    return 0;
#else
    struct utsname un;
    if (uname(&un) == 0) {
        size_t n = strnlen(un.nodename, sizeof(un.nodename));
        if (n >= sizeof(r->hostname)) n = sizeof(r->hostname) - 1;
        memcpy(r->hostname, un.nodename, n);
        r->hostname[n] = '\0';
    }

    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    r->cpu_count = ncpu > 0 ? (uint32_t)ncpu : 0;

    FILE *fp = fopen("/proc/meminfo", "r");
    if (!fp) {
        fprintf(stderr, "idletoken-probe: cannot read /proc/meminfo: %s\n", strerror(errno));
        return -1;
    }

    uint64_t mem_total_kb = 0, mem_available_kb = 0;
    char line[256];
    int found = 0;
    while (found < 2 && fgets(line, sizeof(line), fp)) {
        unsigned long long v = 0;
        if (sscanf(line, "MemTotal: %llu kB", &v) == 1) {
            mem_total_kb = (uint64_t)v;
            found++;
        } else if (sscanf(line, "MemAvailable: %llu kB", &v) == 1) {
            mem_available_kb = (uint64_t)v;
            found++;
        }
    }
    fclose(fp);

    if (mem_total_kb == 0) {
        fprintf(stderr, "idletoken-probe: failed to parse MemTotal\n");
        return -1;
    }

    r->ram_total = mem_total_kb * 1024ull;
    uint64_t ram_avail = mem_available_kb * 1024ull;
    if (ram_avail > r->ram_total) ram_avail = r->ram_total;
    r->ram_used_other = r->ram_total - ram_avail;

    if (r->ram_total > r->ram_used_other + IDLETOKEN_RAM_SAFETY_BYTES) {
        r->ram_usable = r->ram_total - r->ram_used_other - IDLETOKEN_RAM_SAFETY_BYTES;
    } else {
        r->ram_usable = 0;
    }
    ram_apply_os_headroom(r);
    return 0;
#endif /* _WIN32 */
}

static int probe_disk(idletoken_resource_report *r, const char *dir) {
    if (!dir) return 0;
#ifdef _WIN32
    ULARGE_INTEGER free_avail;
    wchar_t *wdir = idletoken_win_utf8_to_wide(dir);
    BOOL disk_ok = wdir && GetDiskFreeSpaceExW(wdir, &free_avail, NULL, NULL);
    free(wdir);
    if (!disk_ok) {
        fprintf(stderr, "idletoken-probe: GetDiskFreeSpaceEx(%s) failed\n", dir);
        return -1;
    }
    r->disk_avail = (uint64_t)free_avail.QuadPart;
    return 0;
#else
    struct statvfs s;
    if (statvfs(dir, &s) != 0) {
        fprintf(stderr, "idletoken-probe: statvfs(%s): %s\n", dir, strerror(errno));
        return -1;
    }
    r->disk_avail = (uint64_t)s.f_bavail * (uint64_t)s.f_frsize;
    return 0;
#endif
}

int idletoken_resource_probe(idletoken_resource_report *out, const char *gguf_dir) {
    if (!out) { errno = EINVAL; return -1; }
    memset(out, 0, sizeof(*out));

    /* Order matters: host first so probe_gpu can fall back to RAM numbers
     * on unified-memory hosts where NVML doesn't report VRAM. */
    int r2 = probe_host(out);
    int r1 = probe_gpu(out);
    int r3 = probe_disk(out, gguf_dir);

    /* Unified-memory hosts (DGX Spark GB10, Grace Hopper, etc.) share one
     * physical pool between CPU and GPU. NVML reports "Not Supported" for
     * memory info there. Treat the GPU pool as aliased to host RAM so the
     * coordinator's `needed(tier) <= sum(vram_usable + ram_usable)` math
     * does not double-count or zero out. */
    if (out->unified_memory && out->vram_total == 0 && out->ram_total > 0) {
        out->vram_total      = out->ram_total;
        out->vram_used_other = out->ram_used_other;
        out->vram_usable     = out->ram_usable;
    }

#if defined(IDLETOKEN_TEST_HARDWARE_OVERRIDES) && IDLETOKEN_TEST_HARDWARE_OVERRIDES
    /* Dedicated probe tests only. Production inventory, startup checks and
     * performance evidence must never trust inherited hardware claims. */
    {
        const char *fake_cc = getenv("IDLETOKEN_FAKE_CC");
        if (fake_cc && *fake_cc) {
            unsigned mj = 0, mn = 0;
            if (sscanf(fake_cc, "%u.%u", &mj, &mn) >= 1) {
                fprintf(stderr,
                        "*** TEST OVERRIDE *** IDLETOKEN_FAKE_CC=%s replaces the "
                        "real compute capability of this GPU. Never set this "
                        "outside a test harness.\n", fake_cc);
                out->cc_major = (uint8_t)mj;
                out->cc_minor = (uint8_t)mn;
            }
        }
        const char *fake_drv = getenv("IDLETOKEN_FAKE_DRIVER");
        if (fake_drv && *fake_drv) {
            fprintf(stderr,
                    "*** TEST OVERRIDE *** IDLETOKEN_FAKE_DRIVER=%s replaces the "
                    "real driver version of this node. Never set this outside a "
                    "test harness.\n", fake_drv);
            snprintf(out->driver_version, sizeof(out->driver_version), "%s", fake_drv);
        }
        const char *fake_vram = getenv("IDLETOKEN_FAKE_VRAM_GIB");
        if (fake_vram && *fake_vram) {
            char *end = NULL;
            unsigned long gib = strtoul(fake_vram, &end, 10);
            if (end != fake_vram && *end == '\0' && gib > 0 && gib <= 1024) {
                fprintf(stderr,
                        "*** TEST OVERRIDE *** IDLETOKEN_FAKE_VRAM_GIB=%s "
                        "replaces the real total VRAM of this GPU. Never set "
                        "this outside a test harness.\n", fake_vram);
                out->vram_total = (uint64_t)gib * 1024ull * 1024ull * 1024ull;
                if (out->vram_usable > out->vram_total)
                    out->vram_usable = out->vram_total;
            }
        }
        /* G_MACSEAL needs an Apple-vendor report, and the only machines that
         * produce one are the ones the seal keeps out of the ladder. Forcing
         * the vendor byte lets the refusal be exercised on the CUDA nodes that
         * actually run the gates. */
        const char *fake_vendor = getenv("IDLETOKEN_FAKE_VENDOR");
        if (fake_vendor && !strcmp(fake_vendor, "apple")) {
            fprintf(stderr,
                    "*** TEST OVERRIDE *** IDLETOKEN_FAKE_VENDOR=apple replaces "
                    "the real GPU vendor of this node. Never set this outside a "
                    "test harness.\n");
            out->gpu_vendor = IDLETOKEN_GPU_VENDOR_APPLE;
            if (out->gpu_name[0] == '\0')
                snprintf(out->gpu_name, sizeof(out->gpu_name), "Apple M-series (forced)");
        }
    }
#endif

    return (r1 == 0 && r2 == 0 && r3 == 0) ? 0 : -1;
}

/* Compare a NVML driver string ("580.126.09") against the floor. Unreadable
 * versions are NOT treated as too old: some virtualized/WSL stacks leave the
 * string empty while the driver works, and refusing a working machine over a
 * missing cosmetic field would be worse than the risk it guards. */
static int driver_below_floor(const char *ver, unsigned major, unsigned minor) {
    if (!ver || !*ver) return 0;
    unsigned mj = 0, mn = 0;
    if (sscanf(ver, "%u.%u", &mj, &mn) < 1) return 0;
    return mj < major || (mj == major && mn < minor);
}

idletoken_hw_status idletoken_hw_check(const idletoken_resource_report *r,
                                 char *reason, size_t cap) {
    if (!r) return IDLETOKEN_HW_NO_GPU;
    #define SAY(...) do { if (reason && cap) snprintf(reason, cap, __VA_ARGS__); } while (0)

    if (r->cuda_device_count > 1) {
        SAY("Multiple NVIDIA devices were detected. This runtime cannot bind an exact CUDA target.");
        return IDLETOKEN_HW_GPU_UNSUPPORTED;
    }

    /* Apple Silicon: a different stack, so a different floor. Compute
     * capability and driver version below are CUDA concepts and are zero here;
     * running the NVIDIA checks on a Mac would refuse every Mac ever made. */
    if (r->gpu_vendor == IDLETOKEN_GPU_VENDOR_APPLE) {
        if (r->vram_total < IDLETOKEN_MIN_APPLE_WORKING_SET_BYTES) {
            SAY("%s has %.1f GiB available for the GPU. The bundled Metal "
                "backend needs a working set of at least %.0f GiB.",
                r->gpu_name, (double)r->vram_total / 1073741824.0,
                (double)IDLETOKEN_MIN_APPLE_WORKING_SET_BYTES / 1073741824.0);
            return IDLETOKEN_HW_VRAM_TOO_SMALL;
        }
        SAY("%s uses Metal with a unified-memory GPU budget of %.1f GB and meets "
            "the hardware floor.",
            r->gpu_name, (double)r->vram_total / 1073741824.0);
        return IDLETOKEN_HW_OK;   /* SAY is #undef'd once, at the end of the function */
    }

    /* A GPU we recognise as present but have no backend for. Today that is an
     * Intel Mac: Metal answers, but the supported Mac compute path requires
     * Apple Silicon unified memory. Say so instead of failing at load time. */
    if (r->gpu_vendor == IDLETOKEN_GPU_VENDOR_UNKNOWN && r->gpu_name[0] != '\0' &&
        r->cc_major == 0 && r->cc_minor == 0) {
        SAY("The bundled CUDA and Metal backends do not support %s.", r->gpu_name);
        return IDLETOKEN_HW_GPU_UNSUPPORTED;
    }

    if (r->gpu_name[0] == '\0' || (r->cc_major == 0 && r->cc_minor == 0)) {
        SAY("The bundled CUDA and Metal backends found no usable GPU.");
        return IDLETOKEN_HW_NO_GPU;
    }
    bool cuda12 = false;
#if (!defined(__linux__) && !defined(_WIN32)) || defined(__x86_64__) || defined(_M_X64)
    cuda12 = !r->unified_memory && r->gpu_vendor == IDLETOKEN_GPU_VENDOR_NVIDIA &&
             ((r->cc_major == 6 && r->cc_minor <= 1) ||
              (r->cc_major == 7 && r->cc_minor == 0));
#endif
    if (!cuda12 && (r->cc_major < IDLETOKEN_MIN_CC_MAJOR ||
        (r->cc_major == IDLETOKEN_MIN_CC_MAJOR && r->cc_minor < IDLETOKEN_MIN_CC_MINOR))) {
        SAY("%s has unsupported compute capability %u.%u. Use SM 7.5 or newer, "
            "or an SM 6.0, 6.1 or 7.0 card on Windows or Linux x64.",
            r->gpu_name, r->cc_major, r->cc_minor);
        return IDLETOKEN_HW_CC_TOO_LOW;
    }
    const unsigned major = cuda12 ? IDLETOKEN_CUDA12_DRIVER_MAJOR : IDLETOKEN_MIN_DRIVER_MAJOR;
    const unsigned minor = cuda12 ? IDLETOKEN_CUDA12_DRIVER_MINOR : IDLETOKEN_MIN_DRIVER_MINOR;
    if (driver_below_floor(r->driver_version, major, minor)) {
        SAY("NVIDIA driver %s is too old for this CUDA build. Update the driver "
            "to %u.%02u or newer.", r->driver_version, major, minor);
        return IDLETOKEN_HW_DRIVER_TOO_OLD;
    }
    /* CUDA unified hosts report the size of the shared pool as vram_total.
     * Metal has already been checked against its own working-set floor. */
    if (r->vram_total < IDLETOKEN_MIN_VRAM_BYTES) {
        SAY("%s reports %.2f GB of VRAM. The bundled CUDA backend needs at least %.0f GB.",
            r->gpu_name, (double)r->vram_total / 1e9, (double)IDLETOKEN_MIN_VRAM_BYTES / 1e9);
        return IDLETOKEN_HW_VRAM_TOO_SMALL;
    }
    SAY("%s (cc %u.%u, driver %s) meets the hardware floor.",
        r->gpu_name, r->cc_major, r->cc_minor,
        r->driver_version[0] ? r->driver_version : "unknown");
    #undef SAY
    return IDLETOKEN_HW_OK;
}

void idletoken_resource_apply_caps(idletoken_resource_report *r,
                                uint64_t max_vram_bytes,
                                uint64_t max_ram_bytes) {
    if (!r) return;
    if (max_vram_bytes > 0 && r->vram_usable > max_vram_bytes)
        r->vram_usable = max_vram_bytes;
    if (max_ram_bytes > 0 && r->ram_usable > max_ram_bytes)
        r->ram_usable = max_ram_bytes;
}

static void fmt_bytes(uint64_t b, char out[32]) {
    const double GB = 1024.0 * 1024.0 * 1024.0;
    const double MB = 1024.0 * 1024.0;
    if (b >= (uint64_t)GB) snprintf(out, 32, "%.2f GiB", (double)b / GB);
    else if (b >= (uint64_t)MB) snprintf(out, 32, "%.2f MiB", (double)b / MB);
    else snprintf(out, 32, "%llu B", (unsigned long long)b);
}

void idletoken_resource_print(const idletoken_resource_report *r) {
    char vt[32], vu[32], vo[32], rt[32], ru[32], ro[32], da[32];
    fmt_bytes(r->vram_total,      vt);
    fmt_bytes(r->vram_usable,     vu);
    fmt_bytes(r->vram_used_other, vo);
    fmt_bytes(r->ram_total,       rt);
    fmt_bytes(r->ram_usable,      ru);
    fmt_bytes(r->ram_used_other,  ro);
    fmt_bytes(r->disk_avail,      da);

    printf("IdleToken resource probe\n");
    printf("  host:        %s  (%u CPUs)\n", r->hostname, r->cpu_count);
    printf("  gpu:         %s  (cc %u.%u, driver %s)%s\n",
           r->gpu_name, r->cc_major, r->cc_minor,
           r->driver_version[0] ? r->driver_version : "unknown",
           r->unified_memory ? "  [unified memory]" : "");
    if (r->gpu_vendor == IDLETOKEN_GPU_VENDOR_APPLE) {
        printf("  vram total : %s   (Metal recommended working set, unified pool)\n", vt);
        printf("  vram other : %s   (not queryable; already charged to ram other)\n", vo);
        printf("  vram usable: %s   (min(working set, ram usable) - 0.5G Metal workspace)\n", vu);
    } else if (r->unified_memory) {
        printf("  vram total : %s   (aliased to host RAM, unified pool)\n", vt);
        printf("  vram other : %s\n", vo);
        printf("  vram usable: %s   (= ram_usable on unified-memory hosts)\n", vu);
    } else {
        printf("  vram total : %s\n", vt);
        printf("  vram other : %s\n", vo);
        printf("  vram usable: %s   (after 1.0G safety + 1.5G workspace)\n", vu);
    }
    printf("  ram total  : %s\n", rt);
    printf("  ram other  : %s\n", ro);
    printf("  ram usable : %s   (after 4.0G safety)\n", ru);
    printf("  disk avail : %s\n", da);
}

/* Emit `s` as a JSON string literal (with surrounding quotes), escaping the
 * characters JSON requires. Keeps the client's parser happy on odd hostnames. */
static void json_str(const char *s) {
    putchar('"');
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        switch (*p) {
            case '"':  fputs("\\\"", stdout); break;
            case '\\': fputs("\\\\", stdout); break;
            case '\n': fputs("\\n", stdout);  break;
            case '\r': fputs("\\r", stdout);  break;
            case '\t': fputs("\\t", stdout);  break;
            default:
                if (*p < 0x20) printf("\\u%04x", *p);
                else putchar(*p);
        }
    }
    putchar('"');
}

/* Stable local admission key. Do not include the hostname, serial numbers,
 * free memory, user limits, disk path or an installation identity. A new plan
 * must see the current availability even if this key has not changed. */
static void inventory_text(idletoken_sha256_ctx *h, const char *s) {
    idletoken_sha256_update(h, s, strlen(s) + 1);
}

/* A product family distinguishes CPUs with the same ISA and thread count.
 * Never sample a current frequency, a serial, or the executing core on a
 * heterogeneous CPU. Use a distinct unknown tag if the OS hides the family. */
static void inventory_cpu_family(idletoken_sha256_ctx *h) {
    char product[64] = "unknown-cpu-family";
#if defined(__APPLE__) && defined(__aarch64__)
    uint32_t family = 0;
    size_t size = sizeof family;
    if (!sysctlbyname("hw.cpufamily", &family, &size, NULL, 0) &&
        size == sizeof family && family)
        snprintf(product, sizeof product, "apple-%08x", (unsigned)family);
#elif defined(__linux__) && defined(__aarch64__)
    /* MIDR_EL1 exposes implementer, variant, architecture, part and revision.
     * CPU 0 is fixed even if the current thread migrates between core types. */
    FILE *midr = fopen("/sys/devices/system/cpu/cpu0/regs/identification/midr_el1", "r");
    if (midr) {
        unsigned long long family;
        char extra;
        if (fscanf(midr, "%18llx %c", &family, &extra) == 1 && family && family <= UINT32_MAX)
            snprintf(product, sizeof product, "arm-%08x", (unsigned)family);
        fclose(midr);
    }
#elif defined(__x86_64__) && !defined(_MSC_VER) && (defined(__GNUC__) || defined(__clang__))
    unsigned int max_leaf, vendor_b, vendor_c, vendor_d, version, b, c, d;
    if (__get_cpuid(0, &max_leaf, &vendor_b, &vendor_c, &vendor_d) && max_leaf >= 1 &&
        __get_cpuid(1, &version, &b, &c, &d) && version)
        snprintf(product, sizeof product, "x86-%08x%08x%08x-%08x",
                 vendor_b, vendor_d, vendor_c, version);
#elif defined(_M_X64) && defined(_MSC_VER)
    int vendor[4], model[4];
    __cpuid(vendor, 0);
    if (vendor[0] >= 1) {
        __cpuid(model, 1);
        if (model[0])
            snprintf(product, sizeof product, "x86-%08x%08x%08x-%08x",
                     (unsigned)vendor[1], (unsigned)vendor[3], (unsigned)vendor[2],
                     (unsigned)model[0]);
    }
#endif
    inventory_text(h, product);
}

static const char *inventory_os(void) {
#ifdef _WIN32
    return "windows";
#elif defined(__linux__)
    return "linux";
#elif defined(__APPLE__)
    return "macos";
#else
    return "unknown";
#endif
}

int idletoken_inventory(const idletoken_resource_report *r, idletoken_device_inventory *v) {
    if (!r || !v) return -1;
    memset(v, 0, sizeof *v);
#if defined(__APPLE__)
    v->abi = "darwin";
#elif defined(_MSC_VER)
    v->abi = "msvc";
#elif defined(__GLIBC__) || defined(__MINGW32__)
    v->abi = "gnu";
#elif defined(__linux__)
    v->abi = "musl";
#else
    v->abi = "unknown";
#endif
#if defined(__x86_64__) || defined(_M_X64)
    v->arch = "x64";
    v->isa[v->isa_count++] = "sse2";
  #if defined(__x86_64__) && !defined(_MSC_VER) && (defined(__GNUC__) || defined(__clang__))
    /* Do not require a compiler-specific __cpu_model runtime. Check OSXSAVE
     * before executing XGETBV, then require every register class the kernel
     * must save. CPUID alone can falsely advertise usable AVX inside a VM. */
    unsigned int a, b, c, d;
    const unsigned int avx = bit_XSAVE | bit_OSXSAVE | bit_AVX;
    if (__get_cpuid(1, &a, &b, &c, &d) && (c & avx) == avx) {
        unsigned int xcr0, hi;
        __asm__ volatile ("xgetbv" : "=a"(xcr0), "=d"(hi) : "c"(0));
        (void)hi;
        if ((xcr0 & 6u) == 6u) {
            const int fma = (c & bit_FMA) != 0;
            const int ext = __get_cpuid_count(7, 0, &a, &b, &c, &d);
            v->isa[v->isa_count++] = "avx";
            if (ext && (b & bit_AVX2)) v->isa[v->isa_count++] = "avx2";
            if (fma) v->isa[v->isa_count++] = "fma";
            if (ext && (b & bit_AVX512F) && (xcr0 & 0xe6u) == 0xe6u)
                v->isa[v->isa_count++] = "avx512f";
        }
    }
  #endif
#elif defined(__aarch64__) || defined(_M_ARM64)
    v->arch = "arm64";
  #if defined(__APPLE__)
    v->isa[v->isa_count++] = "neon";
    int dot = 0;
    size_t size = sizeof dot;
    if (!sysctlbyname("hw.optional.arm.FEAT_DotProd", &dot, &size, NULL, 0) && dot)
        v->isa[v->isa_count++] = "dotprod";
  #elif defined(__linux__)
    const unsigned long caps = getauxval(AT_HWCAP);
    if (caps & HWCAP_ASIMD) v->isa[v->isa_count++] = "neon";
    #ifdef HWCAP_ASIMDDP
    if (caps & HWCAP_ASIMDDP) v->isa[v->isa_count++] = "dotprod";
    #endif
  #elif defined(_WIN32) && defined(PF_ARM_NEON_INSTRUCTIONS_AVAILABLE)
    if (IsProcessorFeaturePresent(PF_ARM_NEON_INSTRUCTIONS_AVAILABLE))
        v->isa[v->isa_count++] = "neon";
  #endif
#else
    v->arch = "unknown";
#endif
    if (r->cpu_count && r->ram_total) {
        idletoken_compute_target *cpu = &v->devices[v->count++];
        cpu->target_id = "cpu0";
        cpu->kind = cpu->api = "cpu";
        cpu->vendor = "generic";
        cpu->driver = "";
        cpu->memory_pool = "host";
        cpu->memory_bytes = r->ram_total;
        cpu->usable_bytes = r->ram_usable;
        snprintf(cpu->architecture, sizeof cpu->architecture, "%s", v->arch);
    }
    const int cuda = r->gpu_vendor == IDLETOKEN_GPU_VENDOR_NVIDIA && r->cuda_device_count <= 1 &&
                     r->cc_major && r->cc_minor <= 9;
    const int metal = r->gpu_vendor == IDLETOKEN_GPU_VENDOR_APPLE && r->unified_memory;
    if (r->gpu_name[0] && r->vram_total && (cuda || metal)) {
        idletoken_compute_target *gpu = &v->devices[v->count++];
        gpu->target_id = cuda ? "cuda0" : "metal0";
        gpu->api = cuda ? "cuda" : "metal";
        gpu->vendor = cuda ? "nvidia" : "apple";
        gpu->kind = r->unified_memory ? "unified" : "discrete";
        gpu->driver = r->driver_version;
        gpu->memory_pool = r->unified_memory ? "host" : "gpu0";
        gpu->memory_bytes = r->vram_total;
        gpu->usable_bytes = r->vram_usable;
        if (r->unified_memory && gpu->usable_bytes > r->ram_usable)
            gpu->usable_bytes = r->ram_usable;
        if (cuda) snprintf(gpu->architecture, sizeof gpu->architecture,
                           "sm_%u", r->cc_major * 10u + r->cc_minor);
        else snprintf(gpu->architecture, sizeof gpu->architecture, "apple7");
    }
    idletoken_sha256_ctx h;
    uint8_t digest[32];
    idletoken_sha256_init(&h);
    inventory_text(&h, "idletoken-device-v2");
    inventory_text(&h, inventory_os());
    inventory_text(&h, v->abi);
    inventory_text(&h, v->arch);
    inventory_cpu_family(&h);
    inventory_text(&h, r->gpu_name);
    if (metal) {
        inventory_text(&h, "metal-macos-build");
        inventory_text(&h, r->metal_build);
    }
    idletoken_sha256_update(&h, &r->cpu_count, sizeof r->cpu_count);
    /* An unavailable reading is encoded as zero, never substituted from a
     * nominal board model. The clock is the reported maximum, not a sample. */
    idletoken_sha256_update(&h, &r->memory_bus_bits, sizeof r->memory_bus_bits);
    idletoken_sha256_update(&h, &r->memory_clock_max_mhz, sizeof r->memory_clock_max_mhz);
    for (size_t i = 0; i < v->isa_count; ++i) inventory_text(&h, v->isa[i]);
    for (size_t i = 0; i < v->count; ++i) {
        const idletoken_compute_target *d = &v->devices[i];
        inventory_text(&h, d->target_id);
        inventory_text(&h, d->kind);
        inventory_text(&h, d->api);
        inventory_text(&h, d->vendor);
        inventory_text(&h, d->architecture);
        inventory_text(&h, d->driver);
        inventory_text(&h, d->memory_pool);
        idletoken_sha256_update(&h, &d->memory_bytes, sizeof d->memory_bytes);
    }
    idletoken_sha256_final(&h, digest);
    for (size_t i = 0; i < sizeof digest; ++i)
        snprintf(v->fingerprint + 2 * i, 3, "%02x", digest[i]);
    return 0;
}

static void print_inventory(const idletoken_resource_report *r) {
    idletoken_device_inventory v;
    if (idletoken_inventory(r, &v)) return;
    printf(",\"inventory\":{\"schema\":2,\"fingerprint\":\"%s\",\"arch\":\"%s\","
           "\"abi\":\"%s\",\"isa\":[", v.fingerprint, v.arch, v.abi);
    for (size_t i = 0; i < v.isa_count; ++i) {
        if (i) putchar(',');
        json_str(v.isa[i]);
    }
    fputs("],\"devices\":[", stdout);
    for (size_t i = 0; i < v.count; ++i) {
        const idletoken_compute_target *d = &v.devices[i];
        if (i) putchar(',');
        printf("{\"targetId\":\"%s\",\"kind\":\"%s\",\"api\":\"%s\","
               "\"vendor\":\"%s\",\"architecture\":\"%s\",\"memoryPool\":\"%s\","
               "\"memoryBytes\":%llu,\"usableBytes\":%llu,\"driver\":",
               d->target_id, d->kind, d->api, d->vendor, d->architecture, d->memory_pool,
               (unsigned long long)d->memory_bytes, (unsigned long long)d->usable_bytes);
        json_str(d->driver);
        putchar('}');
    }
    putchar(']');
    if (r->gpu_vendor == IDLETOKEN_GPU_VENDOR_APPLE && r->unified_memory)
        printf(",\"metalBuildKnown\":%s",
               r->driver_version[0] && r->metal_build[0] ? "true" : "false");
    putchar('}');
}

void idletoken_resource_print_json(const idletoken_resource_report *r) {
    fputs("{\"hostname\":", stdout);       json_str(r->hostname);
    fputs(",\"os\":", stdout);
    json_str(inventory_os());
    fputs(",\"cpu_count\":", stdout);      printf("%u", r->cpu_count);
    fputs(",\"gpu_name\":", stdout);       json_str(r->gpu_name);
    /* Which GPU stack, so the client can label the node and pick the right
     * "what you need" sentence without parsing gpu_name. */
    fputs(",\"gpu_vendor\":", stdout);
    json_str(r->gpu_vendor == IDLETOKEN_GPU_VENDOR_NVIDIA ? "nvidia" :
             r->gpu_vendor == IDLETOKEN_GPU_VENDOR_APPLE  ? "apple"  : "unknown");
    printf(",\"cc_major\":%u,\"cc_minor\":%u", r->cc_major, r->cc_minor);
    printf(",\"cuda_device_count\":%u", r->cuda_device_count);
    printf(",\"memory_bus_bits\":%u,\"memory_clock_max_mhz\":%u",
           r->memory_bus_bits, r->memory_clock_max_mhz);
    fputs(",\"driver_version\":", stdout); json_str(r->driver_version);
    {   /* Verdict travels with the numbers so the client can gate the UI on a
         * code instead of re-deriving the rule in TypeScript. */
        char why[256] = "";
        idletoken_hw_status hw = idletoken_hw_check(r, why, sizeof(why));
        printf(",\"hw_status\":%d", (int)hw);
        fputs(",\"hw_reason\":", stdout); json_str(why);
    }
    printf(",\"unified_memory\":%s", r->unified_memory ? "true" : "false");
    printf(",\"vram_total\":%llu,\"vram_used_other\":%llu,\"vram_usable\":%llu",
           (unsigned long long)r->vram_total,
           (unsigned long long)r->vram_used_other,
           (unsigned long long)r->vram_usable);
    printf(",\"ram_total\":%llu,\"ram_used_other\":%llu,\"ram_usable\":%llu",
           (unsigned long long)r->ram_total,
           (unsigned long long)r->ram_used_other,
           (unsigned long long)r->ram_usable);
    /* This is deliberately separate from ram_usable. Ordinary allocations may
     * use the latter, while Windows CUDA host buffers hit WDDM's per-process
     * NON-LOCAL budget first. The client uses this field only for MoE expert
     * capacity and applies it per node before pooling a cluster. */
    printf(",\"ram_expert_usable\":%llu",
           (unsigned long long)idletoken_ram_expert_usable(
               r->ram_total, r->ram_usable, r->ram_pinnable,
#ifdef _WIN32
               true,
#else
               false,
#endif
               r->unified_memory));
    printf(",\"ram_expert_measured\":%s", r->ram_pinnable > 0 ? "true" : "false");
    printf(",\"disk_avail\":%llu", (unsigned long long)r->disk_avail);
    print_inventory(r);
    fputs("}\n", stdout);
}
