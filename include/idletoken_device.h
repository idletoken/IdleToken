/* The local host's discoverable compute targets. A device is addressed by
 * target_id, never by its CUDA capability, an OS handle or a remote identity.
 * The current probe exposes an accelerator only when uniquely addressable.
 * A shared memory_pool means overlapping budgets, never additive memory. */
#ifndef IDLETOKEN_DEVICE_H
#define IDLETOKEN_DEVICE_H

#include "idletoken_resource.h"

typedef struct {
    const char *target_id, *kind, *api, *vendor, *driver, *memory_pool;
    char architecture[48];
    uint64_t memory_bytes, usable_bytes;
} idletoken_compute_target;

typedef struct {
    const char *arch, *abi;
    const char *isa[8];
    size_t isa_count, count;
    idletoken_compute_target devices[2]; /* host processor and one accelerator */
    char fingerprint[65];
} idletoken_device_inventory;

/* Returns zero on success. Strings may reference fields of the source report.
 * Free bytes, storage, user limits and host names do not enter the fingerprint. */
int idletoken_inventory(const idletoken_resource_report *report,
                        idletoken_device_inventory *inventory);

#endif
