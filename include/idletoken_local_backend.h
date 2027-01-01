/* Local launch admission shared by the desktop coordinator entry points. */
#ifndef IDLETOKEN_LOCAL_BACKEND_H
#define IDLETOKEN_LOCAL_BACKEND_H

#include "idletoken_device.h"
#include "idletoken_local_sidecar.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline int idletoken_read_budget(const char **s, char end, uint64_t *out) {
    if (**s < '0' || **s > '9') return -1;
    char *tail;
    errno = 0;
    unsigned long long n = strtoull(*s, &tail, 10);
    if (errno || *tail != end || n > UINT64_MAX) return -1;
    *s = tail + (end != 0);
    *out = (uint64_t)n;
    return 0;
}

/* A signed hostApi=2 plan supplies target,digest,features,gpuBytes,ramBytes.
 * No fields come from HTTP or a customizable adapter command. Reprobe before
 * loading and check the exact target, pool topology and current availability.
 * Only the wire representation uses 0 for a non-existent pool. */
static inline int idletoken_bind_target(idletoken_local_package *p,
                                        const idletoken_resource_report *report,
                                        const char *binding) {
    static const char *const features[] = {
        "[\"text\"]", "[\"text\",\"tools\"]",
        "[\"text\",\"vision\"]", "[\"text\",\"tools\",\"vision\"]"
    };
    idletoken_device_inventory inv;
    if (!binding || !p->program_sha256[0] || !p->configuration_sha256[0] ||
        !report->cpu_count || !report->ram_total || idletoken_inventory(report, &inv))
        return -1;
    const size_t len = strcspn(binding, ",");
    if (!len || len >= sizeof p->target || binding[len] != ',') return -1;
    const char *cursor = binding + len + 1;
    if (strncmp(cursor, inv.fingerprint, 64) || cursor[64] != ',') return -1;
    cursor += 65;
    uint64_t mask, gpu, ram;
    if (idletoken_read_budget(&cursor, ',', &mask) || mask > 3 ||
        idletoken_read_budget(&cursor, ',', &gpu) ||
        idletoken_read_budget(&cursor, 0, &ram)) return -1;
    for (size_t i = 0; i < inv.count; ++i) {
        const idletoken_compute_target *d = &inv.devices[i];
        if (strlen(d->target_id) != len || memcmp(binding, d->target_id, len)) continue;
        if (!strcmp(d->kind, "cpu")) {
            if (gpu || !ram || ram > d->usable_bytes) return -1;
        } else if (!gpu || gpu > d->usable_bytes || ram > report->ram_usable ||
                   (!strcmp(d->memory_pool, "host") && ram)) return -1;
        snprintf(p->target, sizeof p->target, "%s", d->target_id);
        memcpy(p->device_sha256, inv.fingerprint, sizeof p->device_sha256);
        snprintf(p->features, sizeof p->features, "%s", features[mask]);
        return 0;
    }
    return -1;
}

#endif
