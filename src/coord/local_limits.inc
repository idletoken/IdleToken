        snprintf(p->entry, sizeof(p->entry), "%s", local_entry);
        snprintf(p->key, sizeof(p->key), "%s", local_package);
        snprintf(p->model, sizeof(p->model), "%s", model_id);
        snprintf(p->quant, sizeof(p->quant), "%s", quant);
        snprintf(p->vram, sizeof(p->vram), "%llu", (unsigned long long)rep.vram_usable);
        snprintf(p->ram, sizeof(p->ram), "%llu", (unsigned long long)rep.ram_usable);
        snprintf(p->unified, sizeof(p->unified), "%d", (int)rep.unified_memory);
        snprintf(p->cc, sizeof(p->cc), "%d", rep.cc_major * 10 + rep.cc_minor);
        if (local_cc && strcmp(local_cc, p->cc)) {
            fprintf(stderr, "idletoken-coord: refuse: [DEVICE_CHANGED] refresh the local device plan\n");
            return 3;
        }
        snprintf(p->vram_total, sizeof p->vram_total, "%llu", (unsigned long long)rep.vram_total);
        snprintf(p->ram_total, sizeof p->ram_total, "%llu", (unsigned long long)rep.ram_total);
        snprintf(p->max_vram_mb, sizeof p->max_vram_mb, "%ld", max_vram_mb);
        snprintf(p->max_ram_mb, sizeof p->max_ram_mb, "%ld", max_ram_mb);
        snprintf(p->disk_avail, sizeof p->disk_avail, "%llu", (unsigned long long)rep.disk_avail);
