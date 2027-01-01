        idletoken_resource_report rep;
        char reason[256] = "";
        int probe = idletoken_resource_probe(&rep, NULL);
        if (!local_target && (probe ||
            idletoken_hw_check(&rep, reason, sizeof(reason)) != IDLETOKEN_HW_OK)) {
            fprintf(stderr, "idletoken-coord: refuse: local device unavailable %s\n", reason);
            return 3;
        }
        idletoken_resource_apply_caps(&rep, (uint64_t)max_vram_mb << 20, (uint64_t)max_ram_mb << 20);
        if (local_target && (local_cc || !getenv("IDLETOKEN_LOCAL_REQUEST") || !*getenv("IDLETOKEN_LOCAL_REQUEST") ||
                             idletoken_bind_target(p, &rep, local_target))) {
            fprintf(stderr, "idletoken-coord: refuse: [DEVICE_CHANGED] local target or budget changed\n");
            return 3;
        }
        /* A new desktop owns this value. Neither its CLI nor a plan can
         * opt out of the check. Old unmanaged v1 and signed extension
         * protocols retain their existing admissions and ready receipts. */
        const char *review = getenv("IDLETOKEN_LOCAL_REVIEW");
        const int managed = getenv("IDLETOKEN_COORDINATOR_LOCK") ||
                            (getenv("IDLETOKEN_INSTANCE") && getenv("IDLETOKEN_DESKTOP_CONTROL"));
        const char *component = getenv("IDLETOKEN_COMPONENT");
        if (managed && !!local_program != !!(component && *component)) {
            fprintf(stderr, "idletoken-coord: refuse: inconsistent local adapter protocol\n");
            return 2;
        }
        if (review || (managed && !local_program)) {
            const char *hex = "0123456789abcdef";
            if (!review || local_program || !local_cc || strlen(review) != 131 ||
                strspn(review, hex) != 64 || review[64] != ':' ||
                (review[65] != '0' && review[65] != '1') || review[66] != ':' ||
                strspn(review + 67, hex) != 64) {
                fprintf(stderr, "idletoken-coord: refuse: invalid local plan binding\n");
                return 2;
            }
            idletoken_device_inventory inventory;
            if (idletoken_inventory(&rep, &inventory) ||
                memcmp(inventory.fingerprint, review, 64)) {
                fprintf(stderr, "idletoken-coord: refuse: [DEVICE_CHANGED] local device changed\n");
                return 3;
            }
            memcpy(p->review_sha256, review + 67, sizeof p->review_sha256);
        }
        g_local_api_port = atoi(api_bind + 10);
