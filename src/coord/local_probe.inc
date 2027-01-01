    if (argc > 1 && !strcmp(argv[1], "--probe-json")) {
        uint64_t vram = 0, ram = 0;
        int seen_vram = 0, seen_ram = 0;
        for (int i = 2; i < argc; i += 2) {
            int mb = i + 1 < argc ? local_decimal(argv[i+1]) : -1;
            if (mb < 0) return 2;
            if (!strcmp(argv[i], "--max-vram-mb") && !seen_vram) {
                seen_vram = 1;
                vram = (uint64_t)mb << 20;
            } else if (!strcmp(argv[i], "--max-ram-mb") && !seen_ram) {
                seen_ram = 1;
                ram = (uint64_t)mb << 20;
            } else return 2;
        }
        idletoken_resource_report rep = {0};
        idletoken_resource_probe(&rep, NULL);
        idletoken_resource_apply_caps(&rep, vram, ram);
        idletoken_resource_print_json(&rep);
        char why[256];
        return idletoken_hw_check(&rep, why, sizeof why) == IDLETOKEN_HW_OK ? 0 : 2;
    }
