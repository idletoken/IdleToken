        unsigned long shape[7] = {0};
        const char *cursor = local_shape;
        /* An independently signed planner may own all architecture-specific
         * facts. In that case the coordinator only needs the exact ceiling. */
        const int native_shape = cursor && !strncmp(cursor, "native,", 7);
        if (native_shape) cursor += 7;
        for (unsigned i = native_shape ? 6 : 0; i < 7; ++i) {
            size_t digits = cursor ? strspn(cursor, "0123456789") : 0;
            if (!digits || digits > 9 || cursor[digits] != (i == 6 ? '\0' : ',')) {
                fprintf(stderr, "idletoken-coord: refuse: invalid local model descriptor\n");
                return 2;
            }
            shape[i] = strtoul(cursor, NULL, 10);
            cursor += digits + 1;
        }
        const char *safe = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ-_.";
        idletoken_local_package *p = &g_local_package;
        if (native_shape || local_target || local_program || local_configuration) {
            const char *hex = "0123456789abcdef";
            if (!local_program || !local_configuration || strlen(local_program) != 64 ||
                strlen(local_configuration) != 64 || strspn(local_program, hex) != 64 ||
                strspn(local_configuration, hex) != 64) {
                fprintf(stderr, "idletoken-coord: refuse: invalid local program or configuration\n");
                return 2;
            }
            memcpy(p->program_sha256, local_program, 65);
            memcpy(p->configuration_sha256, local_configuration, 65);
        }
        if (!model_id || !*model_id || strlen(model_id) >= sizeof(p->model) ||
            strspn(model_id, safe) != strlen(model_id) ||
            (!native_shape && (!shape[0] || !shape[1] || !shape[2] || !shape[3])) ||
            shape[0] > UINT16_MAX || shape[3] > UINT8_MAX || shape[4] > UINT16_MAX ||
            shape[5] > shape[4] || shape[6] > 1048576 || !shape[6]) {
            fprintf(stderr, "idletoken-coord: refuse: invalid local model identity\n");
            return 2;
        }
