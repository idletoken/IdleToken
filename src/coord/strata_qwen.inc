/* Windows-only, preinstalled native Strata profiles. The generated pin binds
 * the interpreter, modules, engine, runtime libraries and model inventory to
 * this coordinator. A general purpose GGUF file is never routed here by name. */
#if defined(_WIN32) && defined(IDLETOKEN_QWEN_RUNTIME_SHA)
static const idletoken_model_spec qwen_profiles[] = {
    {.id = "qwen4-35b-a3b", .label = "Qwen4-35B-A3B", .available = 1,
     .backend = IDLETOKEN_BACKEND_LLAMACPP, .deployment = IDLETOKEN_DEPLOY_SINGLE_NODE,
     .n_layers = 40, .n_embd = 2048, .n_vocab = 248320, .hc_streams = 1,
     .ctx_max = 8192, .default_gguf = "Qwen4-35B-A3B-Compact-v2-dense.gguf"},
    {.id = "qwen3.8-flash-next", .label = "Qwen3.8-Flash-Next", .available = 1,
     .backend = IDLETOKEN_BACKEND_LLAMACPP, .deployment = IDLETOKEN_DEPLOY_SINGLE_NODE,
     .n_layers = 48, .n_embd = 2560, .n_vocab = 248320, .hc_streams = 1,
     .ctx_max = 8192, .default_gguf = "Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf"},
};

/* Unlisted modules, DLLs and directory junctions must not change imports. */
static int qwen_file_count(const char *root, int depth) {
    char path[1024];
    if (depth > 32 || strlen(root) + MAX_PATH + 2 >= sizeof path) return -1;
    snprintf(path, sizeof path, "%s\\*", root);
    WIN32_FIND_DATAA f;
    HANDLE h = FindFirstFileA(path, &f);
    if (h == INVALID_HANDLE_VALUE) return -1;
    int total = 0;
    do {
        if (!strcmp(f.cFileName, ".") || !strcmp(f.cFileName, "..")) continue;
        if (f.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) { total = -1; break; }
        if (f.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            snprintf(path, sizeof path, "%s\\%s", root, f.cFileName);
            int n = qwen_file_count(path, depth + 1);
            if (n < 0) { total = -1; break; }
            total += n;
        } else ++total;
    } while (FindNextFileA(h, &f));
    if (GetLastError() != ERROR_NO_MORE_FILES) total = -1;
    FindClose(h);
    return total;
}

static int qwen_verified_runtime(char *launcher, size_t cap) {
    char root[MAX_PATH], path[1024], row[1024];
    DWORD n = GetModuleFileNameA(NULL, root, sizeof root);
    if (!n || n >= sizeof root) return 0;
    char *slash = strrchr(root, '\\');
    if (!slash || (size_t)(slash-root) + sizeof("\\strata-qwen") >= sizeof root) return 0;
    strcpy(slash, "\\strata-qwen");
    DWORD attrs = GetFileAttributesA(root);
    if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_REPARSE_POINT)) return 0;
    snprintf(path, sizeof path, "%s\\runtime.sha256", root);
    if (!coord_file_matches(path, IDLETOKEN_QWEN_RUNTIME_SHA)) return 0;
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0;
    int verified = 0, ok = 1;
    while (fgets(row, sizeof row, fp)) {
        size_t len = strlen(row);
        if (len < 68 || row[len-1] != '\n' || row[64] != ' ' || row[65] != ' ') {
            ok = 0; break;
        }
        row[len-1] = row[64] = 0;
        const char *name = row + 66;
        if (name[0] == '/' || strpbrk(name, ":\\") || strstr(name, "../") ||
            strlen(name) + strlen(root) + 2 >= sizeof path) { ok = 0; break; }
        snprintf(path, sizeof path, "%s\\%s", root, name);
        if (!coord_file_matches(path, row)) {
            fprintf(stderr, "coord: Qwen package mismatch: %s\n", name);
            ok = 0; break;
        }
        ++verified;
    }
    ok = ok && !ferror(fp) && verified && qwen_file_count(root, 0) == verified + 1;
    fclose(fp);
    int len = snprintf(launcher, cap, "%s\\python.exe", root);
    return ok && len > 0 && (size_t)len < cap;
}
#endif

static int run_strata_qwen(const char *primary, const char *quant, int port, const char *bind,
                           const char *token, int max_decode, long vram_mb, long ram_mb) {
#if defined(_WIN32) && defined(IDLETOKEN_QWEN_RUNTIME_SHA)
    const char *leaf = strrchr(primary, '\\'), *fwd = strrchr(primary, '/');
    if (fwd && (!leaf || fwd > leaf)) leaf = fwd;
    if (!leaf || primary[1] != ':' || (primary[2] != '\\' && primary[2] != '/') ||
        strpbrk(primary, "\"\r\n")) return 2;
    const char *tiers[] = {"Compact-v2", "Q2_0"};
    int index = -1;
    for (int i = 0; i < 2; ++i) {
        if (!strcmp(g_strata.qwen_model, qwen_profiles[i].id) &&
            !strcmp(leaf + 1, qwen_profiles[i].default_gguf)) index = i;
    }
    if (index < 0 || (quant && quant[0] && strcmp(quant, tiers[index]))) {
        fprintf(stderr, "coord: wrong model or quantization for this Qwen profile\n");
        return 2;
    }
    /* Strata sizes its expert cache dynamically against the actual GPU. Do
     * not pretend it can enforce llama.cpp-specific slider limits. */
    idletoken_resource_report rep;
    if (idletoken_resource_probe(&rep, NULL) || rep.unified_memory ||
        rep.gpu_vendor != IDLETOKEN_GPU_VENDOR_NVIDIA ||
        rep.vram_usable < 10ull << 30 || rep.ram_usable < (index ? 16ull : 8ull) << 30 ||
        (vram_mb && ((uint64_t)vram_mb << 20) < rep.vram_usable) ||
        (ram_mb && ((uint64_t)ram_mb << 20) < rep.ram_usable)) {
        fprintf(stderr, "coord: insufficient usable host/GPU memory or incompatible caps for native Qwen\n");
        return 3;
    }
    char launcher[1024];
    if (!qwen_verified_runtime(launcher, sizeof launcher)) {
        fprintf(stderr, "coord: missing or unverified Qwen runtime, refusing to start\n");
        return 3;
    }
    g_model = &qwen_profiles[index];
    g_quant = tiers[index];
    g_llama_slots = 1;
    g_ctx_display = 8192;
    g_llama_gpu_only = 0;
    g_max_decode = max_decode;
    idletoken_node_mem me = {0};
    snprintf(me.label, sizeof me.label, "this machine");
    me.backend = IDLETOKEN_NODE_BACKEND_CUDA;
    me.vram_usable = rep.vram_usable;
    me.ram_usable = rep.ram_usable;
    fprintf(stderr, "coord: native Strata Qwen %s %s, %s text, 8192 tokens, one slot\n",
            g_model->id, g_quant, strata_local_only() ? "loopback-only" : "shared");
    return run_llamacpp_mode(launcher, primary, port, bind, token, 8192, NULL, NULL, 0,
                             NULL, 0, NULL, 0, &me, 1, 0);
#else
    (void)primary; (void)quant; (void)port; (void)bind; (void)token; (void)max_decode;
    (void)vram_mb; (void)ram_mb;
    fprintf(stderr, "coord: this build has no pinned Windows Strata Qwen runtime\n");
    return 2;
#endif
}
