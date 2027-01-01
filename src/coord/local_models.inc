/* Read capabilities from the running sidecar only when an integration asks
 * for them. Never expose its local path, template or other process details.
 * Missing properties mean unknown, not an optimistic capability claim. */
static int coord_property_bool(const char *json, size_t len, const char *group, const char *key) {
    const char *obj = idletoken_json_obj_get(json, len, group);
    long n = obj ? idletoken_json_value_len(obj, json + len) : 0;
    const char *v = n > 0 ? idletoken_json_obj_get(obj, (size_t)n, key) : NULL;
    long vl = v ? idletoken_json_value_len(v, obj + n) : 0;
    if (vl == 4 && !memcmp(v, "true", 4)) return 1;
    if (vl == 5 && !memcmp(v, "false", 5)) return 0;
    return -1;
}


static int local_models(char *body, size_t cap, unsigned ctx_size,
                        int ready, const char *endpoint) {
    /* The fixed local alias is scoped to explicit integration paths.
     * Plain /v1/models still returns exactly the loaded model. */
    int tools = -1, vision = -1, reported_ctx = 0;
    idletoken_llama_conn conn;
    if (ready &&
        !idletoken_llama_http_open(endpoint, "GET",
                                   "/props", NULL, 0, 1200, &conn)) {
        size_t len = 0;
        char *props = conn.status == 200 ?
            idletoken_llama_http_read_all(&conn, &len, 1024u * 1024u) : NULL;
        idletoken_llama_http_close(&conn);
        if (props) {
            const char *settings = idletoken_json_obj_get(props, len, "default_generation_settings");
            long sl = settings ? idletoken_json_value_len(settings, props + len) : 0;
            if (sl > 0) reported_ctx = coord_json_top_int(settings, (size_t)sl, "n_ctx", 0);
            int input = coord_property_bool(props, len, "chat_template_caps", "supports_tools");
            int output = coord_property_bool(props, len, "chat_template_caps", "supports_tool_calls");
            if (input >= 0 && output >= 0) tools = input && output;
            vision = coord_property_bool(props, len, "modalities", "vision");
            free(props);
        }
    }
    return snprintf(body, cap,
        "{\"object\":\"list\",\"data\":[{\"id\":\"idletoken-local\",\"object\":\"model\","
        "\"created\":%lld,\"owned_by\":\"idletoken\",\"maps_to\":\"%s\","
        "\"context_length\":%u,\"reported_context_length\":%d,\"vision\":%s,\"tools\":%s}]}",
        (long long)g_stats.started_at, coord_model()->id, ctx_size, reported_ctx,
        vision < 0 ? "null" : vision ? "true" : "false",
        tools < 0 ? "null" : tools ? "true" : "false");
}
