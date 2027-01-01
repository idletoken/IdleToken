static char *llama_anthropic_upstream_body(const idletoken_http_req *req,
                                          int want_stream, size_t *uplen) {
    size_t alen = 0;
    char *aup = idletoken_anthropic_to_openai((const char *)req->body,
                                              req->body_len, want_stream,
                                              g_max_decode, &alen);
    char *up = aup ? llama_openai_upstream_body(aup, alen, 0, 0, uplen) : NULL;
    free(aup);
    return up;
}

static void llama_count_tokens_route(int conn_fd, const idletoken_http_req *req) {
    if (llama_gate_ready(conn_fd) != 0) return;
    size_t uplen = 0;
    char *up = llama_anthropic_upstream_body(req, 0, &uplen);
    if (!up) {
        idletoken_http_send_error(conn_fd, 400, "missing or empty 'messages'/'content'");
        return;
    }
    char err[200];
    int bad = 0;
    int n = llama_prompt_token_count(conn_fd, NULL, up, uplen, &bad, err, sizeof(err));
    free(up);
    if (n == -2) return;
    if (n < 0) {
        llama_error_json(conn_fd, bad ? 400 : 503, "api_error", err);
        return;
    }
    char body[64];
    int bl = snprintf(body, sizeof(body), "{\"input_tokens\":%d}", n);
    idletoken_http_send_json(conn_fd, 200, body, (size_t)bl);
}

static int llama_cached_prompt_tokens(const char *json, size_t len) {
    int v = extract_int_field(json, len, "cached_tokens", -1);
    if (v < 0) v = extract_int_field(json, len, "cache_n", -1);
    return v;
}

/* Say it once per process, not once per request: a version of the engine that
 * stopped reporting the field would otherwise bury every other line in the log,
 * and the operator only needs to learn it once. The unguarded read is
 * deliberate — two threads racing here costs one duplicate line. */
static void llama_warn_no_cache_field(void) {
    static int said;
    if (said) return;
    said = 1;
    fprintf(stderr,
            "coord: llama-relay: the engine reported neither usage."
            "prompt_tokens_details.cached_tokens nor timings.cache_n — "
            "reporting cache_hit=false for this and later requests. "
            "Prefix reuse is unknown.\n");
}

/* Serving counters, shared with the cluster path's bookkeeping (same fields,
 * same EWMA half-life). tok_per_s comes from the engine's own timings when it
 * reports them. `cached` is llama_cached_prompt_tokens' result (<=0 = no hit). */
static void llama_account(int n_input, int n_output, double tok_per_s,
                          long long t0_ms, int cached, double prefill_tps) {
    double dt = (double)(now_ms() - t0_ms);
    pthread_mutex_lock(&g_stats_mu);
    g_stats.requests++;
    if (n_input  > 0) g_stats.in_tokens  += (uint64_t)n_input;
    if (n_output > 0) g_stats.out_tokens += (uint64_t)n_output;
    if (cached   > 0) { g_stats.cache_hits++; g_stats.cached_tokens += (uint64_t)cached; }
    g_stats.last_request_at = (long long)time(NULL);
    /* Keep both rates on the same request, even when one timing is missing. */
    g_stats.last_tok_per_s = tok_per_s;
    g_stats.last_prefill_tok_per_s = n_input > cached ? prefill_tps : 0.0;
    g_stats.service_ms_ewma = g_stats.service_ms_ewma > 0
        ? g_stats.service_ms_ewma * 0.875 + dt * 0.125 : dt;
    pthread_mutex_unlock(&g_stats_mu);
}

static void llama_account_ttft(long long t0_ms, long long first_ms) {
    if (t0_ms <= 0 || first_ms <= t0_ms) return;
    const double tt = (double)(first_ms - t0_ms);
    pthread_mutex_lock(&g_stats_mu);
    g_stats.ttft_ms_ewma = g_stats.ttft_ms_ewma > 0
        ? g_stats.ttft_ms_ewma * 0.875 + tt * 0.125 : tt;
    pthread_mutex_unlock(&g_stats_mu);
}

/* The engine's own prefill time (`timings.prompt_ms`), for the non-streaming
 * paths where "first token" is not observable from here: the whole reply
 * arrives at once, so the closest honest measurement of TTFT is the prompt
 * evaluation the engine timed itself. `ms <= 0` means it reported no timings
 * -> nothing is recorded, never a guess.
 *
 * Takes the number rather than the response buffer on purpose: the buffer is
 * freed further up the tail, and reading it here was a use-after-free the
 * compiler was happy to accept (caught before it ran). */
static void llama_account_ttft_ms(double prompt_ms) {
    if (!(prompt_ms > 0)) return;   /* no timings reported -> record nothing */
    pthread_mutex_lock(&g_stats_mu);
    g_stats.ttft_ms_ewma = g_stats.ttft_ms_ewma > 0
        ? g_stats.ttft_ms_ewma * 0.875 + prompt_ms * 0.125 : prompt_ms;
    pthread_mutex_unlock(&g_stats_mu);
}
