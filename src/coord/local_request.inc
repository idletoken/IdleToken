/* Position of the value of `"key":` (first unescaped-quote match), or NULL.
 * Same tolerance level as extract_int_field above: a first-occurrence scan,
 * guarded against key-lookalikes inside string values (their quote is \"). */
static const char *json_value_pos(const char *json, size_t len, const char *key) {
    if (!json || !key) return NULL;
    size_t klen = strlen(key);
    if (klen + 2 > len) return NULL;
    for (size_t i = 0; i + klen + 2 <= len; i++) {
        if (json[i] != '"') continue;
        if (i > 0 && json[i - 1] == '\\') continue;   /* inside a string value */
        if (memcmp(json + i + 1, key, klen) != 0) continue;
        if (json[i + 1 + klen] != '"') continue;
        size_t p = i + klen + 2;
        while (p < len && (json[p] == ' ' || json[p] == '\t' ||
                           json[p] == '\n' || json[p] == '\r')) p++;
        if (p >= len || json[p] != ':') continue;
        p++;
        while (p < len && (json[p] == ' ' || json[p] == '\t' ||
                           json[p] == '\n' || json[p] == '\r')) p++;
        return p < len ? json + p : NULL;
    }
    return NULL;
}

/* Raw span (still escaped, quotes excluded) of a string-valued key.
 * Returns 0/-1; -1 also when the value is not a string (null, array...). */
static int json_raw_str_span(const char *json, size_t len, const char *key,
                             const char **out, size_t *out_len) {
    const char *v = json_value_pos(json, len, key);
    if (!v || *v != '"') return -1;
    const char *end = json + len;
    const char *p = ++v;
    int esc = 0;
    while (p < end) {
        if (esc) esc = 0;
        else if (*p == '\\') esc = 1;
        else if (*p == '"') break;
        p++;
    }
    if (p >= end) return -1;
    *out = v;
    *out_len = (size_t)(p - v);
    return 0;
}

/* Length of a bracketed value `[...]` including both brackets (v points at
 * '['), string- and escape-aware. -1 when unterminated. */
static ssize_t json_bracket_len(const char *v, const char *end) {
    int depth = 0, in_str = 0, esc = 0;
    for (const char *p = v; p < end; p++) {
        char ch = *p;
        if (esc)            esc = 0;
        else if (in_str)    { if (ch == '\\') esc = 1; else if (ch == '"') in_str = 0; }
        else if (ch == '"') in_str = 1;
        else if (ch == '[') depth++;
        else if (ch == ']') { if (--depth == 0) return (ssize_t)(p - v + 1); }
    }
    return -1;
}

/* How many token ids are in the sidecar's {"tokens":[...]} reply. -1 when the
 * array is missing (the count 0 — an empty array — is a valid answer). */
static int llama_tokens_count(const char *json, size_t len) {
    const char *v = json_value_pos(json, len, "tokens");
    if (!v || *v != '[') return -1;
    ssize_t bl = json_bracket_len(v, json + len);
    if (bl < 0) return -1;
    int count = 0, in_num = 0;
    for (const char *p = v + 1; p < v + bl - 1; p++) {
        if ((*p >= '0' && *p <= '9') || *p == '-') {
            if (!in_num) { count++; in_num = 1; }
        } else {
            in_num = 0;
        }
    }
    return count;
}

/* Only trust numeric fields in the engine's top-level timings object.
 * Text, tools and nested usage metadata can contain the same field names. */
static double llama_timing(const char *json, size_t len,
                           const char *key, double dflt) {
    const char *t = idletoken_json_obj_get(json, len, "timings");
    if (!t || *t != '{') return dflt;
    long size = idletoken_json_value_len(t, json + len);
    if (size <= 0) return dflt;
    const char *v = idletoken_json_obj_get(t, (size_t)size, key);
    if (!v || *v < '0' || *v > '9') return dflt;
    long n = idletoken_json_value_len(v, t + size);
    char tmp[40];
    if (n <= 0 || (size_t)n >= sizeof(tmp)) return dflt;
    memcpy(tmp, v, (size_t)n);
    tmp[n] = '\0';
    char *tail;
    errno = 0;
    double value = strtod(tmp, &tail);
    return tail == tmp + n && errno != ERANGE && isfinite(value) ? value : dflt;
}

/* Tiny growing string builder for the translated upstream bodies. */
typedef struct { char *p; size_t len, cap; int oom; } llama_sb;

static void sb_put(llama_sb *b, const char *s, size_t n) {
    if (b->oom || n == 0) return;
    if (b->len + n + 1 > b->cap) {
        size_t nc = b->cap ? b->cap : 512;
        while (nc < b->len + n + 1) nc *= 2;
        char *np = realloc(b->p, nc);
        if (!np) { b->oom = 1; return; }
        b->p = np;
        b->cap = nc;
    }
    memcpy(b->p + b->len, s, n);
    b->len += n;
    b->p[b->len] = '\0';
}

static void sb_cstr(llama_sb *b, const char *s) { sb_put(b, s, strlen(s)); }

/* Normalize the local caller's output limit before any work is queued.
 * The two supported engines use 0, -1 and null for "no request limit".
 * A positive service limit still bounds all three. Treat two spellings in
 * the same request as ambiguous, even if one key uses JSON escapes.
 * Parse only top-level keys. A schema or tool argument may itself describe
 * a field named max_tokens. Its bytes must survive unchanged. */
static int local_reply_limit(idletoken_http_req *req, int anthropic) {
    if (!req->body || !req->body_len) return 0;
    const char *body = (const char *)req->body, *end = body + req->body_len;
    const char *p = act_skip(body, end);
    if (p == end || *p++ != '{') return 0;
    const char *field = NULL, *after = NULL;
    int limit = 0;
    for (;;) {
        const char *key = act_skip(p, end);
        const char *stop = act_json_string(key, end);
        if (!stop) return 0;
        p = act_skip(stop, end);
        if (p == end || *p++ != ':') return 0;
        const char *value = act_skip(p, end);
        p = act_value(value, end, 1);
        if (!p) return 0;
        const char *name = key + 1;
        size_t len = (size_t)(stop - key) - 2;
        char *decoded = NULL;
        if (memchr(name, '\\', len)) {
            decoded = idletoken_json_unescape(name, len, &len);
            if (!decoded) return 0;
            name = decoded;
        }
#define IS_FIELD(s) (len == sizeof(s) - 1 && !memcmp(name, s, len))
        int standard = IS_FIELD("max_tokens");
        int alias = IS_FIELD("max_completion_tokens");
        int invalid = (alias && anthropic) || IS_FIELD("max_output_tokens") ||
                      IS_FIELD("max_new_tokens") || IS_FIELD("n_predict") ||
                      memchr(name, 0, len) != NULL;
#undef IS_FIELD
        free(decoded);
        if (invalid) return 0;
        if (standard || alias) {
            if (field) return 0;
            field = key;
            after = p;
            if (!((p - value == 4 && !memcmp(value, "null", 4)) ||
                  (p - value == 2 && !memcmp(value, "-1", 2)))) {
                limit = local_decimal_span(value, (size_t)(p - value));
                if (limit < 0) return 0;
            }
        }
        p = act_skip(p, end);
        if (p == end) return 0;
        if (*p == '}') {
            if (act_skip(p + 1, end) != end) return 0;
            break;
        }
        if (*p++ != ',') return 0;
    }
    /* Omission is handled by the existing protocol defaults below. No
     * request-side option can increase the ceiling chosen at launch. */
    if (!field) return 1;
    if (g_max_decode > 0 && (!limit || limit > g_max_decode)) limit = g_max_decode;
    char canonical[48];
    int n = snprintf(canonical, sizeof canonical, "\"max_tokens\":%d", limit);
    if (n <= 0 || (size_t)n >= sizeof canonical) return 0;
    size_t old = (size_t)(after - field), offset = (size_t)(field - body);
    if (old >= (size_t)n) {
        /* Formatting a short field must not copy a large image request. */
        memcpy(req->body + offset, canonical, (size_t)n);
        memset(req->body + offset + n, ' ', old - (size_t)n);
        return 1;
    }
    size_t size = req->body_len - old + (size_t)n;
    uint8_t *updated = malloc(size + 1);
    if (!updated) return 0;
    memcpy(updated, body, offset);
    memcpy(updated + offset, canonical, (size_t)n);
    memcpy(updated + offset + n, after, (size_t)(end - after));
    updated[size] = 0;
    idletoken_secure_zero(req->body, req->body_len);
    free(req->body);
    req->body = updated;
    req->body_len = size;
    return 1;
}

/* The Anthropic-to-OpenAI request translation lives in src/common/apiconv.c
 * (idletoken_anthropic_to_openai): pure and unit-tested (make apitest). It
 * carries system promotion, non-leading-system demotion, tools / tool_use /
 * tool_result, sampling passthrough and the max_tokens default. */

/* What fraction of a request's max_tokens thinking may spend before the engine
 * is told to wrap it up: 1/N of it, so at least (N-1)/N survives for the answer.
 *
 * The engine's own default is -1, unrestricted, and that is exactly what
 * produced the measured empty answer: Qwen3.5-0.8B at max_tokens 200 spent all
 * 200 inside <think> and the visible reply was "" with finish_reason "length".
 * A budget makes that unreachable by construction — when thinking crosses it
 * the engine closes the thinking block itself and the remainder goes to the
 * answer — which is what lets reasoning stay ON by default (llama_sidecar.c).
 *
 * This is a floor under the ANSWER, not a judgement about how much thinking is
 * enough. A caller who wants the engine default back sends its own
 * "reasoning_budget_tokens": -1, which wins as the later duplicate key. */
#define IDLETOKEN_REASONING_BUDGET_SHARE 2

/* What the engine writes into the thinking block when that budget runs out.
 *
 * NOT optional, and not decoration. Measured on Qwen3.5-0.8B, max_tokens 200,
 * budget 100, with the engine's default (no message at all): the thinking tag
 * is closed mid-sentence, the model reads its own truncated scratchpad as the
 * start of the reply and simply continues it — "3. **Identify the Letter
 * Count:** ... (Wait, let me spell it out carefully)" went out as the ANSWER.
 * That is strictly worse than the empty answer the budget exists to prevent:
 * an empty reply is visibly broken, a fluent continuation of a scratchpad is
 * not. With this line the same request answers in the shape of an answer.
 *
 * It lands inside the thinking block, so the user sees it in the thinking
 * panel rather than in the reply — which is the honest place for it: the model
 * really was cut short. */
#define IDLETOKEN_REASONING_BUDGET_MESSAGE \
    "\\n\\nI have used up my thinking budget. " \
    "I will now give the final answer directly."

#define IDLETOKEN_REASONING_MIN_MAX_TOKENS 64

/* Upstream body for the OpenAI face: the client's JSON passed through (so
 * sampling parameters survive), with coordinator defaults injected at the
 * FRONT of the object — a later duplicate key wins in the engine's parser, so
 * the client's own values still take precedence: stream_options.include_usage
 * so the final SSE chunk carries usage and return_progress so prompt prefill
 * is observable, a default max_tokens when the client sent none
 * (--max-decode, the same default the cluster path applies), and the thinking
 * budget above.
 * `force_nonstream` appends "stream":false at the END of the object (the
 * later duplicate wins), for a request override where the client asked
 * to stream but the upstream request must not. */
static char *llama_openai_upstream_body(const char *body, size_t len,
                                        int want_stream, int force_nonstream,
                                        size_t *out_len) {
    if (!body || len == 0) return NULL;
    size_t i = 0;
    while (i < len && (body[i] == ' ' || body[i] == '\t' ||
                       body[i] == '\n' || body[i] == '\r')) i++;
    if (i >= len || body[i] != '{') return NULL;
    size_t j = i + 1;
    while (j < len && (body[j] == ' ' || body[j] == '\t' ||
                       body[j] == '\n' || body[j] == '\r')) j++;
    const int empty_obj = (j < len && body[j] == '}');
    llama_sb b = {0};
    sb_cstr(&b, "{");
    if (!empty_obj) {   /* injecting into `{}` would leave a trailing comma */
        /* Anthropic requests are translated to an OpenAI body before this
         * helper runs, so the caller deliberately passes want_stream=0 on
         * that second pass. Inspect the translated body as well; otherwise
         * local Anthropic streams never ask llama.cpp for prompt_progress and
         * sit silent through the whole prefill. */
        const int stream_req = want_stream ||
            extract_bool_field(body, len, "stream", 0);
        if (stream_req) {
            sb_cstr(&b, "\"stream_options\":{\"include_usage\":true},");
            sb_cstr(&b, "\"return_progress\":true,");
        }
        const int mt_req = coord_json_top_int(body, len, "max_tokens", -1);
        if (g_max_decode > 0 && mt_req < 0) {
            char mt[48];
            snprintf(mt, sizeof(mt), "\"max_tokens\":%d,", g_max_decode);
            sb_cstr(&b, mt);
        }
        /* Derived from the max_tokens this request will ACTUALLY run with: the
         * client's own, or the default injected just above. Neither present
         * means the output is unbounded anyway, and an unbounded answer cannot
         * be starved by thinking — there is nothing to split. */
        const int mt_eff = mt_req >= 0 ? mt_req : g_max_decode;
        if (mt_eff > 0 && mt_eff < IDLETOKEN_REASONING_MIN_MAX_TOKENS) {
            /* No room to think AND answer — see the constant. Ask for the
             * answer directly rather than spend the whole budget on a
             * scratchpad the caller will never see. */
            sb_cstr(&b, "\"chat_template_kwargs\":{\"enable_thinking\":false},");
        } else if (mt_eff > 0) {
            char rb[64];
            snprintf(rb, sizeof(rb), "\"reasoning_budget_tokens\":%d,",
                     mt_eff / IDLETOKEN_REASONING_BUDGET_SHARE);
            sb_cstr(&b, rb);
            /* The two travel together, always: a budget without the message is
             * a measured way to produce a confident non-answer. */
            sb_cstr(&b, "\"reasoning_budget_message\":\""
                        IDLETOKEN_REASONING_BUDGET_MESSAGE "\",");
        }

        if (coord_json_top_int(body, len, "reasoning_budget_tokens", INT_MIN) == INT_MIN) {
            const int tb = coord_json_top_int(body, len, "thinking_budget", INT_MIN);
            if (tb != INT_MIN) {
                char rb[64];
                snprintf(rb, sizeof(rb), "\"reasoning_budget_tokens\":%d,", tb);
                sb_cstr(&b, rb);
            }
        }
    }
    if (force_nonstream) {
        size_t e = len;
        while (e > i + 1 && (body[e - 1] == ' ' || body[e - 1] == '\t' ||
                             body[e - 1] == '\n' || body[e - 1] == '\r')) e--;
        if (e <= i + 1 || body[e - 1] != '}') { free(b.p); return NULL; }
        sb_put(&b, body + i + 1, e - i - 2);   /* inner of the object */
        sb_cstr(&b, empty_obj ? "\"stream\":false}" : ",\"stream\":false}");
    } else {
        sb_put(&b, body + i + 1, len - i - 1);
    }
    if (b.oom) { free(b.p); return NULL; }
    if (out_len) *out_len = b.len;
    return b.p;
}

static void llama_error_json(int conn_fd, int status, const char *type,
                             const char *msg) {
    /* JSON, not send_error's text/plain: clients on both protocols read errors
     * out of {"error":{"message":...}}. `msg` is assembled from literals and
     * our own state names — nothing in it needs escaping. */
    char body[640];
    int bl = snprintf(body, sizeof(body),
                      "{\"error\":{\"type\":\"%s\",\"message\":\"%s\"}}", type, msg);
    if (bl > 0 && (size_t)bl < sizeof(body))
        idletoken_http_send_json(conn_fd, status, body, (size_t)bl);
    else
        idletoken_http_send_error(conn_fd, status, msg);
}
