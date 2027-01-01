static void llama_chat_nonstream(int conn_fd, int is_anthropic,
                                 const char *up, size_t uplen,
                                 int n_input, uint64_t req_id, long long t0, act_job *job) {
    idletoken_llama_conn c;
    if (llama_open_chat(job, conn_fd, up, uplen, &c) != 0) {
        if (c.cancelled) return;
        llama_error_json(conn_fd, 503, "api_error", "inference engine connection failed");
        return;
    }
    /* open_relay started both liveness and downstream-disconnect observation
     * before waiting for the response head. A non-stream engine returns that
     * head only after decode, so starting either watch here would be too late. */
    size_t rlen = 0;
    char *resp = idletoken_llama_http_read_all(&c, &rlen, 64u << 20);
    int status = c.status;
    int cancelled = c.cancelled;
    idletoken_llama_http_close(&c);
    if (cancelled) {
        free(resp);
        return;
    }
    if (!resp) {
        llama_error_json(conn_fd, 503, "api_error",
                         "inference engine connection lost mid-response");
        return;
    }
    if (status != 200) {
        /* the engine's own error body is already an {"error":...} JSON */
        idletoken_http_send_json(conn_fd, status, resp, rlen);
        free(resp);
        return;
    }
    const char *content = "";
    size_t clen = 0;
    json_raw_str_span(resp, rlen, "content", &content, &clen);
    /* The thinking that preceded the answer, when the model did any. Its own
     * key both ways round: the engine puts it in `message.reasoning_content`
     * rather than inside `content`, and so do we. (`json_value_pos` compares
     * whole quoted keys, so the search for "content" above cannot land on
     * "reasoning_content" — and this one cannot land on "content" either.) */
    const char *rcontent = "";
    size_t rclen = 0;
    json_raw_str_span(resp, rlen, "reasoning_content", &rcontent, &rclen);
    const char *fr = NULL;
    size_t frlen = 0;
    int have_fr = json_raw_str_span(resp, rlen, "finish_reason", &fr, &frlen) == 0;
    int eos_stop = have_fr && frlen == 4 && !memcmp(fr, "stop", 4);
    int fr_tools = have_fr && frlen == 10 && !memcmp(fr, "tool_calls", 10);
    /* llama.cpp knows whether `finish_reason:stop` came from EOS or from one
     * of the caller's literal stop strings. Patch 0048 carries that matched
     * string on the OpenAI-compatible response so the Anthropic face can keep
     * its standard `stop_sequence` contract. The span remains JSON-escaped. */
    const char *stop_seq = NULL;
    size_t stop_len = 0;
    if (!eos_stop ||
        json_raw_str_span(resp, rlen, "idletoken_stop_sequence",
                          &stop_seq, &stop_len) != 0)
        stop_seq = NULL;
    const size_t stop_json_len = stop_seq ? stop_len : 4;
    /* OpenAI face: the rebuilt message must carry the engine's tool_calls
     * through verbatim, not drop them (they are valid JSON from the engine). */
    const char *tcalls = NULL;
    long tcalls_len = 0;
    {
        const char *msg;
        size_t mlen;
        if (idletoken_oai_resp_message(resp, rlen, &msg, &mlen) == 0) {
            const char *tv = idletoken_json_obj_get(msg, mlen, "tool_calls");
            if (tv && *tv == '[') {
                long vl = idletoken_json_value_len(tv, msg + mlen);
                if (vl > 0) { tcalls = tv; tcalls_len = vl; }
            }
        }
    }
    int up_in = extract_int_field(resp, rlen, "prompt_tokens", n_input);
    int n_out = extract_int_field(resp, rlen, "completion_tokens", 0);
    double tps = llama_timing(resp, rlen, "predicted_per_second", 0.0);
    /* Read while `resp` is still alive; reported after it is freed. */
    const double prefill_tps = llama_timing(resp, rlen, "prompt_per_second", 0.0);
    const double prefill_ms = llama_timing(resp, rlen, "prompt_ms", -1.0);
    int cached = llama_cached_prompt_tokens(resp, rlen);
    if (cached < 0) llama_warn_no_cache_field();
    const int cache_hit = cached > 0;
    const int cached_n  = cache_hit ? cached : 0;

    /* Anthropic face: content blocks + stop_reason through apiconv, so the
     * engine's tool_calls come back as tool_use blocks instead of being
     * silently dropped. Falls back to the plain text-block shape only when
     * the translation itself failed (OOM / no message object). */
    char *ablocks = NULL;
    size_t ablen = 0;
    char sreason[16] = "max_tokens";
    if (is_anthropic)
        ablocks = idletoken_oai_resp_to_anthropic_content(resp, rlen, sreason,
                                                          sizeof(sreason), &ablen);

    size_t body_cap = clen + rclen + ablen + (size_t)tcalls_len + stop_len + 1152;
    char *body = malloc(body_cap);
    if (!body) {
        llama_error_json(conn_fd, 500, "api_error", "out of memory building the response");
        free(ablocks);
        free(resp);
        return;
    }
    int bl;
    if (is_anthropic && ablocks) {
        bl = snprintf(body, body_cap,
                      "{\"id\":\"msg_idletoken_%llu\","
                       "\"type\":\"message\","
                       "\"role\":\"assistant\","
                       "\"model\":\"%s\","
                       "\"content\":%s,"
                       "\"stop_reason\":\"%s\","
                       "\"stop_sequence\":%s%.*s%s,"
                       "\"usage\":{\"input_tokens\":%d,\"output_tokens\":%d},"
                       "\"cache_hit\":%s,\"cached_tokens\":%d}",
                      (unsigned long long)req_id, coord_model()->id,
                      ablocks, sreason,
                      stop_seq ? "\"" : "", (int)stop_json_len,
                      stop_seq ? stop_seq : "null", stop_seq ? "\"" : "",
                      up_in, n_out,
                      cache_hit ? "true" : "false", cached_n);
    } else if (is_anthropic) {
        bl = snprintf(body, body_cap,
                      "{\"id\":\"msg_idletoken_%llu\","
                       "\"type\":\"message\","
                       "\"role\":\"assistant\","
                       "\"model\":\"%s\","
                       "\"content\":[{\"type\":\"text\",\"text\":\"%.*s\"}],"
                       "\"stop_reason\":\"%s\","
                       "\"stop_sequence\":%s%.*s%s,"
                       "\"usage\":{\"input_tokens\":%d,\"output_tokens\":%d},"
                       "\"cache_hit\":%s,\"cached_tokens\":%d}",
                      (unsigned long long)req_id, coord_model()->id,
                      (int)clen, content,
                      eos_stop ? "end_turn" : "max_tokens",
                      stop_seq ? "\"" : "", (int)stop_json_len,
                      stop_seq ? stop_seq : "null", stop_seq ? "\"" : "",
                      up_in, n_out,
                      cache_hit ? "true" : "false", cached_n);
    } else {
        char tc_field[32] = "";
        if (tcalls) snprintf(tc_field, sizeof(tc_field), ",\"tool_calls\":");
        bl = snprintf(body, body_cap,
                      "{\"id\":\"chatcmpl_idletoken_%llu\","
                       "\"object\":\"chat.completion\","
                       "\"created\":%lld,"
                       "\"model\":\"%s\","
                       "\"choices\":[{\"index\":0,"
                                      "\"message\":{\"role\":\"assistant\","
                                                    "%s%.*s%s"
                                                    "\"content\":\"%.*s\"%s%.*s},"
                                      "\"finish_reason\":\"%s\"}],"
                       "\"idletoken_stop_sequence\":%s%.*s%s,"
                       "\"usage\":{\"prompt_tokens\":%d,"
                                   "\"completion_tokens\":%d,"
                                   "\"total_tokens\":%d},"
                       "\"cache_hit\":%s,\"cached_tokens\":%d}",
                      (unsigned long long)req_id, (long long)time(NULL),
                      coord_model()->id,
                      rclen ? "\"reasoning_content\":\"" : "",
                      (int)rclen, rcontent, rclen ? "\"," : "",
                      (int)clen, content,
                      tc_field, (int)tcalls_len, tcalls ? tcalls : "",
                      fr_tools ? "tool_calls" : (eos_stop ? "stop" : "length"),
                      stop_seq ? "\"" : "", (int)stop_json_len,
                      stop_seq ? stop_seq : "null", stop_seq ? "\"" : "",
                      up_in, n_out, up_in + n_out,
                      cache_hit ? "true" : "false", cached_n);
    }
    int delivered = 0;
    if (bl < 0 || (size_t)bl >= body_cap)
        idletoken_http_send_error(conn_fd, 500, "response too large");
    else
        delivered = idletoken_http_send_json(conn_fd, 200, body, (size_t)bl) == 0;
    const int usable = delivered && job->record.app >= ACT_CLAUDE &&
        act_answer(content, clen, tcalls, (size_t)tcalls_len,
                   eos_stop || (have_fr && frlen == 6 && !memcmp(fr, "length", 6)), fr_tools);
    job->partial_reply = !act_completed(&job->dependencies, eos_stop, stop_seq != NULL, fr_tools);
    local_result(job, up_in, n_out, delivered, usable);
    free(body);
    free(ablocks);
    free(resp);
    fprintf(stderr, "coord: chat: generated %d tok (llama.cpp relay), stop=%s, "
                    "prefix reuse %d/%d tok\n",
            n_out, stop_seq ? "stop_sequence" : (eos_stop ? "EOS" : "max_tokens"),
            cached_n, up_in);
    llama_account(up_in, n_out, tps, t0, cached, prefill_tps);
    llama_account_ttft_ms(prefill_ms);
}

/* Re-emit one span lifted out of an engine delta frame. The span is still the
 * engine's own JSON-escaped text, which is exactly what the emitters take, so
 * this costs a copy for the NUL and no unescape/re-escape round trip. */
static void llama_stream_span(idletoken_sse *s, const char *span, size_t slen,
                              int reasoning) {
    char *esc = malloc(slen + 1);
    if (!esc) return;
    memcpy(esc, span, slen);
    esc[slen] = '\0';
    if (reasoning) sse_delta_reasoning(s, esc);
    else           sse_delta(s, esc);
    free(esc);
}

typedef struct {
    int opened, block;
    char id[512], name[512];
} llama_stream_tool;

/* Tool indices belong to OpenAI; Anthropic content indices also include text
 * and thinking. Keep their mapping for interleaved parallel tool arguments. */
static int llama_stream_tools_delta(idletoken_sse *s, const char *array, size_t len,
                                     llama_stream_tool tools[128]) {
    if (!s->anthropic) {
        size_t cap = len + 512;
        char *body = malloc(cap);
        if (!body) return -1;
        int n = snprintf(body, cap,
            "{\"id\":\"chatcmpl_idletoken_%s\",\"object\":\"chat.completion.chunk\","
            "\"created\":%lld,\"model\":\"%s\",\"choices\":[{\"index\":0,"
            "\"delta\":{\"tool_calls\":%.*s},\"finish_reason\":null}]}",
            s->id, s->created, coord_model()->id, (int)len, array);
        int rc = n < 0 || (size_t)n >= cap ? -1 : idletoken_http_sse_event(s->fd, NULL, body, (size_t)n);
        free(body);
        if (rc) s->failed = 1;
        return rc;
    }
    const char *p = array + 1, *end = array + len;
    while (p < end) {
        while (p < end && (*p == ' ' || *p == ',' || *p == '\n' || *p == '\r' || *p == '\t')) p++;
        if (p == end || *p == ']') return 0;
        long n = idletoken_json_value_len(p, end);
        if (n <= 0 || *p != '{') return -1;
        int index = coord_json_top_int(p, (size_t)n, "index", -1);
        if (index < 0 || index >= 128) return -1;
        llama_stream_tool *t = &tools[index];
        const char *id = NULL, *name = NULL, *args = NULL;
        size_t ilen = 0, nlen = 0, alen = 0;
        idletoken_json_obj_str(p, (size_t)n, "id", &id, &ilen);
        const char *fn = idletoken_json_obj_get(p, (size_t)n, "function");
        long flen = fn ? idletoken_json_value_len(fn, p + n) : 0;
        if (fn && flen > 0) {
            idletoken_json_obj_str(fn, (size_t)flen, "name", &name, &nlen);
            idletoken_json_obj_str(fn, (size_t)flen, "arguments", &args, &alen);
        }
        if ((t->opened && (ilen || nlen)) || strlen(t->id) + ilen >= sizeof(t->id) || strlen(t->name) + nlen >= sizeof(t->name)) return -1;
        if (ilen) { size_t old = strlen(t->id); memcpy(t->id + old, id, ilen); t->id[old + ilen] = 0; }
        if (nlen) { size_t old = strlen(t->name); memcpy(t->name + old, name, nlen); t->name[old + nlen] = 0; }
        if (!t->opened && t->id[0] && t->name[0]) {
            sse_block_close(s);
            t->block = s->blk_index++; t->opened = 1; s->blk_any = 1;
            sse_emitf(s, "content_block_start", "{\"type\":\"content_block_start\",\"index\":%d,"
                "\"content_block\":{\"type\":\"tool_use\",\"id\":\"%s\",\"name\":\"%s\",\"input\":{}}}", t->block, t->id, t->name);
        }
        if (alen) {
            if (!t->opened) return -1;
            size_t cap = alen + 160;
            char *body = malloc(cap);
            if (!body) return -1;
            int bl = snprintf(body, cap, "{\"type\":\"content_block_delta\",\"index\":%d,"
                "\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"%.*s\"}}", t->block, (int)alen, args);
            int rc = bl < 0 || (size_t)bl >= cap ? -1 : idletoken_http_sse_event(s->fd, "content_block_delta", body, (size_t)bl);
            free(body);
            if (rc) { s->failed = 1; return -1; }
        }
        p += n;
    }
    return -1;
}

/* Streaming chat: consume the engine's SSE incrementally and re-emit through
 * OUR emitters, so the wire shapes stay identical to the cluster path's
 * (OpenAI chunk frames + [DONE]; Anthropic message_start...message_stop). */
static void llama_chat_stream(int conn_fd, int is_anthropic,
                              const char *up, size_t uplen,
                              int n_input, uint64_t req_id, long long t0, act_job *job) {
    idletoken_llama_conn c;
    if (llama_open_chat(job, conn_fd, up, uplen, &c) != 0) {
        if (c.cancelled) return;
        llama_error_json(conn_fd, 503, "api_error", "inference engine connection failed");
        return;
    }
    if (c.status != 200) {
        /* our stream has not started: a real HTTP status is still possible */
        size_t rlen = 0;
        char *resp = idletoken_llama_http_read_all(&c, &rlen, 1u << 20);
        int status = c.status;
        int cancelled = c.cancelled;
        idletoken_llama_http_close(&c);
        if (cancelled) {
            free(resp);
            return;
        }
        if (resp && rlen)
            idletoken_http_send_json(conn_fd, status, resp, rlen);
        else
            llama_error_json(conn_fd, 503, "api_error", "inference engine refused the request");
        free(resp);
        return;
    }

    idletoken_sse s = (idletoken_sse){ .fd = conn_fd, .anthropic = is_anthropic };
    snprintf(s.id, sizeof(s.id), "%llu", (unsigned long long)req_id);
    s.created = (long long)time(NULL);
    sse_begin(&s, n_input);

    /* Upstream SSE: split on '\n', handle `data: {...}` lines. Each delta's
     * content span is already-escaped JSON text — exactly what sse_delta
     * takes, so it goes out without an unescape/re-escape round trip. */
    char chunk[4096];
    char *line = NULL;
    char *stop_escaped = NULL;
    size_t stop_escaped_len = 0;
    size_t llen = 0, lcap = 0;
    int done = 0, eos_stop = 0, broke = 0, finish_tools = 0;
    const int external = job->record.app >= ACT_CLAUDE;
    int visible = 0, text_end = 0;
    act_tools call_check = {0};
    llama_stream_tool tools[128] = {{0}};
    int n_deltas = 0, up_in = -1, up_out = -1, cached = -1;
    double tps = 0.0, prefill_tps = 0.0;
    for (;;) {
        ssize_t r = idletoken_llama_http_read(&c, chunk, sizeof(chunk));
        if (r < 0) { broke = !done; break; }
        if (r == 0) break;
        for (ssize_t i = 0; i < r; i++) {
            char ch = chunk[i];
            if (ch != '\n') {
                if (llen + 2 > lcap) {
                    size_t nc = lcap ? lcap * 2 : 1024;
                    if (nc > (1u << 20)) { broke = 1; goto stream_end; }
                    char *nl = realloc(line, nc);
                    if (!nl) { broke = 1; goto stream_end; }
                    line = nl;
                    lcap = nc;
                }
                line[llen++] = ch;
                continue;
            }
            while (llen > 0 && line[llen - 1] == '\r') llen--;
            if (line) line[llen] = '\0';
            if (llen >= 5 && !memcmp(line, "data:", 5)) {
                const char *d = line + 5;
                while (*d == ' ') d++;
                size_t dlen = llen - (size_t)(d - line);
                if (dlen == 6 && !memcmp(d, "[DONE]", 6)) {
                    done = 1;
                } else if (dlen > 0) {
                    const char *span;
                    size_t slen;

                    if (json_raw_str_span(d, dlen, "reasoning_content", &span, &slen) == 0 &&
                        slen > 0) {
                        llama_stream_span(&s, span, slen, 1);
                        if (n_deltas == 0) llama_account_ttft(t0, now_ms());
                        n_deltas++;
                    }
                    if (json_raw_str_span(d, dlen, "content", &span, &slen) == 0 &&
                        slen > 0) {
                        if (external && !visible) visible = act_visible(span, slen);
                        llama_stream_span(&s, span, slen, 0);
                        if (n_deltas == 0) llama_account_ttft(t0, now_ms());
                        n_deltas++;
                    }
                    if (idletoken_json_obj_get(d, dlen, "error")) { broke = 1; goto stream_end; }
                    const char *delta = json_value_pos(d, dlen, "delta");
                    long delta_len = delta ? idletoken_json_value_len(delta, d + dlen) : 0;
                    const char *tc = delta && delta_len > 0 ? idletoken_json_obj_get(delta, (size_t)delta_len, "tool_calls") : NULL;
                    long tc_len = tc ? idletoken_json_value_len(tc, delta + delta_len) : 0;
                    if (tc && tc_len > 2) {
                        if (external) act_tool_delta(&call_check, tc, (size_t)tc_len, 1);
                        if (*tc != '[' || llama_stream_tools_delta(&s, tc, (size_t)tc_len, tools)) { broke = 1; goto stream_end; }
                        if (n_deltas == 0) llama_account_ttft(t0, now_ms());
                        n_deltas++;
                    }
                    const char *fr;
                    size_t frlen;
                    if (json_raw_str_span(d, dlen, "finish_reason", &fr, &frlen) == 0) {
                        eos_stop = (frlen == 4 && !memcmp(fr, "stop", 4));
                        text_end = eos_stop || (frlen == 6 && !memcmp(fr, "length", 6));
                        finish_tools = (frlen == 10 && !memcmp(fr, "tool_calls", 10));
                    }
                    const char *matched;
                    size_t matched_len;
                    if (json_raw_str_span(d, dlen, "idletoken_stop_sequence",
                                          &matched, &matched_len) == 0 &&
                        matched_len > 0) {
                        char *copy = (char *)malloc(matched_len + 1);
                        if (!copy) { broke = 1; goto stream_end; }
                        memcpy(copy, matched, matched_len);
                        copy[matched_len] = '\0';
                        free(stop_escaped);
                        stop_escaped = copy;
                        stop_escaped_len = matched_len;
                    }
                    /* Basalt can separate the final timings and usage chunks. */
                    if (json_value_pos(d, dlen, "timings")) {
                        double v = llama_timing(d, dlen, "predicted_per_second", 0.0);
                        if (v > 0) tps = v;
                        prefill_tps = llama_timing(d, dlen, "prompt_per_second", prefill_tps);
                    }
                    if (json_value_pos(d, dlen, "usage")) {
                        up_in  = extract_int_field(d, dlen, "prompt_tokens", up_in);
                        up_out = extract_int_field(d, dlen, "completion_tokens", up_out);
                        /* Same usage frame carries the prefix-reuse count; the
                         * probe (results/llamacpp-cachehit-probe-20260818.md)
                         * confirms the streaming trailer has the identical
                         * shape as the non-stream body. */
                        int cv = llama_cached_prompt_tokens(d, dlen);
                        if (cv >= 0) cached = cv;
                    }
                    /* llama.cpp's native progress field is deliberately
                     * translated into our protocol's SSE comment. Comments
                     * are invisible to OpenAI/Anthropic clients, while the
                     * desktop client can show both a live prefill fraction
                     * and the exact KV prefix reused. */
                    const char *pp = json_value_pos(d, dlen, "prompt_progress");
                    long pp_len = pp ? idletoken_json_value_len(pp, d + dlen) : 0;
                    if (pp && pp_len > 0 && *pp == '{') {
                        int total = extract_int_field(pp, (size_t)pp_len,
                                                      "total", -1);
                        int cache = extract_int_field(pp, (size_t)pp_len,
                                                      "cache", 0);
                        int processed = extract_int_field(pp, (size_t)pp_len,
                                                          "processed", -1);
                        if (total > 0 && processed >= 0 && processed <= total) {
                            sse_prefill_tick(&s, processed, total,
                                             cache >= 0 ? cache : 0);
                        }
                    }
                }
            }
            llen = 0;
        }
        if (s.failed) break;   /* client hung up: stop draining the engine */
    }
stream_end:
    free(line);
    const int calls_complete = act_tool_finish(&call_check);
    int cancelled = c.cancelled;
    /* Closing the upstream connection is also how a hung-up client cancels
     * generation: idletoken-server aborts the slot when its client disconnects. */
    idletoken_llama_http_close(&c);
    if (cancelled) {
        free(stop_escaped);
        return;
    }
    int n_out = up_out >= 0 ? up_out : n_deltas;
    int n_in  = up_in  >= 0 ? up_in  : n_input;
    /* A stream the client cut short never reached the usage frame, so "no
     * field" there says nothing about the engine — only complete streams are
     * evidence worth warning about. */
    if (cached < 0 && done && !broke) llama_warn_no_cache_field();
    if (!done) broke = 1;
    if (broke) sse_error(&s, "engine connection lost mid-generation");
    const int matched_stop = eos_stop && !broke && stop_escaped != NULL;
    if (!broke) {
        /* Like the prefill comment, this travels on the requesting desktop's
         * own stream. Never look up a different request's last_tok_per_s. */
        if (job->record.app == ACT_INTERNAL) {
            if (n_in > cached) sse_rate_comment(&s, "prefill_tps", prefill_tps);
            sse_rate_comment(&s, "decode_tps", tps);
        }
        if (s.anthropic) for (int ti = 0; ti < 128; ti++) if (tools[ti].opened)
            sse_emitf(&s, "content_block_stop", "{\"type\":\"content_block_stop\",\"index\":%d}", tools[ti].block);
        if (finish_tools) {
            if (s.anthropic) {
                sse_block_close(&s);
                sse_anthropic_finish_event(&s, "tool_use", NULL, 0, n_out, cached);
                sse_emitf(&s, "message_stop", "{\"type\":\"message_stop\"}");
            } else {
                sse_openai_finish_event(&s, "tool_calls", NULL, 0, n_in, n_out, cached);
                sse_emitf(&s, NULL, "[DONE]");
            }
        } else sse_finish_matched(&s, n_in, n_out, eos_stop, cached,
                       matched_stop ? stop_escaped : NULL,
                       matched_stop ? stop_escaped_len : 0);
    }
    fprintf(stderr, "coord: chat: generated %d tok (llama.cpp relay), stop=%s "
                    "(streamed), prefix reuse %d/%d tok\n",
            n_out, broke ? "decode_failed" :
                   (matched_stop ? "stop_sequence" : (eos_stop ? "EOS" : "max_tokens")),
            cached > 0 ? cached : 0, n_in);
    free(stop_escaped);
    const int usable = finish_tools ? calls_complete :
        visible && text_end && !call_check.count && !call_check.invalid;
    job->partial_reply = !act_completed(&job->dependencies, eos_stop, matched_stop, finish_tools);
    local_result(job, n_in, n_out, !broke && !s.failed, usable);
    llama_account(n_in, n_out, tps, t0, cached, prefill_tps);
}
