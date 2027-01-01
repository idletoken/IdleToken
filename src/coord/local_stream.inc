typedef struct {
    int  fd;
    int  anthropic;      /* 1 = /v1/messages event sequence */
    int  failed;
    char id[48];         /* response id suffix: "%llu" req_id, or "mock" */
    long long created;
    /* Anthropic content-block bookkeeping (the OpenAI face has no blocks):
     * blocks are opened LAZILY because whether a thinking block is needed —
     * and therefore whether the text block is index 0 or index 1 — is only
     * known when the first delta of each kind arrives. See sse_block_open. */
    int  blk_open;       /* a content block is currently open */
    int  blk_thinking;   /* ...and it is a thinking block, not a text one */
    int  blk_index;      /* index of the open block, or of the next one */
    int  blk_any;        /* any block at all was opened for this message */
} idletoken_sse;

static void sse_rate_comment(idletoken_sse *s, const char *name, double rate) {
    if (s->failed || !(rate > 0)) return;
    char line[80];
    int n = snprintf(line, sizeof(line), ": %s %.15g\n\n", name, rate);
    if (n > 0 && (size_t)n < sizeof(line) &&
        idletoken_sendall(s->fd, line, (size_t)n) < 0) s->failed = 1;
}

static void sse_emitf(idletoken_sse *s, const char *event, const char *fmt, ...) {
    if (s->failed) return;
    char buf[4096];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= sizeof(buf)) { s->failed = 1; return; }
    if (idletoken_http_sse_event(s->fd, event, buf, (size_t)n) != 0) s->failed = 1;
}

/* HTTP head + protocol preamble. `n_input` feeds Anthropic's message_start
 * usage.input_tokens (OpenAI reports usage only on the final frame). */
static void sse_begin(idletoken_sse *s, int n_input) {
    if (idletoken_http_send_sse_head(s->fd) != 0) { s->failed = 1; return; }
    if (s->anthropic) {
        sse_emitf(s, "message_start",
            "{\"type\":\"message_start\",\"message\":{\"id\":\"msg_idletoken_%s\","
             "\"type\":\"message\",\"role\":\"assistant\","
             "\"model\":\"%s\",\"content\":[],"
             "\"stop_reason\":null,\"stop_sequence\":null,"
             "\"usage\":{\"input_tokens\":%d,\"output_tokens\":0}}}",
            s->id, coord_model()->id, n_input);
        /* No content_block_start here: see idletoken_sse's block bookkeeping.
         * A model that thinks first must get its thinking block at index 0,
         * and nothing yet says whether this one will. */
    } else {
        sse_emitf(s, NULL,
            "{\"id\":\"chatcmpl_idletoken_%s\",\"object\":\"chat.completion.chunk\","
             "\"created\":%lld,\"model\":\"%s\","
             "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},"
                           "\"finish_reason\":null}]}",
            s->id, s->created, coord_model()->id);
    }
}

/* Close the open Anthropic content block, if any, and move the index on. */
static void sse_block_close(idletoken_sse *s) {
    if (!s->anthropic || !s->blk_open) return;
    sse_emitf(s, "content_block_stop",
        "{\"type\":\"content_block_stop\",\"index\":%d}", s->blk_index);
    s->blk_open = 0;
    s->blk_index++;
}

/* Make sure the open Anthropic block is of the kind asked for, starting one
 * (and closing the previous) when it is not. Mirrors what the engine's own
 * Anthropic face emits: thinking first, then text, each its own block. */
static void sse_block_open(idletoken_sse *s, int thinking) {
    if (!s->anthropic) return;
    if (s->blk_open && s->blk_thinking == thinking) return;
    sse_block_close(s);
    if (thinking)
        sse_emitf(s, "content_block_start",
            "{\"type\":\"content_block_start\",\"index\":%d,"
             "\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}",
            s->blk_index);
    else
        sse_emitf(s, "content_block_start",
            "{\"type\":\"content_block_start\",\"index\":%d,"
             "\"content_block\":{\"type\":\"text\",\"text\":\"\"}}",
            s->blk_index);
    s->blk_open = 1;
    s->blk_thinking = thinking;
    s->blk_any = 1;
}

/* One text delta. `esc` must already be JSON-escaped (json_escape_text). */
static void sse_delta(idletoken_sse *s, const char *esc) {
    if (!esc[0]) return;
    if (s->anthropic) {
        sse_block_open(s, 0);
        sse_emitf(s, "content_block_delta",
            "{\"type\":\"content_block_delta\",\"index\":%d,"
             "\"delta\":{\"type\":\"text_delta\",\"text\":\"%s\"}}",
            s->blk_index, esc);
    } else {
        sse_emitf(s, NULL,
            "{\"id\":\"chatcmpl_idletoken_%s\",\"object\":\"chat.completion.chunk\","
             "\"created\":%lld,\"model\":\"%s\","
             "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%s\"},"
                           "\"finish_reason\":null}]}",
            s->id, s->created, coord_model()->id, esc);
    }
}

/* One reasoning delta: the model's thinking, which both protocols carry in a
 * channel of its own instead of inside the answer — `delta.reasoning_content`
 * on the OpenAI face (what the engine itself emits, and what the OpenAI-
 * compatible ecosystem reads), a thinking block on the Anthropic one.
 *
 * Keeping it out of `content` is not cosmetic: a client that concatenates
 * deltas would otherwise paste the scratchpad into the answer, and the next
 * turn would send that back as if the model had said it. */
static void sse_delta_reasoning(idletoken_sse *s, const char *esc) {
    if (!esc[0]) return;
    if (s->anthropic) {
        sse_block_open(s, 1);
        sse_emitf(s, "content_block_delta",
            "{\"type\":\"content_block_delta\",\"index\":%d,"
             "\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"%s\"}}",
            s->blk_index, esc);
    } else {
        sse_emitf(s, NULL,
            "{\"id\":\"chatcmpl_idletoken_%s\",\"object\":\"chat.completion.chunk\","
             "\"created\":%lld,\"model\":\"%s\","
             "\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"%s\"},"
                           "\"finish_reason\":null}]}",
            s->id, s->created, coord_model()->id, esc);
    }
}

/* Trailer: usage + stop reason + the protocol's end-of-stream marker. */
/* The SSE event for a failure partway through generation.
 *
 * On the streaming path the deltas have already gone out and the HTTP status can
 * no longer be changed, so the only place left to tell the truth is the stream
 * itself. Each protocol has its own convention: OpenAI clients look for an
 * `error` object inside `data:`, while Anthropic has a dedicated `error` event
 * type. */
static void sse_error(idletoken_sse *s, const char *msg) {
    if (!s || s->failed) return;
    if (s->anthropic)
        sse_emitf(s, "error",
                  "{\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"%s\"}}", msg);
    else
        sse_emitf(s, NULL,
                  "{\"error\":{\"type\":\"api_error\",\"message\":\"%s\"}}", msg);
}

/* Keepalive + progress during prefill.
 *
 * Prefill on a LAN cluster is minutes, not milliseconds, and it used to be
 * minutes of ABSOLUTE SILENCE on the socket: sse_begin ran only after the last
 * chunk. Any client with a read timeout — ours has one, 300s — kills the
 * request and shows the raw OS error ("os error 10060" on Windows, which is
 * just WSAETIMEDOUT). Turn one was short enough to land inside the window and
 * turn two was not, so the client looked like it broke after a couple of
 * rounds. Now bytes flow the whole way through.
 *
 * The progress line is an SSE **comment** (`: prefill 128/512`). The spec says
 * a line starting with ':' is ignored, so Claude Code and every OpenAI client
 * skip it; our own client parses it to show "processing the prompt" instead of
 * a blank bubble. Anthropic additionally gets a real `ping` event, which is
 * what the upstream API sends for exactly this purpose. */
static void sse_prefill_tick(idletoken_sse *s, int done, int total, int reused) {
    if (!s || s->failed) return;
    /* `reused` is how many prompt tokens came from the KV cache. It is reported
     * separately and not merely implied by the starting `done`, because the two
     * cases have to be TELLABLE APART on screen: "120/135" (a hit, 15 tokens of
     * real work) and "0/135" (a miss, the whole prompt recomputed) look
     * identical while they scroll past, and a user watching that reasonably
     * concludes the cache is doing nothing. */
    char line[96];
    int n = snprintf(line, sizeof(line), ": prefill %d/%d reuse=%d\n\n", done, total, reused);
    if (n < 0 || (size_t)n >= sizeof(line)) return;
    if (idletoken_sendall(s->fd, line, (size_t)n) < 0) { s->failed = 1; return; }
    if (s->anthropic) sse_emitf(s, "ping", "{\"type\":\"ping\"}");
}

static void sse_anthropic_finish_event(idletoken_sse *s, const char *stop_reason,
                                       const char *stop_sequence, size_t stop_len,
                                       int n_output, int cached) {
    const char *prefix = stop_sequence ? "\"" : "";
    const char *value = stop_sequence ? stop_sequence : "null";
    const size_t value_len = stop_sequence ? stop_len : 4;
    const char *suffix = stop_sequence ? "\"" : "";
    size_t cap = value_len + 512;
    char *body = (char *)malloc(cap);
    if (!body || value_len > INT_MAX) {
        free(body);
        s->failed = 1;
        return;
    }
    int n = snprintf(body, cap,
        "{\"type\":\"message_delta\","
         "\"delta\":{\"stop_reason\":\"%s\",\"stop_sequence\":%s%.*s%s},"
         "\"usage\":{\"output_tokens\":%d},"
         "\"cache_hit\":%s,\"cached_tokens\":%d}",
        stop_reason, prefix, (int)value_len, value, suffix, n_output,
        cached > 0 ? "true" : "false", cached > 0 ? cached : 0);
    if (n < 0 || (size_t)n >= cap ||
        idletoken_http_sse_event(s->fd, "message_delta", body, (size_t)n) != 0)
        s->failed = 1;
    free(body);
}

static void sse_openai_finish_event(idletoken_sse *s, const char *finish_reason,
                                    const char *stop_sequence, size_t stop_len,
                                    int n_input, int n_output, int cached) {
    const char *prefix = stop_sequence ? "\"" : "";
    const char *value = stop_sequence ? stop_sequence : "null";
    const size_t value_len = stop_sequence ? stop_len : 4;
    const char *suffix = stop_sequence ? "\"" : "";
    size_t cap = value_len + 768;
    char *body = (char *)malloc(cap);
    if (!body || value_len > INT_MAX) {
        free(body);
        s->failed = 1;
        return;
    }
    int n = snprintf(body, cap,
        "{\"id\":\"chatcmpl_idletoken_%s\",\"object\":\"chat.completion.chunk\","
         "\"created\":%lld,\"model\":\"%s\","
         "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
         "\"idletoken_stop_sequence\":%s%.*s%s,"
         "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,"
                     "\"total_tokens\":%d},"
         "\"cache_hit\":%s,\"cached_tokens\":%d}",
        s->id, s->created, coord_model()->id, finish_reason,
        prefix, (int)value_len, value, suffix,
        n_input, n_output, n_input + n_output,
        cached > 0 ? "true" : "false", cached > 0 ? cached : 0);
    if (n < 0 || (size_t)n >= cap ||
        idletoken_http_sse_event(s->fd, NULL, body, (size_t)n) != 0)
        s->failed = 1;
    free(body);
}

static void sse_finish_matched(idletoken_sse *s, int n_input, int n_output,
                               int eos_stop, int cached,
                               const char *stop_sequence, size_t stop_len) {
    if (cached < 0) cached = 0;
    if (s->anthropic) {
        /* A generation that produced nothing at all still owes the client the
         * shape this path has always sent — one empty text block — rather than
         * a message with no content blocks. */
        if (!s->blk_any) sse_block_open(s, 0);
        sse_block_close(s);
        sse_anthropic_finish_event(s, eos_stop ? "end_turn" : "max_tokens",
                                   stop_sequence, stop_len, n_output, cached);
        sse_emitf(s, "message_stop", "{\"type\":\"message_stop\"}");
    } else {
        sse_openai_finish_event(s, eos_stop ? "stop" : "length",
                                stop_sequence, stop_len,
                                n_input, n_output, cached);
        sse_emitf(s, NULL, "[DONE]");
    }
}
