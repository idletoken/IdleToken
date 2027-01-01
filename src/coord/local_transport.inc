#define LLAMA_HEALTH_TIMEOUT_MS 2000
/* Bounded waiting on the engine while relaying inference (see
 * idletoken_llama_http_watch). The slice only bounds how often we get to look
 * around; it is NOT a deadline for the engine. */
#define LLAMA_READ_SLICE_MS     5000
/* A departed caller should release the single local inference slot promptly.
 * This is only the socket wake-up cadence; it is not an engine deadline. */
#define LLAMA_CANCEL_SLICE_MS    250
/* Silence shorter than this is ordinary prefill on a large model — do not go
 * knocking. Past it, ask the engine whether it is still there, no more often
 * than LLAMA_PROBE_EVERY_MS. */
#define LLAMA_SILENCE_GRACE_MS 15000
#define LLAMA_PROBE_EVERY_MS   10000
static long long llama_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static void llama_sleep_ms(int ms) {
#ifdef _WIN32
    Sleep((DWORD)ms);
#else
    struct timespec ts = { ms / 1000, (long)(ms % 1000) * 1000000L };
    nanosleep(&ts, NULL);
#endif
}

const char *idletoken_llama_state_name(idletoken_llama_state st) {
    switch (st) {
        case IDLETOKEN_LLAMA_OFF:        return "off";
        case IDLETOKEN_LLAMA_STARTING:   return "starting";
        case IDLETOKEN_LLAMA_READY:      return "ready";
        case IDLETOKEN_LLAMA_RESTARTING: return "restarting";
        case IDLETOKEN_LLAMA_FAILED:     return "failed";
    }
    return "unknown";
}

/* --- HTTP client ---------------------------------------------------------- */

static ssize_t conn_recv(int fd, void *buf, size_t cap) {
#ifdef _WIN32
    int r = recv((SOCKET)fd, (char *)buf, cap > INT_MAX ? INT_MAX : (int)cap, 0);
    return (ssize_t)r;
#else
    ssize_t r;
    do { r = recv(fd, buf, cap, 0); } while (r < 0 && errno == EINTR);
    return r;
#endif
}

static void conn_set_timeout(int fd, int timeout_ms) {
    if (timeout_ms <= 0) return;
#ifdef _WIN32
    DWORD tv = (DWORD)timeout_ms;
    setsockopt((SOCKET)fd, SOL_SOCKET, SO_RCVTIMEO, (const char *)&tv, sizeof(tv));
    setsockopt((SOCKET)fd, SOL_SOCKET, SO_SNDTIMEO, (const char *)&tv, sizeof(tv));
#else
    struct timeval tv = { timeout_ms / 1000, (timeout_ms % 1000) * 1000 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
}

/* Case-insensitive substring search inside the raw header block. */
static const char *hdr_find(const char *hay, size_t hay_len, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0 || nlen > hay_len) return NULL;
    for (size_t i = 0; i + nlen <= hay_len; i++) {
        size_t j = 0;
        while (j < nlen) {
            char a = hay[i + j], b = needle[j];
            if (a >= 'A' && a <= 'Z') a = (char)(a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = (char)(b - 'A' + 'a');
            if (a != b) break;
            j++;
        }
        if (j == nlen) return hay + i;
    }
    return NULL;
}

static ssize_t conn_recv_watched(idletoken_llama_conn *c, void *dst, size_t cap);

/* Private diagnostics: never retain an endpoint or response body. */
typedef struct {
    const char *stage;
    const char *error_domain;
    int system_error;
    int status;
    long long elapsed_ms;
    int vision;
    unsigned app_features;
} llama_health_diag;

static int conn_last_error(void) {
#ifdef _WIN32
    return WSAGetLastError();
#else
    return errno;
#endif
}

static void conn_clear_error(void) {
#ifdef _WIN32
    WSASetLastError(0);
#else
    errno = 0;
#endif
}

static void health_socket_error(llama_health_diag *diag, int error) {
    if (!diag) return;
#ifdef _WIN32
    diag->error_domain = "winsock";
#else
    diag->error_domain = "errno";
#endif
    diag->system_error = error;
}

static int llama_http_open_impl(const char *endpoint, const char *method,
                                const char *path,
                                const char *body, size_t body_len,
                                int timeout_ms, int downstream_fd,
                                const char *watch_endpoint,
                                idletoken_llama_conn *c, llama_health_diag *diag,
                                const char *extra_header) {
    memset(c, 0, sizeof(*c));
    c->fd = -1;
    c->cancel_fd = downstream_fd;
    c->idle_timeout_ms = timeout_ms;
    c->watch = watch_endpoint;
    c->slice_ms = downstream_fd >= 0 ? LLAMA_CANCEL_SLICE_MS
                                     : (watch_endpoint ? LLAMA_READ_SLICE_MS : 0);
    c->content_left = -1;

    if (!endpoint || !endpoint[0]) return -1;
    int is_unix = strncmp(endpoint, "unix:", 5) == 0;
    const char *private_header = extra_header ? extra_header : "";
    const char *host_hdr = is_unix ? "localhost" : endpoint;
    if (diag) { diag->stage = "connect"; conn_clear_error(); }
    int fd = is_unix ? idletoken_connect_unix(endpoint + 5)
                     : idletoken_connect_tcp(endpoint);
    if (fd < 0) {
        health_socket_error(diag, conn_last_error());
        return -1;
    }
    /* Keep the caller's ordinary timeout while sending. The short cancellation
     * slice is installed only after the complete request is on loopback; using
     * it for send would reject a legitimate large prompt after 250 ms. */
    conn_set_timeout(fd, timeout_ms);

    char head[512];
    int hn = snprintf(head, sizeof(head),
                      "%s %s HTTP/1.1\r\n"
                      "Host: %s\r\n"
                      "Content-Type: application/json\r\n"
                      "Content-Length: %zu\r\n"
                      "%sConnection: close\r\n\r\n",
                      method, path, host_hdr, body_len, private_header);
    if (hn < 0 || (size_t)hn >= sizeof(head)) { idletoken_close_fd(fd); return -1; }
    if (diag) { diag->stage = "send"; conn_clear_error(); }
    if (idletoken_sendall(fd, head, (size_t)hn) < 0 ||
        (body_len && idletoken_sendall(fd, body, body_len) < 0)) {
        health_socket_error(diag, conn_last_error());
        idletoken_close_fd(fd);
        return -1;
    }
    c->fd = fd;
    if (c->slice_ms > 0) conn_set_timeout(fd, c->slice_ms);

    /* Read until the header terminator; whatever follows it stays buffered. */
    if (diag) diag->stage = "header";
    size_t hdr_end = 0;
    for (;;) {
        if (c->blen + 1 >= sizeof(c->buf)) {
            idletoken_close_fd(fd);
            c->fd = -1;
            return -1;
        }
        if (diag) conn_clear_error();
        ssize_t r = c->slice_ms > 0
            ? conn_recv_watched(c, c->buf + c->blen,
                                sizeof(c->buf) - 1 - c->blen)
            : conn_recv(fd, c->buf + c->blen,
                        sizeof(c->buf) - 1 - c->blen);
        if (r <= 0) {
            health_socket_error(diag, r < 0 ? conn_last_error() : 0);
            idletoken_close_fd(fd);
            c->fd = -1;
            return -1;
        }
        c->blen += (size_t)r;
        c->buf[c->blen] = '\0';
        char *sep = strstr(c->buf, "\r\n\r\n");
        if (sep) { hdr_end = (size_t)(sep - c->buf) + 4; break; }
    }

    /* Status line: "HTTP/1.1 200 OK". */
    if (c->blen < 12 || strncmp(c->buf, "HTTP/1.", 7) != 0) {
        idletoken_close_fd(fd);
        c->fd = -1;
        return -1;
    }
    c->status = atoi(c->buf + 9);
    if (diag) diag->status = c->status;

    const char *te = hdr_find(c->buf, hdr_end, "transfer-encoding:");
    if (te && hdr_find(te, hdr_end - (size_t)(te - c->buf), "chunked"))
        c->chunked = 1;
    const char *cl = hdr_find(c->buf, hdr_end, "content-length:");
    if (cl && !c->chunked) {
        cl += strlen("content-length:");
        while (*cl == ' ' || *cl == '\t') cl++;
        c->content_left = atoll(cl);
    }

    c->boff = hdr_end;   /* leftover payload bytes start here */
    return 0;
}

int idletoken_llama_http_open(const char *endpoint, const char *method,
                              const char *path,
                              const char *body, size_t body_len,
                              int timeout_ms, idletoken_llama_conn *c) {
    return llama_http_open_impl(endpoint, method, path, body, body_len,
                                timeout_ms, -1, NULL, c, NULL, NULL);
}

int idletoken_llama_http_open_relay(const char *endpoint, const char *method,
                                    const char *path,
                                    const char *body, size_t body_len,
                                    int timeout_ms, int downstream_fd,
                                    idletoken_llama_conn *c) {
    return llama_http_open_impl(endpoint, method, path, body, body_len,
                                timeout_ms, downstream_fd, endpoint, c, NULL, NULL);
}

/* Did that recv fail only because the slice expired, or for a real reason? */
static int conn_recv_timed_out(void) {
#ifdef _WIN32
    int e = WSAGetLastError();
    return e == WSAETIMEDOUT || e == WSAEWOULDBLOCK;
#else
    return errno == EAGAIN || errno == EWOULDBLOCK;
#endif
}

static int llama_health_probe(const char *endpoint, llama_health_diag *diag, const idletoken_llama *local);

/* A health probe uses another connection. Data can arrive on this stream
 * while that probe fails. Only an actual positive read proves recovery;
 * readability alone also includes EOF/reset. This connection has one reader. */
static ssize_t conn_recv_available(int fd, void *dst, size_t cap) {
    fd_set rd;
    struct timeval tv = {0, 0};
    FD_ZERO(&rd);
#ifdef _WIN32
    FD_SET((SOCKET)fd, &rd);
#else
    if (fd < 0 || fd >= FD_SETSIZE) return -1;
    FD_SET(fd, &rd);
#endif
    if (select(fd + 1, &rd, NULL, NULL, &tv) <= 0) return -1;
#ifdef _WIN32
    return conn_recv(fd, dst, cap);
#else
    return recv(fd, dst, cap, MSG_DONTWAIT);
#endif
}

/* recv() with the bounded-wait policy applied (see idletoken_llama_http_watch).
 *
 * EVERY read goes through here. Routing only one of the two readers through it
 * is worse than routing neither: idletoken_llama_http_watch sets SO_RCVTIMEO on
 * the socket, so a reader that does not know about slices sees an ordinary
 * timeout and calls the stream dead — which would kill any prefill silent for
 * longer than one slice, i.e. every large model. Measured: with only
 * conn_raw_read converted, a frozen engine was reported as `decode_failed`
 * after 5s and the liveness check never ran at all. */
static ssize_t conn_recv_watched(idletoken_llama_conn *c, void *dst, size_t cap) {
    for (;;) {
        if (c->cancel_fd >= 0 && idletoken_peer_closed(c->cancel_fd)) {
            c->cancelled = 1;
            c->eof = 1;
            fprintf(stderr,
                    "coord: llama-sidecar: downstream client disconnected — "
                    "cancelling its engine request\n");
            return -1;
        }
        ssize_t r = conn_recv(c->fd, dst, cap);
        if (r >= 0) {                      /* any byte means the engine is there */
            c->silent_ms = 0;
            c->probed_at_ms = 0;
            return r;
        }
        /* Not watching, or a genuine socket error: unchanged behaviour. */
        if (c->slice_ms <= 0 || !conn_recv_timed_out()) return r;
        c->silent_ms += c->slice_ms;
        if (c->cancel_fd >= 0 && idletoken_peer_closed(c->cancel_fd)) {
            c->cancelled = 1;
            c->eof = 1;
            fprintf(stderr,
                    "coord: llama-sidecar: downstream client disconnected — "
                    "cancelling its engine request\n");
            return -1;
        }
        if (c->idle_timeout_ms > 0 && c->silent_ms >= c->idle_timeout_ms) {
            c->eof = 1;
            return -1;
        }
        if (!c->watch || c->silent_ms < LLAMA_SILENCE_GRACE_MS ||
            c->silent_ms - c->probed_at_ms < LLAMA_PROBE_EVERY_MS)
            continue;                      /* still plausibly just a long prefill */
        c->probed_at_ms = c->silent_ms;
        llama_health_diag health;
        if (llama_health_probe(c->watch, &health, NULL)) continue;
        if (c->cancel_fd >= 0 && idletoken_peer_closed(c->cancel_fd)) {
            c->cancelled = 1;
            c->eof = 1;
            return -1;
        }
        r = conn_recv_available(c->fd, dst, cap);
        fprintf(stderr,
                "coord: llama-sidecar: health probe failed: stage=%s status=%d "
                "error_domain=%s system_error=%d elapsed_ms=%lld "
                "silence_nominal_ms=%lld stream_recovered=%d\n",
                health.stage, health.status, health.error_domain,
                health.system_error, health.elapsed_ms, c->silent_ms, r > 0);
        if (r > 0) {
            c->silent_ms = 0;
            c->probed_at_ms = 0;
            return r;
        }
        /* Health failed and this stream has no actual data to recover. Keep
         * the original failure policy. The check is PER CONNECTION, keeping
         * this to one lost
         * request: the other pool threads go on serving their own slots.
         * (Until the pool landed on 2026-08-18 this thread was the
         * coordinator's only executor, so parking here stopped everything —
         * that is the failure the check was written for, and the reason it
         * still matters is that a dead relay must not become a dead machine.) */
        fprintf(stderr,
                "coord: llama-sidecar: the engine stopped answering (%lldms of accumulated receive timeouts, "
                "and GET /health no longer succeeds) — failing this request rather than "
                "waiting forever; other in-flight requests are unaffected\n",
                c->silent_ms);
        c->eof = 1;
        return -1;
    }
}

/* One raw payload byte (post-header stream): buffered leftover first, then the
 * socket. Returns 0..255, or -1 on EOF/error. */
static int conn_byte(idletoken_llama_conn *c) {
    if (c->boff >= c->blen) {
        ssize_t r = conn_recv_watched(c, c->buf, sizeof(c->buf));
        if (r <= 0) return -1;
        c->boff = 0;
        c->blen = (size_t)r;
    }
    return (unsigned char)c->buf[c->boff++];
}

static ssize_t conn_raw_read(idletoken_llama_conn *c, void *dst, size_t cap) {
    if (cap == 0) return 0;
    if (c->boff < c->blen) {
        size_t have = c->blen - c->boff;
        if (have > cap) have = cap;
        memcpy(dst, c->buf + c->boff, have);
        c->boff += have;
        return (ssize_t)have;
    }
    return conn_recv_watched(c, dst, cap);
}

void idletoken_llama_http_watch(idletoken_llama_conn *c, const char *endpoint) {
    if (!c || c->fd < 0) return;
    c->slice_ms     = LLAMA_READ_SLICE_MS;
    c->watch        = endpoint;
    c->cancel_fd    = -1;
    c->silent_ms    = 0;
    c->probed_at_ms = 0;
    conn_set_timeout(c->fd, LLAMA_READ_SLICE_MS);
}

ssize_t idletoken_llama_http_read(idletoken_llama_conn *c, void *dst, size_t cap) {
    if (c->eof || c->fd < 0 || cap == 0) return 0;

    if (!c->chunked) {
        size_t want = cap;
        if (c->content_left >= 0) {
            if (c->content_left == 0) { c->eof = 1; return 0; }
            if ((long long)want > c->content_left) want = (size_t)c->content_left;
        }
        ssize_t r = conn_raw_read(c, dst, want);
        if (r <= 0) {
            c->eof = 1;
            if (r < 0) return -1;
            /* EOF before Content-Length ran out is a transport error; with no
             * Content-Length (close-delimited body) it is the normal end. */
            return c->content_left > 0 ? -1 : 0;
        }
        if (c->content_left > 0) c->content_left -= r;
        return r;
    }

    /* chunked */
    while (c->chunk_left == 0) {
        /* chunk-size line: HEX[;ext]CRLF (a stray CRLF may precede it — the
         * terminator of the previous chunk when we consumed it lazily). */
        char line[64];
        size_t ll = 0;
        for (;;) {
            int b = conn_byte(c);
            if (b < 0) { c->eof = 1; return -1; }
            if (b == '\n') break;
            if (b != '\r' && ll + 1 < sizeof(line)) line[ll++] = (char)b;
        }
        line[ll] = '\0';
        if (ll == 0) continue;   /* the CRLF terminating the previous chunk */
        long long sz = strtoll(line, NULL, 16);
        if (sz < 0) { c->eof = 1; return -1; }
        if (sz == 0) {
            /* last chunk: drain optional trailers up to the blank line */
            int prev_nl = 0;
            for (;;) {
                int b = conn_byte(c);
                if (b < 0) break;
                if (b == '\n') { if (prev_nl) break; prev_nl = 1; }
                else if (b != '\r') prev_nl = 0;
            }
            c->eof = 1;
            return 0;
        }
        c->chunk_left = sz;
    }

    size_t want = cap;
    if ((long long)want > c->chunk_left) want = (size_t)c->chunk_left;
    ssize_t r = conn_raw_read(c, dst, want);
    if (r <= 0) { c->eof = 1; return -1; }
    c->chunk_left -= r;
    return r;
}

char *idletoken_llama_http_read_all(idletoken_llama_conn *c, size_t *out_len,
                                    size_t max_bytes) {
    size_t cap = 8192, len = 0;
    char *buf = malloc(cap);
    if (!buf) return NULL;
    for (;;) {
        if (len + 4096 + 1 > cap) {
            if (cap >= max_bytes) { free(buf); return NULL; }
            size_t ncap = cap * 2;
            char *nb = realloc(buf, ncap);
            if (!nb) { free(buf); return NULL; }
            buf = nb;
            cap = ncap;
        }
        ssize_t r = idletoken_llama_http_read(c, buf + len, 4096);
        if (r < 0) { free(buf); return NULL; }
        if (r == 0) break;
        len += (size_t)r;
    }
    buf[len] = '\0';
    if (out_len) *out_len = len;
    return buf;
}

void idletoken_llama_http_close(idletoken_llama_conn *c) {
    if (c->fd >= 0) idletoken_close_fd(c->fd);
    c->fd = -1;
}

/* --- readiness probe ------------------------------------------------------ */

/* READY means GET /health answered 200 with EXACTLY {"status":"ok"}.
 * idletoken-server binds its port while the model is still loading and answers
 * 503 {"error":{"message":"Loading model",...}} there — a status-only or
 * connect-only check reports ready long before the model exists (this exact
 * mistake invalidated three measurement runs; see the header comment). */
static int llama_health_probe(const char *endpoint, llama_health_diag *diag, const idletoken_llama *local) {
    const long long package_pid = local ? local->pid : 0;
    const long long started_ms = llama_now_ms();
    *diag = (llama_health_diag){"connect", "none", 0, 0, 0, 0, 0};
    idletoken_llama_conn c;
    if (llama_http_open_impl(endpoint, "GET", package_pid ? "/ready" : "/health", NULL, 0,
            LLAMA_HEALTH_TIMEOUT_MS, -1, NULL, &c, diag, NULL) != 0) {
        diag->elapsed_ms = llama_now_ms() - started_ms;
        return 0;
    }
    /* Keep the old status/body acceptance rule and socket timeout. A bounded
     * stack buffer lets us capture body-read errors before close/free/logging. */
    char body[4096];
    size_t blen = 0;
    int complete = 0;
    diag->stage = "body";
    while (blen + 1 < sizeof(body)) {
        conn_clear_error();
        ssize_t n = idletoken_llama_http_read(&c, body + blen, sizeof(body) - blen - 1);
        if (n < 0) { health_socket_error(diag, conn_last_error()); break; }
        if (n == 0) { complete = 1; break; }
        blen += (size_t)n;
    }
    if (blen + 1 == sizeof(body)) {
        char extra;
        conn_clear_error();
        ssize_t n = idletoken_llama_http_read(&c, &extra, 1);
        if (n == 0) complete = 1;
        else if (n < 0) health_socket_error(diag, conn_last_error());
        else diag->stage = "body_limit";
    }
    idletoken_llama_http_close(&c);
    diag->elapsed_ms = llama_now_ms() - started_ms;
    if (!complete || memchr(body, 0, blen)) return 0;
    /* Only a 200 claims readiness. During cold startup the adapter answers
     * 503 loading before it has a PID-bound receipt or capability flags.
     * Preserve the status (including fatal 500) for the supervisor. */
    if (c.status != 200) {
        diag->stage = "status";
        return 0;
    }
    body[blen] = '\0';
    /* trim surrounding whitespace before the exact compare */
    char *b = body;
    while (*b == ' ' || *b == '\t' || *b == '\r' || *b == '\n') b++;
    char *e = b + strlen(b);
    while (e > b && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\n')) *--e = '\0';
    if (package_pid && local->local.review_sha256[0]) {
        /* Require the adapter to have received and reproduced the review
         * before checking the existing byte-exact PID and identity fields. */
        char suffix[96];
        int n = snprintf(suffix, sizeof suffix, ",\"reviewSha256\":\"%s\"}", local->local.review_sha256);
        if (n <= 0 || (size_t)n >= sizeof suffix || e - b <= n || strcmp(e - n, suffix)) {
            diag->stage = "body_match";
            return 0;
        }
        e -= n;
        e[0] = '}';
        e[1] = '\0';
        ++e; /* one past the shortened document, including its final brace */
    }
    /* The desktop opts into a byte-exact pair of capability flags only
     * for a reviewed built-in adapter. Never infer these bits on a signed
     * extension or let them weaken the expected PID, identity or digest. */
    unsigned app = 0;
    if (package_pid && !local->local.target[0] && !local->local.program_sha256[0]) {
        const char *caps = getenv("IDLETOKEN_APP_CAPS");
        if (caps && !strcmp(caps, "1")) {
            if (!local->local.review_sha256[0]) return 0;
            static const struct { const char *suffix; unsigned bits; } claims[] = {
                {",\"tools\":false,\"structured\":false}", 0},
                {",\"tools\":true,\"structured\":false}", 1},
                {",\"tools\":false,\"structured\":true}", 4},
                {",\"tools\":true,\"structured\":true}", 5}
            };
            int matched = 0;
            for (size_t i = 0; i < sizeof claims / sizeof claims[0]; ++i) {
                const size_t n = strlen(claims[i].suffix);
                if ((size_t)(e-b) <= n || strcmp(e-n, claims[i].suffix)) continue;
                app = claims[i].bits;
                e -= n;
                e[0] = '}';
                e[1] = '\0';
                matched = 1;
                break;
            }
            if (!matched) { diag->stage = "body_match"; return 0; }
        } else {
            app = 1; /* pre-negotiation built-in adapter */
        }
    }
    char expected[1024] = "{\"status\":\"ok\"}";
    if (package_pid && local->local.target[0]) {
        const idletoken_local_package *p = &local->local;
        int len = snprintf(expected, sizeof expected,
            "{\"status\":\"ok\",\"api\":2,\"pid\":%lld,\"key\":\"%s\",\"model\":\"%s\","
            "\"quant\":\"%s\",\"ctx\":%u,\"targetId\":\"%s\",\"deviceFingerprint\":\"%s\","
            "\"features\":%s,\"maxVramMb\":%s,\"maxRamMb\":%s,"
            "\"programSha256\":\"%s\",\"configurationSha256\":\"%s\"}",
            package_pid, p->key, p->model, p->quant, (unsigned)local->ctx_size,
            p->target, p->device_sha256, p->features, p->max_vram_mb, p->max_ram_mb,
            p->program_sha256, p->configuration_sha256);
        if (len <= 0 || (size_t)len >= sizeof expected) return 0;
        diag->vision = strstr(p->features, "\"vision\"") != NULL;
    } else if (package_pid && local->local.program_sha256[0]) {
        const idletoken_local_package *p = &local->local;
        int len = snprintf(expected, sizeof expected,
            "{\"status\":\"ok\",\"pid\":%lld,\"key\":\"%s\",\"model\":\"%s\",\"quant\":\"%s\","
            "\"ctx\":%u,\"cc\":%s,\"programSha256\":\"%s\",\"configurationSha256\":\"%s\"}",
            package_pid, p->key, p->model, p->quant, (unsigned)local->ctx_size, p->cc,
            p->program_sha256, p->configuration_sha256);
        if (len <= 0 || (size_t)len >= sizeof expected) return 0;
#ifdef IDLETOKEN_HOST_RECEIPT
    } else if (package_pid && IDLETOKEN_HOST_RECEIPT(local)) {
        int v = 0;
        if (idletoken_host_receipt(local, b, expected, sizeof expected, &v)) return 0;
        diag->vision = v;
#endif
    } else if (package_pid) {
        /* Accept exactly these two PID-bound desktop receipts. Keep the
         * signed program/configuration receipt above byte-for-byte strict. */
        snprintf(expected, sizeof expected, "{\"status\":\"ok\",\"pid\":%lld,\"vision\":true}", package_pid);
        if (strcmp(b, expected) == 0)
            diag->vision = 1;
        else
            snprintf(expected, sizeof expected, "{\"status\":\"ok\",\"pid\":%lld}", package_pid);
    }
    int ok = strcmp(b, expected) == 0;
    if (ok) diag->app_features = app | (diag->vision ? 2u : 0u);
    diag->stage = ok ? "ok" : "body_match";
    return ok;
}
