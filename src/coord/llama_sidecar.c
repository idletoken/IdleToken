/* llama_sidecar.c — spawn + supervise a local idletoken-server (WS-B1).
 *
 * See include/idletoken_llama_sidecar.h for the contract. Design notes:
 *
 *  - One monitor thread per sidecar drives the whole state machine; the HTTP
 *    handlers only take mutex-protected snapshots. The thread polls every
 *    LLAMA_POLL_MS: reaps the child (waitpid WNOHANG), probes /health while
 *    STARTING, and respawns after the backoff while RESTARTING.
 *
 *  - Backoff mirrors the client supervisor (client/src-tauri/src/engine.rs):
 *    2s, 4s, 8s, 16s, 30s; the 6th consecutive quick crash latches FAILED.
 *    "Quick" means the child never reached STABLE_UPTIME_MS of READY uptime.
 *
 *  - The child's stdout/stderr go to a log file of their own, opened in the
 *    child after fork. idletoken-server's default log level prints request
 *    metadata but no prompt text; we deliberately pass NO extra verbosity
 *    flags (no -v, never --log-prompts-dir) so that stays true. The
 *    coordinator's own stderr never carries engine output at all.
 */
#include "idletoken_llama_sidecar.h"
#include "idletoken_muse.h"
#include "idletoken_net.h"

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include <sys/stat.h>   /* engine-log size at spawn (see llama_scan_log) */

#ifdef _WIN32
  #include <winsock2.h>
  #include <windows.h>
#else
  #include <dirent.h>
  #include <fcntl.h>
  #include <signal.h>
  #include <sys/socket.h>
  #include <sys/wait.h>
  #include <unistd.h>
  #ifdef __linux__
    #include <sys/prctl.h>
  #endif
#endif

#define LLAMA_POLL_MS          300     /* monitor loop cadence */
#define LLAMA_MAX_QUICK_RESTARTS 5     /* = engine.rs MAX_QUICK_RESTARTS */
#define LLAMA_STABLE_UPTIME_MS 60000   /* = engine.rs STABLE_UPTIME_MS */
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
#define LLAMA_ARGV_MAX 80
#define LLAMA_CLUSTER_ARGS_MAX 8192

struct idletoken_llama {
    /* config (immutable in product; the legacy sidecar grow test rewrites
     * ctx_size / yarn_orig_ctx under the mutex before respawning) */
    char bin[512];
    char strata_bin[1024];
    int strata_required;
    int strata_nvfp4;
    int strata_active;
    int muse_8k;
    char qwen_model[64];
    char gguf[1024];
    char log_path[512];
    char cluster_args[LLAMA_CLUSTER_ARGS_MAX]; /* RPC placement + optional MoE overrides */
    char ngl_arg[16];         /* coordinator override, or auto/99 policy result */
    char extra_args[1024];    /* IDLETOKEN_LLAMA_ARGS copy, split at spawn */
    char kv_type[12];         /* IDLETOKEN_KV_CACHE_TYPE (validated); "" = f16 default */
    char kv_type_v[12];       /* IDLETOKEN_KV_CACHE_TYPE_V; "" = follow kv_type */
    /* Default MTP for every supported, resource-admitted GGUF (2026-09-30).
     * ngram-mod remains complementary. The planner owns capability and memory;
     * this launcher must never independently guess from a model filename. */
    char spec_type[32];
    char mtp_draft_path[1024];
    char mtp_draft_device[64];
    int  shared;              /* serving OTHER people's requests — see below */
    int  gpu_only;            /* every layer and KV allocation fits the GPU
                               * working-set budget (Hybrid sets this false);
                               * spawn with --poll 0 (the CPU threads would
                               * only busy-wait — measured 11.9 spinning cores
                               * on a fully-offloaded 5060 Ti). */
    uint32_t n_cpu_moe;       /* single-machine MoE Hybrid: --n-cpu-moe N */
    /* Vision tower, or "" for a text-only model / a vision model whose tower is
     * not on disk yet. Passed as --mmproj; the engine turns image input on only
     * when it loads (server-context.cpp: allow_image = mtmd_support_vision). */
    char mmproj[1024];
    /* Which device the tower runs on — ALWAYS a local one, never an RPC device.
     *
     * Not a tuning knob: clip.cpp picks its device with
     * ggml_backend_init_by_type(GPU), which returns the FIRST REGISTERED GPU,
     * and llama.cpp registers RPC devices ahead of local ones. Leave this empty
     * in a cluster and the image's pixels get encoded on a stranger's machine —
     * the same leak as running layer 0 away from the embedding table, except
     * the payload needs no reconstruction at all. The tower is also indivisible
     * (tools/mtmd/ has no tensor_split, no n_gpu_layers, no rpc), so "pin it
     * locally" is the only placement that exists, not a preference. */
    char vision_device[32];
    char grow_dir[300];       /* legacy sidecar-test hook; product passes "" */
    char sock_path[256];      /* AF_UNIX path, or "" for TCP loopback */
    char endpoint[300];       /* "127.0.0.1:<port>" | "unix:<sock_path>" */
    int  port;
    uint32_t ctx_size;        /* context of ONE slot */
    uint32_t yarn_orig_ctx;   /* model's TRAINED window when ctx_size exceeds it
                               * via a vendor-endorsed YaRN extension; 0 = no
                               * RoPE scaling (ctx_size is within the trained
                               * window) */
    int  n_parallel;          /* -np: independent sequences the engine serves */

    /* state (under mu) */
    pthread_mutex_t mu;
    pthread_t tid;
    int  thread_up;
    int  stop;
    idletoken_llama_state state;
    long long pid;            /* 0 = no child */
    int  restarts_total;      /* respawns performed (for /idletoken/v1/stats) */
    int  quick_restarts;      /* consecutive crashes without stable uptime */
    long long spawned_ms;     /* when the current child was exec'd */
    long long became_ready_ms;/* when it last turned READY (0 = never) */
    long long restart_due_ms; /* RESTARTING: when the backoff expires */
    char fail[700];           /* FAILED: the reason, for the API surface */
    /* Engine-log watch (see idletoken_llama_fatal_reason). The log is APPENDED
     * to across runs, so the offset is stamped at each spawn: scanning from 0
     * would re-read a previous run's warning and refuse a start that is fine. */
    long long log_off;
    char fatal[700];          /* startup condition the coordinator must refuse over */
#ifdef _WIN32
    HANDLE child_handle;      /* kept until exit is observed / shutdown */
    HANDLE job;               /* kill-on-close: no orphan on hard coord exit */
#endif
};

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
    int strata;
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
                                idletoken_llama_conn *c, llama_health_diag *diag) {
    memset(c, 0, sizeof(*c));
    c->fd = -1;
    c->cancel_fd = downstream_fd;
    c->idle_timeout_ms = timeout_ms;
    c->watch = watch_endpoint;
    c->slice_ms = downstream_fd >= 0 ? LLAMA_CANCEL_SLICE_MS
                                     : (watch_endpoint ? LLAMA_READ_SLICE_MS : 0);
    c->content_left = -1;

    if (!endpoint || !endpoint[0]) return -1;
    /* "unix:<path>" is the shared-mode transport. The Host header still has to
     * be a name (cpp-httplib does not care which), so a socket endpoint sends
     * "localhost" rather than a filesystem path. */
    int is_unix = strncmp(endpoint, "unix:", 5) == 0;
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
                      "Connection: close\r\n\r\n",
                      method, path, host_hdr, body_len);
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
    if (diag) {
        diag->status = c->status;
        diag->strata = hdr_find(c->buf, hdr_end, "\r\nX-IdleToken-Backend: strata-qwen\r\n") ? 2 :
            (hdr_find(c->buf, hdr_end, "\r\nX-IdleToken-Backend: strata-glimmer\r\n") != NULL);
    }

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
                                timeout_ms, -1, NULL, c, NULL);
}

int idletoken_llama_http_open_relay(const char *endpoint, const char *method,
                                    const char *path,
                                    const char *body, size_t body_len,
                                    int timeout_ms, int downstream_fd,
                                    idletoken_llama_conn *c) {
    return llama_http_open_impl(endpoint, method, path, body, body_len,
                                timeout_ms, downstream_fd, endpoint, c, NULL);
}

int idletoken_llama_http_open_cancelable(const char *endpoint,
                                         const char *method,
                                         const char *path,
                                         const char *body, size_t body_len,
                                         int timeout_ms, int downstream_fd,
                                         idletoken_llama_conn *c) {
    return llama_http_open_impl(endpoint, method, path, body, body_len,
                                timeout_ms, downstream_fd, NULL, c, NULL);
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

static int llama_health_probe(const char *endpoint, llama_health_diag *diag);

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
        if (llama_health_probe(c->watch, &health)) continue;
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
static int llama_health_probe(const char *endpoint, llama_health_diag *diag) {
    const long long started_ms = llama_now_ms();
    *diag = (llama_health_diag){"connect", "none", 0, 0, 0, 0};
    idletoken_llama_conn c;
    if (llama_http_open_impl(endpoint, "GET", "/health", NULL, 0,
            LLAMA_HEALTH_TIMEOUT_MS, -1, NULL, &c, diag) != 0) {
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
    if (!complete) return 0;
    body[blen] = '\0';
    /* trim surrounding whitespace before the exact compare */
    char *b = body;
    while (*b == ' ' || *b == '\t' || *b == '\r' || *b == '\n') b++;
    char *e = b + strlen(b);
    while (e > b && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\n')) *--e = '\0';
    int ok = (c.status == 200) && (strcmp(b, "{\"status\":\"ok\"}") == 0);
    diag->stage = c.status != 200 ? "status" : (ok ? "ok" : "body_match");
    return ok;
}


/* --- spawn ---------------------------------------------------------------- */

/* Locking argv is only half of it. llama.cpp applies environment variables
 * BEFORE the command line (common/arg.cpp common_params_parse_ex: "handle
 * environment variables" runs first), and 138 of its flags carry one. Argv
 * wins for anything we pass — but for anything we DON'T, the environment is in
 * sole control, and the child inherits ours, which the machine's owner sets.
 * LLAMA_ARG_LOG_PROMPTS_DIR does not exist, but LLAMA_ARG_RPC + LLAMA_ARG_DEVICE
 * would move layer 0 onto another machine (breaking the invariant that keeps
 * the prompt recoverable only where the embedding table is), and the next
 * upstream release may add one that matters more.
 *
 * Every managed launch does to the environment what shared mode does to argv: an
 * allow-list whose allowed set is (almost) empty. Everything in the engine's
 * own namespaces goes, and the coordinator-owned RPC variables come back:
 * GGML_RPC_PSK, which the cluster TLS link cannot work without, and
 * GGML_RPC_REQUIRE_MODEL_CACHE, which prevents a sparse cluster GGUF from
 * falling back to weight transfer and disables whole-file mmap prefetch, and
 * GGML_RPC_NODE_LOCAL_MOE, which enables only the same-endpoint CPU-to-GPU
 * selected-expert copy path for a scheduler-approved Hybrid plan.
 * Note this still drops GGML_RPC_ALLOW_PLAINTEXT, which is right:
 * "testing only" is not a thing to honour while holding someone else's prompt.
 *
 * Private diagnostic tuning uses guarded IDLETOKEN_LLAMA_ARGS instead of
 * inherited engine configuration. The managed engine flag also prevents
 * config.ini and LLAMA_ARG_* handlers from changing the admitted plan. */
int idletoken_llama_env_keep(const char *entry) {
    if (!entry || entry[0] == '=') return 1;
    char name[64];
    size_t n = 0;
    while (entry[n] && entry[n] != '=' && n + 1 < sizeof name) {
        const unsigned char c = (unsigned char)entry[n];
        name[n] = c >= 'a' && c <= 'z' ? (char)(c - 'a' + 'A') : (char)c;
        ++n;
    }
    name[n] = '\0';
    /* Windows environment names are case-insensitive. Match prefixes even
     * for oversized names, and exact coordinator-owned exceptions only. */
    if (!strcmp(name, "GGML_RPC_PSK") ||
        !strcmp(name, "GGML_RPC_REQUIRE_MODEL_CACHE") ||
        !strcmp(name, "GGML_RPC_NODE_LOCAL_MOE")) return 1;
    /* GGML_MOE_* is ours: the expert pool and pre-gate prefetch of patch 0006
     * (GGML_MOE_POOL_EXPERTS, GGML_MOE_PREGATE, GGML_MOE_PREGATE_EXTRA,
     * GGML_MOE_POOL_DEBUG). They change where expert bytes live, never what
     * is computed, and the coordinator is the one that sets them. */
    if (strncmp(name, "GGML_MOE_", 9) == 0) return 1;
    return strncmp(name, "LLAMA_", 6) != 0 &&
           strncmp(name, "GGML_", 5) != 0 &&
           strncmp(name, "HF_", 3) != 0;
}

#ifndef _WIN32
extern char **environ;

/* Called in the CHILD between fork and exec. Restart after unsetenv because it
 * rewrites environ. No fixed entry count may leave a later protected variable. */
static int llama_scrub_env(void) {
    for (char **e = environ; *e;) {
        if (idletoken_llama_env_keep(*e)) { ++e; continue; }
        char *name = strdup(*e);
        if (!name) return -1;
        char *eq = strchr(name, '=');
        if (eq) *eq = '\0';
        const int rc = unsetenv(name);
        free(name);
        if (rc != 0) return -1;
        e = environ;
    }
    return 0;
}
#endif

/* Spawn the child. Called with the mutex held (fork+exec does not block).
 * Returns 0 and fills lc->pid / lc->spawned_ms, or -1 with lc->fail set. */
/* ---- KV cache dtype resolution --------------------------------------------
 * IDLETOKEN_KV_CACHE_TYPE (K, with a ~/.idletoken/kv-cache-type file fallback)
 * and IDLETOKEN_KV_CACHE_TYPE_V (V/activations, env only — the file fallback
 * exists for `setx`-over-ssh sessions where the K knob was first needed, and a
 * second file would just be a second thing to leave stale). This is the one
 * engine knob that survives shared mode: a CLOSED set that picks the KV cache
 * dtype for -ctk/-ctv and nothing else, so it cannot weaken the shared-mode
 * hardening — it only trades KV precision for context headroom. Values are
 * the engine's own kv_cache_types list (vendor/llama.cpp common/arg.cpp).
 * An unknown value refuses loudly instead of silently running unquantized:
 * whoever set it meant something, and "ignored" reads as "the engine is
 * broken" three debugging hours later.
 *
 * Shared between spawn (llama_spawn -ctk/-ctv) and planning (coord_main
 * scales kv_bytes_per_token by idletoken_llama_kv_scale) so the memory plan
 * and the engine's actual cache can never disagree. */

/* One quant block covers 32 elements; f16 stores it in 64 bytes. */
static const struct { const char *name; int block_bytes; } kv_dtypes[] = {
    { "f16", 64 }, { "bf16", 64 }, { "q8_0", 34 }, { "q5_1", 24 },
    { "q5_0", 22 }, { "iq4_nl", 18 }, { "q4_1", 20 }, { "q4_0", 18 },
};

static int kv_type_valid(const char *t) {
    for (size_t i = 0; i < sizeof(kv_dtypes) / sizeof(kv_dtypes[0]); i++)
        if (strcmp(t, kv_dtypes[i].name) == 0) return 1;
    return 0;
}

int idletoken_llama_kv_types(char k[12], char v[12], char *err, size_t err_cap) {
    k[0] = v[0] = '\0';
    const char *kt = getenv("IDLETOKEN_KV_CACHE_TYPE");
    char kv_file_buf[16];
    if (!kt || !kt[0]) {
        /* File fallback: a `setx` issued inside an ssh session broadcasts
         * WM_SETTINGCHANGE only within THAT session, so the console desktop's
         * Explorer — and every GUI-launched client under it — keeps the old
         * environment until logoff (measured: two relaunch rounds, variable
         * present in HKCU, absent in the engine argv). A one-line file has no
         * propagation semantics to get wrong. */
        const char *home = getenv("USERPROFILE");
        if (!home) home = getenv("HOME");
        if (home) {
            char p[512];
            snprintf(p, sizeof p, "%s/.idletoken/kv-cache-type", home);
            FILE *f = fopen(p, "rb");
            if (f) {
                kv_file_buf[0] = '\0';
                if (fgets(kv_file_buf, sizeof kv_file_buf, f)) {
                    size_t L = strlen(kv_file_buf);
                    while (L && (kv_file_buf[L - 1] == '\n' || kv_file_buf[L - 1] == '\r' ||
                                 kv_file_buf[L - 1] == ' '  || kv_file_buf[L - 1] == '\t'))
                        kv_file_buf[--L] = '\0';
                    if (L) kt = kv_file_buf;
                }
                fclose(f);
            }
        }
    }
    const char *vt = getenv("IDLETOKEN_KV_CACHE_TYPE_V");
    if (kt && kt[0]) {
        if (!kv_type_valid(kt)) {
            if (err && err_cap)
                snprintf(err, err_cap, "refusing IDLETOKEN_KV_CACHE_TYPE='%s': "
                         "not a KV cache type this engine pin supports "
                         "(f16, bf16, q8_0, q5_1, q5_0, iq4_nl, q4_1, q4_0)", kt);
            return -1;
        }
        snprintf(k, 12, "%s", kt);
    }
    if (vt && vt[0]) {
        if (!kv_type_valid(vt)) {
            if (err && err_cap)
                snprintf(err, err_cap, "refusing IDLETOKEN_KV_CACHE_TYPE_V='%s': "
                         "not a KV cache type this engine pin supports "
                         "(f16, bf16, q8_0, q5_1, q5_0, iq4_nl, q4_1, q4_0)", vt);
            return -1;
        }
        snprintf(v, 12, "%s", vt);
    }
    return 0;
}

double idletoken_llama_kv_scale(const char *ktype, const char *vtype) {
    /* Per-token KV is half K, half V; each half scales by its dtype's block
     * cost relative to f16 (64 bytes per 32 elements). "" = f16, and V
     * follows K when unset — the same resolution the spawn applies. */
    double sk = 1.0, sv;
    for (size_t i = 0; i < sizeof(kv_dtypes) / sizeof(kv_dtypes[0]); i++)
        if (ktype && ktype[0] && strcmp(ktype, kv_dtypes[i].name) == 0)
            sk = kv_dtypes[i].block_bytes / 64.0;
    sv = sk;
    for (size_t i = 0; i < sizeof(kv_dtypes) / sizeof(kv_dtypes[0]); i++)
        if (vtype && vtype[0] && strcmp(vtype, kv_dtypes[i].name) == 0)
            sv = kv_dtypes[i].block_bytes / 64.0;
    return (sk + sv) / 2.0;
}

static int llama_spawn(idletoken_llama *lc) {
    {
        const char *plain = getenv("GGML_RPC_ALLOW_PLAINTEXT");
        if (plain && !strcmp(plain, "1")) {
            /* The engine-side patch prints its own banner, but that lands in
             * the engine log — repeat it HERE so nobody reading only the
             * coordinator log mistakes this cluster for a TLS one. */
            fprintf(stderr,
                    "coord: ==========================================================\n"
                    "coord: == GGML_RPC_ALLOW_PLAINTEXT=1 is set: idletoken-server may  ==\n"
                    "coord: == move tensor traffic WITHOUT TLS. Testing only —      ==\n"
                    "coord: == never run a real cluster this way.                   ==\n"
                    "coord: ==========================================================\n");
        }
    }
    /* A socket file left behind by a killed run makes the engine's bind fail
     * with "address already in use" — AF_UNIX binds a path, and SO_REUSEADDR
     * has nothing to say about that. Clearing it here covers respawns too. */
    if (lc->sock_path[0]) {
#ifdef _WIN32
        DeleteFileA(lc->sock_path);
#else
        unlink(lc->sock_path);
#endif
    }

    /* Start reading the engine log where THIS child will start writing it. The
     * file is shared by every run of this port (append mode), so the previous
     * run's lines must not be attributed to the child we are about to spawn. */
    {
        struct stat lst;
        lc->log_off = (lc->log_path[0] && stat(lc->log_path, &lst) == 0)
                          ? (long long)lst.st_size : 0;
    }

    /* `-c` is the engine's TOTAL KV budget and `-np` divides it (see the header:
     * n_ctx_seq = n_ctx / n_seq_max). Multiply here, in ONE place, so neither
     * platform branch can be the one that forgets and quietly hands every
     * conversation a quarter of its window. */
    const int  npar    = lc->n_parallel > 0 ? lc->n_parallel : 1;
    const uint64_t ctx_total = (uint64_t)lc->ctx_size * (uint64_t)npar;

#ifdef _WIN32
    char portstr[16], ctxstr[24], nparstr[16], cmd[16384], listen_args[320];
    snprintf(portstr, sizeof(portstr), "%d", lc->port);
    snprintf(ctxstr, sizeof(ctxstr), "%llu", (unsigned long long)ctx_total);
    snprintf(nparstr, sizeof(nparstr), "%d", npar);
    /* The engine picks AF_UNIX off the host name alone: a `--host` ending in
     * .sock switches address families (llama.cpp server-http.cpp), and --port
     * is then meaningless, so it is left out rather than logged misleadingly. */
    if (lc->sock_path[0])
        snprintf(listen_args, sizeof(listen_args), "--host \"%s\"", lc->sock_path);
    else
        snprintf(listen_args, sizeof(listen_args), "--host 127.0.0.1 --port %s", portstr);
    /* Must track the real argv below. GPU placement and fit are locked here,
     * so the preview is also evidence that no CPU-offload fitter was enabled. */
    /* K set, V unset → V follows K (mixed dtypes are a deliberate choice, not
     * a default). V set alone keeps K at f16. */
    const char *ctk = lc->kv_type[0] ? lc->kv_type : "f16";
    const char *ctv = lc->kv_type_v[0] ? lc->kv_type_v : ctk;
    char kv_frag[64];
    kv_frag[0] = '\0';
    if (lc->kv_type[0] || lc->kv_type_v[0])
        snprintf(kv_frag, sizeof(kv_frag), " -ctk %s -ctv %s -fa on", ctk, ctv);
    /* Vendor-endorsed context extension: the per-SLOT window (not ctx_total —
     * RoPE positions are per sequence) exceeds the trained one, so tell the
     * engine to YaRN-scale from the trained window up. Same fragment on the
     * POSIX path below — the two spawn paths must not diverge. */
    char yarn_frag[80];
    yarn_frag[0] = '\0';
    if (lc->yarn_orig_ctx)
        snprintf(yarn_frag, sizeof(yarn_frag),
                 " --rope-scaling yarn --rope-scale %.6g --yarn-orig-ctx %u",
                 (double)lc->ctx_size / (double)lc->yarn_orig_ctx,
                 lc->yarn_orig_ctx);
    char moe_frag[72];
    moe_frag[0] = '\0';
    if (lc->n_cpu_moe > 0)
        /* Upstream warns that CPU tensor overrides with mmap lose
         * performance. On a 5060 Ti + Qwen3.5-35B-A3B this raised prefill
         * 31.66 -> 53.12 tok/s and decode 34.19 -> 39.40 tok/s. */
        snprintf(moe_frag, sizeof(moe_frag),
                 " --n-cpu-moe %u --load-mode none", lc->n_cpu_moe);
    /* Slot save/restore across a context-ladder restart. PRIVATE mode only:
     * shared mode keeps --no-slots (above), and a buyer's KV must never land
     * on the provider's disk — the grow there re-prefills instead. Same
     * fragment on the POSIX path below; the two spawn paths must not diverge. */
    char slotsave_frag[340];
    slotsave_frag[0] = '\0';
    if (lc->grow_dir[0] && !lc->shared)
        snprintf(slotsave_frag, sizeof(slotsave_frag),
                 " --slot-save-path \"%s\"", lc->grow_dir);
    /* Vision tower. Same fragment on the POSIX path below; the two spawn paths
     * must not diverge. */
    char mmproj_frag[1040];
    mmproj_frag[0] = '\0';
    if (lc->mmproj[0])
        snprintf(mmproj_frag, sizeof(mmproj_frag), " --mmproj \"%s\"", lc->mmproj);
    /* Pin the tower to a LOCAL device before the child is created. Inherited by
     * the child in private mode; shared mode filters the environment, so the
     * filter below lets this one name through explicitly. Setting it on our own
     * process is harmless — the coordinator never reads it, and every spawn
     * overwrites it with the value for that launch. */
    if (lc->mmproj[0] && lc->vision_device[0])
        SetEnvironmentVariableA("MTMD_BACKEND_DEVICE", lc->vision_device);
    /* `--reasoning auto` = follow the model's template default; the reasoning
     * why it is not "off" any more, and what guards the empty-answer failure
     * instead, is on the POSIX path below. The two spawn paths must not
     * diverge. */
    /* Speculative decoding (admitted MTP plus ngram-mod). Same
     * fragment on the POSIX path below; the two spawn paths must not diverge. */
    char spec_frag[1400];
    spec_frag[0] = '\0';
    if (lc->spec_type[0])
        snprintf(spec_frag, sizeof(spec_frag), " --spec-type %s%s", lc->spec_type,
                 strstr(lc->spec_type, "draft-mtp")
                     ? " --idletoken-mtp-safe --spec-draft-n-max 3 -ctkd f16 -ctvd f16" : "");
    if (lc->mtp_draft_path[0] && strstr(lc->spec_type, "draft-mtp")) {
        size_t used = strlen(spec_frag);
        snprintf(spec_frag + used, sizeof(spec_frag) - used,
                 " --idletoken-mtp-external-safe --spec-draft-model \"%s\" --spec-draft-device %s --spec-draft-ngl all",
                 lc->mtp_draft_path, lc->mtp_draft_device);
    }
    int n = snprintf(cmd, sizeof(cmd),
                     "\"%s\" --idletoken-managed -m \"%s\"%s %s%s%s%s "
                     "-ngl %s --fit off%s --reasoning auto%s%s%s%s -np %s%s%s%s",
                     lc->bin, lc->gguf, mmproj_frag, listen_args,
                     /* Match the measured text profile even after a switch.
                      * Neither engine may reuse a buyer's prefix here. */
                     lc->shared && lc->muse_8k && lc->ctx_size == IDLETOKEN_MUSE_CTX ?
                         " --no-slots --no-cache-prompt -b 2048 -ub 2048 --no-webui --cors-origins localhost" :
                         lc->shared ? " --no-slots" : "",
                     /* --poll 0 rides with GPU_ONLY (see the struct field);
                      * same on the POSIX path — the two must not diverge. */
                     lc->gpu_only ? " --poll 0" : "",
                     slotsave_frag,
                     lc->ngl_arg,
                     moe_frag,
                     spec_frag,
                     lc->ctx_size > 0 ? " -c " : "",
                     lc->ctx_size > 0 ? ctxstr : "",
                     yarn_frag,
                     nparstr, kv_frag,
                     lc->cluster_args[0] ? " " : "", lc->cluster_args);
    if (n < 0 || (size_t)n >= sizeof(cmd)) {
        snprintf(lc->fail, sizeof(lc->fail), "idletoken-server command line is too long");
        return -1;
    }
    if (lc->qwen_model[0]) {
        if (!lc->shared || !lc->sock_path[0] || lc->extra_args[0] ||
            strpbrk(lc->sock_path, "\"\r\n") || strpbrk(lc->gguf, "\"\r\n")) {
            snprintf(lc->fail, sizeof(lc->fail), "invalid Qwen service arguments");
            return -1;
        }
        int len = snprintf(cmd, sizeof cmd,
            "\"%s\" -I -S -B -X utf8 -u -m bridge --model %s --primary \"%s\" --socket \"%s\"",
            lc->bin, lc->qwen_model, lc->gguf, lc->sock_path);
        if (len < 0 || (size_t)len >= sizeof cmd) {
            snprintf(lc->fail, sizeof(lc->fail), "Qwen command line is too long");
            return -1;
        }
    }
    if (lc->strata_bin[0]) {
        size_t used = strlen(cmd);
        int extra = snprintf(cmd + used, sizeof(cmd) - used,
            " --idletoken-strata \"%s\"%s%s", lc->strata_bin,
            lc->strata_required ? " --idletoken-strata-required" : "",
            lc->strata_nvfp4 ? " --idletoken-strata-nvfp4" : "");
        if (extra < 0 || (size_t)extra >= sizeof(cmd) - used) {
            snprintf(lc->fail, sizeof(lc->fail), "Strata command line is too long");
            return -1;
        }
    }
    if (lc->extra_args[0]) {
        size_t used = strlen(cmd), need = strlen(lc->extra_args) + 2;
        if (used + need >= sizeof(cmd)) {
            snprintf(lc->fail, sizeof(lc->fail), "IDLETOKEN_LLAMA_ARGS is too long");
            return -1;
        }
        cmd[used++] = ' ';
        snprintf(cmd + used, sizeof(cmd) - used, "%s", lc->extra_args);
    }

    /* Every launch receives a filtered environment block.
     * The block is "NAME=VAL\0NAME=VAL\0\0" and must stay alive across
     * CreateProcess, hence the malloc rather than a scratch local. */
    char *child_env = NULL;
    {
        LPCH all = GetEnvironmentStringsA();
        if (!all) {
            snprintf(lc->fail, sizeof(lc->fail),
                     "cannot read this process's environment to filter it "
                     "(winerr %lu)", (unsigned long)GetLastError());
            return -1;
        }
        size_t total = 0;
        for (LPCH p = all; *p; p += strlen(p) + 1) total += strlen(p) + 1;
        child_env = (char *)malloc(total + 2);
        if (!child_env) {
            FreeEnvironmentStringsA(all);
            snprintf(lc->fail, sizeof(lc->fail), "out of memory");
            return -1;
        }
        size_t off = 0;
        for (LPCH p = all; *p; p += strlen(p) + 1) {
            /* An entry may begin with '=' (the per-drive cwd variables Windows
             * keeps, e.g. "=C:=C:\path"); those are not ours to judge. */
            /* MTMD_BACKEND_DEVICE survives this filter without an exception of
             * its own: the filter only DROPS names in the engine namespace
             * (LLAMA_/GGML_/HF_), and MTMD_ is not one of them, so the copy
             * below keeps it. Said out loud because it matters and is easy to
             * break — extend the namespace predicate to MTMD_ and the vision
             * tower silently moves to whichever device registers first, an RPC
             * one in a cluster, and ONLY in shared mode, i.e. only while
             * holding somebody else's image. llama_sidecar_test covers it. */
            if (lc->qwen_model[0]) {
                static const char *allow[] = {"SYSTEMROOT=", "WINDIR=", "SYSTEMDRIVE=",
                    "TEMP=", "TMP=", "USERPROFILE=", "HOME=", "LOCALAPPDATA=", "APPDATA=",
                    "COMSPEC=", "NUMBER_OF_PROCESSORS=", "PROCESSOR_ARCHITECTURE="};
                int permit = 0;
                for (size_t i = 0; i < sizeof allow / sizeof allow[0]; ++i)
                    if (!_strnicmp(p, allow[i], strlen(allow[i]))) { permit = 1; break; }
                if (!permit) continue;
            } else if (!idletoken_llama_env_keep(p)) continue;
            size_t n2 = strlen(p) + 1;
            memcpy(child_env + off, p, n2);
            off += n2;
        }
        child_env[off++] = '\0';
        child_env[off] = '\0';
        FreeEnvironmentStringsA(all);
    }

    SECURITY_ATTRIBUTES sa;
    memset(&sa, 0, sizeof(sa));
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE log = CreateFileA(lc->log_path, FILE_APPEND_DATA,
                             FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                             OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (log == INVALID_HANDLE_VALUE) {
        snprintf(lc->fail, sizeof(lc->fail), "cannot open engine log %s (winerr %lu)",
                 lc->log_path, (unsigned long)GetLastError());
        free(child_env);
        return -1;
    }
    SetFilePointer(log, 0, NULL, FILE_END);
    STARTUPINFOA si;
    PROCESS_INFORMATION pi;
    memset(&si, 0, sizeof(si));
    memset(&pi, 0, sizeof(pi));
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    si.hStdOutput = log;
    si.hStdError = log;
    BOOL ok = CreateProcessA(lc->bin, cmd, NULL, NULL, TRUE,
                             CREATE_NO_WINDOW, child_env, NULL, &si, &pi);
    DWORD werr = ok ? 0 : GetLastError();
    CloseHandle(log);
    free(child_env);
    if (!ok) {
        snprintf(lc->fail, sizeof(lc->fail), "CreateProcess %s failed (winerr %lu)",
                 lc->bin, (unsigned long)werr);
        return -1;
    }
    CloseHandle(pi.hThread);
    if (lc->job && !AssignProcessToJobObject(lc->job, pi.hProcess)) {
        fprintf(stderr, "coord: llama-sidecar: warning: could not attach child "
                        "to kill-on-close job (winerr %lu)\n",
                (unsigned long)GetLastError());
    }
    lc->child_handle = pi.hProcess;
    lc->pid = (long long)pi.dwProcessId;
    lc->spawned_ms = llama_now_ms();
    return 0;
#else
    char portstr[16], ctxstr[24], nparstr[16];
    snprintf(portstr, sizeof(portstr), "%d", lc->port);
    snprintf(ctxstr, sizeof(ctxstr), "%llu", (unsigned long long)ctx_total);
    snprintf(nparstr, sizeof(nparstr), "%d", npar);

    char *argv[LLAMA_ARGV_MAX];
    int argc = 0;
    argv[argc++] = lc->bin;
    argv[argc++] = "--idletoken-managed";
    argv[argc++] = "-m";        argv[argc++] = lc->gguf;
    /* Vision tower. Loading it is what flips the engine's allow_image on, so a
     * model with a tower on disk serves images and one without says so in
     * words (server-common.cpp: "image input is not supported"). Same fragment
     * on the Windows path above; the two spawn paths must not diverge. */
    if (lc->mmproj[0]) {
        argv[argc++] = "--mmproj";
        argv[argc++] = lc->mmproj;
    }
    /* Never reachable from the LAN: only the coordinator may apply the public
     * loopback API policy (Origin-CSRF plus an optional user token). Shared mode
     * goes one further and leaves the IP stack entirely — the engine picks
     * AF_UNIX off a `--host` ending in .sock (llama.cpp server-http.cpp), which
     * is why --port is omitted there: with a socket it is meaningless, and
     * printing one would misdescribe the link. */
    if (lc->sock_path[0]) {
        argv[argc++] = "--host";    argv[argc++] = lc->sock_path;
    } else {
        argv[argc++] = "--host";    argv[argc++] = "127.0.0.1";
        argv[argc++] = "--port";    argv[argc++] = portstr;
    }
    /* GET /slots hands back every live slot's prompt AND its generated text
     * verbatim (llama.cpp server-context.cpp: res["prompt"] / res["generated"]),
     * and upstream has it ON by default (common.h endpoint_slots = true). That
     * is a prompt reader we were shipping without noticing — one curl, no
     * tools. Nothing in the coordinator calls /slots, so turning it off in
     * shared mode costs nothing. Local use keeps it: it is a genuinely useful
     * window into your own machine.
     * (Prompts on DISK were already impossible: --slot-save-path is never
     * passed, and without it the engine refuses the save/restore action.) */
    if (lc->shared) argv[argc++] = "--no-slots";
    /* --poll 0 rides with GPU_ONLY (see the struct field) — mirrors the
     * Windows fragment above; the two spawn paths must not diverge. */
    if (lc->gpu_only) { argv[argc++] = "--poll"; argv[argc++] = "0"; }
    /* Slot save/restore across a context-ladder restart (private mode only —
     * mirrors slotsave_frag on the Windows path above; the two spawn paths
     * must not diverge). Without this flag the engine refuses the /slots
     * save/restore actions, which is exactly the shared-mode posture. */
    if (lc->grow_dir[0] && !lc->shared) {
        argv[argc++] = "--slot-save-path";
        argv[argc++] = lc->grow_dir;
    }
    /* Every repeating layer is GPU-resident in both single and cluster mode.
     * --fit off is equally important: a numeric -ngl alone still lets the
     * pinned engine enter common_fit_params and seek a CPU-offload remedy. */
    argv[argc++] = "-ngl";
    argv[argc++] = lc->ngl_arg;
    argv[argc++] = "--fit";
    argv[argc++] = "off";
    if (lc->n_cpu_moe > 0) {
        static char nmoestr[16];
        snprintf(nmoestr, sizeof nmoestr, "%u", lc->n_cpu_moe);
        argv[argc++] = "--n-cpu-moe";
        argv[argc++] = nmoestr;
        argv[argc++] = "--load-mode";
        argv[argc++] = "none";
    }
    /* Reasoning follows each model's own chat template (2026-09-12, replaces
     * the blanket "--reasoning off" this line carried since 2026-08).
     *
     * Every model on the curated list is a thinking model, so "off" meant
     * serving all of them in their secondary mode. The failure that motivated
     * it is real and unchanged — Qwen3.5-0.8B at max_tokens 200 burns the whole
     * budget inside <think> and the visible answer comes back EMPTY with
     * finish_reason "length" — but the engine's own cure for that is a THINKING
     * BUDGET, not a kill switch: llama_openai_upstream_body() injects a
     * per-request reasoning_budget_tokens so the answer always keeps a share of
     * max_tokens. "off" was never a whole guard anyway; it is fed to the
     * template as enable_thinking=false, so a model whose template ignores that
     * variable kept thinking and kept hitting the same wall.
     *
     * Overridable via IDLETOKEN_LLAMA_ARGS (appended last, so a user-supplied
     * --reasoning wins). */
    argv[argc++] = "--reasoning"; argv[argc++] = "auto";
    /* Speculative decoding (admitted MTP plus ngram-mod). Mirrors
     * spec_frag on the Windows path above; the two must not diverge. */
    if (lc->spec_type[0]) {
        argv[argc++] = "--spec-type";
        argv[argc++] = lc->spec_type;
        if (strstr(lc->spec_type, "draft-mtp")) {
            /* Older binaries share our upstream version but lack the local
             * input and request guards. They must reject this capability flag. */
            argv[argc++] = "--idletoken-mtp-safe";
            argv[argc++] = "--spec-draft-n-max"; argv[argc++] = "3";
            argv[argc++] = "-ctkd"; argv[argc++] = "f16";
            argv[argc++] = "-ctvd"; argv[argc++] = "f16";
            if (lc->mtp_draft_path[0]) {
                argv[argc++] = "--idletoken-mtp-external-safe";
                argv[argc++] = "--spec-draft-model"; argv[argc++] = lc->mtp_draft_path;
                argv[argc++] = "--spec-draft-device"; argv[argc++] = lc->mtp_draft_device;
                argv[argc++] = "--spec-draft-ngl"; argv[argc++] = "all";
            }
        }
    }
    if (lc->ctx_size > 0) { argv[argc++] = "-c"; argv[argc++] = ctxstr; }
    /* Mirrors the Windows yarn_frag above — the two spawn paths must not
     * diverge. Scale is per-SLOT ctx over the trained window: RoPE positions
     * are per sequence, so ctx_total (which -c carries) would overshoot. */
    char ropestr[24], yarnorigstr[16];
    if (lc->yarn_orig_ctx) {
        snprintf(ropestr, sizeof(ropestr), "%.6g",
                 (double)lc->ctx_size / (double)lc->yarn_orig_ctx);
        snprintf(yarnorigstr, sizeof(yarnorigstr), "%u", lc->yarn_orig_ctx);
        argv[argc++] = "--rope-scaling";  argv[argc++] = "yarn";
        argv[argc++] = "--rope-scale";    argv[argc++] = ropestr;
        argv[argc++] = "--yarn-orig-ctx"; argv[argc++] = yarnorigstr;
    }
    /* Continuous batching is already the upstream default, so `-np` alone is
     * enough to get overlapping prefill/decode across slots. */
    argv[argc++] = "-np";       argv[argc++] = nparstr;
    if (lc->kv_type[0] || lc->kv_type_v[0]) {
        /* Validated at config time (closed allow-list). -fa rides along:
         * a quantized V cache requires flash attention. Same K-then-V
         * resolution as the Windows command string above — the two spawn
         * paths must not diverge. */
        const char *ctk = lc->kv_type[0] ? lc->kv_type : "f16";
        const char *ctv = lc->kv_type_v[0] ? lc->kv_type_v : ctk;
        argv[argc++] = "-ctk"; argv[argc++] = (char *)ctk;
        argv[argc++] = "-ctv"; argv[argc++] = (char *)ctv;
        argv[argc++] = "-fa";  argv[argc++] = "on";
    }
    /* No extra log flags on purpose: the default level logs request metadata
     * but no prompt text. Never add -v or --log-prompts-dir here. */

    /* Cluster args first (their internal order is load-bearing: --rpc must
     * precede --device so RPC device names resolve), then the user's
     * IDLETOKEN_LLAMA_ARGS LAST so on duplicate flags idletoken-server takes the
     * user's value. Split into scratch copies: the config strings must
     * survive for the next respawn. */
    static char cluster_scratch[sizeof(lc->cluster_args)];
    snprintf(cluster_scratch, sizeof(cluster_scratch), "%s", lc->cluster_args);
    static char extra_scratch[sizeof(lc->extra_args)];
    snprintf(extra_scratch, sizeof(extra_scratch), "%s", lc->extra_args);
    char *lists[2] = { cluster_scratch, extra_scratch };
    for (int li = 0; li < 2; li++) {
        char *p = lists[li];
        while (*p && argc + 2 < LLAMA_ARGV_MAX) {
            while (*p == ' ' || *p == '\t') p++;
            if (!*p) break;
            argv[argc++] = p;
            while (*p && *p != ' ' && *p != '\t') p++;
            if (*p) *p++ = '\0';
        }
    }
    argv[argc] = NULL;

    pid_t pid = fork();
    if (pid < 0) {
        snprintf(lc->fail, sizeof(lc->fail), "fork: %s", strerror(errno));
        return -1;
    }
    if (pid == 0) {
#ifdef __linux__
        /* die with the coordinator even on SIGKILL (no such hook on macOS;
         * there the coordinator's own signal path does the cleanup) */
        prctl(PR_SET_PDEATHSIG, SIGKILL);
#endif
        if (llama_scrub_env() != 0) {
            fprintf(stderr, "coord: cannot isolate the engine environment\n");
            _exit(126);
        }
        /* AFTER the scrub, and set here rather than inherited, so neither the
         * scrub nor the coordinator's own environment can decide where a user's
         * image gets encoded. Empty device name is not a silent default: the
         * caller is refused before we get here (idletoken_llama_start). */
        if (lc->mmproj[0] && lc->vision_device[0])
            setenv("MTMD_BACKEND_DEVICE", lc->vision_device, 1);
        /* child: engine output goes to its own log file, not our stderr */
        int lg = open(lc->log_path, O_WRONLY | O_CREAT | O_APPEND, 0600);
        if (lg >= 0) {
            dup2(lg, 1);
            dup2(lg, 2);
            if (lg > 2) close(lg);
        }
        execv(lc->bin, argv);
        /* exec failed: say so in the engine log (fd 2 is the log file now) */
        dprintf(2, "idletoken-coord: execv %s: %s\n", lc->bin, strerror(errno));
        _exit(127);
    }
    lc->pid = (long long)pid;
    lc->spawned_ms = llama_now_ms();
    return 0;
#endif
}

/* --- placement-flag guard --------------------------------------------------
 *
 * Contract and the reasoning: the header. Pure function of the string so
 * coord --selftest can drive both directions. */
const char *idletoken_llama_budget_flag(const char *args, int mtp_enabled,
                                        int candidate_mask_workspace_locked) {
    /* The closed set of flags that decide where tensors live. `-dev`/`-ts` are
     * upstream's short aliases for `--device`/`--tensor-split`; refusing the
     * long form alone would be a doorway, not a guard. */
    static const char *placement[] = { "--device", "-dev", "--rpc",
                                       "-m", "--model", "-mu", "--model-url",
                                       "-hf", "--hf-repo", "-hff", "--hf-file",
                                       "-mm", "--mmproj", "-mmu", "--mmproj-url",
                                       "--mmproj-auto", "--no-mmproj", "--mmproj-offload",
                                       "--no-mmproj-offload", "-mg", "--main-gpu",
                                       "--override-kv", "--lora", "--lora-scaled",
                                       "--lora-init-without-apply", "--control-vector",
                                       "--control-vector-scaled", "--control-vector-layer-range",
                                       "--models-dir", "--models-preset", "--models-max",
                                       "--models-autoload", "--no-models-autoload",
                                       "--tensor-split", "-ts", "-ngl",
                                       "--n-gpu-layers", "--fit",
                                       "--cpu-moe", "-cmoe",
                                       "--n-cpu-moe", "-ncmoe",
                                       "--override-tensor", "-ot",
                                       "--spec-type", "-md", "--model-draft",
                                       "-hfd", "-hfrd", "--hf-repo-draft",
                                       "-ctkd", "-ctvd", "--cache-type-k-draft",
                                       "--cache-type-v-draft", "-devd", "--device-draft",
                                       "-ngld", "--gpu-layers-draft", "--n-gpu-layers-draft",
                                       "-otd", "--override-tensor-draft", "-cmoed",
                                       "--cpu-moe-draft", "-ncmoed", "--n-cpu-moe-draft" };
    if (!args || !args[0]) return NULL;

    /* Walk token by token rather than substring-searching the whole string:
     * "--devices-note" contains "--device" and must stay allowed, and a
     * placement flag appearing inside somebody's VALUE ("--chat-template-file
     * /opt/--device") is not a flag either. */
    const char *p = args;
    while (*p) {
        while (*p == ' ' || *p == '\t') p++;
        if (!*p) break;
        char tok[64];
        size_t len = 0;
        int value = 0;
        while (*p && *p != ' ' && *p != '\t') {
            const char c = *p++;
            /* CreateProcess removes enclosing/interior quotes before the
             * engine sees argv. Conservatively remove quoting/escapes here
             * too, including split spelling and arbitrarily many quotes.
             * This is only the guard; it never rewrites a diagnostic value. */
            if (c == '"' || c == '\'' || c == '\\') continue;
            if (c == '=') value = 1;
            if (!value && len + 1 < sizeof tok) tok[len++] = c;
        }
        tok[len] = '\0';
        if (len) {
            /* Upstream normalises '_' to '-' for every '--' argument
             * (common/arg.cpp), so `--tensor_split` IS `--tensor-split` to the
             * engine. Do the same before comparing, or the guard has a bypass
             * one keystroke wide — measured 2026-08-20. Only for '--' tokens,
             * matching upstream exactly: a short flag keeps its spelling. */
            if (tok[0] == '-' && tok[1] == '-')
                for (char *c = tok; *c; c++) if (*c == '_') *c = '-';
            if (!strncmp(tok, "--spec-draft-", 13)) return "--spec-draft-*";
            for (size_t i = 0; i < sizeof(placement) / sizeof(*placement); i++)
                if (!strcmp(tok, placement[i])) return placement[i];
            if (mtp_enabled && !strncmp(tok, "--spec-ngram-", 13))
                return "--spec-ngram-*";
            if (mtp_enabled || candidate_mask_workspace_locked) {
                /* Both complete backend dry-runs are graph-profile-specific.
                 * DeepSeek V4.1 adds an irreducible ctx*n_ubatch*F32 mask, but
                 * slots, batch shape, KV types and offload settings also alter
                 * the measured allocation. A private argument outside the
                 * diagnostic allow-list must therefore fail closed even when
                 * the candidate model has no active MTP draft. */
                static const char *profile[] = {
                    "-c", "--ctx-size", "-np", "--parallel", "-b", "--batch-size",
                    "-ub", "--ubatch-size", "-ctk", "--cache-type-k", "-ctv",
                    "--cache-type-v", "-fa", "--flash-attn", "-nkvo",
                    "--no-kv-offload", "--no-op-offload", "--swa-full"
                };
                for (size_t i = 0; i < sizeof profile / sizeof *profile; i++)
                    if (!strcmp(tok, profile[i])) return profile[i];
                /* New upstream options must not become unbudgeted model or
                 * graph inputs by default. Private diagnostics retain explicit
                 * thread/log/metrics options only. */
                if (tok[0] == '-' && (tok[1] == '-' ||
                        (tok[1] >= 'a' && tok[1] <= 'z') ||
                        (tok[1] >= 'A' && tok[1] <= 'Z'))) {
                    static const char *diagnostics[] = {
                        "-t", "--threads", "-tb", "--threads-batch",
                        "--threads-http", "--poll", "--poll-batch",
                        "--metrics", "--log-disable", "--log-file",
                        "--log-colors", "--log-prefix", "--log-timestamps",
                        "--log-verbosity", "-v", "--verbose"
                    };
                    int safe = 0;
                    for (size_t i = 0; i < sizeof diagnostics / sizeof *diagnostics; ++i)
                        if (!strcmp(tok, diagnostics[i])) safe = 1;
                    if (!safe) return "an option outside the measured graph diagnostic allow-list";
                }
            }
        }
    }
    return NULL;
}

const char *idletoken_llama_placement_flag(const char *args) {
    return idletoken_llama_budget_flag(args, 0, 0);
}

/* --- monitor thread ------------------------------------------------------- */

/* --- engine-log watch ------------------------------------------------------
 *
 * Contract and the reasoning about upstream's wording: the header. Kept as a
 * pure function of the text so coord --selftest can drive it with a real log
 * line AND with lines that must NOT match. */
/* Which `-ngl` the engine is given. There is one product mode: all repeating
 * layers on GPU. `--fit off` is added next to this value at both spawn sites. */
const char *idletoken_llama_ngl_arg(const char *cluster_args) {
    (void)cluster_args;
    return "99";
}

int idletoken_llama_log_fit_failed(const char *text) {
    if (!text) return 0;
    /* The sentence, not the function name: __func__ could be renamed upstream
     * without the message changing meaning, and matching both would make this
     * more brittle for no gain. Deliberately NOT matching the milder
     * "encountered an error while trying to fit params" — that one means the
     * fit itself broke (no model at the path etc.), and the engine's own exit
     * already reports it. */
    return strstr(text, "failed to fit params to free device memory") != NULL;
}

int idletoken_llama_log_terminal_failure(const char *text) {
    if (!text) return 0;
    return strstr(text, "[RESOURCE_INSUFFICIENT]") != NULL ||
           strstr(text, "[ENGINE_CACHE_PLAN_MISMATCH]") != NULL;
}

/* Disk opens can pause for seconds under filesystem/antivirus pressure. Never
 * hold the state mutex during log I/O: the HTTP accept loop reads fatal/state
 * snapshots under that same mutex. Snapshot the child identity and cursor,
 * scan outside the lock, then publish only if that child is still current.
 * A partial line is left for the next poll rather than half-matched. */
static void llama_scan_log(idletoken_llama *lc) {
    pthread_mutex_lock(&lc->mu);
    if (lc->stop || lc->pid <= 0 || !lc->log_path[0] || lc->fatal[0]) {
        pthread_mutex_unlock(&lc->mu);
        return;
    }
    const long long pid = lc->pid, spawned_ms = lc->spawned_ms, begin = lc->log_off;
    pthread_mutex_unlock(&lc->mu);

    FILE *f = fopen(lc->log_path, "rb");
    if (!f) return;                       /* not written yet — nothing to read */
#ifdef _WIN32
    int seek_error = _fseeki64(f, begin, SEEK_SET);
#else
    int seek_error = fseeko(f, (off_t)begin, SEEK_SET);
#endif
    if (seek_error != 0) { fclose(f); return; }

    long long offset = begin;
    char fatal[sizeof lc->fatal] = "";
    char line[1024];
    /* Do not chase a continuously growing log forever and starve supervision. */
    while (offset - begin < (1 << 20) && fgets(line, sizeof(line), f)) {
        const size_t n = strlen(line);
        if (n == 0) break;
        if (line[n - 1] != '\n' && n < sizeof(line) - 1)
            break;   /* the child is mid-line; re-read it whole next time */
        offset += (long long)n;
        const int fit_failed = idletoken_llama_log_fit_failed(line);
        const int terminal_failure = idletoken_llama_log_terminal_failure(line);
        if (!fit_failed && !terminal_failure) continue;

        if (terminal_failure) {
            /* Strip the internal source path/assertion prefix. The tagged text
             * is the stable public diagnostic and already explains why the
             * engine refused; exposing it also keeps the original category for
             * the client instead of replacing it with "kept crashing". */
            const char *tag = strstr(line, "[RESOURCE_INSUFFICIENT]");
            if (!tag) tag = strstr(line, "[ENGINE_CACHE_PLAN_MISMATCH]");
            snprintf(fatal, sizeof fatal, "%s", tag ? tag : line);
        } else {
            /* Placement is locked for both single and cluster execution.
             * Reaching this line is a runtime confirmation that the exact
             * GPU-only service does not fit; no environment escape hatch may
             * turn it into paging. */
            snprintf(fatal, sizeof fatal,
                     "[RESOURCE_INSUFFICIENT] the inference engine could not fit this model into free "
                     "device memory and started anyway (its log: \"%s\"). Serving "
                     "in that state makes the GPU driver page video memory out to "
                     "system memory — on Windows that can freeze the whole machine "
                     "rather than fail. What to do: ask for a smaller --ctx-size, "
                     "pick a smaller quantization of this model, close other GPU "
                     "users, or add a machine to the cluster.",
                     line);
        }
        /* Trim the copied engine line to one line's worth of noise. */
        for (char *p = fatal; *p; p++) if (*p == '\n' || *p == '\r') *p = ' ';
        break;
    }
    fclose(f);

    int published = 0;
    pthread_mutex_lock(&lc->mu);
    if (!lc->stop && lc->pid == pid && lc->spawned_ms == spawned_ms && lc->log_off == begin) {
        lc->log_off = offset;
        if (fatal[0] && !lc->fatal[0]) {
            memcpy(lc->fatal, fatal, sizeof fatal);
            published = 1;
        }
    }
    pthread_mutex_unlock(&lc->mu);
    if (published) fprintf(stderr, "coord: llama-sidecar: %s\n", fatal);
}

/* Terminate the current child from INSIDE the monitor thread (shutdown() does
 * the same from outside, after joining this thread — the two must not both
 * run, which is why this one is static and leaves `stop` alone). */
static void llama_kill_child(idletoken_llama *lc) {
    if (lc->pid <= 0) return;
#ifdef _WIN32
    if (lc->child_handle) {
        TerminateProcess(lc->child_handle, 1);
        WaitForSingleObject(lc->child_handle, 2000);
        CloseHandle(lc->child_handle);
        lc->child_handle = NULL;
    }
#else
    kill((pid_t)lc->pid, SIGTERM);
    for (int i = 0; i < 20; i++) {
        if (waitpid((pid_t)lc->pid, NULL, WNOHANG) == (pid_t)lc->pid) {
            lc->pid = 0;
            break;
        }
        llama_sleep_ms(100);
    }
    if (lc->pid > 0) {
        kill((pid_t)lc->pid, SIGKILL);
        waitpid((pid_t)lc->pid, NULL, 0);
    }
#endif
    lc->pid = 0;
}

static void *llama_monitor(void *arg) {
    idletoken_llama *lc = (idletoken_llama *)arg;
    for (;;) {
        llama_scan_log(lc);
        pthread_mutex_lock(&lc->mu);
        if (lc->stop) { pthread_mutex_unlock(&lc->mu); return NULL; }

        long long now = llama_now_ms();

        /* 0. What did the engine say about itself? A child that started but
         * reported a condition we must not serve gets stopped here, and the
         * state latches FAILED so nothing restarts it into the same wall.
         * Runs before the reap so the kill below is not read as a crash. */
        if (lc->fatal[0] && lc->state != IDLETOKEN_LLAMA_FAILED) {
            llama_kill_child(lc);
            lc->state = IDLETOKEN_LLAMA_FAILED;
            snprintf(lc->fail, sizeof(lc->fail), "%s", lc->fatal);
            pthread_mutex_unlock(&lc->mu);
            llama_sleep_ms(LLAMA_POLL_MS);
            continue;
        }

        const char *worker_name = lc->qwen_model[0] ? "strata-qwen" : "idletoken-server";
        /* 1. Reap. A dead child moves STARTING/READY -> RESTARTING or FAILED. */
        if (lc->pid > 0) {
#ifdef _WIN32
            DWORD code = STILL_ACTIVE;
            int dead = lc->child_handle &&
                       WaitForSingleObject(lc->child_handle, 0) == WAIT_OBJECT_0;
            char how[48];
            if (dead) {
                GetExitCodeProcess(lc->child_handle, &code);
                /* A lost stream must fail exactly once. The normal supervisor
                 * restarts a fresh llama.cpp server for subsequent requests.
                 * Never resubmit a partially consumed or billable request. */
                if (lc->strata_bin[0] && !lc->strata_required) {
                    lc->strata_bin[0] = '\0';
                    fprintf(stderr, "coord: Strata sidecar exited (%lu); "
                                    "restarting with llama.cpp, no replay\n", (unsigned long)code);
                }
                snprintf(how, sizeof(how), "exit code %lu", (unsigned long)code);
                CloseHandle(lc->child_handle);
                lc->child_handle = NULL;
            }
#else
            int st = 0;
            pid_t r = waitpid((pid_t)lc->pid, &st, WNOHANG);
            int dead = r == (pid_t)lc->pid;
            char how[48];
            if (dead) {
                /* Decode the wait status for the humans reading the log:
                 * "status 256" and "status 9" are the same fact spelled two
                 * unhelpful ways. */
                if (WIFSIGNALED(st))
                    snprintf(how, sizeof(how), "killed by signal %d", WTERMSIG(st));
                else
                    snprintf(how, sizeof(how), "exit code %d", WEXITSTATUS(st));
            }
#endif
            if (dead) {
                long long ready_uptime =
                    (lc->state == IDLETOKEN_LLAMA_READY && lc->became_ready_ms > 0)
                        ? now - lc->became_ready_ms : 0;
                lc->pid = 0;
                /* A long stable run forgives earlier quick crashes
                 * (engine.rs: uptime >= STABLE_UPTIME_MS resets the counter). */
                if (ready_uptime >= LLAMA_STABLE_UPTIME_MS) lc->quick_restarts = 0;
                if (lc->quick_restarts >= LLAMA_MAX_QUICK_RESTARTS) {
                    lc->state = IDLETOKEN_LLAMA_FAILED;
                    snprintf(lc->fail, sizeof(lc->fail),
                             "%s kept crashing (%d quick restarts, last: %s); "
                             "a restart will not help — check the engine log",
                             worker_name, lc->quick_restarts, how);
                    fprintf(stderr, "coord: llama-sidecar: %s (%s)\n",
                            lc->fail, lc->log_path);
                } else {
                    lc->quick_restarts++;
                    long long delay_s = 1LL << (lc->quick_restarts < 5 ? lc->quick_restarts : 5);
                    if (delay_s > 30) delay_s = 30;   /* 2, 4, 8, 16, 30 — as engine.rs */
                    lc->restart_due_ms = now + delay_s * 1000;
                    lc->state = IDLETOKEN_LLAMA_RESTARTING;
                    fprintf(stderr,
                            "coord: llama-sidecar: %s exited (%s); "
                            "restarting in %llds (attempt %d/%d)\n",
                            worker_name, how, delay_s, lc->quick_restarts, LLAMA_MAX_QUICK_RESTARTS);
                }
            }
        }

        /* 2. Respawn once the backoff expires. */
        if (lc->state == IDLETOKEN_LLAMA_RESTARTING && now >= lc->restart_due_ms) {
            if (llama_spawn(lc) == 0) {
                lc->restarts_total++;
                lc->state = IDLETOKEN_LLAMA_STARTING;
                fprintf(stderr, "coord: llama-sidecar: respawned %s "
                                "(pid %lld), waiting for /health\n", worker_name, lc->pid);
            } else {
                /* The binary itself is gone/broken now — retrying cannot fix
                 * that, and it is a different failure than a crashing model. */
                lc->state = IDLETOKEN_LLAMA_FAILED;
                fprintf(stderr, "coord: llama-sidecar: respawn failed: %s\n", lc->fail);
            }
        }

        /* 3. Readiness probe while STARTING. Probing holds the mutex, which is
         * fine: /health on loopback answers in microseconds even mid-load. */
        if (lc->state == IDLETOKEN_LLAMA_STARTING && lc->pid > 0) {
            llama_health_diag diag;
            if (llama_health_probe(lc->endpoint, &diag)) {
                if ((lc->qwen_model[0] != 0) != (diag.strata == 2) ||
                    (lc->strata_required && diag.strata != 1) ||
                    (diag.strata == 1 && !lc->strata_bin[0])) {
                    /* Never claim a strict backend is ready from another
                     * engine's health response, including after failover. */
                    llama_kill_child(lc);
                    lc->state = IDLETOKEN_LLAMA_FAILED;
                    snprintf(lc->fail, sizeof(lc->fail), "unexpected inference backend on %s",
                             lc->endpoint);
                    fprintf(stderr, "coord: %s\n", lc->fail);
                    pthread_mutex_unlock(&lc->mu);
                    llama_sleep_ms(LLAMA_POLL_MS);
                    continue;
                }
                lc->strata_active = diag.strata == 1;
                /* A failed handshake already fell back inside the server.
                 * Do not try the same broken worker again on a later crash. */
                if (!diag.strata) lc->strata_bin[0] = '\0';
                fprintf(stderr, "coord: active inference backend: %s\n",
                        diag.strata == 2 ? "strata-qwen" : diag.strata ? "strata-glimmer" : "llama.cpp");
                lc->state = IDLETOKEN_LLAMA_READY;
                lc->became_ready_ms = llama_now_ms();
                fprintf(stderr, "coord: llama-sidecar: %s ready on "
                                "%s (%.1fs to load)\n",
                        worker_name, lc->endpoint,
                        (double)(lc->became_ready_ms - lc->spawned_ms) / 1000.0);
            }
        }

        pthread_mutex_unlock(&lc->mu);
        llama_sleep_ms(LLAMA_POLL_MS);
    }
}

/* --- context growth (the ladder's restart primitive) -----------------------
 * Contract: the header. The engine is stopped and respawned with a larger -c;
 * this must NOT read as a crash anywhere — no quick-restart counting, no
 * backoff, and restarts_total stays a crash signal for the dashboard. */

/* Readiness bound for the regrown engine. A reload from page cache takes
 * seconds even at 27B (measured 15.5 s); five minutes covers a cold disk
 * while still honouring "never wait forever" (the same discipline as
 * IDLETOKEN_JOIN_WAIT_S). */
#define LLAMA_GROW_READY_TIMEOUT_MS 300000
/* Slot files reach GB scale on large models; the save/restore round-trip is
 * disk-speed-bound, not compute-bound. */
#define LLAMA_GROW_IO_TIMEOUT_MS    120000
#define LLAMA_GROW_MAX_SLOTS        16

/* Delete every file in grow_dir. A saved slot file IS conversation KV: it
 * must not outlive the restart that consumed it, so both the grow path (stale
 * files from an interrupted run) and shutdown sweep here. */
static void llama_sweep_grow_dir(idletoken_llama *lc) {
    if (!lc->grow_dir[0]) return;
#ifdef _WIN32
    char pat[340];
    snprintf(pat, sizeof(pat), "%s\\*", lc->grow_dir);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pat, &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        char p[700];
        snprintf(p, sizeof(p), "%s\\%s", lc->grow_dir, fd.cFileName);
        DeleteFileA(p);
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    DIR *d = opendir(lc->grow_dir);
    if (!d) return;
    struct dirent *e;
    while ((e = readdir(d))) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        char p[700];
        snprintf(p, sizeof(p), "%s/%s", lc->grow_dir, e->d_name);
        unlink(p);
    }
    closedir(d);
#endif
}

/* POST /slots/<slot>?action=<save|restore> {"filename":...} and return the
 * engine's n_saved / n_restored count, or -1 (unreachable / non-200 / no
 * count in the body — all three mean "this slot's KV does not migrate"). */
static long long llama_slot_action(const char *endpoint, int slot,
                                   const char *action, const char *fname,
                                   const char *count_key) {
    char path[64], body[160], key[32];
    snprintf(path, sizeof(path), "/slots/%d?action=%s", slot, action);
    snprintf(body, sizeof(body), "{\"filename\":\"%s\"}", fname);
    idletoken_llama_conn c;
    if (idletoken_llama_http_open(endpoint, "POST", path, body, strlen(body),
                                  LLAMA_GROW_IO_TIMEOUT_MS, &c) != 0)
        return -1;
    size_t blen = 0;
    char *resp = idletoken_llama_http_read_all(&c, &blen, 1u << 20);
    const int st = c.status;
    idletoken_llama_http_close(&c);
    if (!resp) return -1;
    long long count = -1;
    snprintf(key, sizeof(key), "\"%s\":", count_key);
    if (st == 200) {
        const char *p = strstr(resp, key);
        if (p) count = atoll(p + strlen(key));
    } else {
        fprintf(stderr, "coord: llama-sidecar: grow: slot %d %s -> HTTP %d "
                        "(%.120s)\n", slot, action, st, resp);
    }
    free(resp);
    return count;
}

/* Only the caller holding the one local generation slot and the coordinator's
 * exclusive tokenizer lock can request this transition. No request has been
 * submitted for generation. Do not save prompts, change the plan, spend the
 * crash budget or retry generation. The monitor still owns /health. */
int idletoken_llama_use_backup(idletoken_llama *lc) {
    if (!lc) return -1;
    pthread_mutex_lock(&lc->mu);
    if (lc->state != IDLETOKEN_LLAMA_READY || lc->stop || lc->strata_required ||
        lc->n_parallel != 1 || lc->fatal[0]) {
        pthread_mutex_unlock(&lc->mu);
        return -1;
    }
    if (!lc->strata_active) {
        pthread_mutex_unlock(&lc->mu);
        return 0;
    }
    fprintf(stderr, "coord: request needs llama.cpp; switching before generation, no KV transfer\n");
    llama_kill_child(lc);
    lc->strata_bin[0] = '\0';
    lc->strata_active = 0;
    if (llama_spawn(lc) != 0) {
        lc->state = IDLETOKEN_LLAMA_FAILED;
        pthread_mutex_unlock(&lc->mu);
        return -1;
    }
    lc->state = IDLETOKEN_LLAMA_STARTING;
    pthread_mutex_unlock(&lc->mu);

    const long long deadline = llama_now_ms() + 120000;
    do {
        const idletoken_llama_state state = idletoken_llama_get_state(lc);
        if (state != IDLETOKEN_LLAMA_STARTING)
            return state == IDLETOKEN_LLAMA_READY &&
                   !strcmp(idletoken_llama_backend(lc), "llama.cpp") ? 0 : -1;
        llama_sleep_ms(100);
    } while (llama_now_ms() < deadline);
    return -1;
}

int idletoken_llama_grow(idletoken_llama *lc, uint32_t new_ctx,
                         uint32_t yarn_orig_ctx, int do_save,
                         char *err, size_t err_cap) {
    if (err && err_cap) err[0] = '\0';
    if (!lc || new_ctx == 0) {
        if (err && err_cap) snprintf(err, err_cap, "grow: invalid arguments");
        return -1;
    }
    const long long t0 = llama_now_ms();
    const int npar = lc->n_parallel > 0 ? lc->n_parallel : 1;
    const uint32_t old_ctx = lc->ctx_size;

    if (do_save && (!lc->grow_dir[0] || lc->shared)) {
        /* Shared mode never saves (buyer KV must not touch disk); a private
         * run without a dir simply cannot. Both degrade, neither errors. */
        fprintf(stderr, "coord: llama-sidecar: grow: no slot-save dir in this "
                        "configuration — the conversation re-prefills\n");
        do_save = 0;
    }

    /* 1. Save each slot's KV while the old engine still holds it. The caller
     * serialises against in-flight inference (the admission gate), so the
     * slots are quiescent here. */
    char fnames[LLAMA_GROW_MAX_SLOTS][80];
    int  saved[LLAMA_GROW_MAX_SLOTS] = {0};
    int  n_saved_slots = 0;
    if (do_save) {
        llama_sweep_grow_dir(lc);   /* stale files from an interrupted grow */
        pthread_mutex_lock(&lc->mu);
        const long long child_pid = lc->pid;
        pthread_mutex_unlock(&lc->mu);
        for (int i = 0; i < npar && i < LLAMA_GROW_MAX_SLOTS; i++) {
            snprintf(fnames[i], sizeof(fnames[i]), "grow-%lld-%d.bin",
                     child_pid, i);
            long long n = llama_slot_action(lc->endpoint, i, "save",
                                            fnames[i], "n_saved");
            if (n >= 0) {
                saved[i] = 1;
                n_saved_slots++;
                fprintf(stderr, "coord: llama-sidecar: grow: slot %d saved "
                                "(%lld tokens of KV)\n", i, n);
            } else {
                fprintf(stderr, "coord: llama-sidecar: grow: WARNING slot %d "
                                "save failed — that conversation re-prefills\n", i);
            }
        }
    }

    /* 2. Stop and respawn at the new window, under the mutex so the monitor
     * thread never observes the intentional kill and books it as a crash. */
    pthread_mutex_lock(&lc->mu);
    fprintf(stderr, "coord: llama-sidecar: growing context %u -> %u tokens per "
                    "slot (-c %llu, %s)\n", old_ctx, new_ctx,
            (unsigned long long)new_ctx * (unsigned long long)npar,
            n_saved_slots ? "carrying saved KV" : "re-prefill");
    llama_kill_child(lc);
    lc->ctx_size = new_ctx;
    /* Context growth never changes placement. In particular, it must not turn
     * a dense GPU-only service into the retired generic CPU-offload path. */
    lc->gpu_only = lc->n_cpu_moe == 0;
    /* Same guard as at start: scaling only when the new window truly exceeds
     * the trained one. The CALLER must have passed do_save=0 when this
     * changes the RoPE frequencies (see the header). */
    lc->yarn_orig_ctx = (yarn_orig_ctx && new_ctx > yarn_orig_ctx)
                            ? yarn_orig_ctx : 0;
    if (llama_spawn(lc) != 0) {
        lc->state = IDLETOKEN_LLAMA_FAILED;
        if (!lc->fail[0])
            snprintf(lc->fail, sizeof(lc->fail), "grow respawn failed");
        if (err && err_cap)
            snprintf(err, err_cap, "grow respawn failed: %s", lc->fail);
        pthread_mutex_unlock(&lc->mu);
        return -1;
    }
    lc->state = IDLETOKEN_LLAMA_STARTING;
    if (lc->yarn_orig_ctx)
        fprintf(stderr, "coord: llama-sidecar: grow: YaRN rope scaling x%.6g "
                        "(trained window %u)\n",
                (double)new_ctx / (double)lc->yarn_orig_ctx, lc->yarn_orig_ctx);
    pthread_mutex_unlock(&lc->mu);

    /* 3. Wait — boundedly — for the regrown engine. The monitor thread does
     * the actual probing; this only watches the state it publishes. */
    const long long deadline = llama_now_ms() + LLAMA_GROW_READY_TIMEOUT_MS;
    for (;;) {
        const idletoken_llama_state st = idletoken_llama_get_state(lc);
        if (st == IDLETOKEN_LLAMA_READY) break;
        if (st == IDLETOKEN_LLAMA_FAILED) {
            char why[256] = "";
            idletoken_llama_fail_reason(lc, why, sizeof(why));
            if (err && err_cap)
                snprintf(err, err_cap, "engine failed after the context grow: %s", why);
            return -1;
        }
        if (llama_now_ms() > deadline) {
            if (err && err_cap)
                snprintf(err, err_cap, "engine not ready %d s after the context "
                         "grow — check the engine log",
                         LLAMA_GROW_READY_TIMEOUT_MS / 1000);
            return -1;
        }
        llama_sleep_ms(200);
    }

    /* 4. Restore. A restored file is deleted at once (conversation KV must
     * not linger); a failed restore stays for the next sweep and the
     * conversation re-prefills — loud, but not an error. */
    int restored = 0;
    for (int i = 0; i < npar && i < LLAMA_GROW_MAX_SLOTS; i++) {
        if (!saved[i]) continue;
        long long n = llama_slot_action(lc->endpoint, i, "restore",
                                        fnames[i], "n_restored");
        char p[400];
        snprintf(p, sizeof(p), "%s/%s", lc->grow_dir, fnames[i]);
        if (n >= 0) {
            restored++;
            remove(p);
            fprintf(stderr, "coord: llama-sidecar: grow: slot %d restored "
                            "(%lld tokens of KV)\n", i, n);
        } else {
            fprintf(stderr, "coord: llama-sidecar: grow: WARNING slot %d "
                            "restore failed — that conversation re-prefills\n", i);
        }
    }
    fprintf(stderr, "coord: llama-sidecar: context grow %u -> %u done in %.1f s "
                    "(%d/%d slot KV carried over)\n", old_ctx, new_ctx,
            (double)(llama_now_ms() - t0) / 1000.0, restored, n_saved_slots);
    return restored;
}

int idletoken_llama_spec_type(int mtp_enabled, const char *override,
                              char out[32], char *err, size_t err_cap) {
    const char *value = override;
    out[0] = '\0';
    if (!value || !strcmp(value, "auto"))
        value = mtp_enabled ? "ngram-mod,draft-mtp" : "ngram-mod";
    if (!value[0] || !strcmp(value, "off") || !strcmp(value, "none")) return 0;
    if (!strcmp(value, "ngram-mod") ||
        (mtp_enabled && (!strcmp(value, "draft-mtp") ||
                         !strcmp(value, "ngram-mod,draft-mtp") ||
                         !strcmp(value, "draft-mtp,ngram-mod")))) {
        snprintf(out, 32, "%s", value);
        return 0;
    }
    if (err && err_cap)
        snprintf(err, err_cap,
                 "IDLETOKEN_SPEC_TYPE requests unsupported or unbudgeted drafting; "
                 "use auto, none, ngram-mod, or admitted draft-mtp");
    return -1;
}

/* --- public lifecycle ----------------------------------------------------- */

idletoken_llama *idletoken_llama_start(const char *bin, const char *gguf,
                                       int port, const char *engine_sock,
                                       uint32_t ctx_size, uint32_t yarn_orig_ctx,
                                       int n_parallel, int gpu_only,
                                       uint32_t n_cpu_moe,
                                       const char *ngl_arg,
                                       const char *cluster_args,
                                       const char *log_path, int shared,
                                       const char *grow_dir,
                                       const idletoken_llama_vision *vision,
                                       int mtp_enabled,
                                       int candidate_mask_workspace_locked,
                                       const idletoken_llama_mtp_draft *draft,
                                       const idletoken_strata_config *strata,
                                       char *err, size_t err_cap) {
    /* A tower without a device is refused, never defaulted. The default would
     * be the engine's own first-registered GPU, which in a cluster is a remote
     * one — see idletoken_llama_vision. Failing loudly here means the mistake
     * is a startup error on the developer's screen instead of an image
     * silently encoded on somebody else's machine. */
    if (vision && vision->mmproj_path && vision->mmproj_path[0] &&
        !(vision->device && vision->device[0])) {
        if (err_cap)
            snprintf(err, err_cap,
                     "vision tower given without a local device to pin it to "
                     "(refusing: the engine would place it on the first "
                     "registered GPU, which is a remote RPC device in a cluster)");
        return NULL;
    }
    if (draft && (!mtp_enabled || !draft->path || !draft->path[0] ||
        !draft->device || !draft->device[0] || strstr(draft->device, "RPC") ||
        strpbrk(draft->device, ", \t\r\n"))) {
        if (err_cap) snprintf(err, err_cap, "standalone MTP requires an admitted asset and one local GPU");
        return NULL;
    }
    idletoken_llama *lc = calloc(1, sizeof(*lc));
    if (!lc) {
        if (err_cap) snprintf(err, err_cap, "out of memory");
        return NULL;
    }
    /* A model ceiling can clamp ordinary launches to 8K. Only the
     * coordinator's verified Muse profile gets the matching batch flags. */
    lc->muse_8k = strata && strata->muse_8k && ctx_size == IDLETOKEN_MUSE_CTX;
    if (strata && strata->qwen_model) {
        if (strata->bin || lc->muse_8k || !shared || !engine_sock ||
            (strcmp(strata->qwen_model, "qwen4-35b-a3b") &&
             strcmp(strata->qwen_model, "qwen3.8-flash-next"))) {
            if (err_cap) snprintf(err, err_cap, "invalid Qwen profile");
            free(lc);
            return NULL;
        }
        snprintf(lc->qwen_model, sizeof lc->qwen_model, "%s", strata->qwen_model);
    }
    if (strata && strata->bin) {
        const char *path = strata->bin;
        size_t len = strlen(path);
        if (!lc->muse_8k || len < 4 || len >= sizeof(lc->strata_bin) || path[1] != ':' ||
            (path[2] != '\\' && path[2] != '/') || path[len-1] == '\\' ||
            strpbrk(path, "\"\r\n") || n_parallel != 1 || !gpu_only ||
            (cluster_args && cluster_args[0]) || n_cpu_moe || draft || vision) {
            if (err_cap) snprintf(err, err_cap, "Strata needs a local absolute path and one GPU-only text slot");
            free(lc);
            return NULL;
        }
        memcpy(lc->strata_bin, path, len + 1);
        lc->strata_required = strata->required;
        lc->strata_nvfp4 = strata->nvfp4;
    }
    if (draft) {
        if (strlen(draft->path) >= sizeof lc->mtp_draft_path || strlen(draft->device) >= sizeof lc->mtp_draft_device) {
            if (err_cap) snprintf(err, err_cap, "standalone MTP path or device is too long");
            free(lc); return NULL;
        }
        snprintf(lc->mtp_draft_path, sizeof lc->mtp_draft_path, "%s", draft->path);
        snprintf(lc->mtp_draft_device, sizeof lc->mtp_draft_device, "%s", draft->device);
    }
    snprintf(lc->bin, sizeof(lc->bin), "%s", bin);
    snprintf(lc->gguf, sizeof(lc->gguf), "%s", gguf);
    if (vision && vision->mmproj_path && vision->mmproj_path[0]) {
        snprintf(lc->mmproj, sizeof(lc->mmproj), "%s", vision->mmproj_path);
        snprintf(lc->vision_device, sizeof(lc->vision_device), "%s",
                 vision->device);
    }
    if (cluster_args)
        snprintf(lc->cluster_args, sizeof(lc->cluster_args), "%s", cluster_args);
    snprintf(lc->ngl_arg, sizeof(lc->ngl_arg), "%s",
             ngl_arg && ngl_arg[0] ? ngl_arg
                                   : idletoken_llama_ngl_arg(cluster_args));
    snprintf(lc->log_path, sizeof(lc->log_path), "%s", log_path);
    /* Slot save/restore dir for context growth — private mode only (shared
     * mode drops it here so no later path can pass it to the engine). Created
     * 0700: its files are conversation KV. A stale file from a crashed run is
     * swept now rather than trusted. */
    if (grow_dir && grow_dir[0] && !shared) {
        snprintf(lc->grow_dir, sizeof(lc->grow_dir), "%s", grow_dir);
#ifdef _WIN32
        CreateDirectoryA(lc->grow_dir, NULL);
#else
        mkdir(lc->grow_dir, 0700);
        chmod(lc->grow_dir, 0700);
#endif
        llama_sweep_grow_dir(lc);
    }
    lc->port = port;
    lc->gpu_only = gpu_only;
    lc->n_cpu_moe = n_cpu_moe;
    lc->ctx_size = ctx_size;
    /* Only meaningful when the granted window actually exceeds the trained
     * one — a yarn_orig_ctx at or above ctx_size would ask the engine for a
     * sub-1 RoPE scale, which is compression, not extension. */
    lc->yarn_orig_ctx = (yarn_orig_ctx && ctx_size > yarn_orig_ctx) ? yarn_orig_ctx : 0;
    lc->n_parallel = n_parallel > 0 ? n_parallel : 1;
    lc->shared = shared;
    /* The endpoint is decided ONCE, here, and every later connect reads it —
     * so there is no code path that can quietly reach the engine over TCP
     * after we told the user the link is a socket. A .sock suffix is what the
     * engine keys on, so a caller-supplied path without one would silently get
     * a TCP listener on a nonsense host: caught here instead. */
    if (engine_sock && engine_sock[0]) {
        size_t n = strlen(engine_sock);
        if (n < 6 || strcmp(engine_sock + n - 5, ".sock") != 0) {
            if (err_cap)
                snprintf(err, err_cap,
                         "engine socket path must end in .sock (the engine "
                         "switches address family on that suffix): %s",
                         engine_sock);
            free(lc);
            return NULL;
        }
        if (n >= sizeof(lc->sock_path)) {
            if (err_cap)
                snprintf(err, err_cap, "engine socket path is too long: %s",
                         engine_sock);
            free(lc);
            return NULL;
        }
        snprintf(lc->sock_path, sizeof(lc->sock_path), "%s", engine_sock);
        snprintf(lc->endpoint, sizeof(lc->endpoint), "unix:%s", lc->sock_path);
    } else {
        snprintf(lc->endpoint, sizeof(lc->endpoint), "127.0.0.1:%d", port);
    }
    /* IDLETOKEN_LLAMA_ARGS is appended LAST at spawn, so whatever it contains
     * wins over our own flags — including -v and --log-prompts-dir, which turn
     * the engine into a prompt logger. That is fine for your own machine and
     * unacceptable when the prompts belong to someone else, so shared mode
     * drops the variable entirely (allow-list of extra args = empty set: a
     * deny-list would leak the next time upstream adds a logging flag).
     * The refusal is PRINTED: "no output" cannot be told apart from "never
     * read the variable" — see G-SHARED-2 in docs/shared-mode-plan-2026-08.md. */
    /* Only resource-admitted MTP may reach either platform's spawn path.
     * Disabling it for a diagnostic retains the conservative planned budget. */
    if (idletoken_llama_spec_type(mtp_enabled, getenv("IDLETOKEN_SPEC_TYPE"),
                                  lc->spec_type, err, err_cap) != 0) {
        free(lc);
        return NULL;
    }
    if (strstr(lc->spec_type, "draft-mtp") && lc->n_parallel != 1) {
        if (err && err_cap)
            snprintf(err, err_cap, "MTP memory admission requires one sequence slot; "
                     "remove IDLETOKEN_LLAMA_SLOTS");
        free(lc);
        return NULL;
    }
    fprintf(stderr, "coord: speculative decoding: %s (MTP capability: %s)\n",
            lc->spec_type[0] ? lc->spec_type : "disabled by diagnostic override",
            mtp_enabled ? "supported and resource-admitted" : "not available");
    const char *extra = getenv("IDLETOKEN_LLAMA_ARGS");
    if (extra && extra[0] && lc->shared) {
        fprintf(stderr, "coord: shared mode: IDLETOKEN_LLAMA_ARGS ignored "
                        "(engine args are locked while serving others)\n");
    } else if (extra) {
        /* ...but NOT the flags that decide where tensors live. Because the
         * variable is appended last and llama.cpp's --device handler ASSIGNS
         * rather than appends (common/arg.cpp: `params.devices =
         * parse_device_list(value)`, and repeated args are documented
         * last-wins), `IDLETOKEN_LLAMA_ARGS="--device RPC0"` replaced the
         * coordinator's coordinator-first device list wholesale and moved
         * layer 0 — with the embedding lookup — onto a remote node. That is
         * hard invariant #10, the one measured at 17/17 prompt recovery when
         * violated, and it failed SILENTLY: the "G-PRIV-7 precondition holds"
         * line is printed before this string is appended, so the log asserted
         * a safety the argv then removed.
         *
         * This is a deny-list, and the shared-mode comment above is right that
         * deny-lists leak when upstream adds a flag. The reason it is
         * acceptable here and not there: that set is open-ended (any future
         * logging flag), this one is closed and small (the flags that place
         * tensors), and the engine version is PINNED — a new placement flag can
         * only arrive with a deliberate version bump, which has its own
         * acceptance. Recheck this list when the pin moves.
         *
         * Refuse rather than silently drop: a user who set the variable is
         * trying to do something, and a dropped flag would look like the engine
         * ignoring them for no reason. */
        const char *hit = idletoken_llama_budget_flag(
            extra, strstr(lc->spec_type, "draft-mtp") != NULL,
            candidate_mask_workspace_locked);
        if (hit) {
            /* The caller's buffer is small (256 B at the only call site) and
             * snprintf truncates silently, so the WHY goes to stderr, which has
             * no cap, and `err` carries only the short actionable sentence.
             * The first version of this message was ~380 B and reached the user
             * cut off mid-word. */
            fprintf(stderr,
                    "coord: refusing IDLETOKEN_LLAMA_ARGS: it sets %s, which "
                    "changes scheduler-owned placement or measured graph/draft memory.\n"
                    "coord: layer 0 must stay local and every node must fit its "
                    "admitted weights, context and workspace. Setting %s after "
                    "the planned arguments would invalidate that admission.\n", hit, hit);
            if (err && err_cap)
                snprintf(err, err_cap,
                         "IDLETOKEN_LLAMA_ARGS sets %s, which overrides planned "
                         "placement or measured graph/draft memory. Remove it; use "
                         "IDLETOKEN_SPEC_TYPE for admitted drafting diagnostics.", hit);
            free(lc);
            return NULL;
        }
        snprintf(lc->extra_args, sizeof(lc->extra_args), "%s", extra);
    }
    /* IDLETOKEN_KV_CACHE_TYPE(_V): the one engine knob that survives shared
     * mode — see idletoken_llama_kv_types() for the whole contract. Resolved
     * through the shared function so the planner (coord_main) and this spawn
     * can never disagree about which dtypes are in force. */
    {
        char kverr[128];
        if (idletoken_llama_kv_types(lc->kv_type, lc->kv_type_v,
                                     kverr, sizeof kverr) != 0) {
            fprintf(stderr, "coord: %s\n", kverr);
            if (err && err_cap) snprintf(err, err_cap, "%s", kverr);
            free(lc);
            return NULL;
        }
        if (lc->kv_type[0] || lc->kv_type_v[0])
            fprintf(stderr, "coord: KV cache type K=%s V=%s "
                            "(-ctk/-ctv, flash attention on)\n",
                    lc->kv_type[0] ? lc->kv_type : "f16",
                    lc->kv_type_v[0] ? lc->kv_type_v
                                     : (lc->kv_type[0] ? lc->kv_type : "f16"));
    }
    if (lc->shared) {
        fprintf(stderr, "coord: shared mode: engine args locked, "
                        "prompt logging off\n");
        /* Say which transport, in the log the acceptance script greps. Shared
         * mode without a socket is a real (if unlikely) configuration — say so
         * plainly rather than let the reader assume the stronger one. */
        if (lc->sock_path[0])
            fprintf(stderr, "coord: shared mode: engine link is a unix socket "
                            "(%s), not loopback TCP\n", lc->sock_path);
        else
            fprintf(stderr, "coord: shared mode: WARNING engine link is loopback "
                            "TCP — prompts are readable to anyone who can "
                            "capture loopback on this machine\n");
    }
    pthread_mutex_init(&lc->mu, NULL);

#ifdef _WIN32
    lc->job = CreateJobObjectA(NULL, NULL);
    if (lc->job) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION ji;
        memset(&ji, 0, sizeof(ji));
        ji.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (!SetInformationJobObject(lc->job, JobObjectExtendedLimitInformation,
                                     &ji, sizeof(ji))) {
            CloseHandle(lc->job);
            lc->job = NULL;
        }
    }
#endif
    if (llama_spawn(lc) != 0) {
        if (err_cap) snprintf(err, err_cap, "%s", lc->fail);
#ifdef _WIN32
        if (lc->job) CloseHandle(lc->job);
#endif
        pthread_mutex_destroy(&lc->mu);
        free(lc);
        return NULL;
    }
    lc->state = IDLETOKEN_LLAMA_STARTING;
    fprintf(stderr, "coord: llama-sidecar: spawned %s (pid %lld) on %s, "
                    "%d slot(s) of %u tokens each (-c %llu -np %d), "
                    "engine log: %s\n", lc->bin, lc->pid, lc->endpoint,
            lc->n_parallel, lc->ctx_size,
            (unsigned long long)lc->ctx_size * (unsigned long long)lc->n_parallel,
            lc->n_parallel, lc->log_path);
    if (lc->yarn_orig_ctx)
        fprintf(stderr, "coord: llama-sidecar: YaRN rope scaling x%.6g "
                        "(trained window %u)\n",
                (double)lc->ctx_size / (double)lc->yarn_orig_ctx,
                lc->yarn_orig_ctx);
    if (pthread_create(&lc->tid, NULL, llama_monitor, lc) != 0) {
        if (err_cap) snprintf(err, err_cap, "pthread_create: %s", strerror(errno));
#ifdef _WIN32
        TerminateProcess(lc->child_handle, 1);
        WaitForSingleObject(lc->child_handle, INFINITE);
        CloseHandle(lc->child_handle);
        if (lc->job) CloseHandle(lc->job);
#else
        kill((pid_t)lc->pid, SIGKILL);
        waitpid((pid_t)lc->pid, NULL, 0);
#endif
        pthread_mutex_destroy(&lc->mu);
        free(lc);
        return NULL;
    }
    lc->thread_up = 1;
    return lc;
}

void idletoken_llama_shutdown(idletoken_llama *lc) {
    if (!lc) return;
    pthread_mutex_lock(&lc->mu);
    lc->stop = 1;
    long long pid = lc->pid;
#ifdef _WIN32
    HANDLE child = lc->child_handle;
#endif
    pthread_mutex_unlock(&lc->mu);
    if (lc->thread_up) pthread_join(lc->tid, NULL);
    if (pid > 0) {
#ifdef _WIN32
        if (child) {
            TerminateProcess(child, 0);
            if (WaitForSingleObject(child, 2000) == WAIT_TIMEOUT)
                TerminateProcess(child, 1);
            WaitForSingleObject(child, INFINITE);
            CloseHandle(child);
            lc->child_handle = NULL;
        }
#else
        kill((pid_t)pid, SIGTERM);
        /* give it a moment to exit cleanly, then make sure */
        for (int i = 0; i < 20; i++) {
            if (waitpid((pid_t)pid, NULL, WNOHANG) == (pid_t)pid) { pid = 0; break; }
            llama_sleep_ms(100);
        }
        if (pid > 0) {
            kill((pid_t)pid, SIGKILL);
            waitpid((pid_t)pid, NULL, 0);
        }
#endif
    }
#ifdef _WIN32
    if (lc->job) CloseHandle(lc->job);
#endif
    /* A slot file left in grow_dir is conversation KV on disk; it must not
     * outlive the process that wrote it (a failed restore leaves one). */
    llama_sweep_grow_dir(lc);
    /* Take the socket file with us. Leaving it behind is not a security hole
     * (nothing listens on it once the engine is gone) but it does leave a
     * dead entry in the user's state directory, and the next run would have to
     * decide whether it was stale or live. */
    if (lc->sock_path[0]) {
#ifdef _WIN32
        DeleteFileA(lc->sock_path);
#else
        unlink(lc->sock_path);
#endif
    }
    pthread_mutex_destroy(&lc->mu);
    free(lc);
}

idletoken_llama_state idletoken_llama_get_state(idletoken_llama *lc) {
    if (!lc) return IDLETOKEN_LLAMA_OFF;
    pthread_mutex_lock(&lc->mu);
    idletoken_llama_state st = lc->state;
    pthread_mutex_unlock(&lc->mu);
    return st;
}

const char *idletoken_llama_backend(idletoken_llama *lc) {
    if (!lc) return "off";
    pthread_mutex_lock(&lc->mu);
    const char *name = lc->state != IDLETOKEN_LLAMA_READY ? "unavailable" :
                       lc->qwen_model[0] ? "strata-qwen" :
                       lc->strata_active ? "strata-glimmer" : "llama.cpp";
    pthread_mutex_unlock(&lc->mu);
    return name;
}

int idletoken_llama_restart_count(idletoken_llama *lc) {
    if (!lc) return 0;
    pthread_mutex_lock(&lc->mu);
    int n = lc->restarts_total;
    pthread_mutex_unlock(&lc->mu);
    return n;
}

const char *idletoken_llama_endpoint_of(idletoken_llama *lc) {
    /* No lock: set once before the monitor thread exists, never written after. */
    return lc ? lc->endpoint : "";
}

void idletoken_llama_fail_reason(idletoken_llama *lc, char *out, size_t cap) {
    if (!cap) return;
    out[0] = '\0';
    if (!lc) return;
    pthread_mutex_lock(&lc->mu);
    snprintf(out, cap, "%s", lc->fail);
    pthread_mutex_unlock(&lc->mu);
}

void idletoken_llama_fatal_reason(idletoken_llama *lc, char *out, size_t cap) {
    if (!cap) return;
    out[0] = '\0';
    if (!lc) return;
    pthread_mutex_lock(&lc->mu);
    snprintf(out, cap, "%s", lc->fatal);
    pthread_mutex_unlock(&lc->mu);
}
