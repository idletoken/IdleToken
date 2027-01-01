/* IdleToken local backend and bounded HTTP transport. */
#ifndef IDLETOKEN_LOCAL_SIDECAR_H
#define IDLETOKEN_LOCAL_SIDECAR_H

#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>   /* ssize_t */

typedef enum {
    IDLETOKEN_LLAMA_OFF = 0,
    IDLETOKEN_LLAMA_STARTING,    /* child alive, /health not {"status":"ok"} yet */
    IDLETOKEN_LLAMA_READY,       /* serving */
    IDLETOKEN_LLAMA_RESTARTING,  /* child exited; respawn scheduled (backoff) */
    IDLETOKEN_LLAMA_FAILED,      /* latched: kept crashing, restart won't help */
} idletoken_llama_state;

typedef struct idletoken_llama idletoken_llama;   /* opaque; one per sidecar */

/* Reserved status for an explicitly bound, pre-readiness plan change.
 * Never infer it from engine logs, a loopback response or a signal. */
#define IDLETOKEN_LOCAL_REVIEW_CHANGED 78

typedef struct {
    char entry[1024], key[64], model[64], quant[64];
#ifdef IDLETOKEN_HOST_BINDING_FIELDS
    IDLETOKEN_HOST_BINDING_FIELDS
#endif
    /* Independent programs must attest the actual build and full-weight plan. */
    char program_sha256[65], configuration_sha256[65];
    /* Built-in desktop adapters only. Older unmanaged runs leave it empty. */
    char review_sha256[65];
    /* hostApi=2 only. Empty for the unmodified v1 adapter ABI. */
    char target[48], device_sha256[65], features[32];
    char vram[24], ram[24], unified[4], cc[8];
    char vram_total[24], ram_total[24], max_vram_mb[24], max_ram_mb[24], disk_avail[24];
} idletoken_local_package;

typedef struct {
    int       fd;
    int       status;         /* HTTP status of the response */
    int       chunked;        /* Transfer-Encoding: chunked */
    long long content_left;   /* Content-Length remaining; -1 = read to EOF */
    long long chunk_left;     /* bytes left in the current chunk */
    int       eof;
    /* raw bytes read past the header terminator, drained before recv() */
    char      buf[8192];
    size_t    blen, boff;
    /* --- bounded waiting on the engine (2026-08-17) ---------------------
     * Set by idletoken_llama_http_watch(). `slice_ms` 0 keeps the old
     * behaviour (one unbounded recv). See that function for why this exists. */
    int          slice_ms;      /* per-recv ceiling, ms */
    const char  *watch;         /* endpoint to health-probe while silent */
    int          cancel_fd;     /* downstream client; -1 = no cancellation */
    int          cancelled;     /* downstream closed while this call waited */
    int          idle_timeout_ms; /* 0 = no ordinary idle deadline */
    long long    silent_ms;     /* consecutive silence; any byte resets it */
    long long    probed_at_ms;  /* silence level at the last probe */
} idletoken_llama_conn;

/* Connect to `endpoint` ("host:port", or "unix:<path>" for an AF_UNIX socket —
 * idletoken_llama_endpoint_of hands you the right one), send one request, read
 * the response head. `timeout_ms` > 0 sets a socket send/recv timeout (used by
 * the health probe; pass 0 for inference, where minutes of silence are
 * legitimate). Returns 0 (head parsed, c->status set) or -1. */
int idletoken_llama_http_open(const char *endpoint, const char *method,
                              const char *path,
                              const char *body, size_t body_len,
                              int timeout_ms, idletoken_llama_conn *c);

/* Open a relayed inference request while observing its downstream client.
 * Unlike calling idletoken_llama_http_watch() after open, this covers the wait
 * for the RESPONSE HEAD too. Non-stream llama-server does not send that head
 * until generation is complete, so post-open observation leaves exactly the
 * expensive interval unobservable and lets a disconnected caller orphan a GPU
 * request.
 *
 * `timeout_ms` keeps the ordinary per-idle-read ceiling (0 means none), while
 * `downstream_fd` is the accepted API-client socket. A genuine peer close sets
 * c->cancelled and returns -1; the caller must close `c` and return without
 * trying to write an error to the departed client. While the client remains,
 * the engine may stay silent indefinitely as long as its separate /health
 * probe succeeds. */
int idletoken_llama_http_open_relay(const char *endpoint, const char *method,
                                    const char *path,
                                    const char *body, size_t body_len,
                                    int timeout_ms, int downstream_fd,
                                    idletoken_llama_conn *c);

/* Make reads on `c` wait BOUNDEDLY: recv in slices, and while the engine is
 * silent, check on a SEPARATE connection that it still answers GET /health.
 * `endpoint` is idletoken_llama_endpoint_of(); it must outlive `c`.
 *
 * WHY (2026-08-17, measured on a wedged coordinator — results/coord-wedge-20260817.md).
 * Inference opens with timeout_ms = 0 because minutes of silence during prefill
 * are legitimate. But "no ceiling" is not "a generous ceiling": when the engine
 * stopped serving (process still alive, listener gone), the executor thread
 * stayed parked in recv() on a connection that no longer existed. Nothing could
 * wake it — on Windows, closing a socket from another thread does not reliably
 * return a blocked recv. And because the coordinator executed ONE request at a
 * time back then, that one parked thread was not one lost request but the whole
 * coordinator, permanently, until restart: even GET /health went unanswered.
 * llamacpp mode has served requests from a thread pool since 2026-08-18, so a
 * parked reader now costs one slot rather than the machine — which is why this
 * check is per CONNECTION and must stay that way.
 *
 * The liveness check is the point, not the ceiling. "Is the child process
 * alive" would NOT have caught the observed failure — the process was alive.
 * Only "does it still answer" distinguishes a long prefill from a dead engine,
 * so a big model's prefill can stay silent for as long as it needs. */
void idletoken_llama_http_watch(idletoken_llama_conn *c, const char *endpoint);

/* Next de-chunked payload bytes. >0 = bytes written to dst, 0 = end of body,
 * -1 = transport error. */
ssize_t idletoken_llama_http_read(idletoken_llama_conn *c, void *dst, size_t cap);

/* Read the whole body (caps at max_bytes). Returns a malloc'd NUL-terminated
 * buffer (caller frees) and sets *out_len, or NULL on error. */
char *idletoken_llama_http_read_all(idletoken_llama_conn *c, size_t *out_len,
                                    size_t max_bytes);

void idletoken_llama_http_close(idletoken_llama_conn *c);

#endif
