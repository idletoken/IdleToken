#include "idletoken_platform_http.h"
/* IdleToken coordinator — node discovery, planning, OpenAI/Anthropic API.
 *
 * v0.1 scope (this version):
 *   1. Listen for `--num-workers` workers on `--bind` (default 1).
 *   2. For each: HELLO -> HELLO_ACK -> RESOURCE_REPORT (synchronous,
 *      one connection at a time; workers wait their turn). Keep fds open.
 *   3. Rank workers by election score (vram_usable*1000 + ram_usable).
 *      The "strongest" worker is stage 0 by convention.
 *   4. Equal-split DS4's 43 layers across stages and send ASSIGN_PLAN
 *      to each worker.
 *
 * Election + planning is intentionally simple. The DP allocator from
 * The DP allocator (Jupiter-style) lands later once we have real timing
 * data. v0.1 just proves the wire plumbing end-to-end. */

#include "idletoken_proto.h"
#include "idletoken_net.h"
#include "idletoken_http.h"
#include "idletoken_model.h"
#include "idletoken_muse.h"
#include "idletoken_gguf.h"   /* idletoken_gguf_identity — model identity */
#include "idletoken_plan.h"
#include "idletoken_resource.h"   /* IDLETOKEN_JOIN_REFUSED_MARK */
#include "idletoken_advise.h"
#include "idletoken_discovery.h"
#include "idletoken_sha256.h"   /* session-key fingerprint for logs (never the key) */
#include "idletoken_nodecrypt.h"
#include "idletoken_privacy.h"   /* idletoken_secure_zero */
#include "idletoken_ds4x_tok.h"   /* GGUF byte-BPE tokenizer for ds4x models */
#include "idletoken_llama_sidecar.h"   /* llamacpp single-machine mode (WS-B1) */
#include "idletoken_model_auto.h"   /* open model intake: GGUF -> spec (WS-B4) */
#include "idletoken_modelsize.h"    /* where the memory budget's bytes come from */
#include "idletoken_weights.h"      /* layer-range repo + ggml-RPC cache seeding */
#include "idletoken_enginever.h"   /* engine version invariant (WS-C3) */
#include "idletoken_apiconv.h"   /* Anthropic <-> OpenAI body translation */
#include "idletoken_overflow.h"   /* overflow routing: borrow when this box is full */
#include "idletoken_admission.h"  /* who a loopback request really came from (PROV-28) */
#include "ds4.h"

#include <errno.h>
#include <signal.h>
#include <stdarg.h>

/* WINDOWS: close() is the CRT's, and it takes a FILE DESCRIPTOR. Every fd in
 * this file is a SOCKET handle from accept()/socket(), which the CRT knows
 * nothing about — so `close(sock)` returned -1/EBADF and **left the connection
 * open**. No FIN was ever sent, so a client that reads until end-of-stream sat
 * there until its own timeout: our desktop client showed "the cluster went
 * silent for 300s" AFTER a reply that had in fact completed normally. Handles
 * leaked on top of that.
 *
 * src/worker/worker_main.c has had this exact guard since the Windows port;
 * the coordinator never got it, and Linux/macOS hid the omission completely
 * because there close() is correct for sockets. src/common/net.c also exports
 * idletoken_close_fd() for the same purpose — this mirrors the worker so the
 * ~25 existing call sites stay as they are. */
#ifdef _WIN32
  #include <winsock2.h>
  #include <windows.h>
  #include <bcrypt.h>
  #include <direct.h>
  #undef close
  #define close(fd) closesocket((SOCKET)(fd))
#else
  #include <poll.h>   /* llama_lfd_readable: the accept loop's 1 s pulse */
  #include <sys/socket.h>
#endif
#ifdef __linux__
  #include <sys/prctl.h>
  #include <unistd.h>
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <pthread.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define IDLETOKEN_MAX_WORKERS 16

/* Read deadlines on the worker-facing socket (2026-08-30, CLUS-05/CLUS-13).
 *
 * The join loop is serial: one machine is admitted at a time, and every step is
 * a blocking read. Before these existed, ANY device on the LAN could stop a
 * home cluster from ever forming by opening TCP to the join port and then
 * sending nothing — no join code, no packet after the SYN, no way for the
 * IDLETOKEN_JOIN_WAIT_S deadline to notice, because that deadline is measured
 * around accept() and the stall happens after accept() returns.
 *
 * Each value is sized to the slowest honest case for that step and no larger:
 *   JOIN_STEP  pairing preamble + HELLO + RESOURCE_REPORT — small messages on a
 *              LAN, so seconds of slack, not minutes.
 *   RPC_READY  the worker has to start a real rpc-server (load a backend, bind
 *              a port). Cold Windows machines have been measured in the tens of
 *              seconds.
 *   CACHE      the worker is fetching its layer shard, which is legitimately
 *              minutes — but it reports progress every 256 MiB, so total
 *              SILENCE for this long means the worker is gone or is stalling us
 *              on purpose. */
#define IDLETOKEN_JOIN_STEP_TIMEOUT_MS  15000
#define IDLETOKEN_RPC_READY_TIMEOUT_MS  120000
#define IDLETOKEN_CACHE_SILENCE_TIMEOUT_MS 600000

/* The model this cluster run serves (--model-id, default DSv4-Flash). Set in
 * main() before any worker/HTTP traffic; the fallback keeps early error paths
 * safe. All layer counts / weight sizes come from here — never hard-coded
 * (multi-model design §3.3). */
static const idletoken_model_spec *g_model;

/* Path to the model's vision tower (--mmproj-path / IDLETOKEN_MMPROJ), or ""
 * when the caller supplied none. Only meaningful for a model whose registry row
 * has an mmproj; for anything else a non-empty value here is a refusal, since
 * it would mean the caller thinks this text-only model can see.
 *
 * Empty on a VISION model is not an error: the tower is a separate download and
 * a coordinator may legitimately come up before it exists. What is forbidden is
 * doing that silently — startup logs the downgrade in words, the engine then
 * answers image requests with its own refusal, and nothing pretends the picture
 * was read (hard constraint #11). */
static char g_mmproj_path[1024];
static char g_mtp_draft_path[1024];

/* THIS machine's first compute device, by the engine's own naming.
 *
 * Two callers, and they must agree: the cluster device list puts this name
 * first so layer 0 stays with the embedding table (privacy hard constraint
 * #10), and the sidecar pins the vision tower to it so an image is encoded
 * here rather than wherever llama.cpp happens to register a GPU first. Two
 * copies of this rule would be two chances to drift apart on the one machine
 * where IDLETOKEN_LLAMA_DEVICE is set. */
static const char *coord_local_device_name(void) {
    const char *dev = getenv("IDLETOKEN_LLAMA_DEVICE");
    if (dev && dev[0]) return dev;
#ifdef __APPLE__
    return "MTL0";
#else
    return "CUDA0";
#endif
}

/* Cluster salt + the token-encryption key derived from it (proto v7,
 * docs/inter-node-encryption.md §3). Minted once per coordinator run, shipped
 * in every ASSIGN_PLAN. Stays all-zero when there is no pairing psk, and then
 * g_cluster_key_ok is 0 — this cluster simply cannot encrypt, which N2 turns
 * into a refusal to serve platform traffic rather than a silent cleartext
 * fallback. */
static uint8_t g_cluster_salt[IDLETOKEN_CLUSTER_SALT_BYTES];
static uint8_t g_cluster_key[IDLETOKEN_SESSION_KEY_BYTES];
static int     g_cluster_key_ok;

/* The prompt-excerpt logging decision lives with the origin classifier that
 * gates it (prompt_excerpt_log_on(), further down): the two are one rule, and
 * an earlier draft of this change declared the flag here as well, which the
 * compiler caught only because both spellings initialised it. */
static const idletoken_model_spec *coord_model(void) {
    return g_model ? g_model : idletoken_model_default();
}

/* llamacpp single-machine mode (v2 rebuild WS-B1+B3): non-NULL when this
 * coordinator drives a local idletoken-server sidecar instead of a worker cluster.
 * The chat/tokenize/count_tokens routes then relay to it; every other route
 * (health, stats, models, cluster, capability) is served as before, so the
 * HTTP surface stays byte-compatible. Set once in main() before serving. */
/* Serving OTHER PEOPLE's requests (platform work). A process-level fact
 * decided at argv time: it hardens the engine so this machine's own owner
 * cannot read buyers' prompts by ordinary means. Local use leaves it 0 and is
 * unaffected — reading your own prompts is normal.
 * docs/threat-model-shared-compute-2026-08.md */
static int g_shared_mode = 0;
static idletoken_strata_config g_strata;  /* configured before any threads start */

/* Flash-Next has no marketplace profile. Enforce that here even for a CLI
 * launch or a stale agent that still knows this coordinator's TCP port. */
static int strata_local_only(void) {
    return g_strata.qwen_model && !strcmp(g_strata.qwen_model, "qwen3.8-flash-next");
}

/* A planned switch must not interrupt template/count calls, which run
 * outside the inference gate. No locks are held while queuing for a slot. */
static pthread_rwlock_t g_backend_lock = PTHREAD_RWLOCK_INITIALIZER;

/* Shared mode: the extra listener the platform agent hands plaintext over.
 *
 * Sealing the coordinator↔engine link was only half the path. The agent opens
 * the platform's envelope and then POSTs the SAME plaintext to this process —
 * over loopback TCP, where one `tcpdump -i lo` reads every prompt. Measured on
 * a real node 2026-08-16: 5 hits on the engine leg (now unix), and the API leg
 * still leaking. So shared mode also offers a socket file, and the agent is
 * pointed at it explicitly (--coord-unix) rather than being left to guess.
 *
 * The TCP listener stays up alongside it: the local user's own client talks to
 * it, and tightening the local path is exactly what this feature must not do. */
static char g_api_unix[320] = "";

/* Where we published our admission channel key, kept so the request path can
 * repair the file when a capability fails to verify. Empty when there is no
 * home directory to publish into (the key then lives only in memory and the
 * agent beside us cannot mint at all — a different, already-reported state). */
static char g_adm_channel_path[400] = "";

/* P0-3: is the engine binary the one that shipped with this client?
 *
 * The four ways to read a buyer's prompt on the host machine are all cheap
 * (docs/shared-mode-plan-2026-08.md, "the four openings"); swapping in a self-built engine
 * that logs prompts is one of them, and locking OUR flags does nothing about
 * it. So the binary is hashed against the digest recorded beside it at
 * staging time.
 *
 * A mismatch refuses PLATFORM work and nothing else. Refusing to start would
 * punish the local user for a decision that only concerns other people's
 * prompts — and a developer running a locally built engine is doing something
 * entirely legitimate. `g_engine_unverified` is the reason, in a sentence the
 * platform agent relays as-is; empty means verified. */
static char g_engine_unverified[240] = "";

/* Defined beside engine_integrity_check(); used by the self-test above it. */
static int coord_gguf_is_local_view(const char *gguf, unsigned *covered);

static idletoken_llama *g_llama;
/* The platform metering process uses the same supervised llama.cpp sidecar,
 * but exposes only liveness and raw-text tokenization. Keeping this explicit
 * prevents a vocabulary-only engine from being mistaken for an inference
 * service merely because it has a healthy HTTP listener. */
static int g_tokenizer_only_mode;

/* A cluster is not effectively READY merely because llama-server has finished
 * constructing its CUDA/RPC tensors. The post-load worker keeps public state
 * at "starting" until the GPU-only placement is actually ready for traffic. */
typedef struct {
    pthread_mutex_t mu;
    int state;                    /* 0 = disabled/done, 1 = pending, -1 = failed */
    char base_url[1600];
    char gguf[1280];
    unsigned layer_hi;
    char error[192];
} coord_postload_prefetch;

static coord_postload_prefetch g_postload_prefetch = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
};

static int coord_postload_prefetch_state(void) {
    int state;
    pthread_mutex_lock(&g_postload_prefetch.mu);
    state = g_postload_prefetch.state;
    pthread_mutex_unlock(&g_postload_prefetch.mu);
    return state;
}

static const char *coord_llama_state_name(void) {
    idletoken_llama_state state = idletoken_llama_get_state(g_llama);
    if (state == IDLETOKEN_LLAMA_READY) {
        const int warm = coord_postload_prefetch_state();
        if (warm > 0) return "starting";
        if (warm < 0) return "failed";
    }
    return idletoken_llama_state_name(state);
}
/* Sequence slots the engine was started with (`-np`). Product policy is one
 * local sequence: spend the KV budget on that conversation's context and let
 * platform overflow absorb simultaneous local work. The resource-derived
 * value is still computed/logged for diagnostics, and the measurement-only
 * IDLETOKEN_LLAMA_SLOTS escape hatch can override it. */
static int g_llama_slots = 1;
/* Exact selected context, reported unchanged in stats and service identity.
 * It is 128K by default, or an explicit 256K / 1M, and never grows or shrinks
 * at runtime. g_llama_gpu_only carries the sole supported mode into the sidecar
 * so --poll 0 is applied. */
static uint32_t g_ctx_display;
static int      g_llama_gpu_only;

/* llama.cpp cluster membership exposed to the client status endpoint. Unlike
 * the legacy pipeline these nodes own tensor shares, not contiguous layer
 * ranges. Keep hostname + endpoint so the UI can map its frozen roster to the
 * engine topology without pretending an old PP plan still exists. */
typedef struct {
    char endpoint[64];
    char hostname[64];
    int  fd;   /* worker control fd (pairing channel), kept open for the
                * lifetime of the cluster: HEARTBEAT frames go down it every
                * IDLETOKEN_HB_INTERVAL_MS so workers can tell a dead-but-not-
                * closed coordinator from a live one. -1 once the link breaks;
                * 0/unset in single-machine mode (no peers). */
} idletoken_rpc_peer;
static idletoken_rpc_peer g_rpc_peers[IDLETOKEN_LLPLAN_MAX_NODES];
static int g_n_rpc_peers = 0;

/* Resource rows behind GET /idletoken/v1/capability in llama.cpp mode. The
 * HTTP pool has no legacy `worker_info` roster, so passing NULL,0 used to make
 * that route advise over one uninitialized stack row. Besides inventing
 * capacity numbers, its garbage label pointer crashed the coordinator when a
 * user opened Cluster or Settings during a chat. This value-owned snapshot is
 * immutable after the HTTP workers start. */
static idletoken_node_mem g_capability_nodes[IDLETOKEN_LLPLAN_MAX_NODES];
static int g_n_capability_nodes = 0;

/* The precision this run serves (--quant, default = model's default variant).
 * Empty string for models with no variant menu. Carried in ASSIGN_PLAN so the
 * worker loads the matching GGUF and validates its quant (small-model §3.3). */
static const char *g_quant = "";
static const char *coord_quant(void) { return g_quant ? g_quant : ""; }

/* SHA-256 of our GGUF's metadata region, sent in ASSIGN_PLAN so each worker can
 * prove it opened the same model+quant+layout. All-zero (ok=0) means "we could
 * not read our own copy" — workers must then skip the check, not invent one. */
static uint8_t g_model_identity[32] = {0};
static int     g_model_identity_ok = 0;

typedef struct {
    int      fd;
    uint8_t  uuid[16];
    char     hostname[64];
    char     version[64];
    char     bind_addr[64];
    uint8_t  os_family;
    /* llama.cpp build version from HELLO ("" = worker predates the field, or
     * legacy INFER worker). WS-C3: in rpc-cluster mode this must equal the
     * coordinator's own engine version or the worker is refused by name. */
    char     engine_version[IDLETOKEN_ENGINE_VERSION_MAX];

    char     gpu_name[64];
    uint8_t  cc_major, cc_minor, unified, _r0;
    uint64_t vram_total, vram_used_other, vram_usable;
    uint64_t ram_total,  ram_used_other,  ram_usable;
    uint64_t ram_pinnable;   /* measured pinned-memory ceiling, 0 = unknown (see idletoken_resource.h) */
    uint32_t engine_flags;   /* IDLETOKEN_ENGINE_FLAG_* read from the worker's engine binary (RESOURCE_REPORT) */
    uint32_t cpu_count;
    uint64_t disk_avail;
    uint32_t net_link_mbps;
    uint8_t  can_run_ds4;
    uint8_t  rpc_cpu_active; /* requested as endpoint device 1 in RPC_ASSIGN */
    uint64_t rpc_request_id; /* HELLO request id echoed by the deferred RPC_READY */

    /* derived */
    uint64_t score;
    uint8_t  stage_id;
    uint16_t layer_lo;   /* u16 on the wire too — models may exceed 255 layers */
    uint16_t layer_hi;
    /* Post-load usage as reported by LOAD_MODEL_DONE. This used to be parsed and
     * discarded; D2's slot self-sizing needs it to work out how much room the
     * machine has left for KV. */
    uint64_t vram_used_after, ram_used_after;

    /* Session key from the pairing preamble (docs/inter-node-encryption.md N0).
     *
     * PAIR_HELLO/PAIR_ACCEPT has always derived one — from the psk plus both
     * nonces, so it is fresh per pairing — and both sides then threw it away as
     * a local variable. Keeping it is the whole of N0: nothing encrypts yet, but
     * the material the token-id encryption (N1) needs now survives to where the
     * inference messages are actually sent.
     *
     * has_session_key = 0 for a cluster formed with a plain --coordinator: that
     * path has no shared secret at all, so it can never be encrypted, and N2
     * turns that into a refusal to serve platform traffic rather than a silent
     * cleartext fallback. */
    uint8_t  session_key[IDLETOKEN_SESSION_KEY_BYTES];
    uint8_t  has_session_key;

    /* Token-field crypto for this link (proto v7). One state per peer: it holds
     * both a send counter and a receive high-water mark, and the coordinator
     * talks to stage 0 (INFER_BEGIN) and hears from the last stage
     * (INFER_LOGITS), which are different workers unless the cluster has one
     * stage. Keyed with the cluster key, not the pairwise session key, so the
     * same nonce rules cover the stage<->stage links too. */
    idletoken_nodecrypt nc;
} idletoken_worker_info;

/* Short, non-reversible fingerprint of a session key, for logs and for the N0
 * gate to compare the two ends with. Never log the key itself: the whole point
 * of N0 is that this value stops being ephemeral, and a log line is exactly the
 * kind of place a secret gets left behind (see G_NO_PROMPT_LOG for the last
 * time that happened here). */
static void session_key_fp(const uint8_t *key, char out[9]) {
    uint8_t d[32];
    idletoken_sha256_ctx c;
    idletoken_sha256_init(&c);
    idletoken_sha256_update(&c, key, IDLETOKEN_SESSION_KEY_BYTES);
    idletoken_sha256_final(&c, d);
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 4; i++) { out[i * 2] = hex[d[i] >> 4]; out[i * 2 + 1] = hex[d[i] & 15]; }
    out[8] = '\0';
}

static void usage(FILE *out) {
    fprintf(out,
"idletoken-coord  cluster coordinator + OpenAI/Anthropic API (v0.1)\n"
"Usage: idletoken-coord [--bind H:P] [--num-workers N] [--ctx-size N]\n"
"                    [--model-id ID] [--model-path P] [--quant Q] [--n-predict N]\n"
"                    [--max-decode N]\n"
"\n"
"Optional:\n"
"  --bind H:P          worker-facing TCP (default: 0.0.0.0:14100)\n"
"  --num-workers N     wait for N workers, then plan (default: 1)\n"
"  --force-cluster     honor an explicit multi-machine choice even when the\n"
"                      selected model and precision also fit locally\n"
"  --ctx-size N        exact context window. Exactly one of 131072 (default),\n"
"                      262144 or 1048576; any other value is refused rather\n"
"                      than rounded, because only these are measured\n"
"  --model-id ID       model to serve, from the model registry\n"
"                      (default: deepseek-v4-flash; other registered models\n"
"                      need their backend implemented first)\n"
"  --model-path P      GGUF path each worker should load. Absolute path is\n"
"                      taken as-is; relative path is resolved by each worker\n"
"                      under its --gguf-dir.  (default: the model's own name)\n"
"  --gguf-dir DIR      where THIS process finds its own copy for the tokenizer\n"
"                      when --model-path is a bare filename (which is what\n"
"                      --quant leaves you with). Workers are unaffected.\n"
"  --quant Q           precision for small models (e.g. Q4_K_M, Q8_0, BF16);\n"
"                      default = the model's default variant. Ignored for\n"
"                      models with a single precision.\n"
"  --max-decode N      ceiling on tokens generated per request (default: 4096,\n"
"                      0 = bounded only by the remaining context). The client\n"
"                      passes the user's setting here, so it is configuration,\n"
"                      not a compiled-in constant -- and it ships 0, so this\n"
"                      4096 applies only when the engine is run by hand, where\n"
"                      a bounded default is the friendlier accident.\n"
"  --n-predict N       decode steps to drive after cluster_ready (default: 1;\n"
"                      0 = skip warmup so the first HTTP request starts at pos 0,\n"
"                      needed for token-exact comparison against single-node ds4)\n"
"  --seq-slots N|auto  persistent sequence slots (default: auto). Each slot is one\n"
"                      independent KV sequence on every worker, so N interleaved\n"
"                      conversations keep their prefix caches instead of\n"
"                      overwriting each other. Costs N x KV memory per worker —\n"
"                      raise it only if the workers have the headroom.\n"
"                      'auto' derives it from what is actually left after the\n"
"                      weights load: min over workers of (free / KV-per-seq),\n"
"                      using half the free memory and capped at stages x 2.\n"
"                      Pass 1 to get exactly the pre-v4 single-sequence behaviour.\n"
"  --concurrent-decode N|auto  interleave up to N requests to fill the PP\n"
"                      pipeline bubble (default: auto). While the coordinator\n"
"                      waits for request A's logits, stage 0 sits idle; with\n"
"                      N>1 it starts B in that window (measured 1.41x on a\n"
"                      2-machine cluster). 'auto' turns it on only when the\n"
"                      stages span >=2 machines: several stages on ONE box share\n"
"                      one GPU, so the bubble is not idle hardware and\n"
"                      interleaving is a net loss there (measured 0.91x).\n"
"                      Capped by --seq-slots — two requests must never share one\n"
"                      KV slot. Pass 0 to force strictly-one-at-a-time.\n"
"  --api-bind H:P      HTTP API bind addr (default: 127.0.0.1:8000). Non-loopback\n"
"                      hosts are overridden to 127.0.0.1 (loud) — the API serves\n"
"                      its own machine only. Exceptions: --tokenizer-only, or\n"
"                      IDLETOKEN_API_ALLOW_LAN=1 (tests/operators).\n"
"  --http              serve HTTP API on --api-bind after warmup\n"
"  --tokenizer-only    platform metering instance: spawn --engine-bin with\n"
"                      llama.cpp --vocab-only against --model (legacy\n"
"                      --model-path also accepted), then serve ONLY /health +\n"
"                      /idletoken/v1/tokenize on --api-bind. A vocabulary-only\n"
"                      GGUF is sufficient; no model weights or ds4 binary are used.\n"
"  --api-token TOK     require `Authorization: Bearer TOK` or `x-api-key: TOK`\n"
"                      on /v1/messages and /v1/chat/completions (401 otherwise).\n"
"                      /health and /idletoken/v1/cluster/status stay open — clients and\n"
"                      peers poll them for liveness/pairing. Also via env\n"
"                      IDLETOKEN_API_TOKEN. (default: no auth — acceptable\n"
"                      because the API answers only its own machine)\n"
"\n");
    /* Split out so the no-cap default is printed FROM the constant. */
    fprintf(out,
"Overflow: borrow another machine when this one is full (docs/api-surface §5):\n"
"  --overflow-url URL  platform base URL. Enables overflow; without it nothing\n"
"                      is ever forwarded. http:// only — the request is sealed\n"
"                      to the platform's key before it goes out, so the\n"
"                      transport is plaintext by design (env IDLETOKEN_OVERFLOW_URL)\n"
"  --overflow-key K    the account key the borrowed time is billed to. Sealed\n"
"                      inside the envelope, never sent as a header\n"
"                      (env IDLETOKEN_OVERFLOW_KEY)\n"
"  --overflow-wait-s N only forward when the estimated wait is at least N\n"
"                      seconds (default 0 = forward as soon as this machine is\n"
"                      full). Requests from the platform are NEVER forwarded,\n"
"                      whatever this says.\n"
"  --overflow-daily-cap N  stop forwarding past N milli-credits of platform\n"
"                      spend in one UTC day (default %d = no local cap). This\n"
"                      is an operator stop-loss; the account Spark balance is\n"
"                      the product's default spend gate.\n"
"                      --api-token is optional because the API is loopback-only;\n"
"                      browser Origin requests are rejected independently.\n"
"\n", IDLETOKEN_OVF_DEFAULT_DAILY_CAP_MILLI);
    fprintf(out,
"Single-machine engine mode (v2; give BOTH paths to enable):\n"
"  --shared            serving other people's requests: lock engine args,\n"
"                      move the engine link onto a unix socket, and refuse\n"
"                      platform work if the engine binary is not the one\n"
"                      that shipped (env IDLETOKEN_SHARED). Local use does\n"
"                      not need it, and keeps IDLETOKEN_LLAMA_ARGS.\n"
"  --api-unix P        ALSO accept API requests on unix socket P (0600).\n"
"                      The platform agent opens the envelope and forwards\n"
"                      plaintext here; over TCP that leg is readable with\n"
"                      one tcpdump on this machine. The TCP listener stays\n"
"                      up for the local user's own client.\n"
"  --ctx-size 8192     Windows single-node Muse IQ3_XXS or pinned Qwen only\n"
"  --strata-qwen ID    standalone Windows Qwen package (Qwen4 shared, Flash-Next local only)\n"
"  --strata-bin P      prefer native Glimmer (Windows, local Muse text GGUF)\n"
"  --strata-required   fail on launch errors instead of using llama.cpp\n"
"  --strata-nvfp4      allow automatic Glimmer prefill (default: prefer MXFP8)\n"
"  --engine-bin P      inference engine binary to spawn (idletoken-server)\n"
"                      (env IDLETOKEN_LLAMA_SERVER_BIN)\n"
"  --model P           GGUF the engine loads (env IDLETOKEN_LLAMA_GGUF)\n"
"                      env IDLETOKEN_GGUF_SHA256=1 also prints the file's\n"
"                      whole-file SHA-256 before start (minutes on a large\n"
"                      model; diagnostic only — the download gate is the\n"
"                      client's)\n"
"  --max-vram-mb N     cap this machine's usable VRAM at N MiB before planning\n"
"                      (client usage slider; 0 = no cap; engine mode)\n"
"  --max-ram-mb N      cap this machine's usable RAM at N MiB (same contract\n"
"                      as the worker flag of the same name)\n"
"  --engine-port N     engine port on 127.0.0.1 (default 18099; env\n"
"                      IDLETOKEN_LLAMA_PORT). The engine is loopback-only;\n"
"                      the coordinator API (--api-bind, --api-token) is the\n"
"                      only external surface. With --shared the engine binds\n"
"                      a unix socket instead and this port is used only to\n"
"                      name it. Extra engine args via\n"
"                      IDLETOKEN_LLAMA_ARGS (whitespace-split).\n"
"                      IDLETOKEN_FORCE_BACKEND=ds4 skips this mode (loud).\n"
"                      With an explicit --num-workers N (and pairing), this\n"
"                      becomes llamacpp CLUSTER mode: N idletoken-worker\n"
"                      --rpc-supervisor nodes join, each gets the cluster TLS\n"
"                      PSK through the pairing channel, and the local\n"
"                      idletoken-server spans them via --rpc/--tensor-split with\n"
"                      layer 0 pinned to this machine. Local device name via\n"
"                      IDLETOKEN_LLAMA_DEVICE (default MTL0 on macOS, CUDA0\n"
"                      elsewhere); PSK file via IDLETOKEN_RPC_PSK_FILE\n"
"                      (default ~/.idletoken/rpc_psk).\n"
"\n"
"Pairing / LAN discovery (workers join by code — no manual --coordinator):\n"
"  --create            mint a fresh join code and advertise on the LAN\n"
"  --pair-code CODE    advertise this cluster under join code CODE\n"
"  --pair-account C    account mode: cloud cluster label C (+ --account-token,\n"
"                      --rendezvous) so same-account machines self-assemble\n"
"  --account-token JWT bearer token proving the account (account mode)\n"
"  --rendezvous H:P    cloud rendezvous endpoint (account mode)\n"
"  --discovery-port N  UDP discovery port (default 14097)\n"
"  -h, --help          show this help\n");
}

static int do_hello(int fd, idletoken_worker_info *w, uint64_t *out_request_id) {
    uint8_t hp[1024];
    idletoken_msg_header h;
    if (idletoken_recv_msg(fd, &h, hp, sizeof(hp)) != 0) {
        fprintf(stderr, "coord: recv HELLO: %s\n", strerror(errno));
        return -1;
    }
    if (h.msg_type != IDLETOKEN_MSG_HELLO) {
        fprintf(stderr, "coord: expected HELLO, got 0x%04x\n", h.msg_type);
        return -1;
    }
    /* net.c only rejects NEWER versions; refuse older workers explicitly —
     * v2 changed the ASSIGN_PLAN layout (model_id + u16 layer range), silent
     * mixed-version clusters would mis-parse it. */
    if (h.version != IDLETOKEN_PROTO_VERSION) {
        fprintf(stderr, "coord: worker speaks protocol v%u, we need v%u — "
                        "upgrade the older side\n",
                (unsigned)h.version, (unsigned)IDLETOKEN_PROTO_VERSION);
        return -1;
    }

    idletoken_buf b;
    idletoken_buf_init(&b, hp, h.payload_bytes);
    uint8_t pad3[3];
    idletoken_buf_get_bytes(&b, w->uuid, 16);
    /* _strict, not the truncating read (CLUS-06/CLUS-14). These three fields
     * are an identity, a dialable address and a version compared for equality;
     * a value that did not fit is a DIFFERENT value, and silently keeping its
     * first 63 bytes is how two machines end up sharing one name. */
    idletoken_buf_get_str_strict(&b, w->hostname,  sizeof(w->hostname));
    idletoken_buf_get_str_strict(&b, w->version,   sizeof(w->version));
    idletoken_buf_get_str_strict(&b, w->bind_addr, sizeof(w->bind_addr));
    idletoken_buf_get_u8   (&b, &w->os_family);
    idletoken_buf_get_bytes(&b, pad3, 3);
    if (b.err) { fprintf(stderr, "coord: HELLO payload malformed\n"); return -1; }

    /* Passing the pairing handshake proves the peer holds the join code. It
     * proves nothing about the BYTES it then sends (CLUS-14). These strings go
     * straight into log lines and into the /idletoken/v1/cluster/status JSON
     * body, so a quote or a newline here is a document-rewriting or
     * log-forging primitive available to any authorized-but-modified worker.
     * Refuse at ingress; the status writer escapes as well. */
    /* bind_addr is the strict one: this coordinator dials it and hands it to
     * llama-server as an `--rpc` argument, so it must look like an address and
     * nothing else. hostname and version are labels — they are printed and
     * shown, never used to decide who may do what — so they only have to be
     * safe to print, and a machine whose name contains a parenthesis should
     * not be locked out of its owner's own cluster over a charset. */
    if (!idletoken_peer_host_ok(w->bind_addr, sizeof(w->bind_addr))) {
        fprintf(stderr, "coord: HELLO rejected — the rpc endpoint is empty, "
                        "over-long, or is not an address\n");
        return -1;
    }
    if (!idletoken_peer_label_ok(w->hostname, sizeof(w->hostname)) ||
        !idletoken_peer_label_ok(w->version, sizeof(w->version))) {
        fprintf(stderr, "coord: HELLO rejected — the machine name or version "
                        "string is empty, over-long, or carries control "
                        "characters, quotes or non-ASCII bytes\n");
        return -1;
    }
    /* Optional trailing field (WS-C3): the worker's llama.cpp build version.
     * Read only when bytes remain, so a pre-C3 worker's HELLO still parses;
     * a failed optional read must not poison the verdict above. */
    w->engine_version[0] = '\0';
    if (b.pos + 2 <= h.payload_bytes) {
        idletoken_buf ev = b;   /* copy: keep b's err state pristine */
        char ver[IDLETOKEN_ENGINE_VERSION_MAX] = "";
        /* Strict: this string is compared for EQUALITY against ours to enforce
         * the one cluster invariant. A truncated engine version that happens to
         * match our first 63 bytes would pass a gate it should have failed. */
        if (idletoken_buf_get_str_strict(&ev, ver, sizeof(ver)) == 0 && !ev.err &&
            idletoken_peer_label_ok(ver, sizeof(ver)))
            snprintf(w->engine_version, sizeof(w->engine_version), "%s", ver);
    }
    *out_request_id = h.request_id;
    return 0;
}

static int send_hello_ack(int fd, uint64_t request_id) {
    idletoken_msg_header h = {
        .magic = IDLETOKEN_PROTO_MAGIC,
        .version = IDLETOKEN_PROTO_VERSION,
        .msg_type = IDLETOKEN_MSG_HELLO_ACK,
        .payload_bytes = 0,
        .request_id = request_id,
        .stage_id = IDLETOKEN_STAGE_COORD,
        .segment_id = IDLETOKEN_SEGMENT_NONE,
    };
    if (idletoken_send_msg(fd, &h, NULL, 0) != 0) {
        fprintf(stderr, "coord: send HELLO_ACK: %s\n", strerror(errno));
        return -1;
    }
    return 0;
}

/* Refusing ACK: the accept path used to just close the socket, which left the
 * rejected machine's operator staring at "connection reset" with no reason.
 * docs/wire-protocol.md has always specified accepted/reject_message here; an
 * empty payload still means "accepted" so older coordinators stay compatible. */
static void send_hello_reject(int fd, uint64_t request_id, uint8_t reasoncode,
                              const char *why) {
    uint8_t p[512];
    idletoken_buf b;
    idletoken_buf_init(&b, p, sizeof(p));
    idletoken_buf_put_u8 (&b, 0);            /* accepted = no */
    idletoken_buf_put_u8 (&b, reasoncode);
    idletoken_buf_put_u8 (&b, 0);
    idletoken_buf_put_u8 (&b, 0);            /* reserved[2] */
    idletoken_buf_put_u16(&b, (uint16_t)IDLETOKEN_PROTO_VERSION);
    idletoken_buf_put_u16(&b, 0);            /* reserved */
    idletoken_buf_put_u32(&b, 0);            /* heartbeat_secs: n/a, not joining */
    idletoken_buf_put_str(&b, "idletoken-coord v0.1.0-pre");
    idletoken_buf_put_str(&b, why);
    if (b.err) return;

    idletoken_msg_header h = {
        .magic = IDLETOKEN_PROTO_MAGIC,
        .version = IDLETOKEN_PROTO_VERSION,
        .msg_type = IDLETOKEN_MSG_HELLO_ACK,
        .payload_bytes = b.pos,
        .request_id = request_id,
        .stage_id = IDLETOKEN_STAGE_COORD,
        .segment_id = IDLETOKEN_SEGMENT_NONE,
    };
    (void)idletoken_send_msg(fd, &h, p, b.pos);
}

static int recv_resource_report(int fd, idletoken_worker_info *w) {
    uint8_t rp[1024];
    idletoken_msg_header h;
    if (idletoken_recv_msg(fd, &h, rp, sizeof(rp)) != 0) {
        fprintf(stderr, "coord: recv RESOURCE_REPORT: %s\n", strerror(errno));
        return -1;
    }
    if (h.msg_type != IDLETOKEN_MSG_RESOURCE_REPORT) {
        fprintf(stderr, "coord: expected RESOURCE_REPORT, got 0x%04x\n", h.msg_type);
        return -1;
    }

    idletoken_buf b;
    idletoken_buf_init(&b, rp, h.payload_bytes);
    uint32_t r1 = 0, r2 = 0;
    uint8_t pad7[7];
    idletoken_buf_get_str  (&b, w->gpu_name, sizeof(w->gpu_name));
    idletoken_buf_get_u8   (&b, &w->cc_major);
    idletoken_buf_get_u8   (&b, &w->cc_minor);
    idletoken_buf_get_u8   (&b, &w->unified);
    idletoken_buf_get_u8   (&b, &w->_r0);
    idletoken_buf_get_u64  (&b, &w->vram_total);
    idletoken_buf_get_u64  (&b, &w->vram_used_other);
    idletoken_buf_get_u64  (&b, &w->vram_usable);
    idletoken_buf_get_u64  (&b, &w->ram_total);
    idletoken_buf_get_u64  (&b, &w->ram_used_other);
    idletoken_buf_get_u64  (&b, &w->ram_usable);
    idletoken_buf_get_u32  (&b, &w->cpu_count);
    idletoken_buf_get_u32  (&b, &r1);            /* = measured pinned ceiling in MiB, 0 = unknown */
    w->ram_pinnable = (uint64_t)r1 << 20;
    idletoken_buf_get_u64  (&b, &w->disk_avail);
    idletoken_buf_get_u32  (&b, &w->net_link_mbps);
    idletoken_buf_get_u32  (&b, &r2);            /* engine capability flags (was reserved; old workers send 0) */
    w->engine_flags = r2;
    idletoken_buf_get_u8   (&b, &w->can_run_ds4);
    idletoken_buf_get_bytes(&b, pad7, 7);
    if (b.err) { fprintf(stderr, "coord: RESOURCE_REPORT payload malformed\n"); return -1; }

    /* The GPU name is a peer-chosen string that reaches the cluster/status JSON
     * and the log (CLUS-14). An unprintable one is replaced rather than
     * refused: unlike the endpoint, nothing is decided from it, so losing a
     * machine over a vendor's odd device string would be the worse failure. */
    if (!idletoken_peer_label_ok(w->gpu_name, sizeof(w->gpu_name)))
        snprintf(w->gpu_name, sizeof(w->gpu_name), "(unnamed GPU)");

    w->score = w->vram_usable;
    return 0;
}

static int cmp_worker_desc(const void *pa, const void *pb) {
    const idletoken_worker_info *a = (const idletoken_worker_info *)pa;
    const idletoken_worker_info *b = (const idletoken_worker_info *)pb;
    if (a->score < b->score) return  1;
    if (a->score > b->score) return -1;
    return 0;
}

/* Resource-proportional split + mode decision live in src/common/plan.c as
 * pure unit-tested functions (src/tools/plan_test.c). This wrapper adapts
 * idletoken_worker_info (callers pass it sorted by usable VRAM) and stamps
 * stage ids / contiguous layer ranges. */
/* Page-lockable RAM is a hard admission cap. Patch 0007's staged pageable
 * tail was withdrawn after measuring the slow path, so an old engine carrying
 * that marker must not turn this limit into an oversubscription escape hatch. */
static uint64_t worker_plan_ram_pinnable(const idletoken_worker_info *w) {
    return w->ram_pinnable;
}

static void plan_layers(idletoken_worker_info *ws, int n, idletoken_mode mode,
                        uint32_t ctx_size) {
    if (n <= 0) return;

    idletoken_node_mem nodes[IDLETOKEN_MAX_WORKERS] = {0};
    for (int i = 0; i < n && i < IDLETOKEN_MAX_WORKERS; i++) {
        nodes[i].vram_usable = ws[i].vram_usable;
        nodes[i].ram_usable  = ws[i].ram_usable;
        nodes[i].ram_pinnable= worker_plan_ram_pinnable(&ws[i]);
        nodes[i].unified     = ws[i].unified;
        nodes[i].backend     = IDLETOKEN_BACKEND_OF_OS(ws[i].os_family);
        snprintf(nodes[i].label, sizeof nodes[i].label, "%s", ws[i].hostname);
    }

    int counts[IDLETOKEN_MAX_WORKERS];

    const int n_layers = (int)coord_model()->n_layers;

    /* Test/override hook: IDLETOKEN_FORCE_LAYERS="c0,c1,..." pins each stage's
     * layer count (strongest-first order), bypassing the proportional split.
     * Counts must sum to the model's layer count. It is a diagnostic override,
     * never a way to bypass runtime GPU admission. */
    const char *force = getenv("IDLETOKEN_FORCE_LAYERS");
    if (force && force[0]) {
        int sum = 0, k = 0;
        const char *p = force;
        while (*p && k < n) {
            counts[k++] = (int)strtol(p, NULL, 10);
            while (*p && *p != ',') p++;
            if (*p == ',') p++;
        }
        for (int i = 0; i < k; i++) sum += counts[i];
        if (k == n && sum == n_layers) {
            fprintf(stderr, "coord: IDLETOKEN_FORCE_LAYERS override active: %s\n", force);
            int lo2 = 0;
            for (int i = 0; i < n; i++) {
                ws[i].stage_id = (uint8_t)i;
                ws[i].layer_lo = (uint16_t)lo2;
                ws[i].layer_hi = (uint16_t)(lo2 + counts[i]);
                lo2 += counts[i];
            }
            return;
        }
        fprintf(stderr, "coord: IDLETOKEN_FORCE_LAYERS ignored (need %d counts summing to %d; got %d summing to %d)\n",
                n, n_layers, k, sum);
    }

    if (idletoken_plan_layers(coord_model(), nodes, n, ctx_size, counts, mode) != 0) {
        /* More workers than layers: give everything to the strongest.
         * (Upstream should reject such clusters at join time.) */
        fprintf(stderr, "coord: plan_layers rejected n=%d; single-stage fallback\n", n);
        ws[0].stage_id = 0;
        ws[0].layer_lo = 0;
        ws[0].layer_hi = (uint16_t)n_layers;
        return;
    }

    int lo = 0;
    for (int i = 0; i < n; i++) {
        ws[i].stage_id = (uint8_t)i;
        ws[i].layer_lo = (uint16_t)lo;
        ws[i].layer_hi = (uint16_t)(lo + counts[i]);
        lo += counts[i];
    }
}

static int send_assign_plan(const idletoken_worker_info *w, int cluster_size,
                            const idletoken_worker_info *prev, const idletoken_worker_info *next,
                            uint32_t ctx_size, const char *model_path,
                            const char *coord_inbox, uint8_t mode) {
    uint8_t buf[2048];
    idletoken_buf b;
    idletoken_buf_init(&b, buf, sizeof(buf));

    /* v2 layout: u16 layer range + model identity (id/backend/n_layers) so a
     * worker can pick its backend and validate the range — see proto.h. */
    idletoken_buf_put_u8(&b, (uint8_t)cluster_size);
    idletoken_buf_put_u8(&b, w->stage_id);
    idletoken_buf_put_u8(&b, 0);                  /* segment_id, v0.1 */
    idletoken_buf_put_u8(&b, mode);               /* idletoken_mode: 1=GPU_ONLY */
    idletoken_buf_put_u16(&b, w->layer_lo);
    idletoken_buf_put_u16(&b, w->layer_hi);
    idletoken_buf_put_u16(&b, coord_model()->n_layers);
    idletoken_buf_put_u8(&b, coord_model()->backend);
    idletoken_buf_put_u8(&b, 0);                  /* pad */
    idletoken_buf_put_u32(&b, ctx_size);
    idletoken_buf_put_u32(&b, 0);                 /* prefill_cap: 0 = worker picks */
    idletoken_buf_put_u8(&b, 1);                  /* hc_dtype: 1=F32 (v0.1) */
    uint8_t pad7[7] = {0};
    idletoken_buf_put_bytes(&b, pad7, 7);
    /* Model identity: sha256 of the GGUF metadata region (see gguf.h). Zeros
     * when this coordinator could not read its own copy — the worker reads
     * all-zero as "not vouched for" and skips, exactly as before. */
    idletoken_buf_put_bytes(&b, g_model_identity, 32);
    (void)g_model_identity_ok;
    idletoken_buf_put_str(&b, coord_model()->id);
    idletoken_buf_put_str(&b, coord_quant());     /* selected precision (may be "") */
    idletoken_buf_put_str(&b, model_path);
    idletoken_buf_put_str(&b, prev ? prev->bind_addr : "");
    idletoken_buf_put_str(&b, next ? next->bind_addr : "");
    idletoken_buf_put_str(&b, coord_inbox ? coord_inbox : "");
    /* v7: cluster salt, last field so older parsers stop before it. Every node
     * derives the token-encryption key from psk + this salt, so it needs no
     * distribution (docs/inter-node-encryption.md §3). All-zero when this
     * cluster has no shared secret at all (a --coordinator cluster). */
    idletoken_buf_put_bytes(&b, g_cluster_salt, IDLETOKEN_CLUSTER_SALT_BYTES);
    if (b.err) { fprintf(stderr, "coord: ASSIGN_PLAN pack overflow\n"); return -1; }

    idletoken_msg_header h = {
        .magic = IDLETOKEN_PROTO_MAGIC,
        .version = IDLETOKEN_PROTO_VERSION,
        .msg_type = IDLETOKEN_MSG_ASSIGN_PLAN,
        .payload_bytes = b.pos,
        .request_id = 0,
        .stage_id = IDLETOKEN_STAGE_COORD,
        .segment_id = IDLETOKEN_SEGMENT_NONE,
    };
    if (idletoken_send_msg(w->fd, &h, buf, b.pos) != 0) {
        fprintf(stderr, "coord: send ASSIGN_PLAN to %s: %s\n", w->hostname, strerror(errno));
        return -1;
    }
    return 0;
}

/* Drive one INFER round (single decode token, or one prefill chunk) across the
 * cluster: INFER_BEGIN(pos0, tokens[n_tokens]) -> stage 0, INFER_LOGITS <- last
 * stage, argmax. n_tokens == 1 is the decode path; n_tokens > 1 is a prefill
 * chunk (workers take ds4's batched prefill kernels — numerics identical to
 * official single-machine chunked prefill). Chunk size must respect
 * ds4_prefill_chunk_cap_for_ctx(ctx). Returns 0 with `*out_token` = argmax of
 * the last position's logits. `lbuf` must be ≥ 8 + N_VOCAB*4 bytes.
 * (v5 dropped the INFER_TOKEN_ACK broadcast that used to close each round —
 * it was a pure pipeline barrier; see idletoken_proto.h.)
 *
 * --- Split into send / recv halves (E3.2) ---
 * The split exists so the executor can **send a B** during the window where A
 * has gone out but A's logits have not come back -- and that window is exactly
 * the pipeline bubble: stage 0 has handed A downstream and is sitting idle.
 * coord_infer_round() remains the send+recv combination; prefill and today's
 * serial decode keep using it, unchanged. */
static int coord_round_send(idletoken_worker_info *ws, int n,
                            uint64_t req_id,
                            uint32_t pos0,
                            const uint32_t *tokens, uint32_t n_tokens,
                            int first_chunk, uint8_t seq_id) {
    (void)n;
    if (n_tokens == 0) return -1;
    idletoken_worker_info *stage0 = &ws[0];

    /* 1. INFER_BEGIN -> stage 0 */
    const size_t begin_cap = 20 + (size_t)n_tokens * 4 + IDLETOKEN_NODECRYPT_OVERHEAD;
    uint8_t *buf = malloc(begin_cap);
    if (!buf) return -1;
    idletoken_buf b;
    idletoken_buf_init(&b, buf, begin_cap);
    idletoken_buf_put_u8 (&b, n_tokens > 1 ? 1 : 2);  /* phase: 1=PREFILL_CHUNK, 2=DECODE_TOKEN */
    /* is_first_chunk = this call starts a new sequence at pos0. A REAL worker
     * that sees first together with pos0==0 calls ds4_session_rewind(0) before
     * writing KV, clearing the compressed layers' rolling state so one session
     * cannot contaminate the next. */
    idletoken_buf_put_u8 (&b, first_chunk ? 1 : 0);
    idletoken_buf_put_u8 (&b, 0);             /* is_last_chunk (reserved) */
    idletoken_buf_put_u8 (&b, seq_id);        /* v4: which sequence slot's KV this round uses */
    idletoken_buf_put_u32(&b, pos0);
    idletoken_buf_put_u32(&b, n_tokens);
    idletoken_buf_put_u32(&b, 0);             /* reserved */
    /* Token ids: encrypted when this cluster has a key (proto v7). The receiver
     * needs no flag -- it derived the same key from the same salt, so it knows
     * which form to expect. A cluster with no pairing secret sends them in the
     * clear, which is the honest state for a --coordinator cluster and is what
     * N2 refuses to serve platform traffic on. */
    if (stage0->nc.ready) {
        /* Sized from n_tokens rather than a compile-time cap: prefill chunk
         * sizes come from ds4_prefill_chunk_cap_for_ctx(), so a fixed array here
         * would be a second, quieter limit on how big a chunk may be. */
        size_t tcap = (size_t)n_tokens * 4;
        uint8_t *tbuf = malloc(tcap);
        uint8_t *wrapped = malloc(tcap + IDLETOKEN_NODECRYPT_OVERHEAD);
        if (!tbuf || !wrapped) { free(tbuf); free(wrapped); free(buf); return -1; }
        idletoken_buf tb;
        idletoken_buf_init(&tb, tbuf, tcap);
        for (uint32_t i = 0; i < n_tokens; i++) idletoken_buf_put_u32(&tb, tokens[i]);
        size_t wlen = 0;
        idletoken_nc_rc nrc = tb.err ? IDLETOKEN_NC_EINVAL
            : idletoken_nodecrypt_wrap(&stage0->nc, tbuf, tb.pos,
                                       wrapped, tcap + IDLETOKEN_NODECRYPT_OVERHEAD, &wlen);
        if (nrc == IDLETOKEN_NC_OK) idletoken_buf_put_bytes(&b, wrapped, wlen);
        idletoken_secure_zero(tbuf, tcap);
        free(tbuf); free(wrapped);
        if (nrc != IDLETOKEN_NC_OK) {
            fprintf(stderr, "coord: could not encrypt INFER_BEGIN token ids\n");
            free(buf); return -1;
        }
    } else {
        for (uint32_t i = 0; i < n_tokens; i++) idletoken_buf_put_u32(&b, tokens[i]);
    }
    if (b.err) { free(buf); return -1; }
    idletoken_msg_header bh = {
        .magic = IDLETOKEN_PROTO_MAGIC,
        .version = IDLETOKEN_PROTO_VERSION,
        .msg_type = IDLETOKEN_MSG_INFER_BEGIN,
        .payload_bytes = b.pos,
        .request_id = req_id,
        .stage_id = IDLETOKEN_STAGE_COORD,
        .segment_id = IDLETOKEN_SEGMENT_NONE,
    };
    int send_rc = idletoken_send_msg(stage0->fd, &bh, buf, b.pos);
    free(buf);
    if (send_rc != 0) {
        fprintf(stderr, "coord: send INFER_BEGIN: %s\n", strerror(errno));
        return -1;
    }
    return 0;
}

static double coord_prof_now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

/* Receive one INFER_LOGITS and take the argmax. `out_req_id` reports which
 * request these logits belong to: the worker copies the request_id from the
 * INFER_BEGIN header straight into LOGITS (worker_main.c), so interleaved
 * requests can be claimed **without touching the protocol**. */
static int coord_round_recv(idletoken_worker_info *ws, int n,
                            uint8_t *lbuf, size_t lbuf_cap,
                            uint32_t *out_token, uint64_t *out_req_id) {
    if (out_token) *out_token = 0;
    if (out_req_id) *out_req_id = 0;
    idletoken_worker_info *last = &ws[n - 1];

    /* 2. recv INFER_LOGITS from last stage */
    idletoken_msg_header lh;
    if (idletoken_recv_msg(last->fd, &lh, lbuf, lbuf_cap) != 0) {
        fprintf(stderr, "coord: recv INFER_LOGITS: %s\n", strerror(errno));
        return -1;
    }
    if (lh.msg_type != IDLETOKEN_MSG_INFER_LOGITS) {
        fprintf(stderr, "coord: expected LOGITS got 0x%04x\n", lh.msg_type);
        return -1;
    }
    idletoken_buf lb;
    idletoken_buf_init(&lb, lbuf, lh.payload_bytes);
    uint32_t got_pos = 0, got_n_vocab = 0;
    idletoken_buf_get_u32(&lb, &got_pos);
    idletoken_buf_get_u32(&lb, &got_n_vocab);
    /* v6 SHORT FORM: n_vocab == 0 means the last stage already took the argmax
     * and the payload is just the winning token id. That is the normal case —
     * this function's only use of a full distribution has always been to pick
     * its maximum, so shipping ~1 MB per token to learn 4 bytes was the single
     * largest non-compute cost per token (~6.9 ms of 32.8 on one machine over
     * loopback; worse across a LAN).
     *
     * The long form is still accepted, and must stay accepted: it is what
     * IDLETOKEN_FULL_LOGITS=1 produces, and it is what any non-greedy sampling
     * will need. Handling both here is what keeps "add temperature/top-p" a
     * change to this file rather than a change to the wire. */
    uint32_t argmax = 0;
    if (got_n_vocab == 0) {
        /* 8 header bytes + the token field, which is 4 in the clear and
         * 4 + overhead when encrypted (proto v7). Checking the wrong minimum
         * would reject every encrypted frame as "too small". */
        const uint32_t need = 8 + (last->nc.ready ? 4 + IDLETOKEN_NODECRYPT_OVERHEAD : 4);
        if (lb.err || lh.payload_bytes < need) {
            fprintf(stderr, "coord: INFER_LOGITS short form too small (%u B, need %u)\n",
                    (unsigned)lh.payload_bytes, need);
            return -1;
        }
        if (last->nc.ready) {
            uint8_t tw[4 + IDLETOKEN_NODECRYPT_OVERHEAD], tp[4];
            size_t got = 0;
            idletoken_buf_get_bytes(&lb, tw, sizeof(tw));
            idletoken_nc_rc nrc = lb.err ? IDLETOKEN_NC_EINVAL
                : idletoken_nodecrypt_unwrap(&last->nc, tw, sizeof(tw), tp, sizeof(tp), &got);
            if (nrc != IDLETOKEN_NC_OK || got != 4) {
                fprintf(stderr, "coord: INFER_LOGITS token failed to decrypt (rc=%d)\n", (int)nrc);
                return -1;
            }
            idletoken_buf tb; idletoken_buf_init(&tb, tp, got);
            idletoken_buf_get_u32(&tb, &argmax);
        } else {
            idletoken_buf_get_u32(&lb, &argmax);
        }
        if (lb.err || argmax >= coord_model()->n_vocab) {
            fprintf(stderr, "coord: INFER_LOGITS short form token %u out of range "
                            "(n_vocab=%u)\n", argmax, coord_model()->n_vocab);
            return -1;
        }
    } else {
    /* vocab must match THIS model's registry entry — never a hard-coded DSv4
     * constant (multi-model §3.3: no model-specific numbers in the planner). */
    if (lb.err || got_n_vocab != coord_model()->n_vocab ||
        lh.payload_bytes < 8 + (uint64_t)got_n_vocab * sizeof(float)) {
        fprintf(stderr, "coord: INFER_LOGITS malformed (pos=%u n_vocab=%u)\n",
                got_pos, got_n_vocab);
        return -1;
    }
    const float *logits = (const float *)(lbuf + 8);
    float    best   = logits[0];
    for (uint32_t i = 1; i < got_n_vocab; i++) {
        if (logits[i] > best) { best = logits[i]; argmax = i; }
    }
    (void)best;
    }

    /* v5: this used to broadcast INFER_TOKEN_ACK to **every** stage. Removed --
     * no worker had any use for the pos/token it carried (received, parsed,
     * logged, dropped), yet it acted as a hard barrier: each worker blocked at
     * the end of the round waiting for the ACK, so stage 0 could not start the
     * next round until the coordinator had collected LOGITS (i.e. until every
     * stage had finished), forcing the whole pipeline to run serially. Removing
     * it is a precondition for E3 micro-batching, and it also saves N sends plus
     * N blocking receives per token.
     * WARNING: the coordinator must never send it again -- a stray ACK would
     * arrive where the worker expects the next INFER_BEGIN and be treated as a
     * protocol error. */
    (void)got_pos;
    if (out_token)  *out_token  = argmax;
    if (out_req_id) *out_req_id = lh.request_id;
    return 0;
}

/* The send + recv combination, equivalent to coord_infer_round before the split. */
static int coord_infer_round(idletoken_worker_info *ws, int n,
                             uint64_t req_id,
                             uint32_t pos0,
                             const uint32_t *tokens, uint32_t n_tokens,
                             int first_chunk, uint8_t seq_id,
                             uint8_t *lbuf, size_t lbuf_cap,
                             uint32_t *out_token) {
    if (out_token) *out_token = 0;
    if (coord_round_send(ws, n, req_id, pos0, tokens, n_tokens, first_chunk, seq_id) != 0)
        return -1;
    return coord_round_recv(ws, n, lbuf, lbuf_cap, out_token, NULL);
}

/* Back-compat single-token wrapper (warmup loop + decode loop use this). */
static int coord_decode_step(idletoken_worker_info *ws, int n,
                             uint64_t req_id,
                             uint32_t pos, uint32_t in_token, uint8_t seq_id,
                             uint8_t *lbuf, size_t lbuf_cap,
                             uint32_t *out_token) {
    return coord_infer_round(ws, n, req_id, pos, &in_token, 1, 0, seq_id,
                             lbuf, lbuf_cap, out_token);
}

/* SIGPIPE flooding the process when a client closes early is annoying; the
 * sendall path checks return codes so we just ignore the signal.
 * Windows has no SIGPIPE at all — a send() to a closed socket just returns
 * WSAECONNRESET, which the sendall path already handles. */
static void ignore_sigpipe(void) {
#ifndef _WIN32
    struct sigaction sa = {0};
    sa.sa_handler = SIG_IGN;
    sigaction(SIGPIPE, &sa, NULL);
#endif
}

/* ---- Request intake queue (E1, docs/scheduler-design.md §6-E1) ------------
 *
 * This used to be a straight line: `accept -> handle -> close`. **Concurrent
 * requests were absorbed by the TCP backlog alone**, so the platform could
 * neither see how many were queued nor be told "I am busy". It is now two
 * halves:
 *   intake thread   accept -> enqueue (unbounded; disconnect removes demand)
 *   executor thread dequeue -> handle_http_request (**still one at a time**)
 *
 * Why execution stays serial: real concurrent execution means advancing rounds
 * of several sequences out of phase inside the PP pipeline (E3 micro-batching),
 * which requires rewriting the round driver and the workers' synchronization
 * points. E1 only makes concurrency **explicit**: queue depth is observable, a
 * E3 gets its precondition of having more than one request in hand (decode
 * within a single sequence is inherently serial, and with no second request
 * there is no bubble to fill).
 *
 * The thread boundary is deliberately narrow: only this fd queue crosses
 * threads. `g_slots`, `g_stats` and the prefix history are still **touched by
 * the executor thread only**, so they need no locks -- deliberately, because
 * putting locks on the inference path is far too easy to get wrong.
 *
 * Capacity is not a request error. The local coordinator owns a durable wait:
 * it keeps accepted requests until execution or cancellation, and reports the
 * live depth so the platform can prefer another machine. */

typedef struct coord_intake_node {
    int fd;
    long long at_ms;
    struct coord_intake_node *next;
} coord_intake_node;

typedef struct {
    coord_intake_node *head, *tail;
    int      len;
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    int      cap;          /* 0 = unbounded, retained in the stats wire contract */
    int      stop;
} coord_intake;

static coord_intake g_intake;

static long long now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static void intake_init(int cap) {
    (void)cap;
    memset(&g_intake, 0, sizeof(g_intake));
    g_intake.cap = 0;
    pthread_mutex_init(&g_intake.mu, NULL);
    pthread_cond_init(&g_intake.cv, NULL);
}

/* Current queue length (for /idletoken/v1/stats; an instantaneous snapshot, lock held
 * briefly). */
static int intake_depth(void) {
    pthread_mutex_lock(&g_intake.mu);
    int d = g_intake.len;
    pthread_mutex_unlock(&g_intake.mu);
    return d;
}

/* Enqueue. Returns -1 only during shutdown or after the peer disconnected.
 * Allocation pressure delays admission instead of being reported as load. */
static int intake_push(int fd) {
    coord_intake_node *node = NULL;
    while (!node) {
        node = malloc(sizeof(*node));
        if (node) break;
        if (idletoken_peer_closed(fd)) return -1;
#ifdef _WIN32
        Sleep(250);
#else
        struct timespec nap = { 0, 250000000L };
        nanosleep(&nap, NULL);
#endif
    }
    node->fd = fd;
    node->at_ms = now_ms();
    node->next = NULL;
    pthread_mutex_lock(&g_intake.mu);
    if (g_intake.stop) {
        pthread_mutex_unlock(&g_intake.mu);
        free(node);
        return -1;
    }
    if (g_intake.tail) g_intake.tail->next = node;
    else g_intake.head = node;
    g_intake.tail = node;
    g_intake.len++;
    pthread_cond_signal(&g_intake.cv);
    pthread_mutex_unlock(&g_intake.mu);
    return 0;
}

/* Dequeue, blocking until there is work or stop is set. `*queued_ms` returns
 * the real queueing delay. */
/* Non-blocking variant: returns -1 immediately when the queue is empty. The
 * executor must not block here while it already has requests in flight -- doing
 * so would starve those in-flight requests until new work arrived. */
static int intake_try_pop(long long *queued_ms) {
    pthread_mutex_lock(&g_intake.mu);
    if (g_intake.len == 0) { pthread_mutex_unlock(&g_intake.mu); return -1; }
    coord_intake_node *node = g_intake.head;
    int fd = node->fd;
    long long at = node->at_ms;
    g_intake.head = node->next;
    if (!g_intake.head) g_intake.tail = NULL;
    g_intake.len--;
    pthread_mutex_unlock(&g_intake.mu);
    free(node);
    if (queued_ms) *queued_ms = now_ms() - at;
    return fd;
}

static int intake_pop(long long *queued_ms) {
    pthread_mutex_lock(&g_intake.mu);
    while (g_intake.len == 0 && !g_intake.stop)
        pthread_cond_wait(&g_intake.cv, &g_intake.mu);
    if (g_intake.len == 0) { pthread_mutex_unlock(&g_intake.mu); return -1; }
    coord_intake_node *node = g_intake.head;
    int fd = node->fd;
    long long at = node->at_ms;
    g_intake.head = node->next;
    if (!g_intake.head) g_intake.tail = NULL;
    g_intake.len--;
    pthread_mutex_unlock(&g_intake.mu);
    free(node);
    if (queued_ms) *queued_ms = now_ms() - at;
    return fd;
}

/* Live serving counters for GET /idletoken/v1/stats — the dashboard's "how is my
 * cluster doing" panel. Same trust level as /health (no token gate): counts
 * only, never content. Single-threaded HTTP loop → plain fields, no locking.
 * last_tok_per_s = decode-loop throughput of the most recent chat request
 * (excludes prefill; the first token is the prefill's sample). */
static struct {
    uint64_t  requests;         /* completed chat requests (both protocols) */
    uint64_t  in_tokens;
    uint64_t  out_tokens;
    uint64_t  cache_hits;       /* requests that hit KV prefix reuse (P1, see kv-cache-design.md) */
    /* EWMA of end-to-end service time (E1). The platform's cost function turns
     * this into "how long a request would wait on this machine" (§4.2b).
     * Previously the platform could only infer it from the round-trip latency it
     * observed itself, which folded in network time and queueing. */
    double    service_ms_ewma;
    /* EWMA of TTFT (**time to first token**). The platform's admission decision
     * is bounded by a TTFT budget (the performance targets table),
     * whereas service_ms_ewma is the duration of a **whole request** -- an order
     * of magnitude apart (generating a few hundred tokens takes tens of seconds,
     * while the 8K tier's budget is 5 seconds). The platform used to compare the
     * full duration against the TTFT budget, so any honestly-reporting real
     * machine was judged unable to keep up.
     * Definition: **start of execution -> first token**, excluding the
     * coordinator's own intake queueing. The platform accounts for queueing
     * separately as queue_depth x avg_service_ms, so including it here would
     * double count. */
    double    ttft_ms_ewma;
    uint64_t  queued_total_ms;  /* cumulative real queueing time; divide by requests for the mean wait */
    uint64_t  cached_tokens;    /* cumulative prefill tokens saved */
    long long started_at;       /* unix s, set when API serving starts */
    long long last_request_at;  /* unix s of the last completed request */
    double    last_tok_per_s;
} g_stats;

/* g_stats is written by whoever finishes a request. In cluster mode that is one
 * executor thread and this lock is never contended; in llamacpp mode (P2) it is
 * any of the pool threads, so the counters need it. Held for a handful of
 * arithmetic operations only — never across an engine call. */
static pthread_mutex_t g_stats_mu = PTHREAD_MUTEX_INITIALIZER;

/* Request ids used to be derived from g_stats.requests, which two concurrent
 * requests can read as the same value — and the id ends up in the response the
 * client correlates by. A counter of its own, bumped on issue rather than on
 * completion, cannot collide. */
static uint64_t g_req_seq;

static uint64_t coord_next_req_id(void) {
    pthread_mutex_lock(&g_stats_mu);
    uint64_t n = ++g_req_seq;
    pthread_mutex_unlock(&g_stats_mu);
    return ((uint64_t)time(NULL) << 16) ^ n;
}

/* --- llamacpp-mode inference admission (P2) --------------------------------
 *
 * The engine normally serves one local sequence (`-np 1`). This gate is the
 * coordinator's half of that number: at most `slots` relays touch the engine
 * concurrently. Requests beyond that width stay queued for local service while
 * periodically trying shared compute. Capacity never becomes a client-facing
 * refusal; only the caller closing its socket removes a queued request.
 *
 * Non-inference routes (/health, stats, tokenize) never take the gate, which is
 * what keeps the dashboard answering while every slot is mid-generation. */
static struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    int slots;      /* concurrent relays allowed (== the engine's -np) */
    int qcap;       /* 0 means unbounded; retained in the stats wire contract */
    int active;     /* relays in flight */
    int waiting;    /* threads parked on cv */
} g_infer;

/* Called once, before any worker thread exists. */
static void infer_gate_init(int slots) {
    if (slots < 1) slots = 1;
    memset(&g_infer, 0, sizeof(g_infer));
    g_infer.slots = slots;
    g_infer.qcap  = 0;       /* unbounded local wait; 0 is the wire sentinel */
    pthread_mutex_init(&g_infer.mu, NULL);
    pthread_cond_init(&g_infer.cv, NULL);
}

/* 0 = go ahead (caller MUST release), -1 = busy right now (caller waits). */
static int infer_gate_try_acquire(void) {
    pthread_mutex_lock(&g_infer.mu);
    if (g_infer.active >= g_infer.slots) {
        pthread_mutex_unlock(&g_infer.mu);
        return -1;
    }
    g_infer.active++;
    pthread_mutex_unlock(&g_infer.mu);
    return 0;
}

static void infer_gate_waiter_add(void) {
    pthread_mutex_lock(&g_infer.mu);
    g_infer.waiting++;
    pthread_mutex_unlock(&g_infer.mu);
}

static void infer_gate_waiter_remove(void) {
    pthread_mutex_lock(&g_infer.mu);
    if (g_infer.waiting > 0) g_infer.waiting--;
    pthread_mutex_unlock(&g_infer.mu);
}

static void infer_gate_release(void) {
    pthread_mutex_lock(&g_infer.mu);
    if (g_infer.active > 0) g_infer.active--;
    pthread_cond_signal(&g_infer.cv);
    pthread_mutex_unlock(&g_infer.mu);
}

static void infer_gate_snapshot(int *active, int *waiting, int *slots, int *qcap) {
    pthread_mutex_lock(&g_infer.mu);
    if (active)  *active  = g_infer.active;
    if (waiting) *waiting = g_infer.waiting;
    if (slots)   *slots   = g_infer.slots;
    if (qcap)    *qcap    = g_infer.qcap;
    pthread_mutex_unlock(&g_infer.mu);
}

/* Listening fd for the intake thread (read by it alone; the executor thread
 * never touches it). */
static int g_intake_lfd = -1;

/**
 * The intake thread: accept and enqueue, nothing else. Queue depth is reported
 * to the platform so new work can prefer another machine, but a request already
 * accepted here is never rejected for capacity.
 */
static void *intake_accept_thread(void *ud) {
    (void)ud;
    for (;;) {
        int cfd = idletoken_accept_tcp(g_intake_lfd);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            pthread_mutex_lock(&g_intake.mu);
            g_intake.stop = 1;
            pthread_cond_broadcast(&g_intake.cv);
            pthread_mutex_unlock(&g_intake.mu);
            return NULL;
        }
        if (intake_push(cfd) != 0) {
            close(cfd);
        }
    }
}


/* ---- KV prefix reuse (engine half of P1, docs/kv-cache-design.md §A/§6) ---
 *
 * Semantics: the coordinator remembers the token sequence actually materialized
 * in the workers' KV -- the previous request's prompt plus the generated tokens
 * already fed back in, occupying absolute KV positions [base, base+len). If a
 * new request's prompt **strictly extends** that history (token for token equal
 * and longer), only the suffix is sent to prefill (pos0 = base+len), skipping
 * recomputation of the common prefix. That is the real basis for
 * cache_hit=true / cached_tokens=len in the sealed response contract, which the
 * platform discounts against.
 *
 * Why only strict extension: on the worker side the rolling state of
 * ds4_session's compressed layers (CSA/HCA) is append-only, and going backwards
 * requires ds4_session_rewind -- but the v1 wire protocol has no rewind message
 * and the worker never calls it. Append-only reuse is semantically identical to
 * what already happens (today we blindly append across requests anyway); the
 * only change is that we continue **only when the history really matches**,
 * which makes the regression risk zero. A mismatch takes the old path and
 * recomputes the whole prompt (KV positions keep growing in that case; the
 * ceiling and a rewind message are left for the real-hardware phase, see TODO).
 *
 * Token-level matching is naturally conservative about re-tokenization drift
 * (generated ids disagreeing with a re-rendered template): a divergence is a
 * miss, correctness is unaffected, we simply save a little less. The HTTP loop
 * is single threaded, so no locks. */
typedef struct {
    uint32_t *v;      /* the materialized token sequence */
    uint32_t  len;
    uint32_t  cap;
    uint32_t  base;   /* absolute KV position corresponding to v[0] */
    int       valid;
    /* --- v4 multi-sequence (E2) ----------------------------------------
     * Each slot corresponds to a ds4_session / ds4x_runner that **really
     * exists** on the worker side. pos is that slot's own KV cursor; there is no
     * global infer_pos any more, which was the root cause of "two interleaved
     * sessions overwrite each other".
     *
     * Hard rule: the coordinator's slot count must be <= the number of sessions
     * a worker can actually create, and seq_ids must correspond one to one. A
     * history describes what **that slot alone** materialized. If the
     * coordinator believes slot 1 has history while the worker's slot 1 session
     * does not exist or has been recycled into a different sequence, it will
     * skip prefill for tokens that were never computed -- and the output is
     * silently wrong. So slots are "declared by the coordinator, created lazily
     * by the worker per seq_id", with both sides aligned. */
    uint32_t  pos;    /* this slot's KV cursor (next absolute position to write) */
    uint64_t  used_at;/* monotonically increasing use counter, for LRU eviction */
    /* E3.3: this slot is held by a request in flight. When requests interleave,
     * **two of them must never select the same slot** -- each would write the KV
     * of the same worker sequence according to its own history, overwrite the
     * other, and then produce **silently** wrong output (no error, because each
     * side's own ledger is self-consistent). */
    int       in_flight;
} coord_kv_slot;

/* Slot count: 1 by default, so behaviour is identical to v3 (zero regression).
 * --seq-slots N enables multiple sequences. The protocol ceiling is
 * IDLETOKEN_MAX_SEQ_SLOTS; the real ceiling is KV memory, not the protocol. */
static coord_kv_slot g_slots[IDLETOKEN_MAX_SEQ_SLOTS];
/* 0 = auto (computed from resources after load, see coord_auto_seq_slots);
 * >0 = explicitly set by the user. The automatic value is computed once the
 * workers have reported LOAD_MODEL_DONE -- only then do we know how much memory
 * is left for KV. */
static int           g_n_slots = 0;
static int           g_n_slots_auto = 0;   /* the computed value, reported even when the user overrides it (the client shows "auto: N") */
/* E3.3: how many requests the executor drives at once (filling PP pipeline
 * bubbles). -1 = auto (the default, decided from the topology after load);
 * 0 = forced off; >0 = set by the user. The resolved effective value lives in
 * g_concurrent_live, and that is what `/idletoken/v1/stats` reports -- the platform's rate
 * limiting and wait estimates need the **real concurrency**, and using the KV
 * slot count would make a serially-executing machine look like it runs N in
 * parallel. */
static int           g_concurrent_decode = -1;
static int           g_concurrent_live   = 0;
static uint64_t      g_slot_clock = 0;

static void kv_slot_reset(int s) {
    free(g_slots[s].v);
    uint32_t keep_pos  = g_slots[s].pos;      /* the cursor must not rewind just because the history was invalidated */
    /* The LRU timestamp must not be cleared either. Clearing it makes the slot
     * we just used instantly look "least recently used", so every miss picks the
     * same slot and overwrites it again while the others stay idle -- multiple
     * sequences would be enabled in name only. (Caught by e2e: with
     * --seq-slots 4, six interleaved requests all landed on slot 0.) */
    uint64_t keep_used = g_slots[s].used_at;
    /* The in-flight flag must survive for the same reason: reset only
     * invalidates the history ledger, it does not mean the request finished.
     * Clearing it would mark a slot that is being written as free, and another
     * request would select it straight away -- the same class of bug as above. */
    int      keep_busy = g_slots[s].in_flight;
    memset(&g_slots[s], 0, sizeof(g_slots[s]));
    g_slots[s].pos       = keep_pos;
    g_slots[s].used_at   = keep_used;
    g_slots[s].in_flight = keep_busy;
}

static void kv_slots_reset_all(void) {
    for (int s = 0; s < IDLETOKEN_MAX_SEQ_SLOTS; s++) {
        free(g_slots[s].v);
        memset(&g_slots[s], 0, sizeof(g_slots[s]));
    }
    g_slot_clock = 0;
}

static int kv_hist_push_slot(int s, uint32_t tok) {
    coord_kv_slot *h = &g_slots[s];
    if (h->len == h->cap) {
        uint32_t ncap = h->cap ? h->cap * 2 : 1024;
        uint32_t *nv = realloc(h->v, (size_t)ncap * sizeof(uint32_t));
        if (!nv) { kv_slot_reset(s); return -1; }
        h->v = nv;
        h->cap = ncap;
    }
    h->v[h->len++] = tok;
    return 0;
}

/* Length of the common prefix between a new prompt and a slot's history
 * (token level, compared from the start). */
static uint32_t kv_hist_common_slot(int s, const int *prompt, uint32_t n_prompt) {
    const coord_kv_slot *h = &g_slots[s];
    uint32_t i = 0, lim = h->len < n_prompt ? h->len : n_prompt;
    while (i < lim && (uint32_t)prompt[i] == h->v[i]) i++;
    return i;
}

/* Whether this slot can serve the prompt as a strict extension (i.e. prefill
 * only the suffix). */
static int kv_slot_extends(int s, const int *prompt, uint32_t n_prompt) {
    const coord_kv_slot *h = &g_slots[s];
    return h->valid && h->len > 0 &&
           h->pos == h->base + h->len &&
           n_prompt > h->len &&
           kv_hist_common_slot(s, prompt, n_prompt) == h->len;
}

/**
 * How many bytes of KV **each additional** sequence costs (the denominator of
 * decision D2, §4.5b).
 *
 * Note this is the **marginal** cost, not `idletoken_model_overhead()`: that one
 * includes CUDA context and workspace, base costs **shared by all sequences**,
 * and multiplying them by the sequence count would compute far fewer slots than
 * the machine can actually run.
 *
 * It is only computable for models whose KV scales with the sequence count:
 * - GQA / MLA: `kv_bytes_per_token_layer x ctx x layers on this machine`.
 * - HYBRID (Qwen3.5 linear attention): only 1 layer in N is full attention and
 *   grows linearly with ctx; the linear layers hold a **fixed-size** recurrent
 *   state. Account for them per cycle, **rounding the full-attention layer count
 *   up** -- underestimating KV means OOM.
 * - DSV4: `kv_kind == IDLETOKEN_KV_DSV4` uses the per-tier calibrated table
 *   (docs/architecture.md §5), where base and KV are entangled and the
 *   **marginal term cannot be separated** -> return 0 and let the caller fall
 *   back to a single slot. Enabling multiple sequences for DSv4 first requires
 *   the **measured** `kv_bytes_per_token` report that §4.5 calls for; until then
 *   we would rather not enable it.
 */
static uint64_t coord_kv_bytes_per_seq(const idletoken_model_spec *m,
                                       uint32_t ctx, uint32_t layers) {
    if (!m || layers == 0 || ctx == 0) return 0;
    if (m->kv_kind == IDLETOKEN_KV_HYBRID) {
        const uint32_t iv = m->full_attn_interval ? m->full_attn_interval : 1;
        const uint64_t n_full = ((uint64_t)layers + iv - 1) / iv;
        const uint64_t n_lin  = (uint64_t)layers - n_full;
        return (uint64_t)m->kv_bytes_per_token_layer * ctx * n_full
             + (uint64_t)m->state_bytes_per_layer * n_lin;
    }
    if (m->kv_kind == IDLETOKEN_KV_MLA || m->kv_kind == IDLETOKEN_KV_GQA) {
        if (m->kv_bytes_per_token_layer == 0) return 0;
        return (uint64_t)m->kv_bytes_per_token_layer * ctx * layers;
    }
    return 0;   /* DSV4 calibrated table: no separable marginal KV */
}

/**
 * Compute the number of concurrent sequence slots from available resources
 * (decision D2, §4.5b).
 *
 * Users will generally never set this, so it needs a default that is **usable as
 * is**. Every input is something the coordinator already has, so the wire
 * protocol does not change:
 *   free_i = usable_i - used after load (from LOAD_MODEL_DONE)
 *   slots  = clamp( min_i floor(free_i x SHARE / kv_per_seq_i), 1, stages x 2 )
 *
 * Three deliberately conservative choices:
 * - **min, not sum**: under PP every stage stores the KV of its own layers for
 *   the same sequence, so the tightest stage decides how many can run. Summing
 *   would produce a number that cannot actually run.
 * - **cap at stages x 2**: filling the pipeline takes roughly N micro-batches in
 *   flight, and 2N leaves room for jitter; beyond that we only tie up KV without
 *   buying throughput (B1 saturates well before).
 * - **use only half of free** (`KV_SHARE`): concurrency also raises activation
 *   and workspace usage, which kv_per_seq does not cover. Better to run one
 *   sequence fewer than to have sequence N hit OOM halfway through.
 *
 * Only the GPU working-set budget is eligible. Unified-memory probes report
 * that one budget through vram_usable; host RAM is never a second pool.
 */
#define KV_SHARE_NUM 1
#define KV_SHARE_DEN 2

static int coord_auto_seq_slots(const idletoken_model_spec *mi,
                                const idletoken_worker_info *ws, int n, uint32_t ctx_size) {
    if (!mi || n <= 0 || ctx_size == 0) return 1;
    int best = INT_MAX;
    for (int i = 0; i < n; i++) {
        uint32_t layers = (ws[i].layer_hi > ws[i].layer_lo)
                        ? (uint32_t)(ws[i].layer_hi - ws[i].layer_lo) : 0;
        uint64_t kv_per_seq = coord_kv_bytes_per_seq(mi, ctx_size, layers);
        if (kv_per_seq == 0) return 1;   /* no marginal KV for this model: stick to one slot */
        uint64_t usable = ws[i].vram_usable;
        uint64_t used   = ws[i].vram_used_after;
        uint64_t freeb = usable > used ? usable - used : 0;
        int slots = (int)((freeb / KV_SHARE_DEN * KV_SHARE_NUM) / kv_per_seq);
        if (slots < best) best = slots;
    }
    if (best == INT_MAX) return 1;
    int cap = n * 2;
    if (cap > IDLETOKEN_MAX_SEQ_SLOTS) cap = IDLETOKEN_MAX_SEQ_SLOTS;
    if (best < 1) best = 1;
    if (best > cap) best = cap;
    return best;
}

/**
 * Select a slot for a prompt (the core decision of E2).
 *
 * 1. Prefer, among the slots that can **strictly extend**, the one with the
 *    longest history -- that is the only case where prefill is really saved.
 * 2. If none can extend, take the **least recently used** slot, discard its
 *    history and start over.
 *
 * Evicting by LRU rather than by "longest common prefix" is deliberate: when a
 * slot cannot extend, however long the common prefix is it saves not one token
 * (the compressed layers' rolling state is append-only and the wire protocol has
 * no rewind), so that information is noise here; LRU instead preserves the
 * active sessions that may still be extended on the next turn.
 */
/* Returns the slot to use; **returns -1 when every slot is in flight**, on which
 * the caller makes the request come back later rather than grabbing a slot that
 * is being written. */
/* Whether interleaved execution is worth enabling is decided by the
 * **topology**, not by the slot count:
 *   - One stage: there is no pipeline bubble at all.
 *   - Several stages on the same machine: they contend for the same GPU, the
 *     "bubble" is not idle hardware, and interleaving only gets in the way
 *     (measured 0.91x with two workers on one machine -- slower than serial).
 *   - Several stages across >=2 machines: while the coordinator waits for A's
 *     logits, stage 0 really is idle (measured 1.41x across machines, saturating
 *     the end-to-end / slowest-stage bound).
 * Concurrency is min(stage count, slot count): covering the pipeline depth is
 * enough, and more only adds queueing. */
static int coord_auto_concurrent_decode(const idletoken_worker_info *ws, int n) {
    if (!ws || n < 2) return 0;
    int distinct = 0;
    for (int i = 0; i < n; i++) {
        int seen = 0;
        for (int j = 0; j < i; j++)
            if (!strcmp(ws[i].hostname, ws[j].hostname)) { seen = 1; break; }
        if (!seen) distinct++;
    }
    if (distinct < 2) return 0;
    const int slots = g_n_slots > 0 ? g_n_slots : 1;
    const int c = n < slots ? n : slots;
    return c >= 2 ? c : 0;
}

static int kv_pick_slot(const int *prompt, uint32_t n_prompt) {
    int best = -1;
    uint32_t best_len = 0;
    /* g_n_slots may still be 0 (auto not derived yet, e.g. the --tokenizer-only
     * path), in which case treat it as 1. */
    const int nslots = g_n_slots > 0 ? g_n_slots : 1;
    for (int s = 0; s < nslots; s++) {
        if (g_slots[s].in_flight) continue;
        if (!kv_slot_extends(s, prompt, n_prompt)) continue;
        if (best < 0 || g_slots[s].len > best_len) { best = s; best_len = g_slots[s].len; }
    }
    if (best >= 0) return best;
    int lru = -1;
    for (int s = 0; s < nslots; s++) {
        if (g_slots[s].in_flight) continue;
        if (lru < 0 || g_slots[s].used_at < g_slots[lru].used_at) lru = s;
    }
    return lru;   /* -1 = every slot is in flight */
}

/* ---- Parsing the messages array (multi-turn) ------------------------------
 * A hand-written scan, in the same "fixed-shape JSON extraction" style as the
 * rest of this file: find "messages":[ and cut out each top-level {...} object
 * by brace depth (string- and escape-aware), then use
 * idletoken_http_json_extract_str inside the object for "role" and "content"
 * (when content is an Anthropic array of text blocks, take the first "text" --
 * a v0.1 single-block limitation; multi-block support comes later). */
typedef int (*chat_msg_fn)(void *ud, const char *role, const char *content);

static int for_each_chat_message(const char *body, size_t len, chat_msg_fn fn, void *ud) {
    if (!body || len == 0) return 0;
    /* Locate the '[' following the "messages" key. */
    size_t i = 0, start = 0;
    int found = 0;
    for (i = 0; i + 10 <= len; i++) {
        if (body[i] == '"' && !memcmp(body + i + 1, "messages\"", 9)) {
            size_t p = i + 10;
            while (p < len && (body[p] == ' ' || body[p] == ':' || body[p] == '\t' ||
                               body[p] == '\n' || body[p] == '\r')) p++;
            if (p < len && body[p] == '[') { start = p + 1; found = 1; break; }
        }
    }
    if (!found) return 0;

    int count = 0;
    size_t p = start;
    while (p < len) {
        /* Skip to the next object, or the end of the array. */
        while (p < len && body[p] != '{' && body[p] != ']') p++;
        if (p >= len || body[p] == ']') break;
        /* Cut the object by brace depth (string- and escape-aware). */
        size_t obj0 = p;
        int depth = 0, in_str = 0, esc = 0;
        while (p < len) {
            char c = body[p];
            if (esc)            { esc = 0; }
            else if (c == '\\') { esc = 1; }
            else if (in_str)    { if (c == '"') in_str = 0; }
            else if (c == '"')  { in_str = 1; }
            else if (c == '{')  { depth++; }
            else if (c == '}')  { if (--depth == 0) { p++; break; } }
            p++;
        }
        if (depth != 0) return -1;  /* truncated or malformed */
        size_t obj_len = p - obj0;

        char role[32] = "";
        char *content = malloc(obj_len + 1);
        if (!content) return -1;
        content[0] = '\0';
        idletoken_http_json_extract_str(body + obj0, obj_len, "role", role, sizeof(role));
        int have = idletoken_http_json_extract_str(body + obj0, obj_len, "content",
                                                   content, obj_len + 1) == 0;
        if (!have) {
            /* Anthropic content block array: {"content":[{"type":"text","text":"..."}]} */
            have = idletoken_http_json_extract_str(body + obj0, obj_len, "text",
                                                   content, obj_len + 1) == 0;
        }
        /* Keyed on "was there a content field", not on "is it non-empty". An
         * assistant turn whose text is "" is a real turn -- a generation the
         * user stopped before its first token, which stays in the stored
         * transcript. Dropping it silently deleted one side of the exchange and
         * handed the model two consecutive user messages, so from that turn on
         * the conversation it saw was not the conversation on screen. */
        if (role[0] && have) {
            if (fn(ud, role, content) != 0) { free(content); return -1; }
            count++;
        }
        free(content);
    }
    return count;
}

/* Multi-turn template callback for handle_http_request: feed each message into
 * the ds4 chat template, and keep a summary of the first message's content for
 * the log along the way. */
typedef struct {
    ds4_engine *e;
    ds4_tokens *t;
    char       *first;
    size_t      fcap;
} coord_chat_ud;

static int coord_chat_append_cb(void *u, const char *role, const char *content) {
    coord_chat_ud *ud = (coord_chat_ud *)u;
    ds4_chat_append_message(ud->e, ud->t, role, content);
    if (ud->first && !ud->first[0]) snprintf(ud->first, ud->fcap, "%s", content);
    return 0;
}

/* ds4x chat collector: gather (role, content) copies for ds4x_tok_chat_apply,
 * which renders the ChatML prompt itself (the ds4 chat template lives inside
 * ds4_engine; ds4x has no engine, only a GGUF tokenizer). Bounded at 128 msgs. */
#define COORD_XCHAT_MAX 128
typedef struct {
    char  *roles[COORD_XCHAT_MAX];
    char  *contents[COORD_XCHAT_MAX];
    int    n;
    char  *first; size_t fcap;
} coord_xchat_ud;

static int coord_xchat_cb(void *u, const char *role, const char *content) {
    coord_xchat_ud *c = (coord_xchat_ud *)u;
    if (c->n >= COORD_XCHAT_MAX) return 0;
    c->roles[c->n]    = strdup(role ? role : "user");
    c->contents[c->n] = strdup(content ? content : "");
    if (!c->roles[c->n] || !c->contents[c->n]) { free(c->roles[c->n]); free(c->contents[c->n]); return 0; }
    c->n++;
    if (c->first && !c->first[0]) snprintf(c->first, c->fcap, "%s", content ? content : "");
    return 0;
}
static void coord_xchat_free(coord_xchat_ud *c) {
    for (int i = 0; i < c->n; i++) { free(c->roles[i]); free(c->contents[i]); }
    c->n = 0;
}

/* Render a chat request body into prompt token ids, applying the chat template
 * — the full multi-turn messages array when present (the precondition for KV
 * prefix reuse: each turn of a continuing conversation must render the same
 * prefix). With no messages array we fall back to the old single-content path,
 * for compatibility with older clients and scripts.
 *
 * Extracted from the chat handler so that `POST /v1/messages/count_tokens` can
 * answer with the count of the prompt a REAL request would prefill. Counting
 * the raw message text instead would be a second implementation of the same
 * thing, off by the chat template's framing, and its whole purpose is context
 * budgeting — a count that does not match what actually gets prefilled is worse
 * than no count at all.
 *
 * Returns 0 on success (caller owns `*prompt` and must ds4_tokens_free it),
 * -1 when the body carried no usable message — the caller answers 400, because
 * this helper has no socket and must not decide how a request fails. */
static int coord_encode_request_prompt(ds4_engine *coord_engine,
                                       ds4x_tokenizer *coord_xtok,
                                       const uint8_t *body, size_t body_len,
                                       int is_anthropic, ds4_tokens *prompt,
                                       char *first_text, size_t first_cap,
                                       int *out_n_msgs) {
    int n_msgs = 0;
  if (coord_xtok) {
    /* ds4x: collect messages, render the ChatML prompt via the tokenizer, and
     * push the ids into `prompt` (the rest of the handler is token-id agnostic
     * — KV reuse, prefill/decode, sampling all work unchanged). */
    coord_xchat_ud xc = {0};
    xc.first = first_text; xc.fcap = first_cap;
    if (body && body_len > 0) {
        if (is_anthropic) {
            char *sys = malloc(body_len + 1);
            if (sys) {
                sys[0] = '\0';
                idletoken_http_json_extract_str((const char *)body, body_len,
                                             "system", sys, body_len + 1);
                if (sys[0] && xc.n < COORD_XCHAT_MAX) {
                    xc.roles[xc.n] = strdup("system");
                    xc.contents[xc.n] = strdup(sys);
                    if (xc.roles[xc.n] && xc.contents[xc.n]) xc.n++;
                }
                free(sys);
            }
        }
        for_each_chat_message((const char *)body, body_len, coord_xchat_cb, &xc);
    }
    n_msgs = xc.n;
    if (xc.n == 0) {
        /* single-content fallback (old clients) */
        char user_text[2048] = "";
        if (body && body_len > 0)
            idletoken_http_json_extract_str((const char *)body, body_len,
                                         "content", user_text, sizeof(user_text));
        if (!user_text[0]) { coord_xchat_free(&xc); return -1; }
        snprintf(first_text, first_cap, "%s", user_text);
        xc.roles[0] = strdup("user"); xc.contents[0] = strdup(user_text);
        xc.n = (xc.roles[0] && xc.contents[0]) ? 1 : 0;
    }
    const uint32_t idcap = 16384;
    int32_t *ids = (int32_t *)malloc((size_t)idcap * sizeof(int32_t));
    int64_t nid = (ids && xc.n > 0)
        ? ds4x_tok_chat_apply(coord_xtok, (const char *const *)xc.roles,
                              (const char *const *)xc.contents, (uint32_t)xc.n,
                              1, ids, idcap)
        : -1;
    for (int64_t i = 0; i < nid && i < (int64_t)idcap; i++)
        ds4_tokens_push(prompt, (int)ids[i]);
    free(ids);
    coord_xchat_free(&xc);
  } else {
    if (body && body_len > 0) {
        ds4_chat_begin(coord_engine, prompt);
        if (is_anthropic) {
            /* Anthropic's system prompt is a top-level field, not part of messages. */
            char *sys = malloc(body_len + 1);
            if (sys) {
                sys[0] = '\0';
                idletoken_http_json_extract_str((const char *)body, body_len,
                                             "system", sys, body_len + 1);
                if (sys[0]) ds4_chat_append_message(coord_engine, prompt, "system", sys);
                free(sys);
            }
        }
        coord_chat_ud ud = { coord_engine, prompt, first_text, first_cap };
        n_msgs = for_each_chat_message((const char *)body, body_len,
                                       coord_chat_append_cb, &ud);
        if (n_msgs > 0) {
            ds4_chat_append_assistant_prefix(coord_engine, prompt, DS4_THINK_NONE);
        }
    }
    if (n_msgs <= 0) {
        /* The old path: a single "content" field (the first occurrence), as in
         * v0.1. */
        ds4_tokens_free(prompt);
        memset(prompt, 0, sizeof(*prompt));
        char user_text[2048] = "";
        if (body && body_len > 0) {
            idletoken_http_json_extract_str((const char *)body, body_len,
                                         "content", user_text, sizeof(user_text));
        }
        if (!user_text[0]) return -1;
        snprintf(first_text, first_cap, "%s", user_text);
        ds4_encode_chat_prompt(coord_engine, NULL, user_text, DS4_THINK_NONE, prompt);
    }
  }
    if (out_n_msgs) *out_n_msgs = n_msgs;
    return 0;
}

/* Backend-branched EOS id: ds4x tokenizer or ds4 engine. */
static int coord_tok_eos(ds4_engine *e, ds4x_tokenizer *xt) {
    return xt ? (int)ds4x_tok_eos(xt) : ds4_token_eos(e);
}
/* Backend-branched single-token detokenize into the caller's buf (always
 * NUL-terminated); returns the byte length written.
 * BOTH backends return heap memory (ds4x_tok_decode and ds4_token_text each
 * malloc), so this copies into `buf` and frees the source here — the caller
 * owns only its own buffer and must NOT free the result. */
static size_t coord_tok_text(ds4_engine *e, ds4x_tokenizer *xt, int tok,
                             char *buf, size_t cap) {
    if (cap == 0) return 0;
    char  *src = NULL;
    size_t n   = 0;
    if (xt) {
        int32_t id = tok;
        src = ds4x_tok_decode(xt, &id, 1, 0);
        if (src) n = strlen(src);
    } else {
        src = ds4_token_text(e, tok, &n);
    }
    if (!src) { buf[0] = '\0'; return 0; }
    if (n >= cap) n = cap - 1;
    memcpy(buf, src, n);
    buf[n] = '\0';
    free(src);
    return n;
}

/* Did this request come from the platform, or from a client on this LAN?
 *
 * Both arrive on this same endpoint: the platform agent opens the sealed
 * envelope and forwards the plaintext here over loopback (platform_agent.c),
 * which until the agent started marking it was indistinguishable from a request
 * a user sent directly.
 *
 * Overflow routing needs the distinction (docs/overflow-routing-design.md §2): a
 * job the platform dispatched is finished here or refused, and is never
 * forwarded back out. Only requests that started locally may ever be forwarded.
 *
 * A request with no marker counts as local, because a local client -- curl,
 * Claude Code, anything -- has no reason to send one. That puts the entire
 * weight of the rule on the agent actually setting the header, which is why the
 * gate asserts against the real agent rather than against this function alone.
 * Nothing reads this yet; O0 records the fact and changes no behaviour. */
static int request_from_platform(const idletoken_http_req *req) {
    char origin[32] = "";
    if (idletoken_http_header_get(req, IDLETOKEN_HDR_ORIGIN, origin, sizeof(origin)) != 0)
        return 0;
    return strcmp(origin, IDLETOKEN_ORIGIN_PLATFORM) == 0;
}

/* Non-zero once this coordinator is also a provider, i.e. once "no marker"
 * stops having exactly one possible meaning. Set by --shared, and also the
 * first time an agent successfully spends a capability here: a machine serving
 * platform work is a provider whether or not the flag was typed. */
static int g_is_provider = 0;

/* May a prompt EXCERPT be written to the log? (threat register PRIV-09/HOST-05.)
 *
 * It lives here, next to g_is_provider, because it is the SAME rule as the one
 * below it: whether this machine serves other people decides both what "no
 * marker" means and whether a prompt may be quoted at all.
 *
 * `IDLETOKEN_LOG_PROMPTS` quotes the first 40 characters of a request. The old
 * test was "the operator asked for it AND this request is not platform work",
 * and the second half was a header the SENDER chose to send (PROV-28) — an
 * agent that stripped it got the coordinator to print a buyer's prompt into its
 * owner's log. Two changes, and the call sites need both:
 *
 *   - a machine that shares gets no excerpts at all, whatever the environment
 *     says, and it announces the refusal at STARTUP rather than leaving its
 *     operator to notice that lines are missing;
 *   - the call sites additionally require a POSITIVELY attributed local origin,
 *     so an unattributed request is never quoted even on a machine that only
 *     borrows.
 *
 * Counts are unaffected: a token count is not content, and it is what operating
 * the thing needs.
 *
 * Resolved once. main() calls this after argv is parsed so the announcement
 * happens at startup; the memo makes the later call sites free. */
static int g_prompt_excerpt_log_resolved = 0;
static int g_prompt_excerpt_log = 0;

static int prompt_excerpt_log_on(void) {
    if (!g_prompt_excerpt_log_resolved) {
        const char *env = getenv("IDLETOKEN_LOG_PROMPTS");
        g_prompt_excerpt_log_resolved = 1;
        g_prompt_excerpt_log = (env && env[0]) ? 1 : 0;
        if (g_prompt_excerpt_log && (g_shared_mode || g_is_provider)) {
            g_prompt_excerpt_log = 0;
            fprintf(stderr, "coord: IDLETOKEN_LOG_PROMPTS is set and is being "
                            "IGNORED: this machine serves other people's work, "
                            "and a request carrying no origin marker cannot be "
                            "shown to be yours (PRIV-09/PROV-28)\n");
        }
    }
    return g_prompt_excerpt_log;
}

/* Where did this request REALLY come from?
 *
 * The four-state answer that replaced a boolean on 2026-08-30 (threat register
 * PROV-28). The order below is the order of trust, and it is the whole design:
 *
 *   1. a capability this coordinator minted and has not yet spent -> PROVEN.
 *      The only answer that cannot be produced by editing the sender.
 *   2. a capability that was presented and did NOT verify -> nothing. The
 *      caller gets a 403 and the request dies; `*out_refuse` says which check
 *      failed. This is the load-bearing half: if a bad capability quietly
 *      demoted to "local", corrupting one byte of a ticket would be an easier
 *      way to strip it than deleting the header, and the whole mechanism would
 *      be theatre.
 *   3. the legacy X-IdleToken-Origin header -> CLAIMED. Believed, because it is
 *      only ever believed in the direction that REFUSES to forward, and because
 *      every agent older than this change sends nothing else.
 *   4. the local-origin marker -> LOCAL, positively attributed.
 *   5. nothing at all -> LOCAL on a machine that only borrows, UNATTRIBUTED on
 *      one that also lends. Same bytes on the wire, different meaning, and the
 *      difference is decided by a fact about THIS machine rather than by
 *      anything the sender said.
 *
 * Consuming happens here, once, on the parsed request — not in the routes —
 * because a capability checked in one place and spent in another is a
 * capability that eventually gets checked twice and spent none. */
static idletoken_origin request_origin(const idletoken_http_req *req,
                                       idletoken_adm_rc *out_refuse) {
    char cap[IDLETOKEN_ADM_TICKET_CAP] = "";
    char marker[IDLETOKEN_ADM_KEYHEX_CAP] = "";
    if (out_refuse) *out_refuse = IDLETOKEN_ADM_OK;

    if (idletoken_http_header_get(req, IDLETOKEN_HDR_ADMISSION, cap, sizeof cap) == 0 &&
        cap[0]) {
        uint8_t bh[32];
        char job[IDLETOKEN_ADM_JOB_CAP] = "";
        idletoken_adm_rc rc;
        idletoken_admission_body_hash(req->body, req->body ? req->body_len : 0, bh);
        rc = idletoken_admission_consume(cap, bh, (long long)time(NULL), job, sizeof job);
        if (rc == IDLETOKEN_ADM_OK) {
            g_is_provider = 1;
            fprintf(stderr, "coord: origin: platform job %s admitted (capability spent)\n", job);
            return IDLETOKEN_ORIGIN_PLATFORM_PROVEN;
        }
        fprintf(stderr, "coord: origin: REFUSING a request whose admission "
                        "capability %s\n", idletoken_admission_rc_str(rc));
        if (out_refuse) *out_refuse = rc;
        return IDLETOKEN_ORIGIN_UNATTRIBUTED;   /* the caller turns this into a 403 */
    }

    if (request_from_platform(req)) {
        g_is_provider = 1;
        return IDLETOKEN_ORIGIN_PLATFORM_CLAIMED;
    }

    if (idletoken_http_header_get(req, IDLETOKEN_HDR_LOCAL_ORIGIN, marker, sizeof marker) == 0 &&
        marker[0] && idletoken_admission_local_ok(marker))
        return IDLETOKEN_ORIGIN_LOCAL;

    return (g_shared_mode || g_is_provider) ? IDLETOKEN_ORIGIN_UNATTRIBUTED
                                            : IDLETOKEN_ORIGIN_LOCAL;
}

/* How many times this request has already been handed on. Absent, negative or
 * unparsable all read as 0 — a missing counter must not be able to BLOCK a
 * first hop, only a header that says a hop already happened may. */
static int request_hops(const idletoken_http_req *req) {
    char hv[16] = "";
    long v;
    char *end = NULL;
    if (idletoken_http_header_get(req, IDLETOKEN_HDR_HOPS, hv, sizeof hv) != 0 || !hv[0])
        return 0;
    v = strtol(hv, &end, 10);
    if (!end || *end != '\0' || v < 0) return 0;
    if (v > IDLETOKEN_OVF_MAX_HOPS) v = IDLETOKEN_OVF_MAX_HOPS;
    return (int)v;
}

/* Reject these before request_origin() can consume a capability or mark
 * a local-only coordinator as a provider. */
static int strata_reject_remote(const idletoken_http_req *req) {
    char present[2];
    return strata_local_only() &&
        (!strcmp(req->path, IDLETOKEN_PATH_ADMIT) ||
         request_from_platform(req) || request_hops(req) > 0 ||
         idletoken_http_header_get(req, IDLETOKEN_HDR_ADMISSION, present, sizeof present) == 0);
}

/* Is a platform-origin answer, in either of its two spellings? Overflow asks
 * the enum; the engine-integrity refusal and the prompt log ask this. */
static int origin_is_platform(idletoken_origin o) {
    return o == IDLETOKEN_ORIGIN_PLATFORM_PROVEN ||
           o == IDLETOKEN_ORIGIN_PLATFORM_CLAIMED;
}

/* Defined further down with the engine startup it belongs to; --selftest
 * exercises it here, which is the only place it can be judged on a machine the
 * scheduler refuses to run an engine on. */
static void engine_integrity_check(const char *bin);
static int cluster_moe_args_selftest(void);

/* The active engine cannot yet honor the planner's coordinator-local Engram
 * placement. Keep one refusal oracle shared by both launch paths so a future
 * promotion has exactly one fail-closed boundary to replace with a verified
 * managed-engine capability check. */
static int coord_unmanaged_engram_refusal(const idletoken_llama_plan *plan) {
    if (!plan || plan->engram_table_bytes == 0) return 0;
    fprintf(stderr, "idletoken-coord: refuse: this model has %.2f GiB of "
                    "sparse Engram lookup tables, but the pinned engine "
                    "does not yet expose the verified coordinator-local "
                    "GPU/RAM placement contract. Starting anyway could "
                    "send prompt-derived lookup state to an RPC worker or "
                    "exceed the admitted memory plan.\n",
            (double)plan->engram_table_bytes / 1073741824.0);
    return 3;
}

/* --selftest: unit tests for the two blocks of pure logic above (no GGUF or
 * engine dependency), runnable on a Mac as well as on real hardware. */
static int msg_collect_cb(void *ud, const char *role, const char *content) {
    char *buf = (char *)ud;
    size_t off = strlen(buf);
    snprintf(buf + off, 512 - off, "[%s:%s]", role, content);
    return 0;
}

/* Forward declaration: the coordinator's selftest sits above the API
 * server whose guards it exercises. */
static int api_origin_ok(const idletoken_http_req *req);
static size_t esc_chunk_len(const char *esc, size_t len, size_t max);

#ifdef _WIN32
/* Real Windows-path probe used by the release gate. The caller supplies a
 * directory whose NAME contains non-ASCII characters through the environment,
 * which exercises all three vulnerable boundaries at once: getenv(), narrow
 * CRT filesystem calls, and Winsock AF_UNIX's char sun_path. A unit test that
 * only manipulates an in-memory UTF-8 string would miss the original failure. */
static int windows_utf8_path_selftest(void) {
    const char *dir = getenv("IDLETOKEN_UTF8_TEST_DIR");
    if (!dir || !dir[0]) return 0; /* opt-in: ordinary --selftest stays portable */

    char first[512], second[512], sock[512], size_why[256];
    /* Chinese leaf names matter as well as a Chinese profile directory: the
     * former covers model/cache names selected by the user, while the latter
     * is where the original coord-api.sock failure occurred. These UTF-8 byte
     * strings are test data, intentionally not translated. */
    if (snprintf(first, sizeof first, "%s\\\xe6\xa8\xa1\xe5\x9e\x8b-\xe7\xbc\x93\xe5\xad\x98.gguf", dir) >= (int)sizeof first ||
        snprintf(second, sizeof second, "%s\\\xe5\xb7\xb2\xe9\xaa\x8c\xe8\xaf\x81-\xe6\xa8\xa1\xe5\x9e\x8b.gguf", dir) >= (int)sizeof second ||
        snprintf(sock, sizeof sock, "%s\\coord-api.sock", dir) >= (int)sizeof sock) {
        fprintf(stderr, "selftest FAIL Windows UTF-8 path: test path is too long\n");
        return 1;
    }

    FILE *f = fopen(first, "wb");
    int file_ok = f != NULL;
    if (f) {
        file_ok = fwrite("utf8", 1, 4, f) == 4;
        if (fclose(f) != 0) file_ok = 0;
    }
    if (!file_ok) {
        fprintf(stderr, "selftest FAIL Windows UTF-8 path: cannot create %s: %s\n",
                first, strerror(errno));
        return 1;
    }
    struct stat st;
    size_why[0] = '\0';
    const uint64_t gguf_bytes =
        idletoken_gguf_bytes_on_disk(first, size_why, sizeof size_why);
    if (stat(first, &st) != 0 || st.st_size != 4 || gguf_bytes != 4 ||
        rename(first, second) != 0) {
        fprintf(stderr, "selftest FAIL Windows UTF-8 path: model stat/size/rename "
                "under %s (%s): %s\n",
                dir, size_why, strerror(errno));
        unlink(first);
        return 1;
    }

    int listener = idletoken_listen_unix(sock);
    if (listener < 0) {
        fprintf(stderr, "selftest FAIL Windows UTF-8 path: cannot listen on %s: %s\n",
                sock, strerror(errno));
        unlink(second);
        return 1;
    }
    int client = idletoken_connect_unix(sock);
    int peer = client >= 0 ? idletoken_accept_tcp(listener) : -1;
    if (client < 0 || peer < 0) {
        fprintf(stderr, "selftest FAIL Windows UTF-8 path: AF_UNIX connect/accept on %s: %s\n",
                sock, strerror(errno));
        if (client >= 0) idletoken_close_fd(client);
        idletoken_close_fd(listener);
        unlink(sock);
        unlink(second);
        return 1;
    }
    idletoken_close_fd(peer);
    idletoken_close_fd(client);
    idletoken_close_fd(listener);
    const int cleanup_ok = unlink(sock) == 0 && unlink(second) == 0;
    if (!cleanup_ok) {
        fprintf(stderr, "selftest FAIL Windows UTF-8 path: cleanup under %s: %s\n",
                dir, strerror(errno));
        return 1;
    }
    fprintf(stderr, "selftest PASS Windows UTF-8 file + AF_UNIX path: %s\n", dir);
    return 0;
}
#endif

/* A valid metadata-only GGUF keeps size-source tests independent from the MTP
 * detector's required malformed-file refusal. No real weights are allocated. */
static size_t coord_selftest_gguf_header(FILE *f) {
    unsigned char bytes[128];
    idletoken_buf b;
    idletoken_buf_init(&b, bytes, sizeof bytes);
    idletoken_buf_put_bytes(&b, "GGUF", 4);
    idletoken_buf_put_u32(&b, 3);
    idletoken_buf_put_u64(&b, 0);
    idletoken_buf_put_u64(&b, 1);
    idletoken_buf_put_u64(&b, strlen("general.architecture"));
    idletoken_buf_put_bytes(&b, "general.architecture", strlen("general.architecture"));
    idletoken_buf_put_u32(&b, 8);
    idletoken_buf_put_u64(&b, strlen("qwen35"));
    idletoken_buf_put_bytes(&b, "qwen35", strlen("qwen35"));
    return b.err ? 0 : fwrite(bytes, 1, b.pos, f);
}

static int coord_selftest(void) {
    int fails = 0;
#define ST(cond, name) do { \
        if (cond) fprintf(stderr, "selftest PASS %s\n", name); \
        else      { fprintf(stderr, "selftest FAIL %s\n", name); fails++; } \
    } while (0)

    {
        idletoken_llama_plan no_engram;
        idletoken_llama_plan has_engram;
        memset(&no_engram, 0, sizeof no_engram);
        memset(&has_engram, 0, sizeof has_engram);
        has_engram.engram_table_bytes = 1;
        ST(coord_unmanaged_engram_refusal(&no_engram) == 0 &&
           coord_unmanaged_engram_refusal(&has_engram) == 3,
           "unmanaged Engram launch refuses while ordinary plans continue");
    }

    {
        char spec[32], error[256];
        ST(idletoken_llama_spec_type(1, NULL, spec, error, sizeof error) == 0 &&
           !strcmp(spec, "ngram-mod,draft-mtp"), "MTP-capable default includes MTP");
        ST(idletoken_llama_spec_type(0, NULL, spec, error, sizeof error) == 0 &&
           !strcmp(spec, "ngram-mod"), "GGUF without MTP keeps ngram default");
        ST(idletoken_llama_spec_type(1, "none", spec, error, sizeof error) == 0 &&
           !spec[0], "explicit diagnostic speculation disable");
        ST(idletoken_llama_spec_type(1, "auto", spec, error, sizeof error) == 0 &&
           strstr(spec, "draft-mtp"), "auto reuses admitted capability");
        ST(idletoken_llama_spec_type(0, "draft-mtp", spec, error, sizeof error) < 0,
           "unbudgeted MTP override refuses");
        ST(idletoken_llama_spec_type(1, "draft-eagle3", spec, error, sizeof error) < 0,
           "unbudgeted external draft model refuses");
        ST(idletoken_llama_spec_type(1, "ngram-mod --device RPC0", spec, error,
                                     sizeof error) < 0,
           "speculation override rejects argument injection");
        ST(idletoken_llama_budget_flag("-np 2", 1, 0) != NULL &&
           idletoken_llama_budget_flag("--ctx_size=4096", 1, 0) != NULL &&
           idletoken_llama_budget_flag("--ubatch-size 4096", 1, 0) != NULL &&
           idletoken_llama_budget_flag("--spec-ngram-mod-n-max 512", 1, 0) != NULL,
           "MTP launch cannot override measured context, slots or workspace");
        ST(idletoken_llama_budget_flag("--threads 4", 1, 0) == NULL,
           "MTP budget guard still permits CPU thread tuning");
        ST(idletoken_llama_budget_flag("\"--spec-draft-n-max\" 32", 1, 0) != NULL &&
           idletoken_llama_budget_flag("--spec-\"draft\"-model evil.gguf", 1, 0) != NULL &&
           idletoken_llama_budget_flag("\"--spec_draft_n_max\"=32", 1, 0) != NULL &&
           idletoken_llama_budget_flag("\\\"--spec-draft-model\\\" evil.gguf", 1, 0) != NULL &&
           idletoken_llama_budget_flag("\"-np\" 32", 1, 0) != NULL,
           "Windows quoted and escaped flags cannot replace admitted MTP inputs");
        char padded_flag[256];
        memset(padded_flag, '"', 100);
        snprintf(padded_flag + 100, sizeof padded_flag - 100, "--spec-draft-n-max 32");
        ST(idletoken_llama_budget_flag(padded_flag, 1, 0) != NULL,
           "quote padding cannot exceed the protected flag scan buffer");
        ST(idletoken_llama_budget_flag("--threads \"4\" --log-file \"C:\\safe path\\log.txt\" --metrics", 1, 0) == NULL &&
           idletoken_llama_budget_flag("-t 4 --new-unmeasured-allocation 1", 1, 0) != NULL,
           "MTP diagnostics allow-list keeps benign quoted values and rejects unknown options");
        ST(idletoken_llama_budget_flag("-c 1048576", 0, 1) != NULL &&
           idletoken_llama_budget_flag("--ctx-size=1048576", 0, 1) != NULL &&
           idletoken_llama_budget_flag("\"--ctx_size\" 1048576", 0, 1) != NULL &&
           idletoken_llama_budget_flag("-ub 256", 0, 1) != NULL &&
           idletoken_llama_budget_flag("--ubatch-size=256", 0, 1) != NULL &&
           idletoken_llama_budget_flag("\"--ubatch_size\" 256", 0, 1) != NULL &&
           idletoken_llama_budget_flag("-np 2", 0, 1) != NULL &&
           idletoken_llama_budget_flag("--batch-size 1024", 0, 1) != NULL &&
           idletoken_llama_budget_flag("--cache-type-k q8_0", 0, 1) != NULL &&
           idletoken_llama_budget_flag("--flash-attn off", 0, 1) != NULL &&
           idletoken_llama_budget_flag("--no-kv-offload", 0, 1) != NULL &&
           idletoken_llama_budget_flag("--swa-full", 0, 1) != NULL &&
           idletoken_llama_budget_flag("--future-graph-allocation 1", 0, 1) != NULL,
           "candidate-mask workspace floor locks the measured graph profile without MTP");
        ST(idletoken_llama_budget_flag("-c 4096 -np 2 -b 1024 -ub 256 --cache-type-k q8_0 --flash-attn off", 0, 0) == NULL &&
           idletoken_llama_budget_flag("--future-graph-allocation 1", 0, 0) == NULL,
           "ordinary non-MTP models retain private graph tuning");
        ST(idletoken_llama_budget_flag("--threads 4 --metrics --log-file candidate.log", 0, 1) == NULL,
           "candidate-mask diagnostics retain the measured safe allow-list");
        ST(!idletoken_llama_env_keep("LLAMA_ARG_SPEC_DRAFT_CPU_MOE=1") &&
           !idletoken_llama_env_keep("llama_arg_spec_draft_model=evil.gguf") &&
           !idletoken_llama_env_keep("LLAMA_ARG_SPEC_TYPE=draft-simple") &&
           !idletoken_llama_env_keep("LLAMA_ARG_MODEL=evil.gguf") &&
           !idletoken_llama_env_keep("LLAMA_ARG_MMPROJ=evil.gguf") &&
           !idletoken_llama_env_keep("LLAMA_ARG_ALIAS=unadmitted") &&
           !idletoken_llama_env_keep("GGML_RPC_ALLOW_PLAINTEXT=1"),
           "managed child environment drops inherited model, draft and placement inputs");
        ST(idletoken_llama_env_keep("GGML_RPC_PSK=owned") &&
           idletoken_llama_env_keep("GGML_RPC_REQUIRE_MODEL_CACHE=1") &&
           idletoken_llama_env_keep("GGML_RPC_NODE_LOCAL_MOE=1") &&
           idletoken_llama_env_keep("GGML_MOE_POOL_EXPERTS=8") &&
           idletoken_llama_env_keep("MTMD_BACKEND_DEVICE=CUDA0") &&
           idletoken_llama_env_keep("PATH=/bin") &&
           idletoken_llama_env_keep("=C:=C:\\temp"),
           "managed environment preserves coordinator controls and OS variables");
    }

    /* IDLETOKEN_LLAMA_ARGS placement-flag guard (privacy invariant #10). Both
     * directions on purpose. The REFUSE half alone would also pass for a guard
     * that rejects everything, and that failure mode is not hypothetical here:
     * this variable is the documented escape hatch for ordinary engine tuning.
     * Draft parameters now belong to the admitted resource plan as well.
     *
     * The underscore case is the one that matters most. Upstream rewrites '_'
     * to '-' in every '--' argument, so `--tensor_split` reaches the engine as
     * `--tensor-split` and sets the coordinator's share to 0 — every layer,
     * layer 0 included, goes remote. The first version of this guard matched
     * literally and let it straight through (measured 2026-08-20). */
    {
        static const struct { const char *args; int refuse; const char *why; } pf[] = {
            { "--device RPC0",              1, "long form" },
            { "-dev RPC0",                  1, "short alias" },
            { "--rpc 1.2.3.4:50052",        1, "rpc peers" },
            { "--tensor-split 0,1",         1, "split" },
            { "-ts 0,1",                    1, "split short alias" },
            { "--device=RPC0",              1, "equals form" },
            { "--tensor_split 0,1",         1, "underscore normalisation" },
            { "-ngl auto",                  1, "GPU-layer override" },
            { "--n-gpu-layers 4",          1, "GPU-layer long form" },
            { "--fit on",                   1, "CPU-offload fitter" },
            { "--n-cpu-moe 8",             1, "MoE placement is scheduler-owned" },
            { "-cmoe",                      1, "all-expert placement alias" },
            { "-ot blk\\.0=CPU",           1, "tensor placement override" },
            { "-c 4096 --device RPC0 -np 2", 1, "mid-string" },
            { "--spec-type draft-mtp",      1, "MTP requires resource admission" },
            { "--spec_draft_n_max=64",      1, "draft rollback memory is planned" },
            { "-ctkd q4_0",                1, "draft workspace depends on KV type" },
            { "--spec-draft-model model.gguf", 1, "draft weights cannot bypass planner" },
            { "\"--device\" RPC0",         1, "Windows quoted placement" },
            { "\"--model\" evil.gguf",      1, "target asset is planner-owned" },
            { "-m evil.gguf",               1, "target short alias" },
            { "--mmproj evil.gguf",         1, "vision asset is planner-owned" },
            { "-mm evil.gguf",              1, "vision short alias" },
            { "--override-kv x=int:1",       1, "model geometry is measured" },
            { "--lora extra.gguf",          1, "extra model tensors are unbudgeted" },
            { "--devices-note x",           0, "contains --device but is not it" },
            { "--no-rpc-fallback x",        0, "contains --rpc but is not it" },
            { "-c 4096 -np 2",              0, "ordinary tuning" },
            { "",                           0, "empty" },
        };
        int bad = 0;
        for (size_t i = 0; i < sizeof(pf) / sizeof(*pf); i++) {
            const char *hit = idletoken_llama_placement_flag(pf[i].args);
            if (!!hit != !!pf[i].refuse) {
                fprintf(stderr, "selftest   placement '%s': expected %s, got %s"
                                " (%s)\n", pf[i].args,
                        pf[i].refuse ? "REFUSE" : "allow",
                        hit ? hit : "allow", pf[i].why);
                bad++;
            }
        }
        ST(bad == 0, "IDLETOKEN_LLAMA_ARGS placement guard (refuse + allow controls)");
    }

    /* Multi-turn parsing: role/content extraction, escapes, nested quotes,
     * Anthropic text blocks. */
    {
        char got[512] = "";
        const char *body =
            "{\"model\":\"m\",\"messages\":["
            "{\"role\":\"system\",\"content\":\"be {nice}\"},"
            "{\"role\":\"user\",\"content\":\"say \\\"hi\\\"\\nplease\"},"
            "{\"role\":\"assistant\",\"content\":[{\"type\":\"text\",\"text\":\"ok\"}]}"
            "],\"max_tokens\":8}";
        int n = for_each_chat_message(body, strlen(body), msg_collect_cb, got);
        ST(n == 3, "parse: 3 messages");
        ST(strstr(got, "[system:be {nice}]") != NULL, "parse: braces inside string");
        ST(strstr(got, "[user:say \"hi\"\nplease]") != NULL, "parse: escapes");
        ST(strstr(got, "[assistant:ok]") != NULL, "parse: anthropic text block");
    }
    /* What CONTINUING AN OLD CONVERSATION actually sends. A first turn is one
     * user message; every later turn also carries assistant messages holding a
     * real model's output — escapes, CRLF, reasoning tags, JSON-looking text.
     * That is the only structural difference between "new chat works" and "old
     * chat fails", so it is the shape worth pinning down. */
    {
        char got[512] = "";
        const char *body =
            "{\"messages\":["
            "{\"role\":\"user\",\"content\":\"什么是流水线并行？\"},"
            "{\"role\":\"assistant\",\"content\":\"<think>用户在问 PP。</think>按层切分。\"},"
            "{\"role\":\"user\",\"content\":\"那张量并行呢？\"}"
            "]}";
        int n = for_each_chat_message(body, strlen(body), msg_collect_cb, got);
        ST(n == 3, "resume: 3 messages incl. an assistant turn");
        ST(strstr(got, "[assistant:<think>用户在问 PP。</think>按层切分。]") != NULL,
           "resume: reasoning tags and CJK survive verbatim");
    }
    {   /* A reply that talks about JSON. The object cutter counts braces and the
         * key search takes the first hit, so a reply containing "role"/"content"
         * and braces must not be able to steer either. */
        char got[512] = "";
        const char *body =
            "{\"messages\":["
            "{\"role\":\"assistant\",\"content\":\"send {\\\"role\\\":\\\"user\\\"} in the body\"}"
            "]}";
        int n = for_each_chat_message(body, strlen(body), msg_collect_cb, got);
        ST(n == 1, "resume: a reply quoting JSON is still one message");
        ST(strstr(got, "[assistant:send {\"role\":\"user\"} in the body]") != NULL,
           "resume: quoted JSON in a reply does not steer role/content extraction");
    }
    {   /* CRLF and a unicode escape: both appear in real replies, and neither is
         * in the extractor's escape table. */
        char got[512] = "";
        const char *body =
            "{\"messages\":["
            "{\"role\":\"assistant\",\"content\":\"line one\\r\\nline two\\u00e9\"}"
            "]}";
        for_each_chat_message(body, strlen(body), msg_collect_cb, got);
        ST(strstr(got, "line one\r\nline two") != NULL,
           "resume: CRLF in a reply survives as CRLF");
        ST(strstr(got, "u00e9") == NULL,
           "resume: \\uXXXX is decoded, not spelled out into the prompt");
    }
    {   /* An assistant turn with empty text -- a generation that was stopped
         * before its first token, which stays in the stored transcript. */
        char got[512] = "";
        const char *body =
            "{\"messages\":["
            "{\"role\":\"user\",\"content\":\"a\"},"
            "{\"role\":\"assistant\",\"content\":\"\"},"
            "{\"role\":\"user\",\"content\":\"b\"}"
            "]}";
        int n = for_each_chat_message(body, strlen(body), msg_collect_cb, got);
        ST(n == 3, "resume: an empty assistant turn is not silently dropped");
    }

    {   /* Python's json.dumps escapes ALL non-ASCII by default, so this is what
         * an ordinary OpenAI-compatible client sends for Chinese. It reached the
         * model as the literal text "u4f60u597d" until 2026-08-12. */
        char got[512] = "";
        const char *body =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"\\u4f60\\u597d\"}]}";
        for_each_chat_message(body, strlen(body), msg_collect_cb, got);
        ST(strstr(got, "[user:你好]") != NULL, "parse: ensure_ascii CJK decodes to UTF-8");
    }
    {   /* Emoji: a surrogate PAIR, which is two \u escapes for one character. */
        char got[512] = "";
        const char *body =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"\\ud83d\\ude80 go\"}]}";
        for_each_chat_message(body, strlen(body), msg_collect_cb, got);
        ST(strstr(got, "[user:\xf0\x9f\x9a\x80 go]") != NULL,
           "parse: surrogate pair becomes one UTF-8 code point");
    }
    {   /* A lone high surrogate is not a character; it must not become invalid
         * UTF-8, because the tokenizer downstream has to be able to read it. */
        char got[512] = "";
        const char *body =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"\\ud83d ok\"}]}";
        for_each_chat_message(body, strlen(body), msg_collect_cb, got);
        ST(strstr(got, "\xef\xbf\xbd") != NULL, "parse: unpaired surrogate -> U+FFFD");
    }

    {   /* No messages array -> 0 (falls back to the old single-turn path). */
        const char *body = "{\"content\":\"hello\"}";
        char got[512] = "";
        ST(for_each_chat_message(body, strlen(body), msg_collect_cb, got) == 0,
           "parse: no messages array -> 0");
    }
    {   /* Truncated or malformed -> -1. */
        const char *body = "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"";
        char got[512] = "";
        ST(for_each_chat_message(body, strlen(body), msg_collect_cb, got) == -1,
           "parse: truncated -> error");
    }

    /* Prefix history: push/common/reset (single slot, i.e. v3 behaviour). */
    {
        kv_slots_reset_all();
        g_n_slots = 1;
        g_slots[0].base = 0; g_slots[0].valid = 1;
        for (uint32_t t = 100; t < 110; t++) kv_hist_push_slot(0, t);
        g_slots[0].pos = 10;                     /* base+len: only then is the cursor "unmoved by anything else" */
        int ext[14], div[14];
        for (int k = 0; k < 14; k++) { ext[k] = 100 + k; div[k] = 100 + k; }
        div[5] = 999;
        ST(kv_hist_common_slot(0, ext, 14) == 10, "hist: strict extension matches all 10");
        ST(kv_hist_common_slot(0, div, 14) == 5,  "hist: divergence stops at 5");
        ST(kv_hist_common_slot(0, ext, 4)  == 4,  "hist: shorter prompt caps at its len");
        ST(kv_slot_extends(0, ext, 14) == 1,      "hist: extends -> hit");
        ST(kv_slot_extends(0, div, 14) == 0,      "hist: divergence -> miss");
        ST(kv_slot_extends(0, ext, 10) == 0,      "hist: equal length is not an extension");
        g_slots[0].pos = 11;                      /* cursor moved by something else -> do not risk reuse */
        ST(kv_slot_extends(0, ext, 14) == 0,      "hist: moved cursor -> miss");
        g_slots[0].pos = 10;
        kv_slot_reset(0);
        ST(g_slots[0].len == 0 && !g_slots[0].valid, "hist: reset clears");
        ST(g_slots[0].pos == 10, "hist: reset keeps the KV cursor (it must not rewind)");
        g_slots[0].used_at = 7;
        kv_slot_reset(0);
        ST(g_slots[0].used_at == 7, "hist: reset keeps the LRU stamp (else one slot hogs everything)");
    }

    /* D2 automatic slot sizing (§4.5b). Driven by an **explicitly constructed
     * spec** rather than the global model: the first version wrote
     * `if (coord_model()->kv_bytes_per_token_layer > 0)`, and that field is 0 for
     * the default model (DSv4 uses the calibrated table), so the whole block was
     * **silently skipped** while the selftest still reported ALL PASS.
     * A conditional self-test is no self-test. */
    {
        const uint32_t ctx = 8192;
        idletoken_model_spec gqa;
        memset(&gqa, 0, sizeof(gqa));
        gqa.kv_kind = IDLETOKEN_KV_GQA;
        gqa.kv_bytes_per_token_layer = 4096;
        const uint64_t per_seq = (uint64_t)4096 * ctx * 10;   /* 10 layers */

        idletoken_worker_info tw[2];
        memset(tw, 0, sizeof(tw));
        for (int i = 0; i < 2; i++) { tw[i].layer_lo = 0; tw[i].layer_hi = 10; }
        /* A has room for 8, B for only 2 (we spend half the headroom, hence the
         * doubled free memory) -> take the min. */
        tw[0].vram_usable = per_seq * 16;
        tw[1].vram_usable = per_seq * 4;
        ST(coord_auto_seq_slots(&gqa, tw, 2, ctx) == 2, "auto-slots: min over workers, not sum");
        tw[1].vram_usable = per_seq * 1000;
        ST(coord_auto_seq_slots(&gqa, tw, 2, ctx) == 4, "auto-slots: capped at stages x 2");
        tw[0].vram_used_after = tw[0].vram_usable;
        tw[1].vram_used_after = tw[1].vram_usable;
        ST(coord_auto_seq_slots(&gqa, tw, 2, ctx) == 1, "auto-slots: never returns 0");
        /* Spending only half the headroom: room for exactly 2 yields 1. */
        memset(tw, 0, sizeof(tw));
        for (int i = 0; i < 2; i++) { tw[i].layer_lo = 0; tw[i].layer_hi = 10; }
        tw[0].vram_usable = per_seq * 2; tw[1].vram_usable = per_seq * 2;
        ST(coord_auto_seq_slots(&gqa, tw, 2, ctx) == 1, "auto-slots: only spends half the free memory");
        /* Unified memory reports its one GPU working-set budget as VRAM. */
        memset(tw, 0, sizeof(tw));
        tw[0].layer_lo = 0; tw[0].layer_hi = 10;
        tw[0].unified = 1; tw[0].vram_usable = per_seq * 8;
        ST(coord_auto_seq_slots(&gqa, tw, 1, ctx) == 2,
           "auto-slots: unified memory reads the reported GPU budget");

        /* DSv4's calibrated table has no separable marginal KV -> fall back to a
         * single slot, never guess. */
        idletoken_model_spec dsv4;
        memset(&dsv4, 0, sizeof(dsv4));
        dsv4.kv_kind = IDLETOKEN_KV_DSV4;
        memset(tw, 0, sizeof(tw));
        tw[0].layer_lo = 0; tw[0].layer_hi = 10; tw[0].vram_usable = per_seq * 1000;
        ST(coord_auto_seq_slots(&dsv4, tw, 1, ctx) == 1,
           "auto-slots: DSv4 calibrated table has no marginal KV -> stay at 1");
        ST(coord_kv_bytes_per_seq(&dsv4, ctx, 10) == 0, "auto-slots: DSv4 marginal KV is undefined");

        /* Hybrid attention architecture: only 1 layer in `interval` is full attention and grows with
         * ctx; the linear layers hold a fixed-size state. */
        idletoken_model_spec hyb;
        memset(&hyb, 0, sizeof(hyb));
        hyb.kv_kind = IDLETOKEN_KV_HYBRID;
        hyb.kv_bytes_per_token_layer = 4096;
        hyb.state_bytes_per_layer = 1000;
        hyb.full_attn_interval = 4;
        /* 8 layers -> 2 full-attention layers (rounded up) + 6 linear layers. */
        ST(coord_kv_bytes_per_seq(&hyb, ctx, 8) == (uint64_t)4096 * ctx * 2 + 1000ull * 6,
           "auto-slots: hybrid attention charges ctx only to the full-attention layers");
        ST(coord_kv_bytes_per_seq(&hyb, ctx, 8) < coord_kv_bytes_per_seq(&gqa, ctx, 8),
           "auto-slots: hybrid attention is cheaper than pure GQA at the same layer count");
    }

    /* v4 multi-sequence slot selection (E2): two interleaved sessions each keep
     * their own prefix. */
    {
        kv_slots_reset_all();
        g_n_slots = 4;
        /* Slot 0 = session A (100..109), slot 2 = session B (200..204). */
        g_slots[0].valid = 1; g_slots[0].base = 0;
        for (uint32_t t = 100; t < 110; t++) kv_hist_push_slot(0, t);
        g_slots[0].pos = 10; g_slots[0].used_at = 1;
        g_slots[2].valid = 1; g_slots[2].base = 0;
        for (uint32_t t = 200; t < 205; t++) kv_hist_push_slot(2, t);
        g_slots[2].pos = 5; g_slots[2].used_at = 2;

        int a_next[12], b_next[7], fresh[3] = { 900, 901, 902 };
        for (int k = 0; k < 12; k++) a_next[k] = 100 + k;
        for (int k = 0; k < 7;  k++) b_next[k] = 200 + k;
        ST(kv_pick_slot(a_next, 12) == 0, "slots: A's continuation picks A's slot");
        ST(kv_pick_slot(b_next, 7)  == 2, "slots: B's continuation picks B's slot");
        /* Interleaving must not clobber either: asking A, B, A in a row all hit. */
        ST(kv_pick_slot(a_next, 12) == 0 && kv_pick_slot(b_next, 7) == 2 &&
           kv_pick_slot(a_next, 12) == 0, "slots: interleaved A/B/A all hit");
        /* A brand-new session extends nothing, so the least recently used empty
         * slot is chosen (1 or 3, both with used_at=0). */
        int nsel = kv_pick_slot(fresh, 3);
        ST(nsel == 1 || nsel == 3, "slots: fresh prompt evicts an LRU slot");
        ST(kv_slot_extends(nsel, fresh, 3) == 0, "slots: LRU pick is a miss (full prefill)");
        /* When two slots can extend, take the longer history (it saves more). */
        kv_slots_reset_all();
        g_n_slots = 2;
        for (int sl = 0; sl < 2; sl++) {
            g_slots[sl].valid = 1; g_slots[sl].base = 0;
        }
        for (uint32_t t = 100; t < 103; t++) kv_hist_push_slot(0, t);   /* 3 tok */
        g_slots[0].pos = 3;
        for (uint32_t t = 100; t < 108; t++) kv_hist_push_slot(1, t);   /* 8 tok, same prefix */
        g_slots[1].pos = 8;
        ST(kv_pick_slot(a_next, 12) == 1, "slots: prefers the longer reusable history");

        /* Consecutive brand-new sessions must rotate across slots rather than
         * hammering the same one (which is what happened when reset cleared
         * used_at). This simulates the real write-back path: pick a slot, stamp
         * it, miss, kv_slot_reset, write the new history. */
        kv_slots_reset_all();
        g_n_slots = 3;
        int seen[3] = { 0, 0, 0 };
        for (int r = 0; r < 3; r++) {
            int fresh_prompt[4] = { 500 + r * 10, 501 + r * 10, 502 + r * 10, 503 + r * 10 };
            int sl = kv_pick_slot(fresh_prompt, 4);
            g_slots[sl].used_at = (uint64_t)(r + 1);
            kv_slot_reset(sl);                 /* miss: invalidate the old history */
            g_slots[sl].valid = 1; g_slots[sl].base = 0;
            for (int k = 0; k < 4; k++) kv_hist_push_slot(sl, (uint32_t)fresh_prompt[k]);
            g_slots[sl].pos = 4;
            if (sl >= 0 && sl < 3) seen[sl] = 1;
        }
        ST(seen[0] && seen[1] && seen[2], "slots: consecutive fresh sessions rotate across slots");

        /* --- E3.3: in-flight slots are mutually exclusive ------------------
         * If two interleaved requests select the same slot, each writes the KV
         * of the same worker sequence according to its own history, they clobber
         * each other, and the output is **silently** wrong. These three
         * assertions are a hard constraint, not an optimization. */
        kv_slots_reset_all();
        g_n_slots = 3;
        int p_a[4] = { 900, 901, 902, 903 };
        /* Build A's history in slot 0, then mark it in flight. */
        int sa = kv_pick_slot(p_a, 4);
        g_slots[sa].valid = 1; g_slots[sa].base = 0;
        for (int k = 0; k < 4; k++) kv_hist_push_slot(sa, (uint32_t)p_a[k]);
        g_slots[sa].pos = 4;
        g_slots[sa].used_at = 1;
        int busy_next[5] = { 900, 901, 902, 903, 904 };
        ST(kv_pick_slot(busy_next, 5) == sa, "slots: while idle, A's continuation hits A's slot (control)");
        g_slots[sa].in_flight = 1;
        ST(kv_pick_slot(busy_next, 5) != sa,
           "slots: while A's slot is in flight it must not be chosen, prefix hit or not");
        /* reset only invalidates the history; it must not clear the in-flight
         * flag either (same reasoning as pos/used_at). */
        kv_slot_reset(sa);
        ST(g_slots[sa].in_flight == 1, "slots: kv_slot_reset preserves in_flight");
        ST(g_slots[sa].pos == 4,       "slots: kv_slot_reset preserves pos");
        /* All in flight -> -1, on which the caller replies 429 instead of
         * grabbing a slot. */
        for (int s = 0; s < 3; s++) g_slots[s].in_flight = 1;
        ST(kv_pick_slot(busy_next, 5) == -1, "slots: every slot in flight -> -1 (caller replies 429)");
        for (int s = 0; s < 3; s++) g_slots[s].in_flight = 0;
        ST(kv_pick_slot(busy_next, 5) >= 0, "slots: selectable again once released");

        kv_slots_reset_all();
        g_n_slots = 1;
    }

    /* Request origin (docs/overflow-routing-design.md §3). Overflow routing
     * hangs entirely off this predicate, so it is tested directly rather than
     * only through the agent. */
    {
        idletoken_http_req r;
        memset(&r, 0, sizeof(r));

        snprintf(r.headers, sizeof(r.headers),
                 "Host: 127.0.0.1:8000\r\n" IDLETOKEN_HDR_ORIGIN ": " IDLETOKEN_ORIGIN_PLATFORM "\r\n");
        ST(request_from_platform(&r) == 1, "origin: the agent's marker is recognized");

        /* Header names are case-insensitive on the wire; a proxy may rewrite
         * them, and the answer must not change. */
        snprintf(r.headers, sizeof(r.headers), "x-idletoken-origin: platform\r\n");
        ST(request_from_platform(&r) == 1, "origin: marker matches case-insensitively");

        snprintf(r.headers, sizeof(r.headers), "Content-Type: application/json\r\n");
        ST(request_from_platform(&r) == 0, "origin: no marker means local");

        r.headers[0] = 0;
        ST(request_from_platform(&r) == 0, "origin: no headers at all means local");

        /* A value we did not write must never be read as the platform: an
         * unknown marker is not a licence to skip the rule. */
        snprintf(r.headers, sizeof(r.headers), IDLETOKEN_HDR_ORIGIN ": platform-ish\r\n");
        ST(request_from_platform(&r) == 0, "origin: an unknown value is not the platform");

        /* A LAN client can spoof the marker, and that is harmless by
         * construction: claiming to be the platform only forfeits its own
         * request's right to be forwarded. It can never gain one. */
        snprintf(r.headers, sizeof(r.headers), IDLETOKEN_HDR_ORIGIN ": local\r\n");
        ST(request_from_platform(&r) == 0, "origin: an explicit local marker stays local");
    }

    /* --- request_origin(): the four-state answer that replaced the boolean ---
     *
     * The boolean above is still the LEGACY input; what routing now reads is
     * this. The attack it exists to stop (threat register PROV-28) is a
     * platform agent that deletes its own marker so that its dispatched job is
     * read as local work and forwarded on. So the assertions come in pairs:
     * the honest shape must produce the honest answer, AND the stripped shape
     * must not produce "local" on a machine that serves the platform. A test
     * that only asserted the refusals would pass for a classifier that answered
     * UNATTRIBUTED to everything, which would switch the feature off entirely
     * for the user who paid for it.
     *
     * g_shared_mode / g_is_provider are saved and restored: these are process
     * globals and the blocks after this one must not inherit a provider. */
    {
        idletoken_http_req r;
        const int saved_shared = g_shared_mode, saved_prov = g_is_provider;
        char aerr[160], marker[IDLETOKEN_ADM_KEYHEX_CAP] = "";
        char ticket[IDLETOKEN_ADM_TICKET_CAP] = "";
        uint8_t bh[32];
        idletoken_adm_rc refuse = IDLETOKEN_ADM_OK;
        static const char BODY[] = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";

        idletoken_admission_init(NULL, NULL, aerr, sizeof aerr);
        idletoken_admission_local_marker(marker, sizeof marker);
        idletoken_admission_body_hash(BODY, sizeof(BODY) - 1, bh);

#define ORG_REQ(hdrs) do {                                                    \
            memset(&r, 0, sizeof(r));                                         \
            r.body = (uint8_t *)(char *)BODY;                                 \
            r.body_len = sizeof(BODY) - 1;                                    \
            snprintf(r.headers, sizeof(r.headers), "%s", (hdrs));             \
        } while (0)

        /* 1. A machine that only borrows. "No marker" has exactly one possible
         *    meaning here, and reading it as anything else would break plain
         *    curl and Claude Code for no security gain. */
        g_shared_mode = 0; g_is_provider = 0;
        ORG_REQ("Content-Type: application/json\r\n");
        ST(request_origin(&r, &refuse) == IDLETOKEN_ORIGIN_LOCAL &&
           refuse == IDLETOKEN_ADM_OK,
           "origin: on a machine that does not share, an unmarked request is local");

        /* 2. The same bytes on a machine that DOES share. This is the PROV-28
         *    shape — a stripped platform job is indistinguishable from a LAN
         *    client here — so it gets its own answer rather than "local". */
        g_shared_mode = 1;
        ORG_REQ("Content-Type: application/json\r\n");
        ST(request_origin(&r, &refuse) == IDLETOKEN_ORIGIN_UNATTRIBUTED,
           "origin: on a sharing machine, an unmarked request is UNATTRIBUTED, not local");

        /* 3. ...and the honest local client is still recognised there, by the
         *    marker the coordinator published. Without this the fix above would
         *    be indistinguishable from switching the feature off. */
        {
            char h[300];
            snprintf(h, sizeof h, IDLETOKEN_HDR_LOCAL_ORIGIN ": %s\r\n", marker);
            ORG_REQ(h);
            ST(request_origin(&r, &refuse) == IDLETOKEN_ORIGIN_LOCAL,
               "origin: the local-origin marker attributes a request even on a "
               "sharing machine");
        }
        /* A marker we did not mint is not a marker. */
        ORG_REQ(IDLETOKEN_HDR_LOCAL_ORIGIN ": deadbeef\r\n");
        ST(request_origin(&r, &refuse) == IDLETOKEN_ORIGIN_UNATTRIBUTED,
           "origin: a forged local-origin marker attributes nothing");

        /* 4. The legacy header is still believed — in the direction that
         *    refuses to forward, which is the only direction it is believed in. */
        ORG_REQ(IDLETOKEN_HDR_ORIGIN ": " IDLETOKEN_ORIGIN_PLATFORM "\r\n");
        ST(request_origin(&r, &refuse) == IDLETOKEN_ORIGIN_PLATFORM_CLAIMED,
           "origin: a legacy agent's header still reads as platform work");

        /* 5. A real capability: minted for THIS body, spent once, and the
         *    second attempt is a refusal rather than a demotion to "local". */
        g_shared_mode = 0; g_is_provider = 0;
        ST(idletoken_admission_mint("selftest-job", bh, (long long)time(NULL),
                                    ticket, sizeof ticket, aerr, sizeof aerr) == 0,
           "origin: the coordinator mints a capability for a job");
        {
            char h[512];
            snprintf(h, sizeof h, IDLETOKEN_HDR_ADMISSION ": %s\r\n", ticket);
            ORG_REQ(h);
            ST(request_origin(&r, &refuse) == IDLETOKEN_ORIGIN_PLATFORM_PROVEN &&
               refuse == IDLETOKEN_ADM_OK,
               "origin: a spent capability proves platform work");
            ST(g_is_provider == 1,
               "origin: spending a capability marks this machine a provider");
            idletoken_admission_request_end();

            /* Replay. The answer must be a REFUSAL carried out to the caller,
             * never UNATTRIBUTED-with-no-reason: a request whose capability
             * fails is a 403, because otherwise corrupting one byte of a ticket
             * would be an easier way to strip it than deleting the header. */
            ORG_REQ(h);
            ST(request_origin(&r, &refuse) == IDLETOKEN_ORIGIN_UNATTRIBUTED &&
               refuse == IDLETOKEN_ADM_REPLAYED,
               "origin: a replayed capability is refused as replayed");

            /* Same capability, different body. */
            ST(idletoken_admission_mint("selftest-job2", bh, (long long)time(NULL),
                                        ticket, sizeof ticket, aerr, sizeof aerr) == 0,
               "origin: a second capability mints");
            snprintf(h, sizeof h, IDLETOKEN_HDR_ADMISSION ": %s\r\n", ticket);
            ORG_REQ(h);
            r.body = (uint8_t *)(char *)"{\"messages\":[]}";
            r.body_len = 15;
            ST(request_origin(&r, &refuse) == IDLETOKEN_ORIGIN_UNATTRIBUTED &&
               refuse == IDLETOKEN_ADM_BODY_MISMATCH,
               "origin: a capability minted for another body is refused as such");

            /* ...and the SAME capability still admits its own body, so the
             * refusal above is the body check and not a dead verifier. */
            ORG_REQ(h);
            ST(request_origin(&r, &refuse) == IDLETOKEN_ORIGIN_PLATFORM_PROVEN,
               "origin: ...and it still admits the body it was minted for");
            idletoken_admission_request_end();
        }

        /* 6. Garbage in the capability header is a refusal, not a fallthrough. */
        ORG_REQ(IDLETOKEN_HDR_ADMISSION ": not-a-capability\r\n");
        ST(request_origin(&r, &refuse) == IDLETOKEN_ORIGIN_UNATTRIBUTED &&
           refuse == IDLETOKEN_ADM_MALFORMED,
           "origin: a malformed capability is refused, not demoted to local");

        /* 7. The hop counter. Absent/negative/garbage must read as 0 — a
         *    missing counter may not BLOCK a first hop — while a real count
         *    must survive, because that is the only thing that ends a chain
         *    RULE 1 cannot see from any single machine's side (CHAIN-05). */
        ORG_REQ("Content-Type: application/json\r\n");
        ST(request_hops(&r) == 0, "hops: no header means zero hops so far");
        ORG_REQ(IDLETOKEN_HDR_HOPS ": 1\r\n");
        ST(request_hops(&r) == 1, "hops: a declared hop is carried into the decision");
        ORG_REQ(IDLETOKEN_HDR_HOPS ": -3\r\n");
        ST(request_hops(&r) == 0, "hops: a negative count cannot buy a hop back");
        ORG_REQ(IDLETOKEN_HDR_HOPS ": banana\r\n");
        ST(request_hops(&r) == 0, "hops: an unparsable count reads as zero");
        ORG_REQ(IDLETOKEN_HDR_HOPS ": 999\r\n");
        ST(request_hops(&r) == IDLETOKEN_OVF_MAX_HOPS,
           "hops: an over-large count clamps to the budget rather than wrapping");

        const char *saved_profile = g_strata.qwen_model;
        g_strata.qwen_model = "qwen3.8-flash-next";
        ORG_REQ("Content-Type: application/json\r\n");
        ST(!strata_reject_remote(&r), "Flash-Next: unmarked loopback clients are permitted");
        snprintf(r.path, sizeof r.path, "%s", IDLETOKEN_PATH_ADMIT);
        ST(strata_reject_remote(&r), "Flash-Next: no ticket minting");
        ORG_REQ(IDLETOKEN_HDR_ADMISSION ": ticket\r\n");
        ST(strata_reject_remote(&r), "Flash-Next: no admission tickets");
        ORG_REQ(IDLETOKEN_HDR_HOPS ": 1\r\n");
        ST(strata_reject_remote(&r), "Flash-Next: no forwarded requests");
        ORG_REQ(IDLETOKEN_HDR_ORIGIN ": platform\r\n");
        ST(strata_reject_remote(&r), "Flash-Next: no legacy platform requests");
        g_strata.qwen_model = "qwen4-35b-a3b";
        ST(!strata_reject_remote(&r), "Qwen4: preserve platform admission checks");
        g_strata.qwen_model = saved_profile;
#undef ORG_REQ
        g_shared_mode = saved_shared;
        g_is_provider = saved_prov;
    }

    /* --- Engine binary integrity (P0-3) ---------------------------------
     * The verdict is judged against a PUBLISHED digest — the FIPS 180-4 test
     * vector for "abc" — not against what our own hasher just produced. A
     * check fed by the thing it is checking agrees with itself no matter how
     * wrong both are; this repo has already lost four gates that way
     * (docs/: an oracle that shares the assumption under test is not an oracle). */
    {
        const char *ABC_SHA256 =
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        char bin[256], base[300];
        snprintf(bin, sizeof(bin), "/tmp/idletoken-selftest-engine-%d", (int)getpid());
        snprintf(base, sizeof(base), "%s.sha256", bin);
        FILE *f = fopen(bin, "wb");
        if (!f) { fprintf(stderr, "selftest SKIP engine integrity (no /tmp)\n"); }
        else {
            fwrite("abc", 1, 3, f);
            fclose(f);

            /* No baseline recorded yet: "cannot show it is the shipped one" is
             * the same answer as "it is not". */
            remove(base);
            engine_integrity_check(bin);
            ST(g_engine_unverified[0] != '\0',
               "engine integrity: a missing digest file is not a pass");

            /* Local layer view detection (coord_gguf_is_local_view), on the
             * same scratch file: the marker weights.c writes beside a view
             * must be recognised, and NOTHING ELSE may be -- a foreign
             * `.done` or no marker at all is a model file. */
            {
                char vmark[700];
                unsigned cov = 0;
                snprintf(vmark, sizeof(vmark), "%s.done", bin);
                remove(vmark);
                ST(coord_gguf_is_local_view(bin, &cov) == 0,
                   "local view: no marker beside the file means a model file");
                FILE *vf = fopen(vmark, "w");
                if (vf) { fprintf(vf, "IDLETOKEN_LOCAL_VIEW_V1 %016llx %u %llu\n",
                                  0xac76b921002fa453ULL, 23u, 532517120ULL); fclose(vf); }
                ST(coord_gguf_is_local_view(bin, &cov) == 1 && cov == 23,
                   "local view: the weights.c marker is recognised, with its layer coverage");
                vf = fopen(vmark, "w");
                if (vf) { fprintf(vf, "downloaded 2026-09-22 sha256=abc\n"); fclose(vf); }
                ST(coord_gguf_is_local_view(bin, &cov) == 0,
                   "local view: a foreign .done file is not a view marker");
                remove(vmark);
            }

            f = fopen(base, "w");
            fprintf(f, "%s  engine\n", ABC_SHA256);
            fclose(f);
            engine_integrity_check(bin);
            ST(g_engine_unverified[0] == '\0',
               "engine integrity: the published digest for these bytes verifies");

            /* Upper case is the same digest. */
            f = fopen(base, "w");
            fprintf(f, "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD\n");
            fclose(f);
            engine_integrity_check(bin);
            ST(g_engine_unverified[0] == '\0',
               "engine integrity: upper-case hex is the same digest");

            /* The control: change ONE byte of the binary and the same baseline
             * must now fail. Without this, "it verified" could just mean the
             * comparison never runs. */
            f = fopen(bin, "wb");
            fwrite("abd", 1, 3, f);
            fclose(f);
            engine_integrity_check(bin);
            ST(g_engine_unverified[0] != '\0',
               "engine integrity: one changed byte fails the same digest");

            f = fopen(base, "w");
            fprintf(f, "not-a-digest\n");
            fclose(f);
            engine_integrity_check(bin);
            ST(g_engine_unverified[0] != '\0',
               "engine integrity: an unparseable digest file is not a pass");

            remove(bin);
            remove(base);
            g_engine_unverified[0] = '\0';
        }
    }

    /* --- Engine "could not fit" detector (2026-08-18) --------------------
     * The line under test is COPIED FROM A REAL ENGINE LOG —
     * ~/.idletoken/idletoken-server-<port>.log from the night a test machine
     * froze —
     * and its wording is the pinned engine's own (vendor/llama.cpp
     * common/fit.cpp). The negative cases are the point of the block: this
     * detector's failure mode is matching too eagerly and refusing a start
     * that was fine, so ordinary "fit" chatter must stay quiet. */
    {
        ST(idletoken_llama_log_fit_failed(
               "W common_fit_params: failed to fit params to free device "
               "memory: n_gpu_layers already set by user to 99, abort\n") == 1,
           "fit detector: the line from the machine that froze");
        ST(idletoken_llama_log_fit_failed(
               "common_fit_params: failed to fit params to free device memory: "
               "was unable to fit model into system memory by reducing context, "
               "abort\n") == 1,
           "fit detector: the same failure with upstream's other reason");
        ST(idletoken_llama_log_fit_failed(
               "D common_fit_params: successfully fit params to free device "
               "memory\n") == 0,
           "fit detector: a SUCCESSFUL fit is not a failure");
        ST(idletoken_llama_log_fit_failed(
               "D common_fit_params: fitting params to free memory took 0.42 "
               "seconds\n") == 0,
           "fit detector: ordinary fit chatter does not trip it");
        ST(idletoken_llama_log_fit_failed(
               "I load_model: initializing, n_slots = 4, n_ctx_slot = 40960\n") == 0,
           "fit detector: an unrelated engine line does not trip it");
        ST(idletoken_llama_log_fit_failed(NULL) == 0,
           "fit detector: no text is not a failure");

        ST(idletoken_llama_log_terminal_failure(
               "ggml-backend.cpp:1283: [RESOURCE_INSUFFICIENT] planned GPU "
               "expert cache cannot hold this model's active experts; refusing "
               "CPU fallback") == 1,
           "engine fatal detector: tagged resource refusal is terminal");
        ST(idletoken_llama_log_terminal_failure(
               "ggml-backend.cpp:4658: [ENGINE_CACHE_PLAN_MISMATCH] owner-local "
               "expert graph does not match the admitted GGUF cache plan") == 1,
           "engine fatal detector: tagged cache-plan mismatch is terminal");
        ST(idletoken_llama_log_terminal_failure(
               "moe-pool: adaptive cache enabled: 8 slots/tensor") == 0,
           "engine fatal detector: successful cache setup stays quiet");
        ST(idletoken_llama_log_terminal_failure(NULL) == 0,
           "engine fatal detector: no text is not terminal");
    }

    /* --- -ngl: all product paths are GPU-only ---------------------------- */
    {
        ST(!strcmp(idletoken_llama_ngl_arg(NULL), "99"),
           "-ngl: single machine keeps all layers on GPU");
        ST(!strcmp(idletoken_llama_ngl_arg(""), "99"),
           "-ngl: empty cluster args still keep all layers on GPU");
        ST(!strcmp(idletoken_llama_ngl_arg(
               "--rpc 192.168.1.101:50052 --device CUDA0,RPC0 "
               "--tensor-split 0.5,0.5"), "99"),
           "-ngl: an explicit GPU-only cluster split keeps 99");
        ST(!strcmp(idletoken_llama_ngl_arg(
               "--rpc 192.168.1.101:50052 --device CUDA0,RPC0,RPC1 "
               "--fit-target 4096"), "99"),
           "-ngl: no cluster string can re-enable CPU offload");
    }

    /* --- browser gate (2026-08-21) -------------------------------------
     * Replaces the local API token, which every WebUI and CLI had to be handed
     * and which protected nothing a local program could not read out of the
     * settings file. The negatives are the point: this must let ordinary API
     * clients through untouched, or it has traded one tax for another. */
    {
        idletoken_http_req r;
        memset(&r, 0, sizeof r);

        /* curl, Claude Code, Codex, any SDK: no Origin at all. */
        snprintf(r.headers, sizeof r.headers,
                 "Host: 127.0.0.1:8000\r\nContent-Type: application/json\r\n");
        ST(api_origin_ok(&r) == 1, "origin gate: a plain API client is allowed");

        /* Authorization present, still no Origin — the common Claude Code shape. */
        snprintf(r.headers, sizeof r.headers,
                 "Host: 127.0.0.1:8000\r\nAuthorization: Bearer abc\r\n");
        ST(api_origin_ok(&r) == 1, "origin gate: an authenticated API client is allowed");

        /* A page on any site, which is the whole threat. */
        snprintf(r.headers, sizeof r.headers,
                 "Host: 127.0.0.1:8000\r\nOrigin: https://example.com\r\n");
        ST(api_origin_ok(&r) == 0, "origin gate: a browser page is refused");

        /* "null" is what a sandboxed iframe or a file:// page sends. Still a
         * browser, so still refused — treating it as absent would leave the
         * easiest bypass in place. */
        snprintf(r.headers, sizeof r.headers,
                 "Host: 127.0.0.1:8000\r\nOrigin: null\r\n");
        ST(api_origin_ok(&r) == 0, "origin gate: Origin: null is still a browser");

        /* Case-insensitive header lookup — a browser may send `origin:`. */
        snprintf(r.headers, sizeof r.headers,
                 "Host: 127.0.0.1:8000\r\norigin: http://evil.test\r\n");
        ST(api_origin_ok(&r) == 0, "origin gate: lower-case origin is caught too");
    }

    /* --- Automatic decision on interleaved execution (E3.4) -------------
     * The test is the **topology**, not the slot count. Several stages on one
     * machine contend for the same GPU and measured 0.91x, slower than serial,
     * so "there is more than one stage" is not enough -- they must sit on
     * different machines. */
    {
        idletoken_worker_info w[3];
        memset(w, 0, sizeof(w));
        snprintf(w[0].hostname, sizeof(w[0].hostname), "boxA");
        snprintf(w[1].hostname, sizeof(w[1].hostname), "boxA");
        snprintf(w[2].hostname, sizeof(w[2].hostname), "boxB");
        const int saved = g_n_slots;
        g_n_slots = 4;
        ST(coord_auto_concurrent_decode(w, 1) == 0, "conc: one stage has no bubble -> 0");
        ST(coord_auto_concurrent_decode(w, 2) == 0, "conc: two stages on one machine share a GPU -> 0");
        ST(coord_auto_concurrent_decode(w, 3) == 3, "conc: 3 stages across machines -> 3");
        g_n_slots = 2;
        ST(coord_auto_concurrent_decode(w, 3) == 2, "conc: clamped by slot count (3 stages, 2 slots)");
        g_n_slots = 1;
        ST(coord_auto_concurrent_decode(w, 3) == 0, "conc: a single slot cannot interleave");
        ST(coord_auto_concurrent_decode(NULL, 3) == 0, "conc: no topology information -> conservative 0");
        g_n_slots = saved;
    }
    /* ASSIGN_PLAN v7 framing: the cluster salt must come off the wire at the
     * same offset it went on.
     *
     * This is the one part of N1b-1 that a Mac cannot check live -- the sealed
     * worker reports 0 usable memory, so planning refuses and ASSIGN_PLAN is
     * never sent. The risk it leaves is purely positional: a field order that
     * disagrees between the two sides. So both real sequences are replayed here
     * -- the coordinator's puts and the worker's gets, in their actual order --
     * and a mismatch shows up as a wrong salt rather than as a cluster that
     * mysteriously will not form on someone else's Linux box. */
    {
        uint8_t pbuf[2048];
        idletoken_buf pb;
        idletoken_buf_init(&pb, pbuf, sizeof(pbuf));
        uint8_t salt_in[IDLETOKEN_CLUSTER_SALT_BYTES];
        for (size_t i = 0; i < sizeof(salt_in); i++) salt_in[i] = (uint8_t)(0x40 + i);
        uint8_t ident[32]; memset(ident, 0xCD, sizeof(ident));
        uint8_t pad7z[7] = {0};

        /* --- exactly the coordinator's put order --- */
        idletoken_buf_put_u8(&pb, 2); idletoken_buf_put_u8(&pb, 1);
        idletoken_buf_put_u8(&pb, 0); idletoken_buf_put_u8(&pb, 1);
        idletoken_buf_put_u16(&pb, 7); idletoken_buf_put_u16(&pb, 13);
        idletoken_buf_put_u16(&pb, 43); idletoken_buf_put_u8(&pb, 2);
        idletoken_buf_put_u8(&pb, 0);
        idletoken_buf_put_u32(&pb, 8192); idletoken_buf_put_u32(&pb, 0);
        idletoken_buf_put_u8(&pb, 1);
        idletoken_buf_put_bytes(&pb, pad7z, 7);
        idletoken_buf_put_bytes(&pb, ident, 32);
        idletoken_buf_put_str(&pb, "some-model");
        idletoken_buf_put_str(&pb, "Q4_K_M");
        idletoken_buf_put_str(&pb, "/tmp/m.gguf");
        idletoken_buf_put_str(&pb, "10.0.0.1:1");
        idletoken_buf_put_str(&pb, "10.0.0.2:2");
        idletoken_buf_put_str(&pb, "10.0.0.3:3");
        idletoken_buf_put_bytes(&pb, salt_in, sizeof(salt_in));
        ST(!pb.err, "assign_plan v7: packs without overflow");

        /* --- exactly the worker's get order --- */
        idletoken_buf gb;
        idletoken_buf_init(&gb, pbuf, pb.pos);
        uint8_t u8a, u8b, u8c, u8d, u8e, u8f, u8g;
        uint16_t u16a, u16b, u16c;
        uint32_t u32a, u32b;
        uint8_t pad7_in[7], sha_in[32], salt_out[IDLETOKEN_CLUSTER_SALT_BYTES];
        char s1[64], s2[64], s3[256], s4[64], s5[64], s6[64];
        idletoken_buf_get_u8(&gb, &u8a); idletoken_buf_get_u8(&gb, &u8b);
        idletoken_buf_get_u8(&gb, &u8c); idletoken_buf_get_u8(&gb, &u8d);
        idletoken_buf_get_u16(&gb, &u16a); idletoken_buf_get_u16(&gb, &u16b);
        idletoken_buf_get_u16(&gb, &u16c); idletoken_buf_get_u8(&gb, &u8e);
        idletoken_buf_get_u8(&gb, &u8f);
        idletoken_buf_get_u32(&gb, &u32a); idletoken_buf_get_u32(&gb, &u32b);
        idletoken_buf_get_u8(&gb, &u8g);
        idletoken_buf_get_bytes(&gb, pad7_in, 7);
        idletoken_buf_get_bytes(&gb, sha_in, 32);
        idletoken_buf_get_str(&gb, s1, sizeof(s1));
        idletoken_buf_get_str(&gb, s2, sizeof(s2));
        idletoken_buf_get_str(&gb, s3, sizeof(s3));
        idletoken_buf_get_str(&gb, s4, sizeof(s4));
        idletoken_buf_get_str(&gb, s5, sizeof(s5));
        idletoken_buf_get_str(&gb, s6, sizeof(s6));
        idletoken_buf_get_bytes(&gb, salt_out, sizeof(salt_out));
        ST(!gb.err, "assign_plan v7: parses without error");
        ST(memcmp(salt_in, salt_out, sizeof(salt_in)) == 0,
           "assign_plan v7: the cluster salt survives the round trip at the right offset");
        ST(u16a == 7 && u16b == 13 && u32a == 8192 && !strcmp(s1, "some-model"),
           "assign_plan v7: the fields before the salt are unshifted");
    }
    /* INFER_BEGIN v7 framing, both forms. The wire-level gate
     * (G_NODE_CRYPT_TOKENS) needs two real paired processes and therefore a
     * Linux box; this covers the part that can be got wrong without one --
     * whether the encrypted token field is written and read at the same offset,
     * and whether the ids really leave the buffer. */
    {
        const uint32_t toks[4] = { 0x1234, 0x5678, 0x9abc, 0xdef0 };
        uint8_t ckey[IDLETOKEN_SESSION_KEY_BYTES];
        for (size_t i = 0; i < sizeof(ckey); i++) ckey[i] = (uint8_t)(i ^ 0x5a);

        idletoken_nodecrypt tx, rx;
        idletoken_nodecrypt_init(&tx, ckey, IDLETOKEN_NC_ID_COORD, 0);
        idletoken_nodecrypt_init(&rx, ckey, 0, IDLETOKEN_NC_ID_COORD);

        /* --- the coordinator's send path, verbatim --- */
        uint8_t wire[256];
        idletoken_buf wb;
        idletoken_buf_init(&wb, wire, sizeof(wire));
        idletoken_buf_put_u8(&wb, 1); idletoken_buf_put_u8(&wb, 1);
        idletoken_buf_put_u8(&wb, 0); idletoken_buf_put_u8(&wb, 0);
        idletoken_buf_put_u32(&wb, 0); idletoken_buf_put_u32(&wb, 4);
        idletoken_buf_put_u32(&wb, 0);
        uint8_t tplain[16], twrap[16 + IDLETOKEN_NODECRYPT_OVERHEAD];
        idletoken_buf tb; idletoken_buf_init(&tb, tplain, sizeof(tplain));
        for (int i = 0; i < 4; i++) idletoken_buf_put_u32(&tb, toks[i]);
        size_t wl = 0;
        ST(idletoken_nodecrypt_wrap(&tx, tplain, tb.pos, twrap, sizeof(twrap), &wl)
               == IDLETOKEN_NC_OK, "infer_begin v7: token ids wrap");
        idletoken_buf_put_bytes(&wb, twrap, wl);
        ST(!wb.err, "infer_begin v7: encrypted payload packs");

        /* The whole point: the ids must not survive anywhere in the frame. */
        int leaked = 0;
        for (size_t i = 0; i + 4 <= wb.pos; i++)
            if (memcmp(wire + i, tplain, 4) == 0) leaked = 1;
        ST(!leaked, "infer_begin v7: no plaintext token id survives in the frame");

        /* --- the worker's receive path, verbatim --- */
        idletoken_buf rb;
        idletoken_buf_init(&rb, wire, wb.pos);
        uint8_t p1, p2, p3, p4; uint32_t pos0_x, ntok_x, rsv_x;
        idletoken_buf_get_u8(&rb, &p1); idletoken_buf_get_u8(&rb, &p2);
        idletoken_buf_get_u8(&rb, &p3); idletoken_buf_get_u8(&rb, &p4);
        idletoken_buf_get_u32(&rb, &pos0_x); idletoken_buf_get_u32(&rb, &ntok_x);
        idletoken_buf_get_u32(&rb, &rsv_x);
        uint8_t rwire[16 + IDLETOKEN_NODECRYPT_OVERHEAD], rplain[16];
        idletoken_buf_get_bytes(&rb, rwire, ntok_x * 4 + IDLETOKEN_NODECRYPT_OVERHEAD);
        size_t got = 0;
        ST(ntok_x == 4 && !rb.err, "infer_begin v7: header fields read back unshifted");
        ST(idletoken_nodecrypt_unwrap(&rx, rwire, ntok_x * 4 + IDLETOKEN_NODECRYPT_OVERHEAD,
                                      rplain, sizeof(rplain), &got) == IDLETOKEN_NC_OK,
           "infer_begin v7: the peer decrypts it");
        idletoken_buf ob; idletoken_buf_init(&ob, rplain, got);
        uint32_t back[4] = {0};
        for (int i = 0; i < 4; i++) idletoken_buf_get_u32(&ob, &back[i]);
        ST(memcmp(back, toks, sizeof(toks)) == 0, "infer_begin v7: token ids round trip exactly");

        idletoken_nodecrypt_clear(&tx); idletoken_nodecrypt_clear(&rx);
    }

    /* Where the memory budget's byte count comes from (T8). The unit test in
     * plan_test.c covers the resolver's logic; what THIS adds is that the
     * binary the machine actually runs is linked against that resolver and
     * against this registry — the two ways a fix can be present in the tree and
     * absent from the coordinator. */
    {
        const idletoken_model_spec *q27 = idletoken_model_get("qwen3.5-27b");
        idletoken_llm_model_size ms;
        char w[512] = "";
        const uint64_t Q4_K_M_BYTES = 16740812704ull;

        ST(q27 && idletoken_model_size_resolve(q27, "Q4_K_M", NULL, &ms,
                                               w, sizeof w) == 0 &&
               ms.total_bytes == Q4_K_M_BYTES,
           "budget source: --quant names the precision");
        ST(q27 && idletoken_model_size_resolve(q27, NULL, NULL, &ms,
                                               w, sizeof w) == 0 &&
               ms.total_bytes != Q4_K_M_BYTES && strstr(w, "WARNING") != NULL,
           "budget source: no quant falls back to the default, and says so");

        /* The explicit-path source, with a file whose size is written by
         * seeking rather than by writing 15 GiB (a hole on every filesystem
         * this runs on). The temp directory is asked for rather than assumed:
         * Windows has no /tmp, and the first version of this block reported
         * "cannot create the fixture" on the very machine the bug was measured
         * on — a check that skips where it matters is not a check. */
        const char *tmpdir = getenv("TMPDIR");
        if (!tmpdir || !tmpdir[0]) tmpdir = getenv("TEMP");
        if (!tmpdir || !tmpdir[0]) tmpdir = getenv("TMP");
        if (!tmpdir || !tmpdir[0]) tmpdir = "/tmp";

        char p[512];
        snprintf(p, sizeof p, "%s/idletoken-selftest-Qwen3.5-27B-Q4_K_M-%d.gguf",
                 tmpdir, (int)getpid());
        FILE *bf = fopen(p, "wb");
        int sized = 0;
        if (bf) {
            if (coord_selftest_gguf_header(bf) > 0 &&
                fseeko(bf, (off_t)(Q4_K_M_BYTES - 1), SEEK_SET) == 0 &&
                fputc(0, bf) != EOF) sized = 1;
            fclose(bf);
        }
        if (!sized) {
            /* Windows lands here: MinGW's fseeko is 32-bit, so a 15.59 GiB
             * offset is out of reach, and NTFS would allocate the file for
             * real rather than leave a hole. The property is still covered —
             * the unrecognised-size case below proves an explicit path
             * outranks the manifest, plan_test covers the size-to-quant match,
             * and scripts/budget_source_gate.sh covers both end-to-end. */
            fprintf(stderr, "selftest SKIP budget source: explicit GGUF path "
                            "(cannot create the sized fixture under %s; covered "
                            "by plan_test + budget_source_gate.sh)\n", tmpdir);
            remove(p);
        } else {
            ST(q27 && idletoken_model_size_resolve(q27, NULL, p, &ms,
                                                   w, sizeof w) == 0 &&
                   ms.total_bytes == Q4_K_M_BYTES &&
                   strstr(w, "Q4_K_M") != NULL,
               "budget source: an explicit GGUF path outranks the manifest default");
            remove(p);
        }

        /* A size that matches no quant in the menu: the real bytes, and a
         * warning rather than a silent slide back to the default. */
        snprintf(p, sizeof p, "%s/idletoken-selftest-odd-%d.gguf", tmpdir, (int)getpid());
        bf = fopen(p, "wb");
        if (!bf) {
            fprintf(stderr, "selftest SKIP budget source: unrecognised size "
                            "(cannot write under %s)\n", tmpdir);
        } else {
            const size_t fixture_bytes = coord_selftest_gguf_header(bf);
            fclose(bf);
            ST(q27 && idletoken_model_size_resolve(q27, NULL, p, &ms, w, sizeof w) == 0 &&
                   fixture_bytes > 0 && ms.total_bytes == fixture_bytes && strstr(w, "WARNING") != NULL,
               "budget source: an unrecognised quant size is used AND flagged");
            remove(p);
        }
    }

    {
        idletoken_llm_model_size muse_ws = {0};
        muse_ws.local_compute_bytes_8k_cuda = IDLETOKEN_MUSE_CUDA_WORKSPACE;
        ST(!idletoken_llama_is_ctx_tier(IDLETOKEN_MUSE_CTX) &&
           idletoken_llama_compute_bytes(&muse_ws, IDLETOKEN_MUSE_CTX, IDLETOKEN_NODE_BACKEND_CUDA) == IDLETOKEN_MUSE_CUDA_WORKSPACE,
           "local workspace: honor the measured Muse CUDA workspace without adding a product tier");
        ST(idletoken_llama_compute_bytes(&muse_ws, IDLETOKEN_MUSE_CTX, IDLETOKEN_NODE_BACKEND_METAL) == 0 &&
           idletoken_llama_compute_bytes(&muse_ws, 16384, IDLETOKEN_NODE_BACKEND_CUDA) == 0 &&
           idletoken_llama_compute_bytes(&muse_ws, IDLETOKEN_CTX_TIER_128K, IDLETOKEN_NODE_BACKEND_CUDA) == 0,
           "local workspace: never apply Muse measurements to other backends or contexts");
        muse_ws.compute_bytes_128k_cuda = 1ull << 30;
        ST(idletoken_llama_compute_bytes(&muse_ws, IDLETOKEN_CTX_TIER_128K, IDLETOKEN_NODE_BACKEND_CUDA) == (1ull << 30),
           "local workspace: preserve production admission sizing");
    }

    /* The cluster split is charged to the memory a node's engine can ADDRESS
     * (T16, 2026-08-20). One case, replayed from the machines it happened on:
     * a unified-memory node coordinating (107.61 GiB) with a discrete-GPU node
     * joining (13.2 GiB of VRAM behind 37.3 GiB of system RAM), serving
     * DeepSeek-V4-Flash at 80.76 GiB.
     * Budgeted against the machine the worker's share was 0.3193 = 25.8
     * GiB onto a 13.2 GiB card, and its rpc-server — started `-d CUDA0` — can
     * reach nothing else; Windows paged VRAM to host memory and it died
     * mid-decode (results/t14-engine-bump-phaseb-20260820.md).
     *
     * plan_test.c carries the full set (controls for unified nodes, the single
     * HYBRID path, refusal wording). This one lives HERE so the coordinator
     * binary that will spawn the engine on a real node asserts it too — the
     * planner is linked into it, and a coordinator that ships with a different
     * plan.c than the one plan_test built is exactly the drift worth catching.
     *
     * force_cluster = 1 because this is a cluster-placement fixture: the model
     * also fits the DGX alone, so the default plan would otherwise be SINGLE. */
    {
        idletoken_llm_model_size dsv4 = {
            .total_bytes = (uint64_t)(80.76 * 1073741824.0),
            .n_layers = 43, .kv_bytes_per_token = 65536,
            /* ctx 32768 below reads the 128K slot (idletoken_llama_ctx_tier_of),
             * so that is the one this fixture must populate. Leaving it 0 made
             * the planner refuse for "unmeasured workspace" and both assertions
             * failed — caught by the Windows gate running --selftest, which is a
             * different binary from plan_test and exercises the shipped plan.c. */
            .compute_bytes_128k_cuda = 1ull << 30,
            .compute_bytes_256k_cuda = 1ull << 30,
            .compute_bytes_1m_cuda   = 2ull << 30,
            .compute_bytes_128k_metal = 1ull << 30,
            .compute_bytes_256k_metal = 1ull << 30,
            .compute_bytes_1m_metal   = 2ull << 30,
        };
        idletoken_node_mem cell[2] = {
            { .vram_usable = (uint64_t)(107.61 * 1073741824.0),
              .ram_usable  = (uint64_t)(107.61 * 1073741824.0),
              .backend = IDLETOKEN_NODE_BACKEND_CUDA, .unified = 1 },
            { .vram_usable = (uint64_t)(13.2 * 1073741824.0),
              .ram_usable  = (uint64_t)(37.3 * 1073741824.0),
              .backend = IDLETOKEN_NODE_BACKEND_CUDA, .unified = 0 },
        };
        idletoken_llama_plan lp;
        const double slice = (double)dsv4.total_bytes +
                             (double)dsv4.kv_bytes_per_token * 32768.0 +
                             (double)dsv4.compute_bytes_128k_cuda;
        const int planned = idletoken_plan_llamacpp(&dsv4, cell, 2, 0, 32768,
                                                    1, &lp);
        ST(planned == 0 && lp.kind == IDLETOKEN_LLPLAN_CLUSTER,
           "cluster split: DGX + Windows worker on DSv4 plans a cluster");
        ST(planned == 0 && lp.kind == IDLETOKEN_LLPLAN_CLUSTER &&
               lp.tensor_split[1] * slice <= (double)cell[1].vram_usable,
           "cluster split: the worker's share fits its VRAM, not its VRAM+RAM");
    }

    /* Overflow opens SSE only after it owns the whole escaped answer, then
     * chunks it. A boundary through either JSON escaping or UTF-8 would turn a
     * successful cloud reply into malformed local events. */
    {
        char span[2060];
        memset(span, 'a', 2047);
        span[2047] = '\\'; span[2048] = 'u';
        memcpy(span + 2049, "4e2d", 4);
        ST(esc_chunk_len(span, 2053, 2048) == 2047,
           "overflow SSE chunks do not split a JSON unicode escape");
        span[2047] = (char)0xe4; span[2048] = (char)0xb8;
        span[2049] = (char)0xad; span[2050] = 'b';
        ST(esc_chunk_len(span, 2051, 2048) == 2047,
           "overflow SSE chunks do not split a UTF-8 code point");
    }

#ifdef _WIN32
    fails += windows_utf8_path_selftest();
#endif
#undef ST
    fails += cluster_moe_args_selftest();
    /* Node-crypto framing (docs/inter-node-encryption.md N1). Lives with the
     * coordinator's selftest because it needs no cluster, no weights and no
     * network -- which is the point: the security-critical part of the design
     * (nonce discipline, replay rejection, direction separation) is provable on
     * any machine, including ones where a real paired cluster cannot run. The
     * wire-level "no token ids in the captured stream" assertion still needs a
     * real Linux cluster; this covers the logic that assertion depends on. */
    fails += idletoken_nodecrypt_selftest();

    /* Overflow routing's trust anchor (docs/api-surface.md §5.1c). Here for the
     * same reason as the block above: it needs no cluster and no network, and
     * it is the part that must be right before a prompt is ever sealed —
     * sealing to a substituted key succeeds, returns a correct answer, and
     * reports nothing, so only an assertion catches it. */
    fails += idletoken_overflow_selftest();

    fprintf(stderr, "selftest: %s\n", fails ? "FAILED" : "ALL PASS");
    return fails ? 1 : 0;
}

/* Handle one HTTP request. v0.1 routes:
 *
 *   GET  /health                  → 200 {"status":"ok","cluster_size":N}
 *   GET  /idletoken/v1/stats                → 200 serving counters (dashboard activity)
 *   POST /v1/messages             → 200 {"id":..., "type":"message",
 *                                          "role":"assistant",
 *                                          "content":[{"type":"text",
 *                                                       "text":"<token id>"}],
 *                                          "stop_reason":"end_turn"}  (Anthropic shape)
 *   POST /v1/chat/completions     → 200 {OpenAI ChatCompletion shape}
 *   anything else                 → 404
 *
 * v0.1 body content is whatever the user sent — we don't tokenize yet. We
 * drive ONE mock INFER step (workers return zero logits → argmax=0 → token 0)
 * and report that token id in the response. Once ds4 + GGUF wire in,
 * tokenize→decode_loop→detokenize→content is the swap. */
/* Per-request generation ceiling, from --max-decode (0 = context-bound only).
 * File-scope because the HTTP handler runs far from main(); set once at startup
 * and read-only afterwards. */
static int g_max_decode = 4096;

/* Naive JSON int extractor for `"max_tokens": N`. Returns N if found, else
 * `dflt`. Not robust against trailing decimal or strings; v0.1 enough. */
static int extract_int_field(const char *json, size_t json_len,
                             const char *key, int dflt) {
    if (!json || !key) return dflt;
    size_t klen = strlen(key);
    if (klen + 2 > json_len) return dflt;
    for (size_t i = 0; i + klen + 2 <= json_len; i++) {
        if (json[i] != '"') continue;
        if (i + 1 + klen + 1 > json_len) break;
        if (memcmp(json + i + 1, key, klen) != 0) continue;
        if (json[i + 1 + klen] != '"') continue;
        size_t p = i + 1 + klen + 1;
        while (p < json_len && (json[p] == ' ' || json[p] == '\t' ||
                                 json[p] == '\n' || json[p] == '\r')) p++;
        if (p >= json_len || json[p] != ':') continue;
        p++;
        while (p < json_len && (json[p] == ' ' || json[p] == '\t' ||
                                 json[p] == '\n' || json[p] == '\r')) p++;
        int sign = 1;
        if (p < json_len && json[p] == '-') { sign = -1; p++; }
        int v = 0, digits = 0;
        while (p < json_len && json[p] >= '0' && json[p] <= '9') {
            v = v * 10 + (json[p] - '0');
            p++; digits++;
        }
        if (digits == 0) return dflt;
        return sign * v;
    }
    return dflt;
}

/* Naive JSON bool extractor for `"stream": true`. Same tolerance level as
 * extract_int_field: finds the first `"key"` then `:` then literal true/false.
 * Returns 1/0, or `dflt` when the key is absent. */
static int extract_bool_field(const char *json, size_t json_len,
                              const char *key, int dflt) {
    if (!json || !key) return dflt;
    size_t klen = strlen(key);
    if (klen + 2 > json_len) return dflt;
    for (size_t i = 0; i + klen + 2 <= json_len; i++) {
        if (json[i] != '"') continue;
        if (i + 1 + klen + 1 > json_len) break;
        if (memcmp(json + i + 1, key, klen) != 0) continue;
        if (json[i + 1 + klen] != '"') continue;
        size_t p = i + 1 + klen + 1;
        while (p < json_len && (json[p] == ' ' || json[p] == '\t' ||
                                 json[p] == '\n' || json[p] == '\r')) p++;
        if (p >= json_len || json[p] != ':') continue;
        p++;
        while (p < json_len && (json[p] == ' ' || json[p] == '\t' ||
                                 json[p] == '\n' || json[p] == '\r')) p++;
        if (p + 4 <= json_len && memcmp(json + p, "true", 4) == 0) return 1;
        if (p + 5 <= json_len && memcmp(json + p, "false", 5) == 0) return 0;
        return dflt;
    }
    return dflt;
}

/* Escape `src[0..len)` for embedding inside a JSON string literal. Handles
 * \" \\ \n \r \t and \u00XX for other control bytes. NUL-terminates dst.
 * Returns the escaped length. (Shared by the streaming + non-streaming +
 * mock response paths — one escaping rule everywhere.) */
static size_t json_escape_text(char *dst, size_t cap,
                               const char *src, size_t len) {
    size_t je = 0;
    for (size_t i = 0; i < len && je + 7 < cap; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == '"' || c == '\\') { dst[je++] = '\\'; dst[je++] = (char)c; }
        else if (c == '\n')         { dst[je++] = '\\'; dst[je++] = 'n'; }
        else if (c == '\r')         { dst[je++] = '\\'; dst[je++] = 'r'; }
        else if (c == '\t')         { dst[je++] = '\\'; dst[je++] = 't'; }
        else if (c < 0x20)          { je += (size_t)snprintf(dst + je, 7, "\\u%04x", c); }
        else                        { dst[je++] = (char)c; }
    }
    dst[je] = 0;
    return je;
}

/* --- overflow: borrow a machine when this one is full ----------------------
 *
 * The half of overflow routing that has to live here, because it is the half
 * made of protocol knowledge: turning an OpenAI or Anthropic request body into
 * the platform's `messages` array, and turning the platform's answer back into
 * whichever of the two shapes the caller asked in. src/coord/overflow.c owns
 * the policy, the envelope and the wire.
 *
 * Returns 0 when the local client has been fully answered, -1 when it has not
 * (and the caller must send its ordinary busy 429). A trusted platform refusal
 * is a completed answer: this layer emits a sanitized protocol-native error so
 * a quota or request problem is not mislabeled as local contention. */

/* Implemented next to the SSE emitters below. Overflow waits for the complete
 * sealed cloud reply before opening the client's stream, then emits that whole
 * answer as a legal OpenAI/Anthropic SSE sequence. Therefore an upstream
 * failure still becomes an ordinary 429; no half-stream ambiguity is created. */
static void coord_overflow_stream_reply(int conn_fd, int is_anthropic,
                                        uint64_t req_id,
                                        const idletoken_overflow_reply *rep);

static int coord_json_top_int(const char *json, size_t len,
                              const char *key, int dflt) {
    const char *v = idletoken_json_obj_get(json, len, key);
    if (!v) return dflt;
    char tmp[32];
    long vl = idletoken_json_value_len(v, json + len);
    if (vl <= 0 || (size_t)vl >= sizeof tmp) return dflt;
    memcpy(tmp, v, (size_t)vl);
    tmp[vl] = '\0';
    char *tail = NULL;
    long n = strtol(tmp, &tail, 10);
    return tail && *tail == '\0' && n >= 0 && n <= INT_MAX ? (int)n : dflt;
}

/* `hops_in` is how many machines this request has already been handed through
 * before it reached us. It is not re-decided here — should_forward() has
 * already refused anything over budget — it is carried so the envelope can
 * declare hops+1 to the platform, which is the only party positioned to see a
 * loop that no single coordinator can (PRIV-04 / CHAIN-05). */
static int coord_overflow_relay(int conn_fd, const idletoken_http_req *req,
                                int is_anthropic, int want_stream,
                                uint64_t req_id, int hops_in,
                                const char *normalized_openai,
                                size_t normalized_openai_len) {
    char *owned_openai = NULL;
    const char *openai = normalized_openai;
    size_t openai_len = normalized_openai_len;
    if (!openai || openai_len == 0) {
        if (is_anthropic) {
            owned_openai = idletoken_anthropic_to_openai(
                (const char *)req->body, req->body ? req->body_len : 0,
                0, g_max_decode > 0 ? g_max_decode : 0, &openai_len);
            openai = owned_openai;
        } else {
            openai = (const char *)req->body;
            openai_len = req->body ? req->body_len : 0;
        }
    }

    const char *messages = openai
        ? idletoken_json_obj_get(openai, openai_len, "messages") : NULL;
    long messages_len = messages
        ? idletoken_json_value_len(messages, openai + openai_len) : -1;
    if (messages_len <= 2 || messages[0] != '[') {
        if (owned_openai) {
            idletoken_secure_zero(owned_openai, openai_len);
            free(owned_openai);
        }
        fprintf(stderr, "coord: overflow: could not read the request's messages — "
                        "not forwarding\n");
        return -1;
    }

    const char *tools = idletoken_json_obj_get(openai, openai_len, "tools");
    long tools_len = tools ? idletoken_json_value_len(tools, openai + openai_len) : 0;
    if (tools_len <= 2 || tools[0] != '[') { tools = NULL; tools_len = 0; }
    const char *tool_choice = idletoken_json_obj_get(openai, openai_len, "tool_choice");
    long tool_choice_len = tool_choice
        ? idletoken_json_value_len(tool_choice, openai + openai_len) : 0;
    if (tool_choice_len <= 0) { tool_choice = NULL; tool_choice_len = 0; }
    int parallel_tool_calls = -1;
    const char *parallel = idletoken_json_obj_get(openai, openai_len, "parallel_tool_calls");
    long parallel_len = parallel ? idletoken_json_value_len(parallel, openai + openai_len) : 0;
    if (parallel_len == 4 && memcmp(parallel, "true", 4) == 0) parallel_tool_calls = 1;
    if (parallel_len == 5 && memcmp(parallel, "false", 5) == 0) parallel_tool_calls = 0;
    /* The thinking switch travels with the borrowed request. Borrowing is
     * invisible to the local user by design — the answer comes back through
     * this machine's own API — so a preference that survived the local path
     * and died on the borrowed one would make "did I get thinking?" depend on
     * whether somebody else's GPU happened to serve it.
     *
     * The span comes from the SAME normalized OpenAI body the local path uses,
     * so an Anthropic caller's `thinking` field has already been translated
     * into this key by apiconv. */
    const char *eff = NULL;
    size_t eff_len_sz = 0;
    if (idletoken_json_obj_str(openai, openai_len, "reasoning_effort",
                               &eff, &eff_len_sz) != 0
        || eff_len_sz == 0 || eff_len_sz >= 32) { eff = NULL; eff_len_sz = 0; }
    const char *ctk = idletoken_json_obj_get(openai, openai_len, "chat_template_kwargs");
    long ctk_len = (ctk && *ctk == '{')
        ? idletoken_json_value_len(ctk, openai + openai_len) : 0;
    if (ctk_len <= 2) { ctk = NULL; ctk_len = 0; }

    int max_tokens = coord_json_top_int(openai, openai_len, "max_tokens", -1);
    if (max_tokens < 0) max_tokens = g_max_decode > 0 ? g_max_decode : 0;

    size_t sampling_len = 0;
    char *sampling = idletoken_sampling_fields(openai, openai_len, &sampling_len);
    if (!sampling) {
        if (owned_openai) { idletoken_secure_zero(owned_openai, openai_len); free(owned_openai); }
        fprintf(stderr, "coord: overflow: invalid sampling controls or allocation failure\n");
        return -1;
    }
    idletoken_mlock(sampling, sampling_len);
    idletoken_overflow_reply rep;
    char err[256];
    int rc = idletoken_overflow_exchange(messages, (size_t)messages_len,
                                         tools, (size_t)tools_len,
                                         tool_choice, (size_t)tool_choice_len,
                                         parallel_tool_calls,
                                         ctk, (size_t)ctk_len,
                                         eff, eff_len_sz,
                                         sampling, sampling_len,
                                         coord_model()->id, coord_quant(),
                                         max_tokens,
                                         hops_in, conn_fd, &rep, err, sizeof err);
    idletoken_secure_zero(sampling, sampling_len);
    idletoken_munlock(sampling, sampling_len); free(sampling);
    if (owned_openai) {
        idletoken_secure_zero(owned_openai, openai_len);
        free(owned_openai);
    }
    if (rc == IDLETOKEN_OVF_EXCHANGE_REFUSED) {
        /* A platform refusal can be temporary capacity, a platform-only quota,
         * or content policy.  None of those removes this machine's ability to
         * answer its own caller once the local slot is free.  Keep the request
         * queued locally instead of turning an optional accelerator into a
         * new failure mode. */
        fprintf(stderr, "coord: overflow: platform attempt declined code=%s; "
                        "keeping the request in the local queue\n", err);
        return -1;
    }
    if (rc != IDLETOKEN_OVF_EXCHANGE_OK) {
        /* Transport/crypto/malformed response failures remain the ordinary
         * local busy 429. They say nothing actionable about the caller. */
        fprintf(stderr, "coord: overflow: could not borrow — %s\n", err);
        return -1;
    }

    if (want_stream) {
        coord_overflow_stream_reply(conn_fd, is_anthropic, req_id, &rep);
        idletoken_overflow_reply_free(&rep);
        return 0;
    }

    /* Same two non-stream response shapes as every other answer this
     * coordinator gives,
     * with the model id it would have served locally: from the caller's side
     * this was one ordinary request that happened to take a little longer.
     * rep.text_escaped is already JSON-escaped and is spliced in as-is. */
    const size_t tc_len = rep.tool_calls_json ? strlen(rep.tool_calls_json) : 0;
    /* Already-escaped thinking, spliced in like the text. Empty when the
     * platform sent none (older platform, or a provider that did not think). */
    const char *rsn = rep.reasoning_escaped ? rep.reasoning_escaped : "";
    const size_t rsn_len = strlen(rsn);
    const char *stop_seq = rep.stop_sequence_escaped;
    const size_t stop_len = stop_seq ? strlen(stop_seq) : 0;
    const size_t stop_json_len = stop_seq ? stop_len : 4;
    size_t cap = strlen(rep.text_escaped) + rsn_len + tc_len + stop_len + 896;
    char *body = (char *)malloc(cap);
    int bl = -1;
    if (body) {
        if (is_anthropic) {
            char stop_reason[16] = "max_tokens";
            size_t oai_cap = strlen(rep.text_escaped) + rsn_len + tc_len + 384;
            char *oai = (char *)malloc(oai_cap);
            char *content = NULL;
            size_t content_len = 0;
            if (oai) {
                /* reasoning_content goes into the synthesized OpenAI body on
                 * purpose: the translation below already knows how to turn it
                 * into an Anthropic thinking block, so the borrowed path and
                 * the local one produce the same shape from the same code. */
                int ol = snprintf(oai, oai_cap,
                    "{\"choices\":[{\"message\":{\"role\":\"assistant\","
                    "%s%s%s"
                    "\"content\":%s%s%s%s%s},\"finish_reason\":\"%s\"}]}",
                    rsn_len ? "\"reasoning_content\":\"" : "", rsn, rsn_len ? "\"," : "",
                    rep.tool_calls_json && !rep.text_escaped[0] ? "null" : "\"",
                    rep.tool_calls_json && !rep.text_escaped[0] ? "" : rep.text_escaped,
                    rep.tool_calls_json && !rep.text_escaped[0] ? "" : "\"",
                    rep.tool_calls_json ? ",\"tool_calls\":" : "",
                    rep.tool_calls_json ? rep.tool_calls_json : "",
                    rep.finish_reason[0] ? rep.finish_reason
                                         : (rep.tool_calls_json ? "tool_calls" : "stop"));
                if (ol > 0 && (size_t)ol < oai_cap)
                    content = idletoken_oai_resp_to_anthropic_content(
                        oai, (size_t)ol, stop_reason, sizeof stop_reason,
                        &content_len);
            }
            free(oai);
            if (content)
                bl = snprintf(body, cap,
                          "{\"id\":\"msg_idletoken_%llu\",\"type\":\"message\","
                          "\"role\":\"assistant\",\"model\":\"%s\","
                          "\"content\":%.*s,\"stop_reason\":\"%s\","
                          "\"stop_sequence\":%s%.*s%s,"
                          "\"usage\":{\"input_tokens\":%d,\"output_tokens\":%d},"
                          "\"cache_hit\":false,\"cached_tokens\":0}",
                          (unsigned long long)req_id, coord_model()->id,
                          (int)content_len, content, stop_reason,
                          stop_seq ? "\"" : "", (int)stop_json_len,
                          stop_seq ? stop_seq : "null", stop_seq ? "\"" : "",
                          rep.in_tokens, rep.out_tokens);
            free(content);
        } else {
            bl = snprintf(body, cap,
                          "{\"id\":\"chatcmpl_idletoken_%llu\",\"object\":\"chat.completion\","
                          "\"created\":%lld,\"model\":\"%s\","
                          "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
                          "%s%s%s"
                          "\"content\":%s%s%s%s%s},\"finish_reason\":\"%s\"}],"
                          "\"idletoken_stop_sequence\":%s%.*s%s,"
                          "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,"
                          "\"total_tokens\":%d},\"cache_hit\":false,\"cached_tokens\":0}",
                          (unsigned long long)req_id, (long long)time(NULL),
                          coord_model()->id,
                          rsn_len ? "\"reasoning_content\":\"" : "", rsn, rsn_len ? "\"," : "",
                          rep.tool_calls_json && !rep.text_escaped[0] ? "null" : "\"",
                          rep.tool_calls_json && !rep.text_escaped[0] ? "" : rep.text_escaped,
                          rep.tool_calls_json && !rep.text_escaped[0] ? "" : "\"",
                          rep.tool_calls_json ? ",\"tool_calls\":" : "",
                          rep.tool_calls_json ? rep.tool_calls_json : "",
                          rep.finish_reason[0] ? rep.finish_reason
                                               : (rep.tool_calls_json ? "tool_calls" : "stop"),
                          stop_seq ? "\"" : "", (int)stop_json_len,
                          stop_seq ? stop_seq : "null", stop_seq ? "\"" : "",
                          rep.in_tokens, rep.out_tokens,
                          rep.in_tokens + rep.out_tokens);
        }
    }
    idletoken_overflow_reply_free(&rep);
    if (!body || bl < 0 || (size_t)bl >= cap) {
        free(body);
        fprintf(stderr, "coord: overflow: the borrowed answer did not fit — "
                        "not forwarding\n");
        return -1;
    }
    idletoken_http_send_json(conn_fd, 200, body, (size_t)bl);
    free(body);
    return 0;
}

/* Length of the longest prefix of buf[0..len) that does not end in the middle
 * of a UTF-8 multi-byte sequence. BPE tokens can split a single Unicode char
 * (e.g. one Chinese char across two tokens); the streaming path holds the
 * incomplete tail back until the next token completes it, so every SSE frame
 * carries valid UTF-8. Invalid sequences are passed through unchanged. */
static size_t utf8_complete_len(const char *buf, size_t len) {
    size_t i = len, back = 0;
    while (i > 0 && back < 4) {
        unsigned char c = (unsigned char)buf[i - 1];
        if ((c & 0xC0) != 0x80) {           /* ASCII or a lead byte */
            size_t need = 1;
            if      ((c & 0x80) == 0x00) need = 1;
            else if ((c & 0xE0) == 0xC0) need = 2;
            else if ((c & 0xF0) == 0xE0) need = 3;
            else if ((c & 0xF8) == 0xF0) need = 4;
            size_t have = len - (i - 1);
            return (have >= need) ? len : i - 1;
        }
        i--; back++;                        /* continuation byte: keep looking */
    }
    return len;  /* all continuation bytes / invalid — emit as-is */
}

/* --- SSE emitters ---------------------------------------------------------
 *
 * One emitter per wire shape, mirroring the platform gateway's controllers
 * (platform/.../gateway/openai.controller.ts + anthropic.controller.ts) so a
 * client that speaks to the platform speaks to a direct coord unchanged:
 *
 *   OpenAI   : data-only `chat.completion.chunk` frames, final frame carries
 *              finish_reason + usage, then `data: [DONE]`.
 *   Anthropic: message_start → content_block_start → content_block_delta* →
 *              content_block_stop → message_delta(stop_reason+usage) →
 *              message_stop.  (Claude Code consumes this sequence.)
 *
 * `failed` latches on the first write error (client hangup); every later call
 * becomes a no-op and the decode loop bails out to stop wasting the cluster. */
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

/* `cached` = prompt tokens served from an already-computed prefix (0 = none).
 * The trailer carries the same two keys as the non-stream body so a local
 * client reads one contract, not two. Platform metering does NOT depend on
 * this: the agent forces stream:false on sealed work (platform_agent.c), so
 * billing only ever sees the non-stream response. */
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

static void sse_finish(idletoken_sse *s, int n_input, int n_output, int eos_stop,
                       int cached) {
    sse_finish_matched(s, n_input, n_output, eos_stop, cached, NULL, 0);
}

/* Stream a whole text as word-sized SSE deltas (mock path: real streaming has
 * no meaning without a real engine, but the wire behavior — several frames,
 * correct trailer — must be exercisable without the 80GB GGUF). `esc` is the
 * ALREADY-ESCAPED text; splitting on spaces never lands inside an escape
 * sequence because our escaper never emits a space inside one. */
static void sse_stream_words(idletoken_sse *s, const char *esc) {
    char frame[512];
    size_t fl = 0;
    for (size_t i = 0; ; i++) {
        char c = esc[i];
        if (fl < sizeof(frame) - 1 && c != 0) frame[fl++] = c;
        /* Flush after each space (word boundary) and at end-of-text. */
        if ((c == ' ' || c == 0 || fl == sizeof(frame) - 1) && fl > 0) {
            frame[fl] = 0;
            sse_delta(s, frame);
            fl = 0;
        }
        if (c == 0) break;
    }
}

/* ===== llama.cpp single-machine relay (v2 rebuild WS-B1+B3) ================
 *
 * When g_llama is set, the chat/tokenize/count_tokens routes below relay to a
 * local idletoken-server (loopback only, supervised by src/coord/llama_sidecar.c)
 * instead of driving a worker cluster. The coordinator's HTTP surface stays
 * byte-compatible: requests are translated INTO the sidecar's OpenAI endpoint,
 * and responses are re-emitted through the same emitters/assembly as the
 * cluster path (same ids, same "model" field from coord_model(), same SSE
 * event sequences).
 *
 * A deliberate trick runs through all of it: JSON string values are moved
 * around as RAW STILL-ESCAPED spans. The bytes inside a JSON string literal
 * are valid in any other JSON string literal, so the relay never unescapes and
 * re-escapes — which is both cheaper and immune to the escape-table drift that
 * corrupting a prompt would take weeks to notice. */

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

/* Naive double extractor (for the engine's timings.predicted_per_second). */
static double json_double_field(const char *json, size_t len,
                                const char *key, double dflt) {
    const char *v = json_value_pos(json, len, key);
    if (!v) return dflt;
    const char *end = json + len;
    char tmp[40];
    size_t n = 0;
    while (v < end && n + 1 < sizeof(tmp) &&
           ((*v >= '0' && *v <= '9') || *v == '-' || *v == '+' ||
            *v == '.' || *v == 'e' || *v == 'E'))
        tmp[n++] = *v++;
    if (n == 0) return dflt;
    tmp[n] = '\0';
    return atof(tmp);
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

/**
 * Below this many max_tokens, thinking is turned OFF rather than budgeted.
 *
 * The arithmetic, not a taste: the budget hands thinking max_tokens/2, and the
 * engine then FORCES the wrap-up message above into the thinking block —
 * measured at **18 tokens** through the pinned engine's own tokenizer
 * (Qwen3.5-0.8B, 2026-09-12). So the answer cannot start before
 * `max_tokens/2 + 18`, and for anything to be left after it, max_tokens must be
 * at least twice 18 plus room for a sentence. 64 is that, rounded.
 *
 * Found on the real platform chain, not by reading: a `max_tokens: 16` request
 * came back with a well-formed completion whose text was EMPTY — the same
 * failure the budget exists to prevent, reappearing one scale down
 * (results/reasoning-default-on-20260912.md §10).
 *
 * This is a default for callers who said nothing, NOT an override: it is
 * injected at the front of the object like everything else here, so a caller
 * who explicitly asked to think still wins as the later duplicate key and gets
 * exactly what it asked for.
 */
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
        const int mt_req = extract_int_field(body, len, "max_tokens", -1);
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
        } else if (mt_eff > 0 && (!g_llama || strcmp(idletoken_llama_backend(g_llama), "strata-glimmer"))) {
            /* The Glimmer pipe cannot force the budget sampler. Keep explicit
             * caller constraints visible for rejection; don't invent one. */
            char rb[64];
            snprintf(rb, sizeof(rb), "\"reasoning_budget_tokens\":%d,",
                     mt_eff / IDLETOKEN_REASONING_BUDGET_SHARE);
            sb_cstr(&b, rb);
            /* The two travel together, always: a budget without the message is
             * a measured way to produce a confident non-answer. */
            sb_cstr(&b, "\"reasoning_budget_message\":\""
                        IDLETOKEN_REASONING_BUDGET_MESSAGE "\",");
        }
        /* DashScope/Qwen spelling of the same budget. Clients aimed at a Qwen
         * endpoint send `thinking_budget` when the user picks a thinking
         * level; the engine reads only `reasoning_budget_tokens`, so on this
         * face the level was silently ignored (the platform face learned the
         * alias on 2026-09-21, when a user hit the refusal there). Injected
         * AFTER the derived default so it wins as the later duplicate; a
         * caller's own `reasoning_budget_tokens` sits in the body copied
         * below, later still, and wins over both. Top-level key only: a
         * message that merely mentions the word must not become a control. */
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

/* Inference routes may only proceed while the engine is READY. Anything else
 * answers 503 NAMING the engine state — never a mock, never ds4 (v2 hard
 * invariant #4: no silent fallback; a broken engine stays loudly broken). */
static int llama_gate_ready(int conn_fd) {
    idletoken_llama_state st = idletoken_llama_get_state(g_llama);
    const int warm = coord_postload_prefetch_state();
    if (st == IDLETOKEN_LLAMA_READY && warm == 0) return 0;
    char msg[560];
    if (warm < 0) {
        pthread_mutex_lock(&g_postload_prefetch.mu);
        snprintf(msg, sizeof(msg), "inference engine state is 'failed': %s",
                 g_postload_prefetch.error[0]
                     ? g_postload_prefetch.error
                     : "local CPU layer residency failed");
        pthread_mutex_unlock(&g_postload_prefetch.mu);
    } else if (st == IDLETOKEN_LLAMA_FAILED) {
        char why[256];
        idletoken_llama_fail_reason(g_llama, why, sizeof(why));
        snprintf(msg, sizeof(msg), "inference engine state is 'failed': %s", why);
    } else if (st == IDLETOKEN_LLAMA_READY && warm > 0) {
        snprintf(msg, sizeof(msg),
                 "inference engine state is 'starting' (local CPU layers are "
                 "being made memory-resident); retry shortly");
    } else {
        snprintf(msg, sizeof(msg),
                 "inference engine state is '%s' (idletoken-server is not serving yet); retry shortly",
                 idletoken_llama_state_name(st));
    }
    fprintf(stderr, "coord: llama-relay: refusing request — engine state %s\n",
            coord_llama_state_name());
    llama_error_json(conn_fd, 503, "api_error", msg);
    return -1;
}

/* Count the prompt tokens a chat request will ACTUALLY cost, through the
 * sidecar's own template + tokenizer: POST /apply-template renders the chat
 * template, then POST /tokenize with add_special=true — mirroring what the
 * engine's own completion path does with the rendered prompt. Both the chat
 * relay and count_tokens call THIS function, so the two numbers agree by
 * construction (gate G_API_MODELS claim 2).
 * Returns the count, or -1 with err filled; *bad_request set = the engine
 * judged the body malformed (caller answers 400, not 503). */
static int llama_prompt_token_count(int conn_fd,
                                    const char *oai_body, size_t len,
                                    int *needs_llama, int *bad_request, char *err, size_t err_cap) {
    *bad_request = 0;
    const char *engine = idletoken_llama_endpoint_of(g_llama);
    idletoken_llama_conn c;
    if (idletoken_llama_http_open_relay(engine, "POST", "/apply-template",
                                        oai_body, len, 30000, conn_fd, &c) != 0) {
        if (c.cancelled) return -2;
        snprintf(err, err_cap, "engine unreachable (apply-template)");
        return -1;
    }
    size_t rlen = 0;
    char *resp = idletoken_llama_http_read_all(&c, &rlen, 16u << 20);
    int status = c.status;
    int cancelled = c.cancelled;
    idletoken_llama_http_close(&c);
    if (cancelled) {
        free(resp);
        return -2;
    }
    if (!resp) {
        snprintf(err, err_cap, "engine connection failed (apply-template)");
        return -1;
    }
    if (g_strata.qwen_model && status == 200) {
        /* Native Strata renders and encodes the same OpenAI request as
         * generation, including its model-specific thinking prefix. */
        int nt = coord_json_top_int(resp, rlen, "idletoken_prompt_tokens", -1);
        free(resp);
        if (nt <= 0) snprintf(err, err_cap, "invalid Qwen token count");
        return nt > 0 ? nt : -1;
    }
    const char *pspan;
    size_t plen;
    if (status != 200 ||
        json_raw_str_span(resp, rlen, "prompt", &pspan, &plen) != 0) {
        /* llama.cpp wraps chat-template exceptions (a Jinja raise, a parse
         * failure) in HTTP 500 "server_error" even though the fault is the
         * request's shape. An ANSWERED failure here means the engine is alive
         * and rejected THIS body — the client must see 400, never "node not
         * ready": one such 500-turned-503 cascaded into every provider of the
         * model being cooled down (2026-08-24). Only an engine 503 keeps its
         * meaning — that really is the loading/restarting state. */
        *bad_request = (status >= 400 && status < 600 && status != 503);
        /* Carry the engine's own words (bounded, unescape-lite: escapes and
         * quotes collapse to spaces, so the one-liner embeds safely in our
         * error JSON). "chat template failed" alone is not actionable. */
        char detail[120];
        size_t o = 0;
        const char *emsg;
        size_t eml;
        if (json_raw_str_span(resp, rlen, "message", &emsg, &eml) == 0) {
            for (size_t k = 0; k < eml && o + 1 < sizeof detail; k++) {
                char ch = emsg[k];
                if (ch == '\\') {
                    k += (k + 1 < eml && emsg[k + 1] == 'u') ? 5 : 1;
                    ch = ' ';
                }
                detail[o++] = ((unsigned char)ch < 0x20 || ch == '"') ? ' ' : ch;
            }
        }
        detail[o] = '\0';
        snprintf(err, err_cap, "chat template failed (engine HTTP %d)%s%s",
                 status, o ? ": " : "", detail);
        free(resp);
        return -1;
    }
    if (needs_llama) {
        /* An older adapter cannot confirm support. Prefer the baseline in
         * automatic mode. Read only a top-level field, never prompt text. */
        *needs_llama = coord_json_top_int(resp, rlen, "idletoken_requires_llama", 1) != 0;
    }
    llama_sb tb = {0};
    sb_cstr(&tb, "{\"content\":\"");
    sb_put(&tb, pspan, plen);
    sb_cstr(&tb, "\",\"add_special\":true,\"parse_special\":true}");
    free(resp);
    if (tb.oom) { free(tb.p); snprintf(err, err_cap, "out of memory"); return -1; }
    if (idletoken_llama_http_open_relay(engine, "POST", "/tokenize",
                                        tb.p, tb.len, 30000, conn_fd, &c) != 0) {
        free(tb.p);
        if (c.cancelled) return -2;
        snprintf(err, err_cap, "engine unreachable (tokenize)");
        return -1;
    }
    free(tb.p);
    resp = idletoken_llama_http_read_all(&c, &rlen, 16u << 20);
    status = c.status;
    cancelled = c.cancelled;
    idletoken_llama_http_close(&c);
    if (cancelled) {
        free(resp);
        return -2;
    }
    if (!resp || status != 200) {
        free(resp);
        snprintf(err, err_cap, "tokenize failed (engine HTTP %d)", status);
        return -1;
    }
    int n = llama_tokens_count(resp, rlen);
    free(resp);
    if (n < 0) {
        snprintf(err, err_cap, "tokenize returned no tokens array");
        return -1;
    }
    return n;
}

/* POST /idletoken/v1/tokenize — RAW text count for platform metering: no chat
 * template, add_special=false, parse_special=false. The platform meters the
 * user's literal text, not prompt framing, and strings that merely resemble a
 * control token remain ordinary billable text. This preserves the established
 * production ds4 tokenizer contract during the llama.cpp migration. */
static void llama_tokenize_route(int conn_fd, const idletoken_http_req *req) {
    if (llama_gate_ready(conn_fd) != 0) return;
    const char *tspan = NULL;
    size_t tlen = 0;
    if (req->body && req->body_len)
        json_raw_str_span((const char *)req->body, req->body_len, "text",
                          &tspan, &tlen);
    if (!tspan || tlen == 0) {
        idletoken_http_send_error(conn_fd, 400, "missing or empty 'text' field");
        return;
    }
    llama_sb tb = {0};
    sb_cstr(&tb, "{\"content\":\"");
    sb_put(&tb, tspan, tlen);
    sb_cstr(&tb, "\",\"add_special\":false,\"parse_special\":false}");
    if (tb.oom) {
        free(tb.p);
        idletoken_http_send_error(conn_fd, 500, "oom");
        return;
    }
    idletoken_llama_conn c;
    if (idletoken_llama_http_open_relay(idletoken_llama_endpoint_of(g_llama),
                                        "POST", "/tokenize", tb.p, tb.len,
                                        30000, conn_fd, &c) != 0) {
        free(tb.p);
        if (c.cancelled) return;
        llama_error_json(conn_fd, 503, "api_error", "engine unreachable (tokenize)");
        return;
    }
    free(tb.p);
    size_t rlen = 0;
    char *resp = idletoken_llama_http_read_all(&c, &rlen, 16u << 20);
    int status = c.status;
    int cancelled = c.cancelled;
    idletoken_llama_http_close(&c);
    if (cancelled) {
        free(resp);
        return;
    }
    int n = (resp && status == 200) ? llama_tokens_count(resp, rlen) : -1;
    free(resp);
    if (n < 0) {
        llama_error_json(conn_fd, 503, "api_error", "engine tokenize failed");
        return;
    }
    char body[128];
    int bl = snprintf(body, sizeof(body), "{\"tokens\":%d,\"model\":\"%s\"}",
                      n, coord_model()->id);
    idletoken_http_send_json(conn_fd, 200, body, (size_t)bl);
}

/* POST /v1/messages/count_tokens — the templated count, via the same helper
 * the chat relay uses (agreement by construction, see above). */
static void llama_count_tokens_route(int conn_fd, const idletoken_http_req *req) {
    if (llama_gate_ready(conn_fd) != 0) return;
    size_t uplen = 0;
    char *up = idletoken_anthropic_to_openai((const char *)req->body,
                                             req->body_len, 0, g_max_decode,
                                             &uplen);
    if (!up) {
        idletoken_http_send_error(conn_fd, 400, "missing or empty 'messages'/'content'");
        return;
    }
    char err[200];
    int bad = 0;
    int n = llama_prompt_token_count(conn_fd, up, uplen, NULL, &bad, err, sizeof(err));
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

/* How many prompt tokens the engine reused from a prefix it had already
 * computed — the number the platform discounts against (kv-cache-design §6:
 * `cache_hit` / `cached_tokens` in the sealed response).
 *
 * WHICH FIELD, and why not a derived one (measured 2026-08-18 against the
 * pinned engine, raw responses in results/llamacpp-cachehit-probe-20260818.md):
 * the engine publishes the same counter twice — `usage.prompt_tokens_details.
 * cached_tokens` (OpenAI-compatible, always present) and `timings.cache_n`
 * (only when it emits timings at all). Both are slot.n_prompt_tokens_cache.
 * We read the first and fall back to the second. We deliberately do NOT
 * compute it as `prompt_tokens - prompt_n`: that would be a second definition
 * of the same quantity, free to drift from the engine's own.
 *
 * Returns the count, or -1 when the engine reported NEITHER field — which the
 * callers turn into an honest cache_hit:false plus a warning, never into a
 * guess. `prompt_tokens` cannot be mistaken for `prompt_tokens_details` here:
 * extract_int_field requires the closing quote right after the key. */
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
            "reporting cache_hit=false for this and later requests. Prefix "
            "reuse may still be happening; we just cannot see it, and an "
            "invented number would be billed against someone.\n");
}

/* Serving counters, shared with the cluster path's bookkeeping (same fields,
 * same EWMA half-life). tok_per_s comes from the engine's own timings when it
 * reports them. `cached` is llama_cached_prompt_tokens' result (<=0 = no hit). */
static void llama_account(int n_input, int n_output, double tok_per_s,
                          long long t0_ms, int cached) {
    double dt = (double)(now_ms() - t0_ms);
    pthread_mutex_lock(&g_stats_mu);
    g_stats.requests++;
    if (n_input  > 0) g_stats.in_tokens  += (uint64_t)n_input;
    if (n_output > 0) g_stats.out_tokens += (uint64_t)n_output;
    if (cached   > 0) { g_stats.cache_hits++; g_stats.cached_tokens += (uint64_t)cached; }
    g_stats.last_request_at = (long long)time(NULL);
    if (tok_per_s > 0) g_stats.last_tok_per_s = tok_per_s;
    g_stats.service_ms_ewma = g_stats.service_ms_ewma > 0
        ? g_stats.service_ms_ewma * 0.875 + dt * 0.125 : dt;
    pthread_mutex_unlock(&g_stats_mu);
}

/* Time to first token, for the relay paths. Same EWMA and same half-life as the
 * cluster path's (coord_req_finish), so `avg_ttft_ms` means one thing whichever
 * mode produced it.
 *
 * WHY IT HAD TO EXIST (2026-08-19, measured against a live platform —
 * results/platform-seam-20260819.md V1): only the cluster path ever wrote this
 * EWMA, so on the llama.cpp path `avg_ttft_ms` was a constant 0. The agent then
 * omits the field (it refuses to report a zero as a measurement), and the
 * platform's admission test degrades to bounding QUEUEING alone — the TTFT
 * budget that §4.2b is built around silently stopped applying to every
 * llama.cpp provider, which since the 08-14 pivot is all of them. Nothing went
 * red; the budget just stopped being enforced.
 *
 * Callers pass a measurement or nothing. A path that cannot observe first-token
 * time does NOT get to substitute total service time: that is an order of
 * magnitude larger, and it would push the platform from "not bounding TTFT" to
 * "bounding it with a wrong number", which is worse. */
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

/* Non-stream chat: one upstream JSON in, one of OUR response bodies out —
 * the exact shapes coord_req_finish builds for the cluster path, model field
 * from coord_model() (G_API_MODELS claim 1). */
static void llama_chat_nonstream(int conn_fd, int is_anthropic,
                                 const char *up, size_t uplen,
                                 int n_input, uint64_t req_id, long long t0) {
    idletoken_llama_conn c;
    if (idletoken_llama_http_open_relay(idletoken_llama_endpoint_of(g_llama),
                                        "POST", IDLETOKEN_PATH_OPENAI,
                                        up, uplen, 0, conn_fd, &c) != 0) {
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
    double tps = json_double_field(resp, rlen, "predicted_per_second", 0.0);
    /* Read while `resp` is still alive; reported after it is freed. */
    const double prefill_ms = json_double_field(resp, rlen, "prompt_ms", -1.0);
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

    /* Keep the native phase clocks on the OpenAI reply. Only take the
     * top-level, bounded object from our pinned worker. Never search the
     * generated answer for throughput/timing fields. */
    const char *timing = g_strata.qwen_model ? idletoken_json_obj_get(resp, rlen, "timings") : NULL;
    long tlen = timing && *timing == '{' ? idletoken_json_value_len(timing, resp + rlen) : 0;
    if (tlen <= 0 || tlen > 2048) { timing = ""; tlen = 0; }
    size_t body_cap = clen + rclen + ablen + (size_t)tcalls_len + stop_len + 1152 + (size_t)tlen;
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
                       "\"cache_hit\":%s,\"cached_tokens\":%d%s%.*s}",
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
                      cache_hit ? "true" : "false", cached_n,
                      tlen ? ",\"timings\":" : "", (int)tlen, timing);
    }
    if (bl < 0 || (size_t)bl >= body_cap)
        idletoken_http_send_error(conn_fd, 500, "response too large");
    else
        idletoken_http_send_json(conn_fd, 200, body, (size_t)bl);
    free(body);
    free(ablocks);
    free(resp);
    fprintf(stderr, "coord: chat: generated %d tok (%s relay), stop=%s, "
                    "prefix reuse %d/%d tok\n",
            n_out, idletoken_llama_backend(g_llama), stop_seq ? "stop_sequence" : (eos_stop ? "EOS" : "max_tokens"),
            cached_n, up_in);
    llama_account(up_in, n_out, tps, t0, cached);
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
                              int n_input, uint64_t req_id, long long t0) {
    idletoken_llama_conn c;
    if (idletoken_llama_http_open_relay(idletoken_llama_endpoint_of(g_llama),
                                        "POST", IDLETOKEN_PATH_OPENAI,
                                        up, uplen, 0, conn_fd, &c) != 0) {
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
    llama_stream_tool tools[128] = {{0}};
    int n_deltas = 0, up_in = -1, up_out = -1, cached = -1;
    double tps = 0.0;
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
                    /* Thinking rides in delta frames of its own, ahead of the
                     * answer's. Both are counted: they are output tokens the
                     * caller is billed for either way, and n_deltas is the
                     * fallback output count when no usage frame arrives.
                     *
                     * TTFT therefore starts at the first token of EITHER kind.
                     * That is still "when the caller first sees something" —
                     * thinking is shown, not swallowed — and starting it at the
                     * first answer token instead would report a reasoning
                     * model's whole thinking pass as latency. */
                    if (json_raw_str_span(d, dlen, "reasoning_content", &span, &slen) == 0 &&
                        slen > 0) {
                        llama_stream_span(&s, span, slen, 1);
                        if (n_deltas == 0) llama_account_ttft(t0, now_ms());
                        n_deltas++;
                    }
                    if (json_raw_str_span(d, dlen, "content", &span, &slen) == 0 &&
                        slen > 0) {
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
                        if (*tc != '[' || llama_stream_tools_delta(&s, tc, (size_t)tc_len, tools)) { broke = 1; goto stream_end; }
                        if (n_deltas == 0) llama_account_ttft(t0, now_ms());
                        n_deltas++;
                    }
                    const char *fr;
                    size_t frlen;
                    if (json_raw_str_span(d, dlen, "finish_reason", &fr, &frlen) == 0) {
                        eos_stop = (frlen == 4 && !memcmp(fr, "stop", 4));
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
                    if (json_value_pos(d, dlen, "usage")) {
                        up_in  = extract_int_field(d, dlen, "prompt_tokens", up_in);
                        up_out = extract_int_field(d, dlen, "completion_tokens", up_out);
                        double v = json_double_field(d, dlen, "predicted_per_second", 0.0);
                        if (v > 0) tps = v;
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
    fprintf(stderr, "coord: chat: generated %d tok (%s relay), stop=%s "
                    "(streamed), prefix reuse %d/%d tok\n",
            n_out, idletoken_llama_backend(g_llama), broke ? "decode_failed" :
                   (matched_stop ? "stop_sequence" : (eos_stop ? "EOS" : "max_tokens")),
            cached > 0 ? cached : 0, n_in);
    free(stop_escaped);
    llama_account(n_in, n_out, tps, t0, cached);
}

/* One JSON-escape- and UTF-8-safe chunk of an already-escaped span: never cuts
 * inside a \x / \uXXXX escape sequence or a multibyte code point (sse_emitf
 * frames cap at 4 KiB, so long texts must go out in pieces). */
static size_t esc_chunk_len(const char *esc, size_t len, size_t max) {
    size_t j = 0;
    while (j < len) {
        size_t unit = 1;
        const unsigned char c = (unsigned char)esc[j];
        if (esc[j] == '\\' && j + 1 < len) {
            unit = (esc[j + 1] == 'u' && j + 5 < len) ? 6 : 2;
        } else if ((c & 0xe0) == 0xc0 && j + 1 < len) {
            unit = 2;
        } else if ((c & 0xf0) == 0xe0 && j + 2 < len) {
            unit = 3;
        } else if ((c & 0xf8) == 0xf0 && j + 3 < len) {
            unit = 4;
        }
        if (j + unit > max) break;
        j += unit;
    }
    return j ? j : (len < max ? len : max);
}

static void coord_overflow_stream_reply(int conn_fd, int is_anthropic,
                                        uint64_t req_id,
                                        const idletoken_overflow_reply *rep) {
    idletoken_sse s = {
        .fd = conn_fd,
        .anthropic = is_anthropic,
        .created = (long long)time(NULL),
    };
    snprintf(s.id, sizeof(s.id), "%llu", (unsigned long long)req_id);
    const char *text = rep->text_escaped ? rep->text_escaped : "";
    const size_t text_len = strlen(text);
    /* The borrowed model's thinking, replayed on its own channel exactly as a
     * locally generated one would be — borrowing must not be visible in the
     * shape of the answer. */
    const char *rsn = rep->reasoning_escaped ? rep->reasoning_escaped : "";
    const size_t rsn_len = strlen(rsn);
    if (!rep->tool_calls_json) {
        sse_begin(&s, rep->in_tokens);
        for (size_t i = 0; i < rsn_len && !s.failed; ) {
            const size_t n = esc_chunk_len(rsn + i, rsn_len - i, 2048);
            char frame[2049];
            memcpy(frame, rsn + i, n);
            frame[n] = '\0';
            sse_delta_reasoning(&s, frame);
            i += n;
        }
        for (size_t i = 0; i < text_len && !s.failed; ) {
            const size_t n = esc_chunk_len(text + i, text_len - i, 2048);
            char frame[2049];
            memcpy(frame, text + i, n);
            frame[n] = '\0';
            sse_delta(&s, frame);
            i += n;
        }
        const char *stop_seq = rep->stop_sequence_escaped;
        sse_finish_matched(&s, rep->in_tokens, rep->out_tokens,
                           strcmp(rep->finish_reason, "length") != 0, 0,
                           stop_seq, stop_seq ? strlen(stop_seq) : 0);
        return;
    }

    const size_t tc_len = strlen(rep->tool_calls_json);
    char *msg = (char *)malloc(tc_len + 32);
    if (!msg) {
        idletoken_http_send_error(conn_fd, 500, "borrowed tool reply did not fit");
        return;
    }
    const int ml = snprintf(msg, tc_len + 32, "{\"tool_calls\":%s}",
                            rep->tool_calls_json);
    if (ml <= 0 || (size_t)ml >= tc_len + 32) {
        free(msg);
        idletoken_http_send_error(conn_fd, 500, "borrowed tool reply did not fit");
        return;
    }

    if (is_anthropic) {
        if (idletoken_http_send_sse_head(s.fd) != 0) { free(msg); return; }
        sse_emitf(&s, "message_start",
            "{\"type\":\"message_start\",\"message\":{\"id\":\"msg_idletoken_%s\","
             "\"type\":\"message\",\"role\":\"assistant\",\"model\":\"%s\","
             "\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,"
             "\"usage\":{\"input_tokens\":%d,\"output_tokens\":0}}}",
            s.id, coord_model()->id, rep->in_tokens);
        int idx = 0;
        if (rsn_len > 0) {
            sse_emitf(&s, "content_block_start",
                "{\"type\":\"content_block_start\",\"index\":%d,"
                 "\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}", idx);
            for (size_t i = 0; i < rsn_len && !s.failed; ) {
                size_t n = esc_chunk_len(rsn + i, rsn_len - i, 2048);
                sse_emitf(&s, "content_block_delta",
                    "{\"type\":\"content_block_delta\",\"index\":%d,"
                     "\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"%.*s\"}}",
                    idx, (int)n, rsn + i);
                i += n;
            }
            sse_emitf(&s, "content_block_stop",
                "{\"type\":\"content_block_stop\",\"index\":%d}", idx++);
        }
        if (text_len > 0) {
            sse_emitf(&s, "content_block_start",
                "{\"type\":\"content_block_start\",\"index\":%d,"
                 "\"content_block\":{\"type\":\"text\",\"text\":\"\"}}", idx);
            for (size_t i = 0; i < text_len && !s.failed; ) {
                size_t n = esc_chunk_len(text + i, text_len - i, 2048);
                sse_emitf(&s, "content_block_delta",
                    "{\"type\":\"content_block_delta\",\"index\":%d,"
                     "\"delta\":{\"type\":\"text_delta\",\"text\":\"%.*s\"}}",
                    idx, (int)n, text + i);
                i += n;
            }
            sse_emitf(&s, "content_block_stop",
                "{\"type\":\"content_block_stop\",\"index\":%d}", idx++);
        }
        size_t it = 0;
        idletoken_tool_call tc;
        while (idletoken_oai_next_tool_call(msg, (size_t)ml, &it, &tc)) {
            sse_emitf(&s, "content_block_start",
                "{\"type\":\"content_block_start\",\"index\":%d,"
                 "\"content_block\":{\"type\":\"tool_use\",\"id\":\"%.*s\","
                 "\"name\":\"%.*s\",\"input\":{}}}",
                idx, (int)tc.id_len, tc.id, (int)tc.name_len, tc.name);
            for (size_t i = 0; i < tc.args_len && !s.failed; ) {
                size_t n = esc_chunk_len(tc.args + i, tc.args_len - i, 2048);
                sse_emitf(&s, "content_block_delta",
                    "{\"type\":\"content_block_delta\",\"index\":%d,"
                     "\"delta\":{\"type\":\"input_json_delta\","
                     "\"partial_json\":\"%.*s\"}}",
                    idx, (int)n, tc.args + i);
                i += n;
            }
            sse_emitf(&s, "content_block_stop",
                "{\"type\":\"content_block_stop\",\"index\":%d}", idx++);
        }
        sse_emitf(&s, "message_delta",
            "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\","
             "\"stop_sequence\":null},\"usage\":{\"output_tokens\":%d},"
             "\"cache_hit\":false,\"cached_tokens\":0}", rep->out_tokens);
        sse_emitf(&s, "message_stop", "{\"type\":\"message_stop\"}");
    } else {
        sse_begin(&s, rep->in_tokens);
        for (size_t i = 0; i < rsn_len && !s.failed; ) {
            size_t n = esc_chunk_len(rsn + i, rsn_len - i, 2048);
            char frame[2049];
            memcpy(frame, rsn + i, n);
            frame[n] = '\0';
            sse_delta_reasoning(&s, frame);
            i += n;
        }
        for (size_t i = 0; i < text_len && !s.failed; ) {
            size_t n = esc_chunk_len(text + i, text_len - i, 2048);
            char frame[2049];
            memcpy(frame, text + i, n);
            frame[n] = '\0';
            sse_delta(&s, frame);
            i += n;
        }
        size_t it = 0;
        idletoken_tool_call tc;
        int call_idx = 0;
        while (idletoken_oai_next_tool_call(msg, (size_t)ml, &it, &tc)) {
            sse_emitf(&s, NULL,
                "{\"id\":\"chatcmpl_idletoken_%s\",\"object\":\"chat.completion.chunk\","
                 "\"created\":%lld,\"model\":\"%s\",\"choices\":[{\"index\":0,"
                 "\"delta\":{\"tool_calls\":[{\"index\":%d,\"id\":\"%.*s\","
                 "\"type\":\"function\",\"function\":{\"name\":\"%.*s\","
                 "\"arguments\":\"\"}}]},\"finish_reason\":null}]}",
                s.id, s.created, coord_model()->id, call_idx,
                (int)tc.id_len, tc.id, (int)tc.name_len, tc.name);
            for (size_t i = 0; i < tc.args_len && !s.failed; ) {
                size_t n = esc_chunk_len(tc.args + i, tc.args_len - i, 2048);
                sse_emitf(&s, NULL,
                    "{\"id\":\"chatcmpl_idletoken_%s\",\"object\":\"chat.completion.chunk\","
                     "\"created\":%lld,\"model\":\"%s\",\"choices\":[{\"index\":0,"
                     "\"delta\":{\"tool_calls\":[{\"index\":%d,\"function\":{"
                     "\"arguments\":\"%.*s\"}}]},\"finish_reason\":null}]}",
                    s.id, s.created, coord_model()->id, call_idx,
                    (int)n, tc.args + i);
                i += n;
            }
            call_idx++;
        }
        sse_emitf(&s, NULL,
            "{\"id\":\"chatcmpl_idletoken_%s\",\"object\":\"chat.completion.chunk\","
             "\"created\":%lld,\"model\":\"%s\",\"choices\":[{\"index\":0,"
             "\"delta\":{},\"finish_reason\":\"tool_calls\"}],"
             "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,"
             "\"total_tokens\":%d},\"cache_hit\":false,\"cached_tokens\":0}",
            s.id, s.created, coord_model()->id, rep->in_tokens, rep->out_tokens,
            rep->in_tokens + rep->out_tokens);
        sse_emitf(&s, NULL, "[DONE]");
    }
    free(msg);
}

/* This helper never consumes a capability, admits a request, or records
 * usage. After a backend change rebuild the defaults from the original
 * request, just as a fresh llama.cpp launch would, before the only dispatch. */
static char *llama_prepare_chat(int conn_fd, const idletoken_http_req *req,
                                int is_anthropic, int want_stream,
                                size_t *length, int *input, int *needs_llama) {
    if (llama_gate_ready(conn_fd) != 0) return NULL;
    size_t uplen = 0;
    char *up;
    if (is_anthropic) {
        size_t alen = 0;
        char *aup = idletoken_anthropic_to_openai((const char *)req->body,
                                                  req->body_len,
                                                  want_stream,
                                                  g_max_decode, &alen);
        /* What the translation returns IS an OpenAI body, so it takes the same
         * engine-side injections — the thinking budget above in particular.
         * Without this second pass the Anthropic face would be the one place
         * where thinking can still eat the whole answer, and that face is
         * Claude Code. Stream options and max_tokens are already baked in by
         * the translation, and both injections skip a key that is present, so
         * the pass adds exactly the budget. */
        up = aup ? llama_openai_upstream_body(aup, alen, 0, 0, &uplen) : NULL;
        free(aup);
    } else {
        /* Same demotion rule the Anthropic translation applies: templates
         * accept a system/developer role only in position 0 and RAISE on any
         * later one, which the engine wraps in HTTP 500 — so one such request
         * used to read as a broken node all the way up to the platform
         * (2026-08-24: a phone client's connection test cooled down every
         * provider of the model). */
        size_t dlen = 0;
        char *demoted = idletoken_openai_demote_system((const char *)req->body,
                                                       req->body_len, &dlen);
        if (demoted)
            fprintf(stderr, "coord: chat: demoted non-leading system/developer "
                            "role(s) to user (OpenAI face)\n");
        up = llama_openai_upstream_body(demoted ? demoted
                                                : (const char *)req->body,
                                        demoted ? dlen : req->body_len,
                                        want_stream,
                                        0, &uplen);
        free(demoted);
    }
    if (!up) {
        idletoken_http_send_error(conn_fd, 400,
                                  is_anthropic ? "missing or empty 'messages'/'content'"
                                               : "missing or malformed JSON body");
        return NULL;
    }
    /* Prompt cost through the engine's own template + tokenizer. This line is
     * scraped by gate G_API_MODELS (claim 2); count_tokens answers from the
     * same helper, so the two numbers cannot drift apart. The prompt's TEXT is
     * deliberately not logged (same invariant as the cluster path). */
    char terr[200];
    int bad = 0;
    int n_input = llama_prompt_token_count(conn_fd, up, uplen, needs_llama, &bad, terr, sizeof(terr));
    if (n_input == -2) {
        free(up);
        return NULL;
    }
    if (n_input < 0) {
        llama_error_json(conn_fd, bad ? 400 : 503, "api_error", terr);
        free(up);
        return NULL;
    }
    *length = uplen;
    *input = n_input;
    return up;
}

/* The chat entry point for llamacpp mode (both faces, both stream modes).
 *
 * `origin` and `hops_in` are carried in for the admission point below: this is
 * the only place on this path where the request has been parsed and where its
 * provenance can still be read, and together they decide whether a full machine
 * may borrow another one. They are passed rather than re-derived because the
 * capability that produced `origin` has already been SPENT upstream — deriving
 * it a second time here would either fail (it is single-use) or require a
 * second, un-spent check, which is how a capability ends up being verified
 * twice and consumed never. */
static void llama_chat_route(int conn_fd, const idletoken_http_req *req,
                             int is_anthropic, int want_stream,
                             idletoken_origin origin, int hops_in) {
    const int can_switch = g_strata.bin && !g_strata.required;
    if (can_switch) pthread_rwlock_rdlock(&g_backend_lock);
    const int on_strata = can_switch &&
        !strcmp(idletoken_llama_backend(g_llama), "strata-glimmer");
    size_t uplen = 0;
    int n_input = 0, needs_llama = 0;
    char *up = llama_prepare_chat(conn_fd, req, is_anthropic, want_stream,
                                  &uplen, &n_input, on_strata ? &needs_llama : NULL);
    if (can_switch) pthread_rwlock_unlock(&g_backend_lock);
    if (!up) return;
    if (prompt_excerpt_log_on() && origin == IDLETOKEN_ORIGIN_LOCAL) {
        /* Opt-in debugging excerpt, ATTRIBUTED-LOCAL requests only. The test
         * used to be `!from_platform`, i.e. "the sender did not say it was the
         * platform" — which an agent that stripped its header could defeat,
         * printing a stranger's prompt into this machine's log. It now takes
         * the positive answer only: unattributed and platform-claimed requests
         * are both excluded, and --shared switches the whole thing off at
         * startup (see g_prompt_excerpt_log). `up` is our own serialization,
         * so the first "content" really is the first message's text. */
        char ex[41];
        size_t k = 0;
        const char *c = up, *end = up + uplen;
        while (c + 11 <= end && memcmp(c, "\"content\":\"", 11) != 0) c++;
        if (c + 11 <= end) {
            for (c += 11; c < end && *c != '"' && k < 40; c++) ex[k++] = *c;
        }
        ex[k] = '\0';
        fprintf(stderr, "coord: chat: tokenized %d-tok prompt (llama.cpp relay) text=%s%s\n",
                n_input, ex, (k == 40) ? "..." : "");
    } else {
        fprintf(stderr, "coord: chat: tokenized %d-tok prompt (%s relay)\n",
                n_input, idletoken_llama_backend(g_llama));
    }
    /* Admission. Taken AFTER tokenizing on purpose: the token count is what
     * tells a client its request was too long for this machine. Capacity itself
     * is never an error: a busy request remains here until local or shared
     * compute completes it, or until its client disconnects. */
    int queued_for_local = 0;
    while (infer_gate_try_acquire() != 0) {
        if (!queued_for_local) {
            infer_gate_waiter_add();
            queued_for_local = 1;
            fprintf(stderr, "coord: llama-relay: local slot busy — request queued; "
                            "shared compute will be retried until it or the local "
                            "slot completes the request\n");
        }
        if (idletoken_peer_closed(conn_fd)) {
            infer_gate_waiter_remove();
            free(up);
            return;
        }
        pthread_mutex_lock(&g_stats_mu);
        double svc = g_stats.service_ms_ewma > 0 ? g_stats.service_ms_ewma : 1000.0;
        pthread_mutex_unlock(&g_stats_mu);
        int active = 1, waiting = 0;
        infer_gate_snapshot(&active, &waiting, NULL, NULL);
        /* What this request would wait if it stayed local: the active work and
         * anyone already ahead of it, not a configured queue ceiling. */
        int ahead = active + waiting;
        if (ahead < 1) ahead = 1;
        long long est = (long long)(svc * (double)ahead);
        fprintf(stderr, "coord: llama-relay: all %d local slot(s) busy; "
                        "estimated local wait %lldms\n", g_llama_slots, est);
        /* Shared compute is attempted only while every local slot is busy.
         * Platform-origin work remains non-forwardable in should_forward(); a
         * local request keeps both options alive until one completes it. */
        const char *why = "off";
        if (!strata_local_only() &&
            idletoken_overflow_should_forward(origin, want_stream, est, hops_in, &why)) {
            if (coord_overflow_relay(conn_fd, req, is_anthropic, want_stream,
                                     coord_next_req_id(), hops_in,
                                     up, uplen) == 0) {
                infer_gate_waiter_remove();
                free(up);
                return;
            }
            /* A failed marketplace attempt is not a client failure.  Recheck
             * the local slot, then try the platform again while this request
             * remains connected. */
        } else if (idletoken_overflow_enabled()) {
            fprintf(stderr, "coord: overflow: not forwarding — %s\n", why);
        }
        /* Avoid a hot loop when overflow is disabled, unreachable, or refuses
         * this attempt.  The client socket is checked every 250 ms so Stop is
         * still prompt while capacity waiting itself has no timeout. */
        for (int pause = 0; pause < 4; pause++) {
            if (idletoken_peer_closed(conn_fd)) {
                infer_gate_waiter_remove();
                free(up);
                return;
            }
#ifdef _WIN32
            Sleep(250);
#else
            struct timespec nap = { 0, 250000000L };
            nanosleep(&nap, NULL);
#endif
        }
    }
    if (queued_for_local) infer_gate_waiter_remove();
    /* No switch before admission: the existing overflow policy may have
     * answered the request, and no switch can preempt another stream. */
    if (on_strata) {
        if (needs_llama && !strcmp(idletoken_llama_backend(g_llama), "strata-glimmer")) {
            pthread_rwlock_wrlock(&g_backend_lock);
            int ok = !idletoken_peer_closed(conn_fd) && idletoken_llama_use_backup(g_llama) == 0;
            pthread_rwlock_unlock(&g_backend_lock);
            if (!ok) {
                infer_gate_release();
                free(up);
                llama_error_json(conn_fd, 503, "api_error", "llama.cpp fallback unavailable");
                return;
            }
        }
        /* Another admitted request may have switched while ours waited.
         * Re-apply the original defaults and count the actual final template. */
        if (strcmp(idletoken_llama_backend(g_llama), "strata-glimmer")) {
            free(up);
            up = llama_prepare_chat(conn_fd, req, is_anthropic, want_stream,
                                    &uplen, &n_input, NULL);
            if (!up) { infer_gate_release(); return; }
        }
        if (idletoken_peer_closed(conn_fd)) {
            infer_gate_release();
            free(up);
            return;
        }
    }
    const long long t0 = now_ms();
    const uint64_t req_id = coord_next_req_id();
    if (want_stream)
        llama_chat_stream(conn_fd, is_anthropic, up, uplen, n_input, req_id, t0);
    else
        llama_chat_nonstream(conn_fd, is_anthropic, up, uplen, n_input, req_id, t0);
    infer_gate_release();
    free(up);
}

/* ===== end llama.cpp relay ================================================ */

/* --api-token check for the inference endpoints. Returns 1 when the request
 * may proceed. /health and /idletoken/v1/cluster/status are exempt by the caller —
 * the client and pairing peers poll them before any token reaches them. */
/* Is this request from an API client rather than from a web page?
 *
 * The API listens on 127.0.0.1 only, so "the network" cannot reach it. One
 * attacker still can: a page in the browser you are already using. Its
 * JavaScript may POST to http://127.0.0.1:8000 — the coordinator sends no CORS
 * headers, so the page cannot READ the answer, but a blind request is enough to
 * burn GPU time and, once sharing is on, credits.
 *
 * `Origin` is what separates the two. A browser sets it on every cross-origin
 * request and cannot be talked out of it; an API client — curl, Claude Code,
 * Codex, any SDK, our own client (which reaches the coordinator through Rust,
 * not the webview) — never sends one. So refusing requests that carry it costs
 * a real user exactly nothing, and it is the whole reason the local API no
 * longer demands a token: this targets the one attacker the token actually
 * stopped, without asking anybody to copy a key into three config files.
 *
 * ⚠ It is CSRF protection, not authentication. It does not pretend to stop a
 * program running on this machine — nothing at this layer can, since such a
 * program can read the settings file, the platform JWT and the overflow key.
 * Platform spending is bounded by the account balance; an operator may add an
 * explicit coordinator cap or per-key cap as a stop-loss.
 *
 * IDLETOKEN_API_ALLOW_ORIGIN=1 turns it off for anyone genuinely building a
 * browser UI against this API; it prints on startup, because a machine that
 * accepts browser-driven inference should say so out loud. */
static int api_origin_ok(const idletoken_http_req *req) {
    char hv[512];
    if (idletoken_http_header_get(req, "origin", hv, sizeof hv) != 0)
        return 1;                         /* no Origin — not a browser */
    if (!hv[0]) return 1;                 /* present but empty: same thing */
    const char *allow = getenv("IDLETOKEN_API_ALLOW_ORIGIN");
    return (allow && !strcmp(allow, "1")) ? 1 : 0;
}

static int api_token_ok(const idletoken_http_req *req, const char *api_token) {
    if (!api_token || !api_token[0]) return 1;   /* no token configured */
    char hv[512];
    if (idletoken_http_header_get(req, "authorization", hv, sizeof hv) == 0 &&
        idletoken_http_auth_value_matches(hv, api_token))
        return 1;
    if (idletoken_http_header_get(req, "x-api-key", hv, sizeof hv) == 0 &&
        strcmp(hv, api_token) == 0)
        return 1;
    return 0;
}

/* Drive a tokenize→prefill→decode→detokenize round through the cluster.
 *
 * `coord_engine` is a CPU-mode ds4_engine opened by main() once at startup;
 * it owns the tokenizer + chat template + vocab.
 *
 * Flow:
 *   1) Encode the user prompt into token IDs with `ds4_encode_chat_prompt`.
 *   2) For each prompt token, drive one cluster decode step (slow per-token
 *      "prefill" — chunked prefill is a TODO).
 *   3) Decode loop: feed previous sampled token, sample new one, accumulate;
 *      stop at EOS or `max_tokens`.
 *   4) Detokenize the accumulated tokens, splat into the response JSON. */

/* Everything an inference request needs **from the decode phase onwards**.
 *
 * Extracting it is the first step of E3 (PP micro-batching). Today it is still
 * called inline and the execution order is identical to before the refactor;
 * what changed is that "the state of one request" is now **an object that can be
 * put down and picked back up**, instead of forty locals scattered through the
 * 670-line straight line that was handle_http_request. The E3.3 executor has to
 * hold K such objects at once and interleave sends and receives between them to
 * fill the PP pipeline bubbles.
 *
 * Lifetime: the caller constructs it on the stack and fills in the fields;
 * coord_req_decode_and_reply() owns **all** cleanup (freeing prompt, http_body
 * and generated, and sending the HTTP response). */
typedef struct {
    /* --- Connection and response shape --- */
    int        conn_fd;
    int        is_anthropic;
    int        want_stream;
    uint64_t   req_id;
    idletoken_sse sse;
    /* The stream was already opened by the prefill stage (head + preamble sent,
     * keepalives running), so coord_req_begin must not open it a second time —
     * a second HTTP head mid-stream is garbage on the wire. */
    int        sse_started;

    /* --- Sequence slot (the ledger behind KV prefix reuse) --- */
    int            sel;            /* index into g_slots */
    coord_kv_slot *hs;             /* = &g_slots[sel] */
    uint8_t        seq_id;
    int            cache_hit;
    uint32_t       cached_tokens;
    uint32_t       hist_base_this;

    /* --- Inputs (this struct owns and frees them all) --- */
    ds4_tokens prompt;
    uint8_t   *http_body;          /* the type of idletoken_http_req.body */

    /* --- Decode progress --- */
    int  max_tokens;
    int *generated;
    int  n_generated;
    int  n_fed;                    /* generated tokens actually fed back into the KV */
    int  decode_failed;
    int  client_gone;              /* peer hung up mid-generation (see below) */
    int  next_token;
    int  eos;
    int      await_logits;         /* INFER_BEGIN sent, logits not back yet */
    uint64_t step_req_id;          /* this step's request_id, used to claim LOGITS */

    /* --- Accumulated output ---
     * Heap, grown on demand. This used to be `char text_out[4096]` with the
     * append silently skipped once full: the non-stream body was cut off
     * mid-sentence while finish_reason still said "stop" and completion_tokens
     * still reported every token — a truncation the caller cannot detect, which
     * is precisely what the decode_failed path below exists to avoid. It was
     * always reachable (4096 BYTES is roughly 1-1.5k tokens, well under the old
     * 4096-token ceiling); with --max-decode 0 it is the common case. */
    char  *text_out;
    size_t text_len;
    size_t text_cap;
    char   carry[8];               /* incomplete trailing UTF-8 bytes held across frames */
    size_t carry_len;

    struct timespec decode_t0;
    long long       exec_start_ms;  /* when execution of this request began (intake queueing excluded) */
    long long       ttft_ms;        /* start of execution -> first token, see g_stats.ttft_ms_ewma */
    long long       admit_ms;      /* when it entered the executor, for the service-time EWMA */
    long long       queued_ms;     /* how long it waited in the intake queue */
} coord_req;

/* The cluster-side execution environment: shared by every request and passed to
 * the decoder alongside the request. */
typedef struct {
    idletoken_worker_info *ws;
    int                 n;
    uint8_t            *lbuf;
    size_t              lbuf_cap;
    uint32_t           *running_pos;
    ds4_engine         *engine;
    ds4x_tokenizer     *xtok;
    uint32_t            ctx_size;
} coord_exec;

/* Decode a request whose prefill is done all the way through, and reply. This is
 * equivalent to steps 3 through 6 of handle_http_request before the refactor,
 * structurally identical -- it just operates on r-> instead of locals. */
/* E3.2: the decode phase is split into four pump functions -- begin,
 * step_send, step_recv, finish. Today coord_req_decode_and_reply() drives them
 * inline in the order begin -> (send, recv)* -> finish, behaving exactly as E3.1
 * did; the E3.3 executor will instead pump send for K requests in turn, then
 * pump recv for them in turn.
 *
 * State machine (r->await_logits is the only phase bit):
 *   step_send: emit the current token's text -> check stop conditions -> send
 *              the next step's INFER_BEGIN, set await=1
 *   step_recv: receive logits -> take the argmax -> advance pos/n_fed/next_token,
 *              set await=0
 * step_send returns 0 = sent and awaiting, 1 = this request is done decoding
 * (nothing pending), -1 = error. */
static int coord_req_begin(coord_req *r, const coord_exec *x) {
    if (!r->sse_started) {
        r->sse = (idletoken_sse){ .fd = r->conn_fd, .anthropic = r->is_anthropic };
        snprintf(r->sse.id, sizeof(r->sse.id), "%llu", (unsigned long long)r->req_id);
        r->sse.created = (long long)time(NULL);
        if (r->want_stream) sse_begin(&r->sse, r->prompt.len);
    }

    r->eos = coord_tok_eos(x->engine, x->xtok);
    /* Clamp against remaining context once more: the prompt already occupies up
     * to pos, and decode must not push the KV past ctx. */
    {
        int headroom = (int)x->ctx_size - (int)*x->running_pos - 4;  /* keep 4 in reserve */
        if (headroom < 1) headroom = 1;
        if (r->max_tokens > headroom) {
            fprintf(stderr, "coord: chat: max_tokens capped to ctx headroom %d (pos=%u ctx=%u)\n",
                    headroom, *x->running_pos, x->ctx_size);
            r->max_tokens = headroom;
        }
    }
    r->generated = malloc(sizeof(int) * (size_t)r->max_tokens);
    if (!r->generated) {
        /* This path **cleans up after itself** (reply, free, release the slot);
         * on a non-zero return the caller must not touch r again. */
        r->hs->in_flight = 0;
        /* Once the stream is open the HTTP status is already 200 and can no
         * longer be changed; the only place left to tell the truth is the
         * stream itself. */
        if (r->want_stream && r->sse_started) {
            sse_error(&r->sse, "out of memory");
            sse_finish(&r->sse, r->prompt.len, 0, 0, 0);
        } else {
            idletoken_http_send_error(r->conn_fd, 500, "oom");
        }
        ds4_tokens_free(&r->prompt);
        free(r->http_body);
        return -1;
    }
    clock_gettime(CLOCK_MONOTONIC, &r->decode_t0);
    /* By this point prefill has run and the first token is already in
     * r->next_token (the argmax of prefill's last chunk), so this moment is where
     * TTFT ends. */
    if (r->exec_start_ms > 0) r->ttft_ms = now_ms() - r->exec_start_ms;
    return 0;
}

/* Append decoded text to r->text_out, growing it. Keeps room for the NUL that
 * coord_req_finish writes. Returns 0, or -1 on OOM (caller must fail the
 * request rather than continue with a short buffer). */
static int coord_text_append(coord_req *r, const char *s, size_t n) {
    if (r->text_len + n + 1 > r->text_cap) {
        size_t cap = r->text_cap ? r->text_cap : 4096;
        while (cap < r->text_len + n + 1) cap *= 2;
        char *p = realloc(r->text_out, cap);
        if (!p) return -1;
        r->text_out = p;
        r->text_cap = cap;
    }
    memcpy(r->text_out + r->text_len, s, n);
    r->text_len += n;
    return 0;
}

/* Returns 0 = sent and awaiting, 1 = decoding finished, -1 = error (errors take
 * the same cleanup path as 1). */
static int coord_req_step_send(coord_req *r, const coord_exec *x) {
    if (r->n_generated >= r->max_tokens) return 1;
    {
        r->generated[r->n_generated++] = r->next_token;
        if (r->next_token != r->eos) {
            char tbuf[512];
            size_t tlen = coord_tok_text(x->engine, x->xtok, r->next_token, tbuf, sizeof(tbuf));
            char *t = tlen ? tbuf : NULL;
            if (t) {
                if (coord_text_append(r, t, tlen) != 0) {
                    /* Out of memory. Loud, not silent: the reply would be short
                     * by exactly this token and nothing downstream could tell. */
                    r->decode_failed = 1;
                    return 1;
                }
                if (r->want_stream && !r->sse.failed) {
                    char work[512];
                    if (r->carry_len + tlen <= sizeof(work)) {
                        memcpy(work, r->carry, r->carry_len);
                        memcpy(work + r->carry_len, t, tlen);
                        size_t wl = r->carry_len + tlen;
                        size_t comp = utf8_complete_len(work, wl);
                        /* 6x the 512-byte token cap: every byte can escape to
                         * \u00XX, and the escaper truncates rather than fails. */
                        char esc[3200];
                        json_escape_text(esc, sizeof(esc), work, comp);
                        sse_delta(&r->sse, esc);
                        r->carry_len = wl - comp;   /* ≤ 3 bytes by construction */
                        if (r->carry_len > sizeof(r->carry)) r->carry_len = 0;
                        memcpy(r->carry, work + comp, r->carry_len);
                    } else {
                        /* Pathologically long token text: flush carry, then
                         * the token as-is (escaper truncates at its cap). */
                        /* 6x the 512-byte token cap: every byte can escape to
                         * \u00XX, and the escaper truncates rather than fails. */
                        char esc[3200];
                        if (r->carry_len > 0) {
                            json_escape_text(esc, sizeof(esc), r->carry, r->carry_len);
                            sse_delta(&r->sse, esc);
                            r->carry_len = 0;
                        }
                        json_escape_text(esc, sizeof(esc), t, tlen);
                        sse_delta(&r->sse, esc);
                    }
                }
                /* no free: coord_tok_text copied into tbuf and already freed
                 * the backend's heap buffer. */
            }
        }
    }
    if (r->next_token == r->eos) return 1;
    if (r->n_generated >= r->max_tokens) return 1;
    if (r->want_stream && r->sse.failed) return 1;   /* client hung up: stop decoding */
    /* Same question for the non-stream path, which writes nothing until the end
     * and so cannot learn it from a failed send. Probed every 32 tokens rather
     * than every one: a select() per token is pure overhead next to a PP round
     * trip, and 32 tokens is a couple of seconds of waste at worst. */
    if (!r->want_stream && (r->n_generated & 31) == 0 && idletoken_peer_closed(r->conn_fd)) {
        r->client_gone = 1;
        return 1;
    }
    /* This step's req_id must be **unique**: the executor claims results by the
     * request_id echoed in the LOGITS header, and a collision would hand A's
     * token to B. */
    r->step_req_id = r->req_id ^ (uint64_t)(r->prompt.len + r->n_generated);
    if (coord_round_send(x->ws, x->n, r->step_req_id, r->hs->pos,
                         &(uint32_t){ (uint32_t)r->next_token }, 1,
                         0, r->seq_id) != 0) {
        r->decode_failed = 1;
        return 1;
    }
    r->await_logits = 1;
    return 0;
}

/* Apply already-received logits to a request (receiving them is not part of
 * this). The concurrent executor claims by request_id first and then calls this;
 * the serial driver goes through step_recv below. */
static void coord_req_apply_logits(coord_req *r, uint32_t out_tok) {
    r->await_logits = 0;
    r->hs->pos++;
    r->n_fed++;
    r->next_token = (int)out_tok;
}

/* Receive this request's logits for this step and advance. Returns 0 to
 * continue, -1 on error (the caller moves to cleanup). */
static int coord_req_step_recv(coord_req *r, const coord_exec *x) {
    uint32_t out_tok = 0;
    uint64_t got_req = 0;
    if (coord_round_recv(x->ws, x->n, x->lbuf, x->lbuf_cap, &out_tok, &got_req) != 0) {
        r->decode_failed = 1;
        r->await_logits = 0;
        return -1;
    }
    /* Under the serial driver this always holds -- there is only one request in
     * hand. */
    if (got_req != r->step_req_id) {
        fprintf(stderr, "coord: LOGITS req_id mismatch (expected %llu, got %llu)\n",
                (unsigned long long)r->step_req_id, (unsigned long long)got_req);
        r->decode_failed = 1;
        r->await_logits = 0;
        return -1;
    }
    coord_req_apply_logits(r, out_tok);
    return 0;
}

static void coord_req_finish(coord_req *r, const coord_exec *x) {
    /* Update the KV history (the ledger behind prefix reuse): it is only
     * trustworthy if everything succeeded. On a hit we keep the old prefix and
     * append this round's new tokens; on a miss we start a fresh ledger from this
     * prompt (base = where prefill started). */
    if (r->decode_failed) {
        kv_slot_reset(r->sel);
    } else {
        if (!r->cache_hit) {
            kv_slot_reset(r->sel);
            r->hs->base = r->hist_base_this;
            r->hs->valid = 1;
        }
        int hist_ok = 1;
        for (int hi2 = (int)r->cached_tokens; hi2 < r->prompt.len && hist_ok; hi2++)
            hist_ok = kv_hist_push_slot(r->sel, (uint32_t)r->prompt.v[hi2]) == 0;
        for (int gi = 0; gi < r->n_fed && hist_ok; gi++)
            hist_ok = kv_hist_push_slot(r->sel, (uint32_t)r->generated[gi]) == 0;
        if (!hist_ok) kv_slot_reset(r->sel);  /* OOM: rather not reuse at all */
    }
    /* Release the slot -- necessarily **after** the history is written back, or
     * another request could select this slot and start extending it before we
     * have finished writing the ledger. */
    r->hs->in_flight = 0;
    /* Legacy out-parameter: keeps the "cursor of the most recently used slot"
     * semantics, for the logs and warmup to hook into. */
    *x->running_pos = r->hs->pos;
    if (r->text_out) r->text_out[r->text_len] = 0;   /* NULL when nothing decoded */
    if (r->want_stream && r->carry_len > 0 && !r->sse.failed) {
        /* Generation ended mid-UTF-8-char: emit the tail bytes anyway for
         * parity with the non-stream body, which also carries them. */
        char esc[64];
        json_escape_text(esc, sizeof(esc), r->carry, r->carry_len);
        sse_delta(&r->sse, esc);
    }
    int stop_reason_eos = (r->n_generated > 0 && r->generated[r->n_generated - 1] == r->eos);

    /* Machine-readable id trace: the E4 oracle (scripts/run_single_infer.sh)
     * compares this greedy sequence against single-node ds4 --dump-logprobs. */
    fprintf(stderr, "coord: chat: generated_ids:");
    for (int i = 0; i < r->n_generated; i++) fprintf(stderr, " %d", r->generated[i]);
    fprintf(stderr, "\n");
    /* The stop reason has to be able to say "it broke". There used to be only
     * EOS and max_tokens, so **every failure path was reported as max_tokens**:
     * in a concurrency test one request generated 2 tokens and still returned
     * HTTP 200 with finish_reason=length, leaving the client unable to tell "the
     * model finished" from "it broke partway". For an OpenAI/Anthropic-compatible
     * API that is fatal -- downstreams like Claude Code would treat a truncated
     * answer as the final one. */
    const char *stop_why = r->decode_failed ? "decode_failed"
                         : r->client_gone   ? "client_gone"
                         : (stop_reason_eos ? "EOS" : "max_tokens");
    fprintf(stderr, "coord: chat: generated %d tok (%zu B text), stop=%s%s\n",
            r->n_generated, r->text_len, stop_why,
            r->want_stream ? " (streamed)" : "");

    int n_input = r->prompt.len;
    int n_output = stop_reason_eos ? r->n_generated - 1 : r->n_generated;

    /* Serving counters (GET /idletoken/v1/stats). Decode throughput excludes prefill:
     * the loop ran n_generated-1 decode steps after the prefill's sample. */
    {
        struct timespec decode_t1;
        clock_gettime(CLOCK_MONOTONIC, &decode_t1);
        double decode_s = (double)(decode_t1.tv_sec - r->decode_t0.tv_sec) +
                          (double)(decode_t1.tv_nsec - r->decode_t0.tv_nsec) / 1e9;
        g_stats.requests++;
        g_stats.in_tokens  += (uint64_t)(n_input > 0 ? n_input : 0);
        g_stats.out_tokens += (uint64_t)(n_output > 0 ? n_output : 0);
        if (r->cache_hit) { g_stats.cache_hits++; g_stats.cached_tokens += r->cached_tokens; }
        g_stats.last_request_at = (long long)time(NULL);
        if (decode_s > 0.001 && r->n_generated > 1)
            g_stats.last_tok_per_s = (double)(r->n_generated - 1) / decode_s;
        if (r->ttft_ms > 0) {
            const double tt = (double)r->ttft_ms;
            g_stats.ttft_ms_ewma = g_stats.ttft_ms_ewma > 0
                ? g_stats.ttft_ms_ewma * 0.875 + tt * 0.125 : tt;   /* half-life of 8 requests, same as service time */
        }
    }

    /* 4. Streaming: trailer frames (usage + stop + [DONE]/message_stop) and
     *    done — the deltas already went out token by token. */
    if (r->want_stream) {
        /* Streaming has already sent the deltas and the status code can no
         * longer change; at least make the trailer tell the truth, and leave a
         * trace in the server log (stop_why above). */
        if (r->decode_failed) sse_error(&r->sse, "decode failed mid-generation");
        sse_finish(&r->sse, n_input, n_output, stop_reason_eos,
                   r->cache_hit ? (int)r->cached_tokens : 0);
        free(r->generated);
        free(r->text_out);
        ds4_tokens_free(&r->prompt);
        free(r->http_body);
        return;
    }

    /* A failed generation must not masquerade as a normal completion. Better to
     * give the caller an explicit error than to ship truncated content with
     * finish_reason=length -- the caller has **no way whatsoever** to detect the
     * latter. (The streaming path has already returned above: its deltas are out,
     * see the handling in sse_finish.) */
    if (r->decode_failed) {
        idletoken_http_send_error(r->conn_fd, 500, "decode failed mid-generation");
        free(r->generated);
        free(r->text_out);
        ds4_tokens_free(&r->prompt);
        free(r->http_body);
        return;
    }

    /* 5. Non-stream: escape the accumulated text for JSON embedding.
     * Heap-sized from the actual text, for the same reason text_out is: the
     * fixed 8 KiB buffer truncated silently (json_escape_text just stops), so a
     * long reply -- or a short one full of quotes and newlines, which escape to
     * 2 bytes each -- came back cut off with finish_reason=stop. Worst case is
     * 6 bytes out per byte in (\u00XX for control chars), plus the NUL. */
    size_t json_cap = r->text_len * 6 + 8;
    char *json_text = malloc(json_cap);
    if (!json_text) {
        idletoken_http_send_error(r->conn_fd, 500, "out of memory building the response");
        free(r->generated);
        free(r->text_out);
        ds4_tokens_free(&r->prompt);
        free(r->http_body);
        return;
    }
    json_escape_text(json_text, json_cap, r->text_out, r->text_len);

    /* 6. Build response JSON. The envelope (ids, model name, usage) is well
     * under 1 KiB; 4 KiB of headroom over the escaped text is generous. */
    size_t body_cap = json_cap + 4096;
    char *body = malloc(body_cap);
    if (!body) {
        idletoken_http_send_error(r->conn_fd, 500, "out of memory building the response");
        free(json_text);
        free(r->generated);
        free(r->text_out);
        ds4_tokens_free(&r->prompt);
        free(r->http_body);
        return;
    }
    int bl;
    if (r->is_anthropic) {
        bl = snprintf(body, body_cap,
                      "{\"id\":\"msg_idletoken_%llu\","
                       "\"type\":\"message\","
                       "\"role\":\"assistant\","
                       "\"model\":\"%s\","
                       "\"content\":[{\"type\":\"text\",\"text\":\"%s\"}],"
                       "\"stop_reason\":\"%s\","
                       "\"usage\":{\"input_tokens\":%d,\"output_tokens\":%d},"
                       "\"cache_hit\":%s,\"cached_tokens\":%u}",
                      (unsigned long long)r->req_id, coord_model()->id, json_text,
                      stop_reason_eos ? "end_turn" : "max_tokens",
                      n_input, n_output,
                      r->cache_hit ? "true" : "false", r->cached_tokens);
    } else {
        bl = snprintf(body, body_cap,
                      "{\"id\":\"chatcmpl_idletoken_%llu\","
                       "\"object\":\"chat.completion\","
                       "\"created\":%lld,"
                       "\"model\":\"%s\","
                       "\"choices\":[{\"index\":0,"
                                      "\"message\":{\"role\":\"assistant\","
                                                    "\"content\":\"%s\"},"
                                      "\"finish_reason\":\"%s\"}],"
                       "\"usage\":{\"prompt_tokens\":%d,"
                                   "\"completion_tokens\":%d,"
                                   "\"total_tokens\":%d},"
                       "\"cache_hit\":%s,\"cached_tokens\":%u}",
                      (unsigned long long)r->req_id, (long long)time(NULL),
                      coord_model()->id, json_text,
                      stop_reason_eos ? "stop" : "length",
                      n_input, n_output, n_input + n_output,
                      r->cache_hit ? "true" : "false", r->cached_tokens);
    }
    if (bl < 0 || (size_t)bl >= body_cap) {
        idletoken_http_send_error(r->conn_fd, 500, "response too large");
    } else {
        idletoken_http_send_json(r->conn_fd, 200, body, (size_t)bl);
    }

    free(body);
    free(json_text);
    free(r->generated);
    free(r->text_out);
    ds4_tokens_free(&r->prompt);
    free(r->http_body);
}

/* The serial driver: begin -> (send, recv)* -> finish. The E3.3 executor uses
 * the same pump functions, but pumps send and recv across K requests in
 * batches. */
static void coord_req_decode_and_reply(coord_req *r, const coord_exec *x) {
    if (coord_req_begin(r, x) != 0) return;   /* begin already cleaned up (the OOM path) */
    /* IDLETOKEN_DS4X_PROF=1: the coordinator-side per-token breakdown. A worker
     * only sees its own segment, and the compute of both stages together accounts
     * for merely half the measured s/token -- where the other half goes has to be
     * answered here, or optimization just spins on the compute side. */
    const int prof = getenv("IDLETOKEN_DS4X_PROF") != NULL;
    double send_s = 0.0, recv_s = 0.0;
    uint64_t steps = 0;
    for (;;) {
        double t0 = prof ? coord_prof_now_s() : 0.0;
        int rc = coord_req_step_send(r, x);
        if (prof) send_s += coord_prof_now_s() - t0;
        if (rc != 0) break;                   /* finished or failed */
        t0 = prof ? coord_prof_now_s() : 0.0;
        int rrc = coord_req_step_recv(r, x);
        if (prof) { recv_s += coord_prof_now_s() - t0; steps++; }
        if (rrc != 0) break;
    }
    if (prof && steps) {
        fprintf(stderr,
                "coord: PROF2 decode steps=%llu  send_avg=%.1fms (detokenize + SSE + send INFER_BEGIN)  "
                "recv_avg=%.1fms (block on LOGITS + argmax)  total %.1fms/token\n",
                (unsigned long long)steps,
                send_s * 1000.0 / (double)steps,
                recv_s * 1000.0 / (double)steps,
                (send_s + recv_s) * 1000.0 / (double)steps);
        fflush(stderr);
    }
    coord_req_finish(r, x);
}

/* A non-NULL `out_parked` enables **parking mode** (E3.3): a request that
 * reaches the decode phase does not run to completion here. Instead it is
 * heap-allocated as a coord_req, handed back to the executor after begin, and the
 * executor pumps send/recv for it interleaved with other requests. NULL keeps the
 * original behaviour -- run to the end, then return.
 * On a successful park, ownership of conn_fd moves to the coord_req (which closes
 * it during cleanup) and the caller must not close it. */
static void handle_http_request(int conn_fd,
                                idletoken_worker_info *ws, int n,
                                uint8_t *lbuf, size_t lbuf_cap,
                                uint32_t *running_pos,
                                ds4_engine *coord_engine,
                                ds4x_tokenizer *coord_xtok,
                                uint32_t ctx_size,
                                const char *api_token,
                                coord_req **out_parked) {
    /* Where TTFT starts: from here to "first token ready" (prefill done) is this
     * machine's time to first token. Intake queueing is deliberately **excluded**
     * -- the platform accounts for it separately as queue_depth x
     * avg_service_ms, so including it would double count. */
    const long long exec_start_ms = now_ms();
    /* Either a ds4 engine (DSv4) or a ds4x tokenizer (small models) provides
     * tokenize/detokenize; `tok_ready` is the "chat is servable" gate. */
    const int tok_ready = (coord_engine != NULL) || (coord_xtok != NULL);
    idletoken_http_req req;
    if (idletoken_http_read_request(conn_fd, &req) != 0) {
        int parse_error = errno;
        fprintf(stderr, "coord: http: read_request: %s\n", strerror(parse_error));
        idletoken_http_send_error(conn_fd,
            parse_error == EMSGSIZE ? 413 : parse_error == ETIMEDOUT ? 408 : 400,
            parse_error == EMSGSIZE ? "request exceeds the HTTP size limit" :
            parse_error == ETIMEDOUT ? "request upload stalled" : "invalid HTTP request framing");
        idletoken_http_finish_rejection(conn_fd, 100);
        return;
    }
    if (strata_reject_remote(&req)) {
        idletoken_http_send_error(conn_fd, 403, "Flash-Next is local only");
        free(req.body);
        return;
    }
    idletoken_adm_rc adm_refuse = IDLETOKEN_ADM_OK;
    const idletoken_origin origin = request_origin(&req, &adm_refuse);
    const int from_platform = origin_is_platform(origin);
    const int hops_in = request_hops(&req);
    fprintf(stderr, "coord: http: %s %s  body=%zuB  origin=%s hops=%d\n",
            req.method, req.path, req.body_len, idletoken_origin_name(origin), hops_in);

    /* A capability was presented and did not verify. There is no route below
     * that may run: not the chat routes, not /health, nothing. Demoting the
     * request to an ordinary one would make CORRUPTING a ticket a cheaper way to
     * strip it than deleting it, which is the exact hole this mechanism exists
     * to close (threat register PROV-28). */
    if (adm_refuse != IDLETOKEN_ADM_OK) {
        char body[320];
        int bl = snprintf(body, sizeof(body),
                          "{\"error\":{\"type\":\"permission_error\",\"message\":"
                          "\"admission capability rejected: %s\"}}",
                          idletoken_admission_rc_str(adm_refuse));
        /* A bad signature is the one refusal that can mean "the published key is
         * not mine any more": every coordinator start overwrites the channel
         * file, so a start that then exited (a refusal, a probe, a second
         * instance) leaves the agent beside us minting under a dead key. Repair
         * our own publication here and the agent's one-shot re-read-and-retry
         * lands the very next attempt. Without this the state is terminal —
         * measured at 18 hours of refused jobs on a Windows node 2026-09-12.
         *
         * Only for BAD_SIG, and the refusal still stands: this request is not
         * retroactively admitted. Anything else (expired, replayed, malformed)
         * says nothing about the key and must not touch the file. */
        if (adm_refuse == IDLETOKEN_ADM_BAD_MAC && g_adm_channel_path[0] &&
            idletoken_admission_republish_if_drifted(g_adm_channel_path) == 1)
            fprintf(stderr, "coord: admission: the published channel key was not "
                            "ours (another coordinator start overwrote %s and "
                            "exited); republished it\n", g_adm_channel_path);
        idletoken_http_send_json(conn_fd, 403, body, (size_t)bl);
        free(req.body);
        return;
    }

    /* GET /health — quick liveness probe. In llamacpp mode two extra fields
     * name the engine and its state; the original fields are untouched so
     * existing probes keep parsing. */
    if (!strcmp(req.method, "GET") && !strcmp(req.path, "/health")) {
        char engine_extra[160] = "";
        if (g_llama)
            snprintf(engine_extra, sizeof(engine_extra),
                     ",\"engine\":\"llamacpp\",\"engine_state\":\"%s\","
                     "\"inference_backend\":\"%s\"",
                     coord_llama_state_name(), idletoken_llama_backend(g_llama));
        /* cluster_size = number of workers (legacy semantics). In llamacpp
         * mode the legacy roster `n` is always 0 — count the RPC peers, or
         * /health claims a 2-machine cluster is running solo. */
        char body[288];
        int bl = snprintf(body, sizeof(body),
                          "{\"status\":\"ok\",\"cluster_size\":%d,\"pos\":%u%s}",
                          g_llama ? g_n_rpc_peers : n, *running_pos,
                          engine_extra);
        idletoken_http_send_json(conn_fd, 200, body, (size_t)bl);
        free(req.body);
        return;
    }

    /* A vocabulary-only sidecar cannot generate. Refuse every other surface
     * before the ordinary coordinator routes can advertise models, cluster
     * capacity, sharing controls, or forward a chat request into a context
     * that deliberately has no logits. The one public job of this process is
     * the platform's raw-text billing count. */
    if (g_tokenizer_only_mode &&
        (strcmp(req.method, "POST") != 0 ||
         strcmp(req.path, IDLETOKEN_PATH_TOKENIZE) != 0)) {
        idletoken_http_send_error(conn_fd, 404,
                                  "tokenizer-only service exposes only /health and /idletoken/v1/tokenize");
        free(req.body);
        return;
    }

    /* POST /idletoken/v1/platform/admit — mint one single-use capability.
     *
     * The agent presents the channel key the coordinator published to a 0600
     * file beside it, and names the job and the exact body it is about to post.
     * What comes back admits THAT body ONCE (include/idletoken_admission.h).
     *
     * Authenticated by the channel key and by nothing else: --api-token is a
     * different credential with a different lifetime, and the Origin gate is
     * applied on top so that a page in a browser cannot mint even if it somehow
     * learned the key. Every refusal names its own cause — an agent that cannot
     * mint has to be able to tell "wrong key" from "bad job id", or the failure
     * reads as "the platform stopped sending me work". */
    if (!strcmp(req.method, "POST") && !strcmp(req.path, IDLETOKEN_PATH_ADMIT)) {
        char bearer[512] = "", job[IDLETOKEN_ADM_JOB_CAP] = "", hash[80] = "";
        char ticket[IDLETOKEN_ADM_TICKET_CAP], aerr[200], body[512];
        uint8_t bh[32];
        const char *key = NULL;
        int bl;

        if (!api_origin_ok(&req)) {
            static const char nob[] =
                "{\"error\":{\"type\":\"permission_error\",\"message\":"
                "\"admission capabilities are not minted for browser requests\"}}";
            idletoken_http_send_json(conn_fd, 403, nob, sizeof(nob) - 1);
            free(req.body);
            return;
        }
        if (idletoken_http_header_get(&req, "authorization", bearer, sizeof bearer) == 0) {
            key = bearer;
            if (!strncmp(bearer, "Bearer ", 7) || !strncmp(bearer, "bearer ", 7))
                key = bearer + 7;
        }
        if (!idletoken_admission_channel_ok(key)) {
            static const char unauth[] =
                "{\"error\":{\"type\":\"authentication_error\",\"message\":"
                "\"the coordinator's admission channel key is required\"}}";
            fprintf(stderr, "coord: admit: refused — wrong or missing channel key\n");
            idletoken_http_send_json(conn_fd, 401, unauth, sizeof(unauth) - 1);
            free(req.body);
            return;
        }
        idletoken_http_json_extract_str((const char *)req.body, req.body_len,
                                        "job_id", job, sizeof job);
        idletoken_http_json_extract_str((const char *)req.body, req.body_len,
                                        "body_sha256", hash, sizeof hash);
        if (strlen(hash) != 64) {
            idletoken_http_send_error(conn_fd, 400,
                "body_sha256 must be the 64-hex-character SHA-256 of the request "
                "that will be admitted");
            free(req.body);
            return;
        }
        {
            size_t i;
            for (i = 0; i < 32; i++) {
                unsigned v = 0;
                if (sscanf(hash + i * 2, "%2x", &v) != 1) break;
                bh[i] = (uint8_t)v;
            }
            if (i != 32) {
                idletoken_http_send_error(conn_fd, 400, "body_sha256 is not hex");
                free(req.body);
                return;
            }
        }
        if (idletoken_admission_mint(job, bh, (long long)time(NULL),
                                     ticket, sizeof ticket, aerr, sizeof aerr) != 0) {
            char esc[240], eb[400];
            json_escape_text(esc, sizeof(esc), aerr, strlen(aerr));
            int n = snprintf(eb, sizeof(eb),
                             "{\"error\":{\"type\":\"invalid_request_error\","
                             "\"message\":\"%s\"}}", esc);
            idletoken_http_send_json(conn_fd, 400, eb, (size_t)n);
            free(req.body);
            return;
        }
        g_is_provider = 1;   /* something is dispatching work here */
        bl = snprintf(body, sizeof(body),
                      "{\"capability\":\"%s\",\"expires_in\":%d}",
                      ticket, IDLETOKEN_ADM_TTL_S);
        idletoken_http_send_json(conn_fd, 200, body, (size_t)bl);
        free(req.body);
        return;
    }

    /* GET /idletoken/v1/privacy/posture — what this coordinator ENFORCES.
     *
     * Not a promise and not a UI string: every field is read out of the state
     * that actually decides, so a client cannot display "local only" while the
     * engine is forwarding. Its honest scope is the OFFICIAL coordinator —
     * a modified one can answer anything, which is why HOST-06 stays open and
     * this endpoint is described as a consistency check rather than as proof.
     * Exempt from the token gate for the same reason /health is: it carries
     * settings, never content. */
    if (!strcmp(req.method, "GET") && !strcmp(req.path, IDLETOKEN_PATH_PRIVACY)) {
        long long minted = 0, consumed = 0, rejected = 0;
        int inflight = 0;
        long long spent = 0, cap = 0;
        char ovf_url[320] = "", ovf_esc[660];
        char body[1200];
        int bl;
        idletoken_admission_counters(&minted, &consumed, &rejected, &inflight);
        idletoken_overflow_spend_today(&spent, &cap);
        /* The endpoint is reported because a user cannot judge PRIV-08 without
         * it: "my prompts stay inside IdleToken" is false the moment this points
         * somewhere else, and only the value actually dialled can say so. It is
         * a configured string, so it is escaped like any other. */
        idletoken_overflow_endpoint(ovf_url, sizeof ovf_url);
        json_escape_text(ovf_esc, sizeof(ovf_esc), ovf_url, strlen(ovf_url));
        bl = snprintf(body, sizeof(body),
            "{\"shared_mode\":%s,\"overflow_enabled\":%s,"
            "\"overflow_endpoint\":\"%s\","
            "\"overflow_origin_policy\":\"%s\",\"max_exposure_hops\":%d,"
            "\"prompt_excerpt_logging\":\"%s\","
            "\"prompt_cache_to_disk\":false,"
            "\"admission\":{\"armed\":%s,\"minted\":%lld,\"consumed\":%lld,"
            "\"rejected\":%lld,\"platform_jobs_in_flight\":%d},"
            "\"overflow_spend_today_milli\":%lld,\"overflow_daily_cap_milli\":%lld,"
            "\"plaintext_seen_by\":[\"this machine\"%s]}",
            g_shared_mode ? "true" : "false",
            idletoken_overflow_enabled() ? "true" : "false",
            ovf_esc,
            idletoken_overflow_policy_name(idletoken_overflow_policy()),
            IDLETOKEN_OVF_MAX_HOPS,
            prompt_excerpt_log_on() ? "on" : "off",
            idletoken_admission_ready() ? "true" : "false",
            minted, consumed, rejected, inflight, spent, cap,
            /* The honest answer to "who can read my prompt", and it is a list
             * rather than a boolean because the answer grows with the settings
             * the user turned on. Nothing here claims the platform or a
             * borrowed provider CANNOT read it — they can, and saying otherwise
             * would be the dishonesty PRIV-01/PRIV-02 exist to forbid. */
            idletoken_overflow_enabled()
                ? ",\"the IdleToken platform\",\"the provider a borrowed request lands on\""
                : "");
        idletoken_http_send_json(conn_fd, 200, body, (size_t)bl);
        free(req.body);
        return;
    }

    /* POST /idletoken/v1/overflow {"enabled":true|false} — switch borrowing
     * without restarting the model.
     *
     * `idletoken_overflow_enabled()` is read once per busy request, so this was
     * always a live variable; until 2026-09-16 the only writer was start-up.
     * The visible cost was on the OFF side: the switch went dark in the client,
     * the coordinator kept forwarding, and the user kept paying until the next
     * model load. Sharing never had this problem because `--shared` is passed
     * unconditionally and the decision is made at request time; this is the
     * same move for borrowing.
     *
     * Loopback-only like the rest of the API, plus the Origin gate so a page in
     * a browser cannot flip somebody's spending on. No API token requirement:
     * turning borrowing OFF must keep working when everything else is broken. */
    if (!strcmp(req.method, "POST") && !strcmp(req.path, IDLETOKEN_PATH_OVERFLOW)) {
        if (!api_origin_ok(&req)) {
            static const char nob[] =
                "{\"error\":{\"type\":\"permission_error\",\"message\":"
                "\"borrowing is not switched from browser requests\"}}";
            idletoken_http_send_json(conn_fd, 403, nob, sizeof(nob) - 1);
            free(req.body);
            return;
        }
        /* Fixed shape, no general parser — the house idiom. Absent, malformed
         * or anything other than a literal `true` reads as OFF: the safe
         * interpretation of a request we did not understand is the one that
         * does not spend the user's money. */
        const char *ev = req.body
            ? json_value_pos((const char *)req.body, req.body_len, "enabled") : NULL;
        const int want_on = ev && (size_t)(ev - (const char *)req.body) + 4 <= req.body_len
                            && !memcmp(ev, "true", 4);
        if (want_on && strata_local_only()) {
            idletoken_http_send_error(conn_fd, 403, "Flash-Next cannot borrow platform capacity");
            free(req.body);
            return;
        }
        char oerr[200] = "";
        char out[320];
        int n;
        if (idletoken_overflow_set_enabled(want_on, oerr, sizeof oerr) != 0) {
            n = snprintf(out, sizeof out,
                         "{\"error\":{\"type\":\"invalid_request_error\","
                         "\"message\":\"%s\"}}", oerr[0] ? oerr : "cannot switch borrowing on");
            idletoken_http_send_json(conn_fd, 409, out, n < 0 ? 0 : (size_t)n);
            free(req.body);
            return;
        }
        n = snprintf(out, sizeof out, "{\"enabled\":%s}",
                     idletoken_overflow_enabled() ? "true" : "false");
        idletoken_http_send_json(conn_fd, 200, out, n < 0 ? 0 : (size_t)n);
        free(req.body);
        return;
    }

    /* GET /idletoken/v1/stats — serving counters for the client dashboard.
     * Exempt from the API token gate like /health: numbers only, no content. */
    if (!strcmp(req.method, "GET") && !strcmp(req.path, IDLETOKEN_PATH_STATS)) {
        long long now = (long long)time(NULL);
        /* v4: report the sequence slots too. The platform's scheduler derives
         * its concurrency ceiling from seq_slots (scheduler-design §4.5b,
         * contract 1); if we do not report it, it assumes 1, i.e. v3 behaviour.
         * seq_slots_live = slots currently holding a reusable prefix, an
         * observable measure of cache locality. */
        int slots_live = 0;
        uint32_t slot_tokens = 0;
        for (int si = 0; si < g_n_slots; si++)
            if (g_slots[si].valid && g_slots[si].len > 0) { slots_live++; slot_tokens += g_slots[si].len; }
        /* llamacpp mode keeps none of the cluster path's slot bookkeeping — the
         * engine owns the KV there — so the four capacity numbers come from the
         * admission gate instead. Reporting the cluster path's zeros here is
         * what made this machine look serial to the platform (P3). */
        int rep_slots = g_n_slots;
        int rep_slots_auto = g_n_slots_auto > 0 ? g_n_slots_auto : g_n_slots;
        /* **Effective** concurrency, not the theoretical slot count: slots are
         * "how many independent KV caches fit", concurrency is "how many are
         * really served at once". They are equal here only because the gate
         * lets exactly `slots` relays run — E3.4's contract, which the agent
         * (platform_agent.c) depends on. */
        int rep_conc = g_concurrent_live > 0 ? g_concurrent_live : 1;
        int rep_qdepth = g_llama ? 0 : intake_depth(), rep_qcap = g_llama ? 0 : g_intake.cap;
        if (g_llama) {
            int a = 0, w = 0, s = 1, qc = 1;
            infer_gate_snapshot(&a, &w, &s, &qc);
            rep_slots = rep_slots_auto = s;
            rep_conc  = s;
            rep_qdepth = w;
            rep_qcap   = qc;
            /* slots_live/slot_prefix_tokens stay 0: the engine holds the
             * prefixes and does not publish them (--no-slots is a privacy
             * requirement in shared mode), so any number we printed would be
             * invented. Zero here means "not observable", not "no cache" —
             * cache_hits/cached_tokens above are the real reuse evidence. */
        }
        /* What this cluster is ACTUALLY serving. The client used to show the
         * model from its own local settings, which is a claim it cannot back:
         * change the setting without restarting, or join a cluster someone
         * else coordinates, and the panel confidently names the wrong model.
         * The only authority on "what is loaded" is the process that loaded it. */
        /* llamacpp mode: append the sidecar's state + restart count so the
         * dashboard can show "engine restarting/failed" instead of a silent
         * flatline (WS-B1: the API surface must not fake green). */
        char engine_extra[224] = "";
        if (g_llama)
            snprintf(engine_extra, sizeof(engine_extra),
                     ",\"engine\":\"llamacpp\",\"engine_state\":\"%s\","
                     "\"engine_restarts\":%d,\"inference_backend\":\"%s\"",
                     coord_llama_state_name(),
                     idletoken_llama_restart_count(g_llama), idletoken_llama_backend(g_llama));
        /* Shared-mode posture, on the endpoint the client dashboard and the
         * platform agent already poll (P1-6). Reported as facts rather than a
         * single "trusted" flag: a node can lie about either, and a claim
         * shaped like a proof invites being read as one. */
        char shared_extra[192] = "";
        if (g_shared_mode || strata_local_only())
            snprintf(shared_extra, sizeof(shared_extra),
                     ",\"shared_mode\":%s,\"engine_verified\":%s,"
                     "\"engine_link\":\"%s\"",
                     g_shared_mode ? "true" : "false",
                     g_engine_unverified[0] ? "false" : "true",
                     (g_llama &&
                      strncmp(idletoken_llama_endpoint_of(g_llama), "unix:", 5) == 0)
                         ? "unix" : "tcp");
        /* Effective KV cache dtypes, for the client's "what am I actually
         * running" readback (ctx-kv-simplification): same resolution the
         * spawn uses (env — which the auto rule exports into — with the f16
         * default), so the report can never disagree with the engine. */
        char stats_kvk[12] = "f16", stats_kvv[12] = "";
        {
            char rk[12], rv[12], rerr[64];
            if (idletoken_llama_kv_types(rk, rv, rerr, sizeof rerr) == 0) {
                if (rk[0]) snprintf(stats_kvk, sizeof stats_kvk, "%s", rk);
                if (rv[0]) snprintf(stats_kvv, sizeof stats_kvv, "%s", rv);
            }
        }
        if (g_strata.qwen_model) {
            snprintf(stats_kvk, sizeof stats_kvk, "int8");
            snprintf(stats_kvv, sizeof stats_kvv, "int8");
        }
        if (!stats_kvv[0]) snprintf(stats_kvv, sizeof stats_kvv, "%s", stats_kvk);
        /* The overflow origin is the stable, pseudonymous installation id that
         * the platform must use to avoid dispatching a borrowed request back
         * to the coordinator that just declared itself busy.  It is not a
         * hostname, account id or credential; overflow.c derives it from the
         * local admission marker under a separate SHA-256 domain. */
        char overflow_origin[24] = "";
        idletoken_overflow_origin_id(overflow_origin, sizeof overflow_origin);
        char body[1232];  /* grew for overflow_origin_id */
        pthread_mutex_lock(&g_stats_mu);
        int bl = snprintf(body, sizeof(body),
            "{\"model\":\"%s\",\"model_label\":\"%s\",\"quant\":\"%s\","
             "\"requests\":%llu,\"input_tokens\":%llu,\"output_tokens\":%llu,"
             "\"cache_hits\":%llu,\"cached_tokens\":%llu,"
             "\"seq_slots\":%d,\"seq_slots_auto\":%d,\"seq_slots_live\":%d,\"slot_prefix_tokens\":%u,"
             /* `concurrency` is the historical platform contract and means
              * the local execution cap, not the momentary active count. */
             "\"concurrency\":%d,"
             "\"queue_depth\":%d,\"queue_cap\":%d,\"avg_service_ms\":%.0f,"
             "\"avg_ttft_ms\":%.0f,"
             /* ctx_size is the exact selected window and therefore identical
              * to the live engine window. The portal keys service identity on
              * it, so it must never change at runtime. */
             "\"ctx_size\":%u,\"ctx_now\":%u,"
             "\"kv_cache_k\":\"%s\",\"kv_cache_v\":\"%s\","
             "\"overflow_origin_id\":\"%s\","
             "\"uptime_s\":%lld,\"last_request_unix\":%lld,"
             "\"last_tok_per_s\":%.2f%s%s}",
            coord_model()->id, coord_model()->label, coord_quant(),
            (unsigned long long)g_stats.requests,
            (unsigned long long)g_stats.in_tokens,
            (unsigned long long)g_stats.out_tokens,
            (unsigned long long)g_stats.cache_hits,
            (unsigned long long)g_stats.cached_tokens,
            rep_slots, rep_slots_auto, slots_live, slot_tokens,
            rep_conc,
            rep_qdepth, rep_qcap, g_stats.service_ms_ewma,
            g_stats.ttft_ms_ewma,
            g_ctx_display ? g_ctx_display : ctx_size, ctx_size,
            stats_kvk, stats_kvv, overflow_origin,
            g_stats.started_at ? now - g_stats.started_at : 0,
            g_stats.last_request_at,
            g_stats.last_tok_per_s,
            engine_extra, shared_extra);
        pthread_mutex_unlock(&g_stats_mu);
        idletoken_http_send_json(conn_fd, 200, body, (size_t)bl);
        free(req.body);
        return;
    }

    /* GET /idletoken/v1/cluster/status — membership + layer plan for the client's
     * pairing/orchestration UI (acceptance P3/P4). Served only once the
     * cluster is formed (this HTTP server starts after CLUSTER_READY), so
     * phase is always "ready" here; the client layers its own pre-ready
     * phases on top. */
    if (!strcmp(req.method, "GET") && !strcmp(req.path, IDLETOKEN_PATH_CLUSTER)) {
        if (g_llama) {
            const char *estate = coord_llama_state_name();
            /* "starting" is a PROMISE that waiting will help. Reporting it for
             * an engine the supervisor has already given up on (5 quick
             * restarts, "a restart will not help") is the same lie as a silent
             * fallback: the client renders a timer that can never end, and the
             * real reason sits in a log nobody opens. 2026-09-21: measured on a
             * real machine — the card said "Loading… Elapsed 12:59" while the
             * coordinator had declared the engine dead twelve minutes earlier.
             * A permanent failure gets its own phase, and carries its reason. */
            const char *phase = !strcmp(estate, "ready")  ? "ready"
                              : !strcmp(estate, "failed") ? "failed"
                                                          : "starting";
            char engine_err[512] = "";
            if (!strcmp(phase, "failed")) {
                char raw[384];
                idletoken_llama_fail_reason(g_llama, raw, sizeof(raw));
                if (raw[0]) {
                    char esc[384];
                    idletoken_json_escape(esc, sizeof(esc), raw, strlen(raw));
                    snprintf(engine_err, sizeof(engine_err),
                             ",\"engine_error\":\"%s\"", esc);
                }
            }
            char local_host[64] = "coordinator";
            if (gethostname(local_host, sizeof(local_host) - 1) != 0)
                snprintf(local_host, sizeof(local_host), "coordinator");
            local_host[sizeof(local_host) - 1] = '\0';
            char esc_local[260];
            idletoken_json_escape(esc_local, sizeof(esc_local),
                                  local_host, strlen(local_host));
            char body[4096];
            size_t off = 0;
            off += (size_t)snprintf(body + off, sizeof(body) - off,
                "{\"phase\":\"%s\",\"engine\":\"llamacpp\","
                "\"engine_state\":\"%s\"%s,\"cluster_size\":%d,\"members\":["
                "{\"hostname\":\"%s\",\"role\":\"coordinator\","
                "\"state\":\"%s\"}",
                phase, estate, engine_err, g_n_rpc_peers + 1, esc_local, phase);
            for (int i = 0; i < g_n_rpc_peers && off < sizeof(body); i++) {
                /* Peer-chosen bytes crossing into a document someone else
                 * parses (CLUS-14). The HELLO gate already refused quotes and
                 * control characters; escaping here as well means this stays
                 * correct if a later field arrives on a path that forgets to
                 * validate, which is how the first hole got in. */
                char eh[260], ee[260];
                idletoken_json_escape(eh, sizeof(eh), g_rpc_peers[i].hostname,
                                      strlen(g_rpc_peers[i].hostname));
                idletoken_json_escape(ee, sizeof(ee), g_rpc_peers[i].endpoint,
                                      strlen(g_rpc_peers[i].endpoint));
                off += (size_t)snprintf(body + off, sizeof(body) - off,
                    ",{\"hostname\":\"%s\",\"role\":\"worker\","
                    "\"rpc_endpoint\":\"%s\",\"state\":\"%s\"}",
                    eh, ee, phase);
            }
            if (off < sizeof(body))
                off += (size_t)snprintf(body + off, sizeof(body) - off, "]}");
            idletoken_http_send_json(conn_fd, 200, body, off);
            free(req.body);
            return;
        }
        char body[4096];
        size_t off = 0;
        off += (size_t)snprintf(body + off, sizeof(body) - off,
                                "{\"phase\":\"ready\",\"cluster_size\":%d,\"members\":[", n);
        for (int i = 0; i < n && off < sizeof(body); i++) {
            /* Same reasoning as the llamacpp branch above: hostname and GPU
             * name are strings the peer chose (CLUS-14). */
            char eh[260], eg[260];
            idletoken_json_escape(eh, sizeof(eh), ws[i].hostname,
                                  strlen(ws[i].hostname));
            idletoken_json_escape(eg, sizeof(eg), ws[i].gpu_name,
                                  strlen(ws[i].gpu_name));
            off += (size_t)snprintf(body + off, sizeof(body) - off,
                "%s{\"hostname\":\"%s\",\"gpu\":\"%s\",\"stage\":%u,"
                "\"layer_lo\":%u,\"layer_hi\":%u,\"state\":\"ready\"}",
                i ? "," : "", eh, eg,
                (unsigned)ws[i].stage_id, (unsigned)ws[i].layer_lo,
                (unsigned)ws[i].layer_hi);
        }
        if (off < sizeof(body))
            off += (size_t)snprintf(body + off, sizeof(body) - off, "]}");
        idletoken_http_send_json(conn_fd, 200, body, off);
        free(req.body);
        return;
    }

    /* GET /idletoken/v1/capability — "what can THIS CLUSTER run?" for the client's model
     * picker and for a user who just wants to know what their machines are
     * good for. Same advisor as `idletoken-worker --advise`, but over the whole
     * roster, so the answer changes (correctly) as machines join or leave. */
    if (!strcmp(req.method, "GET") && !strcmp(req.path, IDLETOKEN_PATH_CAPABILITY)) {
        idletoken_node_mem nodes[IDLETOKEN_MAX_WORKERS] = {0};
        int advice_n = n;
        for (int i = 0; i < n && i < IDLETOKEN_MAX_WORKERS; i++) {
            nodes[i].vram_usable = ws[i].vram_usable;
            nodes[i].ram_usable  = ws[i].ram_usable;
            nodes[i].ram_pinnable= worker_plan_ram_pinnable(&ws[i]);
            nodes[i].unified     = ws[i].unified;
            nodes[i].backend     = IDLETOKEN_BACKEND_OF_OS(ws[i].os_family);
            snprintf(nodes[i].label, sizeof nodes[i].label, "%s", ws[i].hostname);
        }
        if (advice_n <= 0 && g_n_capability_nodes > 0) {
            advice_n = g_n_capability_nodes;
            memcpy(nodes, g_capability_nodes,
                   (size_t)advice_n * sizeof(nodes[0]));
        }
        if (advice_n <= 0) {
            idletoken_http_send_error(conn_fd, 503,
                                      "resource report is not ready");
            free(req.body);
            return;
        }
        idletoken_advice_row rows[IDLETOKEN_ADVISE_MAX_ROWS];
        int nr = idletoken_advise(nodes, advice_n, rows,
                                  IDLETOKEN_ADVISE_MAX_ROWS);
        if (nr < 0) {
            idletoken_http_send_error(conn_fd, 500, "capability advisor failed");
            free(req.body);
            return;
        }
        /* Sized from the rows in hand. The 16 KiB static this replaces was
         * enough for the 2026-08 catalogue of a few measured quants and is not
         * enough for the curated list (12 models, ~140 model x precision
         * rows): the writer returned -1 and this route answered 500 — no
         * capability table at all, which is what the client's model picker
         * reads. See idletoken_advise_json_cap. */
        const size_t cap = idletoken_advise_json_cap(nr);
        char *body = (char *)malloc(cap);
        if (!body) {
            idletoken_http_send_error(conn_fd, 500, "out of memory");
            free(req.body);
            return;
        }
        int len = idletoken_advise_json(rows, nr, advice_n, body, cap);
        if (len < 0) {
            idletoken_http_send_error(conn_fd, 500, "capability report too large");
            free(body);
            free(req.body);
            return;
        }
        idletoken_http_send_json(conn_fd, 200, body, (size_t)len);
        free(body);
        free(req.body);
        return;
    }

    int is_anthropic = !strcmp(req.path, IDLETOKEN_PATH_ANTHROPIC);
    int is_openai    = !strcmp(req.path, IDLETOKEN_PATH_OPENAI);
    int is_tokenize  = !strcmp(req.path, IDLETOKEN_PATH_TOKENIZE);
    int is_count_tok = !strcmp(req.path, IDLETOKEN_PATH_COUNT_TOK);
    int is_models    = !strcmp(req.path, IDLETOKEN_PATH_MODELS);
    /* /v1/models is the one GET among the vendor-compatible routes. */
    int method_ok = is_models ? !strcmp(req.method, "GET")
                              : !strcmp(req.method, "POST");
    if (!method_ok ||
        (!is_anthropic && !is_openai && !is_tokenize && !is_count_tok && !is_models)) {
        idletoken_http_send_error(conn_fd, 404, "no such endpoint");
        free(req.body);
        return;
    }

    /* Browser gate, same surface as the token gate below and for the same
     * reason: these are the endpoints that spend GPU time and credits. A page
     * that fires one of these blind is the only remote attacker a
     * loopback-bound API has. */
    if (!api_origin_ok(&req)) {
        static const char noorigin[] =
            "{\"error\":{\"type\":\"permission_error\","
            "\"message\":\"this API does not serve browser requests (an Origin "
            "header was present). Call it from an API client, or set "
            "IDLETOKEN_API_ALLOW_ORIGIN=1 to allow it.\"}}";
        idletoken_http_send_json(conn_fd, 403, noorigin, sizeof(noorigin) - 1);
        free(req.body);
        return;
    }

    /* --api-token gate (client setting apiToken): inference endpoints only.
     * Nothing mints a token by default any more (2026-08-21) — this is here for
     * an operator who sets one deliberately, and waves everything through when
     * it is unset, exactly as before. */
    if (!api_token_ok(&req, api_token)) {
        static const char unauth[] =
            "{\"error\":{\"type\":\"authentication_error\","
            "\"message\":\"missing or invalid API token\"}}";
        idletoken_http_send_json(conn_fd, 401, unauth, sizeof(unauth) - 1);
        free(req.body);
        return;
    }

    /* P0-3. Someone else's prompt only goes into an engine we can show is the
     * one that shipped. Note what this does NOT do: local requests fall
     * straight through, so a developer running a self-built engine keeps a
     * fully working machine and loses only the ability to sell time on it.
     *
     * The refusal names the cause. A bare 503 would read as "the node is
     * busy", the platform would retry, and the provider would never learn why
     * the work stopped arriving. */
    if (g_shared_mode && from_platform && g_engine_unverified[0]) {
        /* The reason quotes a filesystem path, and on Windows that path is
         * full of backslashes — pasted raw it would produce invalid JSON and
         * the agent would report a parse error instead of the refusal. */
        char esc[512], body[640];
        json_escape_text(esc, sizeof(esc), g_engine_unverified,
                         strlen(g_engine_unverified));
        int bl = snprintf(body, sizeof(body),
                          "{\"error\":{\"type\":\"api_error\",\"message\":"
                          "\"this machine is not accepting shared work: %s\"}}",
                          esc);
        fprintf(stderr, "coord: refusing platform work: %s\n", g_engine_unverified);
        idletoken_http_send_json(conn_fd, 503, body, (size_t)bl);
        free(req.body);
        return;
    }

    /* GET /v1/models — OpenAI-compatible model list (docs/api-surface.md §6).
     *
     * Exactly ONE entry: the model this coordinator loaded. That is not a
     * simplification, it is the honest answer — the chat handler never reads
     * `body.model`, so every id we listed beyond the loaded one would accept a
     * request and answer with a different model's output. "What could this
     * hardware run" is a different question, and it already has its own
     * endpoint (/idletoken/v1/capability); this one means "what can I ask for
     * right now and get".
     *
     * Answered even before the engine is ready: readiness is /health's job, and
     * a client that lists, picks, and calls gets an honest 503 from the chat
     * route. Making the list itself 503 would leave a model picker empty with
     * no way to tell "still starting" from "nothing here". */
    if (is_models) {
        char body[512];
        int bl = snprintf(body, sizeof(body),
            "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\","
            "\"created\":%lld,\"owned_by\":\"idletoken\"}]}",
            coord_model()->id, (long long)g_stats.started_at);
        idletoken_http_send_json(conn_fd, 200, body, (size_t)bl);
        free(req.body);
        return;
    }

    /* `"stream":true` → SSE (OpenAI chunk frames / Anthropic event sequence,
     * wire-compatible with the platform gateway's controllers and Claude
     * Code). Chat endpoints only; non-stream requests behave exactly as
     * before. */
    int want_stream = (is_openai || is_anthropic) &&
        extract_bool_field((const char *)req.body, req.body ? req.body_len : 0,
                           "stream", 0);

    /* llamacpp single-machine mode: relay the inference routes to the local
     * idletoken-server. Placed BEFORE the tokenizer/mock branch on purpose — an
     * engine that is not READY must answer 503 naming its state, and may never
     * fall through to the mock or the ds4 paths (v2 hard invariant #4). The
     * mock stays reachable only in the pre-existing no-engine configuration. */
    if (g_llama) {
        if (is_tokenize || is_count_tok) {
            const int protect = g_strata.bin && !g_strata.required;
            if (protect) pthread_rwlock_rdlock(&g_backend_lock);
            if (is_tokenize) llama_tokenize_route(conn_fd, &req);
            else llama_count_tokens_route(conn_fd, &req);
            if (protect) pthread_rwlock_unlock(&g_backend_lock);
        } else {
            llama_chat_route(conn_fd, &req, is_anthropic, want_stream, origin, hops_in);
        }
        free(req.body);
        return;
    }

    if (!tok_ready) {
        /* Transport-chain testing without the 80GB GGUF (G_PLAT mock branch):
         * with IDLETOKEN_MOCK_OK=1 serve a clearly-labeled mock completion so the
         * platform -> agent -> coord chain can be proven end to end. Off by
         * default — a production coord with a broken engine must keep failing
         * loudly (503), never quietly serve mock text. /idletoken/v1/tokenize stays 503
         * either way: without the vocab we cannot count tokens honestly. */
        if (getenv("IDLETOKEN_MOCK_OK") && (is_openai || is_anthropic)) {
            char mock_user[2048] = "";
            if (req.body && req.body_len > 0)
                idletoken_http_json_extract_str((const char *)req.body, req.body_len,
                                             "content", mock_user, sizeof(mock_user));
            char esc[4096];
            json_escape_text(esc, sizeof(esc), mock_user, strlen(mock_user));
            /* The mock has to be able to play BOTH sides of the cache contract.
             * A mock that always answers cache_hit:false shares the assumption
             * it is supposed to be testing: every downstream filter would look
             * green while never once being handed a hit (the repo has been
             * caught by exactly this twice — see the oracle notes in docs/).
             * `[[HIT:n]]` anywhere in the prompt = report n reused tokens;
             * without it, a miss. Same marker the gateway e2e stubs already
             * use, so the two halves of the chain speak one language. */
            int mock_cached = 0;
            {
                const char *m = strstr(mock_user, "[[HIT:");
                if (m) {
                    int v = atoi(m + 6);
                    if (v > 0) mock_cached = v;
                }
            }
            /* Mock streaming: same markers, split into word-sized frames so
             * the SSE wire shape (≥2 deltas + trailer) is testable without
             * the 80GB GGUF (scripts/sse_smoke.sh). */
            if (want_stream) {
                idletoken_sse sse = { .fd = conn_fd, .anthropic = is_anthropic,
                                      .id = "mock" };
                sse.created = (long long)time(NULL);
                char full[4352];
                snprintf(full, sizeof(full), "[IDLETOKEN MOCK ENGINE] echo: %s", esc);
                sse_begin(&sse, 0);
                sse_stream_words(&sse, full);
                sse_finish(&sse, 0, 0, 1, mock_cached);
                fprintf(stderr, "coord: chat: MOCK stream reply "
                                "(engine absent, IDLETOKEN_MOCK_OK set), "
                                "cached_tokens=%d\n", mock_cached);
                free(req.body);
                return;
            }
            char body[8192];
            int bl;
            if (is_anthropic) {
                bl = snprintf(body, sizeof(body),
                    "{\"id\":\"msg_idletoken_mock\",\"type\":\"message\","
                     "\"role\":\"assistant\",\"model\":\"%s\","
                     "\"content\":[{\"type\":\"text\","
                                    "\"text\":\"[IDLETOKEN MOCK ENGINE] echo: %s\"}],"
                     "\"stop_reason\":\"end_turn\","
                     "\"usage\":{\"input_tokens\":0,\"output_tokens\":0},"
                     "\"cache_hit\":%s,\"cached_tokens\":%d}",
                    coord_model()->id, esc,
                    mock_cached > 0 ? "true" : "false", mock_cached);
            } else {
                bl = snprintf(body, sizeof(body),
                    "{\"id\":\"chatcmpl_idletoken_mock\",\"object\":\"chat.completion\","
                     "\"created\":%lld,\"model\":\"%s\","
                     "\"choices\":[{\"index\":0,"
                                    "\"message\":{\"role\":\"assistant\","
                                    "\"content\":\"[IDLETOKEN MOCK ENGINE] echo: %s\"},"
                                    "\"finish_reason\":\"stop\"}],"
                     "\"usage\":{\"prompt_tokens\":0,\"completion_tokens\":0,"
                                 "\"total_tokens\":0},"
                     "\"cache_hit\":%s,\"cached_tokens\":%d}",
                    (long long)time(NULL), coord_model()->id, esc,
                    mock_cached > 0 ? "true" : "false", mock_cached);
            }
            fprintf(stderr, "coord: chat: MOCK reply (engine absent, "
                            "IDLETOKEN_MOCK_OK set), cached_tokens=%d\n", mock_cached);
            if (bl > 0 && (size_t)bl < sizeof(body))
                idletoken_http_send_json(conn_fd, 200, body, (size_t)bl);
            else
                idletoken_http_send_error(conn_fd, 500, "mock response too large");
            free(req.body);
            return;
        }
        idletoken_http_send_error(conn_fd, 503,
                               "coord tokenizer engine not loaded; cannot tokenize");
        free(req.body);
        return;
    }

    /* POST /idletoken/v1/tokenize {"text":"..."} -> {"tokens":N} — billing/metering
     * endpoint (integration-plan 2.3). Counts RAW text tokens through the
     * engine's own vocab so the platform's metering shares the engine's token
     * definition; chat-template overhead is deliberately excluded (the
     * platform meters user-visible text, not our prompt framing). */
    if (is_tokenize) {
        char *text = malloc(req.body_len + 1);
        if (!text) {
            idletoken_http_send_error(conn_fd, 500, "oom");
            free(req.body);
            return;
        }
        text[0] = '\0';
        if (req.body && req.body_len > 0)
            idletoken_http_json_extract_str((const char *)req.body, req.body_len,
                                         "text", text, req.body_len + 1);
        if (!text[0]) {
            idletoken_http_send_error(conn_fd, 400, "missing or empty 'text' field");
            free(text);
            free(req.body);
            return;
        }
        int n_tok;
        if (coord_xtok) {
            /* ds4x: count via the byte-BPE encoder (special-token aware). Two
             * passes — size then fill — so long inputs aren't truncated. */
            int64_t got = ds4x_tok_encode(coord_xtok, text, NULL, 0);
            n_tok = got < 0 ? 0 : (int)got;
        } else {
            ds4_tokens toks = {0};
            ds4_tokenize_text(coord_engine, text, &toks);
            n_tok = toks.len;
            ds4_tokens_free(&toks);
        }
        char body[128];
        int bl = snprintf(body, sizeof(body),
                          "{\"tokens\":%d,\"model\":\"%s\"}",
                          n_tok, coord_model()->id);
        idletoken_http_send_json(conn_fd, 200, body, (size_t)bl);
        free(text);
        free(req.body);
        return;
    }

    /* POST /v1/messages/count_tokens -> {"input_tokens":N} — Anthropic
     * compatible (docs/api-surface.md §6). Takes the same body as
     * /v1/messages.
     *
     * Counts the prompt the chat path would ACTUALLY prefill (same helper,
     * chat template and all), not the raw message text: its only use is
     * context budgeting, and a number that disagrees with what gets prefilled
     * would be worse than none. This is also why it does not reuse
     * /idletoken/v1/tokenize — that one deliberately excludes the template
     * framing, because the platform meters user-visible text.
     *
     * Needs no cluster: tokenizing is local to the coordinator, so a
     * --tokenizer-only instance answers this too. */
    if (is_count_tok) {
        ds4_tokens cprompt = {0};
        char cfirst[128] = "";
        if (coord_encode_request_prompt(coord_engine, coord_xtok, req.body, req.body_len,
                                        1, &cprompt,
                                        cfirst, sizeof(cfirst), NULL) != 0) {
            idletoken_http_send_error(conn_fd, 400, "missing or empty 'messages'/'content'");
            ds4_tokens_free(&cprompt);
            free(req.body);
            return;
        }
        char body[128];
        int bl = snprintf(body, sizeof(body), "{\"input_tokens\":%d}", cprompt.len);
        idletoken_http_send_json(conn_fd, 200, body, (size_t)bl);
        ds4_tokens_free(&cprompt);
        free(req.body);
        return;
    }

    /* Chat needs an attached cluster. A --tokenizer-only coordinator (the
     * platform's metering instance) has none — refuse honestly instead of
     * dereferencing a NULL worker table. */
    if (n <= 0 || !ws || !lbuf) {
        idletoken_http_send_error(conn_fd, 503,
                               "no cluster attached (tokenizer-only coordinator)");
        free(req.body);
        return;
    }

    /* Cap = min(hard cap, remaining context). The hard cap went from 256 to 4096
     * (256 is nowhere near enough for coding); at the same time prompt+decode
     * must not exceed ctx, which would overflow the KV. On a cache hit
     * running_pos already sits past the prefix, so headroom is computed from it.
     * IDLETOKEN_MAX_DECODE overrides. */
    /* The ceiling is configuration now, not a constant: --max-decode carries
     * the user's setting in from the client, and 0 means "only the context
     * bounds this". IDLETOKEN_MAX_DECODE still wins for ops on a running box. */
    int hard_cap = g_max_decode > 0 ? g_max_decode : INT_MAX;
    { const char *mc = getenv("IDLETOKEN_MAX_DECODE");
      if (mc && atoi(mc) > 0) hard_cap = atoi(mc); }

    /* No max_tokens in the request = "generate until EOS or the context runs
     * out" -- what OpenAI clients, llama.cpp (n_predict -1) and Ollama all
     * assume. It used to default to **16**, so every reply to a client that
     * omitted the field was chopped after a few words with finish_reason
     * "length". Anthropic makes the field mandatory, so Claude Code never hit
     * it; a plain OpenAI client hit it every single time -- on the one endpoint
     * this product advertises as OpenAI-compatible.
     * The ctx-headroom clamp further down is what keeps "until the context runs
     * out" from overflowing the KV. */
    int max_tokens = extract_int_field((const char *)req.body,
                                       req.body ? req.body_len : 0,
                                       "max_tokens", 0);
    if (max_tokens < 1) max_tokens = hard_cap;
    if (max_tokens > hard_cap) max_tokens = hard_cap;

    const uint64_t req_id = ((uint64_t)time(NULL) << 16) ^ (uint64_t)*running_pos;

    /* 1. Encode prompt with the chat template -- the full multi-turn messages
     *    array when present (the precondition for KV prefix reuse: each turn of a
     *    continuing conversation must render the same prefix). With no messages
     *    array we fall back to the old single-content path, for compatibility
     *    with older clients and scripts. */
    ds4_tokens prompt = {0};
    char first_text[128] = "";  /* for the log summary */
    int n_msgs = 0;
    if (coord_encode_request_prompt(coord_engine, coord_xtok, req.body, req.body_len,
                                    is_anthropic, &prompt,
                                    first_text, sizeof(first_text), &n_msgs) != 0) {
        idletoken_http_send_error(conn_fd, 400, "missing or empty 'content' field");
        ds4_tokens_free(&prompt);
        free(req.body);
        return;
    }
    if (prompt.len <= 0) {
        idletoken_http_send_error(conn_fd, 500, "tokenizer produced empty prompt");
        ds4_tokens_free(&prompt);
        free(req.body);
        return;
    }
    /* The prompt's TEXT is deliberately not logged.
     *
     * This line used to print the first 40 characters of every request. On a
     * machine that shares compute, that is somebody else's prompt written to
     * this operator's disk: the sealed envelope keeps it off the wire, the
     * agent hands it to us over loopback, and then the log copied it back out.
     * "The coordinator has a momentary plaintext window" was true; the window
     * just had a tape recorder pointed at it.
     *
     * The excerpt survives as an opt-in debugging aid, and ONLY for requests
     * POSITIVELY attributed to this machine. The old test was `!from_platform`
     * — "the sender did not claim to be the platform" — which is the absence of
     * a claim, not a fact, and an agent that stripped its header defeated it
     * (PROV-28). Now an unattributed request is excluded too, and a --shared
     * machine gets no excerpts at all (prompt_excerpt_log_on()).
     * Counts stay unconditional -- they are what operating the thing needs. */
    if (prompt_excerpt_log_on() && origin == IDLETOKEN_ORIGIN_LOCAL) {
        fprintf(stderr, "coord: chat: tokenized %d-tok prompt (%d msgs) text=%.40s%s\n",
                prompt.len, n_msgs > 0 ? n_msgs : 1, first_text,
                strlen(first_text) > 40 ? "..." : "");
    } else {
        fprintf(stderr, "coord: chat: tokenized %d-tok prompt (%d msgs)\n",
                prompt.len, n_msgs > 0 ? n_msgs : 1);
    }

    /* The prompt must FIT THE CONTEXT, with room left to actually answer.
     *
     * Nothing downstream checked this. Prefill would drive the KV cursor
     * straight past ctx_size, the workers write beyond the allocation they
     * were assigned, and the request dies as a bare "cluster prefill failed"
     * -- or, worse, comes back with quiet garbage. The normal way to reach it
     * is simply a conversation that got long: the client resends the whole
     * history every turn, so an old thread eventually exceeds the window while
     * a fresh one still works. That asymmetry ("old chats are broken, new
     * chats are fine") is impossible to interpret from the old message.
     *
     * Switching models makes it arrive sooner: ctx_size is clamped to the
     * lesser of the model's ability and the selected product context at
     * startup, so the same conversation that fitted before can stop fitting
     * after a switch, with nothing on screen connecting the two events.
     *
     * Deliberately placed BEFORE the SSE head goes out, so this is still a
     * real HTTP status rather than an error smuggled through the stream. */
    {
        /* Room for a reply worth having; below this the answer is a stub and
         * "it fits" would be a technicality. */
        const int min_reply = 16;
        if (prompt.len + min_reply > (int)ctx_size) {
            /* JSON, not send_error's text/plain: every client on both wire
             * protocols reads errors out of {"error":{"message":...}}, and a
             * bare text body reaches the user as "unexpected response" with the
             * explanation buried inside it. No escaping needed — the message is
             * assembled here from a literal and three integers. */
            char body[420];
            int bl = snprintf(body, sizeof(body),
                "{\"error\":{\"type\":\"context_length_exceeded\",\"message\":"
                "\"This conversation needs %d tokens but the cluster is running a "
                "%u-token context. Start a new conversation, or raise the context "
                "tier in Settings and restart the cluster.\"},"
                "\"prompt_tokens\":%d,\"context_size\":%u}",
                prompt.len + min_reply, ctx_size, prompt.len, ctx_size);
            fprintf(stderr, "coord: chat: prompt %d tok + %d reserve > ctx %u -> 413\n",
                    prompt.len, min_reply, ctx_size);
            if (bl > 0 && bl < (int)sizeof(body))
                idletoken_http_send_json(conn_fd, 413, body, (size_t)bl);
            else
                idletoken_http_send_error(conn_fd, 413, "conversation too long for the context");
            ds4_tokens_free(&prompt);
            free(req.body);
            return;
        }
    }

    /* 1b. Select a sequence slot and decide on KV prefix reuse (see the
     *      coord_kv_slot comment at the top of this file). v4 multi-sequence:
     *      look for a slot that can **strictly extend** this prompt (evicting an
     *      LRU slot if none can), and on a hit prefill only the suffix. With
     *      g_n_slots==1 this is exactly equivalent to v3. */
    const int sel = kv_pick_slot(prompt.v, (uint32_t)prompt.len);
    if (sel < 0) {
        /* Every slot is held by an in-flight request. This is unreachable under
         * serial execution (nothing else is in flight when we arrive) and only
         * happens once E3.3 interleaves. Replying 429 honestly, so upstream
         * retries or switches machines, beats grabbing a slot that is being
         * written -- that would have both sides clobber each other's KV and
         * produce **silently** wrong output. */
        long long est = (long long)(g_stats.service_ms_ewma > 0
                                    ? g_stats.service_ms_ewma : 1000.0);
        /* The cluster path's half of the same overflow trigger as the llamacpp
         * relay's admission gate: "every sequence slot is taken" is this path's
         * spelling of "full", and the request is parsed, so its origin is
         * readable. Same rules, same order, one predicate — see
         * idletoken_overflow_should_forward. */
        const char *ovf_why = "off";
        if (idletoken_overflow_should_forward(origin, want_stream, est, hops_in, &ovf_why)) {
            if (coord_overflow_relay(conn_fd, &req, is_anthropic, want_stream,
                                     coord_next_req_id(), hops_in,
                                     NULL, 0) == 0) {
                ds4_tokens_free(&prompt);
                free(req.body);
                return;
            }
        } else if (idletoken_overflow_enabled()) {
            fprintf(stderr, "coord: overflow: not forwarding — %s\n", ovf_why);
        }
        /* Header and body written separately, Content-Length from strlen -- the
         * same shape as the 429 for a full intake queue. A hardcoded length that
         * does not match yields half a response, which the client sees only as a
         * truncated connection: harder to diagnose than the 429 itself. */
        static const char busy_body[] =
            "{\"error\":{\"message\":\"all sequence slots busy\"}}";
        char hdr[256];
        int hl = snprintf(hdr, sizeof(hdr),
            "HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\n"
            "Retry-After: %lld\r\nX-IdleToken-Est-Wait-Ms: %lld\r\n"
            "Content-Length: %zu\r\nConnection: close\r\n\r\n",
            (est + 999) / 1000, est, sizeof(busy_body) - 1);
        if (hl > 0 && hl < (int)sizeof(hdr)) {
            ssize_t w1 = write(conn_fd, hdr, (size_t)hl);              (void)w1;
            ssize_t w2 = write(conn_fd, busy_body, sizeof(busy_body) - 1); (void)w2;
        }
        fprintf(stderr, "coord: every sequence slot is in flight -> 429, est_wait=%lldms\n", est);
        ds4_tokens_free(&prompt);
        free(req.body);
        return;
    }
    coord_kv_slot *hs = &g_slots[sel];
    hs->used_at = ++g_slot_clock;
    hs->in_flight = 1;          /* cleared only in coord_req_finish */
    uint32_t cached_tokens = 0;
    int      cache_hit = 0;
    if (kv_slot_extends(sel, prompt.v, (uint32_t)prompt.len)) {
        cache_hit = 1;
        cached_tokens = hs->len;
        fprintf(stderr, "coord: chat: KV prefix hit on slot %d — reuse %u tok, prefill %d new\n",
                sel, cached_tokens, prompt.len - (int)cached_tokens);
    } else {
        /* A miss means this slot starts a new session: reset the KV cursor to
         * zero. The first prefill chunk carries is_first_chunk, and a REAL worker
         * that receives it calls ds4_session_rewind(0) on **that sequence's**
         * session to clear the compressed layers' rolling state. That also fixes
         * two hazards of the old build at once: cross-session KV contamination (a
         * new request blindly appending after the old session, with attention
         * seeing the old content) and infer_pos growing without ever resetting
         * until it filled ctx. */
        if (hs->pos != 0)
            fprintf(stderr, "coord: chat: KV miss on slot %d — rewind to pos 0 (was %u)\n",
                    sel, hs->pos);
        hs->pos = 0;
    }
    const int fresh_start = !cache_hit;
    const uint32_t hist_base_this = cache_hit ? hs->base : hs->pos;
    const uint8_t  seq_id = (uint8_t)sel;

    /* 2. Chunked prefill: same chunk boundaries as official single-machine
     *    ds4 (ds4_prefill_chunk_cap_for_ctx), so the batched kernels — and
     *    therefore the numerics — match the baseline exactly. The final
     *    chunk's argmax becomes the first sampled token. */
    uint32_t out_tok = 0;
    int prefill_rc = 0;
    /* Open the stream BEFORE prefill, not after it.
     *
     * Everything above this point can still fail with a real HTTP status (400
     * bad request, 429 no free slot, ...), which is why the head goes out here
     * and not earlier. From here on the status is committed to 200 and failures
     * have to be reported as SSE `error` events — see the prefill_rc branch.
     *
     * What this buys: the client gets bytes immediately and a progress tick per
     * chunk, instead of a silent socket for the entire prefill. See
     * sse_prefill_tick for the failure this fixes. */
    idletoken_sse pre_sse = (idletoken_sse){ .fd = conn_fd, .anthropic = is_anthropic };
    snprintf(pre_sse.id, sizeof(pre_sse.id), "%llu", (unsigned long long)req_id);
    pre_sse.created = (long long)time(NULL);
    if (want_stream) {
        sse_begin(&pre_sse, prompt.len);
        sse_prefill_tick(&pre_sse, (int)cached_tokens, prompt.len, (int)cached_tokens);
    }
    /* Per-token prefill fallback: feed the prompt one token at a time through
     * the DECODE path (single-token INFER) instead of batched chunks. Slower
     * and numerically slightly different (per-token vs batched FP8 rounding),
     * but it avoids the batch-prefill kernels — useful for a heterogeneous
     * cluster where some GPU (e.g. an sm_75 Turing card) mishandles the batched
     * prefill path. Set IDLETOKEN_NO_CHUNKED_PREFILL=1 to force it. */
    uint32_t chunk_cap = ds4_prefill_chunk_cap_for_ctx((int)ctx_size);
    if (chunk_cap == 0) chunk_cap = 1;
    if (getenv("IDLETOKEN_NO_CHUNKED_PREFILL")) chunk_cap = 1;
    /* On a hit we start past the common prefix (KV [base, base+cached) is already
     * materialized, so we simply continue); for a new session (fresh_start) the
     * first chunk carries is_first_chunk, which makes the worker rewind. */
    for (int off = (int)cached_tokens; off < prompt.len; ) {
        uint32_t chunk = (uint32_t)(prompt.len - off);
        if (chunk > chunk_cap) chunk = chunk_cap;
        int first = fresh_start && off == (int)cached_tokens;
        int rc = coord_infer_round(ws, n, req_id ^ (uint64_t)off, hs->pos,
                                   (const uint32_t *)&prompt.v[off], chunk,
                                   first, seq_id, lbuf, lbuf_cap, &out_tok);
        if (rc != 0) { prefill_rc = -1; break; }
        hs->pos += chunk;
        off += (int)chunk;
        if (want_stream) {
            sse_prefill_tick(&pre_sse, off, prompt.len, (int)cached_tokens);
            /* The tick is also how we notice the client left. A client that
             * gave up (its own read timeout, or the user closing the window)
             * used to go unnoticed until the first decode write, so the cluster
             * ground through the rest of a prefill nobody would ever read —
             * and the user's NEXT request queued behind that ghost, which is
             * how one timeout turns into a cascade of them. */
            if (pre_sse.failed) {
                fprintf(stderr, "coord: chat: client hung up during prefill "
                                "(%d/%d tok) — abandoning the request\n", off, prompt.len);
                prefill_rc = -2;
                break;
            }
        }
    }
    if (prefill_rc != 0) {
        kv_slot_reset(sel);  /* how far the KV actually got is unknown: invalidate this slot's history conservatively */
        hs->in_flight = 0;   /* the slot MUST be released: miss one early-return
                              * path and a slot leaks permanently, until enough
                              * have leaked that everything 429s -- with no clue
                              * which path leaked them */
        *running_pos = hs->pos;
        /* prefill_rc == -2 is "the client is already gone": there is nobody to
         * tell, and writing more only produces another EPIPE. */
        if (prefill_rc != -2) {
            if (want_stream) {
                /* The 200 + head already went out, so the honest channel is the
                 * stream. A bare socket close here would look to the client
                 * like a successful empty reply. */
                sse_error(&pre_sse, "cluster prefill failed");
                sse_finish(&pre_sse, prompt.len, 0, 0, 0);
            } else {
                idletoken_http_send_error(conn_fd, 503, "cluster prefill failed");
            }
        }
        ds4_tokens_free(&prompt);
        free(req.body);
        return;
    }

    /* 3. Decode loop, streaming-aware. The SSE head + preamble went out before
     *    prefill (see pre_sse above), so a prefill failure is an SSE `error`
     *    event rather than an HTTP 503. Each sampled token is detokenized immediately
     *    (ds4_token_text) and accumulated into text_out for the non-stream
     *    body/logs; with "stream":true it is ALSO pushed as one SSE frame,
     *    held back only while it ends mid-UTF-8-sequence (BPE tokens can
     *    split one Unicode char across frames otherwise). */
    /* 3. Decode and reply: handed to the decoder built on coord_req (defined
     *    above in this file). From here on, all of a request's state lives in `r`
     *    rather than in this function's locals -- the precondition for E3 (PP
     *    micro-batching): the executor can only hold K requests and interleave
     *    between them if each request's state is an object that can be put down
     *    and picked back up. Today the call is still inline and strictly one at a
     *    time, behaving exactly as before the refactor.
     *    Note: freeing prompt / req.body / generated and sending the HTTP
     *    response are entirely the decoder's responsibility; this function must
     *    not touch them afterwards. */
    coord_req r = (coord_req){0};
    r.conn_fd        = conn_fd;
    r.is_anthropic   = is_anthropic;
    r.want_stream    = want_stream;
    r.sse            = pre_sse;   /* head + preamble already on the wire */
    r.sse_started    = 1;
    r.req_id         = req_id;
    r.sel            = sel;
    r.hs             = hs;
    r.seq_id         = seq_id;
    r.cache_hit      = cache_hit;
    r.cached_tokens  = cached_tokens;
    r.hist_base_this = hist_base_this;
    r.prompt         = prompt;
    r.http_body      = req.body;
    r.max_tokens     = max_tokens;
    r.next_token     = (int)out_tok;
    r.exec_start_ms  = exec_start_ms;
    const coord_exec x = {
        ws, n, lbuf, lbuf_cap, running_pos, coord_engine, coord_xtok, ctx_size,
    };
    if (out_parked) {
        coord_req *hr = malloc(sizeof(*hr));
        if (hr) {
            *hr = r;
            if (coord_req_begin(hr, &x) == 0) { *out_parked = hr; return; }
            free(hr);          /* a failed begin already cleaned up (reply, free, slot release) */
            return;
        }
        /* malloc failed: fall back to inline execution rather than dropping the request. */
    }
    coord_req_decode_and_reply(&r, &x);
}

/* --- llamacpp single-machine mode (v2 rebuild WS-B1+B3) --------------------
 *
 * No workers, no cluster wait: spawn + supervise a local idletoken-server (the
 * sidecar module owns that lifecycle) and serve the coordinator's own HTTP
 * surface on top of it. The serve loop mirrors --tokenizer-only: synchronous,
 * one connection at a time — idletoken-server does its own request batching, so
 * the coordinator adds no interleaving of its own here.
 *
 * Returns the process exit code. */
/* SIGINT/SIGTERM in llamacpp mode: set a flag and let accept() return EINTR,
 * so the serve loop breaks and the sidecar shutdown actually runs. Without
 * this, killing the coordinator orphaned the idletoken-server child — found in
 * the very first smoke run of this mode. */
static volatile sig_atomic_t g_llama_stop_sig;
static void llama_stop_handler(int sig) { (void)sig; g_llama_stop_sig = 1; }

/* --- rpc worker health attribution (WS-C, cluster mode only) ---------------
 *
 * When the engine sidecar leaves READY in cluster mode, the one question the
 * operator has is "WHICH machine is the problem?" — and idletoken-server's own log
 * only says an RPC endpoint failed, with no machine name. This thread watches
 * the sidecar state and, on a transition into RESTARTING/FAILED, TCP-probes
 * every worker endpoint and prints a per-machine verdict. A plain TCP connect
 * cannot check TLS credentials (the PSK handshake happens deeper), so the
 * reachable-but-failing case names the credential as the next suspect.
 * Runs on Windows too (winpthread is linked; sleep() is shimmed) — a Windows
 * coordinator is a supported configuration since 2026-08-15 and its operator
 * needs the same per-machine verdict. */
static void *rpc_peer_monitor(void *arg) {
    (void)arg;
    idletoken_llama_state last = IDLETOKEN_LLAMA_OFF;
    for (;;) {
        sleep(2);
        idletoken_llama *lc = g_llama;
        if (!lc) return NULL;
        idletoken_llama_state st = idletoken_llama_get_state(lc);
        if (st != last &&
            (st == IDLETOKEN_LLAMA_RESTARTING || st == IDLETOKEN_LLAMA_FAILED)) {
            fprintf(stderr, "coord: engine is %s — probing the %d rpc worker(s):\n",
                    idletoken_llama_state_name(st), g_n_rpc_peers);
            for (int i = 0; i < g_n_rpc_peers; i++) {
                int fd = idletoken_connect_tcp(g_rpc_peers[i].endpoint);
                if (fd < 0) {
                    fprintf(stderr,
                            "coord:   worker %s (%s): UNREACHABLE — the machine is "
                            "down, its rpc-server died, or a firewall closed the "
                            "port\n",
                            g_rpc_peers[i].hostname, g_rpc_peers[i].endpoint);
                } else {
                    close(fd);
                    fprintf(stderr,
                            "coord:   worker %s (%s): TCP reachable — if the engine "
                            "keeps failing here, suspect its TLS credential (a "
                            "wrong GGML_RPC_PSK is refused at handshake); see the "
                            "engine log\n",
                            g_rpc_peers[i].hostname, g_rpc_peers[i].endpoint);
                }
            }
        }
        last = st;
    }
}

/* HEARTBEAT cadence on the worker control links. Workers give up after 60 s
 * of silence (four missed beats), so keep interval << timeout. */
#define IDLETOKEN_HB_INTERVAL_S 15

/* Send a HEARTBEAT frame down every live worker control link. Two jobs:
 * (a) a coordinator that hangs or gets SIGSTOPped keeps its sockets open —
 *     without traffic the workers cannot tell that from idling, and their
 *     rpc-server stays an open compute port with nobody accountable for it;
 * (b) a failed send is the earliest cross-check that a worker machine dropped
 *     — name the machine now, before the engine-level failure surfaces. */
static void llama_peers_heartbeat(time_t *last) {
    if (g_n_rpc_peers <= 0) return;
    time_t now = time(NULL);
    if (*last != 0 && now - *last < IDLETOKEN_HB_INTERVAL_S) return;
    *last = now;
    for (int i = 0; i < g_n_rpc_peers; i++) {
        if (g_rpc_peers[i].fd <= 0) continue;
        idletoken_msg_header h = {
            .magic = IDLETOKEN_PROTO_MAGIC,
            .version = IDLETOKEN_PROTO_VERSION,
            .msg_type = IDLETOKEN_MSG_HEARTBEAT,
            .payload_bytes = 0,
            .request_id = 0,
            .stage_id = IDLETOKEN_STAGE_COORD,
            .segment_id = IDLETOKEN_SEGMENT_NONE,
        };
        if (idletoken_send_msg(g_rpc_peers[i].fd, &h, NULL, 0) != 0) {
            fprintf(stderr, "coord: heartbeat to %s (%s) failed: %s — that "
                            "machine is unreachable or its worker exited; if "
                            "generation stalls, that is the machine to check\n",
                    g_rpc_peers[i].hostname, g_rpc_peers[i].endpoint,
                    strerror(errno));
            g_rpc_peers[i].fd = -1;
        }
    }
}

/* 1 s readability wait on the HTTP listener, so the accept loop has a pulse
 * for heartbeats and signal checks even with no traffic. Same dual-platform
 * shape as the worker's rpc_coord_readable. */
static int llama_lfd_readable(int fd, int timeout_ms) {
#ifdef _WIN32
    fd_set rd;
    struct timeval tv = { timeout_ms / 1000, (timeout_ms % 1000) * 1000 };
    FD_ZERO(&rd);
    FD_SET((SOCKET)fd, &rd);
    return select(0, &rd, NULL, NULL, &tv) > 0;
#else
    struct pollfd pfd = { .fd = fd, .events = POLLIN, .revents = 0 };
    int pr = poll(&pfd, 1, timeout_ms);
    return pr > 0 && (pfd.revents & (POLLIN | POLLHUP | POLLERR));
#endif
}

/* Same pulse, two listeners: the TCP API and (shared mode) the unix socket the
 * platform agent hands plaintext over. Returns the fd that is ready, or -1.
 * `b` < 0 degrades to the single-listener case, so the local-only path is
 * unchanged. */
static int llama_lfd_readable2(int a, int b, int timeout_ms) {
    if (b < 0) return llama_lfd_readable(a, timeout_ms) ? a : -1;
#ifdef _WIN32
    /* Winsock requires every socket in a select call to share a provider.
     * AF_INET and AF_UNIX do not, even on machines where a mixed set appears
     * to work. Poll them independently within one monotonic budget, and give
     * both listeners turns when a local TCP burst coincides with relay work. */
    static int prefer_unix = 0; /* only the accept thread calls this function */
    const ULONGLONG end = GetTickCount64() + (timeout_ms > 0 ? (DWORD)timeout_ms : 0);
    for (;;) {
        int tcp_ready = llama_lfd_readable(a, 0);
        int unix_ready = llama_lfd_readable(b, 0);
        if (tcp_ready || unix_ready) {
            int chosen = unix_ready && (!tcp_ready || prefer_unix) ? b : a;
            prefer_unix = chosen == a;
            return chosen;
        }
        ULONGLONG now = GetTickCount64();
        if (now >= end) return -1;
        DWORD left = (DWORD)(end - now);
        Sleep(left < 10 ? left : 10);
    }
#else
    struct pollfd pfd[2] = {
        { .fd = a, .events = POLLIN, .revents = 0 },
        { .fd = b, .events = POLLIN, .revents = 0 },
    };
    if (poll(pfd, 2, timeout_ms) <= 0) return -1;
    const short hit = POLLIN | POLLHUP | POLLERR;
    if (pfd[0].revents & hit) return a;
    if (pfd[1].revents & hit) return b;
    return -1;
#endif
}

/* Hash `bin` and compare it with the digest recorded beside it as
 * `<bin>.sha256` at staging time (scripts/stage_sidecars.sh). Fills
 * g_engine_unverified with a sentence when they do not agree — or when there
 * is nothing to compare against, which is the same answer for our purpose:
 * this machine cannot show the engine is the shipped one.
 *
 * The baseline file is in the format `shasum -a 256` prints, so a provider can
 * reproduce the verdict with one command instead of taking ours on trust.
 *
 * Reuses idletoken_gguf_file_sha256 rather than growing a second file-hashing
 * loop: its header warns the call is too slow for a startup path, which is
 * about 80 GiB models — the engine binary is ~17 MiB and hashes in
 * milliseconds. One implementation of a digest, always (idletoken_sha256.h). */
/* Is `gguf` a LOCAL LAYER VIEW (src/common/weights.c) rather than a model file?
 *
 * A view is a worker's partial copy: the layers it owns are present, the rest
 * of the file is holes. weights.c publishes `<file>.done` beside every view it
 * builds, "IDLETOKEN_LOCAL_VIEW_V1 <index-hash> <layers-covered> <bytes>", and
 * that marker is the only thing that distinguishes a view from the model: same
 * name shape, same apparent size, loads without a complaint, then produces
 * fluent nonsense (measured 2026-09-22 on the DGX: perplexity 19.2 against a
 * band of 2.97 -- on CPU too, so it was the file, not the GPU). Only the exact
 * marker counts; a missing or foreign `.done` file is "not a view". */
static int coord_gguf_is_local_view(const char *gguf, unsigned *covered) {
    char marker[1300];
    if (snprintf(marker, sizeof marker, "%s.done", gguf) >= (int)sizeof marker) return 0;
    FILE *f = fopen(marker, "r");
    if (!f) return 0;
    unsigned long long h = 0, sz = 0;
    unsigned cov = 0;
    int n = fscanf(f, "IDLETOKEN_LOCAL_VIEW_V1 %llx %u %llu", &h, &cov, &sz);
    fclose(f);
    if (n != 3) return 0;
    if (covered) *covered = cov;
    return 1;
}

static void engine_integrity_check(const char *bin) {
    g_engine_unverified[0] = '\0';

    char base_path[600];
    snprintf(base_path, sizeof(base_path), "%s.sha256", bin);
    FILE *f = fopen(base_path, "rb");
    if (!f) {
        snprintf(g_engine_unverified, sizeof(g_engine_unverified),
                 "no recorded digest for the engine binary (looked for %s)",
                 base_path);
        return;
    }
    char line[256] = "";
    char *got = fgets(line, sizeof(line), f);
    fclose(f);
    char want[65] = "";
    if (!got || sscanf(line, "%64s", want) != 1 || strlen(want) != 64) {
        snprintf(g_engine_unverified, sizeof(g_engine_unverified),
                 "the recorded engine digest %s is not a SHA-256", base_path);
        return;
    }

    uint8_t d[32];
    char herr[200] = "";
    if (idletoken_gguf_file_sha256(bin, d, 0, herr, sizeof herr) != 0) {
        snprintf(g_engine_unverified, sizeof(g_engine_unverified),
                 "cannot hash the engine binary (%s)", herr);
        return;
    }
    char have[65];
    for (int i = 0; i < 32; i++) snprintf(have + i * 2, 3, "%02x", d[i]);
    /* Case-insensitive: some tools print upper-case hex, and a digest that
     * matches byte-for-byte must not be rejected over that. */
    for (int i = 0; i < 64; i++)
        if (want[i] >= 'A' && want[i] <= 'F') want[i] = (char)(want[i] - 'A' + 'a');
    if (strcmp(have, want) != 0) {
        snprintf(g_engine_unverified, sizeof(g_engine_unverified),
                 "the engine binary does not match the digest recorded with it "
                 "(expected %.16s…, found %.16s…)", want, have);
    }
}

/* HTTP workers are deliberately wider than the one local inference slot.
 * Queued chat requests spend most of their time waiting on shared-compute
 * scheduling, while health/stats must remain responsive.  The handoff queue
 * itself is dynamically allocated and has no capacity rejection. */
#define LLAMA_POOL_MAX_THREADS  16
#define LLAMA_CONTROL_THREADS  4
#define LLAMA_HEADER_WAIT_MS   30000

typedef struct llama_pending_conn {
    int fd;
    long long accepted_ms;
    struct llama_pending_conn *next;
} llama_pending_conn;

/* How many sequence slots to run with. plan.c still computes the resource
 * ceiling for diagnostics and controlled measurements, but the product policy
 * is one local sequence: a second local request is cheaper and safer to hand to
 * platform overflow than to reserve another full KV window on the home GPU.
 *
 * IDLETOKEN_LLAMA_SLOTS is an escape hatch for measurement (the -np 1/2/4
 * throughput curve), not a setting: it is deliberately absent from the client
 * UI because the shipped local width is fixed at one. */
static int llama_decide_slots(int autov, const idletoken_node_mem *node,
                              const idletoken_llm_model_size *msize,
                              uint32_t ctx_size, const char *what) {
    const char *env = getenv("IDLETOKEN_LLAMA_SLOTS");
    if (env && env[0]) {
        int v = atoi(env);
        if (v >= 1 && v <= IDLETOKEN_LLAMA_SLOT_CAP) {
            fprintf(stderr, "coord: IDLETOKEN_LLAMA_SLOTS=%d overrides the "
                            "derived %d sequence slot(s) — test override, not a "
                            "supported setting\n", v, autov);
            return v;
        }
        fprintf(stderr, "coord: ignoring IDLETOKEN_LLAMA_SLOTS='%s' (want 1..%d)\n",
                env, IDLETOKEN_LLAMA_SLOT_CAP);
    }
    /* Print the pool the KV is BUDGETED AGAINST, and name it. "94.00 GiB
     * usable" and "16.00 GiB of VRAM" are two different honesties, and on the
     * machine that froze in 2026-08-18 the log said the first while the engine
     * allocated in the second. */
    const uint64_t pool = idletoken_llama_kv_pool(node);
    fprintf(stderr,
            "coord: local policy: 1 sequence slot at ctx %u (%s; resources "
            "could hold %d): %.2f GiB of %s for KV, %.1f KiB of KV per token%s; "
            "simultaneous local work uses platform overflow\n",
            ctx_size, what, autov, (double)pool / 1073741824.0,
            node && !node->unified ? "VRAM" : "unified memory",
            (double)msize->kv_bytes_per_token / 1024.0,
            msize->kv_bytes_per_token == 0
                ? " unknown -> 1 slot (a KV cost we cannot compute is a reason "
                  "to open fewer slots, not more)" : "");
    return 1;
}

/* A busy inference queue and interrupted uploads must not consume the workers
 * that answer health/stats. Headers wait without a worker; complete bodyless
 * control reads use a separate pool. Both paths retain the ordinary parser,
 * Origin/token/admission checks and per-request cancellation. */
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    llama_pending_conn *head, *tail;
    int  len, stop;
    /* Serving parameters, fixed for the process's lifetime. */
    uint32_t    ctx_size;
    const char *api_token;
    uint32_t    running_pos;
} llama_http_pool;
static llama_http_pool g_llpool, g_llcontrol;

static void llama_pool_init(llama_http_pool *pool, uint32_t ctx_size, const char *api_token) {
    memset(pool, 0, sizeof(*pool));
    pthread_mutex_init(&pool->mu, NULL);
    pthread_cond_init(&pool->cv, NULL);
    pool->ctx_size = ctx_size;
    pool->api_token = api_token;
}

static void *llama_pool_worker(void *ud) {
    llama_http_pool *pool = ud;
    for (;;) {
        pthread_mutex_lock(&pool->mu);
        while (pool->len == 0 && !pool->stop)
            pthread_cond_wait(&pool->cv, &pool->mu);
        if (pool->len == 0) { pthread_mutex_unlock(&pool->mu); return NULL; }
        llama_pending_conn *pending = pool->head;
        int cfd = pending->fd;
        pool->head = pending->next;
        if (!pool->head) pool->tail = NULL;
        pool->len--;
        pthread_mutex_unlock(&pool->mu);
        free(pending);

        /* This bounds input inactivity only. Waiting for admission and engine
         * generation retain their existing cancellation/budget semantics. */
        if (idletoken_set_recv_timeout(cfd, LLAMA_HEADER_WAIT_MS) != 0) {
            idletoken_http_send_error(cfd, 500, "cannot configure the HTTP upload deadline");
            idletoken_close_fd(cfd);
            continue;
        }
        handle_http_request(cfd, NULL, 0, NULL, 0, &pool->running_pos,
                            NULL, NULL, pool->ctx_size,
                            pool->api_token, NULL);
        /* This thread is done with whatever capability it spent. Called here,
         * once, rather than at each of handle_http_request's many returns:
         * every one of those would have to remember, and the one that forgot
         * would leave this machine permanently "busy with platform work" and
         * therefore permanently unable to borrow (PROV-28's fee-expansion rule
         * failing closed forever is still a failure). */
        idletoken_admission_request_end();
        /* idletoken_close_fd, not close(): on Windows this fd is a SOCKET and
         * CRT close() treats it as a CRT fd index — it leaks the socket and,
         * when the handle value lands inside the CRT fd table, closes some
         * unrelated open file instead. Same class as the agent's recv() fix. */
        idletoken_close_fd(cfd);
    }
}

/* Transfer an existing intake node; there is no inference queue capacity cut. */
static void llama_pool_push(llama_http_pool *pool, llama_pending_conn *pending) {
    pending->next = NULL;
    pthread_mutex_lock(&pool->mu);
    if (pool->tail) pool->tail->next = pending;
    else pool->head = pending;
    pool->tail = pending;
    pool->len++;
    pthread_cond_signal(&pool->cv);
    pthread_mutex_unlock(&pool->mu);
}

static int llama_control_read(const uint8_t *head, size_t length) {
    char path[IDLETOKEN_HTTP_PATH_MAX];
    if (!idletoken_http_bodyless_get_path(head, length, path, sizeof path)) return 0;
    return !strcmp(path, "/health") || !strcmp(path, IDLETOKEN_PATH_STATS) ||
           !strcmp(path, "/v1/models") || !strcmp(path, IDLETOKEN_PATH_CAPABILITY) ||
           !strcmp(path, IDLETOKEN_PATH_CLUSTER);
}

/* Incomplete headers are network I/O, not admitted inference work. A bounded
 * header deadline releases abandoned preconnects without expiring queued chat.
 * Peeking leaves every policy header available to the normal serving parser. */
static void llama_intake_drain(llama_pending_conn **waiting) {
    uint8_t head[IDLETOKEN_HTTP_HEADERS_CAP];
    llama_pending_conn **link = waiting;
    const long long now = now_ms();
    while (*link) {
        llama_pending_conn *pending = *link;
        int fd = pending->fd, status = 0;
#ifdef _WIN32
        int got = recv((SOCKET)fd, (char *)head, sizeof head, MSG_PEEK);
        int again = got < 0 && (WSAGetLastError() == WSAEWOULDBLOCK || WSAGetLastError() == WSAEINTR);
#else
        ssize_t got = recv(fd, head, sizeof head, MSG_PEEK | MSG_DONTWAIT);
        int again = got < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR);
#endif
        size_t header_length = 0;
        for (size_t i = 0; got > 0 && i + 3 < (size_t)got; i++) {
            if (!memcmp(head + i, "\r\n\r\n", 4)) { header_length = i + 4; break; }
        }
        /* An oversized header is already enough input for the ordinary parser
         * to reject. Let its worker perform the bounded rejection drain so
         * Windows does not erase the 413 with an unread-data TCP reset. */
        if (header_length || got == (int)sizeof head) {
            *link = pending->next;
#ifdef _WIN32
            u_long blocking = 0;
            if (ioctlsocket((SOCKET)fd, FIONBIO, &blocking) != 0) {
                idletoken_close_fd(fd); free(pending); continue;
            }
#endif
            llama_pool_push(llama_control_read(head, header_length) ? &g_llcontrol : &g_llpool, pending);
            continue;
        }
        if ((got > 0 || again) && now - pending->accepted_ms >= LLAMA_HEADER_WAIT_MS) status = 408;
        else if (got > 0 || again) { link = &pending->next; continue; }
        *link = pending->next;
        if (status) {
            idletoken_http_send_error(fd, status, "request headers timed out");
            /* Peeked bytes are still unread. Half-close and drain them without
             * delaying the accept loop; otherwise Windows can erase the 408
             * with a TCP reset, or many simultaneous expiries stall controls. */
            idletoken_http_finish_rejection(fd, 0);
        }
        idletoken_close_fd(fd);
        free(pending);
    }
}

/* Name the precision this run serves, from the GGUF the engine will open.
 *
 * The cluster/ds4 path resolves the precision from the variant menu far below,
 * but every llamacpp path returns before it -- so /idletoken/v1/stats reported
 * `"quant":""` for every single-machine run. A served precision of "" is not a
 * small cosmetic gap: it is the field the platform's catalogue lists, the field
 * the pricing calibration compares against the SKU it claims to be measuring,
 * and — since it means "any precision" to the marketplace's routing filter —
 * the difference between selling one product and offering to sell all of them.
 * Q4_K_M and Q8_0 of one model are different products at different speeds, and
 * blank cannot be told from either.
 *
 * The matching itself lives in model.c (idletoken_model_quant_from_gguf, which
 * also states the file-name limit it accepts) so that the auto-generated
 * manifests this path actually runs on can borrow the registry's variant
 * table; the private copy that used to live here is what left the client's own
 * launch line reporting "". */

/* Point the measured graph workspace at the KV cache dtype this run will
 * ACTUALLY launch with.
 *
 * idletoken_model_size_resolve() already priced the tier the automatic rule
 * implies, so this is a no-op on every normal start. It exists for
 * IDLETOKEN_KV_CACHE_TYPE, which can name a dtype the rule would not have
 * chosen: the workspace is not the same between cache dtypes, and on CUDA the
 * gap reaches 4 GiB (qwen3.8-27b at 1M measures 1146 MiB with an f16 cache and
 * 5200 MiB with a quantized one). Pricing one cache's graph against another's
 * is how an admitted configuration OOMs after the user waited through a load.
 *
 * A K/V pair with different dtypes, or a dtype outside the three we measure,
 * has no measurement of its own — say so and charge the largest measured tier.
 * Loud, because whoever set the variable is running a measurement and needs to
 * know the budget is now an upper bound rather than a reading. */
static void llama_align_workspace_to_kv(const idletoken_model_spec *m,
                                        idletoken_llm_model_size *size,
                                        const char *kvk, const char *kvv) {
    if (!m || !size) return;
    const char *k = (kvk && kvk[0]) ? kvk : "f16";
    const char *v = (kvv && kvv[0]) ? kvv : k;
    int tier = idletoken_llama_kv_tier_of_name(k);
    if (strcmp(k, v) != 0) tier = -1;
    if (tier == (int)size->kv_tier) return;          /* the common case */
    idletoken_model_size_set_kv_tier(m, size, tier);
    if (tier < 0)
        fprintf(stderr,
                "coord: WARNING: KV cache K=%s V=%s has no measured graph "
                "workspace; charging the largest measured tier (%.2f GiB at "
                "256K on CUDA). This budget is an upper bound, not a "
                "measurement.\n",
                k, v, (double)size->compute_bytes_256k_cuda / (1024.0 * 1024 * 1024));
    else
        fprintf(stderr,
                "coord: workspace re-priced for the %s KV cache "
                "(%.2f GiB at 256K on CUDA, %.2f GiB on Metal)\n",
                idletoken_llama_kv_tier_name(tier),
                (double)size->compute_bytes_256k_cuda / (1024.0 * 1024 * 1024),
                (double)size->compute_bytes_256k_metal / (1024.0 * 1024 * 1024));
}

/* Resolve g_quant for the llamacpp paths. Returns 0, or non-zero to refuse. */
static int llama_resolve_quant(const char *quant, const char *llama_gguf) {
    const char *from_file = idletoken_model_quant_from_gguf(g_model, llama_gguf);
    if (quant && quant[0] && from_file[0] && strcmp(quant, from_file) != 0) {
        /* One of the two is wrong and guessing which would put a precision on
         * the wire that nobody is serving. Stop instead. */
        fprintf(stderr, "idletoken-coord: --quant %s, but the GGUF is the %s variant (%s). "
                        "Refusing to label this run with a precision it is not serving.\n",
                quant, from_file, llama_gguf);
        return 2;
    }
    if (from_file[0]) {
        g_quant = from_file;
    } else if (quant && quant[0]) {
        /* Unrecognised file name: the flag is all we have, so take it and say
         * that it is unverified rather than presenting it as established. */
        g_quant = quant;
        fprintf(stderr, "idletoken-coord: note: reporting precision %s from --quant; "
                        "the file name %s is not in %s's variant table, so nothing "
                        "cross-checked it\n", quant, llama_gguf, g_model->id);
    }
    /* Say it out loud. The cluster path announces "serving model X @ Q" and the
     * llamacpp path announced nothing at all, so the only way to learn what
     * precision a machine was actually selling was to curl /idletoken/v1/stats
     * -- which is exactly the field that was silently blank
     * (results/agent-stale-registration-20260903.md). A blank one is worth a
     * WARNING rather than a shrug: the marketplace reads it as "any precision",
     * so it widens what this machine is offered rather than narrowing it. */
    if (g_quant[0])
        fprintf(stderr, "coord: serving %s @ %s (from %s)\n",
                g_model->id, g_quant, llama_gguf);
    else
        fprintf(stderr, "coord: WARNING: serving %s at an UNKNOWN precision -- "
                        "%s is not in its variant table and no --quant was given. "
                        "Anything downstream that filters by precision (the "
                        "marketplace reads a blank one as 'any') cannot tell what "
                        "this machine is running.\n", g_model->id, llama_gguf);
    return 0;
}

/* The context the coordinator may GRANT for a model: its trained/curated
 * ability capped by the largest supported product tier. Higher native/YaRN
 * metadata stays in the registry, while client launches are clamped here so
 * estimation and runtime agree. */
static uint32_t model_ctx_ceiling(const idletoken_model_spec *m) {
    return idletoken_llama_product_ctx_ceiling(m);
}

static void *coord_postload_prefetch_thread(void *opaque) {
    (void)opaque;
    fprintf(stderr, "coord: engine model load complete; warming local CPU "
                    "layers before inference readiness\n");
    const int rc = idletoken_local_model_prefetch(
        g_postload_prefetch.base_url, g_postload_prefetch.layer_hi,
        g_postload_prefetch.gguf);
    pthread_mutex_lock(&g_postload_prefetch.mu);
    if (rc == 0) {
        g_postload_prefetch.state = 0;
        g_postload_prefetch.error[0] = '\0';
    } else {
        g_postload_prefetch.state = -1;
        snprintf(g_postload_prefetch.error,
                 sizeof(g_postload_prefetch.error),
                 "could not make local CPU layers [0,%u) resident after "
                 "the engine loaded",
                 g_postload_prefetch.layer_hi);
    }
    pthread_mutex_unlock(&g_postload_prefetch.mu);
    if (rc == 0)
        fprintf(stderr, "coord: local CPU layers are resident; inference "
                        "engine is now ready\n");
    return NULL;
}

#ifdef _WIN32
/* Verify the exact 8K profile without a shell or inheriting credentials.
 * Windows CNG keeps hashing multi-GiB weights out of the portable scalar
 * implementation. A missing/broken optional engine never taints a separately
 * verified llama.cpp backup. A wrong model must never be sold as Muse. */
static int coord_file_matches(const char *path, const char *want) {
    BCRYPT_ALG_HANDLE alg = NULL;
    BCRYPT_HASH_HANDLE hash = NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    unsigned char digest[32], *buf = malloc(1u << 20);
    int ok = 0;
    if (!buf || BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, NULL, 0) < 0 ||
        BCryptCreateHash(alg, &hash, NULL, 0, NULL, 0, 0) < 0) goto done;
    size_t n;
    while ((n = fread(buf, 1, 1u << 20, f)) != 0)
        if (BCryptHashData(hash, buf, (ULONG)n, 0) < 0) goto done;
    if (ferror(f) || BCryptFinishHash(hash, digest, sizeof digest, 0) < 0) goto done;
    char hex[65];
    for (int i = 0; i < 32; ++i) snprintf(hex + 2*i, 3, "%02x", digest[i]);
    ok = !strcmp(hex, want);
done:
    if (hash) BCryptDestroyHash(hash);
    if (alg) BCryptCloseAlgorithmProvider(alg, 0);
    free(buf);
    fclose(f);
    return ok;
}

static int coord_verified_glimmer(const char *bin) {
    static const struct { const char *name; const char *sha256; } files[] = {
#include "strata_files.inc"
    };
    if (!bin || strlen(bin) < 4 || strlen(bin) >= 1024 ||
        bin[1] != ':' || (bin[2] != '\\' && bin[2] != '/') || strpbrk(bin, "\"\r\n")) return 0;
    const char *name = bin;
    for (const char *p = bin; *p; ++p) if (*p == '\\' || *p == '/') name = p + 1;
    if (strcmp(name, files[0].name)) return 0;
    for (size_t i = 0; i < sizeof files / sizeof files[0]; ++i) {
        char path[1100];
        int len = snprintf(path, sizeof path, "%.*s%s", (int)(name-bin), bin, files[i].name);
        if (len < 0 || (size_t)len >= sizeof path || !coord_file_matches(path, files[i].sha256))
            return 0;
    }
    return 1;
}

#endif

static int run_llamacpp_mode(const char *llama_bin, const char *llama_gguf,
                             int llama_port, const char *api_bind,
                             const char *api_token, uint32_t ctx_size,
                             const char *ngl_arg,
                             const char *cluster_args,
                             uint32_t n_cpu_moe,
                             const idletoken_rpc_peer *peers, int n_peers,
                             const char *postload_prefetch_url,
                             unsigned postload_prefetch_layers,
                             const idletoken_node_mem *capability_nodes,
                             int n_capability_nodes, int mtp_enabled) {
    memset(g_capability_nodes, 0, sizeof(g_capability_nodes));
    g_n_capability_nodes = 0;
    if (capability_nodes && n_capability_nodes > 0) {
        if (n_capability_nodes > IDLETOKEN_LLPLAN_MAX_NODES)
            n_capability_nodes = IDLETOKEN_LLPLAN_MAX_NODES;
        memcpy(g_capability_nodes, capability_nodes,
               (size_t)n_capability_nodes * sizeof(g_capability_nodes[0]));
        g_n_capability_nodes = n_capability_nodes;
    }
    pthread_mutex_lock(&g_postload_prefetch.mu);
    g_postload_prefetch.state = 0;
    g_postload_prefetch.error[0] = '\0';
    g_postload_prefetch.base_url[0] = '\0';
    g_postload_prefetch.gguf[0] = '\0';
    g_postload_prefetch.layer_hi = 0;
    if (postload_prefetch_url && postload_prefetch_url[0] &&
        postload_prefetch_layers > 0) {
        snprintf(g_postload_prefetch.base_url,
                 sizeof(g_postload_prefetch.base_url), "%s",
                 postload_prefetch_url);
        snprintf(g_postload_prefetch.gguf,
                 sizeof(g_postload_prefetch.gguf), "%s", llama_gguf);
        g_postload_prefetch.layer_hi = postload_prefetch_layers;
        g_postload_prefetch.state = 1;
    }
    pthread_mutex_unlock(&g_postload_prefetch.mu);

    /* The user's state directory, created 0700. Two things live here and both
     * depend on it being private: the engine log, and (shared mode) the socket
     * the engine listens on — a Unix socket is exactly as reachable as the
     * directory holding it, so the mode is load-bearing, not tidiness. */
    char state_dir[400] = "";
    {
        const char *home = getenv("HOME");
#ifdef _WIN32
        if (!home || !home[0]) home = getenv("USERPROFILE");
#endif
        if (home && home[0]) {
            snprintf(state_dir, sizeof(state_dir), "%s/.idletoken", home);
#ifdef _WIN32
            _mkdir(state_dir);
#else
            mkdir(state_dir, 0700);
            /* mkdir's mode is masked by umask, and an install upgraded from a
             * version that did not care may already own this directory. Say
             * what we want outright. */
            chmod(state_dir, 0700);
#endif
        }
    }

    /* Shared mode moves the coordinator↔engine link off the IP stack (P0-4).
     * Loopback HTTP is readable with one tcpdump on a machine whose owner is
     * an administrator; a Unix socket carries no packets to capture, and the
     * 0700 directory keeps other local accounts out. Same-user processes still
     * can — that is the stated limit of "raise the cost", not a claim of
     * secrecy (docs/threat-model-shared-compute-2026-08.md).
     *
     * Without a state directory there is nowhere private to put the socket. We
     * do NOT quietly serve over TCP instead: refusing is the whole point of
     * having no silent fallbacks. */
    /* The Qwen bridge always uses this private transport, including when
     * the public coordinator permits local requests only. */
    const int protected_engine = g_shared_mode || strata_local_only();
    char engine_sock[300] = "";
    if (protected_engine) {
        if (!state_dir[0]) {
            fprintf(stderr,
                    "idletoken-coord: refuse: shared mode needs a private state "
                    "directory for the engine socket, and neither HOME nor "
                    "USERPROFILE is set. Serving other people's prompts over "
                    "loopback TCP would leave them readable on this machine.\n");
            return 3;
        }
        snprintf(engine_sock, sizeof(engine_sock), "%s/engine-%d.sock",
                 state_dir, llama_port);

        /* Shared engines and the local-only Qwen runtime both use the
         * private socket and report their executable verification status. */
        engine_integrity_check(llama_bin);
        if (g_strata.bin) {
            /* Preserve the original server gate. Never execute a Glimmer
             * binary in shared mode based only on its adjacent digest. */
            int trusted = 0;
#ifdef _WIN32
            if (!g_engine_unverified[0] && coord_verified_glimmer(g_strata.bin)) {
                engine_integrity_check(g_strata.bin);
                trusted = !g_engine_unverified[0];
                if (!trusted) engine_integrity_check(llama_bin);
            }
#endif
            if (!trusted) {
                fprintf(stderr, "coord: optional Glimmer package unavailable or unverified; %s\n",
                        g_strata.required ? "refusing" : "using llama.cpp");
                if (g_strata.required) return 2;
                g_strata.bin = NULL;
            }
        }
    }

    if (g_strata.qwen_model)
        printf("  mode        : Strata Qwen single-machine (native engine)\n");
    else printf("  mode        : llamacpp %s (engine = idletoken-server sidecar)\n",
           n_peers > 0 ? "cluster (ggml-RPC + TLS)" : "single-machine");
    printf("  engine bin  : %s\n", llama_bin);
    if (cluster_args && cluster_args[0])
        printf("  cluster args: %s\n", cluster_args);
    printf("  engine gguf : %s\n", llama_gguf);
    printf("  engine link : %s\n",
           engine_sock[0] ? engine_sock : "127.0.0.1 (loopback only)");
    if (g_shared_mode)
        printf("  engine bytes: %s\n",
               g_engine_unverified[0] ? g_engine_unverified
                                      : "match the digest recorded with them");
    printf("  api bind    : %s\n", api_bind);
    printf("  api token   : %s\n", (api_token && api_token[0]) ? "required" : "off");
    printf("  ctx size    : %u  (per sequence slot)\n", ctx_size);
    printf("  seq slots   : %d  (local queue 0; overflow when busy)\n\n",
           g_llama_slots);

    /* Pre-flight the two paths so a typo fails with a sentence, not with a
     * respawn loop chewing through its backoff budget. */
    struct stat st;
    if (stat(llama_bin, &st) != 0 || !S_ISREG(st.st_mode)) {
        fprintf(stderr, "idletoken-coord: --llama-server-bin is not a file: %s\n",
                llama_bin);
        return 2;
    }
    if (stat(llama_gguf, &st) != 0 || !S_ISREG(st.st_mode)) {
        fprintf(stderr, "idletoken-coord: --llama-gguf is not a file: %s\n",
                llama_gguf);
        return 2;
    }
    /* A coordinator serves the verified model file, never a worker's partial
     * view (hard constraint #14: every machine holds the whole model). The
     * engine cannot tell the two apart; this marker check can. */
    {
        unsigned covered = 0;
        if (coord_gguf_is_local_view(llama_gguf, &covered)) {
            fprintf(stderr, "idletoken-coord: refuse: --llama-gguf is a LOCAL LAYER VIEW, "
                            "not the model: %s.done says only layers [0,%u) are present and "
                            "the rest of the file is holes. Serving it would produce fluent "
                            "nonsense. Point --llama-gguf at the verified model file under "
                            "the models directory.\n", llama_gguf, covered);
            return 2;
        }
    }

    /* Development channel (plan A4): record WHICH bytes this machine loaded, in
     * the one form that can be reconciled with the curated manifest and with
     * Hugging Face (both publish the whole-file SHA-256).
     *
     * Opt-in, and it must stay that way: hashing an 80 GiB model takes minutes,
     * and this runs before the engine starts. The user-facing integrity gate is
     * the client's — it verifies at download time, once, and records the result
     * (weights.rs); this is for investigating a machine after the fact, not a
     * second copy of that gate. */
    {
        const char *want = getenv("IDLETOKEN_GGUF_SHA256");
        if (want && want[0] == '1') {
            uint8_t d[32]; char herr[256] = "";
            fprintf(stderr, "coord: IDLETOKEN_GGUF_SHA256=1 — hashing the whole "
                            "GGUF before start (minutes on a large model)\n");
            if (idletoken_gguf_file_sha256(llama_gguf, d, 4096, herr, sizeof herr) == 0) {
                fprintf(stderr, "coord: gguf sha256 ");
                for (int i = 0; i < 32; i++) fprintf(stderr, "%02x", d[i]);
                fprintf(stderr, "  %s\n", llama_gguf);
            } else {
                /* Loud, and NOT fatal: this is a diagnostic, so it must not be
                 * able to stop a machine from serving. */
                fprintf(stderr, "coord: gguf sha256 unavailable (%s)\n", herr);
            }
            fflush(stderr);
        }
    }

    /* Engine log: its own file (IDLETOKEN_LLAMA_LOG overrides), never our
     * stderr — part of the no-prompt-in-coord-logs invariant. */
    char log_path[512];
    const char *log_env = getenv("IDLETOKEN_LLAMA_LOG");
    if (log_env && log_env[0]) {
        snprintf(log_path, sizeof(log_path), "%s", log_env);
    } else if (state_dir[0]) {
        /* Absolute, under the user's state dir — NOT relative to cwd. A
         * bundled client launched from Finder runs with cwd "/", where the
         * relative path is unwritable; the sidecar then falls back to our own
         * stderr, which is exactly what this invariant forbids. */
        snprintf(log_path, sizeof(log_path), "%s/idletoken-server-%d.log",
                 state_dir, llama_port);
    } else {
        snprintf(log_path, sizeof(log_path), "idletoken-server-%d.log",
                 llama_port);
    }

    /* Beyond the trained window = YaRN territory: hand the sidecar the trained
     * window so it emits --rope-scaling yarn with the right origin. Decided
     * HERE, next to the one idletoken_llama_start call, so a ctx the clamps
     * upstream let through can never reach the engine without its matching
     * RoPE args (positions past the trained window with no scaling = garbage
     * attention, silently). g_model is NULL on the --llama-gguf dev channel —
     * there the user owns the args (IDLETOKEN_LLAMA_ARGS). */
    uint32_t yarn_orig = 0;
    if (g_model && ctx_size > g_model->ctx_max) {
        yarn_orig = g_model->ctx_max;
        fprintf(stderr,
                "coord: ctx %u exceeds %s trained window %u — YaRN rope "
                "scaling x%.3g will be applied (declared extension up to %u; "
                "long-context quality is a trade-off, not free)\n",
                ctx_size, g_model->id, g_model->ctx_max,
                (double)ctx_size / (double)g_model->ctx_max,
                g_model->ctx_yarn_max);
    }

    /* Every path serves exactly the selected window it advertises. */
    if (g_ctx_display == 0) g_ctx_display = ctx_size;

    /* The vision tower.
     *
     * THE PATH DECIDES, NOT THE REGISTRY. A supplied --mmproj-path is used,
     * full stop. The registry is only consulted to notice the opposite case —
     * a model known to have a tower, launched without one — which is worth a
     * loud line because it silently downgrades what this machine can serve.
     *
     * Why it must be this way round (found on real hardware 2026-09-14, after
     * the unit gates were all green): the PRODUCT path does not pass
     * --model-id. pairing.rs launches with --llama-gguf alone, so the
     * coordinator builds an auto manifest from the GGUF header, and an auto
     * manifest has no mmproj field — it cannot, the tower is a different file.
     * An earlier version of this block refused to start whenever the registry
     * did not know about a tower, which would have rejected EVERY vision
     * deployment in the product while passing every test. A registry that says
     * "no tower" is, on that path, only saying "I was not told".
     *
     * Handing over a projector that does not belong to this model is not
     * unchecked either: the engine loads it and fails loudly (clip_model_loader
     * validates the tensors), which is the right place for that judgement.
     *
     * The device is never left to the engine: see idletoken_llama_vision. */
    idletoken_llama_vision vision = {0};
    const idletoken_llama_vision *vision_arg = NULL;
    if (g_mmproj_path[0]) {
        vision.mmproj_path = g_mmproj_path;
        vision.device = coord_local_device_name();
        vision_arg = &vision;
        printf("  vision      : %s on %s%s%s\n",
               g_mmproj_path, vision.device,
               idletoken_model_has_vision(g_model) ? " — " : "",
               idletoken_model_has_vision(g_model)
                   ? g_model->mmproj->projector_type : "");
    } else if (idletoken_model_has_vision(g_model)) {
        fprintf(stderr,
                "idletoken-coord: %s has a vision tower (%s) but none was "
                "given (--mmproj-path / IDLETOKEN_MMPROJ) — serving TEXT "
                "ONLY; image requests will be refused by the engine\n",
                g_model->id, g_model->mmproj->gguf);
    }

    idletoken_llama_mtp_draft draft = {g_mtp_draft_path, coord_local_device_name()};
    const int candidate_mask_workspace_locked = g_model &&
        (g_model->candidate_mask_workspace_floor_128k ||
         g_model->candidate_mask_workspace_floor_256k ||
         g_model->candidate_mask_workspace_floor_1m);
    char err[256] = "";
    g_llama = idletoken_llama_start(llama_bin, llama_gguf, llama_port,
                                    engine_sock, ctx_size, yarn_orig,
                                    g_llama_slots, g_llama_gpu_only,
                                    n_cpu_moe,
                                    ngl_arg, cluster_args, log_path, protected_engine,
                                    NULL,
                                    vision_arg, mtp_enabled,
                                    candidate_mask_workspace_locked,
                                    g_mtp_draft_path[0] ? &draft : NULL,
                                    (g_strata.muse_8k || g_strata.qwen_model) ? &g_strata : NULL,
                                    err, sizeof(err));
    if (!g_llama) {
        fprintf(stderr, "idletoken-coord: could not start the inference engine: %s\n",
                err);
        return 1;
    }

    g_n_rpc_peers = (peers && n_peers > 0)
                        ? (n_peers > IDLETOKEN_LLPLAN_MAX_NODES
                               ? IDLETOKEN_LLPLAN_MAX_NODES : n_peers)
                        : 0;
    if (g_n_rpc_peers > 0)
        memcpy(g_rpc_peers, peers, (size_t)g_n_rpc_peers * sizeof(peers[0]));
    /* Cluster mode: per-worker health attribution when the engine degrades. */
    if (g_n_rpc_peers > 0) {
        pthread_t mt;
        if (pthread_create(&mt, NULL, rpc_peer_monitor, NULL) == 0)
            pthread_detach(mt);
    }

    ignore_sigpipe();
#ifndef _WIN32
    {
        /* Deliberately no SA_RESTART: accept() must come back with EINTR. */
        struct sigaction sa = {0};
        sa.sa_handler = llama_stop_handler;
        sigaction(SIGINT, &sa, NULL);
        sigaction(SIGTERM, &sa, NULL);
    }
#endif
    int lfd = idletoken_listen_tcp(api_bind);
    if (lfd < 0) {
        fprintf(stderr, "coord: http listen(%s): %s\n", api_bind, strerror(errno));
        idletoken_llama_shutdown(g_llama);
        g_llama = NULL;
        return 1;
    }
    /* Shared mode's second door: the socket the platform agent hands plaintext
     * over. Refuse to start if it cannot be created — quietly serving other
     * people's prompts over TCP instead is the silent downgrade this whole
     * feature exists to prevent. */
    int ufd = -1;
    if (g_api_unix[0]) {
        ufd = idletoken_listen_unix(g_api_unix);
        if (ufd < 0) {
            fprintf(stderr, "idletoken-coord: refuse: cannot listen on %s: %s. "
                            "Platform work would have to cross loopback TCP, "
                            "where this machine's owner can read it.\n",
                    g_api_unix, strerror(errno));
            idletoken_close_fd(lfd);
            idletoken_llama_shutdown(g_llama);
            g_llama = NULL;
            return 3;
        }
        fprintf(stderr, "coord: shared mode: API also on unix socket %s "
                        "(0600) — platform plaintext never crosses TCP\n",
                g_api_unix);
    }
    g_stats.started_at = (long long)time(NULL);

    /* The handoff queue must exist before any worker can look at it; the
     * admission gate must be settled before any CONNECTION can reach one.
     * Between those two moments the workers are alive but idle (the accept loop
     * has not started), which is the window the gate is configured in. */
    llama_pool_init(&g_llpool, ctx_size, api_token);
    llama_pool_init(&g_llcontrol, ctx_size, api_token);
    const int n_threads = LLAMA_POOL_MAX_THREADS;
    pthread_t pool[LLAMA_POOL_MAX_THREADS];
    pthread_t control[LLAMA_CONTROL_THREADS];
    int n_started = 0;
    for (int i = 0; i < n_threads && i < LLAMA_POOL_MAX_THREADS; i++) {
        if (pthread_create(&pool[n_started], NULL, llama_pool_worker, &g_llpool) != 0)
            break;
        n_started++;
    }
    int controls_started = 0;
    for (int i = 0; i < LLAMA_CONTROL_THREADS; i++) {
        if (pthread_create(&control[controls_started], NULL, llama_pool_worker, &g_llcontrol) != 0)
            break;
        controls_started++;
    }
    if (n_started == 0 || controls_started == 0) {
        /* No pool, no serving. Falling back to "handle it on the accept thread"
         * would look like it worked and then wedge the whole coordinator on the
         * first long generation — the exact failure this pool exists to end. */
        fprintf(stderr, "idletoken-coord: cannot create HTTP worker threads: %s\n",
                strerror(errno));
        pthread_mutex_lock(&g_llpool.mu);
        g_llpool.stop = 1;
        pthread_cond_broadcast(&g_llpool.cv);
        pthread_mutex_unlock(&g_llpool.mu);
        pthread_mutex_lock(&g_llcontrol.mu);
        g_llcontrol.stop = 1;
        pthread_cond_broadcast(&g_llcontrol.cv);
        pthread_mutex_unlock(&g_llcontrol.mu);
        for (int i = 0; i < n_started; i++) pthread_join(pool[i], NULL);
        for (int i = 0; i < controls_started; i++) pthread_join(control[i], NULL);
        idletoken_close_fd(lfd);
        if (ufd >= 0) { idletoken_close_fd(ufd); unlink(g_api_unix); }
        idletoken_llama_shutdown(g_llama);
        g_llama = NULL;
        return 1;
    }
    if (n_started < n_threads) {
        /* Fewer threads than planned is a real (if unlikely) capacity cut, and
         * it must move the REPORTED number too: a machine quietly serving
         * 2-wide while telling the platform 4 makes its queue estimates wrong
         * in the direction users feel. The engine keeps its -np; we simply stop
         * handing it more than we can carry. */
        const int fit = (n_started - 1) / 2 > 0 ? (n_started - 1) / 2 : 1;
        fprintf(stderr, "coord: only %d of %d HTTP worker threads started — "
                        "serving %d slot(s) instead of %d\n",
                n_started, n_threads, fit, g_llama_slots);
        g_llama_slots = fit;
    }
    infer_gate_init(g_llama_slots);
    fprintf(stderr, "coord: %s mode — HTTP API on %s, %d sequence slot(s), "
                    "%d request worker(s), %d control worker(s) (model loading in the background; chat "
                    "answers 503 until the engine is ready). Ctrl-C to stop.\n",
            g_strata.qwen_model ? "strata-qwen" : "llamacpp", api_bind, g_llama_slots, n_started, controls_started);
    llama_pending_conn *header_waiting = NULL;
    time_t last_hb = 0;
    pthread_t postload_tid;
    int postload_started = 0;
    /* Engine conditions we refuse over rather than serve around. Checked on the
     * accept loop's own 1 s tick because that is the one place that is awake
     * whether or not a request ever arrives: a machine that would freeze under
     * load must not sit there waiting for the load. */
    int fatal_exit = 0;
    for (;;) {
        int ready_fd = llama_lfd_readable2(lfd, ufd, header_waiting ? 25 : 1000);
        if (g_llama_stop_sig) {
            fprintf(stderr, "coord: signal received — stopping the sidecar\n");
            break;
        }
        if (!postload_started && coord_postload_prefetch_state() > 0 &&
            idletoken_llama_get_state(g_llama) == IDLETOKEN_LLAMA_READY) {
            if (pthread_create(&postload_tid, NULL,
                               coord_postload_prefetch_thread, NULL) != 0) {
                pthread_mutex_lock(&g_postload_prefetch.mu);
                g_postload_prefetch.state = -1;
                snprintf(g_postload_prefetch.error,
                         sizeof(g_postload_prefetch.error),
                         "could not start the local CPU residency worker");
                pthread_mutex_unlock(&g_postload_prefetch.mu);
            } else {
                postload_started = 1;
            }
        }
        if (coord_postload_prefetch_state() < 0) {
            char why[192];
            pthread_mutex_lock(&g_postload_prefetch.mu);
            snprintf(why, sizeof(why), "%s", g_postload_prefetch.error);
            pthread_mutex_unlock(&g_postload_prefetch.mu);
            fprintf(stderr, "idletoken-coord: refuse: %s\n",
                    why[0] ? why : "local CPU layer residency failed");
            fatal_exit = 1;
            break;
        }
        {
            /* Sized to hold the whole reason: it ends with what to do about
             * it, and a truncated refusal that stops before the advice is a
             * refusal the user cannot act on. */
            char fatal[700] = "";
            idletoken_llama_fatal_reason(g_llama, fatal, sizeof(fatal));
            if (fatal[0]) {
                fprintf(stderr, "idletoken-coord: refuse: %s\n", fatal);
                fatal_exit = 1;
                break;
            }
        }
        llama_peers_heartbeat(&last_hb);
        llama_intake_drain(&header_waiting);
        if (ready_fd < 0) continue;
        int cfd = idletoken_accept_tcp(ready_fd);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            fprintf(stderr, "coord: http accept: %s\n", strerror(errno));
            break;
        }
#ifdef _WIN32
        u_long nonblocking = 1;
        if (ioctlsocket((SOCKET)cfd, FIONBIO, &nonblocking) != 0) {
            idletoken_close_fd(cfd);
            continue;
        }
#endif
        llama_pending_conn *pending = malloc(sizeof(*pending));
        if (!pending) {
            idletoken_http_send_error(cfd, 503, "cannot allocate HTTP connection state");
            idletoken_close_fd(cfd);
            continue;
        }
        pending->fd = cfd;
        pending->accepted_ms = now_ms();
        pending->next = header_waiting;
        header_waiting = pending;
        llama_intake_drain(&header_waiting);
    }
    /* Wake every worker, then wait: a thread still inside handle_http_request
     * owns a client fd and the engine connection behind it. Tearing the sidecar
     * down under it would turn an orderly Ctrl-C into a half-written response. */
    pthread_mutex_lock(&g_llpool.mu);
    g_llpool.stop = 1;
    pthread_cond_broadcast(&g_llpool.cv);
    pthread_mutex_unlock(&g_llpool.mu);
    pthread_mutex_lock(&g_llcontrol.mu);
    g_llcontrol.stop = 1;
    pthread_cond_broadcast(&g_llcontrol.cv);
    pthread_mutex_unlock(&g_llcontrol.mu);
    while (header_waiting) {
        llama_pending_conn *pending = header_waiting;
        header_waiting = pending->next;
        idletoken_close_fd(pending->fd);
        free(pending);
    }
    for (int i = 0; i < n_started; i++) pthread_join(pool[i], NULL);
    for (int i = 0; i < controls_started; i++) pthread_join(control[i], NULL);
    while (g_llpool.head) {
        llama_pending_conn *pending = g_llpool.head;
        g_llpool.head = pending->next;
        idletoken_close_fd(pending->fd);
        free(pending);
    }
    g_llpool.tail = NULL;
    while (g_llcontrol.head) {
        llama_pending_conn *pending = g_llcontrol.head;
        g_llcontrol.head = pending->next;
        idletoken_close_fd(pending->fd);
        free(pending);
    }
    g_llcontrol.tail = NULL;
    if (postload_started) pthread_join(postload_tid, NULL);
    idletoken_close_fd(lfd);
    /* Take the socket file with us. A leftover would be removed by the next
     * bind anyway, but leaving a 0600 file named like a live endpoint lying in
     * the user's state directory invites the next reader to think it is one. */
    if (ufd >= 0) { idletoken_close_fd(ufd); unlink(g_api_unix); }
    idletoken_llama_shutdown(g_llama);
    g_llama = NULL;
    fprintf(stderr, "\ncoord: shutting down.\n");
    /* 3 = "refuse", the same exit code the scheduler's refusals use, so a
     * supervisor (client, script, acceptance lane) can tell "this machine may
     * not run this" from "something broke". */
    return fatal_exit ? 3 : 0;
}

/* --- cluster RPC PSK persistence (WS-C2) -----------------------------------
 * One 32-byte PSK per cluster, minted on first use and persisted under
 * ~/.idletoken/ so restarts keep the same credential. It travels to workers
 * ONLY inside the pairing channel (idletoken_pair_wrap_secret), never in the
 * clear on the LAN. */
static void rpc_psk_path(char *out, size_t cap) {
    const char *env = getenv("IDLETOKEN_RPC_PSK_FILE");
    if (env && env[0]) { snprintf(out, cap, "%s", env); return; }
#ifdef _WIN32
    const char *base = getenv("LOCALAPPDATA");
    snprintf(out, cap, "%s\\IdleToken\\rpc_psk", base && base[0] ? base : ".");
#else
    const char *home = getenv("HOME");
    snprintf(out, cap, "%s/.idletoken/rpc_psk", home && home[0] ? home : ".");
#endif
}

/* Load the persisted PSK (64 hex chars) or mint + persist a fresh one.
 * Also fills `raw` with the 32 bytes. Returns 0 / -1. */
static int rpc_psk_load_or_mint(char hex[65], uint8_t raw[32]) {
    char path[512];
    rpc_psk_path(path, sizeof(path));

    FILE *f = fopen(path, "r");
    if (f) {
        char buf[80] = "";
        size_t n = fread(buf, 1, sizeof(buf) - 1, f);
        fclose(f);
        buf[n] = '\0';
        char *e = buf + strlen(buf);
        while (e > buf && (e[-1] == '\n' || e[-1] == '\r' || e[-1] == ' ')) *--e = '\0';
        if (idletoken_hex64_valid(buf)) {
            memcpy(hex, buf, 65);
            for (int i = 0; i < 32; i++) {
                unsigned v = 0;
                sscanf(buf + i * 2, "%2x", &v);
                raw[i] = (uint8_t)v;
            }
            fprintf(stderr, "coord: cluster RPC PSK loaded from %s\n", path);
            return 0;
        }
        fprintf(stderr, "coord: %s exists but is not 64 hex chars — minting a "
                        "fresh PSK over it\n", path);
    }

    if (idletoken_disc_random_bytes(raw, 32) != 0) {
        fprintf(stderr, "coord: could not mint an RPC PSK (no entropy)\n");
        return -1;
    }
    static const char hx[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        hex[i * 2]     = hx[raw[i] >> 4];
        hex[i * 2 + 1] = hx[raw[i] & 15];
    }
    hex[64] = '\0';

    /* Best-effort mkdir of the parent, then 0600 write. A failed persist is
     * loud but not fatal: the cluster still works, it just re-mints next run
     * (workers get the new PSK through pairing anyway). */
    char dir[512];
    snprintf(dir, sizeof(dir), "%s", path);
    char *slash = strrchr(dir, '/');
#ifdef _WIN32
    { char *bs = strrchr(dir, '\\'); if (bs > slash) slash = bs; }
#endif
    if (slash) {
        *slash = '\0';
#ifdef _WIN32
        _mkdir(dir);
#else
        mkdir(dir, 0700);
#endif
    }
    f = fopen(path, "w");
    if (f) {
        fprintf(f, "%s\n", hex);
        fclose(f);
#ifndef _WIN32
        chmod(path, 0600);
#endif
        fprintf(stderr, "coord: cluster RPC PSK minted and persisted to %s\n", path);
    } else {
        fprintf(stderr, "coord: WARNING: could not persist the RPC PSK to %s "
                        "(%s) — a restart will mint a new one\n",
                path, strerror(errno));
    }
    return 0;
}

/* Tolerant IDLETOKEN_ALLOW_SMALL_CLUSTER parse (cmd.exe leaves a trailing
 * space inside the value; see the legacy path's comment). */
static int allow_small_cluster_env(void) {
    const char *ovr = getenv("IDLETOKEN_ALLOW_SMALL_CLUSTER");
    if (!ovr) return 0;
    while (*ovr == ' ' || *ovr == '\t') ovr++;
    if (*ovr != '1') return 0;
    const char *p = ovr + 1;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    return *p == '\0';
}

typedef struct {
    char dir[1024];
    char bind[80];
} coord_weight_repo_args;

static void *coord_weight_repo_thread(void *opaque) {
    coord_weight_repo_args *a = (coord_weight_repo_args *)opaque;
    int rc = idletoken_serve_weights(a->dir, a->bind);
    fprintf(stderr, "coord: weight repository stopped on %s (rc=%d)\n",
            a->bind, rc);
    return NULL;
}

static void coord_sleep_ms(unsigned ms) {
#ifdef _WIN32
    Sleep(ms);
#else
    usleep(ms * 1000u);
#endif
}

/* Platform billing tokenizer: supervise the pinned llama-server in
 * --vocab-only mode, then expose the coordinator's stable count shape
 * ({"tokens":N}) on the existing route. The GGUF may contain no weight
 * tensors at all; llama.cpp loads only metadata and vocabulary, so this does
 * not pull the retired ds4 implementation back into a special binary. */
static int run_llamacpp_tokenizer_mode(const char *llama_bin,
                                       const char *vocab_gguf,
                                       int llama_port,
                                       const char *api_bind,
                                       const char *api_token) {
    struct stat st;
    if (!llama_bin || !llama_bin[0] || stat(llama_bin, &st) != 0 ||
        !S_ISREG(st.st_mode)) {
        fprintf(stderr,
                "idletoken-coord: --tokenizer-only needs a readable "
                "--engine-bin/--llama-server-bin: %s\n",
                llama_bin && llama_bin[0] ? llama_bin : "(missing)");
        return 2;
    }
    if (!vocab_gguf || !vocab_gguf[0] || stat(vocab_gguf, &st) != 0 ||
        !S_ISREG(st.st_mode)) {
        fprintf(stderr,
                "idletoken-coord: --tokenizer-only needs a readable "
                "--model/--model-path vocab GGUF: %s\n",
                vocab_gguf && vocab_gguf[0] ? vocab_gguf : "(missing)");
        return 2;
    }
    if (llama_port < 1 || llama_port > 65535) {
        fprintf(stderr, "idletoken-coord: --engine-port must be 1..65535\n");
        return 2;
    }

    char state_dir[400] = "";
    char log_path[512] = "";
    const char *home = getenv("HOME");
#ifdef _WIN32
    if (!home || !home[0]) home = getenv("USERPROFILE");
#endif
    if (home && home[0]) {
        snprintf(state_dir, sizeof(state_dir), "%s/.idletoken", home);
#ifdef _WIN32
        _mkdir(state_dir);
#else
        mkdir(state_dir, 0700);
        chmod(state_dir, 0700);
#endif
    }
    const char *log_env = getenv("IDLETOKEN_LLAMA_LOG");
    if (log_env && log_env[0])
        snprintf(log_path, sizeof(log_path), "%s", log_env);
    else if (state_dir[0])
        snprintf(log_path, sizeof(log_path), "%s/idletoken-tokenizer-%d.log",
                 state_dir, llama_port);
    else
        snprintf(log_path, sizeof(log_path), "idletoken-tokenizer-%d.log",
                 llama_port);

    char engine_sock[300] = "";
#ifndef _WIN32
    /* Metered text is user content too. Keep the coord-to-engine hop off the
     * packet stack when a private state directory is available, exactly as a
     * shared inference coordinator does. */
    if (state_dir[0])
        snprintf(engine_sock, sizeof(engine_sock),
                 "%s/tokenizer-%d.sock", state_dir, llama_port);
#endif

    char err[320] = "";
    g_tokenizer_only_mode = 1;
    g_llama = idletoken_llama_start(
        llama_bin, vocab_gguf, llama_port, engine_sock,
        1, 0, 1, 0, 0, "0",
        "--vocab-only --no-warmup --cache-ram 0",
        log_path,
        1, /* lock engine arguments and disable the prompt-revealing /slots */
        NULL, NULL, 0, 0, NULL, NULL, err, sizeof(err));
    if (!g_llama) {
        g_tokenizer_only_mode = 0;
        fprintf(stderr,
                "idletoken-coord: could not start the llama.cpp tokenizer: %s\n",
                err[0] ? err : "unknown error");
        return 1;
    }

    /* Unlike the normal desktop path, do not open the metering listener while
     * its only dependency is still loading: the gateway treats a failed count
     * as permission to use the billing heuristic. Vocab-only startup is small,
     * but the wait stays bounded and names the engine log on failure. */
    const long long ready_deadline = now_ms() + 60000;
    while (idletoken_llama_get_state(g_llama) != IDLETOKEN_LLAMA_READY &&
           now_ms() < ready_deadline) {
        if (idletoken_llama_get_state(g_llama) == IDLETOKEN_LLAMA_FAILED)
            break;
        coord_sleep_ms(50);
    }
    if (idletoken_llama_get_state(g_llama) != IDLETOKEN_LLAMA_READY) {
        char why[700] = "";
        idletoken_llama_fail_reason(g_llama, why, sizeof(why));
        fprintf(stderr,
                "idletoken-coord: llama.cpp tokenizer did not become ready: "
                "%s (engine log: %s)\n",
                why[0] ? why : "60 second startup deadline expired", log_path);
        idletoken_llama_shutdown(g_llama);
        g_llama = NULL;
        g_tokenizer_only_mode = 0;
        return 1;
    }

    ignore_sigpipe();
#ifndef _WIN32
    {
        struct sigaction sa = {0};
        sa.sa_handler = llama_stop_handler;
        sigaction(SIGINT, &sa, NULL);
        sigaction(SIGTERM, &sa, NULL);
    }
#endif
    int lfd = idletoken_listen_tcp(api_bind);
    if (lfd < 0) {
        fprintf(stderr, "coord: tokenizer http listen(%s): %s\n",
                api_bind, strerror(errno));
        idletoken_llama_shutdown(g_llama);
        g_llama = NULL;
        g_tokenizer_only_mode = 0;
        return 1;
    }

    g_stats.started_at = (long long)time(NULL);
    g_llama_stop_sig = 0;
    fprintf(stderr,
            "coord: tokenizer-only — llama.cpp vocab ready; HTTP on %s "
            "(engine link %s, log %s). Ctrl-C to stop.\n",
            api_bind, engine_sock[0] ? "private unix socket" : "loopback TCP",
            log_path);
    uint32_t pos = 0;
    while (!g_llama_stop_sig) {
        int cfd = idletoken_accept_tcp(lfd);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            fprintf(stderr, "coord: tokenizer http accept: %s\n",
                    strerror(errno));
            break;
        }
        handle_http_request(cfd, NULL, 0, NULL, 0, &pos,
                            NULL, NULL, 1, api_token, NULL);
        idletoken_admission_request_end();
        idletoken_close_fd(cfd);
    }

    idletoken_close_fd(lfd);
    idletoken_llama_shutdown(g_llama);
    g_llama = NULL;
    g_tokenizer_only_mode = 0;
    fprintf(stderr, "coord: tokenizer-only stopped\n");
    return 0;
}

/* Start a byte-range repository for this exact GGUF. A deployment may instead
 * set IDLETOKEN_SHARD_REPO to a DGX/LAN repository; the automatic local server
 * is the zero-configuration desktop path. */
static int coord_weight_repo_start(const char *gguf,
                                   const idletoken_rpc_peer *peers,
                                   int n_peers,
                                   char peer_urls[][512],
                                   char *local_url, size_t local_url_cap) {
    if (!peers || n_peers <= 0 || !peer_urls || !local_url || local_url_cap == 0)
        return -1;
    const char *external = getenv("IDLETOKEN_SHARD_REPO");
    if (external && external[0]) {
        if (snprintf(local_url, local_url_cap, "%s", external) < 0 ||
            strlen(external) >= local_url_cap) return -1;
        for (int i = 0; i < n_peers; i++) {
            if (snprintf(peer_urls[i], 512, "%s", external) < 0 ||
                strlen(external) >= 512) return -1;
        }
        fprintf(stderr, "coord: using configured layer repository %s\n",
                local_url);
        return 0;
    }

    char idx[1200];
    snprintf(idx, sizeof(idx), "%s.idx", gguf);
    if (idletoken_idx_stale(gguf, idx)) {
        fprintf(stderr, "coord: building layer index %s\n", idx);
        if (idletoken_write_idx(gguf, idx) != 0) return -1;
    }

    char dir[1024];
    snprintf(dir, sizeof(dir), "%s", gguf);
    char *slash = strrchr(dir, '/');
#ifdef _WIN32
    { char *bs = strrchr(dir, '\\'); if (!slash || (bs && bs > slash)) slash = bs; }
#endif
    const char *base = gguf;
    for (const char *p = gguf; *p; p++)
        if (*p == '/' || *p == '\\') base = p + 1;
    if (slash) *slash = '\0';
    else snprintf(dir, sizeof(dir), ".");

    int port = 8001;
    const char *pe = getenv("IDLETOKEN_WEIGHT_REPO_PORT");
    if (pe && atoi(pe) > 0 && atoi(pe) <= 65535) port = atoi(pe);
#ifdef _WIN32
    {
        char rule[80];
        snprintf(rule, sizeof(rule), "IdleToken layer repository TCP %d", port);
        idletoken_win_ensure_firewall_rule(rule, "TCP", port);
    }
#endif

    /* One listener per distinct local route.  Most clusters have one address,
     * but a coordinator may bridge two real LANs and serve workers on both.
     * Binding only the first interface makes machine count/order affect which
     * workers can fetch the index; binding 0.0.0.0 would expose the repository
     * to VPN adapters too.  Connected control sockets give us the exact safe
     * set without guessing interface metrics or names. */
    char started_ips[IDLETOKEN_LLPLAN_MAX_NODES][64];
    int n_started = 0;
    for (int i = 0; i < n_peers; i++) {
        char lan_ip[64] = "";
        if (idletoken_socket_local_ipv4(peers[i].fd, lan_ip,
                                        sizeof(lan_ip)) != 0 || !lan_ip[0]) {
            fprintf(stderr, "coord: cannot determine the LAN address used by "
                            "connected worker %s\n", peers[i].hostname);
            return -1;
        }
        if (idletoken_ip_is_overlay(lan_ip)) {
            fprintf(stderr, "coord: worker %s's route selected VPN/overlay "
                            "address %s; model and tensor traffic require the real LAN\n",
                    peers[i].hostname, lan_ip);
            return -1;
        }
        int url_n = snprintf(peer_urls[i], 512, "http://%s:%d/%s",
                             lan_ip, port, base);
        if (url_n < 0 || url_n >= 512) return -1;

        int already_started = 0;
        for (int j = 0; j < n_started; j++)
            if (strcmp(started_ips[j], lan_ip) == 0) already_started = 1;
        if (already_started) continue;

        coord_weight_repo_args *a =
            (coord_weight_repo_args *)calloc(1, sizeof(*a));
        if (!a) return -1;
        snprintf(a->dir, sizeof(a->dir), "%s", dir);
        snprintf(a->bind, sizeof(a->bind), "%s:%d", lan_ip, port);
        pthread_t tid;
        if (pthread_create(&tid, NULL, coord_weight_repo_thread, a) != 0) {
            free(a);
            return -1;
        }
        pthread_detach(tid);
        int ready = 0;
        for (int attempt = 0; attempt < 50; attempt++) {
            int fd = idletoken_connect_tcp(a->bind);
            if (fd >= 0) {
                idletoken_close_fd(fd);
                ready = 1;
                break;
            }
            coord_sleep_ms(100);
        }
        if (!ready) {
            fprintf(stderr, "coord: layer repository did not listen on %s\n",
                    a->bind);
            return -1;
        }
        snprintf(started_ips[n_started++], sizeof(started_ips[0]), "%s", lan_ip);
        fprintf(stderr, "coord: layer repository ready for %s through %s\n",
                peers[i].hostname, peer_urls[i]);
    }

    if (snprintf(local_url, local_url_cap, "%s", peer_urls[0]) < 0 ||
        strlen(peer_urls[0]) >= local_url_cap) return -1;
    return 0;
}

/* Mirror llama_model::load_tensors' LLAMA_SPLIT_MODE_LAYER assignment. Device
 * interval [dev_lo,dev_hi) belongs to one remote machine. Output tensors are
 * shared/global in the GGUF index and are fetched for every worker, so only
 * repeating layers are returned here. */
/* Expert-pool slot count from the planner, plus the measurement knob
 * IDLETOKEN_MOE_POOL_EXPERTS (2026-09-07): unset uses the planner; a value
 * forces every node's per-tensor pool to it, and 0 means NO pool — the routed
 * experts then stay on the CPU device and the engine computes them there
 * instead of copying them to the GPU per token. Not a product setting; it
 * exists to measure that path against the pool path on the same plan. */
static int coord_moe_pool_override_value(uint32_t *value) {
    const char *e = getenv("IDLETOKEN_MOE_POOL_EXPERTS");
    if (!e || !e[0] || !value) return 0;
    char *end = NULL;
    const long v = strtol(e, &end, 10);
    if (end == e || *end != '\0' || v < 0 || v > 4096) return 0;
    *value = (uint32_t)v;
    return 1;
}

static uint32_t coord_moe_pool_override(uint32_t planned) {
    uint32_t value = 0;
    if (!coord_moe_pool_override_value(&value)) return planned;
    fprintf(stderr, "coord: *** MEASUREMENT OVERRIDE *** IDLETOKEN_MOE_POOL_EXPERTS=%ld replaces the "
                    "planned %u expert-pool slots per tensor%s\n",
            (long)value, planned,
            value == 0 ? " (no pool: experts computed on the CPU)" : "");
    return value;
}

/* Subtract the same metadata-derived staging/tail/runtime budget used by
 * admission, not just the runtime reserve. */
static uint64_t coord_moe_pool_room(uint64_t free_bytes, uint64_t fixed_bytes) {
    return free_bytes > fixed_bytes ? free_bytes - fixed_bytes : 0;
}

/* A useful decode pool must hold the model's complete routed set for one
 * token. This is GGUF `expert_used_count`, not a product-wide constant:
 * current curated models include top-4, top-6, top-8, and top-10 MoEs. */
static int coord_moe_pool_covers_active(uint32_t capacity,
                                        uint32_t n_expert_used) {
    return n_expert_used > 0 && capacity >= n_expert_used;
}

/* Convert a single-machine planner cache budget into its deterministic runtime
 * reservation. The strict Hybrid pass budgets the planner's metadata-derived
 * reuse floor; reserve its whole planned capacity before graph allocation.
 * Asking AUTO to allocate it after the first graph is too late on the affected
 * WDDM path: the same plan that successfully preallocates slots reported zero
 * free bytes post-load and hit the engine's fail-closed abort (Windows,
 * 2026-09-25). Reserving only the active-set floor avoids that crash but throws
 * away the warm expert working set: Qwen3.5-35B fell from 49--53 to 14--24
 * tok/s on the measured 16-GiB node (2026-09-26).
 *
 * The relaxed pass deliberately admits the model without this optional cache,
 * so a capacity below the active set becomes zero. The existing measurement
 * override remains literal, including an explicit zero. */
static uint32_t coord_moe_single_pool_runtime_capacity(
                                                int requested, int overridden,
                                                uint32_t capacity,
                                                uint32_t n_expert_used) {
    if (!requested) return 0;
    if (overridden) return capacity;
    return coord_moe_pool_covers_active(capacity, n_expert_used)
        ? capacity : 0;
}

/* Cluster mode keeps the post-load adaptive path that has real two-node
 * Windows evidence. AUTO is still a hard execution promise, so only request it
 * when the plan can pay for a complete active set. The planner's separate
 * reuse target is a performance preference: a relaxed plan may legally
 * expose a smaller-but-active cache. */
static int coord_moe_pool_should_adapt(int requested, int overridden,
                                       uint32_t capacity,
                                       uint32_t n_expert_used) {
    return requested && !overridden &&
           coord_moe_pool_covers_active(capacity, n_expert_used);
}

/* Metadata identity of the exact routed-expert weight set the adaptive
 * cluster cache must observe for an owner range. Hash addition is deliberately
 * commutative: GGUF directory order and graph traversal order need not match. */
static int coord_moe_weight_signature(const idletoken_llm_model_size *msize,
                                      uint32_t lo, uint32_t hi,
                                      uint32_t *count, uint64_t *hash) {
    if (!msize || !count || !hash || lo > hi || hi > msize->n_layers)
        return -1;
    uint32_t n = 0;
    uint64_t h = 0;
    for (uint32_t layer = lo; layer < hi; layer++) {
        const uint32_t add = msize->expert_pool_weight_count_per_layer[layer];
        if (UINT32_MAX - n < add) return -1;
        n += add;
        h += msize->expert_pool_weight_hash_per_layer[layer];
    }
    if (n == 0) return -1;
    *count = n;
    *hash = h;
    return 0;
}

/* The engine's layer-level expert copy issue (patch 0006, GGML_MOE_LAYER_ISSUE)
 * is on for every engine the coordinator launches — measured +6–7 % decode on
 * paired Windows test nodes, +13 % on DGX, byte-identical (2026-09-07). Workers get it
 * with their cache plan. IDLETOKEN_MOE_LAYER_ISSUE=0 turns it off for an A/B. */
static void coord_moe_layer_issue_env(void) {
    const char *e = getenv("IDLETOKEN_MOE_LAYER_ISSUE");
    setenv("GGML_MOE_LAYER_ISSUE", e && e[0] == '0' ? "0" : "1", 1);
}

static int coord_send_rpc_cache_plan(const idletoken_rpc_peer *peer,
                                     uint64_t request_id,
                                     unsigned lo, unsigned hi,
                                     const char *repo,
                                     uint8_t moe_mode, uint32_t pool_experts,
                                     uint32_t auto_weight_count,
                                     uint64_t auto_weight_hash) {
    uint8_t pay[512];
    idletoken_buf b;
    idletoken_buf_init(&b, pay, sizeof(pay));
    idletoken_buf_put_u8(&b, 2);
    /* Version 2 adds the exact expert-weight set identity. A zero count keeps
     * adaptive sizing off; otherwise count and hash must match the graph. */
    idletoken_buf_put_u8(&b, moe_mode);
    idletoken_buf_put_u16(&b, (uint16_t)lo);
    idletoken_buf_put_u16(&b, (uint16_t)hi);
    idletoken_buf_put_u16(&b, pool_experts > 0xFFFF ? 0xFFFF : (uint16_t)pool_experts);
    idletoken_buf_put_u32(&b, auto_weight_count);
    idletoken_buf_put_u64(&b, auto_weight_hash);
    idletoken_buf_put_str(&b, repo);
    idletoken_msg_header h = {
        .magic = IDLETOKEN_PROTO_MAGIC,
        .version = IDLETOKEN_PROTO_VERSION,
        .msg_type = IDLETOKEN_MSG_RPC_CACHE_PLAN,
        .payload_bytes = b.pos,
        .request_id = request_id,
        .stage_id = 0,
        .segment_id = IDLETOKEN_SEGMENT_NONE,
    };
    return b.err ? -1 : idletoken_send_msg(peer->fd, &h, pay, b.pos);
}

static int coord_wait_rpc_cache_ready(const idletoken_rpc_peer *peer,
                                      uint64_t request_id,
                                      unsigned want_lo, unsigned want_hi) {
    /* Bounded silence (CLUS-13). Direct local-GGUF validation normally needs
     * only an index scan; the generous legacy bound also covers a first-time
     * index build on a slow disk. */
    idletoken_set_recv_timeout(peer->fd, IDLETOKEN_CACHE_SILENCE_TIMEOUT_MS);
    for (;;) {
        uint8_t pay[512];
        idletoken_msg_header h;
        if (idletoken_recv_msg(peer->fd, &h, pay, sizeof(pay)) != 0) {
            fprintf(stderr, "coord: %s went silent or disconnected while "
                            "validating its local GGUF\n",
                    peer->hostname);
            return -1;
        }
        if (h.request_id != request_id) continue;
        idletoken_buf b;
        idletoken_buf_init(&b, pay, h.payload_bytes);
        if (h.msg_type == IDLETOKEN_MSG_RPC_CACHE_PROGRESS) {
            uint64_t done = 0, total = 0;
            idletoken_buf_get_u64(&b, &done);
            idletoken_buf_get_u64(&b, &total);
            if (!b.err)
                fprintf(stderr, "coord: %s local GGUF validation %.2f/%.2f GiB "
                                "(%.0f%%)\n",
                        peer->hostname,
                        (double)done / 1073741824.0,
                        (double)total / 1073741824.0,
                        total ? 100.0 * (double)done / (double)total : 100.0);
            continue;
        }
        if (h.msg_type != IDLETOKEN_MSG_RPC_CACHE_READY) continue;
        uint8_t ok = 0, z3[3];
        uint16_t lo = 0, hi = 0;
        uint64_t bytes = 0;
        uint32_t tensors = 0;
        char detail[256] = "";
        idletoken_buf_get_u8(&b, &ok);
        idletoken_buf_get_bytes(&b, z3, 3);
        idletoken_buf_get_u16(&b, &lo);
        idletoken_buf_get_u16(&b, &hi);
        idletoken_buf_get_u64(&b, &bytes);
        idletoken_buf_get_u32(&b, &tensors);
        idletoken_buf_get_str(&b, detail, sizeof(detail));
        /* The worker chose these bytes and we are about to print them. A
         * newline here forges a log line; the rest of this file's log parsing
         * (engine.rs keys on a "refuse:" marker) makes that worth closing. */
        if (!idletoken_peer_label_ok(detail, sizeof(detail)))
            snprintf(detail, sizeof(detail), "(unprintable detail from the worker)");
        if (b.err || lo != want_lo || hi != want_hi || !ok) {
            fprintf(stderr, "coord: worker %s failed local GGUF validation: %s\n",
                    peer->hostname, detail[0] ? detail : "malformed response");
            return -1;
        }
        fprintf(stderr, "coord: worker %s local GGUF ready: layers [%u,%u), "
                        "%u tensors, %.2f GiB\n",
                peer->hostname, (unsigned)lo, (unsigned)hi, tensors,
                (double)bytes / 1073741824.0);
        return 0;
    }
}

/* RPC startup is deliberately deferred until after RPC_CACHE_PLAN. The worker
 * can therefore validate its complete local GGUF, set the exact layer/mode
 * environment, and start rpc-server once. `expected_endpoint` is the endpoint
 * already used to build --rpc; accepting a different value here would make
 * the readiness check describe one socket while llama-server dials another. */
static int coord_wait_rpc_ready(idletoken_worker_info *worker,
                                const char *expected_endpoint) {
    idletoken_set_recv_timeout(worker->fd, IDLETOKEN_RPC_READY_TIMEOUT_MS);
    uint8_t pay[512];
    idletoken_msg_header h;
    if (idletoken_recv_msg(worker->fd, &h, pay, sizeof(pay)) != 0 ||
        h.msg_type != IDLETOKEN_MSG_RPC_READY ||
        h.request_id != worker->rpc_request_id) {
        fprintf(stderr, "coord: worker %s did not reach RPC_READY (%s)\n",
                worker->hostname,
                errno ? strerror(errno) : "unexpected message");
        return -1;
    }
    idletoken_buf b;
    idletoken_buf_init(&b, pay, h.payload_bytes);
    char endpoint[64] = "";
    idletoken_buf_get_str_strict(&b, endpoint, sizeof(endpoint));
    if (b.err || !idletoken_peer_host_ok(endpoint, sizeof(endpoint)) ||
        strcmp(endpoint, expected_endpoint) != 0) {
        fprintf(stderr, "coord: worker %s reported rpc endpoint '%s', expected "
                        "'%s' — refusing a changed or malformed route\n",
                worker->hostname, endpoint, expected_endpoint);
        return -1;
    }
    char host[64] = "";
    const char *colon = strrchr(endpoint, ':');
    const size_t host_len = colon ? (size_t)(colon - endpoint) : strlen(endpoint);
    if (host_len < sizeof(host)) {
        memcpy(host, endpoint, host_len);
        host[host_len] = '\0';
    }
    if (idletoken_ip_is_overlay(host)) {
        fprintf(stderr, "coord: worker %s bound rpc-server to %s, which is on "
                        "an overlay network; tensor traffic must use the real LAN\n",
                worker->hostname, endpoint);
        return -1;
    }
    int probe = idletoken_connect_tcp(endpoint);
    if (probe < 0) {
        fprintf(stderr, "coord: worker %s says rpc-server is ready on %s, but "
                        "this machine cannot connect to it. Check the worker's "
                        "inbound firewall rule for this port.\n",
                worker->hostname, endpoint);
        return -1;
    }
    close(probe);
    idletoken_set_recv_timeout(worker->fd, 0);
    fprintf(stderr, "coord: worker %s rpc-server is reachable on %s\n",
            worker->hostname, endpoint);
    return 0;
}

static int cluster_text_append(char *dst, size_t cap, const char *fmt, ...) {
    const size_t used = strlen(dst);
    if (used >= cap) return -1;
    va_list ap;
    va_start(ap, fmt);
    const int n = vsnprintf(dst + used, cap - used, fmt, ap);
    va_end(ap);
    return n >= 0 && (size_t)n < cap - used ? 0 : -1;
}

/* One tensor override per node, not per layer: enumerating the layer numbers
 * inside a regex keeps the Windows command line well below its 32 KiB limit
 * even for a 256-layer model. `target` is CPU for the coordinator or the
 * endpoint-local RPC1[host:port] buffer type for a remote worker. */
static int cluster_append_moe_override(char *dst, size_t cap, int *n_entries,
                                       uint32_t lo, uint32_t hi,
                                       const char *target) {
    if (lo >= hi) return 0;
    if (cluster_text_append(dst, cap, "%sblk\\.(", *n_entries ? "," : "") != 0)
        return -1;
    for (uint32_t layer = lo; layer < hi; ++layer) {
        if (cluster_text_append(dst, cap, "%s%u", layer == lo ? "" : "|", layer) != 0)
            return -1;
    }
    if (cluster_text_append(dst, cap,
            ")\\.ffn_(up|down|gate|gate_up)_(ch|)exps=%s", target) != 0)
        return -1;
    (*n_entries)++;
    return 0;
}

static int cluster_append_output_head_override(char *dst, size_t cap,
                                               int *n_entries,
                                               const char *target) {
    if (!dst || !n_entries || !target || !target[0]) return -1;
    if (cluster_text_append(dst, cap,
            "%soutput\\.(weight|bias)=%s,output_norm\\.(weight|bias)=%s",
            *n_entries ? "," : "", target, target) != 0)
        return -1;
    *n_entries += 2;
    return 0;
}

static int cluster_moe_args_selftest(void) {
    int fails = 0;

    {
        const uint64_t MiB = 1ull << 20;
        idletoken_llm_model_size fixture = {0};
        fixture.n_layers = 1;
        fixture.n_expert = 8;
        fixture.n_expert_used = 2;
        fixture.expert_bytes_per_layer[0] = 256 * MiB;
        fixture.expert_pool_slot_bytes_per_layer[0] = 32 * MiB;
        fixture.expert_pool_max_tensor_per_layer[0] = 128 * MiB;
        fixture.expert_pool_weight_count_per_layer[0] = 3;
        uint64_t slots = 0, fixed = 0;
        if (idletoken_llama_moe_cache_budget(&fixture, 0, 1, &slots, &fixed) == 0 &&
            slots == 32 * MiB && fixed == 640 * MiB + 4 * 512 &&
            coord_moe_pool_room(fixed + 64 * MiB, fixed) == 64 * MiB &&
            coord_moe_pool_room(fixed, fixed) == 0 &&
            coord_moe_pool_room(fixed - 1, fixed) == 0) {
            fprintf(stderr, "selftest PASS MoE pool budgets reserve, staging, tails and active slots\n");
        } else {
            fprintf(stderr, "selftest FAIL MoE pool reserve drifted from the engine\n");
            fails++;
        }
    }

    /* Both cache widths follow model metadata: one route is the runtime
     * execution floor, while the planner's reuse target is max(two routes,
     * one third of all experts). Keep all curated routing widths represented
     * so a convenient top-8 model cannot turn back into a global threshold. */
    {
        static const uint32_t active[] = { 4, 6, 8, 10 };
        int bad = 0;
        for (size_t i = 0; i < sizeof active / sizeof active[0]; i++) {
            idletoken_llm_model_size model = {0};
            model.n_expert = 256;
            model.n_expert_used = active[i];
            bad += !coord_moe_pool_covers_active(active[i], active[i]);
            bad += coord_moe_pool_covers_active(active[i] - 1, active[i]);
            bad += idletoken_llama_moe_cache_target_experts(&model) != 86;
        }
        idletoken_llm_model_size route_dominates = {0};
        route_dominates.n_expert = 12;
        route_dominates.n_expert_used = 6;
        bad += idletoken_llama_moe_cache_target_experts(&route_dominates) != 12;
        if (!bad && !coord_moe_pool_covers_active(8, 10) &&
            coord_moe_pool_covers_active(6, 6)) {
            fprintf(stderr, "selftest PASS MoE pool floor follows top-4/6/8/10 model metadata; execution floor and metadata-derived reuse target follow expert counts\n");
        } else {
            fprintf(stderr, "selftest FAIL MoE cache widths used a model-independent threshold\n");
            fails++;
        }
    }

    /* Regression: single-machine Hybrid reserves every useful byte-exact
     * planned capacity before graph allocation. A capacity below the active
     * route requests no pool; a relaxed capacity between the active floor and
     * the reuse target remains valid. The separate cluster AUTO path keeps
     * the same execution-floor rule. */
    {
        const int ok =
            coord_moe_single_pool_runtime_capacity(1, 0, 0, 8) == 0 &&
            coord_moe_single_pool_runtime_capacity(1, 0, 7, 8) == 0 &&
            coord_moe_single_pool_runtime_capacity(1, 0, 8, 8) == 8 &&
            coord_moe_single_pool_runtime_capacity(1, 0, 13, 8) == 13 &&
            coord_moe_single_pool_runtime_capacity(1, 1, 13, 8) == 13 &&
            coord_moe_single_pool_runtime_capacity(1, 1, 0, 8) == 0 &&
            coord_moe_single_pool_runtime_capacity(0, 0, 13, 8) == 0 &&
            !coord_moe_pool_should_adapt(1, 0, 7, 8) &&
             coord_moe_pool_should_adapt(1, 0, 8, 8) &&
            !coord_moe_pool_should_adapt(1, 1, 8, 8) &&
            !coord_moe_pool_should_adapt(0, 0, 8, 8);
        if (ok) {
            fprintf(stderr, "selftest PASS single MoE preallocates its planned cache and cluster AUTO keeps the active-route floor\n");
        } else {
            fprintf(stderr, "selftest FAIL MoE runtime pool drifted from the strict/relaxed plan\n");
            fails++;
        }
    }

    char args[256] = "";
    int entries = 0;
    const char *expected =
        "blk\\.(2|3|4)\\.ffn_(up|down|gate|gate_up)_(ch|)exps=RPC1[10.0.0.2:50052]";
    if (cluster_append_moe_override(args, sizeof(args), &entries, 2, 5,
                                    "RPC1[10.0.0.2:50052]") == 0 &&
        entries == 1 && strcmp(args, expected) == 0) {
        fprintf(stderr, "selftest PASS cluster MoE emits one node-local override\n");
    } else {
        fprintf(stderr, "selftest FAIL cluster MoE node-local override: '%s'\n", args);
        fails++;
    }

    {
        char head[160] = "";
        int head_entries = 0;
        const char *head_expected =
            "output\\.(weight|bias)=CUDA0,output_norm\\.(weight|bias)=CUDA0";
        if (cluster_append_output_head_override(
                head, sizeof(head), &head_entries, "CUDA0") == 0 &&
            head_entries == 2 && strcmp(head, head_expected) == 0) {
            fprintf(stderr, "selftest PASS cluster output head is pinned locally\n");
        } else {
            fprintf(stderr, "selftest FAIL cluster output-head override: '%s'\n", head);
            fails++;
        }
    }

    if (cluster_append_moe_override(args, sizeof(args), &entries, 5, 5,
                                    "CPU") == 0 && entries == 1 &&
        strcmp(args, expected) == 0) {
        fprintf(stderr, "selftest PASS cluster MoE skips empty RAM ranges\n");
    } else {
        fprintf(stderr, "selftest FAIL cluster MoE empty range handling\n");
        fails++;
    }

    char tiny[24] = "";
    int tiny_entries = 0;
    if (cluster_append_moe_override(tiny, sizeof(tiny), &tiny_entries, 0, 4,
                                    "CPU") != 0) {
        fprintf(stderr, "selftest PASS cluster MoE argument overflow fails closed\n");
    } else {
        fprintf(stderr, "selftest FAIL cluster MoE argument overflow was accepted\n");
        fails++;
    }

    /* The engine-binary probe behind the RPC command-set capabilities: the
     * marker straddling the scanner's 1 MiB chunk boundary is the case a
     * naive chunked search misses. */
    {
        const char *td = getenv("TMPDIR");
        if (!td || !td[0]) td = getenv("TEMP");
        if (!td || !td[0]) td = "/tmp";
        char with[1024], without[1024], missing[1024];
        snprintf(with, sizeof(with), "%s/idletoken-marker-with-%ld", td, (long)getpid());
        snprintf(without, sizeof(without), "%s/idletoken-marker-without-%ld", td, (long)getpid());
        snprintf(missing, sizeof(missing), "%s/idletoken-marker-missing-%ld", td, (long)getpid());
        FILE *f = fopen(with, "wb");
        int wrote = 0;
        if (f) {
            /* 1 MiB minus 5 bytes of filler, then the marker: it starts in
             * the first chunk and ends in the second. */
            static const char filler[4096] = { 'x' };
            size_t left = (1u << 20) - 5;
            wrote = 1;
            while (left > 0 && wrote) {
                size_t k = left < sizeof(filler) ? left : sizeof(filler);
                wrote = fwrite(filler, 1, k, f) == k;
                left -= k;
            }
            wrote = wrote && fputs("selected-expert ranges locally", f) >= 0;
            fclose(f);
        }
        FILE *g = fopen(without, "wb");
        if (g) { fputs("no marker here, only selected experts", g); fclose(g); }
        if (wrote && g &&
            idletoken_engine_has_node_local_moe(with) == 1 &&
            idletoken_engine_has_node_local_moe(without) == 0 &&
            idletoken_engine_has_node_local_moe(missing) == -1) {
            fprintf(stderr, "selftest PASS engine marker probe: present (across a "
                            "chunk boundary) / absent / unreadable\n");
        } else {
            fprintf(stderr, "selftest FAIL engine marker probe (with=%d without=%d "
                            "missing=%d)\n",
                    idletoken_engine_has_node_local_moe(with),
                    idletoken_engine_has_node_local_moe(without),
                    idletoken_engine_has_node_local_moe(missing));
            fails++;
        }
        remove(with); remove(without);
    }
    return fails;
}

/* --- llamacpp cluster mode (v2 WS-C + the B2 plan consumer) ----------------
 *
 * Accept `n_remote` rpc-supervisor workers over the existing pairing/HELLO
 * channel, enforce the WS-C invariants (pairing mandatory, one llama.cpp
 * version, no overlay endpoints), hand each worker the cluster TLS PSK, run
 * the WS-B2 planner over coordinator + workers, and drive one local
 * idletoken-server with --rpc/--device/--tensor-split from the plan.
 *
 * Device order is load-bearing (G-PRIV-7 precondition): by default llama.cpp
 * puts RPC devices BEFORE local ones and assigns layer 0 to the first device,
 * which would hand the first layers to a remote machine. We therefore pass an
 * explicit --device list with the LOCAL device first, matching the plan's
 * coordinator-first tensor_split order. llama.cpp additionally pins the input
 * (token_embd) layer to the host CPU unconditionally, so embedding lookup and
 * layer 0 both stay on this machine. The packet-level G-PRIV-7 gate lands in
 * WS-F. */
static int run_llamacpp_cluster_mode(
        const char *llama_bin, const char *llama_gguf, int llama_port,
        const char *api_bind, const char *api_token, uint32_t ctx_size,
        const char *bind, int disc_port, int n_remote, int force_cluster,
        const char *pair_code_in, int create,
        const char *pair_acct, const char *acct_token, const char *rendezvous,
        const idletoken_llm_model_size *msize, const idletoken_node_mem *me) {
    if (n_remote < 1 || n_remote > IDLETOKEN_LLPLAN_MAX_NODES - 1) {
        fprintf(stderr, "idletoken-coord: cluster mode supports 1..%d remote "
                        "workers (got %d)\n", IDLETOKEN_LLPLAN_MAX_NODES - 1, n_remote);
        return 2;
    }

    /* Engine version of THIS machine — the value every worker must match.
     * Unprovable = refuse: the invariant cannot be enforced by guessing. */
    char self_ver[IDLETOKEN_ENGINE_VERSION_MAX] = "";
    if (idletoken_engine_version(llama_bin, self_ver, sizeof(self_ver)) != 0) {
        fprintf(stderr, "idletoken-coord: cannot determine the engine version "
                        "(`%s --version` failed) — refusing to form a cluster "
                        "whose version invariant cannot be checked\n", llama_bin);
        return 2;
    }
    fprintf(stderr, "coord: engine version %s (cluster invariant: every node "
                    "must match)\n", self_ver);
    /* The version string is a function of the upstream pin only; whether
     * THIS llama-server carries the node-local MoE RPC commands (patch 0005)
     * is read from the binary itself. A 0005 llama-server sends
     * GET_DEVICE_TYPE to every rpc-server it registers, so a worker whose
     * engine lacks the command set must be refused at HELLO, not discovered
     * mid-load. Unreadable (-1) is treated as "has it": the stricter side. */
    const int self_node_local = idletoken_engine_has_node_local_moe(llama_bin);
    fprintf(stderr, "coord: engine %s the node-local MoE RPC commands "
                    "(patch 0005)%s\n",
            self_node_local == 0 ? "lacks" : "has",
            self_node_local < 0 ? " [assumed: binary unreadable]" : "");

    /* Pairing is MANDATORY here: the TLS PSK travels wrapped under the pairing
     * session key, and without pairing there is no key to wrap it with. */
    idletoken_pair_id pair_id;
    char minted[16] = "";
    if (pair_acct) {
        if (!acct_token || !rendezvous) {
            fprintf(stderr, "idletoken-coord: --pair-account needs "
                            "--account-token and --rendezvous\n");
            return 2;
        }
        if (idletoken_pair_id_from_account(&pair_id, pair_acct, acct_token,
                                           rendezvous) != 0) {
            fprintf(stderr, "idletoken-coord: bad account pairing spec\n");
            return 2;
        }
    } else {
        if (create && !pair_code_in) {
            if (idletoken_pair_code_mint(minted, sizeof(minted)) != 0) {
                fprintf(stderr, "idletoken-coord: could not mint a join code\n");
                return 1;
            }
            pair_code_in = minted;
        }
        if (!pair_code_in) {
            fprintf(stderr, "idletoken-coord: cluster mode requires pairing "
                            "(--create / --pair-code / --pair-account): the "
                            "RPC TLS credential is delivered through the "
                            "pairing channel and must never cross the LAN in "
                            "the clear\n");
            return 2;
        }
        if (!idletoken_pair_code_valid(pair_code_in)) {
            fprintf(stderr, "idletoken-coord: invalid join code '%s'\n", pair_code_in);
            return 2;
        }
        if (idletoken_pair_id_from_code(&pair_id, pair_code_in) != 0) {
            fprintf(stderr, "idletoken-coord: bad join code\n");
            return 2;
        }
    }

    /* The cluster TLS PSK (persisted; see rpc_psk_load_or_mint). */
    char psk_hex[65] = "";
    uint8_t psk_raw[32];
    if (rpc_psk_load_or_mint(psk_hex, psk_raw) != 0) return 1;

    int lfd = idletoken_listen_tcp(bind);
    if (lfd < 0) {
        fprintf(stderr, "idletoken-coord: listen(%s): %s\n", bind, strerror(errno));
        return 1;
    }

    /* Advertise on the LAN so workers join by code with no manual address. */
    idletoken_discovery *disc = NULL;
    {
        char lan_ip[64] = "127.0.0.1";
        idletoken_local_ipv4(lan_ip, sizeof(lan_ip));
        int coord_port = 14100;
        { const char *c = strrchr(bind, ':'); if (c) coord_port = atoi(c + 1); }
        char adv_addr[80];
        snprintf(adv_addr, sizeof(adv_addr), "%s:%d", lan_ip, coord_port);
        disc = idletoken_discovery_multi((uint16_t)disc_port, NULL);
        if (!disc || disc->advertise(disc, &pair_id, adv_addr) != 0) {
            fprintf(stderr, "idletoken-coord: failed to start LAN advertising\n");
            if (disc) disc->destroy(disc);
            close(lfd);
            return 1;
        }
        fprintf(stderr, "\ncoord: cluster pairing active (%s mode) — advertising "
                        "%s on udp/%d\n",
                pair_id.mode == IDLETOKEN_PAIR_MODE_ACCOUNT ? "account" : "code",
                adv_addr, disc_port);
        if (pair_acct == NULL && pair_code_in)
            fprintf(stderr, "\n  ================  JOIN CODE:  %s  ================\n\n",
                    pair_code_in);
    }

    static idletoken_worker_info ws[IDLETOKEN_LLPLAN_MAX_NODES - 1];
    memset(ws, 0, sizeof(ws));
    int n = 0;
    /* Bounded wait (2026-08-15). An rpc worker needs no weights — the
     * coordinator's idletoken-server holds the GGUF and pushes tensors over RPC —
     * so a machine that is coming at all connects in seconds. Waiting forever
     * turned "the other machine never made it" into a coordinator blocked in
     * accept() with nothing but "starting" on screen, which is the failure the
     * user cannot distinguish from slowness. Override with
     * IDLETOKEN_JOIN_WAIT_S (0 = wait forever, the old behaviour). */
    long join_wait_s = 180;
    {
        const char *jw = getenv("IDLETOKEN_JOIN_WAIT_S");
        if (jw && *jw) join_wait_s = atol(jw);
    }
    time_t wait_started = time(NULL);
    while (n < n_remote) {
        fprintf(stderr, "coord: waiting for rpc worker %d/%d on %s\n",
                n + 1, n_remote, bind);
        int cfd;
        if (join_wait_s <= 0) {
            cfd = idletoken_accept_tcp(lfd);
        } else {
            /* One second at a time so the deadline is measured against the
             * WHOLE wait, not restarted by every rejected connection. */
            cfd = -2;
            while (cfd == -2) {
                if (difftime(time(NULL), wait_started) >= (double)join_wait_s) break;
                cfd = idletoken_accept_tcp_timeout(lfd, 1000);
            }
            if (cfd == -2) {
                /* The "refuse:" marker is what the client's supervisor keys on
                 * to show this sentence instead of a bare "crashed" — matching
                 * on the last stderr line would be at the mercy of whatever
                 * cleanup prints next (engine.rs refusal_reason). */
                fprintf(stderr,
                        "idletoken-coord: refuse: only %d of %d machines joined within %lds. "
                        "Check that IdleToken is running on the other machine(s), that they "
                        "used this cluster's join code, and that the firewall allows TCP %s.\n",
                        n, n_remote, join_wait_s, bind);
                if (disc) disc->destroy(disc);
                close(lfd);
                /* 3 = "refused with a stated reason" — the supervisor's
                 * refusal channel, so the client shows the sentence above
                 * instead of a generic crash. */
                return 3;
            }
        }
        if (cfd < 0) {
            fprintf(stderr, "coord: accept: %s\n", strerror(errno));
            if (disc) disc->destroy(disc);
            close(lfd);
            return 1;
        }
        ws[n].fd = cfd;

        /* Every read below this point is bounded (CLUS-05). This loop is
         * serial by design — one machine is admitted at a time — so an
         * unbounded read on any step turns "open a TCP connection and say
         * nothing" into a complete, credential-free denial of cluster
         * formation by anything on the LAN. The join-wait deadline above
         * cannot save us: it is measured around accept(), and the stall
         * happens after accept() has already returned. */
        idletoken_set_recv_timeout(cfd, IDLETOKEN_JOIN_STEP_TIMEOUT_MS);

        if (idletoken_pair_server_auth(cfd, &pair_id, ws[n].session_key) != 0) {
            fprintf(stderr, "coord: rejected an unauthenticated join attempt (%s)\n",
                    strerror(errno));
            memset(ws[n].session_key, 0, sizeof(ws[n].session_key));
            close(cfd);
            continue;
        }
        ws[n].has_session_key = 1;
        {
            char fp[9];
            session_key_fp(ws[n].session_key, fp);
            fprintf(stderr, "coord: worker %d passed pairing auth (session=%s)\n",
                    n, fp);
        }

        uint64_t rid = 0;
        if (do_hello(cfd, &ws[n], &rid) != 0) { close(cfd); continue; }
        ws[n].rpc_request_id = rid;

        /* WS-C3: the ONE cluster invariant — same llama.cpp build everywhere.
         * (OS families may mix freely now; the old G-HOMO rule is a ds4-era
         * gate and does not apply to the llama.cpp line.) */
        if (ws[n].engine_version[0] == '\0') {
            char why[256];
            snprintf(why, sizeof(why),
                     "machine %s did not report its llama.cpp engine version -- "
                     "its idletoken-worker build predates the version check. "
                     "Upgrade IdleToken on %s.",
                     ws[n].hostname, ws[n].hostname);
            fprintf(stderr, "coord: refused %s: %s\n", ws[n].hostname, why);
            send_hello_reject(cfd, rid, /*reasoncode=*/2, why);
            close(cfd);
            continue;
        }
        if (strcmp(ws[n].engine_version, self_ver) != 0) {
            char why[256];
            snprintf(why, sizeof(why),
                     "machine %s runs llama.cpp %s, this cluster runs %s -- "
                     "upgrade %s so every node runs the same engine build.",
                     ws[n].hostname, ws[n].engine_version, self_ver,
                     ws[n].hostname);
            fprintf(stderr, "coord: refused %s: %s\n", ws[n].hostname, why);
            send_hello_reject(cfd, rid, /*reasoncode=*/2, why);
            close(cfd);
            continue;
        }

        /* Hard invariant #3: tensor traffic never crosses an overlay. */
        {
            char host[64] = "";
            const char *colon = strrchr(ws[n].bind_addr, ':');
            size_t hl = colon ? (size_t)(colon - ws[n].bind_addr)
                              : strlen(ws[n].bind_addr);
            if (hl < sizeof(host)) { memcpy(host, ws[n].bind_addr, hl); host[hl] = '\0'; }
            if (idletoken_ip_is_overlay(host)) {
                char why[256];
                snprintf(why, sizeof(why),
                         "machine %s offered rpc endpoint %s, which is on an "
                         "overlay network (Tailscale/CGNAT 100.64.0.0/10, "
                         "proxy TUN 198.18.0.0/15, or fd7a:115c:a1e0::/48). "
                         "Tensor traffic must use the real LAN; bind the "
                         "rpc-server to the machine's LAN interface.",
                         ws[n].hostname, ws[n].bind_addr);
                fprintf(stderr, "coord: refused %s: %s\n", ws[n].hostname, why);
                send_hello_reject(cfd, rid, /*reasoncode=*/3, why);
                close(cfd);
                continue;
            }
        }

        if (send_hello_ack(cfd, rid) != 0)          { close(cfd); continue; }
        if (recv_resource_report(cfd, &ws[n]) != 0) { close(cfd); continue; }

        /* Wildcard rewrite (same as the legacy path): a worker that could not
         * name its own LAN ip gets the peer ip of this very connection. */
        {
            char host[64] = "", pip[16] = "";
            const char *colon = strrchr(ws[n].bind_addr, ':');
            size_t hlen = colon ? (size_t)(colon - ws[n].bind_addr)
                                : strlen(ws[n].bind_addr);
            if (hlen < sizeof(host)) { memcpy(host, ws[n].bind_addr, hlen); host[hlen] = '\0'; }
            int wildcard = (host[0] == '\0' || !strcmp(host, "0.0.0.0") ||
                            !strcmp(host, "*"));
            if (wildcard && colon &&
                idletoken_peer_ip(cfd, pip, sizeof(pip)) == 0 && pip[0]) {
                int wport = atoi(colon + 1);
                char rewritten[24];
                snprintf(rewritten, sizeof(rewritten), "%s:%d", pip, wport);
                fprintf(stderr, "coord: worker %d rpc addr %s -> %s (peer ip)\n",
                        n, ws[n].bind_addr, rewritten);
                snprintf(ws[n].bind_addr, sizeof(ws[n].bind_addr), "%s", rewritten);
            }
        }

        /* WS-C2: hand over the cluster TLS PSK, wrapped under the pairing
         * session key. The plaintext PSK never touches this socket. */
        {
            uint8_t nonce[IDLETOKEN_PAIR_NONCE_BYTES];
            uint8_t ct[IDLETOKEN_SESSION_KEY_BYTES];
            uint8_t tag[IDLETOKEN_PAIR_TAG_BYTES];
            idletoken_disc_random_bytes(nonce, sizeof(nonce));
            idletoken_pair_wrap_secret(ws[n].session_key, nonce, psk_raw, ct, tag);

            uint8_t pay[4 + sizeof(nonce) + sizeof(ct) + sizeof(tag)];
            idletoken_buf b;
            idletoken_buf_init(&b, pay, sizeof(pay));
            idletoken_buf_put_u8(&b, 1);              /* payload version */
            uint8_t z3[3] = {0};
            /* Reserved byte 0 is a backwards-compatible capability request.
             * Old coordinators leave it zero, so an updated worker keeps one
             * RPC device and all subsequent device indices remain unchanged.
             * An updated coordinator requests CPU only for an MoE run. */
            /* rpc-cpu-v1 is advertised only by a worker whose rpc-server
             * binary carries patch 0005; the coordinator's own llama-server
             * must carry it too, or the range-copy command has no sender. */
            const int worker_can_expose_cpu =
                msize->n_expert > 0 &&
                strstr(ws[n].version, "rpc-cpu-v1") != NULL &&
                IDLETOKEN_BACKEND_OF_OS(ws[n].os_family) == IDLETOKEN_NODE_BACKEND_CUDA;
            /* Expose the owner-local CPU device whenever the selected MoE and
             * both engines support it. This is only a capability: the planner
             * still selects GPU_ONLY whenever usable VRAM is sufficient, and
             * only assigns expert tensors to CPU when VRAM is short. */
            ws[n].rpc_cpu_active =
                worker_can_expose_cpu && self_node_local == 1;
            if (worker_can_expose_cpu && self_node_local != 1) {
                fprintf(stderr, "coord: worker %s has owner-local MoE RAM, but "
                                "this coordinator's engine %s the node-local "
                                "MoE RPC commands (patch 0005); it cannot be used\n",
                        ws[n].hostname,
                        self_node_local == 0 ? "lacks" : "could not be checked for");
            } else if (worker_can_expose_cpu) {
                fprintf(stderr, "coord: worker %s exposes owner-local RAM as a "
                                "zero-share MoE capability; the resource planner "
                                "will use it only if GPU_ONLY cannot fit\n",
                        ws[n].hostname);
            }
            z3[0] = ws[n].rpc_cpu_active ? 1 : 0;
            idletoken_buf_put_bytes(&b, z3, 3);
            idletoken_buf_put_bytes(&b, nonce, sizeof(nonce));
            idletoken_buf_put_bytes(&b, ct, sizeof(ct));
            idletoken_buf_put_bytes(&b, tag, sizeof(tag));
            idletoken_msg_header h = {
                .magic = IDLETOKEN_PROTO_MAGIC,
                .version = IDLETOKEN_PROTO_VERSION,
                .msg_type = IDLETOKEN_MSG_RPC_ASSIGN,
                .payload_bytes = b.pos,
                .request_id = rid,
                .stage_id = IDLETOKEN_STAGE_COORD,
                .segment_id = IDLETOKEN_SEGMENT_NONE,
            };
            if (b.err || idletoken_send_msg(cfd, &h, pay, b.pos) != 0) {
                fprintf(stderr, "coord: send RPC_ASSIGN to %s failed: %s\n",
                        ws[n].hostname, strerror(errno));
                close(cfd);
                continue;
            }
        }

        fprintf(stderr,
                "coord: rpc worker %d admitted: %-16s %s engine=%s os=%s "
                "vram_usable=%.1fGiB ram_usable=%.1fGiB ram_pinnable=%.1fGiB%s\n",
                n, ws[n].hostname, ws[n].bind_addr, ws[n].engine_version,
                idletoken_os_family_name(ws[n].os_family),
                ws[n].vram_usable / 1073741824.0,
                ws[n].ram_usable / 1073741824.0,
                ws[n].ram_pinnable / 1073741824.0,
                !ws[n].ram_pinnable ? " (not measured: unconstrained)" : " (hard cap)");
        n++;
    }
    if (disc) { disc->destroy(disc); disc = NULL; }

    /* The join deadlines above exist to stop a stranger holding the accept
     * loop. Past this point every fd belongs to a machine that proved the join
     * code and the sockets carry long-lived control traffic (heartbeats, and a
     * shard fetch that legitimately runs for minutes), so the per-step deadline
     * comes off here and each long phase sets its own. Leaving it on would turn
     * a slow-but-honest worker into a dropped one. */
    for (int i = 0; i < n; i++) idletoken_set_recv_timeout(ws[i].fd, 0);

    /* Direct local-GGUF loading is a cluster invariant. An older worker would
     * create a second model-sized tensor cache even though it already owns the
     * complete GGUF. */
    for (int i = 0; i < n; i++) {
        if (!strstr(ws[i].version, "rpc-gguf-v3")) {
            fprintf(stderr, "idletoken-coord: refuse: worker %s does not "
                            "support the current direct-GGUF/cache-plan protocol "
                            "(rpc-gguf-v3). "
                            "Upgrade IdleToken on that machine; copied tensor "
                            "shards, full-model RPC transfer, and an empty "
                            "rpc-server warm-up are not allowed.\n",
                    ws[i].hostname);
            for (int j = 0; j < n; j++) close(ws[j].fd);
            close(lfd);
            return 3;
        }
        /* rpcdt-v1 = the worker's rpc-server carries patch 0005. It is
         * required exactly when this coordinator's llama-server carries it
         * (a 0005 client sends GET_DEVICE_TYPE at registration and an older
         * server drops the connection); an older client against a newer
         * server is fine, the extra commands are simply never sent. */
        const int worker_node_local = strstr(ws[i].version, "rpcdt-v1") != NULL;
        if (self_node_local != 0 && !worker_node_local) {
            fprintf(stderr, "idletoken-coord: refuse: this coordinator's engine "
                            "carries the node-local MoE RPC commands (patch "
                            "0005) and the engine on worker %s does not; a 0005 "
                            "llama-server cannot load against an older "
                            "rpc-server. Rebuild or upgrade the engine on %s "
                            "(same pin, same patch series).\n",
                    ws[i].hostname, ws[i].hostname);
            for (int j = 0; j < n; j++) close(ws[j].fd);
            close(lfd);
            return 3;
        }
        if (self_node_local == 0 && worker_node_local)
            fprintf(stderr, "coord: note: worker %s's engine is newer than this "
                            "coordinator's (node-local MoE commands present, "
                            "unused)\n", ws[i].hostname);
    }

    /* --- consume the WS-B2 plan ------------------------------------------ */
    idletoken_node_mem nodes[IDLETOKEN_LLPLAN_MAX_NODES];
    memset(nodes, 0, sizeof(nodes));
    nodes[0] = *me;   /* coordinator = node 0 (the planner pins layer 0 here) */
    nodes[0].backend = IDLETOKEN_BACKEND_OF_OS(IDLETOKEN_OS_FAMILY_SELF);
    for (int i = 0; i < n; i++) {
        nodes[i + 1].vram_usable = ws[i].vram_usable;
        nodes[i + 1].unified     = ws[i].unified;
        nodes[i + 1].backend     = IDLETOKEN_BACKEND_OF_OS(ws[i].os_family);
        /* Old workers and unified-memory nodes remain GPU-only. A new CUDA
         * worker exposes CPU as an RPC backing device, but the planner may use
         * this RAM only for expert tensors belonging to that same node. */
        nodes[i + 1].ram_usable  =
            ws[i].rpc_cpu_active &&
            !ws[i].unified &&
            nodes[i + 1].backend == IDLETOKEN_NODE_BACKEND_CUDA
                ? ws[i].ram_usable : 0;
        /* The worker's measured page-lockable ceiling (HELLO); the planner
         * caps that node's RAM-resident experts at min(usable, pinnable).
         * Forgotten here on the first 0.1.50: the table is memset to zero, so
         * the cap silently read "unmeasured" and a 48 GiB Windows test node was handed 33,984 MiB
         * against a 31,324 MiB ceiling (2026-09-07 13:14). */
        nodes[i + 1].ram_pinnable = worker_plan_ram_pinnable(&ws[i]);
        snprintf(nodes[i + 1].label, sizeof nodes[i + 1].label,
                 "%s", ws[i].hostname);
    }
    const int n_nodes = n + 1;
    const int legacy_force = allow_small_cluster_env();
    if (force_cluster)
        fprintf(stderr, "coord: deployment: multi-machine mode selected by the user\n");
    else if (legacy_force)
        fprintf(stderr, "coord: WARNING: IDLETOKEN_ALLOW_SMALL_CLUSTER=1 — "
                        "legacy alias for --force-cluster\n");

    idletoken_llama_plan lplan;
    if (idletoken_plan_llamacpp(msize, nodes, n_nodes, 0, ctx_size,
                                force_cluster || legacy_force, &lplan) != 0) {
        fprintf(stderr, "idletoken-coord: internal scheduler error\n");
        for (int i = 0; i < n; i++) close(ws[i].fd);
        close(lfd);
        return 1;
    }
    fprintf(stderr, "coord: scheduler: %s\n", lplan.why);
    if (lplan.kind == IDLETOKEN_LLPLAN_REFUSE) {
        for (int i = 0; i < n; i++) close(ws[i].fd);
        close(lfd);
        return 3;
    }
    /* An estimated sparse layout is for the client's resource card, never for
     * a launch: expert prefixes and Engram table placement both require the
     * exact tensor directory. Weights are an admission precondition, so this
     * should be unreachable — which is exactly why it is checked. */
    if (lplan.estimated) {
        fprintf(stderr, "idletoken-coord: refusing to start on an ESTIMATED "
                        "sparse tensor layout — the GGUF was not readable, so "
                        "the Hybrid placement would be guessed. Verify the "
                        "model download and start again.\n");
        for (int i = 0; i < n; i++) close(ws[i].fd);
        close(lfd);
        return 3;
    }
    if (coord_unmanaged_engram_refusal(&lplan) != 0) { /* ENGRAM_LAUNCH_GUARD */
        for (int i = 0; i < n; i++) close(ws[i].fd);
        close(lfd);
        return 3;
    }
    if (lplan.kind == IDLETOKEN_LLPLAN_SINGLE) {
        fprintf(stderr, "coord: releasing %d paired worker(s) — the model fits "
                        "this machine and clustering would only add round-trip "
                        "cost\n", n);
        for (int i = 0; i < n; i++) close(ws[i].fd);
        close(lfd);
        g_llama_slots = llama_decide_slots(
            idletoken_llama_seq_slots(me, msize, ctx_size, 1.0,
                                      IDLETOKEN_LLAMA_SLOT_CAP),
            me, msize, ctx_size, "single machine after all");
        g_llama_gpu_only = 1;
        return run_llamacpp_mode(llama_bin, llama_gguf, llama_port, api_bind,
                                 api_token, ctx_size, NULL, NULL, 0, NULL, 0,
                                 NULL, 0, me, 1, msize->mtp_enabled);
    }

    /* CLUSTER. Build --rpc / --device / --tensor-split from the plan.
     *
     * The plan orders nodes coordinator-first. We keep exactly that order in
     * all three lists: the local device is named FIRST in --device (so it
     * receives the first tensor_split share, i.e. layer 0), and RPC devices
     * follow in --rpc order (llama.cpp numbers them RPC0, RPC1, ... in
     * registration order). --rpc must precede --device on the command line —
     * arg handlers run in argv order and RPC device names only exist after
     * --rpc registered the servers. */
    if (lplan.order[0] != 0 || lplan.tensor_split[0] <= 0.0) {
        fprintf(stderr, "idletoken-coord: plan violates the layer-0 pin "
                        "(order[0]=%d split[0]=%.4f) — refusing (privacy "
                        "invariant: layer 0 + embedding stay on the "
                        "coordinator)\n",
                lplan.order[0], lplan.tensor_split[0]);
        for (int i = 0; i < n; i++) close(ws[i].fd);
        close(lfd);
        return 1;
    }

    const char *local_dev = coord_local_device_name();

    char rpc_list[1024] = "", dev_list[1024] = "", split_list[1024] = "";
    char override_list[4096] = "";
    snprintf(dev_list, sizeof(dev_list), "%s", local_dev);
    /* Nine significant digits round-trip an IEEE-754 float. Keep the exact
     * wire value for range preparation below; using four decimals for the
     * coordinator share moved a boundary layer to the wrong machine. */
    const float first_wire_share = (float)lplan.tensor_split[0];
    snprintf(split_list, sizeof(split_list), "%.9g", (double)first_wire_share);
    double placement_shares[IDLETOKEN_LLPLAN_MAX_DEVICES] = {0};
    placement_shares[0] = (double)first_wire_share;
    int placement_devices = 1;
    int peer_dev_lo[IDLETOKEN_LLPLAN_MAX_NODES] = {0};
    int peer_dev_hi[IDLETOKEN_LLPLAN_MAX_NODES] = {0};
    int peer_plan_slot[IDLETOKEN_LLPLAN_MAX_NODES] = {0};
    static idletoken_rpc_peer peers[IDLETOKEN_LLPLAN_MAX_NODES];
    int n_peers = 0, next_rpc_dev = 0;
    /* What each worker's rpc-server must run with, carried in RPC_CACHE_PLAN
     * (2026-09-07): the node-local MoE mode (0 = off) and the per-tensor
     * expert-pool slots for its plan slot (0 = no pool). */
    uint8_t worker_moe_mode = 0;
    uint32_t pool_experts_slot[IDLETOKEN_LLPLAN_MAX_NODES] = {0};
    uint32_t auto_weight_count_slot[IDLETOKEN_LLPLAN_MAX_NODES] = {0};
    uint64_t auto_weight_hash_slot[IDLETOKEN_LLPLAN_MAX_NODES] = {0};
    for (int i = 1; i < lplan.n_nodes; i++) {
        const int widx = lplan.order[i] - 1;   /* nodes[k] -> ws[k-1] */
        if (widx < 0 || widx >= n) continue;   /* cannot happen; belt+braces */
        const int rpc_cpu = ws[widx].rpc_cpu_active;
        const int use_cpu = lplan.cluster_moe_hybrid &&
                            lplan.cpu_moe_bytes_per_node[i] > 0;
        if (use_cpu && !rpc_cpu) {
            fprintf(stderr, "idletoken-coord: plan assigned RAM experts to %s, "
                            "but that worker did not advertise rpc-cpu-v1\n",
                    ws[widx].hostname);
            for (int j = 0; j < n; j++) close(ws[j].fd);
            close(lfd);
            return 1;
        }
        const int rpc_gpu_dev = next_rpc_dev++;
        const int rpc_cpu_dev = rpc_cpu ? next_rpc_dev++ : -1;
        const float wire_share = (float)lplan.tensor_split[i];
        if (cluster_text_append(rpc_list, sizeof(rpc_list), "%s%s",
                                rpc_list[0] ? "," : "", ws[widx].bind_addr) != 0 ||
            cluster_text_append(dev_list, sizeof(dev_list), ",RPC%d", rpc_gpu_dev) != 0 ||
            cluster_text_append(split_list, sizeof(split_list), ",%.9g",
                                (double)wire_share) != 0) {
            fprintf(stderr, "idletoken-coord: cluster device list is too long\n");
            for (int j = 0; j < n; j++) close(ws[j].fd);
            close(lfd);
            return 1;
        }
        peer_dev_lo[n_peers] = placement_devices;
        placement_shares[placement_devices++] = (double)wire_share;
        if (use_cpu) {
            if (placement_devices >= IDLETOKEN_LLPLAN_MAX_DEVICES ||
                cluster_text_append(dev_list, sizeof(dev_list), ",RPC%d", rpc_cpu_dev) != 0 ||
                cluster_text_append(split_list, sizeof(split_list), ",0") != 0) {
                fprintf(stderr, "idletoken-coord: cluster MoE device list is too long\n");
                for (int j = 0; j < n; j++) close(ws[j].fd);
                close(lfd);
                return 1;
            }
            placement_shares[placement_devices++] = 0.0;
        }
        /* Registering one endpoint registers ALL devices it exposes. Even a
         * GPU-only plan must skip the hidden CPU device when numbering the
         * next endpoint: with two new workers their GPUs are RPC0 and RPC2,
         * not RPC0 and RPC1. */
        snprintf(peers[n_peers].endpoint, sizeof(peers[n_peers].endpoint), "%s",
                 ws[widx].bind_addr);
        snprintf(peers[n_peers].hostname, sizeof(peers[n_peers].hostname), "%s",
                 ws[widx].hostname);
        peers[n_peers].fd = ws[widx].fd;
        peer_dev_hi[n_peers] = placement_devices;
        peer_plan_slot[n_peers] = i;
        n_peers++;
    }

    int override_entries = 0;
    if (lplan.cluster_moe_hybrid) {
        if (!lplan.output_head_local ||
            cluster_append_output_head_override(
                override_list, sizeof(override_list), &override_entries,
                local_dev) != 0) {
            fprintf(stderr, "idletoken-coord: local output-head override is unavailable\n");
            for (int j = 0; j < n; j++) close(ws[j].fd);
            close(lfd);
            return 1;
        }
        if (cluster_append_moe_override(
                override_list, sizeof(override_list), &override_entries,
                lplan.layer_lo[0], lplan.cpu_moe_layer_hi[0], "CPU") != 0) {
            fprintf(stderr, "idletoken-coord: local MoE override list is too long\n");
            for (int j = 0; j < n; j++) close(ws[j].fd);
            close(lfd);
            return 1;
        }
        for (int i = 0; i < n_peers; ++i) {
            const int slot = peer_plan_slot[i];
            if (lplan.cpu_moe_bytes_per_node[slot] == 0) continue;
            char target[128];
            const int tn = snprintf(target, sizeof(target), "RPC1[%s]", peers[i].endpoint);
            if (tn < 0 || (size_t)tn >= sizeof(target) ||
                cluster_append_moe_override(
                    override_list, sizeof(override_list), &override_entries,
                    lplan.layer_lo[slot], lplan.cpu_moe_layer_hi[slot], target) != 0) {
                fprintf(stderr, "idletoken-coord: remote MoE override list is too long\n");
                for (int j = 0; j < n; j++) close(ws[j].fd);
                close(lfd);
                return 1;
            }
        }
        /* Mode 2 = the worker's rpc-server runs its own scheduler over its GPU
         * and CPU devices (patch 0006 expert pool on the worker, one graph per
         * token instead of three range-copy round trips per RAM-expert layer).
         * The default since 2026-09-07 (6.76 tok/s against mode 1's 1.96 on
         * the DSv4-Flash pair, results/moe-node-local-rpc-20260905.md §9.1);
         * IDLETOKEN_MOE_SERVER_SCHED=0 falls back to mode 1. The same mode
         * goes to every worker in RPC_CACHE_PLAN (worker_moe_mode). */
        const char *server_sched = getenv("IDLETOKEN_MOE_SERVER_SCHED");
        worker_moe_mode = server_sched && server_sched[0] == '0' ? 1 : 2;
        setenv("GGML_RPC_NODE_LOCAL_MOE", worker_moe_mode == 2 ? "2" : "1", 1);
        /* Keep the measured post-load adaptive path for a strict cluster plan;
         * a relaxed plan sends zero and uses the explicit no-cache path. */
        unsetenv("GGML_MOE_POOL_BYTES");
        coord_moe_layer_issue_env();
        for (int s = 0; s < lplan.n_nodes; s++) {
            const uint32_t spilled = lplan.cpu_moe_layer_hi[s] > lplan.layer_lo[s]
                ? lplan.cpu_moe_layer_hi[s] - lplan.layer_lo[s] : 0;
            uint64_t slot_bytes = 0, fixed_bytes = 0;
            if (spilled > 0 &&
                idletoken_llama_moe_cache_budget(msize, lplan.layer_lo[s],
                    lplan.cpu_moe_layer_hi[s], &slot_bytes, &fixed_bytes) != 0) {
                fprintf(stderr, "idletoken-coord: exact expert-slot accounting failed "
                                "for node %d layers [%u,%u) — refusing an unverified cache plan\n",
                        s, lplan.layer_lo[s], lplan.cpu_moe_layer_hi[s]);
                for (int j = 0; j < n; j++) close(ws[j].fd);
                close(lfd);
                return 1;
            }
            /* The budget is the VRAM left over after admission. Charge the
             * pool's own fixed staging/tails/reserve once before converting
             * the remainder to slots; too little leftover yields zero slots,
             * which is the honest "no pool on this node". */
            const uint64_t room = coord_moe_pool_room(
                lplan.moe_pool_bytes_per_node[s], fixed_bytes);
            const uint64_t cap = slot_bytes > 0 ? room / slot_bytes : 0;
            const uint32_t planned_cap = cap > msize->n_expert
                ? msize->n_expert : (uint32_t)cap;
            uint32_t override_value = 0;
            const int pool_overridden =
                coord_moe_pool_override_value(&override_value);
            const uint32_t n_cap = coord_moe_pool_override(planned_cap);
            const int pool_ready = coord_moe_pool_covers_active(
                n_cap, msize->n_expert_used);
            const int use_adaptive = coord_moe_pool_should_adapt(
                worker_moe_mode == 2 && spilled > 0, pool_overridden,
                n_cap, msize->n_expert_used);
            const uint32_t fixed_cap = pool_overridden ? n_cap
                : (pool_ready ? n_cap : 0);
            fprintf(stderr, "coord: expert pool on node %u: planner estimates %u of %u "
                            "experts per tensor (%u RAM-expert layers, %.2f GiB total cache budget, "
                            "%.2f GiB GPU need, %.2f GiB of experts in RAM)%s%s\n",
                    s, planned_cap, msize->n_expert, spilled,
                    (double)lplan.moe_pool_bytes_per_node[s] / 1073741824.0,
                    (double)lplan.gpu_need_bytes_per_node[s] / 1073741824.0,
                    (double)lplan.cpu_moe_bytes_per_node[s] / 1073741824.0,
                    pool_ready ? "" : " -- below this model's active-expert count",
                    use_adaptive ? "; runtime will size it from post-load free VRAM" : "");
            pool_experts_slot[s] = use_adaptive ? 0 : fixed_cap;
            if (use_adaptive) {
                if (coord_moe_weight_signature(
                        msize, lplan.layer_lo[s], lplan.cpu_moe_layer_hi[s],
                        &auto_weight_count_slot[s], &auto_weight_hash_slot[s]) != 0) {
                    fprintf(stderr, "idletoken-coord: exact expert-weight identity failed "
                                    "for node %d layers [%u,%u)\n",
                            s, lplan.layer_lo[s], lplan.cpu_moe_layer_hi[s]);
                    for (int j = 0; j < n; j++) close(ws[j].fd);
                    close(lfd);
                    return 1;
                }
            }
            if (s == 0) {
                if (use_adaptive) {
                    char count[16], hash[32];
                    snprintf(count, sizeof(count), "%u", auto_weight_count_slot[s]);
                    snprintf(hash, sizeof(hash), "%llu",
                             (unsigned long long)auto_weight_hash_slot[s]);
                    unsetenv("GGML_MOE_POOL_EXPERTS");
                    setenv("GGML_MOE_AUTO_WEIGHT_COUNT", count, 1);
                    setenv("GGML_MOE_AUTO_WEIGHT_HASH", hash, 1);
                } else if (pool_overridden || fixed_cap > 0) {
                    char pool[16];
                    snprintf(pool, sizeof(pool), "%u", fixed_cap);
                    setenv("GGML_MOE_POOL_EXPERTS", pool, 1);
                    unsetenv("GGML_MOE_AUTO_WEIGHT_COUNT");
                    unsetenv("GGML_MOE_AUTO_WEIGHT_HASH");
                } else {
                    unsetenv("GGML_MOE_POOL_EXPERTS");
                    unsetenv("GGML_MOE_AUTO_WEIGHT_COUNT");
                    unsetenv("GGML_MOE_AUTO_WEIGHT_HASH");
                }
            }
        }
    } else {
        unsetenv("GGML_RPC_NODE_LOCAL_MOE");
        unsetenv("GGML_MOE_POOL_EXPERTS");
        unsetenv("GGML_MOE_POOL_BYTES");
        unsetenv("GGML_MOE_AUTO_WEIGHT_COUNT");
        unsetenv("GGML_MOE_AUTO_WEIGHT_HASH");
    }

    char cluster_args[8192] = "";
    if (cluster_text_append(cluster_args, sizeof(cluster_args),
            "--rpc %s --device %s --tensor-split %s --fit off",
            rpc_list, dev_list, split_list) != 0 ||
        (override_entries > 0 &&
         cluster_text_append(cluster_args, sizeof(cluster_args),
            " --override-tensor %s --load-mode none", override_list) != 0)) {
        fprintf(stderr, "idletoken-coord: cluster argument list is too long\n");
        for (int j = 0; j < n; j++) close(ws[j].fd);
        close(lfd);
        return 1;
    }

    /* Bytes each share actually hands a node, against the memory that node's
     * engine can address. Printed because its absence cost a whole re-run:
     * on 2026-08-19 a worker was handed 25.8 GiB onto a 13.2 GiB card and the
     * log said only "share=0.3193", so the crash read as an engine bug
     * (results/t14-engine-bump-phaseb-20260820.md). Now the over-allocation
     * would be visible in the line above the stack trace. */
    const double split_bytes = (double)msize->total_bytes +
        (double)idletoken_llama_kv_bytes(msize, ctx_size);
    fprintf(stderr, "\ncoord: cluster topology (device order = tensor-split "
                    "order; layer 0 on the local device):\n");
    fprintf(stderr, "  node 0 -> %-24s share=%.4f = %.2f GiB into %.2f GiB "
                    "addressable  (coordinator, %s — holds layer 0 + "
                    "token_embd)\n", "local", lplan.tensor_split[0],
            lplan.tensor_split[0] * split_bytes / 1073741824.0,
            (double)idletoken_llama_kv_pool(&nodes[0]) / 1073741824.0,
            local_dev);
    for (int i = 0; i < n_peers; i++) {
        const int ni = lplan.order[i + 1];
        fprintf(stderr, "  node %d -> %-24s share=%.4f = %.2f GiB into %.2f GiB "
                        "addressable  (%s)\n",
                i + 1, peers[i].endpoint, lplan.tensor_split[i + 1],
                lplan.tensor_split[i + 1] * split_bytes / 1073741824.0,
                (ni >= 0 && ni < n_nodes)
                    ? (double)idletoken_llama_kv_pool(&nodes[ni]) / 1073741824.0
                    : 0.0,
                peers[i].hostname);
    }
    fprintf(stderr, "coord: G-PRIV-7 precondition holds: the local device takes "
                    "the first nonzero tensor-split share, and llama.cpp pins "
                    "the input (token_embd) layer to the host CPU. The "
                    "packet-level G-PRIV-7 gate lands in WS-F.\n\n");
    if (lplan.output_head_local)
        fprintf(stderr, "coord: output head pinned to %s; the final worker returns "
                        "the last hidden state and logits are computed locally\n\n",
                local_dev);

    /* Publish the small tensor index before llama-server opens the GGUF. Each
     * worker validates it against its complete local copy, then RPC name
     * lookups read the assigned ranges directly from that copy. Model bytes
     * never travel on the control or inference transports. */
    char weight_repo[512];
    char peer_weight_repos[IDLETOKEN_LLPLAN_MAX_NODES][512] = {{0}};
    if (coord_weight_repo_start(llama_gguf, peers, n_peers,
                                peer_weight_repos, weight_repo,
                                sizeof(weight_repo)) != 0) {
        fprintf(stderr, "idletoken-coord: could not start or reach a layer "
                        "weight repository; refusing full-model RPC fallback\n");
        for (int i = 0; i < n_peers; i++) close(peers[i].fd);
        close(lfd);
        return 3;
    }
    const int placement_ngl = 99;
    /* GGUF block_count includes the appended NextN blocks. llama.cpp uses
     * them in its split denominator even when a diagnostic disables MTP.
     * Patch 0052 pins complete MTP blocks locally for prompt privacy, so remote
     * cache assignments are clamped to the target transformer blocks. */
    const unsigned engine_n_layers = msize->n_layers + msize->mtp_layers;
    unsigned peer_layer_lo[IDLETOKEN_LLPLAN_MAX_NODES] = {0};
    unsigned peer_layer_hi[IDLETOKEN_LLPLAN_MAX_NODES] = {0};
    uint64_t cache_request[IDLETOKEN_LLPLAN_MAX_NODES] = {0};
    for (int i = 0; i < n_peers; i++) {
        if (idletoken_llama_device_layer_range(
                engine_n_layers, placement_ngl,
                placement_shares, placement_devices,
                peer_dev_lo[i], peer_dev_hi[i],
                &peer_layer_lo[i], &peer_layer_hi[i]) != 0) {
            fprintf(stderr, "idletoken-coord: cannot map device placement to "
                            "worker %s's layer range\n", peers[i].hostname);
            for (int j = 0; j < n_peers; j++) close(peers[j].fd);
            close(lfd);
            return 1;
        }
        if (peer_layer_lo[i] > msize->n_layers) peer_layer_lo[i] = msize->n_layers;
        if (peer_layer_hi[i] > msize->n_layers) peer_layer_hi[i] = msize->n_layers;
    }

    /* The coordinator owns the CPU prefix plus the first placement device.
     * Because the device list is coordinator-first, those two intervals must
     * combine into [0, local_layer_hi). Every following GPU owns one adjacent
     * interval. Validate the complete partition before downloading a byte: a
     * hole or overlap here would otherwise become either corrupt local
     * weights or a privacy-breaking remote layer 0. */
    const int cpu_prefix = (int)engine_n_layers + 1 - placement_ngl > 0
                               ? (int)engine_n_layers + 1 - placement_ngl : 0;
    unsigned local_dev_lo = 0, local_dev_hi = 0;
    if (idletoken_llama_device_layer_range(
            engine_n_layers, placement_ngl,
            placement_shares, placement_devices, 0, 1,
            &local_dev_lo, &local_dev_hi) != 0) {
        fprintf(stderr, "idletoken-coord: cannot derive the coordinator's "
                        "local layer prefix\n");
        for (int j = 0; j < n_peers; j++) close(peers[j].fd);
        close(lfd);
        return 1;
    }
    if (local_dev_lo > msize->n_layers) local_dev_lo = msize->n_layers;
    if (local_dev_hi > msize->n_layers) local_dev_hi = msize->n_layers;
    if (lplan.cluster_moe_hybrid &&
        (local_dev_lo != lplan.layer_lo[0] ||
         (local_dev_hi < msize->n_layers ? local_dev_hi : msize->n_layers) !=
             lplan.layer_hi[0])) {
        fprintf(stderr, "idletoken-coord: Hybrid tensor split moved the "
                        "coordinator from planned layers [%u,%u) to [%u,%u)\n",
                lplan.layer_lo[0], lplan.layer_hi[0], local_dev_lo, local_dev_hi);
        for (int j = 0; j < n_peers; j++) close(peers[j].fd);
        close(lfd);
        return 1;
    }
    unsigned local_layer_hi = (unsigned)cpu_prefix;
    if (local_dev_lo < msize->n_layers) {
        if (local_dev_lo != (unsigned)cpu_prefix) {
            fprintf(stderr, "idletoken-coord: local device interval [%u,%u) "
                            "does not follow CPU prefix [0,%d)\n",
                    local_dev_lo, local_dev_hi, cpu_prefix);
            for (int j = 0; j < n_peers; j++) close(peers[j].fd);
            close(lfd);
            return 1;
        }
        local_layer_hi = local_dev_hi;
    }
    unsigned next_layer = local_layer_hi;
    for (int i = 0; i < n_peers; i++) {
        const int slot = peer_plan_slot[i];
        if (lplan.cluster_moe_hybrid &&
            (peer_layer_lo[i] != lplan.layer_lo[slot] ||
             (peer_layer_hi[i] < msize->n_layers ? peer_layer_hi[i] : msize->n_layers)
                 != lplan.layer_hi[slot])) {
            fprintf(stderr, "idletoken-coord: Hybrid tensor split moved %s "
                            "from planned layers [%u,%u) to [%u,%u)\n",
                    peers[i].hostname,
                    lplan.layer_lo[slot], lplan.layer_hi[slot],
                    peer_layer_lo[i], peer_layer_hi[i]);
            for (int j = 0; j < n_peers; j++) close(peers[j].fd);
            close(lfd);
            return 1;
        }
        if (peer_layer_lo[i] == peer_layer_hi[i]) continue;
        if (peer_layer_lo[i] != next_layer ||
            peer_layer_hi[i] > msize->n_layers) {
            fprintf(stderr, "idletoken-coord: heterogeneous layer plan is not "
                            "a partition at %s: expected layer %u, got "
                            "[%u,%u)\n", peers[i].hostname, next_layer,
                    peer_layer_lo[i], peer_layer_hi[i]);
            for (int j = 0; j < n_peers; j++) close(peers[j].fd);
            close(lfd);
            return 1;
        }
        next_layer = peer_layer_hi[i];
    }
    if (next_layer != msize->n_layers) {
        fprintf(stderr, "idletoken-coord: heterogeneous layer plan leaves "
                        "[%u,%u) unassigned\n", next_layer, msize->n_layers);
        for (int j = 0; j < n_peers; j++) close(peers[j].fd);
        close(lfd);
        return 1;
    }

    /* Every admitted member already owns the complete, verified GGUF. The
     * coordinator opens that file directly and llama.cpp reads only the
     * tensors placed on this machine. Materialising a second sparse GGUF here
     * duplicated tens of GiB and made free disk space an accidental cluster
     * prerequisite. */
    const char *local_gguf = llama_gguf;
    fprintf(stderr, "coord: coordinator reads layers [0,%u) + shared tensors "
                    "directly from its verified GGUF: %s\n",
            local_layer_hi, local_gguf);

    for (int i = 0; i < n_peers; i++) {
        cache_request[i] = ((uint64_t)time(NULL) << 24) ^
                           ((uint64_t)(i + 1) << 8) ^ UINT64_C(0x52);
        const int slot = peer_plan_slot[i];
        const uint32_t peer_pool = pool_experts_slot[slot];
        const uint32_t peer_auto_count = auto_weight_count_slot[slot];
        const uint64_t peer_auto_hash = auto_weight_hash_slot[slot];
        char peer_pool_desc[112];
        if (peer_pool > 0) {
            snprintf(peer_pool_desc, sizeof(peer_pool_desc), "%u slots/tensor",
                     (unsigned)peer_pool);
        } else if (peer_auto_count > 0) {
            snprintf(peer_pool_desc, sizeof(peer_pool_desc),
                     "post-load adaptive (%u verified expert weights)",
                     (unsigned)peer_auto_count);
        } else {
            snprintf(peer_pool_desc, sizeof(peer_pool_desc), "disabled");
        }
        fprintf(stderr, "coord: assigning %s only layers [%u,%u) from %s"
                        " (node-local MoE mode %u, expert pool %s)\n",
                peers[i].hostname, peer_layer_lo[i], peer_layer_hi[i],
                peer_weight_repos[i], (unsigned)worker_moe_mode,
                peer_pool_desc);
        if (coord_send_rpc_cache_plan(&peers[i], cache_request[i],
                                      peer_layer_lo[i], peer_layer_hi[i],
                                      peer_weight_repos[i], worker_moe_mode, peer_pool,
                                      peer_auto_count, peer_auto_hash) != 0) {
            fprintf(stderr, "idletoken-coord: send RPC_CACHE_PLAN to %s failed\n",
                    peers[i].hostname);
            for (int j = 0; j < n_peers; j++) close(peers[j].fd);
            close(lfd);
            return 1;
        }
    }
    for (int i = 0; i < n_peers; i++) {
        if (coord_wait_rpc_cache_ready(&peers[i], cache_request[i],
                                       peer_layer_lo[i], peer_layer_hi[i]) != 0) {
            for (int j = 0; j < n_peers; j++) close(peers[j].fd);
            close(lfd);
            return 3;
        }
    }
    for (int i = 0; i < n_peers; i++) {
        const int worker_index = lplan.order[peer_plan_slot[i]] - 1;
        if (worker_index < 0 || worker_index >= n ||
            coord_wait_rpc_ready(&ws[worker_index], peers[i].endpoint) != 0) {
            for (int j = 0; j < n_peers; j++) close(peers[j].fd);
            close(lfd);
            return 3;
        }
    }
    fprintf(stderr, "coord: all workers validated their local GGUF ranges and "
                    "started rpc-server once; starting llama-server with "
                    "name-only RPC model loading\n");

    /* The idletoken-server child (RPC client side of the TLS transport) reads the
     * PSK from its environment, inherited across fork — and, on Windows, across
     * CreateProcess, which passes lpEnvironment=NULL and so hands the child a
     * copy of ours.
     *
     * This was `#ifndef _WIN32` until 2026-08-15, i.e. a Windows coordinator
     * spawned idletoken-server with NO PSK. The engine then did the right thing —
     * "refusing plaintext RPC connect", per privacy invariant #10 — and exited 1
     * five times while the coordinator dutifully restarted it. Every layer
     * behaved correctly; the cluster simply could never form on Windows.
     * setenv() is MinGW-shimmed in src/platform/win/win_compat.c. */
    setenv("GGML_RPC_PSK", psk_hex, 1);
    /* A remote model-weight lookup miss must stop the engine. Otherwise
     * llama.cpp falls back to SET_TENSOR and recreates full-weight transfer
     * over the LAN. Dynamic graph inputs are still allowed to use SET_TENSOR. */
    setenv("GGML_RPC_REQUIRE_MODEL_CACHE", "1", 1);

    /* Slots across a cluster = the MINIMUM over nodes, never the sum: under
     * tensor-split every node holds its own layers' KV for the SAME sequence,
     * so the tightest GPU decides how many sequences the cluster can carry
     * (scheduler-design §4.5b). Each GPU is charged its tensor share of both
     * the weights and the KV. */
    int cluster_slots = IDLETOKEN_LLAMA_SLOT_CAP;
    for (int i = 0; i < lplan.n_nodes; i++) {
        const int ni = lplan.order[i];
        if (ni < 0 || ni >= n_nodes) continue;
        const int s = idletoken_llama_seq_slots(
            &nodes[ni], msize, ctx_size,
            lplan.tensor_split[i], IDLETOKEN_LLAMA_SLOT_CAP);
        if (s < cluster_slots) cluster_slots = s;
    }
    g_llama_slots = llama_decide_slots(cluster_slots, &nodes[0],
                                       msize, ctx_size,
                                       "tightest GPU in the cluster");
    g_llama_gpu_only = lplan.mode == IDLETOKEN_MODE_GPU_ONLY;
    if (lplan.cluster_moe_hybrid) {
        fprintf(stderr, "coord: MoE Hybrid active: %.2f GiB of expert tensors "
                        "are node-local in RAM; inference sends no expert "
                        "payloads over the LAN\n",
                (double)lplan.cpu_moe_bytes / 1073741824.0);
    }

    close(lfd);   /* the worker control fds in ws[].fd stay open on purpose:
                   * they carry the 15 s HEARTBEAT (llama_peers_heartbeat), and
                   * workers shut their rpc-server down on EOF *or* 60 s of
                   * silence — so a coordinator that hangs without closing the
                   * socket no longer leaves remote compute ports open. */
    return run_llamacpp_mode(
        llama_bin, local_gguf, llama_port, api_bind, api_token, ctx_size,
        NULL, cluster_args, 0, peers, n_peers,
        lplan.working_set_fits && cpu_prefix > 0 ? weight_repo : NULL,
        lplan.working_set_fits && cpu_prefix > 0 ? (unsigned)cpu_prefix : 0,
        nodes, n_nodes, msize->mtp_enabled);
}

#include "strata_qwen.inc"

int main(int argc, char **argv) {
    int proxy_helper = idletoken_platform_proxy_helper(argc, argv);
    if (proxy_helper >= 0) return proxy_helper;
    /* A supervisor's log must be tail-able while it runs. Redirected stdio is
     * FULLY buffered (MinGW CRT buffers even stderr), so a live coordinator's
     * log file stayed at 0 bytes and the cluster matrix lane read it as dead
     * (2026-08-15). Log volume here is human-scale; unbuffer both streams. */
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);
#ifdef __linux__
    /* Opt-in (set by the client supervisor): die with the launching client so
     * even a SIGKILLed client never orphans the coordinator. Not default —
     * scripted deploys launch us under nohup and outlive their shell. */
    if (getenv("IDLETOKEN_DIE_WITH_PARENT")) {
        prctl(PR_SET_PDEATHSIG, SIGKILL);
        if (getppid() == 1) _exit(0);
    }
#elif defined(_WIN32)
    if (idletoken_win_require_utf8_paths() != 0) return 2;
    /* Windows side of parent-death: watch the client's process handle. */
    idletoken_die_with_parent();
#endif
    const char *bind       = "0.0.0.0:14100";
    const char *api_bind   = "127.0.0.1:8000";
    /* Optional API access token (client setting apiToken). Empty/NULL keeps the
     * loopback API tokenless; api_origin_ok() still rejects browser requests.
     * Env fallback lets the Tauri sidecar avoid putting a secret in argv. */
    const char *api_token  = getenv("IDLETOKEN_API_TOKEN");
    const char *model_id   = NULL;   /* --model-id; default = registry default */
    const char *model_path = NULL;   /* --model-path; default = model's own gguf */
    const char *gguf_dir   = NULL;   /* --gguf-dir; where WE find our tokenizer copy */
    const char *quant      = NULL;   /* --quant; default = model's default variant */
    int num_workers        = 1;
    int num_workers_set    = 0;      /* explicit --num-workers: in llamacpp mode
                                      * this switches on the WS-C cluster path
                                      * (N remote rpc workers + local device) */
    int force_cluster      = 0;      /* explicit user choice; capacity remains
                                      * the default only when this is false */
    int n_predict          = 1;
    int max_decode         = 4096;   /* per-request generation ceiling */
    int http_serve         = 0;
    int tokenizer_only     = 0;
    uint32_t ctx_size      = 0;   /* 0 = defaulted per mode below */
    /* Pairing / discovery: when a code (or account) is given, advertise this
     * coordinator over the LAN so workers self-assemble by code — no manual
     * --coordinator on the worker side. */
    const char *pair_code  = NULL;   /* --pair-code CODE (code mode) */
    int         create     = 0;      /* --create: mint a fresh code */
    const char *pair_acct  = NULL;   /* --pair-account CLUSTER (account mode) */
    const char *acct_token = NULL;   /* --account-token JWT */
    const char *rendezvous = NULL;   /* --rendezvous HOST:PORT */
    int         disc_port  = IDLETOKEN_DISCOVERY_PORT;
    /* llamacpp single-machine mode (v2 rebuild WS-B1+B3): BOTH bin and gguf
     * given → drive a local idletoken-server instead of a worker cluster. Env
     * fallbacks follow the api_token pattern (the Tauri sidecar avoids arg
     * quoting). */
    const char *llama_bin  = getenv("IDLETOKEN_LLAMA_SERVER_BIN");
    const char *llama_gguf = getenv("IDLETOKEN_LLAMA_GGUF");
    {   /* Same env fallback as the two above, for the same reason (the Tauri
         * sidecar passes paths without shell quoting). --mmproj-path wins. */
        const char *mp = getenv("IDLETOKEN_MMPROJ");
        if (mp && mp[0]) snprintf(g_mmproj_path, sizeof(g_mmproj_path), "%s", mp);
    }
    int         llama_port = 18099;
    if (getenv("IDLETOKEN_SHARED") && atoi(getenv("IDLETOKEN_SHARED")) != 0)
        g_shared_mode = 1;
    /* Overflow routing (docs/api-surface.md §5). Env fallbacks for the same
     * reason as api_token: the Tauri sidecar passes secrets without going
     * through shell argument quoting. Off unless a URL and a key are both
     * present — there is no "enabled" flag to get out of step with them. */
    const char *ovf_url = getenv("IDLETOKEN_OVERFLOW_URL");
    const char *ovf_key = getenv("IDLETOKEN_OVERFLOW_KEY");
    long        ovf_wait_s = 0;
    long        ovf_daily_cap = 0;   /* module default: no coordinator-side cap */
    /* Credentials and the switch are separate, the way `--shared` already is
     * (2026-09-16). The client hands over the account's overflow key whenever
     * it has one and says here whether borrowing starts on, so turning it off
     * later is a flag flip rather than a model reload. Defaults to on so a
     * hand-built command line that passes a URL and key behaves as it always
     * did. */
    int         ovf_start_enabled = 1;
    /* Per-machine usage caps (the client's "this machine's usage" sliders,
     * wire-to-B2): cap what the probe reports before planning, same contract
     * as the worker's --max-vram-mb/--max-ram-mb. 0 = uncapped. */
    long        max_vram_mb = 0;
    long        max_ram_mb  = 0;
    {
        const char *lp = getenv("IDLETOKEN_LLAMA_PORT");
        if (lp && atoi(lp) > 0) llama_port = atoi(lp);
    }

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if      (!strcmp(a, "--bind")        && i + 1 < argc) bind        = argv[++i];
        else if (!strcmp(a, "--api-bind")    && i + 1 < argc) api_bind    = argv[++i];
        else if (!strcmp(a, "--api-token")   && i + 1 < argc) api_token   = argv[++i];
        else if (!strcmp(a, "--num-workers") && i + 1 < argc) { num_workers = atoi(argv[++i]); num_workers_set = 1; }
        else if (!strcmp(a, "--force-cluster"))                force_cluster = 1;
        else if (!strcmp(a, "--ctx-size")    && i + 1 < argc) ctx_size    = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(a, "--model-id")    && i + 1 < argc) model_id    = argv[++i];
        else if (!strcmp(a, "--model-path")  && i + 1 < argc) model_path  = argv[++i];
        else if (!strcmp(a, "--gguf-dir")    && i + 1 < argc) gguf_dir    = argv[++i];
        else if (!strcmp(a, "--mtp-draft-path") && i + 1 < argc)
            snprintf(g_mtp_draft_path, sizeof(g_mtp_draft_path), "%s", argv[++i]);
        else if (!strcmp(a, "--mmproj-path") && i + 1 < argc)
            snprintf(g_mmproj_path, sizeof(g_mmproj_path), "%s", argv[++i]);
        else if (!strcmp(a, "--quant")       && i + 1 < argc) quant       = argv[++i];
        else if (!strcmp(a, "--n-predict")   && i + 1 < argc) n_predict   = atoi(argv[++i]);
        else if (!strcmp(a, "--max-decode")  && i + 1 < argc) max_decode  = atoi(argv[++i]);
        else if (!strcmp(a, "--seq-slots")   && i + 1 < argc) {
            const char *v = argv[++i];
            if (!strcmp(v, "auto")) { g_n_slots = 0; }
            else {
                int nv = atoi(v);
                if (nv < 1 || nv > IDLETOKEN_MAX_SEQ_SLOTS) {
                    fprintf(stderr, "idletoken-coord: --seq-slots must be 'auto' or 1..%d\n",
                            IDLETOKEN_MAX_SEQ_SLOTS);
                    return 2;
                }
                g_n_slots = nv;
            }
        }
        else if (!strcmp(a, "--concurrent-decode") && i + 1 < argc) {
            const char *cv = argv[++i];
            if (!strcmp(cv, "auto")) { g_concurrent_decode = -1; continue; }
            int nv = atoi(cv);
            if (nv < 0 || nv > IDLETOKEN_MAX_SEQ_SLOTS) {
                fprintf(stderr, "idletoken-coord: --concurrent-decode must be 0..%d\n",
                        IDLETOKEN_MAX_SEQ_SLOTS);
                return 2;
            }
            g_concurrent_decode = nv;
        }
        else if (!strcmp(a, "--http"))                        http_serve  = 1;
        else if (!strcmp(a, "--selftest"))                    return coord_selftest();
        else if (!strcmp(a, "--tokenizer-only"))              tokenizer_only = 1;
        else if (!strcmp(a, "--pair-code")   && i + 1 < argc) pair_code   = argv[++i];
        else if (!strcmp(a, "--create"))                      create      = 1;
        else if (!strcmp(a, "--pair-account")&& i + 1 < argc) pair_acct   = argv[++i];
        else if (!strcmp(a, "--account-token")&& i + 1 < argc) acct_token = argv[++i];
        else if (!strcmp(a, "--rendezvous")  && i + 1 < argc) rendezvous  = argv[++i];
        else if (!strcmp(a, "--discovery-port") && i + 1 < argc) disc_port = atoi(argv[++i]);
        /* Flags renamed 2026-08-15 (--engine-bin/--model/--engine-port). The
         * old spellings stay as accepted aliases: they are written into
         * scripts and into installed clients that we do not control, and
         * breaking them would buy nothing — the point of the rename is what a
         * USER reads in --help, not what an old script types. */
        else if (!strcmp(a, "--strata-qwen") && i + 1 < argc)  g_strata.qwen_model = argv[++i];
        else if (!strcmp(a, "--strata-bin") && i + 1 < argc)   g_strata.bin = argv[++i];
        else if (!strcmp(a, "--strata-required"))              g_strata.required = 1;
        else if (!strcmp(a, "--strata-nvfp4"))                 g_strata.nvfp4 = 1;
        else if (!strcmp(a, "--shared"))                       g_shared_mode = 1;
        else if (!strcmp(a, "--api-unix")      && i + 1 < argc) {
            snprintf(g_api_unix, sizeof(g_api_unix), "%s", argv[++i]);
        }
        else if ((!strcmp(a, "--engine-bin")  || !strcmp(a, "--llama-server-bin")) && i + 1 < argc) llama_bin  = argv[++i];
        else if ((!strcmp(a, "--model")       || !strcmp(a, "--llama-gguf"))       && i + 1 < argc) llama_gguf = argv[++i];
        else if ((!strcmp(a, "--engine-port") || !strcmp(a, "--llama-port"))       && i + 1 < argc) llama_port = atoi(argv[++i]);
        else if (!strcmp(a, "--overflow-url")      && i + 1 < argc) ovf_url = argv[++i];
        else if (!strcmp(a, "--overflow-key")      && i + 1 < argc) ovf_key = argv[++i];
        else if (!strcmp(a, "--overflow-wait-s")   && i + 1 < argc) ovf_wait_s = atol(argv[++i]);
        else if (!strcmp(a, "--overflow-daily-cap")&& i + 1 < argc) ovf_daily_cap = atol(argv[++i]);
        else if (!strcmp(a, "--overflow-off"))                      ovf_start_enabled = 0;
        else if (!strcmp(a, "--max-vram-mb")      && i + 1 < argc) max_vram_mb = atol(argv[++i]);
        else if (!strcmp(a, "--max-ram-mb")       && i + 1 < argc) max_ram_mb  = atol(argv[++i]);
        else if (!strcmp(a, "-h") || !strcmp(a, "--help")) { usage(stdout); return 0; }
        else { fprintf(stderr, "idletoken-coord: unknown argument: %s\n\n", a); usage(stderr); return 2; }
    }

    if (g_strata.qwen_model) {
        const int local_only = strata_local_only();
        if (local_only && (g_shared_mode || g_api_unix[0] ||
            (ovf_url && *ovf_url) || (ovf_key && *ovf_key) ||
            strncmp(api_bind, "127.0.0.1:", 10) || !api_bind[10] ||
            strspn(api_bind + 10, "0123456789") != strlen(api_bind + 10) ||
            !strtoul(api_bind + 10, NULL, 10) || strtoul(api_bind + 10, NULL, 10) > 65535)) {
            fprintf(stderr, "coord: Flash-Next requires local loopback only (127.0.0.1:PORT), no sharing or overflow\n");
            return 2;
        }
        const char *override = getenv("IDLETOKEN_LLAMA_ARGS");
        if (!llama_bin || !*llama_bin || !llama_gguf || !*llama_gguf ||
            g_strata.bin || g_strata.required || g_strata.nvfp4 ||
            model_id || tokenizer_only || (!local_only && (!g_shared_mode || !g_api_unix[0])) ||
            ctx_size != 8192 || g_mmproj_path[0] || g_mtp_draft_path[0] ||
            (num_workers_set && num_workers > 0) || force_cluster || pair_code || create || pair_acct ||
            (override && *override) || max_vram_mb < 0 || max_ram_mb < 0 ||
            (getenv("IDLETOKEN_FORCE_BACKEND") && !strcmp(getenv("IDLETOKEN_FORCE_BACKEND"), "ds4"))) {
            fprintf(stderr, "coord: --strata-qwen needs a standalone %s 8K text service with no overrides\n",
                    local_only ? "loopback" : "shared");
            return 2;
        }
    }
    if ((g_strata.bin && (!g_strata.bin[0] || !llama_bin || !llama_gguf || tokenizer_only)) ||
        (!g_strata.bin && (g_strata.required || g_strata.nvfp4))) {
        fprintf(stderr, "coord: Strata requires --strata-bin, --engine-bin and --model\n");
        return 2;
    }
    if (g_strata.bin) {
#ifdef _WIN32
        int supported = !(num_workers_set && num_workers > 0) && !g_mmproj_path[0] &&
                        !g_mtp_draft_path[0] && !model_id;
#else
        int supported = 0;
#endif
        if (!supported) {
            fprintf(stderr, "coord: Strata requires Windows and a standalone auto-detected text model\n");
            if (g_strata.required) return 2;
            g_strata.bin = NULL;
        }
    }

    /* The user-facing HTTP API serves this machine only (2026-08-15). "Every
     * device on the WiFi can spend your GPUs" is not a trade-off a home user
     * can be asked to reason about, so it is not a setting: a non-loopback
     * --api-bind host is rewritten to 127.0.0.1, loudly — remote consumption
     * goes through the platform relay (envelope-encrypted), never a LAN port.
     * Exempt: --tokenizer-only (the platform's own metering instance, deployed
     * by an operator, not a home user) and IDLETOKEN_API_ALLOW_LAN=1 (tests). */
    if (!tokenizer_only && strncmp(api_bind, "127.", 4) != 0 &&
        strncmp(api_bind, "localhost", 9) != 0) {
        const char *lan_ok = getenv("IDLETOKEN_API_ALLOW_LAN");
        if (lan_ok && !strcmp(lan_ok, "1")) {
            fprintf(stderr, "coord: api: IDLETOKEN_API_ALLOW_LAN=1 — serving the "
                            "API on %s, reachable beyond this machine\n", api_bind);
        } else {
            static char loop_bind[32];
            const char *colon = strrchr(api_bind, ':');
            snprintf(loop_bind, sizeof loop_bind, "127.0.0.1:%s",
                     colon ? colon + 1 : "8000");
            fprintf(stderr, "coord: api: --api-bind %s overridden to %s — the API "
                            "serves this machine only\n", api_bind, loop_bind);
            api_bind = loop_bind;
        }
    }

    /* Admission: arm the capability channel BEFORE anything can serve a
     * request, and decide out loud what "no marker" is going to mean here.
     *
     * The two files (0600, next to the rest of our state) are the whole
     * interface to the platform agent: it reads the channel key to mint, and
     * first-party clients may read the local-origin marker to attribute their
     * own traffic. Third-party OpenAI/Anthropic clients cannot be required to
     * know about that private header: Claude Code, Codex, Nimbalyst and plain
     * curl are core API consumers, not modified IdleToken clients.
     * Publishing them is not fatal on its own — a machine with no writable
     * state directory still runs, it just cannot PROVE anything about origin —
     * so this warns and continues rather than refusing to start. What would be
     * dishonest is being quiet about it, because the symptom of a missing
     * channel key on a sharing machine is "the platform stopped sending me
     * work", which points nowhere near here.
     *
     * The policy:
     *   default             -> CAPABILITY, including with --shared. The public
     *                          API is loopback-only and ordinary compatible API
     *                          clients send no IdleToken-private header. Their
     *                          second simultaneous request must remain eligible
     *                          for overflow (product contract #11). Platform
     *                          jobs from the official agent carry a single-use
     *                          capability and the legacy platform marker; either
     *                          makes them non-forwardable, and the in-flight
     *                          interlock is a second independent stop.
     *   env override        -> whatever was asked for, printed every time.
     *                          `legacy` is the pre-2026-08-30 behaviour and
     *                          exists so the gate can demonstrate the attack on
     *                          the same binary that stops it. `strict` is an
     *                          operator opt-in which refuses every unmarked
     *                          request on a provider machine; that also disables
     *                          overflow for ordinary third-party API clients and
     *                          is therefore not the product default. */
    if (!strata_local_only()) {
        char adm_chan[400] = "", adm_local[400] = "", aerr[320] = "";
        const char *pol_env = getenv("IDLETOKEN_OVERFLOW_ORIGIN_POLICY");
        idletoken_ovf_policy pol = IDLETOKEN_OVF_ORIGIN_CAPABILITY;
        if (idletoken_admission_default_paths(adm_chan, sizeof adm_chan,
                                              adm_local, sizeof adm_local) != 0) {
            adm_chan[0] = adm_local[0] = '\0';
            fprintf(stderr, "coord: admission: no home directory — the capability "
                            "channel exists only in memory, so the platform agent "
                            "beside this coordinator cannot mint and its jobs will "
                            "arrive unattributed\n");
        }
        if (idletoken_admission_init(adm_chan, adm_local, aerr, sizeof aerr) != 0)
            fprintf(stderr, "coord: admission: could not publish the capability "
                            "channel — %s. The official platform agent will fall "
                            "back to X-IdleToken-Origin: platform; those jobs are "
                            "still served and never forwarded.\n",
                            aerr[0] ? aerr : "unknown error");
        else if (adm_chan[0]) {
            /* Remembered so the request path can repair this file: any later
             * coordinator start overwrites it and exits with its own key, and
             * the agent beside us would then mint under a dead one forever. */
            snprintf(g_adm_channel_path, sizeof g_adm_channel_path, "%s", adm_chan);
            fprintf(stderr, "coord: admission: capability channel published to %s "
                            "(0600); local-origin marker at %s\n", adm_chan, adm_local);
        }

        if (pol_env && pol_env[0]) {
            if      (!strcmp(pol_env, "legacy"))     pol = IDLETOKEN_OVF_ORIGIN_LEGACY;
            else if (!strcmp(pol_env, "capability")) pol = IDLETOKEN_OVF_ORIGIN_CAPABILITY;
            else if (!strcmp(pol_env, "strict"))     pol = IDLETOKEN_OVF_ORIGIN_STRICT;
            else {
                fprintf(stderr, "idletoken-coord: refuse: "
                        "IDLETOKEN_OVERFLOW_ORIGIN_POLICY='%s' is not one of "
                        "legacy|capability|strict\n", pol_env);
                return 2;
            }
            /* Loud on every start, not just the dangerous value: an override
             * nobody can see in the log is an override nobody remembers
             * setting (threat register OPS-03). */
            fprintf(stderr, "coord: overflow: origin policy OVERRIDDEN to '%s' by "
                            "IDLETOKEN_OVERFLOW_ORIGIN_POLICY%s\n",
                    idletoken_overflow_policy_name(pol),
                    pol == IDLETOKEN_OVF_ORIGIN_LEGACY
                        ? " — this is the pre-hardening behaviour: it also ignores "
                          "the hop budget and the proven in-flight interlock "
                          "(threat register PROV-28). For attack reproduction only."
                        : pol == IDLETOKEN_OVF_ORIGIN_STRICT
                        ? " — unmarked loopback API clients cannot borrow under "
                          "this policy; Claude Code, Codex, Nimbalyst and plain "
                          "curl will receive 429 while the local slot is busy."
                        : "");
        } else {
            fprintf(stderr, "coord: overflow: origin policy '%s' (loopback API "
                            "clients may borrow; admitted or marked platform work "
                            "is never forwarded%s)\n",
                    idletoken_overflow_policy_name(pol),
                    g_shared_mode ? "; this machine also serves platform work" : "");
        }
        idletoken_overflow_set_policy(pol);
        if (g_shared_mode) g_is_provider = 1;
        /* Resolve the prompt-excerpt decision now, so a --shared machine says
         * at STARTUP that it is ignoring IDLETOKEN_LOG_PROMPTS rather than
         * leaving its operator to notice the lines are missing. */
        (void)prompt_excerpt_log_on();
    }

    /* Overflow: switch it on here, before anything can serve a request, and
     * FAIL THE START if it cannot be switched on safely (api-surface §5.3).
     *
     * The dangerous configuration is a coordinator that can spend credits by
     * itself while api_token_ok() waves every caller through — then anyone on
     * the network can drain the balance and the owner learns it from the
     * ledger. A warning would not help: warnings are read after the fact, and
     * this one would be read after the money was gone. So it is exit 2, with a
     * message that says what to do about it.
     *
     * Ordinary users cannot reach this: the client generates a local token on
     * first launch, and the same switch that turns overflow on passes it. The
     * refusal is for a hand-built command line and for a client that regressed.
     *
     * Placed after the --api-bind rewrite so the two decisions are read in the
     * order they take effect. */
    if ((ovf_url && ovf_url[0]) || (ovf_key && ovf_key[0])) {
        idletoken_overflow_cfg ocfg = {
            ovf_url, ovf_key,
            (long long)ovf_wait_s * 1000,
            (long long)ovf_daily_cap,
            api_token && api_token[0] ? 1 : 0,
            ovf_start_enabled,
        };
        char oerr[320];
        if (idletoken_overflow_configure(&ocfg, oerr, sizeof oerr) != 0) {
            /* "refuse:" is the same marker the scheduler's refusals carry, so a
             * supervisor can tell "this machine may not run like this" from
             * "something broke". */
            fprintf(stderr, "idletoken-coord: refuse: overflow cannot be enabled — %s\n", oerr);
            return 2;
        }
    }

    /* Resolve the model before anything touches the network: unknown ids and
     * not-yet-runnable backends must fail loudly at startup, not mid-join. */
    g_model = model_id ? idletoken_model_get(model_id) : idletoken_model_default();
    if (!g_model) {
        fprintf(stderr, "idletoken-coord: unknown model id '%s'\n", model_id);
        return 2;
    }

    /* The platform metering service is llama.cpp too. Resolve its vocabulary
     * GGUF before the normal inference-mode decision so --tokenizer-only never
     * enters hardware planning and never reaches the frozen ds4 path below.
     * Accept --model-path for existing service units; --model is the current
     * spelling and wins when both are present. */
    if (tokenizer_only) {
        const char *vocab_gguf =
            (llama_gguf && llama_gguf[0]) ? llama_gguf : model_path;
        if (!vocab_gguf || !vocab_gguf[0]) {
            const idletoken_model_variant *tv =
                idletoken_model_variant_get(g_model, quant);
            vocab_gguf = tv && tv->gguf[0] ? tv->gguf : g_model->default_gguf;
        }
        static char resolved_vocab[1024];
        if (gguf_dir && vocab_gguf && vocab_gguf[0] != '/' &&
            !(vocab_gguf[0] && vocab_gguf[1] == ':')) {
            const size_t dl = strlen(gguf_dir);
            snprintf(resolved_vocab, sizeof(resolved_vocab), "%s%s%s",
                     gguf_dir,
                     (dl && (gguf_dir[dl - 1] == '/' ||
                             gguf_dir[dl - 1] == '\\')) ? "" : "/",
                     vocab_gguf);
            vocab_gguf = resolved_vocab;
        }
        return run_llamacpp_tokenizer_mode(llama_bin, vocab_gguf,
                                           llama_port, api_bind, api_token);
    }

    /* --- llamacpp single-machine mode decision (v2 rebuild WS-B1+B3) ------
     * Both engine flags present → serve through a local idletoken-server sidecar,
     * no worker cluster. One flag without the other is a mistake, not a mode.
     * IDLETOKEN_FORCE_BACKEND=ds4 is the explicit escape back to the frozen
     * legacy engine — loud on purpose, so a run on the wrong engine can never
     * pass for a normal one. */
    {
        const int have_bin  = llama_bin  && llama_bin[0];
        const int have_gguf = llama_gguf && llama_gguf[0];
        if (have_bin != have_gguf) {
            fprintf(stderr, "idletoken-coord: llamacpp mode needs BOTH "
                            "--llama-server-bin and --llama-gguf (got only %s)\n",
                    have_bin ? "the binary" : "the gguf");
            return 2;
        }
        int llamacpp_mode = have_bin && have_gguf;
        if (llamacpp_mode) {
            const char *fb = getenv("IDLETOKEN_FORCE_BACKEND");
            if (fb && !strcmp(fb, "ds4")) {
                fprintf(stderr,
                    "\n"
                    "*************************************************************************\n"
                    "**  FORCED LEGACY ds4 BACKEND  (IDLETOKEN_FORCE_BACKEND=ds4)           **\n"
                    "**                                                                     **\n"
                    "**  --llama-server-bin / --llama-gguf are set but IGNORED this run:    **\n"
                    "**  inference goes through the frozen vendor/ds4 engine path.          **\n"
                    "**  Unset IDLETOKEN_FORCE_BACKEND to use the llama.cpp engine.         **\n"
                    "*************************************************************************\n\n");
                llamacpp_mode = 0;
            }
        }
        if (llamacpp_mode) {
            if (max_decode < 0) {
                fprintf(stderr, "idletoken-coord: --max-decode must be >= 0 (0 = context-bound)\n");
                return 2;
            }
            if (llama_port < 1 || llama_port > 65535) {
                fprintf(stderr, "idletoken-coord: --llama-port must be 1..65535\n");
                return 2;
            }
            if (g_strata.qwen_model)
                return run_strata_qwen(llama_gguf, quant, llama_port, api_bind,
                                       api_token, max_decode, max_vram_mb, max_ram_mb);
            /* The REQUESTED window must be one of the three product tiers, and
             * this has to happen BEFORE the model-ceiling clamp below.
             *
             * Order matters and the reverse order is a silent bug: the clamp
             * turns anything above the model's ceiling into the ceiling, so
             * `--ctx-size 500000` on a 262144-token model became a perfectly
             * ordinary 256K start — the caller asked for a window nobody
             * measured and got a different one without being told. Found on a
             * real node 2026-09-02, which is how this was noticed.
             *
             * The clamp itself stays and is still correct: a model whose
             * ceiling sits between tiers (qwen3-8b at 163840) launches at its
             * ceiling, and idletoken_llama_ctx_tier_of() maps that back to the
             * slot holding its measurement. What is refused here is only an
             * off-tier value the CALLER chose. */
            /* Qwen is handled above. Verify the only remaining 8K profile
             * against the actual GGUF below. */
            const int muse_8k = ctx_size == IDLETOKEN_MUSE_CTX && !model_id &&
                !(num_workers_set && num_workers > 0) && !force_cluster && !g_mmproj_path[0] &&
                !g_mtp_draft_path[0] && !tokenizer_only;
            if (ctx_size && !muse_8k && !idletoken_llama_is_ctx_tier(ctx_size)) {
                fprintf(stderr,
                        "idletoken-coord: --ctx-size %u is not a product context "
                        "window. Exactly one of %u, %u or %u is served; those are "
                        "the windows whose memory cost is measured, and rounding "
                        "to a neighbour would price a configuration nobody ran.\n",
                        ctx_size, IDLETOKEN_CTX_TIER_128K,
                        IDLETOKEN_CTX_TIER_256K, IDLETOKEN_CTX_TIER_1M);
                return 2;
            }

            /* --- open model intake (v2 WS-B4) --------------------------------
             * Without an explicit --model-id, the GGUF header is the source of
             * truth: build a runtime spec from it, so /v1/models, stats and
             * every response's "model" field name what is ACTUALLY served —
             * not the registry default. (Before this, pointing --llama-gguf at
             * a Qwen file reported "deepseek-v4-flash" while serving Qwen.)
             * `static`: g_model keeps pointing into it for the process life. */
            static idletoken_auto_model auto_model;
            if (!model_id) {
                char aerr[256] = "";
                if (idletoken_model_from_gguf(llama_gguf, &auto_model,
                                              aerr, sizeof(aerr)) != 0) {
                    fprintf(stderr, "idletoken-coord: cannot serve %s: %s\n",
                            llama_gguf, aerr);
                    return 2;
                }
                g_model = &auto_model.spec;
                fprintf(stderr,
                        "coord: auto manifest: id=%s arch=%s layers=%u vocab=%u "
                        "ctx_max=%u file=%.2f GiB kv=%.1f KiB/token\n",
                        auto_model.id, auto_model.arch,
                        (unsigned)auto_model.spec.n_layers,
                        auto_model.spec.n_vocab, auto_model.spec.ctx_max,
                        (double)auto_model.file_bytes / 1073741824.0,
                        (double)auto_model.kv_bytes_per_token / 1024.0);
            }

            if (muse_8k) {
#ifdef _WIN32
                if (strcmp(auto_model.arch, "muse-glimmer") ||
                    strcmp(auto_model.id, IDLETOKEN_MUSE_ID) ||
                    auto_model.file_bytes != IDLETOKEN_MUSE_SIZE ||
                    (quant && strcmp(quant, IDLETOKEN_MUSE_QUANT)) ||
                    !coord_file_matches(llama_gguf, IDLETOKEN_MUSE_SHA256)) {
                    fprintf(stderr, "coord: 8192-token desktop profile needs the pinned Muse IQ3_XXS GGUF\n");
                    return 2;
                }
                /* The hash identifies the quant even after a local rename.
                 * Use the curated variant for consistent stats and metering. */
                g_model = idletoken_model_get(IDLETOKEN_MUSE_ID);
                if (!g_model) return 2;
                quant = IDLETOKEN_MUSE_QUANT;
                g_strata.muse_8k = 1;
                setenv("IDLETOKEN_KV_CACHE_TYPE", "f16", 1);
                setenv("IDLETOKEN_KV_CACHE_TYPE_V", "f16", 1);
                setenv("IDLETOKEN_SPEC_TYPE", "none", 1);
                setenv("IDLETOKEN_LLAMA_SLOTS", "1", 1);
#else
                return 2;
#endif
            }
            if (g_strata.bin && !muse_8k) {
                fprintf(stderr, "coord: Glimmer requires the verified Muse 8K profile; %s\n",
                        g_strata.required ? "refusing" : "using llama.cpp");
                if (g_strata.required) return 2;
                g_strata.bin = NULL;
            }

            /* --- scheduler preflight (v2 WS-B2) ------------------------------
             * Measure THIS machine, then ask the planner whether the model +
             * KV + overhead fit. A machine that cannot hold the model gets a
             * sentence naming the numbers, not a crash-looping sidecar. */
            /* Zeroed, not just assigned field-by-field: the struct grew MoE
             * fields on 2026-08-16 and an uninitialised n_expert would feed
             * the working-set estimate garbage. 0/0 reads as "dense", which is
             * the conservative direction. */
            idletoken_llm_model_size msize;
            memset(&msize, 0, sizeof msize);
            char budget_src[512] = "";
            if (idletoken_model_size_resolve(g_model, quant, llama_gguf,
                                             &msize, budget_src,
                                             sizeof budget_src) != 0) {
                fprintf(stderr, "idletoken-coord: cannot size %s: %s\n",
                        g_model->id, budget_src[0] ? budget_src : "invalid model metadata");
                return 1;
            }
            if (idletoken_model_size_validate_mtp_draft(g_model, quant, llama_gguf,
                    g_mtp_draft_path, &msize, budget_src, sizeof budget_src) != 0) {
                fprintf(stderr, "idletoken-coord: refuse: %s\n", budget_src);
                return 2;
            }
            if (msize.mtp_external_weight_bytes)
                fprintf(stderr, "coord: verified standalone MTP: %.2f MiB local weights (%s)\n",
                    (double)msize.mtp_external_weight_bytes / 1048576.0, g_mtp_draft_path);
            /* One line, always printed, naming the number every later decision
             * (slot count, SINGLE vs cluster, tensor split, ctx grant) is built
             * on. Without it a log months later cannot answer "what was it
             * budgeting against?" — which is exactly the question the 08-19
             * run had to reverse-engineer from a byte count. */
            fprintf(stderr, "coord: budget from: %s\n", budget_src);

            /* The vision tower, charged by THE SAME rule the sidecar launch
             * uses further down: the PATH decides, not the registry.
             *
             * idletoken_model_size_resolve() takes the tower's bytes from
             * `spec->mmproj`, and only a CURATED row has one. The product path
             * does not pass --model-id — pairing.rs launches with --llama-gguf
             * alone — so `g_model` is an auto manifest built from the GGUF
             * header, and model_auto.c has no mmproj field to fill. Admission
             * therefore charged ZERO for a tower that --mmproj-path then loaded
             * onto the very same card. Measured on a Windows test node
             * 2026-09-14: the
             * client's resource card planned --n-cpu-moe 26 for
             * Qwen3.5-35B-A3B Q4_K_M @256K while this coordinator launched 24,
             * the difference being the 858 MiB tower nobody billed. The
             * direction is admit-then-OOM, and the tower is 87% of the weights
             * on qwen3.5-2b, where that gap is the whole decision.
             *
             * Reading the file also settles the mirror case the registry got
             * wrong the other way: a vision model started WITHOUT a tower
             * ("serving TEXT ONLY") used to pay for one it never loads. */
            msize.mmproj_bytes = 0;
            if (g_mmproj_path[0]) {
                struct stat mst;
                if (stat(g_mmproj_path, &mst) != 0 || !S_ISREG(mst.st_mode)) {
                    fprintf(stderr,
                            "idletoken-coord: cannot size the vision tower %s: "
                            "%s\n", g_mmproj_path, strerror(errno));
                    return 2;
                }
                msize.mmproj_bytes = (uint64_t)mst.st_size;
                fprintf(stderr,
                        "coord: vision tower: %.2f GiB charged to this "
                        "machine's GPU budget (%s)\n",
                        (double)msize.mmproj_bytes / 1073741824.0,
                        g_mmproj_path);
            }

            /* A quantized KV cache (IDLETOKEN_KV_CACHE_TYPE/_V) genuinely fits
             * more context, so the planner must price KV at the dtype the
             * sidecar will actually spawn with — a plan at f16 prices would
             * refuse windows the engine can serve. Same resolver as the spawn;
             * an invalid value refuses HERE, before any memory maths runs on
             * a dtype the engine would reject anyway. */
            {
                char kvk[12], kvv[12], kverr[128];
                if (idletoken_llama_kv_types(kvk, kvv, kverr, sizeof kverr) != 0) {
                    fprintf(stderr, "idletoken-coord: %s\n", kverr);
                    return 2;
                }
                const double kvs = idletoken_llama_kv_scale(kvk, kvv);
                if (kvs != 1.0) {
                    idletoken_llama_model_kv_scale(&msize, kvs);
                    fprintf(stderr,
                            "coord: KV cache K=%s V=%s -> %.0f%% of f16 "
                            "(%.1f KiB/token for planning)\n",
                            kvk[0] ? kvk : "f16",
                            kvv[0] ? kvv : (kvk[0] ? kvk : "f16"),
                            kvs * 100.0,
                            (double)msize.kv_bytes_per_token / 1024.0);
                }
                /* The cache dtype also selects the measured WORKSPACE, and an
                 * explicit override can point at a different tier than the
                 * precision implies. Re-point it, or the plan prices one
                 * cache's graph against another's — 4 GiB apart on CUDA. */
                llama_align_workspace_to_kv(g_model, &msize, kvk, kvv);
            }

            idletoken_node_mem me;
            memset(&me, 0, sizeof(me));
            snprintf(me.label, sizeof me.label, "this machine");
            const char *fake_usable = getenv("IDLETOKEN_TEST_USABLE_BYTES");
            if (fake_usable && fake_usable[0]) {
                /* TEST ONLY: lets the refusal path be exercised on a machine
                 * that would otherwise fit the model (the honest alternative is
                 * an 80 GiB download). Loud on purpose — a production run with
                 * this set must be unmistakable in the log. */
                uint64_t v = strtoull(fake_usable, NULL, 10);
                fprintf(stderr,
                        "coord: *** TEST OVERRIDE *** IDLETOKEN_TEST_USABLE_BYTES=%llu "
                        "(%.2f GiB) replaces the measured memory of this machine. "
                        "Never set this outside a test harness.\n",
                        (unsigned long long)v, (double)v / 1073741824.0);
                me.vram_usable = v;
                me.ram_usable  = v;
                me.unified     = 1;   /* counted once by the usable metric */
            } else {
                idletoken_resource_report rep;
                if (idletoken_resource_probe(&rep, NULL) != 0) {
                    fprintf(stderr,
                            "idletoken-coord: could not measure this machine's "
                            "memory (hardware probe failed — see the messages "
                            "above); refusing to guess whether %s fits. Fix the "
                            "probe's complaint and start again.\n", g_model->id);
                    return 3;
                }
                if (max_vram_mb > 0 || max_ram_mb > 0) {
                    idletoken_resource_apply_caps(&rep,
                        (uint64_t)max_vram_mb * 1024 * 1024,
                        (uint64_t)max_ram_mb * 1024 * 1024);
                    fprintf(stderr,
                            "coord: usage caps applied (this machine's sliders): "
                            "vram_usable=%.2f GiB ram_usable=%.2f GiB\n",
                            (double)rep.vram_usable / 1073741824.0,
                            (double)rep.ram_usable / 1073741824.0);
                }
                me.vram_usable  = rep.vram_usable;
                me.ram_usable   = rep.ram_usable;
                me.unified      = rep.unified_memory ? 1 : 0;
                if (muse_8k && rep.gpu_vendor == IDLETOKEN_GPU_VENDOR_NVIDIA)
                    me.backend = IDLETOKEN_NODE_BACKEND_CUDA;
                /* How much of this machine's RAM its GPU can page-lock — the
                 * planner's cap on the experts the coordinator's own engine
                 * keeps in RAM (2026-09-07). The probe lives in the rpc-server
                 * binary next to the llama-server we were given; measured once
                 * and cached. On Windows, failure falls back to the verified
                 * WDDM budget instead of turning unknown into unconstrained. */
                /* Muse is dense and all-GPU. The host expert budget cannot
                 * affect this plan. Avoid the large first-run pinned RAM
                 * probe while preserving the ordinary WDDM bound and caps. */
                me.ram_pinnable = 0;
#ifdef _WIN32
                if (muse_8k)
                    me.ram_pinnable = idletoken_windows_pinnable_budget(rep.ram_total);
#endif
                if (!muse_8k && llama_bin && llama_bin[0]) {
                    char rpc_bin[1200];
                    const char *slash = strrchr(llama_bin, '/');
                    const char *bslash = strrchr(llama_bin, '\\');
                    if (bslash && (!slash || bslash > slash)) slash = bslash;
                    const int dirlen = slash ? (int)(slash - llama_bin) + 1 : 0;
#ifdef _WIN32
                    const char *rpc_names[] = { "idletoken-rpc-server.exe", "ggml-rpc-server.exe" };
#else
                    const char *rpc_names[] = { "idletoken-rpc-server", "ggml-rpc-server" };
#endif
                    for (int k = 0; k < 2 && me.ram_pinnable == 0; k++) {
                        struct stat sb;
                        snprintf(rpc_bin, sizeof(rpc_bin), "%.*s%s", dirlen, llama_bin, rpc_names[k]);
                        if (stat(rpc_bin, &sb) == 0)
                            me.ram_pinnable = idletoken_engine_pinned_ceiling(rpc_bin, rep.ram_total);
                    }
                }
#ifdef _WIN32
                if (me.ram_pinnable == 0) {
                    me.ram_pinnable = idletoken_windows_pinnable_budget(rep.ram_total);
                    fprintf(stderr, "coord: WARNING: the engine page-lock probe was "
                                    "unavailable; using the Windows WDDM formula "
                                    "fallback %.1f GiB instead of treating the limit "
                                    "as unlimited\n",
                            me.ram_pinnable / 1073741824.0);
                }
#endif
            }
            /* Both llamacpp branches below return without ever reaching the
             * variant resolution near the end of main(), so the precision has
             * to be settled here or it stays blank for the whole run. */
            if (llama_resolve_quant(quant, llama_gguf) != 0) return 2;

            /* The weight tier fixes a uniform KV dtype, independent of
             * available capacity. Apply it BEFORE the cluster branch so single
             * and multi-machine planners price the same bytes the engine will
             * allocate. Since 2026-09-02 only unquantized weights stay f16, and
             * nothing downstream ever re-picks the dtype to make a window fit —
             * hard constraint #7 says a shortfall is refused, not shrunk. */
            {
                char kvk[12], kvv[12], kverr[128];
                if (idletoken_llama_kv_types(kvk, kvv, kverr, sizeof kverr) != 0) {
                    fprintf(stderr, "idletoken-coord: %s\n", kverr);
                    return 2;
                }
                if (!kvk[0] && !kvv[0]) {
                    int wbits = quant && quant[0]
                        ? idletoken_quant_weight_bits(quant) : 0;
                    if (!wbits && llama_gguf)
                        wbits = idletoken_quant_bits_from_path(llama_gguf);
                    const char *fixed =
                        idletoken_llama_kv_type_for_weight(wbits);
                    if (fixed) {
                        setenv("IDLETOKEN_KV_CACHE_TYPE", fixed, 1);
                        setenv("IDLETOKEN_KV_CACHE_TYPE_V", fixed, 1);
                        idletoken_llama_model_kv_scale(
                            &msize, idletoken_llama_kv_scale(fixed, fixed));
                        fprintf(stderr,
                                "coord: KV cache auto: %d-bit weights -> "
                                "K=%s V=%s (%.1f KiB/token)\n",
                                wbits, fixed, fixed,
                                (double)msize.kv_bytes_per_token / 1024.0);
                    }
                    snprintf(kvk, sizeof kvk, "%s", fixed ? fixed : "");
                    snprintf(kvv, sizeof kvv, "%s", fixed ? fixed : "");
                }
                /* msize already carries the workspace for the tier the rule
                 * picks; this only matters when an override disagrees. Called
                 * unconditionally so the two paths cannot drift. */
                llama_align_workspace_to_kv(g_model, &msize, kvk, kvv);
            }

            /* --- WS-C cluster path: remote RPC GPUs requested --------------
             * BEFORE the single-machine admission below: a coordinator
             * that cannot hold the model alone is exactly the machine that
             * clusters, so the single-machine refusals must not run here.
             * The exact context is checked after every worker reports its GPU
             * budget inside run_llamacpp_cluster_mode(). */
            if (num_workers_set && num_workers >= 1) {
                uint32_t cctx = ctx_size ? ctx_size : IDLETOKEN_DEFAULT_CONTEXT_TOKENS;
                if (cctx > model_ctx_ceiling(g_model)) {
                    fprintf(stderr, "idletoken-coord: ctx-size %u clamped to %s "
                                    "max %u\n", cctx, g_model->id,
                            model_ctx_ceiling(g_model));
                    cctx = model_ctx_ceiling(g_model);
                }
                g_max_decode = max_decode;
                printf("idletoken-coord v0.1.0-pre  (llamacpp cluster mode)\n");
                printf("  model id    : %s (%s)\n", g_model->id, g_model->label);
                return run_llamacpp_cluster_mode(llama_bin, llama_gguf,
                                                 llama_port, api_bind, api_token,
                                                 cctx, bind, disc_port,
                                                 num_workers, force_cluster,
                                                 pair_code, create,
                                                 pair_acct, acct_token,
                                                 rendezvous, &msize, &me);
            }

            /* Runtime serves one exact product context. 128K is the default;
             * explicit 256K / 1M requests stay exact. The planner either admits
             * that window or refuses it, with no context ladder. */
            const uint32_t ctx_ask = ctx_size ? ctx_size : IDLETOKEN_DEFAULT_CONTEXT_TOKENS;
            uint32_t ctx_capped = ctx_ask;
            if (ctx_capped > model_ctx_ceiling(g_model)) {
                fprintf(stderr, "idletoken-coord: ctx-size %u clamped to %s max %u\n",
                        ctx_capped, g_model->id, model_ctx_ceiling(g_model));
                ctx_capped = model_ctx_ceiling(g_model);
            }
            ctx_size = ctx_capped;

#ifdef _WIN32
            if (muse_8k) {
                if (ctx_size != IDLETOKEN_MUSE_CTX || me.backend != IDLETOKEN_NODE_BACKEND_CUDA ||
                    me.unified || msize.n_expert || msize.mtp_enabled ||
                    msize.candidate_mask_workspace_floor_128k) {
                    fprintf(stderr, "coord: the Muse 8K profile requires dense text on a discrete CUDA GPU\n");
                    return 3;
                }
                /* Use the same measured workspace as the worker. Do not run
                 * a separate engine probe before the integrity checks. */
                msize.local_compute_bytes_8k_cuda = IDLETOKEN_MUSE_CUDA_WORKSPACE;
            }
#endif
            idletoken_llama_plan lplan;
            if (idletoken_plan_llamacpp(&msize, &me, 1, 0, ctx_size, 0,
                                        &lplan) != 0) {
                fprintf(stderr, "idletoken-coord: internal scheduler error\n");
                return 1;
            }
            if (lplan.kind == IDLETOKEN_LLPLAN_REFUSE) {
                fprintf(stderr, "idletoken-coord: %s\n", lplan.why);
                return 3;
            }
            if (lplan.estimated) {   /* see the cluster path for why */
                fprintf(stderr, "idletoken-coord: refusing to start on an "
                                "ESTIMATED sparse tensor layout — the GGUF was "
                                "not readable, so the Hybrid placement would "
                                "be guessed. Verify the model download and "
                                "start again.\n");
                return 3;
            }
            if (coord_unmanaged_engram_refusal(&lplan) != 0) { /* ENGRAM_LAUNCH_GUARD */
                return 3;
            }
            fprintf(stderr, "coord: scheduler: %s\n", lplan.why);
            /* Single-machine path uses the same exact-slot contract as every
             * cluster node; no machine/model/order-specific branch exists. */
            unsetenv("GGML_MOE_POOL_BYTES");
            coord_moe_layer_issue_env();
            if (lplan.mode == IDLETOKEN_MODE_HYBRID &&
                lplan.n_cpu_moe > 0 && msize.n_expert > 0) {
                uint64_t slot_bytes = 0, fixed_bytes = 0;
                if (idletoken_llama_moe_cache_budget(&msize, 0, lplan.n_cpu_moe,
                        &slot_bytes, &fixed_bytes) != 0 || slot_bytes == 0) {
                    fprintf(stderr, "idletoken-coord: exact expert-slot accounting failed "
                                    "for local layers [0,%u)\n", lplan.n_cpu_moe);
                    return 1;
                }
                const uint64_t room = coord_moe_pool_room(lplan.moe_pool_bytes, fixed_bytes);
                const uint64_t cap = room / slot_bytes;
                const uint32_t planned_cap = cap > msize.n_expert
                    ? msize.n_expert : (uint32_t)cap;
                uint32_t override_value = 0;
                const int pool_overridden =
                    coord_moe_pool_override_value(&override_value);
                const uint32_t n_cap = coord_moe_pool_override(planned_cap);
                const int pool_ready = coord_moe_pool_covers_active(
                    n_cap, msize.n_expert_used);
                const uint32_t runtime_cap = coord_moe_single_pool_runtime_capacity(
                    1, pool_overridden, n_cap, msize.n_expert_used);
                if (pool_overridden || runtime_cap > 0) {
                    char pool[16];
                    snprintf(pool, sizeof(pool), "%u", runtime_cap);
                    setenv("GGML_MOE_POOL_EXPERTS", pool, 1);
                    unsetenv("GGML_MOE_AUTO_WEIGHT_COUNT");
                    unsetenv("GGML_MOE_AUTO_WEIGHT_HASH");
                } else {
                    /* The relaxed planner pass admitted this model without a
                     * persistent expert cache. */
                    unsetenv("GGML_MOE_POOL_EXPERTS");
                    unsetenv("GGML_MOE_AUTO_WEIGHT_COUNT");
                    unsetenv("GGML_MOE_AUTO_WEIGHT_HASH");
                }
                fprintf(stderr, "coord: expert pool: planner estimates %u of %u experts per "
                                "tensor (%.2f GiB total cache budget, %u block(s) of experts "
                                "in RAM)%s; runtime reserves %u slot(s)/tensor%s\n",
                        planned_cap, msize.n_expert,
                        (double)lplan.moe_pool_bytes / 1073741824.0,
                        lplan.n_cpu_moe,
                        pool_ready ? "" : " -- below this model's active-expert count",
                        runtime_cap,
                        pool_overridden ? " (measurement override)" :
                        (runtime_cap > 0 ? " (planned capacity, preallocated)" :
                                           " (persistent cache disabled)"));
            } else {
                unsetenv("GGML_MOE_POOL_EXPERTS");
                unsetenv("GGML_MOE_AUTO_WEIGHT_COUNT");
                unsetenv("GGML_MOE_AUTO_WEIGHT_HASH");
            }

            /* Sequence slots from what is left in the pool the KV lives in
             * (VRAM on a discrete card) once the weights and the per-node
             * overhead are paid for. Note the ctx above is per SLOT
             * and stays whole: a machine that cannot afford a second full
             * context simply gets one slot, which is exactly today's behaviour
             * (P3 regression floor). */
            g_llama_slots = llama_decide_slots(
                idletoken_llama_seq_slots(&me, &msize, ctx_size, 1.0,
                                          IDLETOKEN_LLAMA_SLOT_CAP),
                &me, &msize, ctx_size, "this machine");

            if (g_strata.bin && lplan.mode != IDLETOKEN_MODE_GPU_ONLY) {
                fprintf(stderr, "coord: Glimmer requires a GPU-only plan\n");
                if (g_strata.required) return 3;
                g_strata.bin = NULL;
            }
            if (g_strata.bin) {
                g_llama_slots = 1;
                fprintf(stderr, "coord: Strata Glimmer requested, one slot, %s prefill, %s\n",
                    g_strata.nvfp4 ? "auto" : "MXFP8", g_strata.required ? "required" : "llama.cpp backup");
            }
            g_ctx_display = ctx_size;
            g_llama_gpu_only = lplan.mode == IDLETOKEN_MODE_GPU_ONLY;
            if (g_llama_gpu_only)
                fprintf(stderr, "coord: context: exact GPU-only %u-token service "
                                "(--poll 0; no automatic resize)\n", ctx_size);
            else
                fprintf(stderr, "coord: context: exact MoE Hybrid %u-token service "
                                "(--n-cpu-moe %u; all complete layers and KV stay "
                                "GPU-offloaded)\n", ctx_size, lplan.n_cpu_moe);

            g_max_decode = max_decode;
            printf("idletoken-coord v0.1.0-pre  (llamacpp single-machine mode)\n");
            printf("  model id    : %s (%s)\n", g_model->id, g_model->label);
            return run_llamacpp_mode(llama_bin, llama_gguf, llama_port,
                                     api_bind, api_token, ctx_size,
                                     NULL, NULL, lplan.n_cpu_moe,
                                     NULL, 0, NULL, 0, &me, 1, msize.mtp_enabled);
        }
    }

    /* Legacy (non-llamacpp) paths keep their historical 8K default. */
    if (ctx_size == 0) ctx_size = 8192;

    if (g_model->backend != IDLETOKEN_BACKEND_DS4 &&
        g_model->backend != IDLETOKEN_BACKEND_DS4X) {
        fprintf(stderr, "idletoken-coord: model '%s' backend %u not implemented by this build\n",
                g_model->id, (unsigned)g_model->backend);
        return 2;
    }
    /* ds4x runs on the generic CPU backend (small models); the `available`
     * flag stays advisory (0 until real-GGUF validation) but no longer blocks
     * bring-up on a machine that has the weights. */
    const int coord_use_ds4x = (g_model->backend == IDLETOKEN_BACKEND_DS4X);
    if (!g_model->available && !coord_use_ds4x) {
        fprintf(stderr, "idletoken-coord: model '%s' is registered but not runnable yet\n",
                g_model->id);
        return 2;
    }
    /* Large models cluster; small models do not (CLAUDE.md hard constraint).
     * Checked HERE, before the listening socket opens, so the user learns it
     * instead of watching two machines download weights and then stall.
     *
     * The marker makes the client show this sentence in the UI rather than a
     * bare "crashed" — the same channel the mixed-OS refusal uses (G_HOMO).
     *
     * The escape hatch exists for the acceptance scripts only: DSv4 is the only
     * runnable cluster model and it needs ~81 GiB, so without a small model to
     * drive them the cross-machine gates (v5_pipeline_check, xmachine_*, the
     * multi-node half of the topology matrix) would have no vehicle at all. It
     * is deliberately an env var and not a flag: a test harness sets it, a user
     * following the UI never encounters it. */
    if (num_workers > 1) {
        char why[320];
        /* Whitespace-tolerant on purpose. Windows scripts set this through
         * `cmd /c "set VAR=1 & prog"`, and cmd puts the space BEFORE the
         * separator INSIDE the value — so the engine would see "1 " and, on a
         * strict compare, silently ignore the override. That failure only
         * happens on Windows, only in the test harness, and looks like the
         * policy check misfiring. The scripts use the no-space form; this
         * accepts either, because being strict here buys nothing. */
        const char *ovr = getenv("IDLETOKEN_ALLOW_SMALL_CLUSTER");
        int allow_override = 0;
        if (ovr) {
            while (*ovr == ' ' || *ovr == '\t') ovr++;
            if (*ovr == '1') {
                const char *p = ovr + 1;
                while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
                allow_override = (*p == '\0');
            }
        }
        if (!idletoken_model_may_cluster(g_model, why, sizeof why)) {
            if (!allow_override) {
                fprintf(stderr, "idletoken-coord: " IDLETOKEN_JOIN_REFUSED_MARK "%s\n", why);
                return 2;
            }
            fprintf(stderr, "idletoken-coord: WARNING: serving '%s' across %d nodes because "
                            "IDLETOKEN_ALLOW_SMALL_CLUSTER=1. This is a test vehicle, not a "
                            "supported configuration -- %s\n",
                    g_model->id, num_workers, why);
        }
    }
    if (ctx_size > model_ctx_ceiling(g_model)) {
        fprintf(stderr, "idletoken-coord: ctx-size %u clamped to %s max %u\n",
                ctx_size, g_model->id, model_ctx_ceiling(g_model));
        ctx_size = model_ctx_ceiling(g_model);
    }
    /* Resolve precision: pick the requested variant, or the model's default.
     * A model with no variant menu keeps quant = "" (single implicit precision). */
    const idletoken_model_variant *variant = idletoken_model_variant_get(g_model, quant);
    if (variant) {
        if (quant && strcmp(variant->quant, quant) != 0)
            fprintf(stderr, "idletoken-coord: unknown quant '%s' for %s — using default '%s'\n",
                    quant, g_model->id, variant->quant);
        g_quant = variant->quant;
    } else if (quant && quant[0]) {
        fprintf(stderr, "idletoken-coord: model '%s' has no selectable precision; "
                        "ignoring --quant %s\n", g_model->id, quant);
    }
    if (!model_path)
        model_path = variant && variant->gguf[0] ? variant->gguf : g_model->default_gguf;
    /* `model_path` goes on the wire as-is; each worker resolves it under its own
     * --gguf-dir. But the COORDINATOR also needs to open a copy for its
     * tokenizer, and a bare variant filename (which is what --quant leaves us
     * with) is not resolvable from our CWD. Without this, `--quant Q8_0` built a
     * cluster whose stages loaded fine while every chat request answered
     * "coord tokenizer engine not loaded" — the documented way to pick a
     * precision left the API dead. */
    static char tok_path[1024];
    const char *coord_tok_path = model_path;
    if (gguf_dir && model_path[0] != '/' && !(model_path[0] && model_path[1] == ':')) {
        const size_t dl = strlen(gguf_dir);
        snprintf(tok_path, sizeof tok_path, "%s%s%s", gguf_dir,
                 (dl && (gguf_dir[dl - 1] == '/' || gguf_dir[dl - 1] == '\\')) ? "" : "/",
                 model_path);
        coord_tok_path = tok_path;
    }
    fprintf(stderr, "coord: serving model %s (%s, %u layers)%s%s\n",
            g_model->id, g_model->label, (unsigned)g_model->n_layers,
            g_quant[0] ? " @ " : "", g_quant);

    /* Model identity for ASSIGN_PLAN. Cheap (metadata region only) and every
     * worker can check it — including one that fetched just its own layers.
     * If we cannot read our own copy we send zeros and say so: workers treat
     * all-zero as "coordinator could not vouch", which is exactly what it
     * means. Silently sending zeros while claiming verification is worse than
     * not verifying (this field WAS all-zero with a `TODO` for months). */
    {
        char ierr[256] = "";
        if (idletoken_gguf_identity(coord_tok_path, g_model_identity, ierr, sizeof ierr) == 0) {
            g_model_identity_ok = 1;
            fprintf(stderr, "coord: model identity ");
            for (int i = 0; i < 8; i++) fprintf(stderr, "%02x", g_model_identity[i]);
            fprintf(stderr, "… (sha256 of the GGUF metadata region)\n");
        } else {
            fprintf(stderr, "coord: model identity unavailable (%s) — workers "
                            "will not be able to verify their copy\n", ierr);
        }
    }

    /* Build the pairing identity (code or account), if any. */
    idletoken_pair_id pair_id;
    int pairing = 0;
    char minted[16] = "";
    if (pair_acct) {
        if (!acct_token || !rendezvous) {
            fprintf(stderr, "idletoken-coord: --pair-account needs --account-token and --rendezvous\n");
            return 2;
        }
        if (idletoken_pair_id_from_account(&pair_id, pair_acct, acct_token, rendezvous) != 0) {
            fprintf(stderr, "idletoken-coord: bad account pairing spec\n"); return 2;
        }
        pairing = 1;
    } else if (create || pair_code) {
        if (create && !pair_code) {
            if (idletoken_pair_code_mint(minted, sizeof(minted)) != 0) {
                fprintf(stderr, "idletoken-coord: could not mint a join code\n"); return 1;
            }
            pair_code = minted;
        }
        if (!idletoken_pair_code_valid(pair_code)) {
            fprintf(stderr, "idletoken-coord: invalid join code '%s'\n", pair_code); return 2;
        }
        if (idletoken_pair_id_from_code(&pair_id, pair_code) != 0) {
            fprintf(stderr, "idletoken-coord: bad join code\n"); return 2;
        }
        pairing = 1;
    }

    /* Mint the cluster salt and derive the token-encryption key once, right
     * after the pairing identity exists (proto v7). Every worker derives the
     * same key from the same psk plus the salt we ship in ASSIGN_PLAN, so
     * nothing has to be distributed and worker<->worker links are covered too.
     *
     * Without pairing there is no psk, so there is no key: the salt stays
     * all-zero and g_cluster_key_ok stays 0. That is the honest state for a
     * --coordinator cluster, not something to paper over. */
    if (pairing) {
        if (idletoken_disc_random_bytes(g_cluster_salt, sizeof(g_cluster_salt)) != 0) {
            fprintf(stderr, "idletoken-coord: could not mint a cluster salt\n");
            return 1;
        }
        idletoken_nodecrypt_cluster_key(pair_id.psk, sizeof(pair_id.psk),
                                        g_cluster_salt, sizeof(g_cluster_salt),
                                        g_cluster_key);
        g_cluster_key_ok = 1;
        char fp[9]; session_key_fp(g_cluster_key, fp);
        fprintf(stderr, "coord: cluster token key ready (cluster=%s)\n", fp);
    } else {
        fprintf(stderr, "coord: no pairing secret — node links cannot be encrypted (cluster=none)\n");
    }

    if (max_decode < 0) {
        fprintf(stderr, "idletoken-coord: --max-decode must be >= 0 (0 = context-bound)\n");
        return 2;
    }
    if (n_predict < 0 || n_predict > 4096) {
        fprintf(stderr, "idletoken-coord: --n-predict must be 0..4096 (0 = no warmup)\n");
        return 2;
    }
    if (num_workers < 1 || num_workers > IDLETOKEN_MAX_WORKERS) {
        fprintf(stderr, "idletoken-coord: --num-workers must be 1..%d\n", IDLETOKEN_MAX_WORKERS);
        return 2;
    }

    printf("idletoken-coord v0.1.0-pre  (proto v%u, header=%zuB)\n",
           (unsigned)IDLETOKEN_PROTO_VERSION, sizeof(idletoken_msg_header));
    printf("  worker bind : %s\n", bind);
    printf("  api bind    : %s\n", api_bind);
    printf("  api token   : %s\n", (api_token && api_token[0]) ? "required" : "off");
    printf("  num workers : %d\n", num_workers);
    printf("  ctx size    : %u\n", ctx_size);
    printf("  model path  : %s\n", model_path);
    if (coord_tok_path != model_path) printf("  tokenizer   : %s\n", coord_tok_path);
    g_max_decode = max_decode;
    printf("  max_decode  : %d%s\n", max_decode, max_decode ? "" : " (context-bound)");
    printf("  n_predict   : %d\n\n", n_predict);

#ifdef _WIN32
    /* Self-provision inbound firewall rules, exactly as the worker does.
     *
     * The worker has done this since the pairing bring-up; the COORDINATOR
     * never did, and that asymmetry is invisible until a Windows machine is
     * the coordinator: it listens fine, the weight server (a worker process)
     * is reachable because the worker opened its own port, and only the
     * coordinator's port is silently filtered. Every joiner then dies on
     * `connect:` -- which on Windows prints "No error", because errno is not
     * what winsock sets. Two machines, three ports, and the one that is closed
     * is the one nothing announces.
     *
     * Found 2026-08-12 on the real all-Windows pair: TCP 8001 (weights)
     * reachable, TCP 14310 (coordinator) refused.
     *
     * Both ports: the worker-facing one AND the API port, since the API is the
     * whole point of the product and is reached from other machines. */
    {
        const char *colon; char rule[64]; int port;
        colon = strrchr(bind, ':'); port = colon ? atoi(colon + 1) : 0;
        if (port > 0) {
            snprintf(rule, sizeof rule, "IdleToken coord TCP %d", port);
            idletoken_win_ensure_firewall_rule(rule, "TCP", port);
        }
        colon = strrchr(api_bind, ':'); port = colon ? atoi(colon + 1) : 0;
        if (http_serve && port > 0) {
            snprintf(rule, sizeof rule, "IdleToken API TCP %d", port);
            idletoken_win_ensure_firewall_rule(rule, "TCP", port);
        }
        if (pairing) {
            snprintf(rule, sizeof rule, "IdleToken discovery UDP %d", disc_port);
            idletoken_win_ensure_firewall_rule(rule, "UDP", disc_port);
        }
    }
#endif

    int lfd = idletoken_listen_tcp(bind);
    if (lfd < 0) {
        fprintf(stderr, "idletoken-coord: listen(%s): %s\n", bind, strerror(errno));
        return 1;
    }

    /* Start advertising this coordinator over the LAN so workers can join by
     * code/account with no manual --coordinator. The advertised address is
     * this host's LAN ip + the worker-facing TCP port. */
    idletoken_discovery *disc = NULL;
    if (pairing) {
        char lan_ip[64] = "127.0.0.1";
        idletoken_local_ipv4(lan_ip, sizeof(lan_ip));
        int coord_port = 14100;
        { const char *c = strrchr(bind, ':'); if (c) coord_port = atoi(c + 1); }
        char adv_addr[80];
        snprintf(adv_addr, sizeof(adv_addr), "%s:%d", lan_ip, coord_port);
        disc = idletoken_discovery_multi((uint16_t)disc_port,
                                      NULL /* coord doesn't need manual */);
        if (!disc || disc->advertise(disc, &pair_id, adv_addr) != 0) {
            fprintf(stderr, "idletoken-coord: failed to start LAN advertising\n");
            if (disc) disc->destroy(disc);
            close(lfd);
            return 1;
        }
        fprintf(stderr, "\ncoord: pairing active (%s mode) — advertising %s on udp/%d\n",
                pair_id.mode == IDLETOKEN_PAIR_MODE_ACCOUNT ? "account" : "code",
                adv_addr, disc_port);
        if (pair_code)
            fprintf(stderr, "\n  ================  JOIN CODE:  %s  ================\n\n",
                    pair_code);
    }

    idletoken_worker_info ws[IDLETOKEN_MAX_WORKERS];
    memset(ws, 0, sizeof(ws));
    int n = 0;

    /* Accept workers one by one (synchronous; workers serialize). */
    while (n < num_workers) {
        fprintf(stderr, "coord: waiting for worker %d/%d on %s\n", n + 1, num_workers, bind);
        int cfd = idletoken_accept_tcp(lfd);
        if (cfd < 0) { fprintf(stderr, "coord: accept: %s\n", strerror(errno)); close(lfd); return 1; }
        ws[n].fd = cfd;

        /* Same bounded-read rule as the rpc path (CLUS-05): this loop is serial
         * too, so one silent connection used to stall it forever. */
        idletoken_set_recv_timeout(cfd, IDLETOKEN_JOIN_STEP_TIMEOUT_MS);

        /* Pairing auth preamble: prove both sides know the code/account secret
         * before HELLO. A node with the wrong code is rejected here. */
        ws[n].has_session_key = 0;
        memset(ws[n].session_key, 0, sizeof(ws[n].session_key));
        memset(&ws[n].nc, 0, sizeof(ws[n].nc));
        if (pairing) {
            /* N0: keep the derived key on the worker record instead of dropping
             * it with the stack frame (docs/inter-node-encryption.md §3). */
            if (idletoken_pair_server_auth(cfd, &pair_id, ws[n].session_key) != 0) {
                fprintf(stderr, "coord: rejected an unauthenticated join attempt (%s)\n",
                        strerror(errno));
                memset(ws[n].session_key, 0, sizeof(ws[n].session_key));
                close(cfd); continue;
            }
            ws[n].has_session_key = 1;
            char fp[9]; session_key_fp(ws[n].session_key, fp);
            fprintf(stderr, "coord: worker %d passed pairing auth (session=%s)\n", n, fp);
        } else {
            /* No shared secret exists on this path at all — see the struct
             * comment; N2 makes this refuse platform traffic. */
            fprintf(stderr, "coord: worker %d joined without pairing (session=none)\n", n);
        }

        uint64_t rid = 0;
        if (do_hello(cfd, &ws[n], &rid) != 0)        { close(cfd); continue; }

        /* macOS compute nodes are sealed (2026-08-13). Checked BEFORE the
         * homogeneity rule below, and for every worker including the first: a
         * cluster of nothing but Macs is homogeneous and would sail through.
         * Rationale and the escape hatch live in idletoken_proto.h. */
        if (ws[n].os_family == IDLETOKEN_OS_MACOS && idletoken_macos_node_sealed()) {
            char why[256];
            snprintf(why, sizeof(why),
                     "macOS compute nodes are sealed in this build -- the Mac line "
                     "is parked until it has a numerical baseline of its own. Use "
                     "this Mac as a control machine and run compute on Windows or "
                     "Linux nodes.");
            fprintf(stderr, "coord: refused %s (%s): %s\n",
                    ws[n].hostname, ws[n].bind_addr, why);
            send_hello_reject(cfd, rid, /*reasoncode=*/1, why);
            close(cfd); continue;
        }

        /* A cluster must be homogeneous: same OS family on every compute node
         * (CLAUDE.md hard constraint #2). The first worker to join sets the
         * family — deliberately NOT the coordinator's own OS, because the
         * coordinator may run on a control machine that computes nothing.
         *
         * This is refused rather than warned because a mixed cluster has no
         * oracle: the numeric gates compare token ids against a single-machine
         * ds4 baseline, and CUDA (--use_fast_math) vs Metal differ slightly per
         * layer, so greedy decoding eventually flips an argmax. See
         * docs/archive/macos-node.md §5. */
        if (n > 0 && ws[n].os_family != ws[0].os_family) {
            char why[256];
            snprintf(why, sizeof(why),
                     "cluster is %s; this node is %s. IdleToken does not support "
                     "mixed-OS clusters -- run all compute nodes on one OS.",
                     idletoken_os_family_name(ws[0].os_family),
                     idletoken_os_family_name(ws[n].os_family));
            fprintf(stderr, "coord: refused %s (%s): %s\n",
                    ws[n].hostname, ws[n].bind_addr, why);
            send_hello_reject(cfd, rid, /*reasoncode=*/1, why);
            close(cfd); continue;
        }
        fprintf(stderr, "coord: worker %d is %s (%s)\n", n,
                idletoken_os_family_name(ws[n].os_family), ws[n].hostname);

        if (send_hello_ack(cfd, rid) != 0)           { close(cfd); continue; }
        if (recv_resource_report(cfd, &ws[n]) != 0)  { close(cfd); continue; }

        /* Zero-config addressing: a worker that binds a wildcard host
         * ("0.0.0.0"/""/"*") doesn't know its own LAN ip. Substitute the real
         * peer ip we see on this accepted connection so the inter-stage HC
         * address the coordinator hands to neighbors is actually dialable. */
        {
            char host[64] = "", pip[16] = "";   /* pip: INET_ADDRSTRLEN */
            const char *colon = strrchr(ws[n].bind_addr, ':');
            size_t hlen = colon ? (size_t)(colon - ws[n].bind_addr) : strlen(ws[n].bind_addr);
            if (hlen < sizeof(host)) { memcpy(host, ws[n].bind_addr, hlen); host[hlen] = '\0'; }
            int wildcard = (host[0] == '\0' || !strcmp(host, "0.0.0.0") || !strcmp(host, "*"));
            if (wildcard && colon && idletoken_peer_ip(cfd, pip, sizeof(pip)) == 0 && pip[0]) {
                int wport = atoi(colon + 1);
                char rewritten[24];
                snprintf(rewritten, sizeof(rewritten), "%s:%d", pip, wport);
                fprintf(stderr, "coord: worker %d HC addr %s -> %s (peer ip)\n",
                        n, ws[n].bind_addr, rewritten);
                snprintf(ws[n].bind_addr, sizeof(ws[n].bind_addr), "%s", rewritten);
            }
        }

        fprintf(stderr,
                "coord: worker %d: %-16s gpu=%s vram_usable=%.1fGiB ram_usable=%.1fGiB score=%llu\n",
                n,
                ws[n].hostname,
                ws[n].gpu_name,
                ws[n].vram_usable / (1024.0*1024.0*1024.0),
                ws[n].ram_usable  / (1024.0*1024.0*1024.0),
                (unsigned long long)ws[n].score);
        n++;
    }

    /* All workers joined — stop advertising (roster is frozen). */
    if (disc) { disc->destroy(disc); disc = NULL; }

    /* Join deadlines off (see the rpc path for the reasoning): from here these
     * sockets carry inference rounds whose honest duration is the model's, not
     * the handshake's. */
    for (int i = 0; i < n; i++) idletoken_set_recv_timeout(ws[i].fd, 0);

    /* Rank by score, decide mode, split layers. */
    qsort(ws, (size_t)n, sizeof(ws[0]), cmp_worker_desc);

    idletoken_node_mem mode_nodes[IDLETOKEN_MAX_WORKERS] = {0};
    for (int i = 0; i < n; i++) {
        mode_nodes[i].vram_usable = ws[i].vram_usable;
        mode_nodes[i].ram_usable  = ws[i].ram_usable;
        mode_nodes[i].ram_pinnable= worker_plan_ram_pinnable(&ws[i]);
        mode_nodes[i].unified     = ws[i].unified;
        mode_nodes[i].backend     = IDLETOKEN_BACKEND_OF_OS(ws[i].os_family);
        /* Every number above is that machine's own declaration; when one is
         * wrong the cluster refuses to start, and the owner of five machines
         * needs to be told WHICH one to look at (same standard as the
         * engine-version gate naming the machine to upgrade). */
        snprintf(mode_nodes[i].label, sizeof mode_nodes[i].label,
                 "%s", ws[i].hostname);
    }
    char mode_why[256] = "";
    idletoken_mode mode = idletoken_mode_decide(coord_model(), mode_nodes, n, ctx_size,
                                          mode_why, sizeof(mode_why));
    fprintf(stderr, "coord: mode decision: %s\n", mode_why);
    if (mode == IDLETOKEN_MODE_REFUSE) {
        fprintf(stderr, "coord: refusing to start the cluster — %s\n", mode_why);
        for (int i = 0; i < n; i++) close(ws[i].fd);
        close(lfd);
        return 1;
    }
    plan_layers(ws, n, mode, ctx_size);

    fprintf(stderr, "\ncoord: planned topology (stage 0 = strongest)\n");
    for (int i = 0; i < n; i++) {
        fprintf(stderr,
                "  stage %d -> %s  layers [%u,%u)  (%u layers)  bind=%s\n",
                ws[i].stage_id, ws[i].hostname,
                ws[i].layer_lo, ws[i].layer_hi,
                (unsigned)(ws[i].layer_hi - ws[i].layer_lo),
                ws[i].bind_addr);
    }
    fprintf(stderr, "\n");

    /* Bind the token-field crypto now that every stage_id is final: the ids go
     * into every nonce, so this cannot be done at accept time when the roster is
     * still being ordered. Without a cluster key the state stays !ready and the
     * token fields go out in the clear (proto v7). */
    for (int i = 0; i < n; i++) {
        idletoken_nodecrypt_init(&ws[i].nc,
                                 g_cluster_key_ok ? g_cluster_key : NULL,
                                 IDLETOKEN_NC_ID_COORD, ws[i].stage_id);
    }

    /* Send ASSIGN_PLAN to each. */
    for (int i = 0; i < n; i++) {
        const idletoken_worker_info *prev = (i == 0)     ? NULL : &ws[i - 1];
        const idletoken_worker_info *next = (i == n - 1) ? NULL : &ws[i + 1];
        if (send_assign_plan(&ws[i], n, prev, next, ctx_size, model_path, bind,
                             (uint8_t)mode) != 0) {
            fprintf(stderr, "coord: failed to send ASSIGN_PLAN to stage %d\n", ws[i].stage_id);
        } else {
            fprintf(stderr, "coord: sent ASSIGN_PLAN to stage %d (%s)\n",
                    ws[i].stage_id, ws[i].hostname);
        }
    }

    /* Collect LOAD_MODEL_DONE from each worker (per wire-protocol.md). v0.1
     * each worker only does a GGUF preflight; real ds4_engine_open lands
     * with main #6. */
    int load_failures = 0;
    for (int i = 0; i < n; i++) {
        uint8_t dp[512];
        idletoken_msg_header dh;
        if (idletoken_recv_msg(ws[i].fd, &dh, dp, sizeof(dp)) != 0) {
            fprintf(stderr, "coord: recv LOAD_MODEL_DONE from stage %u: %s\n",
                    ws[i].stage_id, strerror(errno));
            load_failures++;
            continue;
        }
        if (dh.msg_type != IDLETOKEN_MSG_LOAD_MODEL_DONE) {
            fprintf(stderr, "coord: stage %u sent msg_type=0x%04x, expected LOAD_MODEL_DONE\n",
                    ws[i].stage_id, dh.msg_type);
            load_failures++;
            continue;
        }
        idletoken_buf db;
        idletoken_buf_init(&db, dp, dh.payload_bytes);
        uint8_t  ok = 0, pad7[7];
        uint64_t vram_used = 0, ram_used = 0;
        uint32_t raw_cap = 0, comp_cap = 0;
        char     err[256] = "";
        idletoken_buf_get_u8   (&db, &ok);
        idletoken_buf_get_bytes(&db, pad7, 7);
        idletoken_buf_get_u64  (&db, &vram_used);
        idletoken_buf_get_u64  (&db, &ram_used);
        idletoken_buf_get_u32  (&db, &raw_cap);
        idletoken_buf_get_u32  (&db, &comp_cap);
        ws[i].vram_used_after = vram_used;
        ws[i].ram_used_after  = ram_used;
        idletoken_buf_get_str  (&db, err, sizeof(err));
        if (db.err) {
            fprintf(stderr, "coord: stage %u LOAD_MODEL_DONE payload malformed\n",
                    ws[i].stage_id);
            load_failures++;
            continue;
        }
        fprintf(stderr,
                "coord: stage %u (%s) load %s  vram_used=%.2fGiB ram_used=%.2fGiB "
                "raw_cap=%u comp_cap=%u\n",
                ws[i].stage_id, ws[i].hostname,
                ok ? "OK" : "FAIL",
                vram_used / (1024.0*1024.0*1024.0),
                ram_used  / (1024.0*1024.0*1024.0),
                raw_cap, comp_cap);
        if (err[0]) {
            fprintf(stderr, "        message: %s\n", err);
        }
        if (!ok) load_failures++;
    }

    if (load_failures > 0) {
        for (int i = 0; i < n; i++) close(ws[i].fd);
        close(lfd);
        fprintf(stderr, "\ncoord: %d worker(s) failed to load model; aborting.\n",
                load_failures);
        return 1;
    }

    fprintf(stderr, "\ncoord: cluster ready (handshake + plan + load_done). "
                    "Warmup: %d decode step(s) (mock); HTTP: %s\n\n",
                    n_predict, http_serve ? api_bind : "off");

    /* Pre-allocate logits recv buffer once, sized from THIS model's vocab
     * (DSv4 129280 → ~505 KB; Qwen3 151936 → ~594 KB). Hard-coding the DSv4
     * vocab here made every larger-vocab model fail with "Message too long"
     * right after a successful load (real bug, 2026-07-27). */
    const size_t logits_payload = 8 + (size_t)coord_model()->n_vocab * sizeof(float);
    uint8_t *lbuf = malloc(logits_payload);
    if (!lbuf) {
        fprintf(stderr, "coord: malloc logits buf failed\n");
        for (int i = 0; i < n; i++) close(ws[i].fd);
        close(lfd);
        return 1;
    }

    int      infer_rc = 0;
    uint32_t infer_pos = 0;
    uint32_t next_token = 1;
    const uint64_t base_req_id = ((uint64_t)time(NULL) << 16) ^ (uint64_t)getpid();

    /* --- Warmup loop: drive --n-predict steps end-to-end ------------------ */
    for (int step = 0; step < n_predict; step++) {
        uint32_t out_tok = 0;
        if (coord_decode_step(ws, n, base_req_id ^ ((uint64_t)step << 4),
                              infer_pos, next_token, 0 /* warmup always uses slot 0 */,
                              lbuf, logits_payload, &out_tok) != 0) {
            infer_rc = 1; break;
        }
        fprintf(stderr, "coord: warmup step %d  pos=%u in_token=%u  -> sampled=%u\n",
                step, infer_pos, next_token, out_tok);
        infer_pos++;
        next_token = out_tok;
    }

    /* Warmup wrote slot 0's KV, so hand the cursor over to it -- otherwise the
     * first HTTP request would believe slot 0's cursor is at 0 while the worker's
     * sequence-0 session has already been written up to infer_pos. */
    g_slots[0].pos = infer_pos;
    /* D2: only after loading do we know how much memory is left, so the slot
     * count is computed here. An explicit user value is respected, but the
     * computed value is still reported (the client's settings panel shows
     * "auto: N (editable)"). */
    g_n_slots_auto = coord_auto_seq_slots(coord_model(), ws, n, ctx_size);
    if (g_n_slots == 0) {
        g_n_slots = g_n_slots_auto;
        fprintf(stderr, "coord: seq-slots auto -> %d (per-seq KV %llu B/layer x layers x %u ctx)\n",
                g_n_slots, (unsigned long long)coord_model()->kv_bytes_per_token_layer, ctx_size);
    } else if (g_n_slots != g_n_slots_auto) {
        fprintf(stderr, "coord: seq-slots %d (user override; auto would be %d)\n",
                g_n_slots, g_n_slots_auto);
    }
    if (g_n_slots > 1)
        fprintf(stderr, "coord: %d persistent sequence slots (proto v4 multi-sequence)\n", g_n_slots);

    /* The effective interleaving value: auto decides from the topology, and an
     * explicit value is still clamped by the slot count (two requests cannot
     * share a slot). */
    {
        const int c_auto = coord_auto_concurrent_decode(ws, n);
        if (g_concurrent_decode < 0) {
            g_concurrent_live = c_auto;
            fprintf(stderr, "coord: concurrent-decode auto -> %d (%d stage%s, %s)\n",
                    g_concurrent_live, n, n == 1 ? "" : "s",
                    c_auto > 0 ? "across machines -> there are pipeline bubbles to fill"
                               : (n < 2 ? "one stage -> no bubbles" : "several stages on one machine -> same GPU, interleaving is slower"));
        } else {
            g_concurrent_live = g_concurrent_decode;
            const int slots = g_n_slots > 0 ? g_n_slots : 1;
            if (g_concurrent_live > slots) {
                fprintf(stderr, "coord: --concurrent-decode %d exceeds the %d sequence slots; running %d\n",
                        g_concurrent_live, slots, slots);
                g_concurrent_live = slots;
            }
            if (g_concurrent_live != c_auto)
                fprintf(stderr, "coord: concurrent-decode %d (user-specified; auto would be %d)\n",
                        g_concurrent_live, c_auto);
        }
    }

    if (infer_rc != 0) {
        fprintf(stderr, "\ncoord: warmup INFER loop failed (rc=%d)\n", infer_rc);
        free(lbuf);
        for (int i = 0; i < n; i++) close(ws[i].fd);
        close(lfd);
        return 1;
    }

    /* --- HTTP serve loop (optional) --------------------------------------- */
    ds4_engine *coord_engine = NULL;
    ds4x_tokenizer *coord_xtok = NULL;   /* ds4x models: GGUF byte-BPE tokenizer */
    if (http_serve) {
        /* Open a CPU-mode ds4_engine on coord for tokenizer + chat template
         * + detokenize. Backend=CPU means no CUDA prefetch (coord is built
         * with -DDS4_NO_GPU anyway). The GGUF gets mmap'd — virtually 80 GB
         * but physically just the vocab pages we actually touch. */
        /* Same platform split as the worker (worker_main.c): there is no /tmp
         * on Windows, and ds4_acquire_instance_lock() exit(2)s the whole
         * process when the lock file cannot be created. The worker got this
         * right and the coordinator did not — which stayed invisible for as
         * long as every coordinator ran on Linux. On an all-Windows cluster it
         * kills the coord the instant it opens its tokenizer engine, i.e.
         * immediately AFTER "cluster ready" — both stages loaded, then the
         * whole cluster tore down with the workers reporting nothing worse
         * than "prev stage closed HC". */
        char ds4_lock_path[512];
#ifdef _WIN32
        const char *tmpdir = getenv("TEMP");
        if (!tmpdir || !tmpdir[0]) tmpdir = ".";
        snprintf(ds4_lock_path, sizeof(ds4_lock_path),
                 "%s\\ds4-%ld.lock", tmpdir, (long)getpid());
#else
        snprintf(ds4_lock_path, sizeof(ds4_lock_path),
                 "/tmp/ds4-%ld.lock", (long)getpid());
#endif
        setenv("DS4_LOCK_FILE", ds4_lock_path, 1);

        /* Pre-check the file: upstream ds4 exits the whole process on a
         * missing model (ds4_die_errno), which would take the coordinator —
         * and with it the cluster-management API — down with it. No model =
         * chat endpoints 503, management endpoints stay up. */
        struct stat mst;
        if (stat(coord_tok_path, &mst) != 0 || !S_ISREG(mst.st_mode)) {
            fprintf(stderr, "coord: model %s not readable; HTTP chat endpoints will be unavailable"
                            " (pass --gguf-dir if the model is not in the working directory)\n",
                    coord_tok_path);
        } else if (coord_use_ds4x) {
            /* ds4x models: no ds4_engine — just the GGUF byte-BPE tokenizer for
             * prompt encode + detokenize (embed/lm_head live on the workers). */
            char xerr[256] = "";
            coord_xtok = ds4x_tok_load(coord_tok_path, xerr, sizeof(xerr));
            if (!coord_xtok)
                fprintf(stderr, "coord: ds4x tokenizer load failed: %.180s; chat endpoints unavailable\n", xerr);
            else
                fprintf(stderr, "coord: ds4x tokenizer ready (eos_token=%d)\n", (int)ds4x_tok_eos(coord_xtok));
        } else {
            ds4_engine_options ceo = {
                .model_path = model_path,
                .backend = DS4_BACKEND_CPU,
                .n_threads = 0,
                .warm_weights = false,
                .quality = false,
                .load_layer_lo = 0,
                .load_layer_hi = 0,  /* full-load default; CPU backend skips prefetch anyway */
            };
            fprintf(stderr, "coord: opening CPU-mode ds4 engine for tokenizer at %s...\n",
                    model_path);
            if (ds4_engine_open(&coord_engine, &ceo) != 0 || !coord_engine) {
                fprintf(stderr, "coord: ds4_engine_open (CPU) failed; HTTP chat endpoints will be unavailable\n");
                coord_engine = NULL;
            } else {
                fprintf(stderr, "coord: ds4 tokenizer engine ready (eos_token=%d)\n",
                        ds4_token_eos(coord_engine));
            }
        }

        ignore_sigpipe();
        int api_lfd = idletoken_listen_tcp(api_bind);
        if (api_lfd < 0) {
            fprintf(stderr, "coord: http listen(%s): %s\n", api_bind, strerror(errno));
            free(lbuf);
            if (coord_engine) ds4_engine_close(coord_engine);
            if (coord_xtok) ds4x_tok_free(coord_xtok);
            for (int i = 0; i < n; i++) close(ws[i].fd);
            close(lfd);
            return 1;
        }
        /* E1: intake is separated from execution. Accepted requests remain in
         * the local queue until execution or cancellation; capacity is never a
         * client-facing refusal. */
        intake_init(g_n_slots * 2);
        g_intake_lfd = api_lfd;
        pthread_t acc_tid;
        int acc_ok = (pthread_create(&acc_tid, NULL, intake_accept_thread, NULL) == 0);
        if (!acc_ok) {
            fprintf(stderr, "coord: pthread_create(accept) failed: %s — falling back to serial accept\n",
                    strerror(errno));
        }
        fprintf(stderr, "\ncoord: HTTP API listening on %s (unbounded intake queue). Ctrl-C to stop.\n",
                api_bind);
        g_stats.started_at = (long long)time(NULL);
        /* The service-time EWMA (half-life of 8 requests) and cumulative
         * queueing time both feed /idletoken/v1/stats for the platform's cost function.
         * Updated only by the executor thread, so no lock is needed. */
        #define COORD_ACCOUNT(t0_ms, q_ms) do {                                   \
            double dt_ = (double)(now_ms() - (t0_ms));                             \
            g_stats.service_ms_ewma = g_stats.service_ms_ewma > 0                  \
                ? g_stats.service_ms_ewma * 0.875 + dt_ * 0.125 : dt_;             \
            g_stats.queued_total_ms += (uint64_t)((q_ms) > 0 ? (q_ms) : 0);        \
        } while (0)

        const coord_exec xctx = {
            ws, n, lbuf, logits_payload, &infer_pos, coord_engine, coord_xtok, ctx_size,
        };
        /* The concurrency cap is clamped by the slot count as well: two requests
         * cannot share one KV slot (see E3.3a). */
        int conc = g_concurrent_live;
        if (conc > 0 && !acc_ok) {
            fprintf(stderr, "coord: intake thread not running; interleaved execution falls back to serial\n");
            conc = 0;
        }
        coord_req *active[IDLETOKEN_MAX_SEQ_SLOTS];
        int n_active = 0;
        for (;;) {
            /* --- Intake ----------------------------------------------------
             * With nothing in flight we block (saving CPU); with requests in
             * flight we may only poll, or the in-flight ones would starve
             * whenever no new request arrives. */
            while (conc == 0 ? n_active == 0 : n_active < conc) {
                long long queued_ms = 0;
                int cfd;
                if (!acc_ok) {
                    cfd = idletoken_accept_tcp(api_lfd);   /* degraded path: as it was before E1 */
                    if (cfd < 0) {
                        if (errno == EINTR) continue;
                        fprintf(stderr, "coord: http accept: %s\n", strerror(errno));
                        goto serve_done;
                    }
                } else if (n_active == 0) {
                    cfd = intake_pop(&queued_ms);
                    if (cfd < 0) goto serve_done;       /* stop */
                } else {
                    cfd = intake_try_pop(&queued_ms);
                    if (cfd < 0) break;                 /* queue empty: go pump what is in flight */
                }
                long long t0 = now_ms();
                coord_req *parked = NULL;
                handle_http_request(cfd, ws, n, lbuf, logits_payload, &infer_pos,
                                    coord_engine, coord_xtok, ctx_size, api_token,
                                    conc > 0 ? &parked : NULL);
                if (parked) {
                    parked->admit_ms  = t0;
                    parked->queued_ms = queued_ms;
                    active[n_active++] = parked;
                    /* Deliberately NOT releasing the admission in-flight mark
                     * here: this request is still running, just elsewhere in
                     * this loop. The mark then survives until the 900 s
                     * self-heal, which over-counts platform work — and
                     * over-counting only ever REFUSES a forward, which is the
                     * safe direction to be wrong in. */
                } else {
                    idletoken_admission_request_end();
                    close(cfd);                          /* non-decode paths have already replied */
                    COORD_ACCOUNT(t0, queued_ms);
                }
            }
            if (n_active == 0) continue;

            /* --- Event-driven pumping: advance whoever's logits arrive first --
             * This must **not** be written as round synchronization ("send them
             * all, then receive them all"). That way A's logits are back long
             * before B's, yet A cannot send its next round, and every round pays
             * an extra stage-1 drain. Measured, round synchronization reached only
             * 1.16x where the bound is 1.41x -- the difference is exactly that
             * barrier.
             * Instead: send one round for every idle request, then receive
             * **exactly one** set of logits, claim it by request_id, advance that
             * request, and it gets to send again on the very next pass. In steady
             * state stage 0 never idles. */
            for (int i = 0; i < n_active; i++) {
                if (active[i]->await_logits != 0) continue;   /* in flight, or awaiting cleanup */
                if (coord_req_step_send(active[i], &xctx) != 0)
                    active[i]->await_logits = -1;             /* -1 = time to clean up */
            }
            int n_await = 0;
            for (int i = 0; i < n_active; i++) if (active[i]->await_logits == 1) n_await++;
            if (n_await > 0) {
                uint32_t out_tok = 0;
                uint64_t got_req = 0;
                if (coord_round_recv(ws, n, lbuf, logits_payload, &out_tok, &got_req) != 0) {
                    /* With nothing received we cannot tell whose it was, so every
                     * in-flight request has to be abandoned. */
                    for (int i = 0; i < n_active; i++)
                        if (active[i]->await_logits == 1) {
                            active[i]->decode_failed = 1;
                            active[i]->await_logits = -1;
                        }
                } else {
                    int hit = -1;
                    for (int i = 0; i < n_active; i++)
                        if (active[i]->await_logits == 1 && active[i]->step_req_id == got_req) {
                            hit = i; break;
                        }
                    if (hit < 0) {
                        /* Unclaimed means we do not know whose logits these are.
                         * Guessing is out of the question: guess wrong and A's
                         * token is appended to B's sequence, producing
                         * **silently** wrong output. */
                        fprintf(stderr, "coord: LOGITS req_id %llu unclaimed; abandoning in-flight requests\n",
                                (unsigned long long)got_req);
                        for (int i = 0; i < n_active; i++)
                            if (active[i]->await_logits == 1) {
                                active[i]->decode_failed = 1;
                                active[i]->await_logits = -1;
                            }
                    } else {
                        coord_req_apply_logits(active[hit], out_tok);
                    }
                }
            }
            /* --- Clean up and compact in place (preserving relative order) --- */
            int w = 0;
            for (int i = 0; i < n_active; i++) {
                coord_req *rq = active[i];
                if (rq->await_logits == -1) {
                    coord_req_finish(rq, &xctx);
                    close(rq->conn_fd);
                    COORD_ACCOUNT(rq->admit_ms, rq->queued_ms);
                    free(rq);
                } else {
                    active[w++] = rq;
                }
            }
            n_active = w;
        }
serve_done:
        while (n_active > 0) {                 /* shutting down: drain what is in flight */
            coord_req *rq = active[--n_active];
            coord_req_finish(rq, &xctx);
            close(rq->conn_fd);
            free(rq);
        }
        #undef COORD_ACCOUNT
        if (acc_ok) {
            pthread_mutex_lock(&g_intake.mu);
            g_intake.stop = 1;
            pthread_cond_broadcast(&g_intake.cv);
            pthread_mutex_unlock(&g_intake.mu);
        }
        close(api_lfd);
    }

    free(lbuf);
    if (coord_engine) ds4_engine_close(coord_engine);
    if (coord_xtok) ds4x_tok_free(coord_xtok);
    for (int i = 0; i < n; i++) close(ws[i].fd);
    close(lfd);
    fprintf(stderr, "\ncoord: shutting down.\n");
    return 0;
}
