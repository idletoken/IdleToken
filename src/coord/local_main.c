/* IdleToken local-only coordinator. The desktop application and the offline
 * compute host start this executable with a pinned, already reviewed plan.
 * There is no secondary listener. The adapter is also loopback-only. */
#include "idletoken_local_arguments.h"
#include "idletoken_local_backend.h"
#include "idletoken_local_http.h"
#include "idletoken_local_identity.h"
#include "idletoken_local_session.h"
#include "idletoken_local_net.h"
#include "idletoken_apiconv.h"
#if defined(__linux__) || defined(__APPLE__)
#include "idletoken_desktop_parent.h"
#endif
#include "local_sidecar.h"

#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <process.h>
#include "win_utf8.h"
#else
#include <unistd.h>
#endif

static idletoken_local_package g_local_package;
static int g_local_api_port, g_max_decode;
static unsigned ctx_size;
static const char *token;

static struct {
    uint64_t requests, in_tokens, out_tokens, cache_hits, cached_tokens;
    long long started_at, last_request_at;
    double last_tok_per_s, last_prefill_tok_per_s, service_ms_ewma, ttft_ms_ewma;
    uint64_t last_integrated;
    unsigned integrated_features;
} g_stats;
static pthread_mutex_t g_stats_mu = PTHREAD_MUTEX_INITIALIZER;

typedef struct { const char *id; } model_view;
static const model_view *coord_model(void) {
    static const model_view current = {g_local_package.model};
    return &current;
}
static void idletoken_secure_zero(void *p, size_t n) {
    volatile unsigned char *cursor = p;
    while (n--) *cursor++ = 0;
}
static long long now_ms(void) { return local_now_ms(); }

#include "local_apps.h"
#include "local_output.h"
#include "local_json.inc"
#include "local_models.inc"
#include "local_auth.inc"
#include "local_stream.inc"
#include "local_request.inc"

typedef struct {
    struct { int app; } record;
    uint64_t id;
    unsigned dependencies;
    int partial_reply;
} act_job;

static int llama_gate_ready(int fd) {
    if (local_parent_live()) return 0;
    llama_error_json(fd, 503, "api_error", "local service stopping");
    return -1;
}
static int llama_prompt_token_count(int fd, act_job *job,
                                    const char *body, size_t length,
                                    int *bad, char *err, size_t cap) {
    (void)job;
    *bad = 0;
    idletoken_llama_conn conn;
    if (idletoken_llama_http_open_relay(local_child_endpoint(), "POST", "/tokenize",
                                         body, length, 30000, fd, &conn)) {
        snprintf(err, cap, "local tokenizer unavailable");
        return conn.cancelled ? -2 : -1;
    }
    size_t n = 0;
    char *reply = idletoken_llama_http_read_all(&conn, &n, 16u << 20);
    int count = -1;
    if (reply && conn.status == 200) {
        count = llama_tokens_count(reply, n);
        if (count < 0 && local_child_vision()) {
            int total = coord_json_top_int(reply, n, "input_tokens", -1);
            if (total > 0 && total < INT_MAX) count = total;
        }
    }
    if (count < 0) {
        *bad = conn.status >= 400 && conn.status < 500;
        snprintf(err, cap, "model tokenization failed (HTTP %d)", conn.status);
    }
    idletoken_llama_http_close(&conn);
    free(reply);
    return conn.cancelled ? -2 : count;
}
static int llama_open_chat(const act_job *job, int fd, const char *body, size_t len,
                           idletoken_llama_conn *c) {
    (void)job;
    return idletoken_llama_http_open_relay(local_child_endpoint(), "POST",
        IDLETOKEN_PATH_OPENAI, body, len, 0, fd, c);
}
static void local_result(act_job *job, int in, int out, int delivered, int usable) {
    if (job->record.app < ACT_CLAUDE || !delivered || !usable || job->partial_reply ||
        in <= 0 || out <= 0) return;
    const idletoken_local_package *p = &g_local_package;
    if (job->dependencies & ~act_supported(local_child_app_features(),
            p->target[0] ? p->features : NULL, p->program_sha256[0])) return;
    pthread_mutex_lock(&g_stats_mu);
    g_stats.last_integrated = job->id;
    const unsigned previous = g_stats.integrated_features;
    g_stats.integrated_features |= job->dependencies;
    pthread_mutex_unlock(&g_stats_mu);
    act_restrict_recovery(previous, job->dependencies);
}
#include "local_usage.inc"
#include "local_response.inc"

/* One inference slot. Cancellable queue entries live on the owning thread's
 * stack until they are removed under the mutex. Stats and health are separate
 * from the inference queue, including while a long prefill runs. */
enum { MAX_QUEUED = 14, MAX_CLIENTS = MAX_QUEUED + 6 };
typedef struct link { struct link *next; } waiting;
static pthread_mutex_t gate = PTHREAD_MUTEX_INITIALIZER;
static waiting *head;
static int clients, queued, running;
static uint64_t sequence;

static int admit(int fd, act_job *job) {
    waiting entry = {0};
    pthread_mutex_lock(&gate);
    if (queued >= MAX_QUEUED) {
        pthread_mutex_unlock(&gate);
        llama_error_json(fd, 429, "rate_limit_error", "local queue full");
        return 0;
    }
    waiting **tail = &head;
    while (*tail) tail = &(*tail)->next;
    *tail = &entry;
    queued++;
    for (;;) {
        if (!local_parent_live() || idletoken_peer_closed(fd)) {
            waiting **p = &head;
            while (*p != &entry) p = &(*p)->next;
            *p = entry.next;
            queued--;
            pthread_mutex_unlock(&gate);
            return 0;
        }
        if (!running && head == &entry) break;
        pthread_mutex_unlock(&gate);
        local_nap(40);
        pthread_mutex_lock(&gate);
    }
    head = entry.next;
    queued--;
    running = 1;
    job->id = ++sequence;
    pthread_mutex_unlock(&gate);
    return 1;
}

static void run_chat(int conn_fd, const idletoken_http_req *req, int is_anthropic, act_job *job) {
    int want_stream = extract_bool_field((const char *)req->body, req->body_len, "stream", 0);
#include "local_prepare.inc"
    int bad = 0;
    char reason[256];
    int count = llama_prompt_token_count(conn_fd, job, up, uplen, &bad, reason, sizeof reason);
    if (count == -1) llama_error_json(conn_fd, bad ? 400 : 503, "api_error", reason);
    if (count >= 0 && !idletoken_peer_closed(conn_fd)) {
        if (want_stream)
            llama_chat_stream(conn_fd, is_anthropic, up, uplen, count, job->id, now_ms(), job);
        else
            llama_chat_nonstream(conn_fd, is_anthropic, up, uplen, count, job->id, now_ms(), job);
    }
    idletoken_secure_zero(up, uplen);
    free(up);
}

static void stats(int fd) {
    const idletoken_local_package *p = &g_local_package;
    const int vision = local_child_vision();
    const char *features = p->target[0] ? p->features : p->program_sha256[0] ? "[\"text\"]" :
        act_builtin_features(local_child_app_features());
    pthread_mutex_lock(&gate);
    int active = running, depth = queued;
    pthread_mutex_unlock(&gate);
    char body[4096];
    pthread_mutex_lock(&g_stats_mu);
    int len = snprintf(body, sizeof body,
        "{\"status\":\"ok\",\"engine\":\"local\",\"engine_state\":\"ready\",\"engine_restarts\":0,"
        "\"model\":\"%s\",\"model_label\":\"%s\",\"quant\":\"%s\",\"package_key\":\"%s\","
        "\"ctx_size\":%u,\"ctx_now\":%u,\"vision\":%s,\"features\":%s,"
        "\"pid\":%lld,\"instance_id\":\"%s\",\"api_port\":%d,\"cluster_size\":0,\"seq_slots\":1,"
        "\"queue_depth\":%d,\"local_waiting\":%d,\"local_running\":%d,\"requests\":%llu,"
        "\"input_tokens\":%llu,\"output_tokens\":%llu,\"cache_hits\":%llu,\"cached_tokens\":%llu,"
        "\"last_tok_per_s\":%.9g,\"last_prefill_tok_per_s\":%.9g,\"uptime_s\":%lld,"
        "\"last_integrated_request\":%llu,\"integrated_tools\":%s,\"integrated_vision\":%s,"
        "\"integrated_structured\":%s}",
        p->model, p->model, p->quant, p->key, ctx_size, ctx_size,
        vision ? "true" : "false", features, (long long)getpid(), idletoken_local_instance(),
        g_local_api_port, depth, depth, active, (unsigned long long)g_stats.requests,
        (unsigned long long)g_stats.in_tokens, (unsigned long long)g_stats.out_tokens,
        (unsigned long long)g_stats.cache_hits, (unsigned long long)g_stats.cached_tokens,
        g_stats.last_tok_per_s, g_stats.last_prefill_tok_per_s, (long long)time(NULL) - g_stats.started_at,
        (unsigned long long)g_stats.last_integrated,
        (g_stats.integrated_features & ACT_TOOLS) ? "true" : "false",
        (g_stats.integrated_features & ACT_VISION) ? "true" : "false",
        (g_stats.integrated_features & ACT_STRUCTURED) ? "true" : "false");
    pthread_mutex_unlock(&g_stats_mu);
    if (len > 0 && (size_t)len < sizeof body) idletoken_http_send_json(fd, 200, body, (size_t)len);
    else idletoken_http_send_error(fd, 500, "stats unavailable");
}

static void handle(int fd, idletoken_http_req *req) {
    char origin[2];
    if (idletoken_http_header_get(req, "Origin", origin, sizeof origin) == 0) {
        llama_error_json(fd, 403, "permission_error", "browser requests are not allowed");
        return;
    }
    idletoken_http_path_strip_query(req->path);
    int get = !strcmp(req->method, "GET");
    if (get && (!strcmp(req->path, "/health") || !strcmp(req->path, IDLETOKEN_PATH_STATS))) {
        stats(fd);
        return;
    }
    if (!api_token_ok(req, token)) {
        llama_error_json(fd, 401, "authentication_error", "missing or invalid API token");
        return;
    }
    if (get && !strcmp(req->path, IDLETOKEN_PATH_PRIVACY)) {
        static const char policy[] = "{\"shared_mode\":false,\"overflow_enabled\":false,"
                                     "\"prompt_excerpt_logging\":\"off\"}";
        idletoken_http_send_json(fd, 200, policy, sizeof policy - 1);
        return;
    }
    const char *path;
    const int app = act_path(req, &path);
    if (get && !strcmp(path, IDLETOKEN_PATH_MODELS)) {
        char body[1024];
        int len = app >= ACT_CLAUDE ?
            local_models(body, sizeof body, ctx_size, 1, local_child_endpoint()) :
            snprintf(body, sizeof body,
                "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\","
                "\"created\":%lld,\"owned_by\":\"idletoken\"}]}", coord_model()->id, g_stats.started_at);
        if (len > 0 && (size_t)len < sizeof body) idletoken_http_send_json(fd, 200, body, len);
        else idletoken_http_send_error(fd, 500, "model unavailable");
        return;
    }
    int count = !strcmp(path, IDLETOKEN_PATH_COUNT_TOK);
    int anth = !strcmp(path, IDLETOKEN_PATH_ANTHROPIC);
    if (strcmp(req->method, "POST") || (!count && !anth && strcmp(path, IDLETOKEN_PATH_OPENAI))) {
        idletoken_http_send_error(fd, 404, "unknown local route");
        return;
    }
    if (!req->body || !req->body_len || memchr(req->body, 0, req->body_len)) {
        idletoken_http_send_error(fd, 400, "expected JSON");
        return;
    }
    if (app >= ACT_CLAUDE) {
        const char *model = NULL;
        size_t len = 0;
        if (idletoken_json_obj_str((const char *)req->body, req->body_len, "model", &model, &len) ||
            !((len == strlen(coord_model()->id) && !memcmp(model, coord_model()->id, len)) ||
              (len == sizeof("idletoken-local") - 1 && !memcmp(model, "idletoken-local", len)))) {
            llama_error_json(fd, 400, "invalid_request_error", "use idletoken-local or the loaded model id");
            return;
        }
    }
    if (!count && !local_reply_limit(req, anth)) {
        llama_error_json(fd, 400, "invalid_request_error", "expected a JSON object with at most one valid reply limit");
        return;
    }
    act_job job = {{act_internal(req) ? ACT_INTERNAL : app}, 0, 0, 0};
    if (!admit(fd, &job)) return;
    if (count) llama_count_tokens_route(fd, req);
    else run_chat(fd, req, anth, &job);
    pthread_mutex_lock(&gate);
    running = 0;
    pthread_mutex_unlock(&gate);
}

static void *request_worker(void *input) {
    int fd = (int)(intptr_t)input;
    idletoken_http_req req = {0};
    if (!idletoken_set_recv_timeout(fd, 15000) && !idletoken_http_read_request(fd, &req)) {
        handle(fd, &req);
        idletoken_secure_zero(req.body, req.body_len);
        free(req.body);
        idletoken_secure_zero(&req, sizeof req);
    } else {
        idletoken_http_send_error(fd, errno == EMSGSIZE ? 413 : 400, "invalid local request");
        idletoken_http_finish_rejection(fd, 100);
    }
    idletoken_close_fd(fd);
    pthread_mutex_lock(&gate);
    clients--;
    pthread_mutex_unlock(&gate);
    return NULL;
}

static int serve(const char *address) {
    int port = 0;
    int listener = idletoken_listen_tcp_owned(address, &port);
    if (listener < 0 || port != g_local_api_port) {
        fprintf(stderr, "idletoken-coord: refuse: [PORT_IN_USE] local port unavailable\n");
        return 3;
    }
    g_stats.started_at = (long long)time(NULL);
    while (local_parent_live() && local_child_live()) {
        int fd = idletoken_accept_tcp_timeout(listener, 250);
        if (fd == -2 || (fd < 0 && errno == EINTR)) continue;
        if (fd < 0) break;
        /* The adapter may have disappeared while accept was blocked. */
        if (!local_parent_live() || !local_child_live()) {
            idletoken_close_fd(fd);
            break;
        }
        pthread_t worker;
        pthread_mutex_lock(&gate);
        if (clients < MAX_CLIENTS && !pthread_create(&worker, NULL, request_worker, (void *)(intptr_t)fd)) {
            ++clients;
            pthread_detach(worker);
        } else {
            idletoken_http_send_error(fd, 429, "local queue full");
            idletoken_close_fd(fd);
        }
        pthread_mutex_unlock(&gate);
    }
    idletoken_close_fd(listener);
    return local_parent_live() ? 3 : 0;
}
static volatile sig_atomic_t interrupted;
static void stop_handler(int sig) { (void)sig; interrupted = 1; local_request_stop(); }

#ifdef _WIN32
int idletoken_app_main(int argc, char **argv) {
    if (!idletoken_win_init_locale() || !idletoken_win_init_paths()) return 3;
    idletoken_die_with_parent();
#else
int main(int argc, char **argv) {
    signal(SIGPIPE, SIG_IGN);
#endif
    signal(SIGTERM, stop_handler);
    signal(SIGINT, stop_handler);
#if defined(__linux__) || defined(__APPLE__)
    /* A standalone probe never enters the service's parent-watch loop.
     * Bind only opted-in probes, before any potentially blocking driver I/O. */
    const char *watch_probe = getenv("IDLETOKEN_DIE_WITH_PARENT");
    if (argc > 1 && !strcmp(argv[1], "--probe-json") && watch_probe &&
        !strcmp(watch_probe, "1") && idletoken_bind_desktop_parent() != 0) return 3;
#endif
#include "local_probe.inc"
    const char *v[LA_COUNT] = {0};
    int http = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--http") && !http) { http = 1; continue; }
        enum local_argument k = local_launch_option(argv[i]);
        if (k == LA_COUNT || v[k] || ++i == argc || !*argv[i]) return 2;
        v[k] = argv[i];
    }
    if (!http) return 2;
    for (int i = 0; i <= LA_RAM; ++i) if (!v[i]) return 2;
    const char *local_shape = v[LA_SHAPE], *local_package = v[LA_PACKAGE], *local_entry = v[LA_ENTRY];
    const char *bin = v[LA_BIN], *weights = v[LA_MODEL], *model_id = v[LA_MODEL_ID], *quant = v[LA_QUANT];
    const char *api_bind = v[LA_API_BIND], *local_cc = v[LA_CC], *local_target = v[LA_TARGET];
    const char *local_program = v[LA_PROGRAM], *local_configuration = v[LA_CONFIG];
    long port = local_decimal(v[LA_ENGINE_PORT]), decode = local_decimal(v[LA_DECODE]);
    long max_vram_mb = local_decimal(v[LA_VRAM]), max_ram_mb = local_decimal(v[LA_RAM]);
    ctx_size = (unsigned)local_decimal(v[LA_CONTEXT]);
    token = getenv("IDLETOKEN_API_TOKEN");
    if (token && (strlen(token) > 4096 || strpbrk(token, "\r\n"))) return 2;
#include "local_shape.inc"
    if (strlen(local_entry) >= sizeof p->entry || strlen(local_package) >= sizeof p->key ||
        strspn(local_package, safe) != strlen(local_package) || strlen(quant) >= sizeof p->quant ||
        strspn(quant, safe) != strlen(quant) || ctx_size > shape[6] || decode < 0 ||
        max_vram_mb < 0 || max_ram_mb < 0 || port < 1024 || port > 65535 ||
        strncmp(api_bind, "127.0.0.1:", 10) || local_decimal(api_bind + 10) < 1 ||
        local_decimal(api_bind + 10) > 65535 || local_decimal(api_bind + 10) == port ||
        (ctx_size != 8192 && ctx_size != 16384 && ctx_size != 32768 && ctx_size != 65536 &&
         ctx_size != 131072 && ctx_size != 262144 && ctx_size != 409600 && ctx_size != 1048576)) {
        fprintf(stderr, "idletoken-coord: refuse: invalid local configuration\n");
        return 2;
    }
#include "local_budget.inc"
#include "local_limits.inc"
    g_max_decode = (int)decode;
    if (idletoken_local_session_lock()) {
        fprintf(stderr, "idletoken-coord: refuse: [DEPLOYMENT_BUSY] local session unavailable\n");
        return 3;
    }
    int startup = local_child_open(p, bin, weights, (unsigned)port, ctx_size);
    if (startup) return startup;
    int result = serve(api_bind);
    local_request_stop();
    const int closed = local_child_close_checked();
    if (result || !closed || interrupted) return result;
    /* Detached workers may still be releasing their client sockets. Only
     * collect responses already accepted by local_result under this mutex. */
    pthread_mutex_lock(&g_stats_mu);
    const int receipt = act_exit_receipt(!interrupted, closed, g_stats.last_integrated,
                                         g_stats.integrated_features);
    pthread_mutex_unlock(&g_stats_mu);
    return interrupted ? result : receipt;
}
