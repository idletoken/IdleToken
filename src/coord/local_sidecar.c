/* Curated process host. It has exactly one local child, no discovery and no
 * retry loop. The desktop scheduler owns retries after a new resource probe. */
#include "local_sidecar.h"
#include "idletoken_local_net.h"
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#include <winsock2.h>
#include <windows.h>
#include <io.h>
#include "idletoken_local_job.h"
#include <wchar.h>
#include "win_utf8.h"
#else
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include "idletoken_local_guard.h"
#ifdef __linux__
#include <sys/prctl.h>
#endif
#endif

struct idletoken_llama {
    idletoken_local_package local;
    uint32_t ctx_size;
    long long pid;
};
#include "local_transport.inc"

static idletoken_llama child;
static char endpoint[40];
static int vision;
static unsigned app_features;
static volatile sig_atomic_t stopping;
static pthread_mutex_t control_mu = PTHREAD_MUTEX_INITIALIZER;
static int desktop_stop;
static const char *const allowed[] = {
    "APPDATA", "CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES", "DO_NOT_TRACK",
    "HF_DATASETS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "HF_HUB_OFFLINE", "HOME",
    "IDLETOKEN_APP_CAPS", "IDLETOKEN_COMPONENT", "IDLETOKEN_COMPONENT_ROOT", "IDLETOKEN_DISTRIBUTION",
    "IDLETOKEN_DISTRIBUTION_OFFLINE", "IDLETOKEN_LOCAL_REQUEST", "IDLETOKEN_LOCAL_REVIEW",
    "IDLETOKEN_LOCAL_TRIAL",
    "IDLETOKEN_MODEL_SNAPSHOT", "IDLETOKEN_PLAN_CACHE", "IDLETOKEN_PROFILE",
    "IDLETOKEN_RUNTIME_SNAPSHOT", "LANG", "LC_ALL", "LOCALAPPDATA", "NO_PROXY",
    "NUMBER_OF_PROCESSORS", "PATH", "SYSTEMDRIVE", "SYSTEMROOT",
    "TEMP", "TMP", "TMPDIR", "TRANSFORMERS_OFFLINE", "USERPROFILE", "WINDIR", NULL
};

void local_request_stop(void) { stopping = 1; }
/* A single fixed-size frame on an inherited anonymous pipe. The desktop
 * never uses a loopback request or a process ID to ask the service to stop. */
static void *control_reader(void *unused) {
    (void)unused;
    static const char stop[] = "service-stop-v1\n";
    char frame[sizeof(stop) - 1];
    size_t offset = 0;
    while (offset < sizeof frame) {
#ifdef _WIN32
        int n = _read(0, frame + offset, (unsigned)(sizeof frame - offset));
#else
        ssize_t n = read(STDIN_FILENO, frame + offset, sizeof frame - offset);
#endif
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return NULL;
        offset += (size_t)n;
    }
    if (!memcmp(frame, stop, sizeof frame)) {
        pthread_mutex_lock(&control_mu);
        if (!stopping) desktop_stop = 1;
        local_request_stop();
        pthread_mutex_unlock(&control_mu);
    }
    return NULL;
}

static int start_control(void) {
    const char *control = getenv("IDLETOKEN_DESKTOP_CONTROL");
    if (!control || strcmp(control, "1")) return 0;
    pthread_t reader;
    if (pthread_create(&reader, NULL, control_reader, NULL) != 0) return -1;
    pthread_detach(reader);
    return 0;
}
void local_nap(int ms) { llama_sleep_ms(ms); }
long long local_now_ms(void) { return llama_now_ms(); }
const char *local_child_endpoint(void) { return endpoint; }
int local_child_vision(void) { return vision; }
/* Written once on the successful startup probe, before request workers. */
unsigned local_child_app_features(void) { return app_features; }

#ifdef _WIN32
static HANDLE process, job;
static int child_review_changed(void) {
    DWORD status = STILL_ACTIVE;
    return process && WaitForSingleObject(process, 0) == WAIT_OBJECT_0 &&
           GetExitCodeProcess(process, &status) && status == IDLETOKEN_LOCAL_REVIEW_CHANGED;
}
int local_parent_live(void) {
    return !stopping && idletoken_desktop_parent_live();
}
int local_child_live(void) {
    return process && WaitForSingleObject(process, 0) == WAIT_TIMEOUT;
}
static int close_adapter(int checked) {
    int ok = checked && job && local_child_live() && TerminateJobObject(job, 0);
    if (job && !CloseHandle(job)) ok = 0;
    if (process) {
        DWORD status = STILL_ACTIVE;
        if (WaitForSingleObject(process, 4000) != WAIT_OBJECT_0 ||
            !GetExitCodeProcess(process, &status) || status != 0) ok = 0;
        if (!CloseHandle(process)) ok = 0;
    }
    job = process = NULL;
    return ok;
}
static int launch(const char *const argv[]) {
    /* All paths arrive as UTF-8. Refuse a quoted value or a trailing backslash
     * which would swallow the command line delimiter. No shell is involved. */
    size_t used = 0, offset = 0;
    char *cmd = calloc(32768, 1);
    wchar_t *env = calloc(32768, sizeof *env), *wide = NULL, *exe = NULL;
    int rc = -1;
    if (!cmd || !env) goto done;
    for (size_t i = 0; argv[i]; i++) {
        size_t len = strlen(argv[i]);
        if (!len || strchr(argv[i], '"') || argv[i][len - 1] == '\\' ||
            used + len + 4 >= 32768) goto done;
        used += snprintf(cmd + used, 32768 - used, "%s\"%s\"", i ? " " : "", argv[i]);
    }
    for (size_t i = 0; allowed[i]; i++) {
        const char *value = getenv(allowed[i]);
        if (!value) continue;
        wchar_t *w = idletoken_win_utf8_to_wide(value);
        if (!w) goto done;
        size_t len = strlen(allowed[i]) + 1 + wcslen(w);
        if (offset + len + 2 >= 32768) { free(w); goto done; }
        for (const char *c = allowed[i]; *c; ++c) env[offset++] = (unsigned char)*c;
        env[offset++] = L'=';
        memcpy(env + offset, w, (wcslen(w) + 1) * sizeof *w);
        offset += wcslen(w) + 1;
        free(w);
    }
    wide = idletoken_win_utf8_to_wide(cmd);
    exe = idletoken_win_utf8_to_wide(argv[0]);
    if (!wide || !exe || !(job = CreateJobObjectW(NULL, NULL))) goto done;
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits = {0};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof limits))
        goto done;
    STARTUPINFOW si = {0};
    PROCESS_INFORMATION pi = {0};
    si.cb = sizeof si;
    if (!idletoken_spawn_local_job(job, exe, wide, env, &si, &pi)) {
        fprintf(stderr, "idletoken-coord: Windows 10+ supervised process job required (winerr %lu)\n",
                (unsigned long)GetLastError());
        goto done;
    }
    process = pi.hProcess;
    child.pid = pi.dwProcessId;
    rc = 0;
    CloseHandle(pi.hThread);
done:
    free(cmd); free(wide); free(exe); free(env);
    return rc;
}
#else
static idletoken_local_guard guard = IDLETOKEN_LOCAL_GUARD_INIT;
static int child_review_changed(void) {
    if (child.pid <= 1) return 0;
    siginfo_t info = {0};
    int result;
    do result = waitid(P_PID, (id_t)child.pid, &info, WEXITED | WNOHANG | WNOWAIT);
    while (result < 0 && errno == EINTR);
    return !result && info.si_pid == (pid_t)child.pid && info.si_code == CLD_EXITED &&
           info.si_status == IDLETOKEN_LOCAL_REVIEW_CHANGED;
}
int local_parent_live(void) {
    if (stopping) return 0;
    if (!getenv("IDLETOKEN_DIE_WITH_PARENT")) return 1;
    const char *owner = getenv("IDLETOKEN_PARENT_PID");
    return getppid() > 1 && owner && *owner && strspn(owner, "0123456789") == strlen(owner) &&
           getppid() == strtol(owner, NULL, 10);
}
int local_child_live(void) {
    if (child.pid <= 1) return 0;
    /* Pin the child's PID until every signal has been sent. */
    siginfo_t info = {0};
    int result;
    do result = waitid(P_PID, (id_t)child.pid, &info, WEXITED | WNOHANG | WNOWAIT);
    while (result < 0 && errno == EINTR);
    return result == 0 && info.si_pid == 0;
}
static int close_adapter(int checked) {
    const pid_t pid = (pid_t)child.pid;
    int ok = 0;
    if (pid > 1 && local_child_live()) {
        if (getpgid(pid) == pid) ok = kill(-pid, SIGTERM) == 0 && checked;
        else kill(pid, SIGTERM);
        for (int i = 0; i < 40 && local_child_live(); ++i)
            llama_sleep_ms(50);
        if (local_child_live()) ok = 0;
    }
    idletoken_guard_close(&guard);
    if (pid > 1) {
        if (getpgid(pid) == pid) kill(-pid, SIGKILL);
        if (local_child_live()) kill(pid, SIGKILL);
        int status = 0;
        pid_t waited;
        do waited = waitpid(pid, &status, 0); while (waited < 0 && errno == EINTR);
        if (waited != pid || !((WIFEXITED(status) && WEXITSTATUS(status) == 0) ||
            (WIFSIGNALED(status) && WTERMSIG(status) == SIGTERM))) ok = 0;
    }
    child.pid = 0;
    return ok;
}
static int launch(const char *const argv[]) {
    char *env[sizeof allowed / sizeof *allowed] = {0};
    size_t used = 0;
    pid_t pid = -1;
    const pid_t owner = getpid();
    for (size_t i = 0; allowed[i]; ++i) {
        const char *value = getenv(allowed[i]);
        if (!value) continue;
        size_t len = strlen(allowed[i]) + strlen(value) + 2;
        if (!(env[used] = malloc(len))) goto done;
        snprintf(env[used++], len, "%s=%s", allowed[i], value);
    }
    if (idletoken_guard_open(&guard) != 0) goto done;
    pid = fork();
    if (pid == 0) {
        if (setpgid(0, 0) != 0 || idletoken_guard_arm(&guard, owner) != 0) _exit(126);
#ifdef __linux__
        if (prctl(PR_SET_PDEATHSIG, SIGKILL) != 0) _exit(126);
#endif
        if (getppid() != owner) _exit(126);
        signal(SIGTERM, SIG_DFL);
        signal(SIGINT, SIG_DFL);
        int nullfd = open("/dev/null", O_RDWR);
        if (nullfd < 0 || dup2(nullfd, STDIN_FILENO) < 0 ||
            dup2(nullfd, STDOUT_FILENO) < 0 || dup2(nullfd, STDERR_FILENO) < 0) _exit(126);
        if (nullfd > STDERR_FILENO) close(nullfd);
        execve(argv[0], (char *const *)argv, env);
        _exit(127);
    }
    idletoken_guard_parent(&guard, pid);
    if (pid > 1) {
        child.pid = pid;
        setpgid(pid, pid);
    }
done:
    for (size_t i = 0; i < used; ++i) free(env[i]);
    return pid > 1 ? 0 : -1;
}
#endif

void local_child_close(void) { (void)close_adapter(0); }

int local_child_close_checked(void) {
    const char *opt = getenv("IDLETOKEN_APP_EXIT_RECEIPT");
    pthread_mutex_lock(&control_mu);
    const int checked = desktop_stop && opt && !strcmp(opt, "1");
    pthread_mutex_unlock(&control_mu);
    return close_adapter(checked);
}

int local_child_open(const idletoken_local_package *p, const char *bin,
                     const char *weights, unsigned port, uint32_t ctx) {
    char portstr[12], ctxstr[16];
    snprintf(portstr, sizeof portstr, "%u", port);
    snprintf(ctxstr, sizeof ctxstr, "%u", (unsigned)ctx);
    snprintf(endpoint, sizeof endpoint, "127.0.0.1:%u", port);
    child.local = *p;
    child.ctx_size = ctx;
    const char *argv[] = {bin, "-I", "-B", "-X", "utf8", p->entry, p->key, p->model,
        p->quant, weights, portstr, ctxstr, p->vram, p->ram, p->unified, p->cc,
        p->vram_total, p->ram_total, p->max_vram_mb, p->max_ram_mb, p->disk_avail, NULL};
    const char *native[] = {bin, "-I", "-B", "-X", "utf8", p->entry,
                            "--start-v2", weights, portstr, NULL};
    if (!local_parent_live() || launch(p->target[0] ? native : argv) != 0) goto failed;
    fprintf(stderr, "idletoken-coord: spawned local adapter (pid %lld)\n", child.pid);
    while (local_parent_live() && local_child_live()) {
        llama_health_diag diag;
        if (llama_health_probe(endpoint, &diag, &child)) {
            if (!local_child_live()) break;
            vision = diag.vision;
            app_features = diag.app_features;
            if (start_control()) break;
            return 0;
        }
        if (diag.status == 500 || diag.status == 200) break;
        llama_sleep_ms(150);
    }
failed:
    if (p->review_sha256[0] && child_review_changed()) {
        local_child_close();
        return IDLETOKEN_LOCAL_REVIEW_CHANGED;
    }
    local_child_close();
    fprintf(stderr, "idletoken-coord: refuse: [LOCAL_NOT_READY] local backend failed readiness\n");
    return 3;
}
