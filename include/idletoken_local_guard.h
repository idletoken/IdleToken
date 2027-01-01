/* End the whole adapter group on abrupt coordinator death, including during
 * model preparation. A single, close-on-exec writer belongs to the coordinator.
 * The group member watching for EOF keeps the group id pinned until it exits.
 * No process name, pid file or periodically sampled pid authorizes a signal. */
#ifndef IDLETOKEN_LOCAL_GUARD_H
#define IDLETOKEN_LOCAL_GUARD_H
#ifndef _WIN32

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/types.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/syscall.h>
#endif

typedef struct {
    int reader, writer, limit;
} idletoken_local_guard;
#define IDLETOKEN_LOCAL_GUARD_INIT { -1, -1, 0 }

static inline void idletoken_guard_close(idletoken_local_guard *g) {
    if (g->reader > STDERR_FILENO) close(g->reader);
    if (g->writer > STDERR_FILENO) close(g->writer);
    g->reader = g->writer = -1;
    g->limit = 0;
}

static inline int idletoken_guard_open(idletoken_local_guard *g) {
    struct rlimit limits;
    int fds[2];
    if (g->reader != -1 || g->writer != -1 || getrlimit(RLIMIT_NOFILE, &limits) ||
        limits.rlim_cur == RLIM_INFINITY || limits.rlim_cur > INT_MAX) return -1;
#if defined(__linux__) && defined(_GNU_SOURCE)
    if (pipe2(fds, O_CLOEXEC)) return -1;
#else
    if (pipe(fds)) return -1;
#endif
    for (int i = 0; i < 2; i++) {
        if (fds[i] <= STDERR_FILENO) {
            int higher = fcntl(fds[i], F_DUPFD, STDERR_FILENO + 1);
            if (higher < 0) goto fail;
            close(fds[i]);
            fds[i] = higher;
        }
        if (fcntl(fds[i], F_SETFD, FD_CLOEXEC) < 0) goto fail;
    }
    g->reader = fds[0];
    g->writer = fds[1];
    g->limit = (int)limits.rlim_cur;
    return 0;
fail:
    close(fds[0]);
    close(fds[1]);
    return -1;
}

static inline void idletoken_guard_parent(idletoken_local_guard *g, pid_t child) {
    if (g->reader > STDERR_FILENO) close(g->reader);
    g->reader = -1;
    if (child < 1) idletoken_guard_close(g);
}

/* Only call immediately after fork + setpgid(0,0), before exec. On error
 * the caller must _exit without launching an interpreter or native program. */
static inline int idletoken_guard_arm(idletoken_local_guard *g, pid_t owner) {
    const pid_t leader = getpid();
    if (leader <= 1 || owner <= 1 || getppid() != owner || getpgrp() != leader ||
        g->reader <= STDERR_FILENO || g->writer <= STDERR_FILENO) return -1;
    if (close(g->writer)) return -1;
    g->writer = -1;
    pid_t watcher = fork();
    if (watcher != 0) {
        close(g->reader);
        g->reader = -1;
        return watcher > 0 && getppid() == owner ? 0 : -1;
    }

    /* Block inherited handlers. A concurrent SIGTERM to the group during
     * shutdown must not disable the last-resort kill on a second failure. */
    sigset_t blocked;
    int ok = !sigfillset(&blocked) && !sigprocmask(SIG_BLOCK, &blocked, NULL) &&
             dup2(g->reader, STDIN_FILENO) == STDIN_FILENO;
#if defined(__linux__) && defined(_GNU_SOURCE) && defined(SYS_close_range)
    if (syscall(SYS_close_range, 1U, UINT_MAX, 0U) != 0)
#endif
    {
        for (int fd = 1; fd < g->limit; ++fd) {
            while (close(fd) && errno == EINTR) {}
        }
    }
    if (ok) {
        char c;
        while (read(STDIN_FILENO, &c, 1) < 0 && errno == EINTR) {}
    }
    if (getpgrp() == leader && getpid() != leader) kill(-leader, SIGKILL);
    _exit(125);
}
#endif
#endif
