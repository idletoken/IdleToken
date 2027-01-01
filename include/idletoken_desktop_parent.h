#ifndef IDLETOKEN_DESKTOP_PARENT_H
#define IDLETOKEN_DESKTOP_PARENT_H
/* Launched desktop processes are bound to this invocation of the shell. The
 * caller opts in; standalone command-line and managed enterprise jobs retain
 * their own lifetime. Never signal a numeric PID obtained from an environment
 * variable. Only the current process, with the kernel-reported parent, exits. */
#if defined(__APPLE__) || defined(__linux__)
#include <errno.h>
#include <limits.h>
#include <signal.h>
#include <stdlib.h>
#include <unistd.h>
#ifdef __APPLE__
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <sys/event.h>
#include <sys/time.h>
#else
#include <sys/prctl.h>
#endif

#ifdef __APPLE__
static void *idletoken_watch_desktop_parent(void *argument) {
    const int queue = (int)(intptr_t)argument;
    struct kevent event;
    int rc;
    do rc = kevent(queue, NULL, 0, &event, 1, NULL);
    while (rc < 0 && errno == EINTR);
    close(queue);
    /* Try the regular stop handler first. A coordinator blocked in I/O
     * must also release its adapter guard and socket within a fixed bound. */
    kill(getpid(), SIGTERM);
    sleep(3);
    _exit(0);
}
#endif

static inline int idletoken_bind_desktop_parent(void) {
    if (!getenv("IDLETOKEN_DIE_WITH_PARENT")) return 0;
    const pid_t owner = getppid();
    const char *expected = getenv("IDLETOKEN_PARENT_PID");
    if (owner <= 1) return -1;
    if (expected) {
        char *end = NULL;
        long pid = strtol(expected, &end, 10);
        if (!*expected || *end || pid <= 1 || pid > INT_MAX || pid != owner) return -1;
    }
#ifdef __linux__
    if (prctl(PR_SET_PDEATHSIG, SIGKILL) != 0) return -1;
#else
    struct kevent change;
    pthread_t thread;
    int queue = kqueue();
    if (queue < 0) return -1;
    EV_SET(&change, (uintptr_t)owner, EVFILT_PROC, EV_ADD | EV_ONESHOT, NOTE_EXIT, 0, NULL);
    if (fcntl(queue, F_SETFD, FD_CLOEXEC) < 0 ||
        kevent(queue, &change, 1, NULL, 0, NULL) != 0 ||
        pthread_create(&thread, NULL, idletoken_watch_desktop_parent, (void *)(intptr_t)queue) != 0) {
        close(queue);
        return -1;
    }
    pthread_detach(thread);
#endif
    /* Close the exit-before-registration race without guessing from PID
     * existence (the numeric PID might already belong to another process). */
    return getppid() == owner ? 0 : -1;
}
#endif
#endif
