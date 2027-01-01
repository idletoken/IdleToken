/* IdleToken Windows platform shim: misc POSIX bits missing from MinGW-w64.
 * Force-included on Windows builds (gcc -include win_compat.h) so ds4's direct
 * sysconf() calls resolve. Implementation in win_compat.c. */
#ifndef IDLETOKEN_WIN_COMPAT_H
#define IDLETOKEN_WIN_COMPAT_H
#if defined(_WIN32) || defined(IDLETOKEN_WIN_PARENT_UNIT)
#include <stdint.h>

/* Keep this predicate free of Windows calls for negative-control tests on
 * the build host. A recycled numeric PID can never establish ownership. */
static inline int idletoken_parent_matches(const char *claim, uint32_t kernel_parent,
        uint32_t current, uint64_t parent_created, uint64_t current_created) {
    if (!claim || !*claim || *claim == '0' || kernel_parent <= 1 ||
        kernel_parent == current || !parent_created || parent_created >= current_created)
        return 0;
    uint64_t value = 0;
    for (const char *s = claim; *s; ++s) {
        if (*s < '0' || *s > '9') return 0;
        value = value * 10 + (unsigned)(*s - '0');
        if (value > UINT32_MAX) return 0;
    }
    return kernel_parent == value;
}
#endif
#ifdef _WIN32

#include <stddef.h>
#include <stdio.h>
#include <sys/types.h>   /* ssize_t */

/* 64-bit file sizes. MinGW's default `struct stat` carries a 32-bit st_size,
 * which silently wraps the 81 GB GGUF: 86,720,111,488 mod 2^32 = 820,765,568
 * — exactly the bogus size the worker preflight rejected on win-b. ds4.c
 * also sizes its model mmap with fstat(), so everything compiled behind this
 * shim must see 64-bit sizes. Include the real <sys/stat.h> FIRST so the
 * remap only rewrites consumer code, not the header's own declarations. */
#include <sys/stat.h>
#define stat  _stati64
#define fstat _fstati64

/* UTF-8 argv/environment and the startup path contract (win_utf8.c). This
 * header is force-included on Windows, so every translation unit gets the
 * UTF-8 getenv() and the wide-path helpers even where win_compat.h itself is
 * not otherwise needed. POSIX builds never see it. */
#include "win_utf8.h"

/* sysconf names ds4 uses. */
#define _SC_PAGESIZE         1
#define _SC_PAGE_SIZE        1
#define _SC_NPROCESSORS_ONLN 2
#define _SC_NPROCESSORS_CONF 2

/* fcntl: only the close-on-exec dance is used, which is a no-op on Windows. */
#define F_GETFD    1
#define F_SETFD    2
#define FD_CLOEXEC 1

#ifdef __cplusplus
extern "C" {
#endif

/* Opt-in parent-death (Windows PR_SET_PDEATHSIG analogue): exit when the
 * launching client dies. Reads IDLETOKEN_DIE_WITH_PARENT + IDLETOKEN_PARENT_PID;
 * no-op only when the former is unset. Both desktop builds bind the same
 * kernel-reported parent once, before loading any local package. */
void    idletoken_die_with_parent(void);
int     idletoken_desktop_parent_live(void);

/* Print what inbound access this port needs. It does NOT change the firewall:
 * the installer provisions program rules while elevated (2026-09-02, see
 * win_compat.c for why the self-provisioning was removed). Include the port in
 * rule_name so the printed command is copy-pasteable. */
void    idletoken_win_ensure_firewall_rule(const char *rule_name,
                                        const char *protocol, int port);

long    sysconf(int name);
int     fcntl(int fd, int cmd, ...);
/* POSIX env setters. MSVCRT only has _putenv_s / the (deprecated) putenv, and
 * MinGW does not declare setenv at all — the coord uses it to hand ds4 its
 * lock-file path before loading the tokenizer. */
int     setenv(const char *name, const char *value, int overwrite);
int     unsetenv(const char *name);
/* POSIX sleep(3). Windows has Sleep(milliseconds) with different case and
 * units — a bare `sleep(5)` compiles to an implicit-declaration warning and
 * then a link error. */
unsigned sleep(unsigned seconds);
int     dprintf(int fd, const char *fmt, ...);
ssize_t pread(int fd, void *buf, size_t count, long long offset);
FILE   *fmemopen(void *buf, size_t size, const char *mode);

#ifdef __cplusplus
}
#endif

#endif /* _WIN32 */
#endif /* IDLETOKEN_WIN_COMPAT_H */
