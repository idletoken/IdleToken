/* IdleToken Windows UTF-8 path layer (Windows 10 1809 and older included).
 *
 * WHY THIS EXISTS (2026-12-08). The native sidecars used to depend on the
 * executable's activeCodePage manifest to make the process ANSI code page
 * UTF-8. That manifest element is only honoured from Windows 10 version 1903,
 * so on 1809 / LTSC 2019 (build 17763, still common) the worker refused to
 * start rather than corrupt a non-ASCII path. Refusing was honest but wrong:
 * the product supports Windows 10, and the OS code page is not a feature we
 * need. This module removes the dependency entirely.
 *
 * The two halves of the contract:
 *
 *   1. UCRT's setlocale(LC_ALL, ".UTF8") makes the C runtime's narrow file
 *      functions (fopen/stat/rename/unlink/_mkdir, ...) interpret names as
 *      UTF-8, independent of CP_ACP. Verified by idletoken_win_init_paths()
 *      at every start, so a build that does not honour it refuses loudly
 *      instead of corrupting paths. This needs the UCRT (WinLibs POSIX UCRT,
 *      which the Windows build scripts pin); MSVCRT does not support it.
 *
 *   2. argv, the environment, and the remaining Win32 A APIs still use the
 *      process ANSI code page, so they must not be used with UTF-8 strings.
 *      This module reads the real (wide) command line and environment and
 *      hands the rest of the process UTF-8, and every direct Win32 call that
 *      takes a path is converted to its W form at the call site.
 *
 * Windows AF_UNIX sockets take sun_path as UTF-8. Once argv/env are UTF-8,
 * the coordinator/engine socket paths work on 1809 without any relocation.
 *
 * `#define getenv idletoken_win_getenv` below is deliberately defined after
 * <stdlib.h> is included, so the standard declaration is not rewritten. The
 * macro covers every existing getenv() call in the Windows build with one
 * UTF-8-aware implementation; POSIX builds are untouched.
 */
#ifndef IDLETOKEN_WIN_UTF8_H
#define IDLETOKEN_WIN_UTF8_H
#ifdef _WIN32

#include <stddef.h>
#include <stdlib.h>   /* getenv declaration, before the macro at the bottom */
#include <wchar.h>

#ifdef __cplusplus
extern "C" {
#endif

/* UTF-8 <-> UTF-16 (wide) for the Win32 boundary. Both return malloc'd
 * memory; free() it. NULL on invalid input or allocation failure. */
wchar_t *idletoken_win_utf8_to_wide(const char *s);
char    *idletoken_win_wide_to_utf8(const wchar_t *s);

/* UTF-8 view of the process environment. The buffer is thread-local and
 * valid until the next call on the same thread (the same contract as
 * getenv). NULL when the variable is unset. */
char *idletoken_win_getenv(const char *name);

/* The real (wide) command line as UTF-8 argv. Returns 0 and fills *argc /
 * *argv (NULL-terminated), or -1. argv[0] is the executable path. */
int idletoken_win_utf8_argv(int *argc, char ***argv);

/* Set the CRT UTF-8 locale and the console code pages. Idempotent; 1 = ok.
 * Used by short-lived helper modes that touch no user path (the platform HTTP
 * stdio helper) before the full path contract below runs. */
int idletoken_win_init_locale(void);

/* Locale + non-ASCII path self-test. 1 = paths are safe to use; 0 = refused
 * and the reason has been printed to stderr. Idempotent. */
int idletoken_win_init_paths(void);

/* Run exe_utf8 with args_utf8 (a command-line tail already quoted as needed),
 * capture stdout+stderr, and return malloc'd NUL-terminated text, or NULL. */
char *idletoken_win_run_capture(const char *exe_utf8, const char *args_utf8);

/* Defined by each native binary (worker/coordinator/platform agent) on
 * Windows; main() below is supplied by win_utf8.c. */
int idletoken_app_main(int argc, char **argv);

#ifdef __cplusplus
}
#endif

/* After <stdlib.h>: every getenv() in the Windows build must read the wide
 * environment block, never the ANSI one. */
#define getenv idletoken_win_getenv

#endif /* _WIN32 */
#endif /* IDLETOKEN_WIN_UTF8_H */
