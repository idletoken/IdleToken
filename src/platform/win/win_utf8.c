/* IdleToken Windows UTF-8 path layer — see win_utf8.h for the contract.
 *
 * This file is only compiled into the native Windows binaries (worker,
 * coordinator, platform agent). It supplies the process entry point, so each
 * of those binaries defines idletoken_app_main() instead of main().
 */
#ifdef _WIN32

#include "win_utf8.h"

#include <windows.h>
#include <shellapi.h>
#include <direct.h>
#include <errno.h>
#include <io.h>
#include <locale.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>

/* getenv must return a pointer that stays valid across calls for OTHER
 * variables: startup code does `const char *a = getenv("A"); const char *b =
 * getenv("B");` and then uses both. A single scratch buffer would make `a`
 * alias `b`'s value. Cache one UTF-8 copy per (thread, name); reading the same
 * name again may replace its own value, which the C contract allows. Values
 * live for the process lifetime and are bounded by the number of distinct
 * names the process reads. */
#define IDLETOKEN_ENV_SLOTS 128
struct idletoken_env_slot {
    char name[96];
    char *value;
};
static __thread struct idletoken_env_slot g_env_slots[IDLETOKEN_ENV_SLOTS];
static __thread int g_env_slots_used;

char *idletoken_win_getenv(const char *name) {
    wchar_t wname[128];
    wchar_t stackbuf[512];
    wchar_t *w = NULL;
    char *value = NULL;

    if (!name || !name[0] || strlen(name) >= sizeof g_env_slots[0].name) return NULL;
    if (MultiByteToWideChar(CP_UTF8, 0, name, -1, wname,
                            (int)(sizeof wname / sizeof wname[0])) <= 0)
        return NULL;

    DWORD need = GetEnvironmentVariableW(wname, NULL, 0);
    if (need == 0) {
        if (GetLastError() != ERROR_SUCCESS) return NULL;  /* unset */
        need = 1;                                          /* set, empty */
    }
    stackbuf[0] = L'\0';
    w = need <= (DWORD)(sizeof stackbuf / sizeof stackbuf[0])
            ? stackbuf : (wchar_t *)malloc((size_t)need * sizeof(wchar_t));
    if (!w) return NULL;
    DWORD got = GetEnvironmentVariableW(wname, w, need);
    if (got == 0 && GetLastError() != ERROR_SUCCESS) {
        if (w != stackbuf) free(w);
        return NULL;
    }
    int m = WideCharToMultiByte(CP_UTF8, 0, w, -1, NULL, 0, NULL, NULL);
    if (m <= 0) {
        if (w != stackbuf) free(w);
        return NULL;
    }
    value = (char *)malloc((size_t)m);
    if (!value) {
        if (w != stackbuf) free(w);
        return NULL;
    }
    WideCharToMultiByte(CP_UTF8, 0, w, -1, value, m, NULL, NULL);
    if (w != stackbuf) free(w);

    for (int i = 0; i < g_env_slots_used; i++) {
        if (strcmp(g_env_slots[i].name, name) == 0) {
            free(g_env_slots[i].value);
            g_env_slots[i].value = value;
            return g_env_slots[i].value;
        }
    }
    /* Every name the code reads fits; if not, still return the UTF-8 value
     * (valid for this call) rather than NULL. */
    if (g_env_slots_used < IDLETOKEN_ENV_SLOTS) {
        int slot = g_env_slots_used++;
        snprintf(g_env_slots[slot].name, sizeof g_env_slots[slot].name, "%s", name);
        g_env_slots[slot].value = value;
    }
    return value;
}

wchar_t *idletoken_win_utf8_to_wide(const char *s) {
    if (!s) return NULL;
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, -1, NULL, 0);
    if (n <= 0) n = MultiByteToWideChar(CP_UTF8, 0, s, -1, NULL, 0);
    if (n <= 0) return NULL;
    wchar_t *w = (wchar_t *)malloc((size_t)n * sizeof(wchar_t));
    if (!w) return NULL;
    if (MultiByteToWideChar(CP_UTF8, 0, s, -1, w, n) <= 0) {
        free(w);
        return NULL;
    }
    return w;
}

char *idletoken_win_wide_to_utf8(const wchar_t *w) {
    if (!w) return NULL;
    int n = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, w, -1, NULL, 0, NULL, NULL);
    if (n <= 0) n = WideCharToMultiByte(CP_UTF8, 0, w, -1, NULL, 0, NULL, NULL);
    if (n <= 0) return NULL;
    char *s = (char *)malloc((size_t)n);
    if (!s) return NULL;
    if (WideCharToMultiByte(CP_UTF8, 0, w, -1, s, n, NULL, NULL) <= 0) {
        free(s);
        return NULL;
    }
    return s;
}

int setenv(const char *name, const char *value, int overwrite) {
    if (!name || !name[0] || strchr(name, '=')) return -1;
    if (!overwrite && idletoken_win_getenv(name)) return 0;
    wchar_t *wn = idletoken_win_utf8_to_wide(name);
    wchar_t *wv = idletoken_win_utf8_to_wide(value ? value : "");
    if (!wn || !wv) {
        free(wn);
        free(wv);
        return -1;
    }
    BOOL ok = SetEnvironmentVariableW(wn, wv);
    free(wn);
    free(wv);
    return ok ? 0 : -1;
}

int unsetenv(const char *name) {
    if (!name || !name[0] || strchr(name, '=')) return -1;
    wchar_t *wn = idletoken_win_utf8_to_wide(name);
    if (!wn) return -1;
    BOOL ok = SetEnvironmentVariableW(wn, NULL);
    free(wn);
    return ok ? 0 : -1;
}

int idletoken_win_utf8_argv(int *argc, char ***argv) {
    if (!argc || !argv) return -1;
    int wargc = 0;
    LPWSTR *wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    if (!wargv || wargc < 1) {
        if (wargv) LocalFree(wargv);
        return -1;
    }
    char **u = (char **)calloc((size_t)wargc + 1, sizeof(char *));
    if (!u) {
        LocalFree(wargv);
        return -1;
    }
    for (int i = 0; i < wargc; i++) {
        u[i] = idletoken_win_wide_to_utf8(wargv[i]);
        if (!u[i]) {
            for (int j = 0; j < i; j++) free(u[j]);
            free(u);
            LocalFree(wargv);
            return -1;
        }
    }
    LocalFree(wargv);
    *argc = wargc;
    *argv = u;
    return 0;
}

/* --- startup path contract ------------------------------------------------- */

static void path_fail(const char *step, const char *utf8_path, int err) {
    fprintf(stderr,
            "idletoken/win: refuse: the C runtime cannot handle a non-ASCII "
            "path (%s failed for \"%s\": %s). This build must use the UCRT "
            "with setlocale(LC_ALL, \".UTF8\"); refusing is safer than "
            "corrupting model, cache, key, or socket paths.\n",
            step, utf8_path ? utf8_path : "?", strerror(err));
}

int idletoken_win_init_locale(void) {
    static int state = 0;   /* 0 = untried, 1 = ok, -1 = refused */
    if (state) return state > 0;

    const char *loc = setlocale(LC_ALL, ".UTF8");
    if (!loc) loc = setlocale(LC_ALL, ".UTF-8");
    /* Some UCRT builds accept the code page only through LC_CTYPE; the startup
     * self-test is what decides whether narrow file names really are UTF-8. */
    if (!loc) loc = setlocale(LC_CTYPE, ".UTF8");
    if (!loc) loc = setlocale(LC_CTYPE, ".UTF-8");
    if (!loc) {
        state = -1;
        fprintf(stderr,
                "idletoken/win: refuse: the C runtime does not accept a UTF-8 "
                "locale (Windows builds must use the UCRT, not MSVCRT); "
                "non-ASCII paths would be corrupted.\n");
        return 0;
    }
    /* Console code pages do not control file APIs, but setting them makes the
     * same UTF-8 paths readable in redirected/manual diagnostic output. */
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    state = 1;
    return 1;
}

int idletoken_win_init_paths(void) {
    static int state = 0;   /* 0 = untried, 1 = ok, -1 = refused */
    if (state) return state > 0;
    state = -1;

    if (!idletoken_win_init_locale()) return 0;
    const char *loc = setlocale(LC_ALL, NULL);

    wchar_t wtmp[1024];
    DWORD tn = GetTempPathW((DWORD)(sizeof wtmp / sizeof wtmp[0]), wtmp);
    if (tn == 0 || tn >= (DWORD)(sizeof wtmp / sizeof wtmp[0])) {
        fprintf(stderr, "idletoken/win: refuse: cannot resolve a temporary "
                        "directory for the UTF-8 path self-test (winerr %lu)\n",
                (unsigned long)GetLastError());
        return 0;
    }

    /* The leaf name is non-ASCII on purpose: the test must fail on a runtime
     * that silently falls back to the ANSI code page. */
    wchar_t wdir[1200], wfile[1300], wnew[1300], wsub[1300];
    if (swprintf(wdir, 1200, L"%lsidletoken-u8-%lu-%llu-\u6d4b\u8bd5",
                 wtmp, (unsigned long)GetCurrentProcessId(),
                 (unsigned long long)GetTickCount64()) < 0 ||
        swprintf(wfile, 1300, L"%ls\\file-\u6d4b\u8bd5.txt", wdir) < 0 ||
        swprintf(wnew, 1300, L"%ls\\renamed-\u6d4b\u8bd5.txt", wdir) < 0 ||
        swprintf(wsub, 1300, L"%ls\\sub-\u6d4b\u8bd5", wdir) < 0) {
        fprintf(stderr, "idletoken/win: refuse: the UTF-8 path self-test "
                        "does not fit the temporary directory path\n");
        return 0;
    }

    if (!CreateDirectoryW(wdir, NULL) && GetLastError() != ERROR_ALREADY_EXISTS) {
        fprintf(stderr, "idletoken/win: refuse: cannot create the UTF-8 "
                        "path self-test directory (winerr %lu)\n",
                (unsigned long)GetLastError());
        return 0;
    }

    char *udir = idletoken_win_wide_to_utf8(wdir);
    char *ufile = idletoken_win_wide_to_utf8(wfile);
    char *unew = idletoken_win_wide_to_utf8(wnew);
    char *usub = idletoken_win_wide_to_utf8(wsub);
    int ok = udir && ufile && unew && usub;

    if (ok) {
        FILE *f = fopen(ufile, "wb");
        int wrote = f && fwrite("ok", 1, 2, f) == 2;
        int closed = f && fclose(f) == 0;
        if (!wrote || !closed) {
            path_fail("fopen(create)", ufile, errno);
            ok = 0;
        }
    }
    if (ok) {
        struct _stati64 st;
        if (_stati64(ufile, &st) != 0 || st.st_size != 2) {
            path_fail("stat", ufile, errno);
            ok = 0;
        }
    }
    if (ok && rename(ufile, unew) != 0) {
        path_fail("rename", ufile, errno);
        ok = 0;
    }
    if (ok && unlink(unew) != 0) {
        path_fail("unlink", unew, errno);
        ok = 0;
    }
    if (ok && _mkdir(usub) != 0) {
        path_fail("mkdir", usub, errno);
        ok = 0;
    }
    if (ok && _rmdir(usub) != 0) {
        path_fail("rmdir", usub, errno);
        ok = 0;
    }

    /* Best-effort cleanup through the wide API, so a failure in the CRT does
     * not leave the test directory behind. */
    DeleteFileW(wfile);
    DeleteFileW(wnew);
    RemoveDirectoryW(wsub);
    RemoveDirectoryW(wdir);
    free(udir);
    free(ufile);
    free(unew);
    free(usub);

    if (!ok) return 0;

    state = 1;
    fprintf(stderr, "idletoken/win: UTF-8 path layer active (system ACP %u, "
                    "CRT locale %s)\n", (unsigned)GetACP(), loc);
    return 1;
}

/* --- child capture (engine --version / --pinned-probe) --------------------- */

char *idletoken_win_run_capture(const char *exe_utf8, const char *args_utf8) {
    if (!exe_utf8 || !exe_utf8[0]) return NULL;

    wchar_t *wexe = idletoken_win_utf8_to_wide(exe_utf8);
    if (!wexe) return NULL;
    size_t need = strlen(exe_utf8) + (args_utf8 ? strlen(args_utf8) : 0) + 8;
    char *ucmd = (char *)malloc(need);
    wchar_t *wcmd = NULL;
    if (ucmd) {
        snprintf(ucmd, need, "\"%s\"%s%s", exe_utf8,
                 (args_utf8 && args_utf8[0]) ? " " : "",
                 args_utf8 ? args_utf8 : "");
        wcmd = idletoken_win_utf8_to_wide(ucmd);
        free(ucmd);
    }
    if (!wcmd) {
        free(wexe);
        return NULL;
    }

    SECURITY_ATTRIBUTES sa;
    memset(&sa, 0, sizeof sa);
    sa.nLength = sizeof sa;
    sa.bInheritHandle = TRUE;
    HANDLE rd = NULL, wr = NULL;
    if (!CreatePipe(&rd, &wr, &sa, 0)) {
        free(wexe);
        free(wcmd);
        return NULL;
    }
    if (!SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0)) {
        CloseHandle(rd);
        CloseHandle(wr);
        free(wexe);
        free(wcmd);
        return NULL;
    }

    /* A GUI parent has no usable stdin handle; give the child NUL so it never
     * waits on a pipe nobody writes. */
    HANDLE nul = CreateFileW(L"NUL", GENERIC_READ,
                             FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                             OPEN_EXISTING, 0, NULL);
    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    memset(&si, 0, sizeof si);
    memset(&pi, 0, sizeof pi);
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = nul != INVALID_HANDLE_VALUE ? nul : GetStdHandle(STD_INPUT_HANDLE);
    si.hStdOutput = wr;
    si.hStdError = wr;

    BOOL started = CreateProcessW(wexe, wcmd, NULL, NULL, TRUE,
                                  CREATE_NO_WINDOW, NULL, NULL, &si, &pi);
    DWORD werr = started ? 0 : GetLastError();
    CloseHandle(wr);
    if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
    free(wexe);
    free(wcmd);
    if (!started) {
        CloseHandle(rd);
        fprintf(stderr, "idletoken/win: CreateProcess %s failed (winerr %lu)\n",
                exe_utf8, (unsigned long)werr);
        return NULL;
    }

    size_t cap = 4096, len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) {
        CloseHandle(rd);
        TerminateProcess(pi.hProcess, 1);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        return NULL;
    }
    /* ReadFile can otherwise block before reaching the process timeout.
     * A version query is a startup check. A pinned-memory probe may need
     * substantially longer. Bound the pipe and the subsequent wait together. */
    const int version = args_utf8 && strcmp(args_utf8, "--version") == 0;
    const ULONGLONG deadline = GetTickCount64() + (version ? 8000 : 120000);
    int failed = 0;
    for (;;) {
        DWORD got = 0, available = 0;
        if (GetTickCount64() >= deadline || (version && len >= 32768)) { failed = 1; break; }
        if (!PeekNamedPipe(rd, NULL, 0, NULL, &available, NULL)) break;
        if (!available) {
            if (WaitForSingleObject(pi.hProcess, 10) == WAIT_OBJECT_0 &&
                (!PeekNamedPipe(rd, NULL, 0, NULL, &available, NULL) || !available)) break;
            continue;
        }
        if (len + 1 >= cap) {
            size_t ncap = cap * 2;
            char *nb = (char *)realloc(buf, ncap);
            if (!nb) break;
            buf = nb;
            cap = ncap;
        }
        if (!ReadFile(rd, buf + len, (DWORD)(cap - len - 1), &got, NULL) || got == 0)
            break;
        len += got;
    }
    buf[len] = '\0';
    CloseHandle(rd);

    ULONGLONG now = GetTickCount64();
    if (failed || WaitForSingleObject(pi.hProcess, now < deadline ? (DWORD)(deadline - now) : 0) != WAIT_OBJECT_0) {
        TerminateProcess(pi.hProcess, 1);
        failed = 1;
    }
    DWORD exit_code = 0;
    if (failed || (version && (!GetExitCodeProcess(pi.hProcess, &exit_code) || exit_code))) {
        free(buf);
        buf = NULL;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return buf;
}

int main(void) {
    int argc = 0;
    char **argv = NULL;
    if (idletoken_win_utf8_argv(&argc, &argv) != 0) {
        fprintf(stderr, "idletoken: cannot read the process command line as "
                        "UTF-8; refusing before any path is touched\n");
        return 1;
    }
    return idletoken_app_main(argc, argv);
}

#endif /* _WIN32 */
