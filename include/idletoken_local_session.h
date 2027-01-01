#ifndef IDLETOKEN_LOCAL_SESSION_H
#define IDLETOKEN_LOCAL_SESSION_H

/* A desktop holds installation.lock across deployment and shutdown. The
 * coordinator independently owns coordinator.lock until process exit. After a
 * desktop crash its successor must observe BOTH locks free before recovery.
 * A second lease covers the same physical model directory across independent
 * desktop builds. Only the desktop creates these files in private state.
 *
 * Do not unlink, truncate, write a PID, inherit into the adapter, or unlock
 * early. The OS closes this handle even on an abnormal exit. Older callers
 * without a desktop lease keep their existing lifecycle. */
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#include <wchar.h>
#include "win_compat.h"

static inline int idletoken_local_session_take(const wchar_t *key) {
    static const wchar_t suffix[] = L"\\installation-v1\\coordinator.lock";
    const size_t tail = sizeof suffix / sizeof *suffix - 1;
    SetLastError(ERROR_SUCCESS);
    DWORD capacity = GetEnvironmentVariableW(key, NULL, 0);
    if (!capacity) return GetLastError() == ERROR_ENVVAR_NOT_FOUND ? 0 : -1;
    if (capacity > 32768 || capacity < tail + 4 || !getenv("IDLETOKEN_DIE_WITH_PARENT")) return -1;
    wchar_t *path = calloc(capacity, sizeof *path);
    if (!path) return -1;
    DWORD length = GetEnvironmentVariableW(key, path, capacity);
    if (length != capacity - 1 || wcscmp(path + length - tail, suffix) ||
        !((path[1] == L':' && path[2] == L'\\') || (path[0] == L'\\' && path[1] == L'\\'))) {
        free(path);
        return -1;
    }
    HANDLE lock = CreateFileW(path, GENERIC_READ | GENERIC_WRITE, 0, NULL, OPEN_EXISTING,
                              FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    free(path);
    if (lock == INVALID_HANDLE_VALUE) return -1;
    BY_HANDLE_FILE_INFORMATION info;
    if (GetFileType(lock) != FILE_TYPE_DISK || !GetFileInformationByHandle(lock, &info) ||
        (info.dwFileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY)) ||
        info.nNumberOfLinks != 1 || info.nFileSizeHigh || info.nFileSizeLow ||
        !idletoken_desktop_parent_live()) {
        CloseHandle(lock);
        return -1;
    }
    return 0;
}
#else
#include <errno.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

static inline int idletoken_local_session_take(const char *path) {
    if (!path) return 0;
    const char *parent = getenv("IDLETOKEN_PARENT_PID");
    const char *suffix = "/installation-v1/coordinator.lock";
    const size_t length = strlen(path), tail = strlen(suffix);
    if (!getenv("IDLETOKEN_DIE_WITH_PARENT") || !parent || !*parent ||
        strspn(parent, "0123456789") != strlen(parent) ||
        path[0] != '/' || length <= tail || strcmp(path + length - tail, suffix)) return -1;
    char *folder = malloc(length + 1);
    if (!folder) return -1;
    memcpy(folder, path, length + 1);
    folder[length - strlen("/coordinator.lock")] = '\0';
    int dir = open(folder, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    free(folder);
    if (dir < 0) return -1;
    struct stat info, opened, named;
    int fd = -1;
    if (!fstat(dir, &info) && S_ISDIR(info.st_mode) && info.st_uid == geteuid() &&
        !(info.st_mode & 0022)) {
        fd = openat(dir, "coordinator.lock", O_RDWR | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    }
    close(dir);
    if (fd < 0) return -1;
    int result;
    do result = flock(fd, LOCK_EX | LOCK_NB); while (result && errno == EINTR);
    const pid_t actual = getppid();
    if (result || fstat(fd, &opened) || !S_ISREG(opened.st_mode) ||
        opened.st_size || opened.st_nlink != 1 || opened.st_uid != geteuid() ||
        (opened.st_mode & 0077) || lstat(path, &named) ||
        named.st_dev != opened.st_dev || named.st_ino != opened.st_ino ||
        actual <= 1 || strtol(parent, NULL, 10) != actual) {
        close(fd);
        return -1;
    }
    return 0;
}

static inline int idletoken_model_lock_id(const char *id) {
    for (size_t i = 0; i < 33; i++) {
        const char c = id[i];
        if (i == 16 ? c != '-' : !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return 0;
    }
    return 1;
}

static inline int idletoken_local_nested_locks(const char *root, const char *ids) {
    if (!ids) return 0;
    if (!root || !*ids || strlen(ids) > 128 * 34 - 1) return -1;
    const size_t tail = strlen("/installation-v1/coordinator.lock");
    const size_t n = strlen(root);
    if (n < tail + 35 || root[n - tail - 34] != '/' ||
        !idletoken_model_lock_id(root + n - tail - 33)) return -1;
    char *path = malloc(n + 1);
    if (!path) return -1;
    memcpy(path, root, n + 1);
    int rc = -1;
    for (;;) {
        const size_t len = strcspn(ids, ",");
        if (len != 33 || !idletoken_model_lock_id(ids)) break;
        memcpy(path + n - tail - 33, ids, 33);
        if (idletoken_local_session_take(path)) break;
        if (!ids[len]) { rc = 0; break; }
        ids += len + 1;
    }
    free(path);
    return rc;
}
#endif

static inline int idletoken_local_session_lock(void) {
    /* Keep acquisition order identical to the desktop. If the second lock
     * is busy the caller exits immediately and the OS releases the first. */
#ifdef _WIN32
    if (idletoken_local_session_take(L"IDLETOKEN_COORDINATOR_LOCK")) return -1;
    return idletoken_local_session_take(L"IDLETOKEN_MODEL_COORDINATOR_LOCK");
#else
    const char *root = getenv("IDLETOKEN_MODEL_COORDINATOR_LOCK");
    if (idletoken_local_session_take(getenv("IDLETOKEN_COORDINATOR_LOCK")) ||
        idletoken_local_session_take(root)) return -1;
    return idletoken_local_nested_locks(root, getenv("IDLETOKEN_NESTED_MODEL_LOCKS"));
#endif
}
#endif
