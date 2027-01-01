/* Windows 10 and later can assign a child to a kill-on-close job during
 * process creation. Assigning it afterwards leaves an orphan window even
 * when the main thread starts suspended. Refuse unsupported hosts. */
#ifndef IDLETOKEN_LOCAL_JOB_H
#define IDLETOKEN_LOCAL_JOB_H
#ifdef _WIN32
#include <windows.h>

#ifndef PROC_THREAD_ATTRIBUTE_JOB_LIST
/* Older MinGW headers omit this definition. The running OS still has to
 * implement the documented JobList attribute and enforce membership. */
#define PROC_THREAD_ATTRIBUTE_JOB_LIST ProcThreadAttributeValue(13, FALSE, TRUE, FALSE)
#endif

static inline BOOL idletoken_spawn_local_job(HANDLE job, const wchar_t *exe,
        wchar_t *cmd, wchar_t *env, const STARTUPINFOW *input, PROCESS_INFORMATION *child) {
    STARTUPINFOEXW si = {0};
    HANDLE handles[3];
    DWORD count = 0, flags = 0, reason = ERROR_INVALID_HANDLE;
    SIZE_T bytes = 0;
    BOOL initialized = FALSE, ok = FALSE, assigned = FALSE;
    if (!job || !GetHandleInformation(job, &flags) || (flags & HANDLE_FLAG_INHERIT)) goto done;
    si.StartupInfo = *input;
    si.StartupInfo.cb = sizeof(si);
    if (input->dwFlags & STARTF_USESTDHANDLES) {
        const HANDLE standard[] = {input->hStdInput, input->hStdOutput, input->hStdError};
        for (unsigned i = 0; i < 3; ++i) {
            HANDLE handle = standard[i];
            if (!handle || handle == INVALID_HANDLE_VALUE || handle == job ||
                !GetHandleInformation(handle, &flags) || !(flags & HANDLE_FLAG_INHERIT)) goto done;
            DWORD j;
            for (j = 0; j < count; ++j) if (handles[j] == handle) break;
            if (j == count) handles[count++] = handle;
        }
    }
    DWORD attributes = count ? 2 : 1;
    InitializeProcThreadAttributeList(NULL, attributes, 0, &bytes);
    if (!bytes) { reason = GetLastError(); goto done; }
    si.lpAttributeList = HeapAlloc(GetProcessHeap(), 0, bytes);
    if (!si.lpAttributeList) { reason = ERROR_OUTOFMEMORY; goto done; }
    initialized = InitializeProcThreadAttributeList(si.lpAttributeList, attributes, 0, &bytes);
    if (!initialized ||
        !UpdateProcThreadAttribute(si.lpAttributeList, 0, PROC_THREAD_ATTRIBUTE_JOB_LIST,
                                   &job, sizeof(job), NULL, NULL) ||
        (count && !UpdateProcThreadAttribute(si.lpAttributeList, 0,
            PROC_THREAD_ATTRIBUTE_HANDLE_LIST, handles, sizeof(HANDLE) * count, NULL, NULL))) {
        reason = GetLastError();
        goto done;
    }
    if (!CreateProcessW(exe, cmd, NULL, NULL, count != 0,
            CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT | CREATE_SUSPENDED |
            EXTENDED_STARTUPINFO_PRESENT, env, NULL, &si.StartupInfo, child)) {
        reason = GetLastError();
        goto done;
    }
    if (IsProcessInJob(child->hProcess, job, &assigned) && assigned &&
        ResumeThread(child->hThread) == 1) {
        ok = TRUE;
    } else {
        reason = assigned ? GetLastError() : ERROR_NOT_SUPPORTED;
        TerminateProcess(child->hProcess, 2);
        WaitForSingleObject(child->hProcess, 4000);
        CloseHandle(child->hThread);
        CloseHandle(child->hProcess);
        *child = (PROCESS_INFORMATION){0};
    }
done:
    if (initialized) DeleteProcThreadAttributeList(si.lpAttributeList);
    if (si.lpAttributeList) HeapFree(GetProcessHeap(), 0, si.lpAttributeList);
    if (!ok) SetLastError(reason ? reason : ERROR_NOT_SUPPORTED);
    return ok;
}
#endif
#endif
