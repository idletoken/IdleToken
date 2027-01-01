/* Static host glue for the same atomic job assignment as the coordinator.
 * Neither the job nor the read end can leak to another child process. */
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#include "idletoken_local_job.h"

typedef struct {
    HANDLE job, process, reader;
} planner_tree;

int idletoken_planner_start(planner_tree *tree, const wchar_t *program,
                            wchar_t *command, wchar_t *env) {
    PROCESS_INFORMATION child = {0};
    STARTUPINFOW si = {0};
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits = {0};
    SECURITY_ATTRIBUTES inherit = {sizeof(SECURITY_ATTRIBUTES), NULL, TRUE};
    HANDLE input, writer, output = NULL, devnull = INVALID_HANDLE_VALUE;
    int success = 0;
    tree->job = CreateJobObjectW(NULL, NULL);
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!tree->job ||
        !SetInformationJobObject(tree->job, JobObjectExtendedLimitInformation,
                                 &limits, sizeof(limits))) goto done;
    // Both pipe handles start private. Only stdout and NUL appear in the
    // explicit handle list passed to CreateProcessW.
    if (!CreatePipe(&input, &writer, NULL, 65536)) goto done;
    tree->reader = input;
    output = writer;
    if (!SetHandleInformation(output, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT)) goto done;
    devnull = CreateFileW(L"NUL", GENERIC_READ | GENERIC_WRITE,
                          FILE_SHARE_READ | FILE_SHARE_WRITE,
                          &inherit, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (devnull == INVALID_HANDLE_VALUE) goto done;
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = devnull;
    si.hStdOutput = output;
    si.hStdError = devnull;
    if (!idletoken_spawn_local_job(tree->job, program, command, env, &si, &child)) goto done;
    tree->process = child.hProcess;
    CloseHandle(child.hThread);
    success = 1;
done:
    if (devnull != INVALID_HANDLE_VALUE) CloseHandle(devnull);
    if (output) CloseHandle(output);
    return success;
}

int idletoken_planner_status(const planner_tree *tree) {
    DWORD code;
    DWORD wait = WaitForSingleObject(tree->process, 0);
    if (wait == WAIT_TIMEOUT) return 0;
    if (wait != WAIT_OBJECT_0 || !GetExitCodeProcess(tree->process, &code)) return -1;
    return code == 0 ? 1 : 2;
}

int idletoken_planner_read(const planner_tree *tree, unsigned char *data, unsigned int cap) {
    DWORD available, bytes;
    if (!PeekNamedPipe(tree->reader, NULL, 0, NULL, &available, NULL))
        return GetLastError() == ERROR_BROKEN_PIPE ? 0 : -2;
    if (!available) return -1;
    // Exactly one reader, so bytes already available cannot be consumed by
    // anyone else between the peek and the read.
    if (!ReadFile(tree->reader, data, available < cap ? available : cap, &bytes, NULL))
        return -2;
    return (int)bytes;
}

void idletoken_planner_stop(planner_tree *tree) {
    if (tree->job) {
        CloseHandle(tree->job);
        tree->job = NULL;
    }
    if (tree->process) {
        WaitForSingleObject(tree->process, 1000);
        CloseHandle(tree->process);
        tree->process = NULL;
    }
}

void idletoken_planner_release(planner_tree *tree) {
    idletoken_planner_stop(tree);
    if (tree->reader) CloseHandle(tree->reader);
}
