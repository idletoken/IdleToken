#ifndef IDLETOKEN_LOCAL_APPS_H
#define IDLETOKEN_LOCAL_APPS_H
#include "idletoken_local_identity.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include "win_compat.h"
#else
#include <unistd.h>
#endif
#define ACT_APP_COUNT 5
enum { ACT_UNKNOWN, ACT_INTERNAL, ACT_CLAUDE, ACT_CONTINUE, ACT_OPENAI };
static const char *const act_apps[] = {"unknown", "idletoken", "claude-code", "continue", "openai"};

/* Only an explicit per-app path attributes an external call. In particular,
 * the client chat and synthetic diagnostics never become "external success".
 * The path provides attribution only. All inference gates still run. */
static int act_internal(const idletoken_http_req *req) {
    char label[32];
    return !idletoken_http_header_get(req, "X-IdleToken-App", label, sizeof label) &&
           !strcmp(label, "idletoken");
}

static inline int act_path(const idletoken_http_req *req, const char **path) {
    *path = req->path;
    if (!strncmp(*path, "/apps/", 6)) {
        for (int i = ACT_CLAUDE; i < ACT_APP_COUNT; ++i) {
            size_t len = strlen(act_apps[i]);
            if (!strncmp(*path + 6, act_apps[i], len) && (*path)[6+len] == '/') {
                *path += 6 + len;
                return i;
            }
        }
    }
    return act_internal(req) ? ACT_INTERNAL : ACT_UNKNOWN;
}

/* Observe only the shape of an application request. The request and the
 * response remain in their existing owners. No payload enters the journal. */
enum { ACT_TOOLS = 1u, ACT_VISION = 2u, ACT_STRUCTURED = 4u, ACT_FEATURES = 7u };

/* A requested schema can be combined with tools. A completed tool branch
 * proves only that branch. A length or literal stop can split required JSON.
 * This affects integration history only, never delivery or usage counters. */
static inline int act_completed(unsigned *dependencies, int eos, int literal_stop, int tools) {
    if (!(*dependencies & ACT_STRUCTURED)) return 1;
    if (tools) {
        *dependencies &= ~ACT_STRUCTURED;
        return 1;
    }
    return eos && !literal_stop;
}

/* Only a reviewed built-in adapter supplies the structured-output bit.
 * The two extension protocols retain their own exact capability sets. */
static inline const char *act_builtin_features(unsigned mask) {
    static const char *const names[] = {
        "[\"text\"]", "[\"text\",\"tools\"]",
        "[\"text\",\"vision\"]", "[\"text\",\"tools\",\"vision\"]",
        "[\"text\",\"structured\"]", "[\"text\",\"tools\",\"structured\"]",
        "[\"text\",\"vision\",\"structured\"]",
        "[\"text\",\"tools\",\"vision\",\"structured\"]"
    };
    return mask <= ACT_FEATURES ? names[mask] : "[]";
}

static inline unsigned act_supported(unsigned builtin, const char *extension, int external) {
    if (extension && *extension)
        return (strstr(extension, "\"tools\"") ? ACT_TOOLS : 0u) |
               (strstr(extension, "\"vision\"") ? ACT_VISION : 0u);
    return !external && builtin <= ACT_FEATURES ? builtin : 0u;
}

/* Narrow automatic recovery if an app has just exercised a new capability
 * and the process dies before the next stats poll. This is never a success
 * receipt. A line on the child pipe may veto a retry, never authorize one.
 * At most three writes per managed process, no message, token or app name. */
static inline void act_restrict_recovery(unsigned previous, unsigned used) {
    if (used > ACT_FEATURES || !(used & ~previous)) return;
    const char *opt = getenv("IDLETOKEN_APP_EXIT_RECEIPT");
    const char *control = getenv("IDLETOKEN_DESKTOP_CONTROL");
    const char *id = idletoken_local_instance();
    if (!*id || !opt || strcmp(opt, "1") || !control || strcmp(control, "1")) return;
    fprintf(stdout, "LOCAL_RECOVERY_REQUIRES %s %u\n", id, previous | used);
    fflush(stdout);
}

/* This is a receipt only for a normal managed stop. Stdout, stderr, HTTP,
 * a signal, pipe EOF and an orphaned child can never supply one. The shell
 * separately checks the exact published generation and the OS wait result. */
static inline int act_exit_receipt(int stop_frame, int adapter_closed,
                                   unsigned long long last, unsigned mask) {
    if (!stop_frame || !adapter_closed || mask > ACT_FEATURES || (!last && mask)) return 0;
    const char *opt = getenv("IDLETOKEN_APP_EXIT_RECEIPT");
    const char *control = getenv("IDLETOKEN_DESKTOP_CONTROL");
    const char *managed = getenv("IDLETOKEN_DIE_WITH_PARENT");
    const char *parent = getenv("IDLETOKEN_PARENT_PID");
    if (!opt || strcmp(opt, "1") || !control || strcmp(control, "1") ||
        !managed || strcmp(managed, "1") || !parent || !*parent ||
        strspn(parent, "0123456789") != strlen(parent)) return 0;
#ifdef _WIN32
    /* The desktop watcher already bound the exact parent process handle. */
    if (!idletoken_desktop_parent_live()) return 0;
#else
    const long owner = (long)getppid();
    if (owner <= 1 || strtol(parent, NULL, 10) != owner) return 0;
#endif
    return last ? 81 + (int)mask : 80;
}

static const char *act_element(const char **cursor, const char *end, size_t *length) {
    const char *v = *cursor;
    if (!v || v >= end || (*v != '[' && *v != ',')) return NULL;
    ++v;
    while (v < end && (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n')) ++v;
    if (v >= end || *v == ']') return NULL;
    long n = idletoken_json_value_len(v, end);
    if (n <= 0 || n > end-v) return NULL;
    const char *next = v+n;
    while (next < end && (*next == ' ' || *next == '\t' || *next == '\r' || *next == '\n')) ++next;
    *cursor = next;
    *length = (size_t)n;
    return v;
}

static int act_type(const char *item, size_t n, const char *expected) {
    const char *kind;
    size_t length;
    return *item == '{' && !idletoken_json_obj_str(item, n, "type", &kind, &length) &&
           length == strlen(expected) && !memcmp(kind, expected, length);
}

static unsigned act_parts(const char *parts, const char *end, int nested) {
    const char *part;
    size_t size;
    unsigned result = 0;
    while ((part = act_element(&parts, end, &size))) {
        if (act_type(part, size, "image_url") || act_type(part, size, "image"))
            result |= ACT_VISION;
        else if (act_type(part, size, "tool_use"))
            result |= ACT_TOOLS;
        else if (act_type(part, size, "tool_result")) {
            result |= ACT_TOOLS;
            /* Claude permits image blocks inside one tool result. Never
             * descend into caller-defined tool arguments or JSON schemas. */
            if (!nested)
                result |= act_parts(idletoken_json_obj_get(part, size, "content"), part+size, 1);
        }
    }
    return result;
}

static unsigned act_dependencies(const char *body, size_t len) {
    unsigned result = 0;
    size_t n;
    const char *tools = idletoken_json_obj_get(body, len, "tools");
    if (act_element(&tools, body+len, &n)) result |= ACT_TOOLS;
    const char *format = idletoken_json_obj_get(body, len, "response_format");
    if (format && format < body+len && *format == '{') {
        long size = idletoken_json_value_len(format, body+len);
        if (size > 0 && size <= body+len-format && act_type(format, (size_t)size, "json_schema"))
            result |= ACT_STRUCTURED;
    }
    const char *items = idletoken_json_obj_get(body, len, "messages");
    const char *msg;
    while ((msg = act_element(&items, body+len, &n))) {
        if (*msg != '{') continue;
        const char *calls = idletoken_json_obj_get(msg, n, "tool_calls");
        const char *id;
        size_t length;
        if ((!idletoken_json_obj_str(msg, n, "tool_call_id", &id, &length) && length) ||
            act_element(&calls, msg+n, &length)) result |= ACT_TOOLS;
        const char *parts = idletoken_json_obj_get(msg, n, "content");
        result |= act_parts(parts, msg+n, 0);
    }
    return result;
}

#endif
