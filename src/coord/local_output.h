/* Recognize a usable answer for the one-time integration confirmation.
 * Transport completion and metered usage remain separate. We never record
 * output bytes in the activity report. Tool fragments live for this request
 * only; unexpected shapes simply do not trigger a success notification. */
#ifndef IDLETOKEN_LOCAL_OUTPUT_H
#define IDLETOKEN_LOCAL_OUTPUT_H

#include <ctype.h>

static int act_visible(const char *span, size_t len) {
    if (!span || !len) return 0;
    /* Only exceptional text (JSON escapes, non-ASCII spaces) needs decoding. */
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = (unsigned char)span[i];
        if (c == '\\' || c >= 128) break;
        if (c > 32) return 1;
    }
    size_t n = 0;
    char *s = idletoken_json_unescape(span, len, &n);
    if (!s) return 0;
    size_t i = 0;
    while (i < n) {
        const unsigned char *p = (unsigned char *)s + i;
        if (*p <= 32 || *p == 127) { ++i; continue; }
        if (i + 1 < n && *p == 0xc2 && (p[1] == 0xa0 || p[1] == 0x85)) { i += 2; continue; }
        if (i + 2 < n &&
            ((p[0] == 0xe2 && p[1] == 0x80 && ((p[2] >= 0x80 && p[2] <= 0x8f) ||
              (p[2] >= 0xa8 && p[2] <= 0xaf))) ||
             (p[0] == 0xe3 && p[1] == 0x80 && p[2] == 0x80) ||
             (p[0] == 0xef && p[1] == 0xbb && p[2] == 0xbf))) { i += 3; continue; }
        break;
    }
    idletoken_secure_zero(s, n);
    free(s);
    return i < n;
}

typedef struct {
    char *json;
    size_t length, capacity;
    int seen, id, name;
} act_call;
typedef struct {
    act_call calls[128];
    size_t bytes;
    int invalid, count;
} act_tools;

static const char *act_skip(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\r' || *p == '\t' || *p == '\n')) ++p;
    return p;
}

/* idletoken_json_value_len locates spans, including partial JSON generated
 * by a model. For a success indicator require complete object syntax too.
 * This bounded recognizer never executes tools or changes API responses. */
static const char *act_json_string(const char *p, const char *end) {
    if (p >= end || *p++ != '"') return NULL;
    while (p < end) {
        unsigned char c = (unsigned char)*p++;
        if (c == '"') return p;
        if (c < 32) return NULL;
        if (c != '\\') continue;
        if (p == end) return NULL;
        if (*p == 'u') {
            ++p;
            for (int i = 0; i < 4; ++i)
                if (p == end || !isxdigit((unsigned char)*p++)) return NULL;
        } else if (!*p || !strchr("\"\\/bfnrt", *p++)) return NULL;
    }
    return NULL;
}

static const char *act_value(const char *p, const char *end, int depth) {
    if (p == end || depth > 64) return NULL;
    if (*p == '"') return act_json_string(p, end);
    if (*p == '{' || *p == '[') {
        const char close = *p++ == '{' ? '}' : ']';
        p = act_skip(p, end);
        if (p != end && *p == close) return p + 1;
        while (p < end) {
            if (close == '}') {
                p = act_json_string(p, end);
                if (!p) return NULL;
                p = act_skip(p, end);
                if (p == end || *p++ != ':') return NULL;
            }
            p = act_value(act_skip(p, end), end, depth + 1);
            if (!p) return NULL;
            p = act_skip(p, end);
            if (p == end) return NULL;
            if (*p == close) return p + 1;
            if (*p++ != ',') return NULL;
            p = act_skip(p, end);
        }
        return NULL;
    }
    if (end - p >= 4 && (!memcmp(p, "null", 4) || !memcmp(p, "true", 4))) return p + 4;
    if (end - p >= 5 && !memcmp(p, "false", 5)) return p + 5;
    if (*p == '-') ++p;
    if (p == end || !isdigit((unsigned char)*p)) return NULL;
    if (*p == '0') ++p;
    else while (p < end && isdigit((unsigned char)*p)) ++p;
    if (p < end && *p == '.') {
        ++p;
        if (p == end || !isdigit((unsigned char)*p)) return NULL;
        while (p < end && isdigit((unsigned char)*p)) ++p;
    }
    if (p < end && (*p == 'e' || *p == 'E')) {
        ++p;
        if (p < end && (*p == '+' || *p == '-')) ++p;
        if (p == end || !isdigit((unsigned char)*p)) return NULL;
        while (p < end && isdigit((unsigned char)*p)) ++p;
    }
    return p;
}

static int act_tool_part(act_tools *t, const char *v, size_t len, int index) {
    const char *id = NULL, *name = NULL, *args = NULL;
    size_t il = 0, nl = 0, al = 0;
    if (index < 0 || index >= 128 || t->bytes > 524288 || len > 524288 - t->bytes) return -1;
    t->bytes += len;
    act_call *call = &t->calls[index];
    if (!call->seen) { ++t->count; call->seen = 1; }
    if (!idletoken_json_obj_str(v, len, "id", &id, &il) && act_visible(id, il)) call->id = 1;
    const char *fn = idletoken_json_obj_get(v, len, "function");
    if (!fn) return 0;
    long fl = idletoken_json_value_len(fn, v + len);
    if (*fn != '{' || fl <= 0) return -1;
    if (!idletoken_json_obj_str(fn, (size_t)fl, "name", &name, &nl) && act_visible(name, nl)) call->name = 1;
    if (idletoken_json_obj_str(fn, (size_t)fl, "arguments", &args, &al) || !al) return 0;
    if (call->length + al > call->capacity) {
        size_t cap = call->capacity ? call->capacity : 256;
        while (cap < call->length + al) cap *= 2;
        char *next = malloc(cap);
        if (!next) return -1;
        if (call->json) {
            memcpy(next, call->json, call->length);
            idletoken_secure_zero(call->json, call->length);
            free(call->json);
        }
        call->json = next;
        call->capacity = cap;
    }
    memcpy(call->json + call->length, args, al);
    call->length += al;
    return 0;
}

static void act_tool_delta(act_tools *t, const char *array, size_t len, int stream) {
    if (t->invalid || !array || !len) return;
    const char *end = array + len, *p = act_skip(array + 1, end);
    int position = 0;
    if (*array != '[' || p == end) { t->invalid = 1; return; }
    while (p < end && *p != ']') {
        long n = idletoken_json_value_len(p, end);
        if (n <= 0 || *p != '{') { t->invalid = 1; return; }
        int index = position++;
        if (stream) {
            const char *i = idletoken_json_obj_get(p, (size_t)n, "index");
            if (!i || i >= p + n || !isdigit((unsigned char)*i)) { t->invalid = 1; return; }
            index = 0;
            while (i < p + n && isdigit((unsigned char)*i)) {
                index = 10 * index + *i++ - '0';
                if (index >= 128) { t->invalid = 1; return; }
            }
        }
        if (act_tool_part(t, p, (size_t)n, index)) { t->invalid = 1; return; }
        p = act_skip(p + n, end);
        if (p < end && *p == ']') break;
        if (p == end || *p++ != ',') { t->invalid = 1; return; }
        p = act_skip(p, end);
        if (p == end || *p == ']') { t->invalid = 1; return; }
    }
    if (p == end || *p != ']') t->invalid = 1;
}

static int act_tool_finish(act_tools *t) {
    int valid = t->count > 0 && !t->invalid;
    for (int i = 0; i < 128; ++i) {
        act_call *c = &t->calls[i];
        if (!c->seen) continue;
        if (!c->id || !c->name || !c->length) valid = 0;
        if (!c->json) continue;
        size_t n = 0;
        char *decoded = valid ? idletoken_json_unescape(c->json, c->length, &n) : NULL;
        if (decoded) {
            const char *end = decoded + n, *p = act_skip(decoded, end);
            p = p != end && *p == '{' ? act_value(p, end, 0) : NULL;
            valid = p && act_skip(p, end) == end;
            idletoken_secure_zero(decoded, n);
            free(decoded);
        } else valid = 0;
        idletoken_secure_zero(c->json, c->length);
        free(c->json);
    }
    return valid;
}

static int act_answer(const char *text, size_t n, const char *calls, size_t len,
                      int finish_text, int finish_tools) {
    if (!calls || len <= 2) return finish_text && act_visible(text, n);
    if (!finish_tools) return 0;
    act_tools t = {0};
    act_tool_delta(&t, calls, len, 0);
    return act_tool_finish(&t);
}

#endif
