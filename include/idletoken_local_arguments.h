/* Shared local launch options. Match only a parsed option, never a value
 * that happens to look like a flag. */
#ifndef IDLETOKEN_LOCAL_ARGUMENTS_H
#define IDLETOKEN_LOCAL_ARGUMENTS_H

#include <limits.h>
#include <string.h>

enum local_argument {
    LA_SHAPE, LA_PACKAGE, LA_ENTRY, LA_BIN, LA_MODEL, LA_MODEL_ID, LA_QUANT,
    LA_ENGINE_PORT, LA_API_BIND, LA_CONTEXT, LA_DECODE, LA_VRAM, LA_RAM,
    LA_CC, LA_TARGET, LA_PROGRAM, LA_CONFIG,
    LA_COUNT
};

static enum local_argument local_launch_option(const char *name) {
    static const char *const keys[LA_COUNT] = {
        [LA_SHAPE] = "--local-shape", [LA_PACKAGE] = "--local-package",
        [LA_ENTRY] = "--local-entry", [LA_BIN] = "--engine-bin",
        [LA_MODEL] = "--model", [LA_MODEL_ID] = "--model-id", [LA_QUANT] = "--quant",
        [LA_ENGINE_PORT] = "--engine-port", [LA_API_BIND] = "--api-bind",
        [LA_CONTEXT] = "--ctx-size", [LA_DECODE] = "--max-decode",
        [LA_VRAM] = "--max-vram-mb", [LA_RAM] = "--max-ram-mb",
        [LA_CC] = "--local-cc", [LA_TARGET] = "--local-target",
        [LA_PROGRAM] = "--local-program-sha256", [LA_CONFIG] = "--local-config-sha256"
    };
    for (int i = 0; i < LA_COUNT; ++i)
        if (!strcmp(name, keys[i])) return (enum local_argument)i;
    return LA_COUNT;
}

/* Zero is meaningful. Empty, negative, fractional, malformed and
 * overflowing limits must never become an uncapped launch. */
static int local_decimal_span(const char *s, size_t len) {
    if (!s || !len) return -1;
    int n = 0;
    for (size_t i = 0; i < len; ++i) {
        int digit = s[i] - '0';
        if (digit < 0 || digit > 9 || n > (INT_MAX - digit) / 10) return -1;
        n = n * 10 + digit;
    }
    return n;
}

static int local_decimal(const char *s) {
    return s ? local_decimal_span(s, strlen(s)) : -1;
}

#endif
