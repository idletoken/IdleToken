#ifndef IDLETOKEN_LOCAL_IDENTITY_H
#define IDLETOKEN_LOCAL_IDENTITY_H
#include <stdlib.h>
#include <string.h>

/* Launch correlation only. No file, machine identifier or credential. */
static inline const char *idletoken_local_instance(void) {
    const char *id = getenv("IDLETOKEN_INSTANCE");
    return id && strlen(id) == 32 && strspn(id, "0123456789abcdef") == 32 ? id : "";
}
#endif
