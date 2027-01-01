/* IDLETOKEN_SYNTHETIC_BACKEND_TEST_ONLY
 * Tiny deterministic native process for the offline CPU protocol fixture.
 * It recognizes exactly one synthetic payload. It cannot serve real weights. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(FIXTURE_REVISION) || !defined(FIXTURE_FAULT)
#error "Build this test program with stage.py"
#endif

int main(int argc, char **argv) {
    if (argc != 5) return 2;
    const int run = !strcmp(argv[1], "--execute");
    if (!run && strcmp(argv[1], "--plan")) return 2;
    const unsigned long ctx = strtoul(argv[2], NULL, 10);
    const unsigned long vram = strtoul(argv[3], NULL, 10);
    const unsigned long ram = strtoul(argv[4], NULL, 10);
    if (ctx != 32768 && ctx != 409600) return 2;
    if (run) {
        const char expected[] = "synthetic model data";
        char input[sizeof expected] = {0};
        const size_t count = fread(input, 1, sizeof input, stdin);
        if (count != sizeof expected - 1 || memcmp(input, expected, count)) return 3;
        if ((ram && ram < 64) || !strcmp(FIXTURE_FAULT, "start-failure")) return 4;
    }
    printf("{\"test\":\"IDLETOKEN_SYNTHETIC_BACKEND_TEST_ONLY\",\"revision\":\"%s\","
           "\"fault\":\"%s\",\"threads\":1,\"ctx\":%lu,\"ramBytes\":67108864,"
           "\"maxVramMb\":%lu,\"maxRamMb\":%lu,\"fits\":%s,\"result\":\"%s\"}\n",
           FIXTURE_REVISION, FIXTURE_FAULT, ctx, vram, ram, (!ram || ram >= 64) ? "true" : "false",
           run ? "OK" : "");
    return 0;
}
