#ifndef IDLETOKEN_LOCAL_PROCESS_H
#define IDLETOKEN_LOCAL_PROCESS_H
#include "idletoken_local_sidecar.h"

/* The launch descriptor is copied. A successful open is a ready, PID-bound
 * process. An interrupted load and every failed admission reap the child. */
int local_child_open(const idletoken_local_package *p, const char *bin,
                     const char *weights, unsigned port, uint32_t ctx);
int local_child_live(void);
void local_child_close(void);
/* Close the adapter and report an explicit desktop stop followed by an
 * observed, timely exit of the ready child. No shutdown retry is implied. */
int local_child_close_checked(void);
const char *local_child_endpoint(void);
int local_child_vision(void);
unsigned local_child_app_features(void);
int local_parent_live(void);
void local_request_stop(void);
void local_nap(int ms);
long long local_now_ms(void);
#endif
