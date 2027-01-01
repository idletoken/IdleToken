/* HTTP stream transport only. */
#ifndef IDLETOKEN_LOCAL_NET_H
#define IDLETOKEN_LOCAL_NET_H

#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

ssize_t idletoken_sendall(int fd, const void *buf, size_t n);
ssize_t idletoken_recvall(int fd, void *buf, size_t n);
int idletoken_peer_closed(int fd);
int idletoken_listen_tcp(const char *bind_addr);
int idletoken_listen_tcp_owned(const char *bind_addr, int *bound_port);
int idletoken_set_recv_timeout(int fd, int timeout_ms);
int idletoken_get_recv_timeout(int fd, int *out_ms);
int idletoken_accept_tcp(int listener);
int idletoken_accept_tcp_timeout(int listener, int timeout_ms);
int idletoken_peer_ip(int fd, char *out, size_t cap);
int idletoken_connect_tcp(const char *peer_addr);
int idletoken_is_unix_socket(int fd);
int idletoken_connect_unix(const char *path);
void idletoken_close_fd(int fd);

#endif
