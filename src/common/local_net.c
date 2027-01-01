/* Shared socket primitives for the loopback APIs. */
#include "idletoken_local_net.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
  #include <winsock2.h>
  #include <ws2tcpip.h>
  /* afunix.h names types declared in winsock2.h, so it has to come after it.
   * Present since the Windows 10 SDK; a toolchain without it still builds —
   * idletoken_connect_unix then fails with a sentence at run time rather than
   * breaking the build for everyone. */
  #if defined(__has_include)
    #if __has_include(<afunix.h>)
      #include <afunix.h>
      #define IDLETOKEN_HAVE_AFUNIX 1
    #endif
  #endif
  #ifndef MSG_NOSIGNAL
  #define MSG_NOSIGNAL 0        /* Windows has no SIGPIPE */
  #endif
  #define closesock(fd) closesocket((SOCKET)(fd))
  /* WSAStartup must run once before any socket call. */
  static void ensure_wsa(void) {
      static int inited = 0;
      if (!inited) { WSADATA w; WSAStartup(MAKEWORD(2, 2), &w); inited = 1; }
  }
  /* Winsock reports failures through WSAGetLastError(), not errno.  Most
   * callers deliberately use the POSIX-shaped net API and print strerror,
   * so leaving errno untouched turns a filtered coordinator port into a
   * misleading "Invalid argument" (usually residue from parse_addr). */
  static int socket_errno(void) {
      switch (WSAGetLastError()) {
          case WSAEACCES:       return EACCES;
          case WSAEADDRINUSE:   return EADDRINUSE;
          case WSAECONNREFUSED: return ECONNREFUSED;
          case WSAECONNRESET:   return ECONNRESET;
          case WSAEHOSTUNREACH: return EHOSTUNREACH;
          case WSAEINTR:        return EINTR;
          case WSAENETUNREACH:  return ENETUNREACH;
          case WSAETIMEDOUT:    return ETIMEDOUT;
          case WSAEWOULDBLOCK:  return EWOULDBLOCK;
          default:              return EIO;
      }
  }
#else
  #include <arpa/inet.h>
  #include <fcntl.h>
  #include <netdb.h>
  #include <netinet/in.h>
  #include <netinet/tcp.h>
  #include <sys/socket.h>
  #include <sys/stat.h>     /* chmod — the socket file IS the access control */
  #include <sys/time.h>
  #include <sys/un.h>
  #include <unistd.h>
  #define IDLETOKEN_HAVE_AFUNIX 1
  #define closesock(fd) close(fd)
  static void ensure_wsa(void) {}
#endif

ssize_t idletoken_sendall(int fd, const void *buf, size_t n) {
    const unsigned char *p = (const unsigned char *)buf;
    size_t sent = 0;
    while (sent < n) {
        ssize_t r = send(fd, (const char *)(p + sent), (int)(n - sent), MSG_NOSIGNAL);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) { errno = EPIPE; return -1; }
        sent += (size_t)r;
    }
    return (ssize_t)sent;
}

/* Has the peer closed its end? Non-blocking, never consumes data.
 *
 * Exists so a long generation stops when nobody is listening any more. The
 * streaming path notices a hang-up because its writes fail, but a non-stream
 * request writes nothing until it is done -- so it used to decode to the very
 * end for a client that left, which with an unbounded --max-decode means
 * occupying the whole cluster for hours over an answer no one will read.
 *
 * Only a genuine EOF counts. Readable-with-data is NOT treated as closed: an
 * HTTP/1.1 client may pipeline the next request onto the same connection, and
 * killing a live generation for that would be far worse than the waste.
 * Returns 1 = closed, 0 = still open or unknown (always fail open). */
int idletoken_peer_closed(int fd) {
    if (fd < 0) return 0;
    fd_set rd;
    struct timeval tv = { 0, 0 };
    FD_ZERO(&rd);
#ifdef _WIN32
    FD_SET((SOCKET)fd, &rd);
#else
    if (fd >= FD_SETSIZE) return 0;   /* select() cannot express it; assume open */
    FD_SET(fd, &rd);
#endif
    int n = select(fd + 1, &rd, NULL, NULL, &tv);
    if (n <= 0) return 0;             /* not readable => no EOF pending */
    char b;
    ssize_t r = recv(fd, &b, 1, MSG_PEEK);
    if (r == 0) return 1;             /* orderly shutdown */
    if (r < 0) {
#ifdef _WIN32
        return WSAGetLastError() != WSAEWOULDBLOCK;
#else
        return !(errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR);
#endif
    }
    return 0;                         /* real data waiting (pipelined request) */
}

ssize_t idletoken_recvall(int fd, void *buf, size_t n) {
    unsigned char *p = (unsigned char *)buf;
    size_t got = 0;
    while (got < n) {
        ssize_t r = recv(fd, (char *)(p + got), (int)(n - got), 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) {
            /* EOF mid-message — caller can decide if partial bytes are useful */
            errno = ECONNRESET;
            return (ssize_t)got;
        }
        got += (size_t)r;
    }
    return (ssize_t)got;
}

/* Parse "host:port" → host (in 256-byte buffer) + port. Returns 0 / -1. */
static int parse_addr(const char *s, char host_out[256], int *port_out) {
    if (!s || !host_out || !port_out) { errno = EINVAL; return -1; }
    const char *colon = strrchr(s, ':');
    if (!colon) { errno = EINVAL; return -1; }
    size_t hlen = (size_t)(colon - s);
    if (hlen >= 256) { errno = ENAMETOOLONG; return -1; }
    memcpy(host_out, s, hlen);
    host_out[hlen] = '\0';
    char *endp = NULL;
    long p = strtol(colon + 1, &endp, 10);
    /* Allow port 0: an ephemeral bind (the OS picks a free port), used by the
     * discovery resolver's UDP socket and by tests. connect() to 0 simply
     * fails downstream, so this stays safe for the connect path. */
    if (!endp || *endp != '\0' || p < 0 || p > 65535) { errno = EINVAL; return -1; }
    *port_out = (int)p;
    return 0;
}

static int listen_tcp_impl(const char *bind_addr, int *bound_port) {
    ensure_wsa();
    char host[256] = "";
    int port = 0;
    if (parse_addr(bind_addr, host, &port) != 0) return -1;

    /* If host is "0.0.0.0" or "*" or empty, listen on INADDR_ANY. Else
     * resolve to a specific interface. */
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family   = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags    = AI_PASSIVE | AI_NUMERICSERV;
    char port_str[16];
    snprintf(port_str, sizeof(port_str), "%d", port);
    const char *node = (host[0] == '\0' || !strcmp(host, "0.0.0.0") || !strcmp(host, "*"))
                       ? NULL : host;
    if (bound_port) {
        /* An advertised listener belongs to an already selected IPv4 route.
         * getaddrinfo accepts hostnames and shorthand such as "0" (any NIC)
         * even with AI_NUMERICHOST on some platforms. Require the same
         * canonical representation as idletoken_socket_local_ipv4. */
        struct in_addr ip;
        char canonical[INET_ADDRSTRLEN];
        if (!node || inet_pton(AF_INET, node, &ip) != 1 || ip.s_addr == INADDR_ANY ||
            !inet_ntop(AF_INET, &ip, canonical, sizeof(canonical)) ||
            strcmp(canonical, node) != 0) {
            errno = EINVAL;
            return -1;
        }
        hints.ai_flags |= AI_NUMERICHOST;
    }
    int gai = getaddrinfo(node, port_str, &hints, &res);
    if (gai != 0) { fprintf(stderr, "idletoken-net: getaddrinfo(%s): %s\n", bind_addr, gai_strerror(gai)); errno = EINVAL; return -1; }

    /* A restarted coordinator must be able to take the port back even
     * while the previous engine is finishing its shutdown. */
#ifdef _WIN32
    int fd = (int)(bound_port
        ? WSASocketW(res->ai_family, res->ai_socktype, res->ai_protocol, NULL, 0,
                     WSA_FLAG_OVERLAPPED | WSA_FLAG_NO_HANDLE_INHERIT)
        : socket(res->ai_family, res->ai_socktype, res->ai_protocol));
    if (fd < 0) { int e = socket_errno(); freeaddrinfo(res); errno = e; return -1; }
#else
    int type = res->ai_socktype;
#ifdef SOCK_CLOEXEC
    if (bound_port) type |= SOCK_CLOEXEC;
#endif
    int fd = socket(res->ai_family, type, res->ai_protocol);
    if (fd < 0) { int e = errno; freeaddrinfo(res); errno = e; return -1; }
#endif

    int one = 1;
#if !defined(_WIN32) && !defined(SOCK_CLOEXEC)
    if (bound_port && fcntl(fd, F_SETFD, FD_CLOEXEC) != 0) goto fail;
#endif
#ifdef _WIN32
    if (bound_port) {
        /* Winsock's SO_REUSEADDR can allow a second bind to a live endpoint.
         * An address we advertise to other machines must be ours alone. */
        if (setsockopt(fd, SOL_SOCKET, SO_EXCLUSIVEADDRUSE,
                       (const char *)&one, sizeof(one)) != 0)
            goto fail;
    } else
#endif
    {
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, (const char *)&one, sizeof(one));
    }
    if (bind(fd, res->ai_addr, res->ai_addrlen) != 0 || listen(fd, 16) != 0)
        goto fail;
    if (bound_port) {
        struct sockaddr_in addr;
        socklen_t len = sizeof(addr);
        if (getsockname(fd, (struct sockaddr *)&addr, &len) != 0) goto fail;
        *bound_port = ntohs(addr.sin_port);
    }
    freeaddrinfo(res);
    return fd;

fail: {
#ifdef _WIN32
        int saved = socket_errno();
#else
        int saved = errno;
#endif
        closesock(fd);
        freeaddrinfo(res);
        errno = saved;
        return -1;
    }
}

int idletoken_listen_tcp(const char *bind_addr) {
    return listen_tcp_impl(bind_addr, NULL);
}

int idletoken_listen_tcp_owned(const char *bind_addr, int *bound_port) {
    if (!bound_port) { errno = EINVAL; return -1; }
    *bound_port = 0;
    return listen_tcp_impl(bind_addr, bound_port);
}

int idletoken_accept_tcp(int listener) {
    /* sockaddr_storage, NOT sockaddr_in: the header promises this accept is
     * address-family agnostic, and the coordinator points it at an AF_UNIX
     * listener (--api-unix) whose peer address is a sockaddr_un of up to
     * ~110 bytes. With a 16-byte sockaddr_in here, Windows' afunix provider
     * wrote the peer path over the stack — return address included — and the
     * coordinator died with a wild jump (BEX64/c0000005) on the FIRST request
     * some machines' curl sent through the socket, while the same binary on
     * another user's path length served fine (two test machines whose
     * accounts differ only in name length, 2026-08-21).
     * A crash that depends on the USERNAME length is what an undersized
     * accept buffer looks like. */
    struct sockaddr_storage peer;
    socklen_t plen = sizeof(peer);
    int fd = accept(listener, (struct sockaddr *)&peer, &plen);
    if (fd < 0) return -1;
    int one = 1;
    /* Harmlessly fails on non-TCP families; the return is ignored on purpose. */
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, sizeof(one));
    return fd;
}

int idletoken_set_recv_timeout(int fd, int timeout_ms) {
    if (fd < 0) { errno = EINVAL; return -1; }
#ifdef _WIN32
    DWORD tv = timeout_ms > 0 ? (DWORD)timeout_ms : 0;
    return setsockopt((SOCKET)fd, SOL_SOCKET, SO_RCVTIMEO,
                      (const char *)&tv, sizeof(tv)) == 0 ? 0 : -1;
#else
    struct timeval tv;
    tv.tv_sec  = timeout_ms > 0 ? timeout_ms / 1000 : 0;
    tv.tv_usec = timeout_ms > 0 ? (timeout_ms % 1000) * 1000 : 0;
    return setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) == 0 ? 0 : -1;
#endif
}

int idletoken_get_recv_timeout(int fd, int *out_ms) {
    if (fd < 0 || !out_ms) { errno = EINVAL; return -1; }
#ifdef _WIN32
    DWORD tv = 0;
    int len = (int)sizeof(tv);
    if (getsockopt((SOCKET)fd, SOL_SOCKET, SO_RCVTIMEO, (char *)&tv, &len) != 0)
        return -1;
    *out_ms = (int)tv;
#else
    struct timeval tv;
    socklen_t len = sizeof(tv);
    memset(&tv, 0, sizeof(tv));
    if (getsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, &len) != 0) return -1;
    *out_ms = (int)(tv.tv_sec * 1000 + tv.tv_usec / 1000);
#endif
    return 0;
}

int idletoken_accept_tcp_timeout(int listener, int timeout_ms) {
    if (listener < 0) { errno = EINVAL; return -1; }
#ifndef _WIN32
    if (listener >= FD_SETSIZE) return idletoken_accept_tcp(listener);
#endif
    for (;;) {
        fd_set rd;
        struct timeval tv;
        tv.tv_sec  = timeout_ms / 1000;
        tv.tv_usec = (timeout_ms % 1000) * 1000;
        FD_ZERO(&rd);
#ifdef _WIN32
        FD_SET((SOCKET)listener, &rd);
#else
        FD_SET(listener, &rd);
#endif
        int n = select(listener + 1, &rd, NULL, NULL, &tv);
        /* A signal is not a timeout: retrying would restart the full window,
         * but reporting -1 would read as a broken listener. Treat it as the
         * timeout expiring so the caller re-decides with its own clock. */
        if (n < 0 && errno == EINTR) return -2;
        if (n < 0) return -1;
        if (n == 0) return -2;
        return idletoken_accept_tcp(listener);
    }
}

int idletoken_peer_ip(int fd, char *out, size_t cap) {
    if (!out || cap == 0) { errno = EINVAL; return -1; }
    struct sockaddr_in pa;
    socklen_t plen = sizeof(pa);
    memset(&pa, 0, sizeof(pa));
    if (getpeername(fd, (struct sockaddr *)&pa, &plen) != 0) return -1;
    if (!inet_ntop(AF_INET, &pa.sin_addr, out, (socklen_t)cap)) return -1;
    return 0;
}

int idletoken_connect_tcp(const char *peer_addr) {
    ensure_wsa();
    char host[256] = "";
    int port = 0;
    if (parse_addr(peer_addr, host, &port) != 0) return -1;

    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family   = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags    = AI_NUMERICSERV;
    char port_str[16];
    snprintf(port_str, sizeof(port_str), "%d", port);
    const char *node = (host[0] == '\0') ? "127.0.0.1" : host;
    int gai = getaddrinfo(node, port_str, &hints, &res);
    if (gai != 0) { fprintf(stderr, "idletoken-net: getaddrinfo(%s): %s\n", peer_addr, gai_strerror(gai)); errno = EINVAL; return -1; }

    int fd = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (fd < 0) { int e = errno; freeaddrinfo(res); errno = e; return -1; }

    if (connect(fd, res->ai_addr, res->ai_addrlen) != 0) {
#ifdef _WIN32
        int wsa_error = WSAGetLastError();
        int e = socket_errno();
#else
        int e = errno;
#endif
        closesock(fd); freeaddrinfo(res); errno = e;
#ifdef _WIN32
        WSASetLastError(wsa_error);
#endif
        return -1;
    }
    freeaddrinfo(res);

    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, sizeof(one));
    return fd;
}

int idletoken_is_unix_socket(int fd) {
    struct sockaddr_storage addr;
    socklen_t n = sizeof addr;
    return getsockname(fd, (struct sockaddr *)&addr, &n) == 0 && addr.ss_family == AF_UNIX;
}

int idletoken_connect_unix(const char *path) {
#ifndef IDLETOKEN_HAVE_AFUNIX
    (void)path;
    fprintf(stderr, "idletoken-net: this build has no AF_UNIX support "
                    "(no afunix.h at compile time)\n");
    errno = EAFNOSUPPORT;
    return -1;
#else
    ensure_wsa();
    if (!path || !path[0]) { errno = EINVAL; return -1; }

    struct sockaddr_un sa;
    memset(&sa, 0, sizeof(sa));
    sa.sun_family = AF_UNIX;
    size_t n = strlen(path);
    /* sun_path is NOT a C string with room to spare: the terminator must fit
     * too, and the buffer is 104 bytes on macOS. A silently truncated path
     * would connect to the WRONG socket, so this is an error, not a clamp. */
    if (n + 1 > sizeof(sa.sun_path)) {
        fprintf(stderr, "idletoken-net: socket path is %zu bytes, the platform "
                        "allows %zu: %s\n", n, sizeof(sa.sun_path) - 1, path);
        errno = ENAMETOOLONG;
        return -1;
    }
    memcpy(sa.sun_path, path, n);

    int fd = (int)socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    if (connect(fd, (struct sockaddr *)&sa, (socklen_t)sizeof(sa)) != 0) {
        int e = errno;
#ifdef _WIN32
        int wsa_error = WSAGetLastError();
#endif
        closesock(fd); errno = e;
#ifdef _WIN32
        WSASetLastError(wsa_error);
#endif
        return -1;
    }
    return fd;
#endif
}

void idletoken_close_fd(int fd) {
    if (fd >= 0) closesock(fd);
}
