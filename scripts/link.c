// link.c: LD_PRELOAD that puts p2p processes on one machine far apart. Every UDP message leaves over the process's one link
// of LINK_MBPS (150) and arrives LINK_MS (5) later, the baseline for every speed measurement; TCP, not delayed here, would
// win the race against QUIC and is refused. Only to test which nodes are picked: LINK_AT, a file with a line "port x y" for
// each process, its own LINK_PORT; then a message takes as many ms more as the two are apart. LINK_BLOCK: ports (comma
// separated) that can't be reached, as behind NATs hole punching can't cross. scripts/net.sh builds it.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <math.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <time.h>

struct pkt { struct pkt * next; int64_t due; int fd; struct msghdr m; struct iovec v; char buf[]; };
static struct pkt * queue, * last;      // by when they're due; last: of a queue that isn't empty
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cv;
static pthread_once_t once = PTHREAD_ONCE_INIT;
static ssize_t (*real)(int, const struct msghdr *, int);
static int64_t busy, delay_ns;
static double ns_per_byte, at[65536][2];
static int own, blocked[65536];

static double env(const char * k, double d) { const char * s = getenv(k); return s ? atof(s) : d; }
static int64_t now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000000000LL + t.tv_nsec; }

static void * pump(void * x) {
    prctl(PR_SET_TIMERSLACK, 1UL);
    pthread_mutex_lock(&mu);
    for (;;) {
        if (!queue) { pthread_cond_wait(&cv, &mu); continue; }
        if (queue->due > now()) {
            struct timespec t = {queue->due / 1000000000LL, queue->due % 1000000000LL};
            pthread_cond_timedwait(&cv, &mu, &t);
            continue;
        }
        struct pkt * p = queue;
        queue = p->next;
        pthread_mutex_unlock(&mu);
        for (int i = 0; i < 1000 && real(p->fd, &p->m, 0) < 0 && (errno == EAGAIN || errno == EINTR); i++) {
            nanosleep(&(struct timespec){0, 20000}, NULL);
        }
        free(p);
        pthread_mutex_lock(&mu);
    }
    return x;
}

static void init(void) {
    real = dlsym(RTLD_NEXT, "sendmsg");
    delay_ns = (int64_t) (env("LINK_MS", 5) * 1e6);
    ns_per_byte = 8e3 / env("LINK_MBPS", 150);
    own = (int) env("LINK_PORT", 0) & 65535;
    FILE * f = getenv("LINK_AT") ? fopen(getenv("LINK_AT"), "r") : NULL;
    double x, y;
    for (int p; f && fscanf(f, "%d %lf %lf", &p, &x, &y) == 3;) { at[p & 65535][0] = x; at[p & 65535][1] = y; }
    if (f) fclose(f);
    const char * s = getenv("LINK_BLOCK");
    for (char * end; s && *s; s = *end ? end + 1 : end) blocked[strtol(s, &end, 10) & 65535] = 1;
    pthread_condattr_t a;
    pthread_condattr_init(&a);
    pthread_condattr_setclock(&a, CLOCK_MONOTONIC);
    pthread_cond_init(&cv, &a);
    pthread_t t;
    pthread_create(&t, NULL, pump, NULL);
}

ssize_t sendmsg(int fd, const struct msghdr * m, int flags) {
    pthread_once(&once, init);
    int type = 0;
    socklen_t l = sizeof type;
    getsockopt(fd, SOL_SOCKET, SO_TYPE, &type, &l);
    if (type != SOCK_DGRAM) return real(fd, m, flags);
    size_t n = 0;
    for (size_t i = 0; i < m->msg_iovlen; i++) n += m->msg_iov[i].iov_len;
    const struct sockaddr_in * to = m->msg_name;
    const int port = to && to->sin_family == AF_INET ? ntohs(to->sin_port) : 0;
    if (blocked[port]) return (ssize_t) n;      // sent, as far as the sender can tell
    const size_t ctl = (n + 15) & ~15UL;
    struct pkt * p = malloc(sizeof *p + ctl + m->msg_controllen + m->msg_namelen + 16);
    char * b = p->buf;
    for (size_t i = 0; i < m->msg_iovlen; b += m->msg_iov[i++].iov_len) memcpy(b, m->msg_iov[i].iov_base, m->msg_iov[i].iov_len);
    p->fd = fd; p->m = *m; p->v = (struct iovec){p->buf, n};
    p->m.msg_iov = &p->v; p->m.msg_iovlen = 1;
    if (m->msg_controllen) p->m.msg_control = memcpy(p->buf + ctl, m->msg_control, m->msg_controllen);
    if (m->msg_namelen) p->m.msg_name = memcpy(p->buf + ctl + m->msg_controllen, m->msg_name, m->msg_namelen);
    const double apart = own && port ? hypot(at[own][0] - at[port][0], at[own][1] - at[port][1]) : 0;
    pthread_mutex_lock(&mu);
    const int64_t t = now();
    busy = (busy > t ? busy : t) + (int64_t) ((n + 42 * (n / 1452 + 1)) * ns_per_byte);   // with the packets' headers
    p->due = busy + delay_ns + (int64_t) (apart * 1e6);
    struct pkt ** q = queue && last->due <= p->due ? &last->next : &queue;   // mostly the last due
    while (*q && (*q)->due <= p->due) q = &(*q)->next;
    p->next = *q;
    *q = p;
    if (!p->next) last = p;
    pthread_cond_signal(&cv);
    pthread_mutex_unlock(&mu);
    return (ssize_t) n;
}

int connect(int fd, const struct sockaddr * to, socklen_t n) {
    static int (*real_connect)(int, const struct sockaddr *, socklen_t);
    if (!real_connect) real_connect = dlsym(RTLD_NEXT, "connect");
    int type = 0;
    socklen_t l = sizeof type;
    getsockopt(fd, SOL_SOCKET, SO_TYPE, &type, &l);
    if (to->sa_family == AF_INET && type == SOCK_STREAM) { errno = ECONNREFUSED; return -1; }
    return real_connect(fd, to, n);
}
