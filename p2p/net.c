/* NCCL network plugin "Coded" (p2p.net builds it): NCCL's messages between nodes over TCP, each coded losslessly on
 * the way (its 16-bit values split into byte planes, low bytes then high, each its own zstd frame: Huffman-coded
 * bytes, hardly a match searched (coder); raw when that isn't smaller). NCCL still sends and receives fixed sizes, so
 * receives are posted ahead as before; only the wire carries fewer bytes. One sender thread per process codes and
 * writes every connection's messages in the order NCCL gives them, as one uplink: at P2P_PP_MBPS (a rig's emulated
 * links) it paces them as such a link would. A thread per receiving connection reads and decodes eagerly. Host memory
 * only, as NCCL's own sockets. p2p_net_take_ahead: another sender in the process (p2p.route's prompts, over sockets of
 * their own) takes the paced uplink only when NCCL's messages leave it idle, and a share of it otherwise;
 * p2p_net_code / p2p_net_decode: its messages coded as NCCL's are. */
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <ifaddrs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

typedef enum { ncclSuccess = 0, ncclSystemError = 2, ncclInternalError = 3, ncclRemoteError = 6 } ncclResult_t;
typedef enum { NCCL_LOG_WARN = 2, NCCL_LOG_INFO = 3 } ncclDebugLogLevel;
typedef void (*ncclDebugLogger_t)(ncclDebugLogLevel level, unsigned long flags, const char* file, int line,
                                  const char* fmt, ...);
typedef enum { NCCL_NET_DEVICE_HOST = 0 } ncclNetDeviceType;
typedef struct { ncclNetDeviceType netDeviceType; int netDeviceVersion; void* handle; size_t size;
                 int needsProxyProgress; } ncclNetDeviceHandle_v8_t;
#define NCCL_PTR_HOST 0x1
#define NCCL_NET 16

typedef struct {        /* NCCL's ncclNetProperties_v8_t and ncclNet_v8_t (src/include/plugin/net/net_v8.h) */
  char* name; char* pciPath; uint64_t guid; int ptrSupport; int regIsGlobal; int speed; int port; float latency;
  int maxComms; int maxRecvs; ncclNetDeviceType netDeviceType; int netDeviceVersion;
} ncclNetProperties_v8_t;

typedef struct {
  const char* name;
  ncclResult_t (*init)(ncclDebugLogger_t logFunction);
  ncclResult_t (*devices)(int* ndev);
  ncclResult_t (*getProperties)(int dev, ncclNetProperties_v8_t* props);
  ncclResult_t (*listen)(int dev, void* handle, void** listenComm);
  ncclResult_t (*connect)(int dev, void* handle, void** sendComm, ncclNetDeviceHandle_v8_t** sendDevComm);
  ncclResult_t (*accept)(void* listenComm, void** recvComm, ncclNetDeviceHandle_v8_t** recvDevComm);
  ncclResult_t (*regMr)(void* comm, void* data, size_t size, int type, void** mhandle);
  ncclResult_t (*regMrDmaBuf)(void* comm, void* data, size_t size, int type, uint64_t offset, int fd, void** mhandle);
  ncclResult_t (*deregMr)(void* comm, void* mhandle);
  ncclResult_t (*isend)(void* sendComm, void* data, int size, int tag, void* mhandle, void** request);
  ncclResult_t (*irecv)(void* recvComm, int n, void** data, int* sizes, int* tags, void** mhandles, void** request);
  ncclResult_t (*iflush)(void* recvComm, int n, void** data, int* sizes, void** mhandles, void** request);
  ncclResult_t (*test)(void* request, int* done, int* sizes);
  ncclResult_t (*closeSend)(void* sendComm);
  ncclResult_t (*closeRecv)(void* recvComm);
  ncclResult_t (*closeListen)(void* listenComm);
  ncclResult_t (*getDeviceMr)(void* comm, void* mhandle, void** dptr_mhandle);
  ncclResult_t (*irecvConsumed)(void* recvComm, int n, void* request);
} ncclNet_v8_t;

/* libzstd's stable API (no headers installed) */
typedef struct ZSTD_CCtx_s ZSTD_CCtx;
typedef struct ZSTD_DCtx_s ZSTD_DCtx;
size_t ZSTD_compressBound(size_t srcSize);
unsigned ZSTD_isError(size_t code);
ZSTD_CCtx* ZSTD_createCCtx(void);
ZSTD_DCtx* ZSTD_createDCtx(void);
size_t ZSTD_CCtx_setParameter(ZSTD_CCtx* cctx, int param, int value);
size_t ZSTD_compress2(ZSTD_CCtx* cctx, void* dst, size_t dstCapacity, const void* src, size_t srcSize);
size_t ZSTD_decompressDCtx(ZSTD_DCtx* dctx, void* dst, size_t dstCapacity, const void* src, size_t srcSize);

#define LOG(level, ...) do { if (logger) logger(level, NCCL_NET, __FILE__, __LINE__, __VA_ARGS__); } while (0)
#define MAGIC 0x50325043u

typedef struct {        /* each message's header on the wire: its size, then its parts' (a raw message: one part) */
  uint32_t raw, part[2], flags;     /* flags: 1 in byte planes (part 0 low bytes, 1 high), 2 << j: plane j coded */
} frame_t;
typedef struct { uint32_t magic; struct sockaddr_in addr; } handle_t;
typedef struct { int fd; } listen_t;
typedef struct { int fd; } send_t;
typedef struct msg { struct msg* next; uint32_t size; char* data; } msg_t;
typedef struct req {        /* a send (its connection: send_t), a receive (recv_t), or a connection's close */
  struct req* next; int recv, done, size, got, close; void* data; void* conn; double ready;
} req_t;
typedef struct {
  int fd, dead; pthread_t thread; pthread_mutex_t lock;
  msg_t *msgs, *last_msg; req_t *posted, *last_posted;
} recv_t;

static ncclDebugLogger_t logger;
static struct sockaddr_in here;
static double mbps;
static pthread_mutex_t queue_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t queue_cond = PTHREAD_COND_INITIALIZER;
static req_t *queue, *queue_last;
static double link_free;                            /* when the paced uplink is free (queue_lock) */
static int unpaced;                 /* NCCL's messages given but not yet on the uplink's timeline (queue_lock) */
#define SLICE 250e-6                /* seconds take holds the uplink at once: a pass's message waits that */
#define CREDIT_MAX 4e-3             /* seconds of the uplink take may take at once ahead of NCCL's messages: */
                                    /* 2 ms gave 29%, not 40%, beside 4.4 ms passes' messages (bench) */
#define SPIN 1e-3                   /* s a thread polls for its next message before it sleeps */
#define SHARE 0.4                   /* the least share of a busy uplink p2p_net_take_ahead gets, unless asked more */
static double credit;               /* seconds of the uplink it may take ahead of NCCL's messages (queue_lock) */

static void earn(double t, double* last, double s) {  /* take's credit at share s since *last (queue_lock) */
  credit = credit + s * (t - *last) < CREDIT_MAX ? credit + s * (t - *last) : CREDIT_MAX;
  *last = t;
}

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

static int io_all(int fd, void* buf, size_t n, int out) {
  char* p = buf;
  while (n) {
    ssize_t k = out ? send(fd, p, n, MSG_NOSIGNAL) : recv(fd, p, n, 0);
    if (k < 0 && errno == EINTR) continue;
    if (k <= 0) return -1;
    p += k;
    n -= k;
  }
  return 0;
}

/* 16-bit values' low bytes, then their high bytes (split), and back (join) */
static void split(const unsigned char* in, unsigned char* out, size_t n) {
  for (size_t i = 0; i < n / 2; i++) { out[i] = in[2 * i]; out[n / 2 + i] = in[2 * i + 1]; }
}
static void join(const unsigned char* in, unsigned char* out, size_t n) {
  for (size_t i = 0; i < n / 2; i++) { out[2 * i] = in[i]; out[2 * i + 1] = in[n / 2 + i]; }
}

/* A coding context: zstd's quickest match search (level -100 skips nearly every byte) with its literals Huffman-coded
 * all the same (ZSTD_c_literalCompressionMode, 1002, experimental; level 1 where it is refused): a bf16 plane's bytes
 * hardly repeat (0.9% of the passes' rows), but their values are skewed. The passes' messages: 0.647 of the bytes at
 * 559 MB/s, against 0.662 at 267 MB/s at level 1 (s204). The frames decode as any zstd frame. */
static ZSTD_CCtx* coder(void) {
  ZSTD_CCtx* c = ZSTD_createCCtx();
  ZSTD_CCtx_setParameter(c, 100, ZSTD_isError(ZSTD_CCtx_setParameter(c, 1002, 1)) ? 1 : -100);  /* 100: the level */
  return c;
}

/* n bytes coded into frame (a frame_t, then its parts: two coded byte planes, or the raw bytes), which holds
 * sizeof(frame_t) + n + 2 * ZSTD_compressBound(n), planes n; the frame's size. */
static size_t code(ZSTD_CCtx* cctx, const void* data, size_t n, char* planes, char* frame, size_t cap) {
  frame_t* h = (frame_t*)frame;
  char* out = frame + sizeof(frame_t);
  *h = (frame_t){n, {n, 0}, 0};
  if (n >= 256 && n % 2 == 0) {     /* low bytes nearly random, high (sign, exponent) skewed: coded apart */
    split(data, (unsigned char*)planes, n);
    h->flags = 1;
    size_t at = 0, half = n / 2;
    for (int j = 0; j < 2; j++) {
      size_t k = ZSTD_compress2(cctx, out + at, cap - sizeof(frame_t) - at, planes + j * half, half);
      if (!ZSTD_isError(k) && k < half) {
        h->flags |= 2 << j;
      } else {
        memcpy(out + at, planes + j * half, half);
        k = half;
      }
      h->part[j] = k;
      at += k;
    }
  } else {
    memcpy(out, data, n);
  }
  return sizeof(frame_t) + h->part[0] + h->part[1];
}

/* The uplink: every connection's messages in NCCL's order, coded, then written as a link of P2P_PP_MBPS would. A
 * send is done once coded (NCCL may reuse its buffer); a close comes in the queue behind its connection's sends. */
static void* sender(void* arg) {
  (void)arg;
  prctl(PR_SET_TIMERSLACK, 1UL);                           /* sleeps end on time, not up to 50 us late */
  ZSTD_CCtx* cctx = coder();
  size_t cap = 0;
  char *planes = NULL, *frame = NULL;
  double coded = 0;                     /* when a sender coding each message as it can would have this one coded */
  for (;;) {
    pthread_mutex_lock(&queue_lock);
    if (!queue) {
      pthread_mutex_unlock(&queue_lock);
      for (double until = now() + SPIN; !__atomic_load_n(&queue, __ATOMIC_ACQUIRE) && now() < until;) {}
      pthread_mutex_lock(&queue_lock);
    }
    while (!queue) pthread_cond_wait(&queue_cond, &queue_lock);
    req_t* r = queue;
    queue = r->next;
    if (!queue) queue_last = NULL;
    pthread_mutex_unlock(&queue_lock);
    send_t* s = r->conn;
    double ready = r->ready;                   /* r is NCCL's once done */
    if (r->close) {
      pthread_mutex_lock(&queue_lock);
      unpaced--;
      pthread_mutex_unlock(&queue_lock);
      close(s->fd);
      free(s);
      free(r);
      continue;
    }
    size_t n = r->size, bound = sizeof(frame_t) + n + 2 * ZSTD_compressBound(n);
    if (bound > cap) {
      cap = bound;
      planes = realloc(planes, cap);
      frame = realloc(frame, cap);
    }
    double c0 = now();
    size_t total = code(cctx, r->data, n, planes, frame, cap);
    coded = (coded > ready ? coded : ready) + now() - c0;
    __atomic_store_n(&r->done, 1, __ATOMIC_RELEASE);      /* r is NCCL's from here (test frees it) */
    if (mbps <= 0) {
      pthread_mutex_lock(&queue_lock);
      unpaced--;
      pthread_mutex_unlock(&queue_lock);
    } else {     /* it has arrived once its last byte would, right behind the one before if coded by then: as a
                  * sender that codes each message, then sends it, coding the next meanwhile (s203: its coding came
                  * free, the link running from when NCCL gave it); the last SPIN s polled, as such a sender's core */
      double t, busy, took = total * 8 / (mbps * 1e6);
      pthread_mutex_lock(&queue_lock);
      busy = link_free = (link_free > coded ? link_free : coded) + took;
      unpaced--;
      pthread_mutex_unlock(&queue_lock);
      while ((t = now()) < busy)
        if (busy - t > SPIN) {
          struct timespec d = {0, (long)((busy - t - SPIN) * 1e9)};
          nanosleep(&d, NULL);
        }
    }
    if (io_all(s->fd, frame, total, 1)) LOG(NCCL_LOG_WARN, "NET/Coded: send failed: %s", strerror(errno));
  }
  return NULL;
}

/* A receiving connection: messages read and decoded as they come, kept until a receive takes them, in order. */
/* Polls fd up to SPIN s for data before a read sleeps on it: woken from a deep idle state a core codes and decodes a
 * pass's messages 3-6x slower (s203: 0.24 ms a 20 KB message against 0.06 awake), and a pass's pieces come close. */
static void await_data(int fd) {
  char b;
  for (double until = now() + SPIN; now() < until;)
    if (recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT) >= 0 || (errno != EAGAIN && errno != EWOULDBLOCK)) return;
}

static void* receiver(void* arg) {
  recv_t* c = arg;
  ZSTD_DCtx* dctx = ZSTD_createDCtx();
  size_t cap = 0;
  char *wire = NULL, *planes = NULL;
  for (;;) {
    frame_t h;
    await_data(c->fd);
    if (io_all(c->fd, &h, sizeof h, 0)) break;
    msg_t* m = malloc(sizeof(msg_t));
    m->next = NULL;
    m->size = h.raw;
    m->data = malloc(h.raw ? h.raw : 1);
    if (!(h.flags & 1)) {
      if (io_all(c->fd, m->data, h.raw, 0)) break;
    } else {
      size_t half = h.raw / 2, j, k = 0;
      if (h.raw > cap || h.part[0] > cap || h.part[1] > cap) {
        cap = h.raw > h.part[0] ? h.raw : h.part[0];
        cap = cap > h.part[1] ? cap : h.part[1];
        wire = realloc(wire, cap);
        planes = realloc(planes, cap);
      }
      for (j = 0; j < 2; j++) {
        char* plane = planes + j * half;
        if (io_all(c->fd, h.flags & (2 << j) ? wire : plane, h.part[j], 0)) break;
        if (h.flags & (2 << j) && (ZSTD_isError(k = ZSTD_decompressDCtx(dctx, plane, half, wire, h.part[j])) ||
                                   k != half)) break;
      }
      if (j < 2) {
        LOG(NCCL_LOG_WARN, "NET/Coded: a message failed to come or decode");
        break;
      }
      join((unsigned char*)planes, (unsigned char*)m->data, h.raw);
    }
    pthread_mutex_lock(&c->lock);
    if (c->last_msg) c->last_msg->next = m; else c->msgs = m;
    c->last_msg = m;
    pthread_mutex_unlock(&c->lock);
  }
  __atomic_store_n(&c->dead, 1, __ATOMIC_RELEASE);
  return NULL;
}

static int matches(const char* name, const char* want) {
  if (!want || !*want) return strcmp(name, "lo") != 0;
  int exclude = want[0] == '^', exact = want[exclude] == '=';
  const char* p = want + exclude + exact;
  int hit = 0;
  while (*p && !hit) {
    size_t len = strcspn(p, ",");
    hit = exact ? strlen(name) == len && !strncmp(name, p, len) : !strncmp(name, p, len);
    p += len + (p[len] == ',');
  }
  return exclude ? !hit : hit;
}

static ncclResult_t net_init(ncclDebugLogger_t logFunction) {
  logger = logFunction;
  struct ifaddrs *all, *a;
  if (getifaddrs(&all)) return ncclSystemError;
  const char* want = getenv("NCCL_SOCKET_IFNAME");
  for (int pass = 0; pass < 2 && !here.sin_family; pass++)       /* the second pass: any IPv4 address, loopback too */
    for (a = all; a; a = a->ifa_next)
      if (a->ifa_addr && a->ifa_addr->sa_family == AF_INET && (pass || matches(a->ifa_name, want))) {
        memcpy(&here, a->ifa_addr, sizeof here);
        break;
      }
  freeifaddrs(all);
  const char* rate = getenv("P2P_PP_MBPS");
  mbps = rate ? atof(rate) : 0;
  pthread_t t;
  if (pthread_create(&t, NULL, sender, NULL)) return ncclSystemError;
  pthread_detach(t);
  LOG(NCCL_LOG_INFO, "NET/Coded: %s, uplink %.0f Mbit/s", inet_ntoa(here.sin_addr), mbps);
  return ncclSuccess;
}

static ncclResult_t net_devices(int* ndev) { *ndev = 1; return ncclSuccess; }

static ncclResult_t net_properties(int dev, ncclNetProperties_v8_t* p) {
  (void)dev;
  memset(p, 0, sizeof *p);
  p->name = "coded";
  p->ptrSupport = NCCL_PTR_HOST;
  p->speed = 10000;
  p->maxComms = 65536;
  p->maxRecvs = 1;
  p->netDeviceType = NCCL_NET_DEVICE_HOST;
  return ncclSuccess;
}

static ncclResult_t net_listen(int dev, void* handle, void** listenComm) {
  (void)dev;
  listen_t* l = calloc(1, sizeof *l);
  struct sockaddr_in a = here;
  socklen_t len = sizeof a;
  a.sin_port = 0;
  l->fd = socket(AF_INET, SOCK_STREAM, 0);
  if (l->fd < 0 || bind(l->fd, (struct sockaddr*)&a, sizeof a) || listen(l->fd, 64) ||
      getsockname(l->fd, (struct sockaddr*)&a, &len)) return ncclSystemError;
  fcntl(l->fd, F_SETFL, fcntl(l->fd, F_GETFL) | O_NONBLOCK);     /* accept must not block (NCCL calls it again) */
  handle_t* h = handle;
  h->magic = MAGIC;
  h->addr = a;
  *listenComm = l;
  return ncclSuccess;
}

static void nodelay(int fd) {
  int one = 1;
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
}

static ncclResult_t net_connect(int dev, void* handle, void** sendComm, ncclNetDeviceHandle_v8_t** devComm) {
  (void)dev; (void)devComm;
  handle_t* h = handle;
  if (h->magic != MAGIC) return ncclInternalError;
  send_t* s = calloc(1, sizeof *s);
  s->fd = socket(AF_INET, SOCK_STREAM, 0);       /* a connect completes in the peer's kernel, before its accept */
  if (s->fd < 0 || connect(s->fd, (struct sockaddr*)&h->addr, sizeof h->addr)) {
    LOG(NCCL_LOG_WARN, "NET/Coded: connect to %s:%d failed: %s", inet_ntoa(h->addr.sin_addr), ntohs(h->addr.sin_port),
        strerror(errno));
    return ncclSystemError;
  }
  nodelay(s->fd);
  *sendComm = s;
  return ncclSuccess;
}

static ncclResult_t net_accept(void* listenComm, void** recvComm, ncclNetDeviceHandle_v8_t** devComm) {
  (void)devComm;
  listen_t* l = listenComm;
  int fd = accept(l->fd, NULL, NULL);
  *recvComm = NULL;
  if (fd < 0) return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR ? ncclSuccess : ncclSystemError;
  fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) & ~O_NONBLOCK);
  nodelay(fd);
  recv_t* c = calloc(1, sizeof *c);
  c->fd = fd;
  pthread_mutex_init(&c->lock, NULL);
  if (pthread_create(&c->thread, NULL, receiver, c)) return ncclSystemError;
  *recvComm = c;
  return ncclSuccess;
}

static int registered;
static ncclResult_t net_reg(void* comm, void* data, size_t size, int type, void** mhandle) {
  (void)comm; (void)data; (void)size;
  if (type != NCCL_PTR_HOST) return ncclInternalError;
  *mhandle = &registered;
  return ncclSuccess;
}
static ncclResult_t net_reg_dmabuf(void* comm, void* data, size_t size, int type, uint64_t offset, int fd, void** mh) {
  (void)comm; (void)data; (void)size; (void)type; (void)offset; (void)fd; (void)mh;
  return ncclInternalError;
}
static ncclResult_t net_dereg(void* comm, void* mhandle) { (void)comm; (void)mhandle; return ncclSuccess; }

static void enqueue(req_t* r) {
  r->ready = now();
  pthread_mutex_lock(&queue_lock);
  if (queue_last) queue_last->next = r; else queue = r;
  queue_last = r;
  unpaced++;
  pthread_cond_signal(&queue_cond);
  pthread_mutex_unlock(&queue_lock);
}

static ncclResult_t net_isend(void* sendComm, void* data, int size, int tag, void* mhandle, void** request) {
  (void)tag; (void)mhandle;
  req_t* r = calloc(1, sizeof *r);
  r->conn = sendComm;
  r->data = data;
  r->size = size;
  enqueue(r);
  *request = r;
  return ncclSuccess;
}

static ncclResult_t net_irecv(void* recvComm, int n, void** data, int* sizes, int* tags, void** mh, void** request) {
  (void)tags; (void)mh;
  if (n != 1) return ncclInternalError;
  recv_t* c = recvComm;
  req_t* r = calloc(1, sizeof *r);
  r->recv = 1;
  r->data = data[0];
  r->size = sizes[0];
  r->conn = c;
  pthread_mutex_lock(&c->lock);
  if (c->last_posted) c->last_posted->next = r; else c->posted = r;
  c->last_posted = r;
  pthread_mutex_unlock(&c->lock);
  *request = r;
  return ncclSuccess;
}

static ncclResult_t net_flush(void* recvComm, int n, void** data, int* sizes, void** mh, void** request) {
  (void)recvComm; (void)n; (void)data; (void)sizes; (void)mh;
  *request = NULL;
  return ncclSuccess;
}

static ncclResult_t net_test(void* request, int* done, int* sizes) {
  req_t* r = request;
  if (r->recv) {                                /* receives take the messages come so far, in order */
    recv_t* c = r->conn;
    pthread_mutex_lock(&c->lock);
    while (c->posted && c->msgs) {
      req_t* p = c->posted;
      msg_t* m = c->msgs;
      if (!(c->posted = p->next)) c->last_posted = NULL;
      if (!(c->msgs = m->next)) c->last_msg = NULL;
      if ((int)m->size > p->size) {
        pthread_mutex_unlock(&c->lock);
        LOG(NCCL_LOG_WARN, "NET/Coded: a message of %u bytes for a receive of %d", m->size, p->size);
        return ncclInternalError;
      }
      memcpy(p->data, m->data, m->size);
      p->got = m->size;
      p->done = 1;
      free(m->data);
      free(m);
    }
    int dead = __atomic_load_n(&c->dead, __ATOMIC_ACQUIRE) && !r->done;
    pthread_mutex_unlock(&c->lock);
    if (dead) return ncclRemoteError;
  }
  *done = __atomic_load_n(&r->done, __ATOMIC_ACQUIRE);
  if (*done) {
    if (sizes) *sizes = r->recv ? r->got : r->size;
    free(r);
  }
  return ncclSuccess;
}

static ncclResult_t net_close_send(void* sendComm) {
  req_t* r = calloc(1, sizeof *r);               /* closed by the sender, behind this connection's messages */
  r->conn = sendComm;
  r->close = 1;
  enqueue(r);
  return ncclSuccess;
}

static ncclResult_t net_close_recv(void* recvComm) {
  recv_t* c = recvComm;
  shutdown(c->fd, SHUT_RDWR);
  pthread_join(c->thread, NULL);
  close(c->fd);
  for (msg_t* m = c->msgs; m;) { msg_t* next = m->next; free(m->data); free(m); m = next; }
  free(c);
  return ncclSuccess;
}

static ncclResult_t net_close_listen(void* listenComm) {
  listen_t* l = listenComm;
  close(l->fd);
  free(l);
  return ncclSuccess;
}

static ncclResult_t net_device_mr(void* comm, void* mhandle, void** dptr) {
  (void)comm; (void)mhandle;
  *dptr = NULL;
  return ncclSuccess;
}
static ncclResult_t net_consumed(void* recvComm, int n, void* request) {
  (void)recvComm; (void)n; (void)request;
  return ncclSuccess;
}

/* Another sender's messages coded as NCCL's are: the most bytes n bytes code to; n bytes at data coded into out (that
 * many bytes), the size; and out's n bytes decoded from size bytes at data: 0, -1 if they don't decode. */
__attribute__((visibility("default"))) size_t p2p_net_bound(size_t n) {
  return sizeof(frame_t) + n + 2 * ZSTD_compressBound(n);
}
static __thread ZSTD_CCtx* own_cctx;
static __thread ZSTD_DCtx* own_dctx;
static __thread char* own_planes;
static __thread size_t own_cap;
static char* own(size_t n) {        /* this thread's planes, at least n bytes */
  if (n > own_cap) {
    own_cap = n;
    own_planes = realloc(own_planes, n);
  }
  return own_planes;
}
__attribute__((visibility("default"))) size_t p2p_net_code(const void* data, size_t n, void* out) {
  if (!own_cctx) own_cctx = coder();
  return code(own_cctx, data, n, own(n), out, p2p_net_bound(n));
}
__attribute__((visibility("default"))) int p2p_net_decode(const void* data, size_t size, void* out, size_t n) {
  frame_t h;
  if (size < sizeof h) return -1;
  memcpy(&h, data, sizeof h);
  const char* in = (const char*)data + sizeof h;
  if (h.raw != n || sizeof h + (size_t)h.part[0] + h.part[1] != size) return -1;
  if (!(h.flags & 1)) {
    memcpy(out, in, n);
    return 0;
  }
  if (!own_dctx) own_dctx = ZSTD_createDCtx();
  size_t half = n / 2, k;
  char* planes = own(n);
  for (int j = 0; j < 2; j++, in += h.part[j - 1]) {
    if (!(h.flags & (2 << j))) {
      if (h.part[j] != half) return -1;
      memcpy(planes + j * half, in, half);
    } else if (ZSTD_isError(k = ZSTD_decompressDCtx(own_dctx, planes + j * half, half, in, h.part[j])) || k != half) {
      return -1;
    }
  }
  join((unsigned char*)planes, out, n);
  return 0;
}

/* Another sender's n bytes on this uplink, behind NCCL's: holds it SLICE at a time, each once no NCCL message waits
 * to go on it (being coded included) and it is idle, the next right behind the last thing on it (its own slice or a
 * message NCCL gave meanwhile); or ahead of NCCL's waiting messages, as much as its credit, which it earns at share s
 * of the time it waits or sends (up to CREDIT_MAX) and spends on every slice: so it gets the idle uplink, and at least
 * s of a busy one (SHARE, or the caller's). Returns once they would have left, for the caller to send them; -1 at
 * once if the uplink isn't paced (P2P_PP_MBPS). Held whole, 64 KB at 150 Mbit/s kept every pass's message behind it 3.5 ms (the head's rounds
 * too: decode at 75% while long prompts came, s195); 8 KB a call: long prompts +66% (s196); share 0: at 48 decoding a
 * node's uplink was ~75% passes', prompts took 50 s, not 15 (s197). */
static int take(double n, double s) {
  if (mbps <= 0) return -1;
  static __thread int slack;
  if (!slack) slack = !prctl(PR_SET_TIMERSLACK, 1UL);    /* the caller's sleeps end on time */
  double left = n * 8 / (mbps * 1e6), end = 0, t, last = now();
  while (left > 0) {
    pthread_mutex_lock(&queue_lock);
    t = now();
    double took = left < SLICE ? left : SLICE;
    earn(t, &last, s);
    int idle = !unpaced && link_free <= t;
    if (idle || (s > 0 && credit >= took)) {
      double at = !idle ? (link_free > t ? link_free : t) : end && link_free > t - SLICE ? link_free : t;
      if (!idle) took = left < credit ? left : credit;   /* all it may at once: NCCL's next message goes behind it */
      credit = credit > took ? credit - took : 0;
      end = link_free = at + took;
      left -= took;
      pthread_mutex_unlock(&queue_lock);
    } else {
      double wake = link_free > t ? link_free : t + 20e-6;
      if (s > 0 && t + (took - credit) / s < wake) wake = t + (took - credit) / s;
      pthread_mutex_unlock(&queue_lock);
      struct timespec d = {0, (long)((wake - t) * 1e9)};
      nanosleep(&d, NULL);
      continue;
    }
    while ((t = now()) < end) {
      struct timespec d = {0, (long)((end - t) * 1e9)};
      nanosleep(&d, NULL);
    }
  }
  pthread_mutex_lock(&queue_lock);
  earn(now(), &last, s);
  pthread_mutex_unlock(&queue_lock);
  return 0;
}

/* take in a thread of its own, in order: p2p.route's sender asks for a message's uplink (p2p_net_take_ahead,
 * a ticket at once), codes the next meanwhile, then waits for the ticket (p2p_net_take_wait) and sends: its own work
 * (coding, the GIL, sends) no longer leaves the uplink idle (a 16-row piece: ~3 ms of it beside 7 on the uplink, and
 * coding at 70-80 MB/s in a node, s199/s200). */
static pthread_mutex_t ahead_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t ahead_cond = PTHREAD_COND_INITIALIZER;
static double ahead[256], ahead_share[256];        /* bytes asked for, and their least share, by ticket (ahead_lock) */
static long asked, done_ahead;                      /* tickets given, and done */

static void* taker(void* arg) {
  (void)arg;
  for (long i = 0;; i++) {
    pthread_mutex_lock(&ahead_lock);
    while (asked == i) pthread_cond_wait(&ahead_cond, &ahead_lock);
    double n = ahead[i % 256], s = ahead_share[i % 256];
    pthread_mutex_unlock(&ahead_lock);
    take(n, s);
    pthread_mutex_lock(&ahead_lock);
    done_ahead = i + 1;
    pthread_cond_broadcast(&ahead_cond);
    pthread_mutex_unlock(&ahead_lock);
  }
  return NULL;
}

static void start_taker(void) {
  pthread_t t;
  if (!pthread_create(&t, NULL, taker, NULL)) pthread_detach(t);
}

__attribute__((visibility("default"))) long p2p_net_take_ahead(double n, double s) {  /* s <= 0: share */
  static pthread_once_t once = PTHREAD_ONCE_INIT;
  pthread_once(&once, start_taker);
  pthread_mutex_lock(&ahead_lock);
  while (asked - done_ahead >= 256) pthread_cond_wait(&ahead_cond, &ahead_lock);
  ahead[asked % 256] = n;
  ahead_share[asked % 256] = s > 0 ? s : SHARE;
  long ticket = ++asked;
  pthread_cond_broadcast(&ahead_cond);
  pthread_mutex_unlock(&ahead_lock);
  return ticket;
}

__attribute__((visibility("default"))) void p2p_net_take_wait(long ticket) {
  pthread_mutex_lock(&ahead_lock);
  while (done_ahead < ticket) pthread_cond_wait(&ahead_cond, &ahead_lock);
  pthread_mutex_unlock(&ahead_lock);
}

__attribute__((visibility("default"))) ncclNet_v8_t ncclNetPlugin_v8 = {
  "Coded", net_init, net_devices, net_properties, net_listen, net_connect, net_accept, net_reg, net_reg_dmabuf,
  net_dereg, net_isend, net_irecv, net_flush, net_test, net_close_send, net_close_recv, net_close_listen,
  net_device_mr, net_consumed,
};
