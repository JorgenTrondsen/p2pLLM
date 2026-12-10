"""New requests' prompts go round outside SGLang's loop (P2P_PP_OVERTAKE), so no pass waits behind them.

A prompt goes round the ranks on links of its own (gloo, CPU threads): each rank runs its pieces as they come, into a
slot set aside for prompts, and sends its rows on. Once it is back the head samples its first token, streams it, and
lets the request straight into decode, every stage in the same round: its prefill is no pass, as each rank copies what
it made into the request's memory (_straight). The copied layer's K/V or state reaches its replica's rank sent, or made
there from that layer's input, whichever is fewer bytes. Prompts that begin with a kept one (a chat's next turn) start
from it (P2P_PP_PREFIX). Requests let in go into a microbatch of their own while the head keeps up, else join one
(P2P_PP_PAIR). Only plainly sampled requests go round so; the others, and prompts longer than the slots, go in the loop.
"""
from __future__ import annotations

import collections
import copy as _copy
import ctypes
import functools
import os
import sys
import time
import traceback

import torch
import torch.distributed as dist

from p2p import pp, route, stream
from p2p.route import S, partners, sources, targets

OOB_CHUNK = 64 << 10         # bytes of a prompt's rows a send; the uplink taken a slice at a time (8 KB: long +66%)
OOB_ROW_FRAMES = (10 << 20) // OOB_CHUNK    # receives kept posted on a rows link (10 MB: more than a round trip
OOB_HEADS = OOB_ROW_FRAMES   # carries at 150 Mbit/s), and prompts' headers
OOB_RID = 256                # the most bytes of a request's rid whose prompt goes round
OOB_PATIENCE = 30.0          # the s a prompt waiting for cells is passed by shorter ones
OOB_HEAD_ROWS = 2048         # the head's prompts' rows not yet sent beyond which it starts no longer one
OOB_STATE_PART = 256 << 10   # the bytes of a linear-attention state's message, so other prompts' pieces go between
OOB_ROW_CODED = 0.7          # a prompt's rows' coded share of their bytes (0.69 measured)
OOB_BATCH_ROWS = 256         # the most rows of prompts' pieces one forward takes
TAG_HEAD, TAG_ROWS = 1, 2    # a rows link's gloo tags: prompts' headers, their rows
OOB_HEAD_INTS = 9            # a prompt's header's ints (_header)
# Set otherwise only for tests at a tiny scale (P2P_PP_CONST):
PROMPT_PIECE = (4, 16)       # the rows of each piece a prompt goes round in, the last repeated
OOB_TOKENS = 1024            # K/V cells a prompt slot, shared by the prompts going round
OOB_BATCH = 16               # the most prompts whose next pieces a rank runs as one forward
SHORT_ROWS, SHORT_SHARE = 256, 0.8      # a prompt of up to this many rows left, alone, takes this share of the uplink
SWITCH = 0.0002              # the s a thread holding the GIL keeps it while another waits (the prompts' threads)
PREFIX_TOKENS = 65536        # cells of the prompts kept (P2P_PP_PREFIX), shared
PREFIX_BACK = 8              # a kept prompt's last tokens not kept (a chat template writes a turn's opening again)
PREFIX_MIN = 256             # the fewest tokens a kept prompt has
PROMPT_STATE = "auto"        # the copied layer's K/V or state for a prompt: sent where less, else made (tests: force)


class _State:
    prefix, pair = 0, "auto"    # settings (install)
    # Every rank: the prompts' slots, links and threads.
    rows = mamba = rows_cpu = cells = None  # each slot's request row and linear-attention slot, its K/V cells
    ready, groups, tx, heard, codec = False, {}, None, None, None     # links made (links): groups, thread queues
    pins = {}                 # (shape, dtype): pinned buffers the sending thread gave back; "events"
    queued = rows_sent = 0    # prompts' rows given to the sending thread, and sent (the head's uplink backlog)
    head_bytes = 0            # a prompt's header's bytes on a rows link
    rx = []                   # each receiving thread's prompts coming in (_lonely)
    queue = collections.deque()     # a rank: its prompts in the order heard, until each has run (_go)
    prompts = {}              # per request: its prompt as run here (a rank) or come back (the head), till its prefill
    owner = {}                # a rank: per slot, the request whose prompt holds it until its prefill copies it
    template = None           # an extend of SGLang's loop, which prompts' pieces are made from (_fb)
    leaves = None             # what the copied layer leaves a prompt (_left)
    forward = twin = False    # prompts' pieces run; the replica's rank runs one from the copied layer's input
    cu = [0]                  # the prompts' pieces a forward runs: their rows' bounds (_fla_indexed)
    in_forward = busy = False   # the target model's forward runs; the pump runs (_pump)
    straight = {}             # per request let in straight into decode: (its first token, its first pass's rows)
    own = set()               # requests let in that get a microbatch of their own (_elsewhere), till in it
    mb = None                 # the microbatch SGLang's loop is at (_next_batch)
    prefixed, keeps = {}, {}  # per request let in: (kept prompt, tokens) it starts from; where its prompt is kept
    pc_cells = pc_mamba = None      # the kept prompts' cells and linear-attention slots
    pc_at, pc_done = {}, {}   # per kept prompt: (its first cell, its tokens) as kept here; the last keep done here
    pieces = collections.Counter()  # what ran, which tests check (route.p2p_held)
    # The head.
    ok = False                # a prefill has gone round in the loop, so every rank has a template
    wait = collections.deque()      # requests held back, in order, each with whether its prompt goes round
    flight = {}               # per request whose prompt goes round: it, its slot, whether aborted
    coming, back = {}, collections.deque()  # prompts coming back, and come
    read = {}                 # per request held for a slot: when it was read (OOB_PATIENCE)
    free, room, held = collections.deque(), [], {}      # free slots, free stretches of cells, a taken slot's stretch
    slot_of = {}              # per request let in: its slot, until a pass of it has gone round
    unprefilled, old_unprefilled = set(), set()     # let in whose prefill hasn't run: prompts gone round, or not
    out = None                # the stream it sends prompts round on
    last = None               # the requests of the last prefill whose prompts went round (batch)
    first_out, first_now, firsts = [], {}, {}       # first passes to send; a prefill's first tokens; send offsets
    pc, pc_room, pc_free = {}, [], collections.deque()  # kept prompts: tokens, cells, version, uses; free room
    pc_versions, pc_index, pc_lengths = collections.Counter(), {}, collections.Counter()
    pc_users, pc_use, pc_clock = {}, {}, 0      # per request: the kept prompts it holds, the one it starts from


P = _State()


def install(on) -> None:
    """The hooks for prompts going round (route.install, with P2P_PP_OVERTAKE)."""
    P.prefix, P.pair = int(os.environ.get("P2P_PP_PREFIX", "0")), os.environ.get("P2P_PP_PAIR", "auto")
    assert P.pair in ("auto", "own", "join"), f"P2P_PP_PAIR={P.pair}: auto, own or join"
    assert PREFIX_BACK >= 1, "PREFIX_BACK >= 1: the draft model reads a token ahead"
    sys.setswitchinterval(SWITCH)           # the prompts' threads get the GIL this soon, not in 5 ms
    pp.ROUND, pp.IDLE, pp.ADMIT = _round, _pump, _admit
    on("mem_cache.memory_pool.ReqToTokenPool.__init__", _more_rows)
    on("mem_cache.memory_pool.HybridReqToTokenPool.__init__", _more_rows)
    for kind in ("tokens", "req_count", "mamba_slots"):
        on(f"managers.scheduler_components.pool_stats_observer.SchedulerPoolStatsObserver.session_held_{kind}",
           functools.partial(_set_aside, kind))
    on("managers.scheduler.Scheduler._create_generation_req", _created)
    on("managers.scheduler.Scheduler.get_next_batch_to_run", _next_batch)
    on("managers.scheduler.Scheduler._should_defer_prefill", _elsewhere)
    on("managers.scheduler.Scheduler.get_num_allocatable_reqs", _alone)
    _fla_indexed()
    if P.prefix:
        on("managers.schedule_batch.Req.init_next_round_input", _prefix_in)
        on("mem_cache.unified_radix_cache.UnifiedRadixCache.prefix_device_indices", _prefix_cells)
        on("mem_cache.unified_radix_cache.UnifiedRadixCache.on_release", _released)


def groups(scheduler) -> None:
    """Every rank, as the loop starts: a gloo group for each rows link (sender, receiver), on CPU threads (links)."""
    world = scheduler.pp_group.ranks
    pairs = [(i, d, "rows") for i in range(len(S.ranks)) for d in targets(S.ranks, i, False)]
    # With one NCCL communicator a group (the default group bound to a GPU), torch has a group's other ranks split it,
    # which its two never join (hung, s90): unbound meanwhile
    default = dist.distributed_c10d._get_default_group()
    bound, default.bound_device_id = default.bound_device_id, None
    try:
        P.groups = {x: dist.new_group(ranks=[world[x[0]], world[x[1]]], backend="gloo") for x in pairs}
    finally:
        default.bound_device_id = bound


def _more_rows(original, pool, *args, **kwargs):
    """SGLang's request rows (and a hybrid pool's linear-attention slots) P2P_PP_OVERTAKE more (and a slot for each
    prompt kept), which reserve takes before SGLang hands any out."""
    import inspect
    from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
    names = [n for n in ("size", "mamba_size") if n in inspect.signature(original).parameters]
    if isinstance(pool, HybridReqToTokenPool) and "mamba_size" not in names:     # its own __init__ added them
        return original(pool, *args, **kwargs)
    bound = inspect.signature(original).bind(pool, *args, **kwargs)
    for name in names:
        bound.arguments[name] += S.overtake + (P.prefix if name == "mamba_size" else 0)
    return original(*bound.args, **bound.kwargs)


def _set_aside(kind: str, original, observer, *args, **kwargs) -> int:
    """SGLang's count of its pools' memory held outside running requests, with the prompts' slots and the kept
    prompts': its check that every token, row and slot is accounted for finds no leak."""
    n = original(observer, *args, **kwargs)
    if P.rows_cpu is None:
        return n
    kept = {"tokens": 0 if P.pc_cells is None else P.pc_cells.numel(), "req_count": 0,
            "mamba_slots": 0 if P.pc_mamba is None else len(P.pc_mamba)}[kind]
    return n + kept + {"tokens": P.cells.numel(), "req_count": len(P.rows_cpu),
                       "mamba_slots": 0 if P.mamba is None else len(P.mamba)}[kind]


def reserve(scheduler) -> None:
    """Every rank alike, before any request: P2P_PP_OVERTAKE request rows (and linear-attention slots) and OOB_TOKENS
    K/V cells for each, the same on every rank; and the kept prompts' cells and slots (P2P_PP_PREFIX)."""
    runner = scheduler.tp_worker.model_runner
    pool, cells, k, t = runner.req_to_token_pool, runner.token_to_kv_pool_allocator, S.overtake, OOB_TOKENS
    assert getattr(cells, "page_size", 1) == 1, "P2P_PP_OVERTAKE needs pages of one token"
    rows, ids = pool.alloc_rows(k), cells.alloc(k * t)
    assert rows is not None and ids is not None, f"P2P_PP_OVERTAKE={k} prompts of {t} tokens: SGLang's pools are full"
    P.rows_cpu = torch.tensor(rows, dtype=torch.int64)
    P.rows, P.cells, P.room = P.rows_cpu.to(pool.req_to_token.device), ids.to(torch.int64), [[0, k * t]]
    if hasattr(pool, "mamba_allocator"):
        P.mamba = pool.mamba_allocator.alloc(k).to(device=P.rows.device, dtype=torch.int64)
        mapping = pool.req_index_to_mamba_index_mapping
        mapping[P.rows] = P.mamba.to(mapping.dtype)
    P.free = collections.deque(range(k))
    if P.prefix:
        ids = cells.alloc(PREFIX_TOKENS)
        assert ids is not None, f"PREFIX_TOKENS={PREFIX_TOKENS}: SGLang's pool is full"
        P.pc_cells, P.pc_room, P.pc_free = ids.to(torch.int64), [[0, PREFIX_TOKENS]], collections.deque(range(P.prefix))
        if hasattr(pool, "mamba_allocator"):
            P.pc_mamba = pool.mamba_allocator.alloc(P.prefix).to(device=P.rows.device, dtype=torch.int64)


def links() -> None:
    """The prompts' threads (route._links, at the first round): CPU threads, not the GPU (a receive queued on the GPU
    holds up every wait, and round the ring that can wait for itself): one sending in order (_send), one receiving
    from the rank before (_receiver); every message in OOB_CHUNK chunks (gloo takes a shorter one into a longer)."""
    import queue
    import threading
    me = S.scheduler.pp_group.rank_in_group
    P.tx, P.heard = queue.Queue(), queue.Queue()
    P.head_bytes = 8 * OOB_HEAD_INTS + OOB_RID
    P.codec = _codec()
    for fn, args in [(_sender, ()), (_receiver, (sources(S.ranks, me, False)[0],))]:
        threading.Thread(target=_fatal, args=(fn, *args), daemon=True, name=f"p2p{fn.__name__}").start()
    P.ready = True


def _fatal(fn, *args) -> None:
    """A thread that must not end: an error in it ends the process, which would else wait for it for good."""
    try:
        fn(*args)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)


def _sender() -> None:
    """The sending thread: a message once copied to pinned memory, its rows coded, the coded network's uplink taken for
    them in its own thread while it codes the next (passes first, a share aside); sends posted without waiting (a gloo
    send waits a round trip), fewest rows left first, a short prompt alone at SHORT_SHARE."""
    take, flying, waiting, ahead = _take(), collections.deque(), {}, None
    while True:
        if ahead is not None and not waiting and P.tx.empty():
            ahead = _posted(take, flying, *ahead)           # nothing to code meanwhile: its sends go now
        while not waiting or not P.tx.empty():
            rid, *message = P.tx.get()
            waiting.setdefault(rid, collections.deque()).append(message)
        rid = min(waiting, key=lambda k: waiting[k][0][0])
        _, done, sends, rows, size = waiting[rid].popleft()
        if not waiting[rid]:
            del waiting[rid]
        if ahead is not None and not done.query():
            ahead = _posted(take, flying, *ahead)           # its copy off the GPU isn't done: not behind it either
        done.synchronize()
        P.pins.setdefault("events", []).append(done)
        posts, ticket = [], 0
        least = SHORT_SHARE if 0 < size <= SHORT_ROWS and _lonely(rid, waiting) else 0.0
        for group, peer, t, tag in sends:
            coded = t if tag == TAG_HEAD or P.codec is None else _coded(t)
            if coded is not t:
                _unpinned(t)
            chunks = [coded] if tag == TAG_HEAD else _chunks(coded, OOB_CHUNK)
            last = t if coded is t and tag != TAG_HEAD else None         # given back once its last chunk is sent
            posts += [(group, peer, c, tag, coded, last if j == len(chunks) - 1 else None)
                      for j, c in enumerate(chunks)]
            if take is not None and tag != TAG_HEAD:
                ticket = take.p2p_net_take_ahead(float(coded.numel()), least)
        if ahead is not None:
            _posted(take, flying, *ahead)
        ahead = ticket, posts, rows
        if take is None:
            ahead = _posted(take, flying, *ahead)


def _posted(take, flying, ticket: int, posts: list, rows: int) -> None:
    """A message's sends posted once the uplink is theirs (p2p_net_take_wait; a header at once); then the oldest
    waited for past OOB_ROW_FRAMES, their pinned buffers given back."""
    if ticket:
        take.p2p_net_take_wait(ticket)
    for group, peer, c, tag, t, pinned in posts:
        flying.append((dist.isend(c, peer, group=group, tag=tag), t, pinned))
    while len(flying) > OOB_ROW_FRAMES:
        work, _, pinned = flying.popleft()
        work.wait()
        if pinned is not None:
            _unpinned(pinned)
    P.rows_sent += rows


def _pinned(shape: tuple, dtype: torch.dtype) -> torch.Tensor:
    """A pinned buffer for a prompt's message, one the sending thread gave back if any: freeing pinned memory there
    waits while the loop waits on the GPU (s186: 30 ms a message)."""
    free = P.pins.get((tuple(shape), dtype))
    return free.pop() if free else torch.empty(shape, dtype=dtype, pin_memory=True)


def _unpinned(t: torch.Tensor) -> None:
    P.pins.setdefault((tuple(t.shape), t.dtype), []).append(t)


def _codec():
    """p2p/net.c's coding of NCCL's messages in the library NCCL loaded, for prompts' rows; None off that network."""
    if os.environ.get("NCCL_NET") != "Coded":
        return None
    lib = ctypes.CDLL(os.environ["NCCL_NET_PLUGIN"])
    lib.bound = ctypes.PyDLL(os.environ["NCCL_NET_PLUGIN"]).p2p_net_bound      # keeps the GIL: it only adds
    lib.bound.restype, lib.bound.argtypes = ctypes.c_size_t, [ctypes.c_size_t]
    lib.p2p_net_code.restype = ctypes.c_size_t
    lib.p2p_net_code.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    lib.p2p_net_decode.restype = ctypes.c_int
    lib.p2p_net_decode.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    return lib


def _coded(t: torch.Tensor) -> torch.Tensor:
    """A contiguous CPU tensor's bytes coded as the passes' are: their coded size (8 bytes), then them."""
    n = t.numel() * t.element_size()
    out = torch.empty(8 + P.codec.bound(n), dtype=torch.uint8)
    k = P.codec.p2p_net_code(t.data_ptr(), n, out.data_ptr() + 8)
    out[:8].view(torch.int64)[0] = k
    return out[:8 + k]


def _take():
    """p2p_net_take_ahead and _wait of the coded network this process's NCCL sends over (one uplink); None off it."""
    if os.environ.get("NCCL_NET") != "Coded":
        return None
    take = ctypes.CDLL(os.environ["NCCL_NET_PLUGIN"])
    take.p2p_net_take_ahead = ctypes.PyDLL(os.environ["NCCL_NET_PLUGIN"]).p2p_net_take_ahead  # at once: keeps the GIL
    take.p2p_net_take_ahead.argtypes = [ctypes.c_double, ctypes.c_double]
    take.p2p_net_take_ahead.restype = ctypes.c_long
    take.p2p_net_take_wait.argtypes, take.p2p_net_take_wait.restype = [ctypes.c_long], None
    return take


def _lonely(rid: str, waiting: dict) -> bool:
    """Whether prompt rid is the only one at this rank: none other coming in or going round, or waiting to be sent.
    Several at once take p2p/net.c's share (sim: 16 short at 48 decoding keep decode at 97%, not 83% at 0.8)."""
    return all(k == rid for k in waiting) and all(k == rid for c in [*P.rx, P.coming] for k in list(c))


def _chunks(t: torch.Tensor, size: int) -> list:
    """A contiguous tensor's bytes, size at a time: what goes over the prompts' links, the same on both ends."""
    flat = t.reshape(-1).view(torch.uint8)
    return [flat[a:a + size] for a in range(0, flat.numel(), size)]


class _Ring:
    """Receives of one size from a link's sender on one tag, `count` kept posted (each posted again as it is taken):
    a gloo send waits a round trip for its receive (s105: a round 3.0 s for 0.85 posted late)."""

    def __init__(self, group, peer: int, tag: int, size: int, count: int):
        self.args, self.size, self.posted = (peer, group, tag), size, collections.deque()
        for _ in range(count):
            self.post()

    def post(self) -> None:
        buf = torch.empty(self.size, dtype=torch.uint8)
        peer, group, tag = self.args
        self.posted.append((buf, dist.irecv(buf, peer, group=group, tag=tag)))

    def take(self) -> torch.Tensor:
        buf, work = self.posted.popleft()
        work.wait()
        self.post()
        return buf

    def fill(self, into: torch.Tensor) -> None:
        """into's bytes from the next messages, each as long as a receive (the last as long as is left); coded ones
        decoded into it."""
        flat, at = into.reshape(-1).view(torch.uint8), 0
        if P.codec is not None:
            first = self.take()
            k = int(first[:8].view(torch.int64)[0])
            blob = torch.cat([first] + [self.take() for _ in range(-(-(8 + k) // self.size) - 1)])
            assert not P.codec.p2p_net_decode(blob.data_ptr() + 8, k, flat.data_ptr(), flat.numel()), \
                "a prompt's rows came that don't decode"
            return
        while at < flat.numel():
            k = min(self.size, flat.numel() - at)
            flat[at:at + k].copy_(self.take()[:k])
            at += k


def _header(rid: str, slot: int, cell: int, n: int, i: int, kept: tuple = (0, -1, 0, -1)) -> torch.Tensor:
    """A prompt's piece i's header on a rows link: its slot, first cell, tokens, i, rid (pieces of prompts run together
    go interleaved), and kept: the tokens it starts from, the kept prompt they are and its version, and where it is
    kept (-1: none)."""
    name = rid.encode()
    ints = torch.tensor([slot, cell, n, len(name), i, *kept], dtype=torch.int64).view(torch.uint8)
    out = torch.zeros(P.head_bytes, dtype=torch.uint8)
    out[:ints.numel()] = ints
    out[ints.numel():ints.numel() + len(name)] = torch.frombuffer(bytearray(name), dtype=torch.uint8)
    return out


def _unheader(h: torch.Tensor) -> tuple:
    """(rid, slot, cell, n, i, kept) of a header (_header)."""
    at = 8 * OOB_HEAD_INTS
    slot, cell, n, m, i, *kept = h[:at].view(torch.int64).tolist()
    return h[at:at + m].numpy().tobytes().decode(), slot, cell, n, i, tuple(kept)


def _receiver(src: int) -> None:
    """The receiving thread: each piece from src, its header first (a prompt's first: a rank hears of it so, and
    builds its pinned rows; the head takes those it made), then its rows into its prompt's; prompts' pieces may come
    interleaved, each prompt's in order. All into receives kept posted (_Ring)."""
    me = S.scheduler.pp_group
    group, peer = P.groups[src, me.rank_in_group, "rows"], me.ranks[src]
    torch.cuda.set_device(me.device)        # (pinned rows made here: no context on another GPU)
    heads = _Ring(group, peer, TAG_HEAD, P.head_bytes, OOB_HEADS)
    frames = _Ring(group, peer, TAG_ROWS, OOB_CHUNK, OOB_ROW_FRAMES)
    coming = {}                             # request: its prompt whose pieces (and its state's parts) come
    P.rx.append(coming)
    while True:
        rid, slot, cell, n, i, kept = _unheader(heads.take())
        if i == 0 and me.is_last_rank:
            coming[rid] = P.coming[rid]
        elif i == 0:
            coming[rid] = p = _expect(rid, slot, cell, n, src, kept)
            P.heard.put(p)
        p = coming[rid]
        assert p["got"] + p["state_got"] == i, f"piece {i} of {rid} came for its {p['got']} + {p['state_got']}"
        bounds, parts = p["bounds"], p["parts"]
        piece = i if not parts or i < _index(p, part=0) else i - len(parts) if i >= _index(p, part=len(parts)) \
            else None                           # (its state's parts after its rows, or where it is kept: tail)
        if piece is not None:
            a = bounds[piece - 1] if piece else p["pre"]
            for key, t in p["host"].items():
                if p["from"][key] <= a:         # (the copied layer's input for the rows past where it is kept: tail)
                    frames.fill(t[a - p["from"][key]:bounds[piece] - p["from"][key]])
            p["got"] += 1
        else:
            frames.fill(p["state"][slice(*parts[i - _index(p, part=0)])])
            p["state_got"] += 1
        if p["got"] == len(bounds) and p["state_got"] == len(parts):
            del coming[rid]


def _send(rid: str, left: int, size: int, tensors: list, dst: int, group, header: torch.Tensor) -> None:
    """A prompt's rows (on the GPU) to rank dst after its header, copied to pinned memory on the current stream and sent
    by the sending thread once copied, after those of prompts with fewer rows left; size: its rows going round."""
    host, now, events = [], torch.cuda.current_stream(), P.pins.get("events")
    for t in tensors:
        t.record_stream(now)
        host.append(_pinned(t.shape, t.dtype))
        host[-1].copy_(t, non_blocking=True)
    done = events.pop() if events else torch.cuda.Event()
    done.record(now)
    peer, rows = S.scheduler.pp_group.ranks[dst], sum(h.shape[0] for h in host if h.dim() > 1)
    P.queued += rows
    P.tx.put((rid, left, done, [(group, peer, header, TAG_HEAD)] + [(group, peer, h, TAG_ROWS) for h in host],
              rows, size))


def _rows(src: int) -> dict:
    """{key: (dtype, a row's shape)} of a prompt's rows from rank src: the head's embedding, or a rank's hidden states
    (and residual, unless summed: route._one_tensor)."""
    runner = S.scheduler.tp_worker.model_runner
    row = (runner.dtype, (runner.model_config.hidden_size,))
    if src == len(S.ranks) - 1 or (S.prompt_sum and S.planned):
        return {"hidden_states": row}
    return {"hidden_states": row, "residual": row}


def _layout(src: int, dst: int, sent: str) -> dict:
    """{key: (dtype, a row's shape)} of a prompt's rows on the link src -> dst (_rows); to the replica's rank of src's
    layer also what makes that layer's K/V or state: its input ("in:"), its K/V ("kv:"), or nothing (a state)."""
    out = _rows(src)
    if partners(S.ranks, src)[0] == dst:
        if sent == "kv":
            out = out | {f"kv:{k}": v for k, v in P.leaves["rows"].items()}
        elif not sent:
            (before,) = sources(S.ranks, src, False)
            out = out | {f"in:{k}": v for k, v in _rows(before).items()}
    return out


def _left() -> dict:
    """What the copied layer leaves a prompt, on its rank or the replica's, as SGLang's pools hold it: K/V cells
    ("kv"; rows: {key: (dtype, a cell's shape)}) or linear attention's state ("state"; its tensors, widest first);
    bytes: a token's, or a slot's. None: neither as these."""
    runner, out = S.scheduler.tp_worker.model_runner, None
    if any(type(m).__name__ == "RadixLinearAttention" for m in S.layer.modules()):
        cache = runner.req_to_token_pool.mamba2_layer_cache(S.copied)
        tensors = sorted([*cache.conv, cache.temporal], key=lambda t: -t.element_size())
        out = {"kind": "state", "tensors": tensors, "sizes": [t[0:1].numel() * t.element_size() for t in tensors]}
        out["bytes"] = sum(out["sizes"])
    else:
        pool = runner.token_to_kv_pool
        k, v = pool.get_key_buffer(S.copied), pool.get_value_buffer(S.copied)
        if torch.is_tensor(k) and torch.is_tensor(v) and k.shape[0] == v.shape[0] > 1 \
                and getattr(pool.get_kv_cache_quant_method(), "name", "unquantized") == "unquantized":
            out = {"kind": "kv", "tensors": {"k": k, "v": v},
                   "rows": {n: (t.dtype, tuple(t.shape[1:])) for n, t in (("k", k), ("v", v))}}
            out["bytes"] = sum(t.element_size() * t[0:1].numel() for t in (k, v))
    P.leaves = out or {"kind": None}
    return P.leaves


def _sent(n: int) -> str:
    """How an n-token prompt's copied layer's K/V or state gets to the replica's rank, alike on both: "kv" or "state"
    sent, where that is fewer bytes than that layer's input for its rows; "" made there from the input."""
    if S.feeds is None and S.fed is None or PROMPT_STATE == "made":
        return ""
    leaves = P.leaves or _left()
    if leaves["kind"] is None:
        assert PROMPT_STATE != "sent", f"layer {S.copied} leaves neither plain K/V cells nor linear-attention state"
        return ""
    runner = S.scheduler.tp_worker.model_runner
    row = torch.empty((), dtype=runner.dtype).element_size() * runner.model_config.hidden_size
    row *= (1 if S.prompt_sum and S.planned else 2) * (OOB_ROW_CODED if P.codec is not None else 1)
    smaller = leaves["bytes"] < (row if leaves["kind"] == "kv" else n * row)
    return leaves["kind"] if smaller or PROMPT_STATE == "sent" else ""


def _parts() -> list:
    """The stretches of a linear-attention state that go as messages of their own (_state)."""
    n = P.leaves["bytes"]
    return [(a, min(a + OOB_STATE_PART, n)) for a in range(0, n, OOB_STATE_PART)]


def _phys(runner, cells: torch.Tensor) -> torch.Tensor:
    """Virtual K/V cells as their ids in SGLang's pool of full attention, as its plan makes a forward's."""
    from sglang.srt.mem_cache.kv_loc_plan import IdSpaceKind
    space = runner.kv_index_translator.space(IdSpaceKind.FULL)
    return cells if space is None or space.write is None else space.write(cells)


def _expect(rid: str, slot: int, cell: int, n: int, src: int, kept: tuple = (0, -1, 0, -1)) -> dict:
    """A prompt coming from src: its slot, cells, pieces' bounds (alike on every rank) and pinned rows the receiving
    thread fills. A kept prompt whose state goes sent (tail) has it sent where it is kept, the rest made on the
    replica's rank (_mode), so the state it is kept with is whole there too."""
    me, (pre, x, _, y) = S.scheduler.pp_group.rank_in_group, kept
    sent, bounds, k = _sent(n - pre), _bounds(n, pre, y), _pc_kept(n)
    tail = sent == "state" and y >= 0 and k in bounds[:-1]
    layout, parts = _layout(src, me, sent), _parts() if sent == "state" and src == S.fed else []
    extra = {key: v for key, v in _layout(src, me, "").items() if key not in layout} if tail else {}
    pinned = lambda m, dtype, shape: torch.empty(m, *shape, dtype=dtype, pin_memory=True)
    return {"rid": rid, "slot": slot, "cell": cell, "n": n, "bounds": bounds, "at": 0, "got": 0, "sent": sent,
            "parts": parts, "state_got": 0, "pre": pre, "x": x, "y": y, "kept": kept, "tail": tail, "stated": False,
            "m": bounds.index(k) if tail else len(bounds) - 1, "nparts": len(_parts()) if tail else 0,
            "state": torch.empty(P.leaves["bytes"], dtype=torch.uint8, pin_memory=True) if parts else None,
            "host": {key: pinned(n - pre, *v) for key, v in layout.items()} |
                    {key: pinned(n - k, *v) for key, v in extra.items()},
            "from": {key: pre for key in layout} | {key: k for key in extra}}


def _mode(p: dict) -> str:
    """How the copied layer's K/V or state for a prompt's next piece gets to the replica's rank (_sent): made there
    past where the prompt is kept (tail), its state sent at that point."""
    return "" if p["tail"] and p["at"] > p["m"] else p["sent"]


def _index(p: dict, piece: int = None, part: int = None) -> int:
    """A message's place among a prompt's on the link from the copied layer's rank to the replica's: its pieces, then
    its state's parts; where the state goes sent where the prompt is kept (tail), right after that piece."""
    if part is not None:
        return (p["m"] + 1 if p["tail"] else len(p["bounds"])) + part
    return piece + p["nparts"] if p["tail"] and piece > p["m"] else piece


def _bounds(n: int, pre: int, y: int) -> list:
    """Where a prompt's pieces end: its tokens from pre on in pieces (PROMPT_PIECE), one ending where it is kept to."""
    out = [pre + b for b in (stream.pieces(n - pre, PROMPT_PIECE) if PROMPT_PIECE else [n - pre])]
    k = _pc_kept(n)
    return sorted(out + [k]) if y >= 0 and pre < k < n and k not in out else out


# The head: which requests go round, when they go in.

def _round(reqs: list, read: bool) -> None:
    """A round's requests as a stage takes them in (p2p.pp.ROUND), in order, not as the head reads them ahead: prompts
    gone round (_news), and aborts, which let go of their slots (as SGLang aborts: by rid prefix)."""
    if S.scheduler is None or read:
        return
    for x in reqs:
        if isinstance(x, tuple):
            _news(x)
        elif type(x).__name__ == "AbortReq":
            for k in [k for k in P.prompts if x.abort_all or k.startswith(x.rid)]:
                _drop(k)


def _news(x: tuple) -> None:
    """A round's word on a prompt gone round (_admit): let go of (aborted meanwhile), or let in straight into decode
    with its first token, its first pass's rows, its microbatch, what it starts from and where it is kept."""
    if x[0] == "p2p_free":
        _drop(x[1])
    elif x[0] == "p2p_in":
        P.straight[x[1]] = x[2], x[3]
        if x[4]:
            P.own.add(x[1])
        if x[5] is not None:
            P.prefixed[x[1]] = x[5]
        if x[6] is not None:
            P.keeps[x[1]] = x[6]


def _admit(reqs: list) -> list:
    """The head, as it reads a round (p2p.pp.ADMIT): a new request whose prompt can go round outside the loop is held
    back and its prompt sent round (_start), going in once back (_release); others go in at once, but neither kind
    while a prefill of the other is to run (a prefill takes one kind only)."""
    scheduler = S.scheduler
    if scheduler is None or not P.ready:
        return reqs
    out = []
    for x in reqs:
        kind = type(x).__name__
        if kind == "TokenizedGenerateReqInput":
            if not _hold(scheduler, x):
                out.append(x)
        elif kind == "BatchTokenizedGenerateReqInput":
            x.batch = [r for r in x.batch if not _hold(scheduler, r)]
            if x.rids is not None:
                x.rids = [r.rid for r in x.batch]
            if x.batch:
                out.append(x)
        else:
            if kind == "AbortReq":
                _abort(x)
            out.append(x)
    _poll()
    _start(scheduler)
    return out + _release()


def _hold(scheduler, r) -> bool:
    """Whether the head holds request r back: its prompt goes round (sampled plainly, whole in a prefill: _firstable),
    or (another) it waits for the prefills of those let in."""
    ids, chunk = r.input_ids, scheduler.chunked_prefill_size
    use = _pc_match(ids) if P.prefix and P.ok and ids is not None else (-1, 0)
    m = 0 if ids is None else len(ids) - use[1]         # (its tokens past a kept prompt it begins with go round)
    if P.ok and ids is not None and r.input_embeds is None and getattr(r, "mm_inputs", None) is None \
            and 0 < m <= P.cells.numel() and len(ids) < scheduler.max_req_input_len \
            and (not chunk or chunk < 0 or m <= chunk) and len(r.rid.encode()) <= OOB_RID and _firstable(r):
        P.wait.append((r, True))
        P.read[r.rid] = time.perf_counter()
        if use[0] >= 0:
            P.pc_use[r.rid] = use
            _pc_pin(r.rid, use[0])
        return True
    if P.unprefilled or any(not go for _, go in P.wait):
        P.wait.append((r, False))
        return True
    P.old_unprefilled.add(r.rid)
    return False


def _start(scheduler) -> None:
    """The head: held requests' prompts sent round while slots and cells are free, in order (past one waiting for
    cells after OOB_PATIENCE), embedded, in pieces each after its header; only while the uplink's backlog stays
    within OOB_HEAD_ROWS, else a shorter one (all at once, long ones held every pass 0.5 s, s193)."""
    kept, group, full = collections.deque(), scheduler.pp_group, False
    head = group.world_size - 1
    for r, go in P.wait:
        n = len(r.input_ids) if go else 0
        x, pre = P.pc_use.get(r.rid, (-1, 0))
        backlog = P.queued - P.rows_sent
        room = not backlog or backlog + (n - pre) * len(targets(S.ranks, head, False)) <= OOB_HEAD_ROWS
        taken = _taken(n - pre) if go and not full and room else None
        if taken is None:
            full = full or go and (not P.free or time.perf_counter() - P.read[r.rid] > OOB_PATIENCE)
            kept.append((r, go))
            continue
        slot, cell = taken
        P.pc_use.pop(r.rid, None)
        y = _pc_take(r.rid, r.input_ids, pre) if P.prefix else -1
        told = (pre, x, P.pc[x]["version"] if x >= 0 else 0, y)
        P.coming[r.rid] = p = _expect(r.rid, slot, cell, n, sources(S.ranks, head, False)[0], told)
        # on a stream of its own: the comm stream may wait for a pass's input, and none comes while all wait for prompts
        P.out = P.out or torch.cuda.Stream()
        with torch.cuda.stream(P.out):
            tokens = pp._on_gpu(torch.tensor(r.input_ids[pre:], dtype=torch.long), scheduler.device)
            rows = scheduler.tp_worker.model_runner.model.get_input_embeddings()(tokens)
            a = pre
            for i, b in enumerate(p["bounds"]):
                for d in targets(S.ranks, head, False):
                    _send(r.rid, n - a, n - pre, [rows[a - pre:b - pre]], d, P.groups[head, d, "rows"],
                          _header(r.rid, slot, cell, n, i, told))
                a = b
        P.flight[r.rid] = {"req": r, "slot": slot, "dropped": False}
        P.read.pop(r.rid, None)
        P.pieces["oob_sent"] += 1
    P.wait = kept


def _taken(n: int) -> tuple:
    """The head: a free slot and n free cells (_stretch_taken), taken; or None."""
    start = _stretch_taken(P.room, n) if P.free else None
    if start is None:
        return None
    slot = P.free.popleft()
    P.held[slot] = start, n
    return slot, start


def _freed(slot: int) -> None:
    """The head: a slot and its stretch of cells free again."""
    P.free.append(slot)
    _stretch_freed(P.room, *P.held.pop(slot))


def _stretch_taken(room: list, n: int):
    """n cells of free stretches ([start, length], in order), of the smallest that has them (a short prompt doesn't
    cut up the one a long one waits for), taken: their start; or None."""
    fits = [(length, k) for k, (_, length) in enumerate(room) if length >= n]
    if not fits:
        return None
    length, k = min(fits)
    start = room[k][0]
    if length == n:
        del room[k]
    else:
        room[k] = [start + n, length - n]
    return start


def _stretch_freed(room: list, start: int, n: int) -> None:
    """A stretch of cells free again among room's, adjoining stretches as one."""
    out = []
    for s, k in sorted(room + [[start, n]]):
        if out and out[-1][0] + out[-1][1] == s:
            out[-1][1] += k
        else:
            out.append([s, k])
    room[:] = out


def _poll() -> None:
    """The head: prompts back from the last rank, kept once all their rows have come, their first tokens made."""
    for rid in [k for k, d in P.coming.items() if d["got"] == len(d["bounds"])]:
        P.back.append(d := P.coming.pop(rid))
        f = P.flight[rid]
        if not f["dropped"]:
            _first(S.scheduler, d, f["req"])


def _release() -> list:
    """The head: what goes in this round: requests whose prompts are back and first tokens made, let in straight into
    decode (_let_in), or a word to let go of an aborted one's slot; with no such prefill to run, held requests of the
    other kind. (Let in before its prompt was back, a prefill hung the ring, s113.)"""
    out = []
    while P.back and not P.old_unprefilled:
        if "first" in P.back[0] and not P.back[0]["first"][1].query():
            break                               # its first token not on the CPU yet (_first)
        d = P.back.popleft()
        f = P.flight.pop(d["rid"])
        if f["dropped"]:
            _freed(f["slot"])
            _pc_unpin(d["rid"])
            out.append(("p2p_free", d["rid"]))
            continue
        token = int(d.pop("first")[0])
        if f["req"].stream and not d.get("shown"):
            _sent_first(S.scheduler, f["req"], token)
        out += _let_in(d, f, token)
    if not out and not P.unprefilled and any(not go for _, go in P.wait):
        for r, _ in [w for w in P.wait if not w[1]]:
            out.append(r)
            P.old_unprefilled.add(r.rid)
        P.wait = collections.deque(w for w in P.wait if w[1])
    return out


def _show_firsts() -> None:
    """The head: first tokens made sent to their clients once on the CPU, not when the loop lets their requests in:
    on a quiet ring that may be a ring trip later (s218)."""
    for d in P.back:
        if "first" in d and not d.get("shown") and d["first"][1].query():
            f = P.flight[d["rid"]]
            if not f["dropped"] and f["req"].stream:
                _sent_first(S.scheduler, f["req"], int(d["first"][0]))
            d["shown"] = True


def due() -> bool:
    """The head, its pump on: prompts coming back, or first tokens not yet sent. (Not verified tokens not yet streamed:
    under load the last pass is still on the GPU then, and the next one's set-up would wait, s221.)"""
    return P.ready and (bool(P.coming) or any("first" in d and not d.get("shown") for d in P.back))


def pumped(works: list, stream) -> None:
    """The head on a quiet ring (keeps_up): a pass's receives waited for here, its pump on, while prompts are due (in
    the forward, with the pump off, a ring trip in which their first tokens would wait too, s218); under load the
    forward sets up meanwhile (s226). The GPU's idle wait here counts as the forward's would (route._hold_limit)."""
    done, since = torch.cuda.Event(), None
    done.record(stream)
    while due() and not all(w.is_completed() for w in works):
        if since is None and done.query():
            since = time.perf_counter()
        _pump()
        time.sleep(1e-4)                    # so the threads taking prompts' rows have the GIL
    if since is not None and S.hold is not None:
        S.hold["idle"] += 1e3 * (time.perf_counter() - since)


def _firstable(r) -> bool:
    """Whether the head can sample request r's first token once its prompt is back, as SGLang would: sampled plainly
    (temperature, top-k, top-p, min-p), and nothing asked of its tokens but them."""
    sp = r.sampling_params
    return not r.return_logprob and not r.return_hidden_states and not r.custom_logit_processor \
        and sp.n == 1 and not sp.beam_width and sp.sampling_seed is None and not sp.logit_bias \
        and not (sp.json_schema or sp.regex or sp.ebnf or sp.structural_tag) and sp.frequency_penalty == 0 \
        and sp.presence_penalty == 0 and sp.repetition_penalty == 1 and (sp.max_new_tokens or 2) > 1


def _first(scheduler, d: dict, r) -> None:
    """The head, a prompt back: its rows run through this rank's layers into its slot as one extend outside SGLang's
    loop, its first token sampled as SGLang samples (_sampled) and copied to the CPU (d["first"]: it and its event)."""
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, PPProxyTensors
    from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
    runner, n, pre = scheduler.tp_worker.model_runner, d["n"], d["pre"]
    backends = list(getattr(runner.attn_backend, "attn_backend_list", None) or [runner.attn_backend])
    kept, k = [x.forward_metadata for x in backends], _pc_kept(n) if d["y"] >= 0 else n
    with torch.cuda.stream(scheduler.forward_stream):
        P.forward = True
        try:
            for a, b in [(pre, k), (k, n)] if pre < k < n else [(pre, n)]:     # (kept to k: its state then, _pc_snap)
                P.cu = [0, b - a]
                given = {key: _joined([t[a - pre:b - pre]], scheduler.pp_group.device) for key, t in d["host"].items()}
                fb = _fb(runner, [d], [(a, b)])
                fb.spec_info, fb.capture_hidden_mode = None, CaptureHiddenMode.NULL
                if a == pre == 0 and P.mamba is not None:      # a fresh slot, as SGLang clears a new request's
                    pool = runner.req_to_token_pool
                    pool.mamba_pool.clear_slots(pool.translate_mamba_indices(P.mamba[d["slot"]:d["slot"] + 1]))
                elif a == pre:                                  # or from a kept prompt
                    _pc_start(runner, d)
                prepare = getattr(runner.model, "prepare_for_forward", None)
                if prepare is not None:
                    prepare(fb)
                runner.attn_backend.init_forward_metadata(fb)
                with forward_context(ForwardContext(attn_backend=runner.attn_backend), forward_batch=fb):
                    out = S.model_forward(input_ids=fb.input_ids, positions=fb.positions, forward_batch=fb,
                                          pp_proxy_tensors=PPProxyTensors(given))
                if b == k < n:
                    _pc_snap(runner, d)
            host = torch.empty(1, dtype=torch.int64, pin_memory=True)
            token = _sampled(out.next_token_logits[:1], r.sampling_params).view(1).to(torch.int64)
            host.copy_(token, non_blocking=True)
            d["first"] = host, torch.cuda.current_stream().record_event()
        finally:
            for x, m in zip(backends, kept):
                x.forward_metadata = m
            P.forward = False


def _sampled(logits: torch.Tensor, sp) -> torch.Tensor:
    """A token from one request's logits as SGLang samples them, without the CPU waiting for the GPU (SGLang's sampler
    indexes, waiting for every queued pass): greedy, else temperature, top-k, top-p, min-p and an exponential race."""
    if sp.top_k == 1:
        return logits.argmax(-1)
    probs = torch.softmax(logits.float() / sp.temperature, dim=-1)
    probs, at = probs.topk(min(sp.top_k, probs.shape[-1]), dim=-1)
    if sp.top_p < 1:
        probs = probs.masked_fill(probs.cumsum(-1) - probs > sp.top_p, 0.0)
    if sp.min_p > 0:
        probs = probs.masked_fill(probs < probs[..., :1] * sp.min_p, 0.0)
    return at.gather(-1, (probs / torch.empty_like(probs).exponential_()).argmax(-1, keepdim=True)).view(-1)


def _sent_first(scheduler, r, token: int) -> None:
    """The head: a streamed request's first token sent to the client at once by SGLang's own streamer on a Req of its
    own, unless it ends the request; the send offsets kept for SGLang's Req for it (_created)."""
    from sglang.srt.managers.schedule_batch import Req
    if _ends(scheduler, r, token):
        return
    req = Req(r.rid, r.input_text, r.input_ids, r.sampling_params, stream=True,
              vocab_size=scheduler.model_config.vocab_size, eos_token_ids=scheduler.model_config.hf_eos_token_id,
              http_worker_ipc=r.http_worker_ipc)
    req.tokenizer = scheduler.tokenizer
    req.output_ids.append(token)
    scheduler.output_streamer.stream_output([req], False)
    if req.send_token_offset:               # (held back: it may begin a stop string)
        P.firsts[r.rid] = req.send_token_offset, req.send_decode_id_offset
        P.pieces["oob_firsts"] += 1


def _created(original, scheduler, recv_req, *args, **kwargs):
    """SGLang's Req for a request: on the head, one whose first token went out ahead has its send offsets past it."""
    req = original(scheduler, recv_req, *args, **kwargs)
    f = P.firsts.pop(req.rid, None)
    if f is not None:
        req.send_token_offset, req.send_decode_id_offset = f
    return req


def _ends(scheduler, r, token: int) -> bool:
    """Whether a first token ends request r: a stop token, unless it ignores them."""
    sp = r.sampling_params
    stops = set(scheduler.model_config.hf_eos_token_id or ()) | set(sp.stop_token_ids or ())
    return token in stops and not sp.ignore_eos


# Where a request let in goes: a microbatch of its own while the head keeps up, else joining another's.

def keeps_up(scheduler, extra: int, share: float) -> bool:
    """The head: whether it verifies and drafts each busy microbatch's pass, and extra more, within share of a ring trip
    (route._hold_limit's times, route._verified's); True till both are measured."""
    if not S.hold or not S.hold["costs"] or not S.trips:
        return True
    busy = sum(bool(b.reqs) for b in scheduler.running_mbs) + len(P.own)
    return (busy + extra) * min(S.hold["costs"]) <= share * min(S.trips)


def _busy(scheduler, i: int) -> list:
    """The requests of microbatch i of SGLang's loop, the same on every rank at the same turn."""
    return scheduler.running_mbs[i].reqs or (scheduler.mbs[i].reqs if scheduler.mbs[i] is not None else [])


def _elsewhere(original, scheduler, running_batch):
    """Whether SGLang's loop takes no waiting request in at this microbatch's turn: one let in straight into decode goes
    alone (P.own) or into one with room among the next busy quarter, and into a free one past the middle of a run of
    free ones, so free ones stay spread and the next request's turn comes soon."""
    from sglang.srt.runtime_context import get_parallel
    if original(scheduler, running_batch):
        return True
    if P.mb is None or not P.straight or scheduler.chunked_req is not None or not scheduler.waiting_queue \
            or scheduler.waiting_queue[0].rid not in P.straight:
        return False
    own, n, most = scheduler.waiting_queue[0].rid in P.own, len(scheduler.running_mbs), \
        get_parallel().pp_max_micro_batch_size
    others = [_busy(scheduler, (P.mb + k) % n) for k in range(1, n)]     # from the next one's on
    busy = [x for x in others if x]
    if running_batch.reqs:
        out = own and not all(others)
    elif not own and any(len(x) < most for x in busy[:-(-len(busy) // 4)]):
        out = True
    elif not busy:
        out = False
    else:
        after = next(k for k, x in enumerate(others) if x)
        before = next(k for k, x in enumerate(reversed(others)) if x)
        out = before < (before + after) // 2
    P.pieces["deferred"] += out
    return out


def _alone(original, scheduler, running_bs, *args, **kwargs):
    """The requests SGLang may take in at this microbatch's turn: one, if it gets the microbatch to itself (P.own)."""
    out = original(scheduler, running_bs, *args, **kwargs)
    if out > 1 and not running_bs and P.mb is not None and P.straight and scheduler.waiting_queue \
            and scheduler.waiting_queue[0].rid in P.own:
        n = len(scheduler.running_mbs)
        if not all(_busy(scheduler, (P.mb + k) % n) for k in range(1, n)):
            return 1
    return out


def _let_in(d: dict, f: dict, token: int) -> list:
    """The head: a request whose prompt is back let in straight into decode, every stage told its first token in the
    same round (_news) and whether it gets a microbatch of its own, its first pass sent (first_passes) unless that token
    ends it."""
    from sglang.srt.runtime_context import get_spec
    rid, r = d["rid"], f["req"]
    P.prompts[rid], P.slot_of[rid] = d, f["slot"]
    P.unprefilled.add(rid)
    P.pieces["oob_admitted"] += 1
    rows = None if _ends(S.scheduler, r, token) else route._lengths(get_spec().speculative_num_draft_tokens)[0]
    if rows is not None:
        P.first_out.append((rid, token, rows))
    own = keeps_up(S.scheduler, 1, 0.95) if P.pair == "auto" else P.pair == "own"
    if own:
        P.own.add(rid)
        P.pieces["own"] += 1
    use = (d["x"], d["pre"]) if d["x"] >= 0 else None          # its prefill from a kept prompt (_prefix_in)
    e = P.pc.get(d["y"]) if d["y"] >= 0 else None               # and where its prompt is kept (_pc_keep)
    return [("p2p_in", rid, token, rows, own, use, e and (d["y"], e["cell"], e["n"], e["version"])), r]


def first_passes(scheduler) -> None:
    """The head: the first passes of requests let in straight into decode, to the first step's ranks a loop before
    they run: SGLang's tree for a request not drafted for yet (its first token, then zeros), the fewest rows."""
    if not P.first_out:
        return
    from sglang.srt.runtime_context import get_spec
    n, out, P.first_out = get_spec().speculative_num_draft_tokens, P.first_out, []
    embed = scheduler.tp_worker.model_runner.model.get_input_embeddings()
    with scheduler.pp_comm_stream_ctx:
        for rid, token, rows in out:
            x = embed(pp._on_gpu(torch.tensor([token] + [0] * (rows - 1), dtype=torch.long), scheduler.device))
            route._send_rows(scheduler, x, True, n, (rid,), 1)


def _abort(x) -> None:
    """The head, as it reads an abort: held requests it names go; a prompt of theirs going round is let go of once
    back (_release). SGLang aborts those let in, and every stage lets go of their slots then (_round)."""
    hit = lambda rid: x.abort_all or rid.startswith(x.rid)
    for r, _ in [w for w in P.wait if hit(w[0].rid)]:
        P.pc_use.pop(r.rid, None)
        P.read.pop(r.rid, None)
        _pc_unpin(r.rid)
    P.wait = collections.deque(w for w in P.wait if not hit(w[0].rid))
    for rid, f in P.flight.items():
        f["dropped"] = f["dropped"] or hit(rid)


def settle(batch) -> None:
    """The head, after a result: once a prefill has gone round in the loop every rank has a template; a slot is free
    once a pass of its request has gone round after its prefill (every rank has copied it), or the request has ended."""
    prefill = batch.forward_mode.is_extend() and not batch.forward_mode.is_target_verify()
    P.ok = P.ok or prefill
    for r in batch.reqs:
        if r.rid in P.slot_of and (not prefill or r.finished()):
            _freed(P.slot_of.pop(r.rid))


def _drop(rid: str) -> None:
    """A prompt gone round whose request won't have its prefill (aborted), or has had it: its slot free again."""
    p = P.prompts.pop(rid, None)
    if p is None:
        return
    if P.owner.get(p["slot"]) == rid:
        P.owner[p["slot"]] = None
    if rid in P.slot_of:
        _freed(P.slot_of.pop(rid))
    if rid in P.unprefilled:                # (aborted before its prefill: the head)
        _pc_unpin(rid)
    P.unprefilled.discard(rid)
    P.own.discard(rid)
    P.straight.pop(rid, None)


def _pump() -> None:
    """While a stage waits for a message (p2p.pp.IDLE): prompts move on, but not in the middle of the target model's
    forward."""
    scheduler = S.scheduler
    if P.busy or P.in_forward or scheduler is None or not P.ready:
        return
    P.busy = True
    try:
        if scheduler.pp_group.is_last_rank:
            route._shown()
            _poll()
            _show_firsts()
        else:
            _go(scheduler)
    finally:
        P.busy = False


# The ranks: prompts' pieces run as they come.

def _go(scheduler) -> None:
    """A rank: prompts heard of have their pieces run as they come, in order, once their slot is free: up to OOB_BATCH
    prompts' next pieces as one forward, and a prompt's pieces come meanwhile together (_run_to): a forward costs a
    busy node about as much at 16 rows as at 64."""
    while not P.heard.empty():
        P.queue.append(P.heard.get_nowait())
    while True:
        ps, ends, rows = [], [], 0
        for p in P.queue:
            if p["at"] < p["got"] and P.owner.get(p["slot"]) in (None, p["rid"]) and (p["at"] or _pc_here(p)) \
                    and (p["at"] <= p["m"] or p["state_got"] == len(p["parts"])) \
                    and (not ps or _mode(p) == _mode(ps[0])):  # (the copied layer's, or its replica's, alike)
                a = p["bounds"][p["at"] - 1] if p["at"] else p["pre"]
                n = p["bounds"][p["at"]] - a
                if ps and (len(ps) == OOB_BATCH or rows + n > OOB_BATCH_ROWS):
                    break
                ps.append(p)
                ends.append(_run_to(p, a + max(n, OOB_BATCH_ROWS - rows)))
                rows += p["bounds"][ends[-1] - 1] - a
        if not ps:
            break
        for p in ps:
            P.owner[p["slot"]] = p["rid"]
        _pieces(scheduler, ps, ends)
        for p in ps:
            if p["at"] == len(p["bounds"]):
                P.queue.remove(p)
                _done(scheduler, p)


def _run_to(p: dict, upto: int) -> int:
    """Where a forward of a prompt's next pieces ends (a piece's index past them): those come, ending by row upto
    (OOB_BATCH 1: its next alone) and no further than where it is kept, whose state is kept or sent as it ends."""
    bounds, e = p["bounds"], p["at"] + 1
    k = bounds.index(_pc_kept(p["n"])) if p["y"] >= 0 and _pc_kept(p["n"]) in bounds else -1
    stop = min(p["got"], k + 1) if k >= p["at"] else p["got"]
    while OOB_BATCH > 1 and e < stop and bounds[e] <= upto:
        e += 1
    return e


def _pieces(scheduler, ps: list, ends: list) -> None:
    """Prompts' next pieces as one extend of SGLang's into their slots (each request's rows before its piece its
    prefix), on the forward stream; each piece's rows go on at once after its header, with this layer's input to its
    replica's rank, which makes the layer's K/V or state from it (_pieces_made)."""
    from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
    from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
    from p2p import replica
    runner, group = scheduler.tp_worker.model_runner, scheduler.pp_group
    me, spans = group.rank_in_group, [((p["bounds"][p["at"] - 1] if p["at"] else p["pre"]), p["bounds"][e - 1])
                                      for p, e in zip(ps, ends)]
    count = sum(e - p["at"] for p, e in zip(ps, ends))      # pieces
    backends = list(getattr(runner.attn_backend, "attn_backend_list", None) or [runner.attn_backend])
    kept = [x.forward_metadata for x in backends], S.received, S.taken, S.discard
    with torch.cuda.stream(scheduler.forward_stream):
        P.forward, S.taken, S.discard, P.cu = True, {}, False, [0]
        for a, b in spans:
            P.cu.append(P.cu[-1] + b - a)
        try:
            # (pinned on the CPU, indices on the GPU: a pageable copy, or a GPU tensor indexed by a list, waits for
            # every pass queued: s120, 7 ms a piece's set-up under load)
            given = {k: _joined([p["host"][k][a - p["from"][k]:b - p["from"][k]] for p, (a, b) in zip(ps, spans)],
                                group.device) for k in ps[0]["host"] if ps[0]["from"][k] <= spans[0][0]}
            inputs = {k[3:]: given.pop(k) for k in [k for k in given if k.startswith("in:")]}  # (made)
            kv = {k[3:]: given.pop(k) for k in [k for k in given if k.startswith("kv:")]}
            sent = _mode(ps[0])
            if S.feeds is not None and not sent:            # this layer's input, for the replica's rank, as taken (the
                inputs = {k: v.clone() for k, v in given.items()}    # forward may add into it in place)
            fb = _fb(runner, ps, spans)
            fresh = [p["slot"] for p, (a, _) in zip(ps, spans) if a == 0]
            if fresh and P.mamba is not None:       # fresh slots, as SGLang clears new requests'
                pool = runner.req_to_token_pool
                at = pp._on_gpu(torch.tensor(fresh), P.mamba.device)
                pool.mamba_pool.clear_slots(pool.translate_mamba_indices(P.mamba[at]))
            for p, (a, _) in zip(ps, spans):        # or from a kept prompt
                if a == p["pre"] > 0:
                    _pc_start(runner, p)
                if p["tail"] and S.fed is not None and a == _pc_kept(p["n"]):     # the copied layer's state, sent
                    _stated(scheduler, p)           # where the prompt is kept: in, and kept (the rest made here)
                    p["stated"] = True
                    _pc_snap(runner, p)
            prepare = getattr(runner.model, "prepare_for_forward", None)
            if prepare is not None:
                prepare(fb)
            runner.attn_backend.init_forward_metadata(fb)
            S.received = given["hidden_states"] if group.is_first_rank else None
            if S.feeds is not None:                          # as the replica's rank makes them (made)
                replica.SEGMENTS = P.cu
            try:
                with forward_context(ForwardContext(attn_backend=runner.attn_backend), forward_batch=fb):
                    out = S.model_forward(input_ids=fb.input_ids, positions=fb.positions, forward_batch=fb,
                                          pp_proxy_tensors=None if group.is_first_rank else PPProxyTensors(given))
            finally:
                replica.SEGMENTS = None
            rows = out.tensors
            if S.prompt_sum and S.planned and "residual" in rows:     # as route._one_tensor sends a prompt on
                rows = {"hidden_states": rows["hidden_states"] + rows["residual"],
                        **{k: v for k, v in rows.items() if k not in ("hidden_states", "residual")}}
            got = {k: (v.dtype, tuple(v.shape[1:])) for k, v in rows.items()}
            assert got == _rows(me), f"a prompt's rows from rank {me}: {got}, not {_rows(me)} as announced"
            going = rows | {f"in:{k}": v for k, v in inputs.items()}
            if S.feeds is not None and sent == "kv":         # this layer's K/V for them, for the replica's rank
                at = _phys(runner, fb.out_cache_loc)
                going |= {f"kv:{k}": t[at] for k, t in P.leaves["tensors"].items()}
            for p, (a, _), at, e in zip(ps, spans, P.cu, ends):
                while p["at"] < e:                          # piece by piece, each after its header
                    lo, hi = p["bounds"][p["at"] - 1] if p["at"] else p["pre"], p["bounds"][p["at"]]
                    for d in targets(S.ranks, me, False):
                        i = _index(p, piece=p["at"]) if d == S.feeds else p["at"]
                        _send(p["rid"], p["n"] - lo, p["n"] - p["pre"],
                              [going[k][at + lo - a:at + hi - a] for k in _layout(me, d, sent)], d,
                              P.groups[me, d, "rows"], _header(p["rid"], p["slot"], p["cell"], p["n"], i, p["kept"]))
                    if p["tail"] and S.feeds is not None and p["at"] == p["m"]:    # its state where it is kept
                        _state(scheduler, p)
                    p["at"] += 1
            if S.fed is not None and not sent:              # after its rows have gone on
                _pieces_made(runner, fb, inputs)
                P.pieces["oob_made"] += count
            elif kv:
                at = _phys(runner, fb.out_cache_loc)
                for k, t in P.leaves["tensors"].items():
                    t[at] = kv[k].to(t.dtype)
            for p, (_, b) in zip(ps, spans):
                if p["y"] >= 0 and b == _pc_kept(p["n"]) and not (p["tail"] and S.fed is not None):
                    _pc_snap(runner, p)
        finally:
            for x, m in zip(backends, kept[0]):
                x.forward_metadata = m
            S.received, S.taken, S.discard, P.forward = kept[1], kept[2], kept[3], False
    P.pieces["oob_runs"] += count
    P.pieces["oob_batches"] += 1


def _joined(parts: list, device) -> torch.Tensor:
    """Pinned rows (pieces' parts) on the GPU as one, copied without the CPU waiting for the stream."""
    return (parts[0] if len(parts) == 1 else torch.cat(parts).pin_memory()).to(device, non_blocking=True)


def _fla_indexed() -> None:
    """Prompts' pieces run with their rows' bounds known here (P.cu): FLA's chunk indices are made from them on the CPU
    and copied without a wait, not read back from the GPU behind every queued pass (10.7 ms a piece under load)."""
    import importlib
    import pkgutil
    from sglang.kernels.ops.attention import fla
    from sglang.kernels.ops.attention.fla import index
    made = {}

    def on_cpu(original):
        @functools.wraps(original)
        def fn(cu_seqlens, *args, **kwargs):
            if not (P.forward and torch.is_tensor(cu_seqlens) and cu_seqlens.is_cuda
                    and cu_seqlens.numel() == len(P.cu)):
                return original(cu_seqlens, *args, **kwargs)
            key = (original.__name__, tuple(P.cu), cu_seqlens.dtype, cu_seqlens.device, args,
                   tuple(sorted(kwargs.items())))
            if key not in made:
                if len(made) > 4096:        # (piece lengths and batches seen: a few hundred)
                    made.clear()
                made[key] = pp._on_gpu(original(torch.tensor(P.cu, dtype=cu_seqlens.dtype), *args, **kwargs),
                                       cu_seqlens.device)
            return made[key]
        return fn
    wrapped = {k: on_cpu(getattr(index, k)) for k in ("prepare_lens", "prepare_chunk_indices", "prepare_chunk_offsets")}
    for m in pkgutil.iter_modules(fla.__path__):
        try:
            module = importlib.import_module(f"{fla.__name__}.{m.name}")
        except Exception:                   # (a kernel module for other hardware)
            continue
        for k, fn in wrapped.items():
            if getattr(module, k, None) is getattr(index, k) and module is not index:
                setattr(module, k, fn)


def _fb(runner, ps: list, spans: list):
    """The ForwardBatch of prompts' pieces (rows a..b of each, in its slot): an extend of those requests, each one's
    rows before a its prefix, made from an extend of SGLang's (P.template) as ForwardBatch.init_new makes one."""
    t = P.template
    assert t is not None, "a prompt came round before this rank ran a prefill in SGLang's loop"
    device, slots = t.input_ids.device, [p["slot"] for p in ps]
    ns, starts, ends = [b - a for a, b in spans], [a for a, _ in spans], [b for _, b in spans]
    n = sum(ns)
    gpu = lambda values, like: pp._on_gpu(torch.tensor(values, dtype=like.dtype), device)
    fb = _copy.copy(t)
    fb.batch_size, fb.extend_num_tokens, fb.seq_lens_sum = len(ps), n, sum(ends)
    fb.input_ids = torch.zeros(n, dtype=t.input_ids.dtype, device=device)
    fb.positions = gpu([i for a, b in spans for i in range(a, b)], t.positions)
    if t.mrope_positions is not None:
        fb.mrope_positions = fb.positions.to(t.mrope_positions.dtype).expand(t.mrope_positions.shape[0], n).contiguous()
    fb.req_pool_indices = P.rows[pp._on_gpu(torch.tensor(slots), device)].to(t.req_pool_indices.dtype)
    if t.req_pool_indices_cpu is not None:
        fb.req_pool_indices_cpu = P.rows_cpu[slots].to(t.req_pool_indices_cpu.dtype)
    fb.seq_lens_cpu, fb.seq_lens = torch.tensor(ends, dtype=t.seq_lens_cpu.dtype), gpu(ends, t.seq_lens)
    if t.orig_seq_lens is not None:
        fb.orig_seq_lens = gpu(ends, t.orig_seq_lens)
    fb.extend_seq_lens_cpu, fb.extend_prefix_lens_cpu, fb.extend_logprob_start_lens_cpu = ns, starts, list(ns)
    fb.extend_seq_lens, fb.extend_prefix_lens = gpu(ns, t.extend_seq_lens), gpu(starts, t.extend_prefix_lens)
    fb.extend_start_loc = gpu(P.cu[:-1], t.extend_start_loc)
    fb.rids, fb.rids_int = [p["rid"] for p in ps], None
    fb.lora_ids = None if t.lora_ids is None else [None] * len(ps)
    for name in ("global_num_token_non_padded", "num_token_non_padded"):
        if getattr(t, name, None) is not None:
            setattr(fb, name, gpu(n, getattr(t, name)))
    if t.global_num_token_non_padded_cpu is not None:
        fb.global_num_token_non_padded_cpu = n
    for name in ("extend_input_logprob_token_ids_gpu", "top_logprobs_nums", "token_ids_logprobs", "mm_inputs",
                 "mm_token_modalities", "mamba_track_indices", "mamba_track_mask", "mamba_track_seqlens",
                 "mamba_prefill_track_mask_cpu", "mamba_track_seqlens_cpu", "mamba_cow_src_indices",
                 "mamba_cow_dst_indices", "mamba_clear_indices", "req_all_ids_flat", "req_all_ids_lens",
                 "residual_stream", "forward_metadata_planned_bs", "forward_metadata_planned_num_tokens",
                 "max_seq_len_override", "max_seq_len_host", "hidden_states", "residual"):
        if hasattr(fb, name):
            setattr(fb, name, None)
    fb.return_logprob, fb.forward_metadata_ready = False, False
    cells = [P.cells[p["cell"] + a - p["pre"]:p["cell"] + b - p["pre"]] for p, (a, b) in zip(ps, spans)]
    fb.out_cache_loc = torch.cat(cells)
    table = runner.req_to_token_pool.req_to_token
    for p, (a, b), at in zip(ps, spans, cells):     # its cells in its slot's row, from the prompt's first piece on
        table[int(P.rows_cpu[p["slot"]]), a:b] = at.to(table.dtype)
    translator = runner.kv_index_translator
    translator.own_plan(fb).bind(fb, translator)
    return fb


def _done(scheduler, p: dict) -> None:
    """A prompt run here (on the copied layer's rank, its state sent now if so): it waits for its request to go in."""
    with torch.cuda.stream(scheduler.forward_stream):
        if S.feeds is not None and p["sent"] == "state" and not p["tail"]:
            _state(scheduler, p)
        p["done"] = torch.cuda.current_stream().record_event()
    p.pop("host")                           # (its copies to the GPU, queued, keep it as long as they need it)
    P.prompts[p["rid"]] = p


def _state(scheduler, p: dict) -> None:
    """The copied layer's rank, a prompt done: the linear-attention state it leaves in its slot to the replica's rank,
    in parts, so other prompts' pieces go between them (_sender: behind shorter ones)."""
    pool, group, x = scheduler.tp_worker.model_runner.req_to_token_pool, scheduler.pp_group, P.leaves
    at = pool.translate_mamba_indices(P.mamba[p["slot"]:p["slot"] + 1])
    state = torch.cat([t[at].reshape(-1).view(torch.uint8) for t in x["tensors"]])
    row = scheduler.tp_worker.model_runner.model_config.hidden_size * state.element_size() * 2      # (its rows' bytes)
    for j, (a, b) in enumerate(_parts()):
        _send(p["rid"], (x["bytes"] - a) // row + 1, p["n"] - p["pre"], [state[a:b]], S.feeds,
              P.groups[group.rank_in_group, S.feeds, "rows"],
              _header(p["rid"], p["slot"], p["cell"], p["n"], _index(p, part=j), p["kept"]))


def _stated(scheduler, p: dict) -> None:
    """The replica's rank, before a request's memory takes over its prompt's slot (_move): the copied layer's state for
    it, sent by that layer's rank (_state), into the slot once in (mostly long in, a ring trip after its last piece)."""
    while p["state_got"] < len(p["parts"]):
        time.sleep(0.0005)
    pool, x = scheduler.tp_worker.model_runner.req_to_token_pool, P.leaves
    at, a = pool.translate_mamba_indices(P.mamba[p["slot"]:p["slot"] + 1]), 0
    src = p["state"].to(P.mamba.device, non_blocking=True)
    for t, n in zip(x["tensors"], x["sizes"]):
        t[at] = src[a:a + n].view(t.dtype).view(1, *t.shape[1:])
        a += n
    P.pieces["oob_stated"] += 1


# A request let in straight into decode: its prefill is no pass.

def batch(scheduler) -> bool:
    """Whether SGLang's batch is a prefill of requests whose prompts went round (never of those and others: _admit)."""
    b = scheduler.cur_batch_for_debug
    if b is None or not b.reqs or not b.forward_mode.is_extend() or b.forward_mode.is_target_verify():
        return False
    if route._rids(scheduler) == P.last:    # taken already (input)
        return True
    ours = [r.rid in P.prompts for r in b.reqs]
    assert all(ours) or not any(ours), "a prefill of prompts gone round and of others"
    return ours[0]


def input(scheduler) -> tuple:
    """A prefill's input whose prompts went round: on the head, each request's rows of those come back (_straight);
    on the other ranks nothing."""
    b, group = scheduler.cur_batch_for_debug, scheduler.pp_group
    P.last = route._rids(scheduler)
    with scheduler.pp_comm_stream_ctx:
        if not group.is_last_rank:
            out = {"hidden_states": torch.empty(0, device=group.device)}
        else:
            parts = []
            for r, p, e in zip(b.reqs, b.prefix_lens, b.extend_lens):
                d = P.prompts[r.rid]
                parts.append({k: t[p - d["pre"]:p - d["pre"] + e].to(group.device, non_blocking=True)
                              for k, t in d["host"].items()})
                if p + e == d["n"]:
                    del P.prompts[r.rid]
                    P.unprefilled.discard(r.rid)
            out = {k: torch.cat([x[k] for x in parts]) if len(parts) > 1 else parts[0][k] for k in parts[0]}
        out["__msg_type__"] = "proxy"
        event = scheduler._pp_record_comm_event()
    route._used_on(out, scheduler.forward_stream)
    return out, event


def prefilled(scheduler, forward_batch) -> None:
    """The head's forward of a prefill in the loop: its requests no longer wait (_hold)."""
    if forward_batch.forward_mode.is_extend() and not forward_batch.forward_mode.is_target_verify():
        b = scheduler.cur_batch_for_debug
        P.old_unprefilled.difference_update(r.rid for r in b.reqs if r is not b.chunked_req)


def around(fb, run):
    """The target model's forward (route._after_input): a prefill kept to make prompts' pieces from (_fb; the head's
    first only); the pump off meanwhile; on the head, a prefill straight into decode picks its first tokens."""
    if fb.forward_mode.is_extend() and not fb.forward_mode.is_target_verify() and S.scheduler is not None \
            and (not S.scheduler.pp_group.is_last_rank or P.template is None):
        P.template = fb
    P.in_forward = True
    try:
        out = run()
    finally:
        P.in_forward = False
    if P.first_now:
        logits = out.next_token_logits
        for i, token in P.first_now.items():
            logits[i].fill_(-float("inf"))
            logits[i, token] = 0.0
        P.first_now = {}
    return out


def _next_batch(original, scheduler, *args, **kwargs):
    """SGLang's next batch of a microbatch. A prefill of requests let in straight into decode is no pass: done here
    (_straight), and they go into the microbatch's running batch, whose decode runs now, their first passes sent."""
    from sglang.srt.observability.req_time_stats import set_schedule_time_batch
    route._shown()
    running = kwargs.get("running_batch")
    P.mb = next((i for i, b in enumerate(getattr(scheduler, "running_mbs", ())) if b is running), None)
    plan = original(scheduler, *args, **kwargs)
    b = plan.batch_to_run
    if not P.straight or b is None or not b.reqs or b.reqs[0].rid not in P.straight \
            or not b.forward_mode.is_extend() or b.forward_mode.is_target_verify():
        return plan
    _straight(scheduler, b)
    running = plan.running_batch
    b.filter_batch()                        # (those their first token ended)
    if not b.is_empty():
        if running.is_empty():
            running = b
        else:
            running.merge_batch(b)
    ret = None if running.is_empty() else scheduler.update_running_batch(running)
    ret = None if ret is None or ret.is_empty() else ret
    if ret is not None:
        set_schedule_time_batch(ret)
    return type(plan)(batch_to_run=ret, running_batch=running)


def _straight(scheduler, b) -> None:
    """A prefill of requests let in straight into decode, without a pass: on the head SGLang's run on their rows come
    back, its logits picking the first tokens already sampled (_first); on a rank each prompt's memory copied into the
    request's (_move). Then SGLang's processing of the result, and each first pass sent at once."""
    from sglang.srt.managers.utils import GenerationBatchResult
    from sglang.srt.runtime_context import get_spec
    from sglang.srt.speculative.pp_spec_relay import PPSpecRelayInput
    group, rids = scheduler.pp_group, [r.rid for r in b.reqs]
    head = group.world_size - 1
    assert scheduler._pp_spec_relay, "prompts that overtake need SGLang's PP speculative decoding"
    assert all(r in P.straight for r in rids) and b.chunked_req is None, f"a prefill straight into decode: {rids}"
    firsts = [P.straight.pop(r) for r in rids]
    P.own.difference_update(rids)
    if group.is_last_rank:
        first_passes(scheduler)
        kept, scheduler.cur_batch_for_debug = scheduler.cur_batch_for_debug, b
        P.first_now = {i: token for i, (token, _) in enumerate(firsts)}
        scheduler.forward_stream.wait_stream(torch.cuda.current_stream())   # its batch, made on this stream (as
        try:                                                                 # SGLang's launch of a batch waits)
            with scheduler.forward_stream_ctx:
                scheduler.run_batch(b, route._Later(scheduler))
        finally:
            scheduler.cur_batch_for_debug = kept
    else:
        at, b.forward_iter, b.launch_ts = 0, scheduler.forward_ct, time.monotonic()    # (as run_batch would)
        scheduler.forward_stream.wait_stream(torch.cuda.current_stream())   # its indices, copied up on this stream
        for i, (r, n) in enumerate(zip(b.reqs, b.extend_lens)):
            _move(scheduler, P.prompts[r.rid], b.out_cache_loc[at:at + n], b.req_pool_indices[i:i + 1],
                  b.prefix_lens[i], n)
            at += n
        P.pieces["oob_copied"] += 1
    if P.keeps:
        _pc_keep(scheduler, b)
    tokens = torch.tensor([token for token, _ in firsts], dtype=torch.int64)
    scheduler._pp_spec_set_relay(b, PPSpecRelayInput.degenerate(
        rids, pp._on_gpu(tokens, group.device), get_spec().speculative_num_draft_tokens))
    b.input_ids = None
    scheduler._pp_process_batch_result(b, GenerationBatchResult(next_token_ids=tokens))
    for r, (_, rows) in zip(b.reqs, firsts):
        if rows is None:
            continue
        if r.finished():                    # its first token ended it (a stop string): its first pass never runs
            if sources(S.ranks, group.rank_in_group, True) == [head]:
                with scheduler.pp_comm_stream_ctx:
                    route._voided([route._take(group, head, "proxy", mine=lambda d, k=(r.rid,): d["__rids__"] == k)])
            continue
        S.coming[(r.rid,)] = rows
        route._sent((r.rid,), rows)
        if group.is_last_rank:
            S.gone.add((r.rid,))


def _move(scheduler, p: dict, cells: torch.Tensor, row: torch.Tensor, pre: int, n: int) -> None:
    """A prompt run here into a request's memory, on the forward stream: its K/V into cells (each id space's own ids
    made of them, as SGLang's plan makes a forward's), and its linear-attention state into row's once all its rows are
    in, its slot free again (_drop)."""
    from sglang.srt.mem_cache.kv_loc_plan import IdSpaceKind
    runner = scheduler.tp_worker.model_runner
    pool, space = runner.req_to_token_pool, runner.kv_index_translator.space(IdSpaceKind.FULL)
    with torch.cuda.stream(scheduler.forward_stream):
        torch.cuda.current_stream().wait_event(p["done"])
        assert pre >= p["pre"], f"{p['rid']}: a prefill from {pre}, its prompt from {p['pre']}"
        if space is not None and n:
            at = p["cell"] + pre - p["pre"]
            runner.token_to_kv_pool.move_kv_cache(_phys(runner, cells), _phys(runner, P.cells[at:at + n]))
        if pre + n == p["n"]:
            if p["parts"] and not p["stated"]:
                _stated(scheduler, p)
            if P.mamba is not None:
                mine = pool.get_mamba_indices(row).to(torch.int64)
                pool.mamba_pool.copy_from(pool.translate_mamba_indices(P.mamba[p["slot"]:p["slot"] + 1]),
                                          pool.translate_mamba_indices(mine))
            _drop(p["rid"])


# The replica's rank on prompts' pieces: the copied layer's K/V or state made from that layer's input.

class _Made(Exception):
    """The replica's rank has made the copied layer's writes for prompts' pieces (made): no more of it runs."""


def _pieces_made(runner, fb, inputs: dict) -> None:
    """The replica's rank, on prompts' pieces it has run: the copied layer's K/V or state for them, made as that layer's
    rank made them, from the input it took there: this stage runs again, from that layer, as far as its first write."""
    from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
    from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
    from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
    from p2p import replica
    assert inputs, "a prompt's piece came to the replica's rank without the copied layer's input"
    P.twin, replica.SEGMENTS = True, P.cu   # each request's rows apart, as there (replica._apart)
    try:
        with forward_context(ForwardContext(attn_backend=runner.attn_backend), forward_batch=fb):
            S.model_forward(input_ids=fb.input_ids, positions=fb.positions, forward_batch=fb,
                            pp_proxy_tensors=PPProxyTensors(inputs))
        raise AssertionError("a prompt's piece ran past the copied layer on the replica's rank")
    except _Made:
        pass
    finally:
        P.twin, replica.SEGMENTS = False, None
        residual_batch.clear(fb)


def made(me, named: dict) -> None:
    """The replica's rank, on prompts' pieces from the copied layer's input (route._member): that layer's first write as
    its rank makes it, by the twin on that input (the blocks found as there: probed), into the copy's K/V or state."""
    from p2p import replica
    if not S.staged:
        raise NotImplementedError(f"layer {S.copied}: no column-parallel projection beside its attention module, so "
                                  "the replica's rank can't make its K/V or linear-attention state (PROMPT_STATE sent)")
    fb = named["forward_batch"]
    if probed(me, named):
        S.twin = None
    if S.twin is None:
        S.twin, S.twin_bytes = replica.twin(me, S.staged, S.found[0])
    d = replica.first_write(lambda: type(me).forward(S.twin, **named), S.twin, fb)
    if d["kind"] == "kv":
        route._apply(S.scheduler, d, ())
    else:                                   # the copy's own call, on the copied layer's inputs
        m = next(x for x in me.modules() if type(x).__name__ == "RadixLinearAttention")
        type(m).forward(m, fb, *(d[f"arg{i}"] for i in range(d["args"])), **{k: d[f"kw:{k}"] for k in d["keys"]})
    raise _Made()


def probed(me, named: dict) -> bool:
    """The copied layer (its rank) or its copy (the replica's) on a prompt's piece, the first run outside SGLang's loop:
    whether the blocks its first write comes from grew, found as on a pass (replica.probed); its input left as is."""
    from p2p import replica
    from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
    if "extend" in S.found[1]:
        return False
    fb = named["forward_batch"]
    kept = fb.residual_stream
    out, residual = residual_batch.stream_of(fb).export(named["hidden_states"])
    h = out if residual is None else out + residual
    try:
        return replica.probed(S.found, me, lambda: replica._run(me, h, named), fb)
    finally:
        fb.residual_stream = kept


# Prompts kept for later ones that begin with them (P2P_PP_PREFIX), as a chat's next turn begins with its last. As a
# request goes in, every rank keeps what its layers made of its prompt but its last tokens (_pc_keep; a linear layer's
# state where its piece ends, _pc_snap). The head finds the longest kept prompt a new one begins with (_pc_match): only
# the rest goes round, every rank's pieces start from that one's memory (_pc_start), and SGLang's prefill as from a
# prefix (_prefix_in). The head alone decides which are kept and which make room (_pc_take), and tells every rank, so
# each holds what it is told to start from: none used before it is kept on a rank (_pc_here), or given up while held.

def _pc_kept(n: int) -> int:
    """The tokens kept of an n-token prompt: but its last PREFIX_BACK (the next turn's template writes the reply's
    opening there again, and the draft model reads a token ahead)."""
    return n - PREFIX_BACK


def _pc_here(p: dict) -> bool:
    """Whether the kept prompt a prompt starts from, if any, is kept here as the head said (its version)."""
    return p["x"] < 0 or P.pc_done.get(p["x"], 0) >= p["kept"][2]


def _pc_start(runner, p: dict) -> None:
    """A prompt's first piece, from a kept prompt: that one's cells in its slot's row before its own, and its
    linear-attention state in its slot (on the forward stream)."""
    cell, _ = P.pc_at[p["x"]]
    table = runner.req_to_token_pool.req_to_token
    table[int(P.rows_cpu[p["slot"]]), :p["pre"]] = P.pc_cells[cell:cell + p["pre"]].to(table.dtype)
    if P.mamba is not None:
        pool = runner.req_to_token_pool
        pool.mamba_pool.copy_from(pool.translate_mamba_indices(P.pc_mamba[p["x"]:p["x"] + 1]),
                                  pool.translate_mamba_indices(P.mamba[p["slot"]:p["slot"] + 1]))


def _pc_snap(runner, p: dict) -> None:
    """A prompt kept, its piece ending where it is kept to just run: its slot's linear-attention state as the kept
    prompt's (on the forward stream); on the replica's rank the copied layer's is in it only if made there."""
    if P.mamba is not None:
        pool = runner.req_to_token_pool
        pool.mamba_pool.copy_from(pool.translate_mamba_indices(P.mamba[p["slot"]:p["slot"] + 1]),
                                  pool.translate_mamba_indices(P.pc_mamba[p["y"]:p["y"] + 1]))


def _pc_keep(scheduler, b) -> None:
    """Every rank, a prefill straight into decode done (_straight): each prompt the head keeps, from its request's
    cells (the draft model's too, on the head) into the kept one's, on the forward stream. Kept here from now on; on
    the head ready to start from, and the one it started from passed (it makes room first)."""
    from sglang.srt.mem_cache.kv_loc_plan import IdSpaceKind
    runner = scheduler.tp_worker.model_runner
    spec = getattr(scheduler, "draft_worker", None)                 # (SGLang's EAGLE worker, its draft model's)
    draft = getattr(getattr(spec, "draft_worker", spec), "draft_runner", None)
    table = runner.req_to_token_pool.req_to_token
    with torch.cuda.stream(scheduler.forward_stream):
        for r in b.reqs:
            keep = P.keeps.pop(r.rid, None)
            if keep is None:
                continue
            y, cell, k, version = keep
            src, dst = table[r.kv.req_pool_idx, :k].to(torch.int64), P.pc_cells[cell:cell + k]
            for m in (runner, draft):
                if m is not None and m.kv_index_translator.space(IdSpaceKind.FULL) is not None:
                    m.token_to_kv_pool.move_kv_cache(_phys(m, dst), _phys(m, src))
            P.pc_at[y], P.pc_done[y] = (cell, k), version
            P.pieces["pc_kept"] += 1
            if scheduler.pp_group.is_last_rank:
                _pc_ready(y, version, P.prefixed.get(r.rid, (-1, 0))[0])


def _pc_ready(y: int, version: int, x: int) -> None:
    """The head: kept prompt y (that version) ready to start from, and x, the one its prompt started from, passed."""
    e = P.pc.get(y)
    if e is None or e["version"] != version:
        return
    e["ready"], e["key"] = True, (len(e["ids"]), _pc_hashes(e["ids"])[-1])
    if P.pc_index.get(e["key"]) is None:
        P.pc_lengths[e["key"][0]] += 1
    P.pc_index[e["key"]] = y
    if x in P.pc:
        P.pc[x]["old"] = True


def _pc_hashes(ids) -> list:
    """The hash of each first i tokens of ids, i = 0..len(ids)."""
    out, h = [0], 0
    for t in ids:
        h = (h * 1_000_003 + int(t) + 1) % ((1 << 61) - 1)
        out.append(h)
    return out


def _pc_match(ids) -> tuple:
    """The head: the longest kept prompt ready that tokens ids begin with, and the token after it (the draft model's
    cells hold what it made of each token with the next), as (it, its tokens); or (-1, 0)."""
    lengths = sorted((n for n, c in P.pc_lengths.items() if c > 0 and n <= len(ids)), reverse=True)
    if not P.pc_index or not lengths:
        return -1, 0
    hashes = _pc_hashes(ids[:lengths[0]])
    for n in lengths:
        y = P.pc_index.get((n, hashes[n]))
        if y is not None and tuple(ids[:n]) == P.pc[y]["ids"]:
            P.pc_clock += 1
            P.pc[y]["used"] = P.pc_clock
            P.pieces["pc_hits"] += 1
            P.pieces["pc_hit_tokens"] += n - 1
            return y, n - 1
    return -1, 0


def _pc_take(rid: str, ids, pre: int) -> int:
    """The head, a prompt going round from its token pre on: where it is kept (a slot and its cells), held by its
    request; room made by giving up kept prompts no request holds, those a later turn has passed first, then the least
    used, if giving them up makes room. -1: not kept (too short, PREFIX_MIN, or no room)."""
    k = _pc_kept(len(ids))
    if k <= pre or k > PREFIX_TOKENS or k < PREFIX_MIN:
        return -1
    fits = lambda: P.pc_free and any(n >= k for _, n in P.pc_room)
    if not fits():
        idle = sorted((y for y, e in P.pc.items() if not e["pins"] and e["ready"]),
                      key=lambda y: (not P.pc[y]["old"], P.pc[y]["used"]))
        room = [list(x) for x in P.pc_room]         # all of them given up: room then? Else none is (s208: a chat's
        for y in idle:                              # next turns, read in two rounds, gave up the kept prompts the
            _stretch_freed(room, P.pc[y]["cell"], P.pc[y]["n"])     # later ones began with, and found no room)
        if not (idle or P.pc_free) or not any(n >= k for _, n in room):
            return -1
        for y in idle:
            _pc_drop(y)
            if fits():
                break
    y, P.pc_clock = P.pc_free.popleft(), P.pc_clock + 1
    P.pc_versions[y] += 1
    P.pc[y] = {"ids": tuple(ids[:k + 1]), "n": k, "cell": _stretch_taken(P.pc_room, k), "pins": 0, "ready": False,
               "version": P.pc_versions[y], "old": False, "used": P.pc_clock}
    _pc_pin(rid, y)
    return y


def _pc_pin(rid: str, y: int) -> None:
    """The head: kept prompt y held by request rid (it starts from it, or is kept in it), till rid lets go."""
    P.pc[y]["pins"] += 1
    P.pc_users.setdefault(rid, []).append(y)


def _pc_unpin(rid: str) -> None:
    """The head: request rid lets go of the kept prompts it held; one it was to be kept in, but never was, given up."""
    for y in P.pc_users.pop(rid, ()):
        e = P.pc.get(y)
        if e is not None:
            e["pins"] -= 1
            if not e["pins"] and not e["ready"]:
                _pc_drop(y)


def _pc_drop(y: int) -> None:
    """The head: kept prompt y given up, its slot and cells free again."""
    e = P.pc.pop(y)
    key = e.get("key")
    if key is not None and P.pc_index.get(key) == y:
        del P.pc_index[key]
        P.pc_lengths[key[0]] -= 1
    _stretch_freed(P.pc_room, e["cell"], e["n"])
    P.pc_free.append(y)


def _prefix_in(original, req, *args, **kwargs):
    """SGLang's match of a request against its cache (off: none). One let in from a kept prompt starts its prefill
    there on every rank alike, as from a prefix SGLang holds: its cells that one's (_prefix_cells), its linear-attention
    state copied in as the forward starts, as SGLang copies a cached one."""
    out = original(req, *args, **kwargs)
    hit = P.prefixed.get(req.rid)
    if hit is not None and not req.output_ids:
        x, n = hit
        req.prefix_len = req.kv.cache_protected_len = req.num_matched_prefix_tokens = n
        if P.pc_mamba is not None:
            req.kv.mamba_cow_src_index = P.pc_mamba[x:x + 1]
    return out


def _prefix_cells(original, cache, req):
    """A prefix's cells for a request's row (SGLang's: its tree's path): a kept prompt's, for one let in from it."""
    hit = P.prefixed.get(req.rid)
    if hit is None:
        return original(cache, req)
    cell, _ = P.pc_at[hit[0]]
    return P.pc_cells[cell:cell + req.prefix_len]


def _released(original, cache, req, *args, **kwargs):
    """SGLang lets go of a request's memory: what it was to start from forgotten (a request taken back for memory goes
    round in the loop again, whole), and on the head the kept prompts it held let go of."""
    P.prefixed.pop(req.rid, None)
    P.keeps.pop(req.rid, None)
    _pc_unpin(req.rid)
    return original(cache, req, *args, **kwargs)


def kept() -> list:
    """The head's kept prompts, for route.p2p_held: [tokens, holders, ready, old, last used] each."""
    return [[e["n"], e["pins"], e["ready"], e["old"], e["used"]] for e in P.pc.values()]
