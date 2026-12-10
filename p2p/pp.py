"""How pipeline stages talk over a network, under a plan (P2P_PP_SPREAD): requests over NCCL, each tensor dict as two
NCCL messages (its sizes, then one buffer with the metadata and every tensor): one delay a hop. Needs one GPU per stage.
A receiver that knows a message's layout can queue its receive without waiting for it (receive). One NCCL communicator
a group, made at start. The entry stage (p2p.route's head) sends requests and outputs to every other stage, some at
once and some held (stagger, hold, flush), and can send the next rounds' requests ahead (ahead).
"""
from __future__ import annotations

import collections
import math
import os
import pickle
import time

import torch
import torch.distributed as dist

ENTRY = None               # set by p2p.route: the stage that takes requests in and sends them to every other stage
SENT = []                  # sends under way, alive until done (keep)
_KEPT = 0                  # how many were still under way when keep last let go of those done
ORDER = URGENT = None      # set by p2p.route: the other stages in the order the entry stage sends to them, and those it
LATER = collections.deque()    # sends to at once; the rest it holds (LATER: sends, in order) until flush(), once the
AGE = 0                    # next pass's input is out, or the loop has gone round 3 times (AGE) without one
NEAR = frozenset()         # set by p2p.route: of the stages it holds for, those whose sends go right behind the next
                           # pass's first rows (flush(near=True)): they are needed before the rest of the rows is out
AHEAD = collections.deque()    # the requests of the rounds the entry stage has sent already (ahead), a list a round
RECEIVER = None            # the entry stage's request receiver, once its loop runs
ROUND = None               # set by p2p.route: fn(reqs, read), on a round's requests as a stage takes them in, and on
                           # the entry stage as it reads them too (read), perhaps rounds ahead
WARM = False               # whether its pipeline-group links exist
HANDOFF = None             # set by p2p.route: fn(boundary, forward_batch), the boundary a stage restores its input at
ALIGN = 256                # bytes, as CUDA allocations are: every tensor in a fused buffer is a view that kernels accept
RECEIVED = None            # the last message receive took, as it came: (its sizes, its buffer)
LINKS = None               # set by p2p.route: opens the other links its messages take, after the entry stage's (_warm)
IDLE = None                # set by p2p.route: fn(), called while a stage waits for a message (prompts move on meanwhile)
ADMIT = None               # set by p2p.route: fn(reqs) -> reqs, a round's requests as the entry stage reads them, before
                           # any stage takes them (some held back, others let in); a tuple in it is p2p.route's, not SGLang's


def install() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    if not os.environ.get("P2P_PP_SPREAD"):
        return
    _eager()
    on = lambda path, fn: HookRegistry.register("sglang.srt." + path, fn, HookType.AROUND)
    on("layers.layer_boundary.stage.StageBoundary.from_pp", _written)
    on("managers.scheduler_pp_mixin.SchedulerPPMixin._pp_send_pyobj_to_next_stage", _send_reqs)
    on("managers.scheduler_components.request_receiver.SchedulerRequestReceiver._pull_raw_reqs", _pull_reqs)
    on("managers.scheduler_components.ipc_channels.SchedulerIpcChannels.create", _channels)
    on("managers.scheduler.Scheduler.init_ipc_channels", _ipc)
    on("distributed.parallel_state.GroupCoordinator.send_tensor_dict", _send_fused)
    on("distributed.parallel_state.GroupCoordinator.recv_tensor_dict", _recv_fused)


def _eager() -> None:
    """One NCCL communicator a group, made at start (torch's device_id): a batch of sends uses it (_isend)."""
    original = dist.init_process_group

    def init_process_group(*args, **kwargs):
        if "nccl" in str(kwargs.get("backend", args[0] if args else "")) and torch.cuda.is_available():
            kwargs.setdefault("device_id", torch.device("cuda", torch.cuda.current_device()))
        return original(*args, **kwargs)
    dist.init_process_group = init_process_group


def _written(original, boundary, tensors, forward_batch, **kwargs):
    """A stage's input without a separate residual is a stream already summed (a group's sum, a spread step's parts).
    SGLang takes that only from layers that declare it."""
    if "residual" not in tensors.tensors:
        kwargs["allow_missing_residual"] = True
    if HANDOFF is not None:
        boundary = HANDOFF(boundary, forward_batch)
    return original(boundary, tensors, forward_batch, **kwargs)


# Requests, relayed from stage to stage as point_to_point_pyobj does, but on the world group's NCCL communicator,
# or (ENTRY) sent from one stage to every other.

def _peers():
    """World ranks (this stage, the one it receives requests from, the ones it sends them to) of the rank that relays
    requests, else None. Under ENTRY that stage sends them to every other."""
    from sglang.srt.runtime_context import get_parallel
    p = get_parallel()
    if p.attn_tp_rank or p.attn_cp_rank:
        return None
    at = _world
    if ENTRY is not None:
        e = ENTRY % p.pp_size
        return at(p.pp_rank), at(e), [at(r) for r in range(p.pp_size) if r != e] if p.pp_rank == e else []
    return at(p.pp_rank), at(p.pp_rank - 1), [at(p.pp_rank + 1)]


def _obj_tensors(data, device) -> list:
    payload = pickle.dumps(data) if data else b""
    tensors = [_on_gpu(torch.tensor([len(payload)], dtype=torch.long), device)]
    if payload:
        tensors.append(_on_gpu(torch.frombuffer(bytearray(payload), dtype=torch.uint8), device))
    return tensors


def _isend(tensors: list, dsts: list, group, async_send: bool = True) -> list:
    """Each tensor to each of dsts (world ranks), in order a rank: as one batch where the group's ranks share one NCCL
    communicator (_one_comm), at about half the CPU a send (12 µs against 28, runs/two/send_cost.py): the head sends
    every pass's output and requests to every other rank, 63 at 64 nodes."""
    from sglang.srt.distributed.parallel_state import P2PWork
    if async_send and len(dsts) * len(tensors) > 1 and _one_comm(group):
        ops = [dist.P2POp(dist.distributed_c10d.isend, t, dst, group) for dst in dsts for t in tensors]
        return [P2PWork(w, tensors) for w in dist.batch_isend_irecv(ops)]
    fn = dist.isend if async_send else dist.send
    works = [P2PWork(fn(t, dst, group=group), t) for dst in dsts for t in tensors]
    return works if async_send else []


def _one_comm(group) -> bool:
    """Whether group's ranks share one NCCL communicator, made at start (_eager). A batch of sends uses it,
    and would otherwise make it, waiting for every rank of the group to join (a hang)."""
    return getattr(group, "bound_device_id", None) is not None


def send(tensors: list, dsts: list, group, async_send: bool = True) -> list:
    """Each tensor to each of dsts (world ranks), as one batch (_isend)."""
    return _isend(tensors, dsts, group, async_send)


def _world(pp: int) -> int:
    """The world rank of a pipeline rank's request relay (its attention-TP rank 0)."""
    from sglang.srt.runtime_context import get_parallel
    p = get_parallel()
    return (pp % p.pp_size) * p.tp_size + p.attn_dp_rank * p.attn_cp_size * p.attn_tp_size


def _send_obj(data, dsts: list, async_send: bool) -> list:
    from sglang.srt.distributed.parallel_state import get_world_group
    if not dsts:                            # a stage that relays to none (under ENTRY, all but the entry stage)
        return []
    g = get_world_group()
    return _isend(_obj_tensors(data, g.device), dsts, g.device_group, async_send)


def keep(works) -> None:
    """Sends under way, kept alive (their tensors with them) until they are done. Those done are let go once the list
    has doubled since: with many requests thousands are under way, and checking them all at every send took a busy
    head a third of its CPU."""
    global _KEPT
    SENT.extend(works)
    if len(SENT) >= 2 * _KEPT + 64:
        SENT[:] = [w for w in SENT if not w.work.is_completed()]
        _KEPT = len(SENT)


def stagger(dsts: list, send, rank=lambda r: r) -> list:
    """send(stages) issues the entry stage's sends and returns their works. At once to URGENT (returned); the others
    held: NEAR until the next pass's first rows are out, the rest until all of them are. rank maps a pipeline rank to
    dsts' numbering."""
    if URGENT is None:
        return send(list(dsts))
    order = [d for d in (rank(r) for r in ORDER) if d in set(dsts)]
    urgent, near = {rank(r) for r in URGENT}, {rank(r) for r in NEAR} - {rank(r) for r in URGENT}
    assert set(order) == set(dsts), (order, dsts)
    works = send([d for d in order if d in urgent])
    for later, soon in (([d for d in order if d in near], True), ([d for d in order if d not in urgent | near], False)):
        if later:
            hold(lambda later=later: send(later), near=soon)
    return works


def hold(send, near: bool = False) -> None:
    """Send later (flush), after what the current stream has queued so far: send() issues sends, returns their works.
    near: with the sends that go right behind a pass's first rows."""
    ready = torch.cuda.Event()
    ready.record()
    LATER.append((ready, send, near))


def flush(near: bool = False) -> None:
    """The held sends, in order; near: only those held for right behind a pass's first rows."""
    global AGE
    if not near:
        AGE = 0
    if not any(n or not near for _, _, n in LATER):
        return
    kept = []
    while LATER:
        ready, send, n = LATER.popleft()
        if near and not n:
            kept.append((ready, send, n))
            continue
        torch.cuda.current_stream().wait_event(ready)
        keep(send())
    LATER.extend(kept)


def ahead(rounds: int) -> None:
    """The entry stage sends the next rounds' requests now, with what has come in, so the stages can start on what the
    head sends before its round ends. Its own loop takes the same lists when it gets there (_pull_reqs), so every stage
    still sees the same requests in the same round."""
    peers = _peers()
    if peers:
        for _ in range(rounds - len(AHEAD)):
            AHEAD.append(_round(peers))


def _round(peers) -> list:
    """A round's requests, read as SGLang's stage 0 reads them and sent to every other stage."""
    from sglang.srt.distributed.parallel_state import get_world_group
    g, reqs = get_world_group(), _read(RECEIVER)
    RECEIVER.unwrap_pickle_wrapper(reqs)                 # SGLang does this on stage 0 only
    if ADMIT is not None:
        reqs = ADMIT(reqs)
    tensors = _obj_tensors(reqs, g.device)
    keep(stagger(peers[2], lambda dsts: _isend(tensors, dsts, g.device_group), rank=_world))
    if ROUND is not None and reqs:
        ROUND(reqs, True)
    return reqs


def _recv_obj(src: int):
    from sglang.srt.distributed.parallel_state import get_world_group
    g = get_world_group()
    size = torch.zeros(1, dtype=torch.long, device=g.device)
    _idle(dist.irecv(size, src, group=g.device_group)).wait()
    n = int(size.item())
    if not n:
        return []
    payload = torch.empty(n, dtype=torch.uint8, device=g.device)
    dist.irecv(payload, src, group=g.device_group).wait()
    return pickle.loads(payload.cpu().numpy().tobytes())


def _send_reqs(original, scheduler, data, async_send: bool = False):
    peers = _peers()
    return _send_obj(data, peers[2], async_send) if peers else []


def _pull_reqs(original, receiver):
    from sglang.srt.runtime_context import get_parallel
    p = get_parallel()
    entry = 0 if ENTRY is None else ENTRY % p.pp_size
    if p.pp_rank == entry == 0:
        return original(receiver)
    peers = _peers()
    if not peers:
        return None
    if ENTRY is not None:
        _warm(entry)
    if p.pp_rank != entry:
        reqs = _recv_obj(peers[1])
        if ROUND is not None and reqs:
            ROUND(reqs, False)
        return [r for r in reqs if not isinstance(r, tuple)]
    global AGE, RECEIVER
    RECEIVER = receiver
    if AHEAD:                                            # this round's went ahead (ahead)
        reqs = AHEAD.popleft()
    else:
        AGE += bool(LATER)
        if AGE >= 3:                                     # no pass under way to send them after
            flush()
        reqs = _round(peers)
    if ROUND is not None and reqs:
        ROUND(reqs, False)
    return [r for r in reqs if not isinstance(r, tuple)]


def _warm(entry: int) -> None:
    """NCCL makes a pair's communicator at its first message and both stages must join, so the entry stage opens its
    links to every stage at the first round (and LINKS the others)."""
    global WARM
    from sglang.srt.distributed.parallel_state import get_pp_group
    if WARM:
        return
    g, WARM = get_pp_group(), True
    t = torch.zeros(1, device=g.device)
    if g.rank_in_group != entry:
        dist.recv(t, g.ranks[entry], group=g.device_group)
    else:
        for r in range(g.world_size):
            if r != entry:
                dist.send(t, g.ranks[r], group=g.device_group)
    if LINKS is not None:
        LINKS()


def _read(receiver) -> list:
    """What SGLang's stage 0 takes in each round: requests from the tokenizer, then RPCs, without waiting for any."""
    import zmq
    from sglang.srt.managers.io_struct import sock_recv
    reqs = []
    for sock in (receiver.recv_from_tokenizer, receiver.recv_from_rpc):
        while not receiver.recv_limit_reached(len(reqs)):
            try:
                reqs.append(sock_recv(sock, zmq.NOBLOCK))
            except zmq.ZMQError:
                break
    return reqs


def _channels(original, cls, **kwargs):
    """Under ENTRY the entry stage, not stage 0, holds the sockets to the tokenizer: requests and RPCs in, outputs out."""
    from sglang.srt.runtime_context import get_parallel
    if ENTRY is not None:
        p = get_parallel()
        kwargs["is_rank_zero"] = p.pp_rank == ENTRY % p.pp_size and not p.attn_tp_rank and not p.attn_cp_rank
    return original(cls, **kwargs)


def _ipc(original, scheduler, port_args):
    original(scheduler, port_args)
    if ENTRY is not None:
        scheduler.recv_from_tokenizer = scheduler.ipc_channels.recv_from_tokenizer


def _ours(coord, all_gather_group) -> bool:
    """Whether a tensor dict goes between pipeline stages, where fused takes it."""
    from sglang.srt.distributed.parallel_state import get_pp_group
    if coord is not get_pp_group() or coord.world_size == 1:
        return False
    assert all_gather_group is None or all_gather_group.world_size == 1, "a plan's stages need one GPU each"
    return True


def _padded(n: int) -> int:
    return -(-n // ALIGN) * ALIGN


def _send_fused(original, coord, tensor_dict, dst=None, all_gather_group=None, async_send=False):
    """Two NCCL messages (pack): [metadata bytes, buffer bytes], then the buffer."""
    if not _ours(coord, all_gather_group):
        return original(coord, tensor_dict, dst, all_gather_group, async_send)
    dst = (coord.rank_in_group + 1) % coord.world_size if dst is None else dst
    return send_packed(coord, pack(coord, tensor_dict), dst, async_send)


def pack(coord, tensor_dict: dict) -> tuple:
    """A tensor dict as fused sends it: [metadata bytes, buffer bytes], and the buffer (pickled metadata, then each
    tensor, aligned). Pack once to send the same dict to several stages."""
    from sglang.srt.distributed.parallel_state import _split_tensor_dict
    metadata, tensors = _split_tensor_dict(tensor_dict)
    head = pickle.dumps(metadata)
    parts = [torch.frombuffer(bytearray(head), dtype=torch.uint8).pin_memory()]
    parts += [t.detach().contiguous().reshape(-1).view(torch.uint8) for t in tensors]
    buffer = torch.zeros(sum(_padded(p.numel()) for p in parts), dtype=torch.uint8, device=coord.device)
    at, stream = 0, torch.cuda.current_stream()
    for p in parts:
        if p.is_cuda:                       # copied on this stream, perhaps after the caller has let go of the tensor
            p.record_stream(stream)
        buffer[at:at + p.numel()].copy_(p, non_blocking=True)
        at += _padded(p.numel())
    return _on_gpu(torch.tensor([len(head), buffer.numel()], dtype=torch.long), coord.device), buffer


def _on_gpu(t: torch.Tensor, device) -> torch.Tensor:
    """A CPU tensor copied to the GPU in stream order, without the CPU waiting for the stream to get there."""
    return t.pin_memory().to(device, non_blocking=True)


def send_packed(coord, packed: tuple, dst, async_send: bool = True, group=None) -> list:
    """pack()'s two messages to dst, a rank in coord's group, or to each in a list of them (send), on group (a process
    group over its ranks) if given."""
    dsts = [coord.ranks[d] for d in (dst if isinstance(dst, list) else [dst])]
    return send(list(packed), dsts, group or coord.device_group, async_send)


def _recv_fused(original, coord, src=None, all_gather_group=None):
    if not _ours(coord, all_gather_group):
        return original(coord, src, all_gather_group)
    src = (coord.rank_in_group - 1) % coord.world_size if src is None else src
    return receive(coord, src)[0]


def receive(coord, src: int, layout=None, group=None) -> tuple:
    """(the tensor dict src sent, its layout or None with CPU tensors), and the message as it came in RECEIVED. Given
    the layout of an earlier message like it, the receive is only queued; a message laid out otherwise stops the GPU (a
    device-side assert). group: a process group over coord's ranks to take it on, other than coord's."""
    global RECEIVED
    peer, group, device = coord.ranks[src], group or coord.device_group, coord.device
    if layout is not None:
        expected, n, items = layout
        sizes = torch.empty(2, dtype=torch.long, device=device)
        buffer = torch.empty(n, dtype=torch.uint8, device=device)
        dist.irecv(sizes, peer, group=group).wait()
        dist.irecv(buffer, peer, group=group).wait()
        torch._assert_async((sizes == expected).all())
        RECEIVED = sizes, buffer
        return _unpacked(buffer, items), layout
    sizes = torch.zeros(2, dtype=torch.long, device=device)
    _idle(dist.irecv(sizes, peer, group=group)).wait()
    m, n = sizes.tolist()
    buffer = torch.empty(n, dtype=torch.uint8, device=device)
    dist.irecv(buffer, peer, group=group).wait()
    RECEIVED = sizes, buffer
    items = _items(buffer, m)
    on_cpu = any(place is not None and place[3] for _, _, place in items)
    return _unpacked(buffer, items), None if on_cpu else (sizes, n, items)


def _items(buffer: torch.Tensor, m: int) -> list:
    """A packed message's (key, value or None, place of its tensor or None), from its first m bytes (pack)."""
    from sglang.srt.distributed.parallel_state import TensorMetadata
    items, at = [], _padded(m)
    for key, value in pickle.loads(buffer[:m].cpu().numpy().tobytes()):
        if isinstance(value, TensorMetadata):
            items.append((key, None, (value.dtype, value.size, at, value.device == "cpu")))
            at += _padded(value.dtype.itemsize * math.prod(value.size))
        else:
            items.append((key, value, None))
    return items


def _idle(work):
    """work, once done: meanwhile IDLE runs (a receive not yet come)."""
    if IDLE is not None:
        while not work.is_completed():
            IDLE()
            time.sleep(0)
    return work


def _unpacked(buffer: torch.Tensor, items: list) -> dict:
    out = {}
    for key, value, place in items:
        if place is None:
            out[key] = value
            continue
        dtype, size, at, on_cpu = place
        t = buffer[at:at + dtype.itemsize * math.prod(size)].view(dtype).reshape(size)
        out[key] = t.cpu() if on_cpu else t
    return out
