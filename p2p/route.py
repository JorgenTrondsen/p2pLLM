"""A plan's steps across pipeline ranks: every member of a spread step on a rank of its own, all running at once.

A spread step costs one hop: each rank sends its part to every rank of the next step, which sums them (p2p.replica).
The last rank is the head: it embeds each pass's tokens for the first step, takes requests in, and sends them and each
pass's outputs to every rank, so a pass starts and ends there. A last member's rank holds the layer it copies only as
its replica (p2p.prepare), and makes that layer's K/V or state for each pass itself from the same input (twin). A
verify pass goes in pieces, received ahead, each run as it comes; the head stops once the pass is settled, and sends
each request's next tree as it drafts it, batching held drafts when busy. Requests have passes of their own in SGLang's
microbatches, alone or in pairs by load. New prompts go round outside SGLang's loop (p2p.prompts).

    P2P_PP_SPREAD       the groups to spread, by first layer ("0", "0,10"), or "all" but the last step
    P2P_PP_PLAN         the plan; P2P_PP_SPLIT: layers where a run of whole steps is cut; P2P_PP_REPLICAS: its replicas
                        (P2P_PP_REPLICA_FORM=dense: expanded, a check; P2P_PP_CALIB: sums for pruned groups run whole)
    P2P_PP_STREAM       a verify pass's pieces in tokens ("1,1,2", the last repeated; 0: whole)
    P2P_PP_ROWS         the rows a pass verifies a request on average, each request's by its draft's value (unset: all)
    P2P_PP_MICROBATCHES SGLang's loop slots (2): as many as passes on the ring at once
    P2P_PP_PAIR         a request let in gets a microbatch of its own while the head keeps up, else joins one (auto)
    P2P_PP_OVERTAKE     prompts going round outside SGLang's loop at once (0: none); P2P_PP_PREFIX: prompts kept
    P2P_PP_EARLY        1 (default): the head stops waiting for a greedy pass's pieces once it is settled
    P2P_PP_PROMPT_SUM   1 (default): a prompt goes on as one tensor, hidden states and residual added in the model's
                        dtype (half the bytes); 0: apart, bit for bit as on one GPU
    P2P_PP_CONST        this module's and p2p.prompts' constants set otherwise, for tests ("DRAFT_BATCH=1;...")
"""
from __future__ import annotations

import ast
import collections
import contextlib
import copy as _copy
import ctypes
import dataclasses
import faulthandler
import functools
import inspect
import json
import logging
import math
import os
import signal
import time
import traceback
from types import SimpleNamespace
from typing import NamedTuple

import torch
import torch.distributed as dist

from p2p import family, pp, stream

IDLE_WORKSPACE = 16 << 20    # FlashInfer's workspace on a rank with no full attention (SGLang's: 384 MiB)
TCP_BUFFER = 64 << 20        # the TCP buffers a node needs (README)
KV_MOVE = 32                 # the most tokens a launch of SGLang's K/V move after a verify takes (its own: 256)
DRAFT_BATCH = 32             # the most requests the head drafts at once (_held)
NEAR = 4                     # the steps after the first whose ranks get a pass's output right behind its first rows
RELAY = 4                    # each rank passes the head's outputs on to the ranks this many steps after it (_parents)
HOLD_ALL = False             # tests: the head holds drafts whenever it can, not as it needs (_hold_limit)


def _constants(module=None) -> None:
    """P2P_PP_CONST ("NAME=value;..."): constants of this module (or p2p.prompts) set otherwise, for tests."""
    import sys
    mods = [sys.modules[__name__]] + ([module] if module is not None else [])
    for item in filter(None, os.environ.get("P2P_PP_CONST", "").split(";")):
        name, _, value = (x.strip() for x in item.partition("="))
        owner = next((m for m in mods if name.isupper() and hasattr(m, name)), None)
        assert owner is not None, f"P2P_PP_CONST: no constant {name}"
        setattr(owner, name, ast.literal_eval(value))


def _check_tcp() -> None:
    """Warn if this node's TCP buffers are below TCP_BUFFER: a node reads a link in its passes' order, and a full buffer
    stops the sender, which the reader may be waiting on (64 at once hung so at Linux's 4-6 MB)."""
    try:
        small = {k: v for k in ("tcp_rmem", "tcp_wmem")
                 if (v := int(open(f"/proc/sys/net/ipv4/{k}").read().split()[-1])) < TCP_BUFFER}
    except (OSError, ValueError):
        return
    if small:
        logging.getLogger(__name__).warning(f"net.ipv4 {small} below {TCP_BUFFER >> 20} MB: the pipeline can stall")


# The layout: which layers and steps each rank holds, who sends to whom.

class Rank(NamedTuple):
    start: int               # the layers it holds: [start, end)
    end: int
    first: int               # the steps it runs: first..last
    last: int
    member: "int | None"     # its member of a spread step, or None if it runs its steps whole
    prefill: int             # the layer its prefill starts from: a last member doesn't run the layer it copies


def steps(groups: list, num_layers: int) -> list:
    """The plan's steps in order: its groups, and every other layer alone."""
    starts, out, i = {g[0]: g for g in groups}, [], 0
    while i < num_layers:
        out.append(list(starts.get(i, [i])))
        i += len(out[-1])
    return out


def layout(groups: list, spread: str, num_layers: int, split: str = "") -> list:
    """The ranks in pipeline order. spread: "all", or the groups' first layers, comma separated; split: the layers
    where a run of whole steps is cut onto another rank."""
    s = steps(groups, num_layers)
    firsts = [step[0] for step in s]
    wanted = set(range(len(s) - 1)) if spread == "all" else {firsts.index(int(x)) for x in spread.split(",")}
    cuts = {int(x) for x in split.split(",") if x}
    if len(s) - 1 in wanted:
        raise ValueError("the last step's rank holds the head, so it can't be spread")
    if not cuts <= set(firsts):
        raise ValueError(f"a run can only be cut where a step starts: {sorted(cuts - set(firsts))}")
    ranks, run = [], []

    def flush():
        if run:
            ranks.append(Rank(s[run[0]][0], s[run[-1]][-1] + 1, run[0], run[-1], None, s[run[0]][0]))
            run.clear()
    for j, step in enumerate(s):
        if step[0] in cuts:
            flush()
        if j not in wanted:
            run.append(j)
            continue
        flush()
        if len(step) == 1:                  # a single layer spread is a rank of its own
            run.append(j)
            flush()
            continue
        for k, layer in enumerate(step):
            ranks.append(Rank(step[-2] if k == len(step) - 1 else layer, layer + 1, j, j, k, layer))
    flush()
    return ranks


def sources(ranks: list, i: int, stepwise: bool) -> list:
    """The ranks rank i takes its input from, in member order (stepwise: on decode and verify passes); the first
    step's input is the head's embedding."""
    r = ranks[i]
    if stepwise:
        return _of_step(ranks, r.first - 1) if r.first else [len(ranks) - 1]
    return [k for k, x in enumerate(ranks) if x.end == r.prefill] if r.prefill else [len(ranks) - 1]


def targets(ranks: list, i: int, stepwise: bool) -> list:
    """The ranks rank i sends its output to; on passes the next step's, the replica's rank first (it runs two layers,
    so the step waits for one copy on each link, not all of them)."""
    r = ranks[i]
    slowest_first = lambda ks: sorted(ks, key=lambda k: not _copies(ranks[k]))
    if i == len(ranks) - 1:                 # the head embeds the next pass's tokens for the first step
        return slowest_first(_of_step(ranks, 0)) if stepwise else [k for k, x in enumerate(ranks) if x.prefill == 0]
    if stepwise:
        return slowest_first(_of_step(ranks, r.last + 1))
    return [k for k, x in enumerate(ranks) if x.prefill == r.end]


def _copies(r: Rank) -> bool:
    """Whether a rank holds a replica beside its own layer: the last member of a spread step."""
    return r.member is not None and r.end - r.start > 1


def partners(ranks: list, i: int) -> tuple:
    """(the rank rank i sends the copied layer's updates to, the rank it takes them from); None where none: the
    copied layer's rank and the last member's rank of a spread group."""
    r = ranks[i]
    if r.member is None:
        return None, None
    peers = [k for k, x in enumerate(ranks) if x.member is not None and x.first == r.first]
    return (peers[-1] if i == peers[-2] else None), (peers[-2] if i == peers[-1] else None)


def _of_step(ranks: list, j: int) -> list:
    return [k for k, x in enumerate(ranks) if x.first <= j <= x.last]


def _parents(ranks: list, direct: set, k: int) -> dict:
    """{rank: the rank it takes the head's outputs from} for every rank not in direct: one of the ranks k steps before
    it, which passes them on (_relay); the head's CPU then sends to a few ranks, not to all 63 at 64 nodes."""
    head, out = len(ranks) - 1, {}
    for r in range(head):
        up = [u for u in _of_step(ranks, ranks[r].first - k) if u != head] if k and ranks[r].first >= k else []
        if r not in direct and up:
            out[r] = up[_of_step(ranks, ranks[r].first).index(r) % len(up)]
    return out


def _direct(head: int) -> list:
    """The ranks the head sends each pass's output to itself (_parents)."""
    return [r for r in range(head) if r not in S.parent]


class _State:
    # The plan and this rank.
    groups = spread = None
    split = ""
    ranks = None              # layout() for this model
    target = None             # this process's target model, once loaded (a drafter loads after it)
    pretend = {}              # while a model is built: what the pipeline group's is_first_rank, is_last_rank answer
    planned = False           # a plan is installed, so decode and verify passes go step to step
    scheduler = None
    stream, early, rows, prompt_sum, overtake = (), True, 0, True, 0      # settings (install)
    parent, kids = {}, []     # the rank this one takes the head's outputs from (_parents), and those it passes them to
    relay = into_head = to_head = None  # NCCL groups of their own: outputs passed on, pieces into the head, messages
    linear_only = False       # this rank's layers have linear attention only (_linear_set_up)
    # The ring.
    outputs = collections.deque()   # the head's own outputs (each with when its copy is made)
    inbox = collections.defaultdict(list)   # per source rank: messages received ahead of one of another kind
    received = None          # rank 0: the head's embedding of this pass's tokens
    layouts = {}              # (source rank, kind of pass): its last input's layout (p2p.pp.receive)
    arrives = None            # the event of this pass's input, which the target model's forward waits for
    ends = {}                 # per pass (_rids): the end of its forward here, which its result waits for (_prepped)
    shapes = {}               # per source rank: (rows a request, {key: (dtype, a row's shape)}) of its first piece
    primed = False            # this rank has sent a streamed pass whole: the next ones go in pieces
    incoming = None           # this pass's input coming in pieces (_recv), for the forward to take piece by piece
    streamed = ()             # the ranks this pass's output went to in pieces, which SGLang's own send then skips
    trailing = []             # the head: passes whose last pieces it didn't wait for, kept until they have come
    voided = []               # passes that never ran, kept while receives of their rows may be queued
    coming = {}               # per pass sent ahead (_rids): the rows it verifies (a count, or each request's)
    sent = {}                 # per request: (its rows of the next pass sent, that pass's _rids), while it is coming
    told = {}                 # the first step's ranks: the rows of the passes a composed pass takes its rows from
    pass_rows = pass_sizes = None   # the rows this pass verifies, if fewer than its tree's, and each request's
    side, cut, planners, alive = None, None, {}, []     # pieces' set-ups: their stream, tree links, wrappers (_set_up)
    piecing = deferred = False      # a piece's set-up is made; the head's whole-pass set-up deferred (_deferred)
    compiled, compiles, trimmed = set(), 0, set()       # request counts compiled for (_compiled); first passes run
    verifying = warming = False     # a streamed verify (or its commit) runs; _compiled runs its lengths
    warmed = {}               # the Triton kernels _compiled compiled: their specializations (_late_compiles)
    pieces = collections.Counter()  # what ran here, which tests check (p2p_held)
    # The head's drafting.
    result = None             # this pass's batch and verify result, which its next tree's output is made from
    early_out = False         # this pass's output left with its next tree's rows (_prepared)
    gone = set()              # the passes that left already, as drafted (_send_tree)
    drafted = {}              # per pass sent: its requests' trees as laid out by value, to learn from once verified
    recent, table, fresh, cal, laid, learned = [], None, None, None, None, 0     # rows by value (_laid_out)
    captured = {}             # its draft graphs' candidates by batch size, read after a replay
    held, hold, drafter, batched = [], None, None, None     # held drafts (_held), their limit (_hold_limit)
    shown = collections.deque()     # verified passes' tokens on their way to the CPU (_shown)
    left, trips = {}, collections.deque(maxlen=64)      # when each pass left, and the last ring trips (ms)
    # The copied layer and its replica.
    feeds = fed = None        # partners(): the rank this one sends updates to, the one it takes them from
    copied = layer = None     # the copied layer (id and module) on both of those ranks
    taken = {}                # the copied layer's rank: what this prefill's update holds so far
    discard = False           # a piece but the last runs: the copied layer's calls aren't kept
    post = feed = None        # the streams prefills' updates are sent from (_feed) and taken on (_drain)
    pending = collections.deque()   # the replica's rank: [the pass, its forward's end, its update or None] to apply
    staged = {}               # the replica's rank: the copied layer's input projections, on the CPU (replica.staged)
    found = [{}, set()]       # both ranks: the blocks its first write comes from, and the kinds of pass seen
    twin, twin_bytes, made = None, 0, None      # the copy with those blocks exact, their bytes, this pass's update
    updates = {"sent": 0, "made": 0}
    scratch, scratch_rows = False, None     # SGLang's pipelined verify scratch; the requests it holds here
    one, shared = True, False  # not the head: a request's rows, a request at a time, shared by all linear layers
    committing = None         # while a pass of several requests commits so (_commit): (its requests, its calls)
    calls, wrote = {}, {}     # per pass: its linear calls to run again (_replayed); what last wrote each scratch
    replaying = False
    # Building and memory.
    building, on_cpu, loaded, stages, prepared = False, set(), None, [], None     # the copied layer built on the CPU
    model_forward = None      # the target model's forward, unwrapped (_after_input)
    idle_freed, workspace_sized = 0, None   # FlashInfer's buffers given back, or its workspace cut (_loop)


S = _State()


def install_launcher() -> None:
    """In the process that launches the schedulers: the tokenizer's sockets reach the head across machines (_ports),
    CUDA's 32 hardware queues (_queues), and SGLang's server warm-up p2p_pieces."""
    if os.environ.get("P2P_PP_SPREAD"):
        from sglang.srt.entrypoints.warmup import warmup
        from sglang.srt.plugins.hook_registry import HookRegistry, HookType
        HookRegistry.register("sglang.srt.server_args.PortArgs.init_new", _ports, HookType.AROUND)
        HookRegistry.register("sglang.srt.entrypoints.engine._set_envs_and_config", _queues, HookType.AROUND)
        warmup("p2p_pieces")(_warm_up)


async def _warm_up(disaggregation_mode: str, tokenizer_manager) -> None:
    """SGLang's warm-up p2p_pieces: one request, then each number a microbatch holds, so every rank compiles every
    piece length for them (_compiled) before serving."""
    import random
    from sglang.srt.managers.io_struct import GenerateReqInput
    from sglang.srt.runtime_context import get_parallel, get_schedule
    pp_size, running = get_parallel().pp_size, get_schedule().max_running_requests
    most, rng = get_parallel().pp_max_micro_batch_size or max(1, (running or 2 * pp_size) // pp_size), random.Random(0)
    for k in range(1, most + 1):
        req = GenerateReqInput(input_ids=[[rng.randrange(1000, 20000) for _ in range(32)] for _ in range(k)],
                               sampling_params=[{"max_new_tokens": 48, "temperature": 0, "ignore_eos": True}] * k)
        async for _ in tokenizer_manager.generate_request(req, None):
            pass


def _queues(original, server_args, *args, **kwargs):
    """CUDA's 32 hardware queues, not SGLang's 8: a rank runs more streams than that, and on the head the copy stream's
    uploads queued behind the comm stream's copies of the next tree, which wait for its draft."""
    out = original(server_args, *args, **kwargs)
    os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "32"
    return out


def _ports(original, server_args, *args, **kwargs):
    """Across machines the head, which holds the tokenizer's sockets (p2p.pp ENTRY), is reached over the TCP addresses
    SGLang derives from --dist-init-addr, not its local socket files."""
    out = original(server_args, *args, **kwargs)
    if server_args.nnodes > 1 and out.scheduler_input_ipc_name.startswith("ipc://"):
        from sglang.srt.utils.network import NetworkAddress
        at = NetworkAddress.parse(server_args.dist_init_addr)
        tcp = lambda k: NetworkAddress(at.host, at.port + 1 + k).to_tcp()      # SGLang's port_base and the four after
        out.tokenizer_ipc_name, out.detokenizer_ipc_name, out.rpc_ipc_name, out.metrics_ipc_name = map(tcp, range(4))
        out.scheduler_input_ipc_name = tcp(4)
    return out


def install() -> None:
    if not os.environ.get("P2P_PP_SPREAD"):
        return
    from sglang.srt.environ import envs
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from p2p import prompts
    env = os.environ.get
    S.spread, S.groups = env("P2P_PP_SPREAD"), json.load(open(env("P2P_PP_PLAN")))["groups"]
    S.split, S.early = env("P2P_PP_SPLIT", ""), env("P2P_PP_EARLY", "1") != "0"
    S.prompt_sum = env("P2P_PP_PROMPT_SUM", "1") != "0"
    S.stream = tuple(int(x) for x in env("P2P_PP_STREAM", "1,1,2").split(",") if x.strip() and int(x))
    S.rows, S.overtake = int(env("P2P_PP_ROWS", "0") or 0), int(env("P2P_PP_OVERTAKE", "0"))
    S.scratch = envs.SGLANG_ENABLE_PP_SPEC.get()
    _constants(prompts)
    assert envs.SGLANG_REQ_WAITING_TIMEOUT.get() <= 0 and envs.SGLANG_REQ_RUNNING_TIMEOUT.get() <= 0, \
        "SGLang polls request timeouts on stage 0, which takes no requests in here"
    os.environ.setdefault("SGLANG_PP_COMM_OVERLAP", "1")    # inputs on a stream of their own: the GPU waits for each
    faulthandler.register(signal.SIGUSR2, all_threads=True)  # kill -USR2 <pid>: each thread's Python stack, to stderr
    _check_tcp()
    _late_compiles()

    def indices(original, num_layers, pp_rank, pp_size):
        if pp_size == 1:                    # a drafter's own pipeline group holds all its layers
            return original(num_layers, pp_rank, pp_size)
        S.ranks = layout(S.groups, S.spread, num_layers, S.split)      # SGLang asks for other ranks' layers too
        assert len(S.ranks) == pp_size, f"the plan spread as {S.spread}, split at {S.split or 'nothing'}, needs " \
            f"{len(S.ranks)} pipeline ranks, not {pp_size}"
        head = pp_size - 1                  # it sends outputs and requests at once to the ranks it sends inputs to,
        pp.URGENT = set(targets(S.ranks, head, True)) | set(targets(S.ranks, head, False))
        pp.ORDER = sorted(range(head), key=lambda r: (r not in pp.URGENT, S.ranks[r].first, not _copies(S.ranks[r]), r))
        pp.NEAR = frozenset(r for r in range(head) if S.ranks[r].first <= NEAR)    # right behind a pass's first rows
        S.parent = _parents(S.ranks, pp.URGENT | pp.NEAR, RELAY)
        pp.LINKS = _links if S.parent or S.overtake else None
        return S.ranks[pp_rank].start, S.ranks[pp_rank].end
    patch_indices(indices)
    patch_stage()
    # A rank takes another request's result after its own forward, as SGLang does in prefill rounds: results come
    # straight from the head here, so one request's pass needn't wait for another's to end.
    import sglang.srt.managers.scheduler_pp_mixin as loop
    loop._pp_exchange_outputs_before_forward = lambda **kw: kw["async_batch_depth"] > 0
    pp.ENTRY, pp.HANDOFF = -1, _handoff     # the head: a pass's tokens start and end there
    Scheduler.p2p_held = p2p_held
    on = lambda path, fn: HookRegistry.register("sglang.srt." + path, fn, HookType.AROUND)
    mixin, spec = "managers.scheduler_pp_mixin.SchedulerPPMixin.", "speculative.eagle_worker_v2."
    for name, fn in (("_pp_send_dict_to_next_stage", _send), ("_pp_recv_typed_dict", _recv),
                     ("_pp_prepare_tensor_dict", _prepared), ("_pp_send_output_to_next_stage", _output_slot),
                     ("_pp_process_batch_result", _processed), ("_pp_prep_batch_result", _prepped),
                     ("_pp_spec_rebuild_verify_input", _rebuilt), ("_pp_recv_proxy_tensors", _proxies),
                     ("init_pp_loop_state", _loop), ("_pp_wait_forward_dependencies", _defer)):
        on(mixin + name, fn)
    on("managers.scheduler_components.output_streamer._GenerationStreamAccumulator.accept", _accept)
    on("layers.attention.hybrid_linear_attn_backend.HybridLinearAttnBackend.init_forward_metadata", _linear_set_up)
    on("layers.attention.flashinfer_backend.FlashInferAttnBackend.init_forward_metadata", _deferred)
    on("model_executor.model_runner.ModelRunner.forward", _forward)
    on("layers.radix_linear_attention.RadixLinearAttention.forward", _linear)
    on("speculative.spec_utils.commit_mamba_states_after_verify", _commit)
    on("layers.attention.hybrid_linear_attn_backend.HybridLinearAttnBackend.update_mamba_state_after_mtp_verify",
       _state_committed)
    on("mem_cache.memory_pool.MHATokenToKVPool._init_kv_copy_and_warmup", _kv_move)
    if S.scratch:
        on("mem_cache.memory_pool.MambaPool.__init__", _scratch_pool)
        on("mem_cache.kv_cache_configurator.KVCacheConfigurator._handle_max_mamba_cache", _scratch_budget)
    on("model_loader.loader.DefaultModelLoader.load_model", _construct)
    on("model_loader.loader.DefaultModelLoader.load_weights_and_postprocess", _load)
    on("utils.common.make_layers", _built)
    on("layers.quantization.unquant.UnquantizedLinearMethod.create_weights", _on_cpu)
    on("layers.quantization.unquant.UnquantizedFusedMoEMethod.create_weights", _on_cpu)
    on("model_loader.loader.device_loading_context", _post_load)
    if S.stream:                            # a tree leaves the head when it is drafted
        for name, fn in (("EAGLEWorkerV2.verify", _verified), ("EAGLEWorkerV2.forward_batch_generation", _generated),
                         ("EagleDraftWorker.draft_forward", _chain_drafted), ("EagleDraftWorker.draft", _held)):
            on(spec + name, fn)
        on("speculative.eagle_utils.organize_draft_results", _organized)
    on(spec + "EagleDraftWorker._capture_cuda_graphs", _draft_graphs)
    on("speculative.eagle_draft_cuda_graph_runner.EAGLEDraftCudaGraphRunner.execute", _graph_drafted)
    if S.overtake:
        prompts.install(on)


def patch_indices(fn) -> None:
    """SGLang's get_pp_indices becomes fn(original, num_layers, pp_rank, pp_size): the layers each stage holds."""
    import sys
    import sglang.srt.distributed.utils as utils
    original = utils.get_pp_indices
    patched = functools.partial(fn, original)
    for module in list(sys.modules.values()):    # modules import it by name; later imports find it patched here
        if getattr(module, "get_pp_indices", None) is original:
            module.get_pp_indices = patched


def patch_stage() -> None:
    """The pipeline group's is_first_rank and is_last_rank answer S.pretend while a model is built (_construct,
    p2p.prepare), so SGLang builds and loads what such a stage holds: its embedding, its head."""
    from sglang.srt.distributed.parallel_state import GroupCoordinator, get_pp_group
    if getattr(GroupCoordinator, "_p2p_stage", False):
        return
    for name in ("is_first_rank", "is_last_rank"):
        def answer(group, _name=name, _original=getattr(GroupCoordinator, name)):
            if _name in S.pretend and group is get_pp_group():
                return S.pretend[_name]
            return _original.fget(group)
        setattr(GroupCoordinator, name, property(answer))
    GroupCoordinator._p2p_stage = True


def _loop(original, scheduler):
    """At the start of SGLang's pipeline loop: P2P_PP_MICROBATCHES slots (2), not one a stage, as many as passes on the
    ring at once; this rank's links and memory set up, and the plan in P2P_PP_PLAN installed."""
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.runtime_context import get_parallel
    from p2p import plugin, prompts
    original(scheduler)
    n = int(os.environ.get("P2P_PP_MICROBATCHES", "2")) + get_parallel().pp_async_batch_depth
    more = max(0, n - scheduler.pp_loop_size)
    scheduler.pp_loop_size = n
    for k in ("mbs", "last_mbs", "mb_metadata"):
        setattr(scheduler, k, getattr(scheduler, k)[:n] + [None] * more)
    empty = [ScheduleBatch(reqs=[], batch_is_full=False) for _ in range(more)]
    scheduler.running_mbs = scheduler.running_mbs[:n] + empty
    if S.scheduler is not None:
        return
    # NCCL runs a link's messages in order, so: pieces into the head don't hold back its outputs and trees; a whole
    # message into it doesn't queue behind its outputs to the sender (64 at once hung so); outputs passed on go apart
    ranks = scheduler.pp_group.ranks
    S.into_head, S.to_head = (dist.new_group(ranks=ranks, backend="nccl") for _ in range(2))
    S.relay = dist.new_group(ranks=ranks, backend="nccl") if S.parent else None
    if S.overtake:
        prompts.groups(scheduler)
    S.kids = [k for k, p in S.parent.items() if p == scheduler.pp_group.rank_in_group]
    from sglang.srt.layers.utils.common import PPMissingLayer
    runner = scheduler.tp_worker.model_runner
    full = getattr(runner.attn_backend, "full_attn_layers", None)
    held = {i for i, layer in enumerate(plugin._layers(scheduler)) if not isinstance(layer, PPMissingLayer)}
    S.linear_only = full is not None and not held & set(full)
    if not scheduler.pp_group.is_last_rank:
        if S.linear_only:
            S.idle_freed = _idle_flashinfer(runner.attn_backend)
        else:
            S.workspace_sized = _sized_workspace(runner)
    plan = json.load(open(os.environ["P2P_PP_PLAN"]))
    sums = torch.load(os.environ["P2P_PP_CALIB"]) if os.environ.get("P2P_PP_CALIB") else {}
    install_plan(scheduler, plugin._layers(scheduler), plan if plan.get("keep") else None, sums)
    if S.overtake:
        prompts.reserve(scheduler)


def _output_slot(original, scheduler, next_first_rank_mb_id, *args):
    """SGLang's last rank sends its oldest output when the slot pp_size ahead holds a batch: with other numbers of
    slots than stages (_loop), it is the slot just run still."""
    from sglang.srt.runtime_context import get_parallel
    return original(scheduler, (next_first_rank_mb_id - get_parallel().pp_size) % scheduler.pp_loop_size, *args)


def _links() -> None:
    """The links made at the first round (p2p.pp._warm): those outputs are passed on over, and the prompts'."""
    from p2p import prompts
    if S.parent:
        _relay_links()
    if S.overtake:
        prompts.links()


def _relay_links() -> None:
    """The relay links: each rank takes a message from the one it takes outputs from, then sends one on, so no first
    output waits for its receiver to make the link."""
    from sglang.srt.distributed.parallel_state import get_pp_group
    group = get_pp_group()
    me, t = group.rank_in_group, torch.zeros(1, device=group.device)
    if me in S.parent:
        dist.recv(t, group.ranks[S.parent[me]], group=S.relay)
    for k in S.kids:
        dist.send(t, group.ranks[k], group=S.relay)


# The ring: what each rank sends and takes, and when.

def _stepwise(scheduler) -> bool:
    mode = scheduler.cur_batch_for_debug.forward_mode    # some drafting workers mark the batch itself as verifying
    return S.planned and (mode.is_decode() or mode.is_target_verify())


def _passes(fb) -> bool:
    return fb.forward_mode.is_decode() or fb.forward_mode.is_target_verify()


def _rids(scheduler) -> tuple:
    """The requests of the pass this rank is on: its name, on every rank alike."""
    return tuple(r.rid for r in scheduler.cur_batch_for_debug.reqs)


def _send(original, scheduler, tensor_dict, async_send=True, msg_type="default", ready_event=None):
    me, group = scheduler.pp_group.rank_in_group, scheduler.pp_group
    head = group.world_size - 1
    if msg_type == "output":
        if me != head:
            return []
        dsts = _direct(head)                # at once to the first step's ranks, to the rest once the next input is out
    else:
        assert msg_type == "proxy", msg_type
        dsts = targets(S.ranks, me, _stepwise(scheduler))
    tensor_dict["__msg_type__"] = msg_type
    if msg_type == "proxy":
        if _streams(scheduler):
            S.primed = True                 # the receivers know its layout now
        dsts, S.streamed = [d for d in dsts if d not in S.streamed], ()    # those went in pieces
        if not dsts:                        # all of it went from the forward: waiting here would hold this rank's
            _proxied(scheduler)             # next reads until its last piece
            return []
    works = []
    with scheduler.pp_comm_stream_ctx:
        if ready_event is not None:
            scheduler.device_module.current_stream().wait_event(ready_event)
        if msg_type == "output":
            held = tensor_dict.pop("__held__", None)
            if held is not None:            # its tree isn't drafted yet: it leaves with it, and is kept then (_drafted)
                S.outputs.append(held["out"])
                return works
            sent = tensor_dict.pop("__sent__", False)
            S.outputs.append(({k: v.clone() if hasattr(v, "clone") else v for k, v in tensor_dict.items()},
                              scheduler._pp_record_comm_event()))
            if sent:                        # the other ranks have it: it left with the next tree (_send_tree)
                return works
            packed = pp.pack(group, _slim(tensor_dict))         # once, for every rank
            return pp.stagger(list(dsts), lambda ds: pp.send_packed(group, packed, ds))
        tensor_dict = _one_tensor(tensor_dict, me)              # here: once the forward has made them
        for dst in dsts:
            if dst == head:                 # on the head's own link, not behind its outputs to here
                works += pp.send_packed(group, pp.pack(group, tensor_dict), dst, async_send, group=S.to_head)
            else:
                works += group.send_tensor_dict(tensor_dict, dst=dst, all_gather_group=scheduler.attn_tp_group,
                                                async_send=async_send)
        _proxied(scheduler)                 # after the proxies: the next step's input goes first
    return works


def _proxied(scheduler) -> None:
    """After a pass's output has gone: the end of its forward, which its result waits for (_prepped); the copied
    layer's rank sends a prefill's update (_feed), the replica's rank queues a pass's own (_made) or the sent one."""
    ended = S.ends[_rids(scheduler)] = scheduler.forward_stream.record_event()
    if S.planned:
        _feed(scheduler)
        if S.fed is not None:
            assert S.made is not None or not _passes(scheduler.cur_batch_for_debug), "a pass's update wasn't made"
            S.pending.append([_rids(scheduler), ended, S.made])
            S.made = None


def _prepped(original, scheduler, batch, metadata, outputs):
    """SGLang's processing of a pass's result (its states committed, its K/V moved) waits for that pass's forward."""
    ended = S.ends.pop(tuple(r.rid for r in (getattr(metadata, "fwd_batch", None) or batch).reqs), None)
    if ended is not None:
        torch.cuda.current_stream().wait_event(ended)
    return original(scheduler, batch, metadata, outputs)


def _rebuilt(original, scheduler, batch):
    """SGLang's verify input rebuilt where a tree is relayed: its tree mask sized by the batch's tokens where SGLang
    has not summed them yet, not by the whole context (112 MB for 7 requests of a 64-row tree on Qwen3.8)."""
    from sglang.srt.runtime_context import get_spec
    cpu, kept = batch.seq_lens_cpu, batch.seq_lens_sum
    if kept is not None or cpu is None or cpu.numel() != batch.batch_size():
        return original(scheduler, batch)
    batch.seq_lens_sum = int(cpu.sum()) + cpu.numel() * get_spec().speculative_num_draft_tokens
    try:
        return original(scheduler, batch)
    finally:
        batch.seq_lens_sum = kept
        if getattr(batch.spec_info, "seq_lens_sum", None) is not None:
            batch.spec_info.seq_lens_sum = kept


def _one_tensor(tensors: dict, me: int) -> dict:
    """What a rank of whole layers sends on under a plan: hidden states and residual as one tensor, added in the
    model's dtype (half the bytes), to a spread step's ranks and on prompts (P2P_PP_PROMPT_SUM); else apart, as the
    parts of their float32 sum (_parts), which the next layer reads exactly."""
    if not (S.planned and "residual" in tensors and me != len(S.ranks) - 1):
        return tensors
    if not _stepwise(S.scheduler) and not S.prompt_sum or _stepwise(S.scheduler) and \
            not all(S.ranks[d].member is not None for d in targets(S.ranks, me, True)):
        return _parts(tensors)
    return {"hidden_states": tensors["hidden_states"] + tensors["residual"],
            **{k: v for k, v in tensors.items() if k not in ("hidden_states", "residual")}}


def _parts(tensors: dict) -> dict:
    """Hidden states and residual as the low and high bfloat16 parts of their float32 sum: the next layer's norm reads
    that sum, so it gets the same bits, and the low part's few significant bits code small (~0.82)."""
    h, r = tensors["hidden_states"], tensors["residual"]
    if h.dtype != torch.bfloat16 or r.dtype != torch.bfloat16:
        return tensors
    x = h.float() + r.float()
    hi = x.to(torch.bfloat16)
    lo = (x - hi.float()).to(torch.bfloat16)
    kept = ~torch.isfinite(hi)                  # (a sum past bfloat16's range: that pair as it was)
    return {**tensors, "hidden_states": torch.where(kept, h, lo), "residual": torch.where(kept, r, hi)}


def _summed(parts: list, dtype) -> dict:
    """One step input from its members' parts, added in float32 in member order as replica.py adds them."""
    total = parts[0]["hidden_states"].to(torch.float32, copy=True)
    for p in parts[1:]:
        total += p["hidden_states"]
    return {"hidden_states": total.to(dtype), "__msg_type__": "proxy"}


def _recv(original, scheduler, expected_kind="default", all_gather_group=None):
    from p2p import prompts
    me, group = scheduler.pp_group.rank_in_group, scheduler.pp_group
    head = group.world_size - 1
    if expected_kind == "output" and me == head:
        # Its own, cloned on the comm stream (_send), read once that copy is made: not behind what the comm stream
        # holds by now (the latest tree, which waits for its draft), or the head's CPU waits for it.
        if S.outputs[0][0] is None and S.held:      # its tree is still held: drafted now
            _drafted(scheduler)
        out, made = S.outputs.popleft()
        _used_on(out, scheduler.forward_stream, scheduler.schedule_stream, scheduler.copy_stream)
        return out, made
    if expected_kind == "proxy":
        if S.overtake and prompts.batch(scheduler):
            return prompts.input(scheduler)
        _drain(scheduler, _rids(scheduler))     # this request's updates sent before its pass's input come first
        srcs = _composed(scheduler)
        if srcs is not None and sources(S.ranks, me, True) == [head]:
            return _composed_rows(scheduler, srcs)
        _stale(scheduler)
    srcs = [S.parent.get(me, head)] if expected_kind == "output" else sources(S.ranks, me, _stepwise(scheduler))
    one = expected_kind == "proxy" and _streams(scheduler) and srcs != [head]
    if one and all(src in S.shapes for src in srcs):        # a rank of several steps runs once it all has come
        whole = not _early(scheduler) if me == head else S.ranks[me].last > S.ranks[me].first
        return _pieces_in(scheduler, srcs, whole)
    if S.held and expected_kind == "proxy":     # the head would wait for a pass that may queue behind a held draft
        _drafted(scheduler)
    like = _like(scheduler) if expected_kind == "proxy" else None
    # The head sends a pass's input as it drafts it, before a pass the ranks run first: its inputs name their pass.
    mine = (lambda d: d["__rids__"] == _rids(scheduler)) if expected_kind == "proxy" and srcs == [head] else None
    with scheduler.pp_comm_stream_ctx:
        got = [_take(group, src, expected_kind, like, mine, relayed=me in S.parent and expected_kind == "output")
               for src in srcs]
        if mine is not None:
            _stale(scheduler)               # one the head sent ahead came before this pass's input
        if one and S.stream:                # its rows a request, and each row's shape
            for src, d in zip(srcs, got):
                tensors = {k: v for k, v in d.items() if hasattr(v, "dtype")}
                rows = next(iter(tensors.values())).shape[0] // scheduler.cur_batch_for_debug.batch_size()
                S.shapes[src] = rows, {k: (v.dtype, tuple(v.shape[1:])) for k, v in tensors.items()}
        out = got[0] if len(got) == 1 else _summed(got, scheduler.tp_worker.model_runner.dtype)
        if expected_kind == "output":
            _loose(out)
        if "__next__" in out:               # that request's next pass has left the head already (_send_tree)
            rids, rows = out.pop("__next__")
            S.coming[rids] = rows
            _sent(rids, rows)
        if "__incoming__" in out:           # the head's embedding, the rest of it still coming (_rest_in)
            S.incoming = out.pop("__incoming__")
            if S.ranks[me].last > S.ranks[me].first:        # a rank of several steps runs once it all has come
                _wait(S.incoming["works"])
                out["hidden_states"] = S.incoming["lay"].ordered(out["hidden_states"], S.incoming["n"])
                S.incoming = None
        event = scheduler._pp_record_comm_event()
    # Received on the comm stream, read later on others after the CPU may have let go: a pass's input, and an
    # output's relayed tree, which SGLang lays out for the next pass.
    _used_on(out, scheduler.forward_stream, *((scheduler.schedule_stream, scheduler.copy_stream)
                                              if expected_kind == "output" else ()))
    return out, event


def _used_on(tensors: dict, *streams) -> None:
    """The memory of received tensors is not reused before these streams have read them."""
    for t in tensors.values():
        if torch.is_tensor(t) and t.is_cuda:
            for stream in streams:
                t.record_stream(stream)


def _like(scheduler):
    """What a pass's input is received ahead under (p2p.pp.receive): its kind and batch size, which fix its layout.
    Not with another batch in flight, whose outputs could come first on the same link."""
    batch = scheduler.cur_batch_for_debug
    if not (_stepwise(scheduler) and sum(b is not None for b in scheduler.mbs) == 1):
        return None
    return str(batch.forward_mode), batch.batch_size()


def _take(group, src: int, kind: str, like=None, mine=None, relayed: bool = False) -> dict:
    """The next message of this kind from src (for which mine holds); others wait in S.inbox. like: received ahead
    once one like it has come; relayed: on the link of outputs passed on, which go on to this rank's kids (_relay)."""
    box = S.inbox[("relay", src) if relayed else src]
    fits = lambda d: d["__msg_type__"] == kind and (mine is None or mine(d))
    for j, d in enumerate(box):
        if fits(d):
            return box.pop(j)
    known = S.layouts.get((src, like)) if like is not None and mine is None and not box else None
    on = S.relay if relayed else S.to_head if group.is_last_rank and src != group.rank_in_group else None
    up = relayed or (src == group.world_size - 1 and not group.is_last_rank and group.rank_in_group not in S.parent)
    while True:
        d, layout = pp.receive(group, src, known, on)
        if up and S.kids and d["__msg_type__"] in ("output", "bundle"):
            _relay(group)
        if d["__msg_type__"] == "bundle":   # several outputs as one message (_bundle)
            box.extend(_unbundled(d))
            j = next((j for j, e in enumerate(box) if fits(e)), None)
            if j is not None:
                return box.pop(j)
            continue
        if "__rows__" in d:
            _rest_in(group, src, d)
        if fits(d):
            if like is not None and layout is not None:
                S.layouts[src, like] = layout
            return d
        box.append(d)


def _relay(group) -> None:
    """An output as it came (p2p.pp.RECEIVED), on to the ranks that take theirs from this one, in order; this rank's
    reads wait for those sends, which may read the buffer after a write in place."""
    works = pp.send(list(pp.RECEIVED), [group.ranks[k] for k in S.kids], S.relay)
    for w in works:
        w.work.wait()
    pp.keep(works)
    S.pieces["relayed"] += 1


def _bundle(messages: list) -> dict:
    """Messages to the same ranks as one, their keys numbered: each costs the head's CPU two sends a rank."""
    if len(messages) == 1:
        return messages[0]
    return {"__msg_type__": "bundle", "__n__": len(messages),
            **{f"{i}:{k}": v for i, m in enumerate(messages) for k, v in m.items()}}


def _unbundled(d: dict) -> list:
    out = [{} for _ in range(d["__n__"])]
    for k, v in d.items():
        if ":" in k:
            i, name = k.split(":", 1)
            out[int(i)][name] = v
    return out


def _rest_in(group, src: int, d: dict) -> None:
    """A streamed pass's embedding from the head: its first piece tells the pass's rows and requests, the others follow
    raw, so their receives are queued as soon as it is read; its rows kept as they come (_Lay)."""
    first, (sent, n, reqs) = d["hidden_states"], d.pop("__rows__")    # rows sent a request (perhaps each its own)
    upto, sizes = _rows_of(sent, n)
    bounds = _bounds(upto)
    lay = _Lay(reqs, bounds, sizes)
    assert lay.span(0, bounds[0]).stop == first.shape[0], (bounds, reqs, sizes, first.shape)
    rows = (torch.zeros if upto < n or sizes else torch.empty)(
        lay.buffer(n), *first.shape[1:], dtype=first.dtype, device=first.device)
    rows[:first.shape[0]] = first
    works = [[]] + [[dist.irecv(rows[lay.span(a, b)], group.ranks[src], group=group.device_group)] if lay.sent(a, b)
                    else [] for a, b in zip(bounds, bounds[1:])]
    S.pieces["received"] += sum(map(len, works))
    d["hidden_states"] = rows
    d["__incoming__"] = {"bounds": bounds, "works": works, "parts": [{"hidden_states": rows}],
                         "out": {"hidden_states": rows}, "multi": False, "reqs": reqs, "n": n, "lay": lay}


def _processed(original, scheduler, batch, result):
    """After a pass's result: a request that ended leaves a pass sent ahead that never runs, whose other requests' rows
    their next pass takes (_composed); the first step's ranks take it off the head's link at once. The replica's updates
    of these requests are applied first, as their memory may be let go."""
    from p2p import prompts
    _drain(scheduler, tuple(r.rid for r in batch.reqs))
    out = original(scheduler, batch, result)
    if S.overtake and scheduler.pp_group.is_last_rank:
        prompts.settle(batch)
    if not (S.coming or S.gone):
        return out
    group = scheduler.pp_group
    head, live = group.world_size - 1, _live(scheduler)
    S.gone = {k for k in S.gone if live.issuperset(k)}
    S.drafted = {k: v for k, v in S.drafted.items() if live.issuperset(k)}
    S.left = {k: v for k, v in S.left.items() if live.issuperset(k)}
    S.sent = {r: v for r, v in S.sent.items() if v[1] in S.coming and r in live}
    first = sources(S.ranks, group.rank_in_group, True) == [head]
    for rids in [k for k in S.coming if not live.issuperset(k)]:
        mine = lambda d, rids=rids: d["__rids__"] == rids
        if not live.isdisjoint(rids):       # its other requests' next pass takes their rows (_composed)
            if first:
                with scheduler.pp_comm_stream_ctx:
                    S.inbox[head].append(_take(group, head, "proxy", mine=mine))
            continue
        S.coming.pop(rids, None)
        if first:
            with scheduler.pp_comm_stream_ctx:
                _voided([_take(group, head, "proxy", mine=mine)])
    return out


def _sent(rids: tuple, rows) -> None:
    """Each request's rows of the next pass the head sent rids (a count, or each request's own)."""
    for i, r in enumerate(rids):
        S.sent[r] = (rows[i] if isinstance(rows, (tuple, list)) else rows), rids


def _composed(scheduler):
    """A verify pass none was sent for, whose requests' rows all left with other passes (a pair whose other request
    ended, a request joined by one just let in): it runs on those rows, every rank judging alike (_sent); returns
    those passes, which never run, or None."""
    rids = _rids(scheduler)
    if not rids or rids in S.coming or not _stepwise(scheduler) \
            or any(r not in S.sent or S.sent[r][1] not in S.coming for r in rids):
        return None
    from sglang.srt.runtime_context import get_spec
    rows = [S.sent[r][0] for r in rids]
    srcs = list(dict.fromkeys(S.sent[r][1] for r in rids))
    # streamed, a count only if it's a piece's end: else each request's, which _rows_of runs up to one (a run of
    # another length would compile while serving, _compiled)
    one = len(set(rows)) == 1 and (not S.stream or rows[0] in _bounds(get_spec().speculative_num_draft_tokens))
    S.coming[rids] = rows[0] if one else tuple(rows)
    S.pieces["composed"] += 1
    if scheduler.pp_group.is_last_rank:
        S.gone.difference_update(srcs)
        for p in srcs:
            S.coming.pop(p, None)
            S.drafted.pop(p, None)
    else:
        S.told = {p: S.coming.pop(p) for p in srcs}
    return srcs


def _composed_rows(scheduler, srcs: list) -> tuple:
    """On the first step's ranks, a composed pass's input: each request's rows from the message of the pass they came
    with (all in by now), as a pass sent whole: a request's n rows after another's, zeros past those sent."""
    from sglang.srt.runtime_context import get_spec
    group, n, rids, told = scheduler.pp_group, get_spec().speculative_num_draft_tokens, _rids(scheduler), S.told
    head, blocks = group.world_size - 1, {}
    with scheduler.pp_comm_stream_ctx:
        for p in srcs:
            d = _take(group, head, "proxy", mine=lambda d, p=p: d["__rids__"] == p)
            inc = d.pop("__incoming__", None)
            if inc is not None:             # it came in pieces (_rest_in)
                _wait(inc["works"])
                full = inc["lay"].ordered(d["hidden_states"], n)
            else:
                upto, sizes = _rows_of(told[p], n)
                x = d["hidden_states"]
                full = _Lay(len(p), _bounds(upto), sizes).ordered(x, n) if sizes else \
                    _padded(x.view(len(p), -1, *x.shape[1:]), n)
            for i, r in enumerate(p):
                blocks[r] = full[i * n:(i + 1) * n]
        out = {"hidden_states": torch.cat([blocks[r] for r in rids]), "__msg_type__": "proxy", "__rids__": rids}
        event = scheduler._pp_record_comm_event()
    _stale(scheduler)
    _used_on(out, scheduler.forward_stream)
    return out, event


def _stale(scheduler) -> None:
    """Passes the head sent ahead for requests that now run with others, or without some: void, as no rank runs them;
    the first step's ranks drop theirs from the head's link, read before this pass's input."""
    now = _rids(scheduler)
    old = lambda r: r != now and not set(r).isdisjoint(now)
    for r in [r for r in S.coming if old(r)]:
        del S.coming[r]
    if scheduler.pp_group.is_last_rank:
        S.gone = {r for r in S.gone if not old(r)}
        S.drafted = {r: v for r, v in S.drafted.items() if not old(r)}
        return
    box = S.inbox[scheduler.pp_group.world_size - 1]
    void = [d for d in box if d["__msg_type__"] == "proxy" and old(d.get("__rids__", now))]
    if void:
        box[:] = [d for d in box if all(d is not v for v in void)]
        _voided(void)


def _voided(passes: list) -> None:
    """Passes that never run, as taken off the head's link: kept till the receives of their rows are done."""
    pending = lambda d: not all(w.is_completed() for ws in d.get("__incoming__", {}).get("works", ()) for w in ws)
    S.voided = [d for d in S.voided if pending(d)] + passes


def _defer(original, scheduler):
    """The target model's forward waits for its input (_after_input), not SGLang's set-up before it: FlashInfer's
    planning there would hold the CPU until the input came."""
    S.arrives, scheduler.pp_proxy_recv_event = scheduler.pp_proxy_recv_event, None
    return original(scheduler)


_KEYS = ("next_token_ids", "spec_accept_lens", "spec_new_seq_lens", "spec_bonus_tokens", "spec_accept_index",
         "spec_next_chain", "spec_next_parents", "spec_next_top_scores")   # a verify pass's output, by number (_slim)
_WIRE = {1: torch.uint8, 2: torch.int16, 4: torch.int32}


def _slim(output: dict) -> dict:
    """A pass's output as the other ranks take it (_loose undoes it): without what only the head reads, each
    request's first tokens up to a pass's most, accept indices into its own tree, and each integer in as few bytes as
    its range needs, all as one tensor."""
    if "spec_accept_lens" not in output:
        return output
    out = {k: v for k, v in output.items() if not k.startswith("draft_")}
    reqs = out["spec_accept_lens"].numel()
    n = out["next_token_ids"].numel() // reqs
    index, parents = out.get("spec_accept_index"), out.get("spec_next_parents")
    m = n if index is None else index.shape[-1]             # the most a pass accepts: its steps and the bonus token
    tree = 2                                                # the tree's indices, into the draft's candidates
    if parents is not None and m > 2 and (parents.shape[-1] - 1) % (m - 2) == 0:
        topk = (parents.shape[-1] - 1) // (m - 2)
        tree = 1 if topk + (m - 2) * topk * topk < 255 else 2
    # (bytes a value, how: 1 a prefix of each request's, 2 into each request's own tree + 1, 3 + 1, 4 not sent, its arg)
    how = {"next_token_ids": (4, 1, (reqs, m)), "spec_accept_lens": (1 if m < 256 else 2, 0, 0),
           "spec_accept_index": (1 if n < 255 else 2, 2, n), "spec_next_chain": (0, 4, 0),
           "spec_next_parents": (tree, 3, 0), "spec_next_top_scores": (tree, 0, 0)}
    items = []
    for k in [k for k, v in out.items() if torch.is_tensor(v) and v.dtype in (torch.int32, torch.int64)]:
        v, (size, kind, arg) = out.pop(k), how.get(k, (4, 0, 0))
        shape = tuple(v.shape)
        if kind == 2 and (v.dim() != 2 or v.shape[0] != reqs):
            size, kind = 4, 0
        if kind == 1:
            v = v.reshape(reqs, -1)[:, :m]
        elif kind == 2:
            v = torch.where(v >= 0, v - arg * torch.arange(reqs, device=v.device).view(-1, 1) + 1, 0)
        elif kind == 3:
            v = v + 1
        items.append(((_KEYS.index(k) if k in _KEYS else k, output[k].dtype == torch.int64, shape, size, kind, arg), v))
    items.sort(key=lambda item: -item[0][3])                # widest first: each lies aligned for its view (_loose)
    out["__ints__"] = torch.cat([v.reshape(-1).to(_WIRE[r[3]]).view(torch.uint8) for r, v in items if r[4] != 4])
    out["__recipe__"] = tuple(r for r, _ in items)
    return out


def _loose(out: dict) -> dict:
    """A received output's integer tensors back as the head made them (_slim); the next tree's tokens as zeros."""
    if "__ints__" not in out:
        return out
    flat, at = out.pop("__ints__"), 0
    for code, wide, shape, size, kind, arg in out.pop("__recipe__"):
        k, dtype = _KEYS[code] if isinstance(code, int) else code, torch.int64 if wide else torch.int32
        if kind == 4:
            out[k] = torch.zeros(shape, dtype=dtype, device=flat.device)
            continue
        count = arg[0] * arg[1] if kind == 1 else math.prod(shape)
        v = flat[at:at + count * size].view(_WIRE[size]).to(dtype)
        at += count * size
        if kind == 1:
            v = torch.zeros(arg[0], math.prod(shape) // arg[0], dtype=dtype, device=v.device).index_copy_(
                1, torch.arange(arg[1], device=v.device), v.view(arg))
        elif kind == 2:
            v = v.view(shape)
            v = torch.where(v > 0, v - 1 + arg * torch.arange(shape[0], device=v.device).view(-1, 1), -1).to(dtype)
        elif kind == 3:
            v = v - 1
        out[k] = v.reshape(shape)
    return out


def _to_all(scheduler, tensor_dict: dict) -> None:
    """A message from the head to every other rank (through those that pass it on, _relay), staggered as outputs are."""
    group = scheduler.pp_group
    packed = pp.pack(group, tensor_dict)
    pp.keep(pp.stagger(_direct(group.world_size - 1), lambda ds: pp.send_packed(group, packed, ds)))


# Passes in pieces. A verify pass's first b tokens are a tree of their own (SGLang lays a tree out parents first), so a
# rank runs SGLang's verify of each piece's first tokens as they come and sends the new rows on at once.

def _after_input(model) -> None:
    """The target model's forward runs once its input has come (SGLang reads the signature, which it keeps); a
    streamed pass runs in pieces (_in_pieces), on the rows the head sent of it (P2P_PP_ROWS)."""
    from p2p import prompts
    original = S.model_forward = model.forward

    @functools.wraps(original)
    def forward(*args, **kwargs):
        if not S.overtake:
            return run(*args, **kwargs)
        fb = inspect.signature(original).bind(*args, **kwargs).arguments["forward_batch"]
        return prompts.around(fb, lambda: run(*args, **kwargs))     # (its template, first tokens: p2p.prompts)

    def run(*args, **kwargs):
        if S.arrives is not None:
            torch.cuda.current_stream().wait_event(S.arrives)
            S.arrives = None
        incoming, S.incoming = S.incoming, None
        S.pass_rows, S.pass_sizes = (S.coming.pop(_rids(S.scheduler), None) if S.coming else None), None
        if S.pass_rows is not None:
            fb = inspect.signature(original).bind(*args, **kwargs).arguments["forward_batch"]
            S.pass_rows, S.pass_sizes = _rows_of(S.pass_rows, _tokens(fb))
            if S.scheduler.pp_group.is_last_rank:   # rows past those sent can't be accepted
                info = fb.spec_info
                cap = S.pass_rows if S.pass_sizes is None else \
                    _pinned(S.pass_sizes, info.retrieve_next_token.device).view(-1, 1)
                for links in (info.retrieve_next_token, info.retrieve_next_sibling):
                    links.masked_fill_(links >= cap, -1)
        if incoming is None and not (S.stream and S.primed and S.planned):
            return original(*args, **kwargs)
        named = inspect.signature(original).bind(*args, **kwargs).arguments
        if incoming is None and not (_passes(named["forward_batch"]) and not S.scheduler.pp_group.is_last_rank):
            return original(*args, **kwargs)
        S.verifying = named["forward_batch"].forward_mode.is_target_verify()
        try:
            return _in_pieces(model, original, named, incoming)
        finally:
            S.verifying = False
    model.forward = forward


def _bounds(n: int) -> list:
    """Where each piece of a streamed pass of n tokens ends, on every rank alike (p2p.stream.pieces)."""
    return stream.pieces(n, S.stream)


def _streams(scheduler) -> bool:
    """A decode or verify pass that streams (P2P_PP_STREAM), the same pass on every rank."""
    return bool(S.stream) and _stepwise(scheduler)


def _early(scheduler, verify: bool = False) -> bool:
    """Whether the head can stop waiting for this pass's pieces once it is settled (p2p.stream.settled): a verify pass
    accepted greedily. verify: known to be one before its forward (SGLang marks the batch only there)."""
    batch = scheduler.cur_batch_for_debug
    info = getattr(batch, "sampling_info", None)
    return S.early and (verify or batch.forward_mode.is_target_verify()) and bool(getattr(info, "is_all_greedy", False))


def _pieces_in(scheduler, srcs: list, whole: bool, on=None):
    """This pass's input from srcs in pieces, each piece's receives queued into its rows (whole: wait for all, run
    once). Buffers are allocated on the receiving stream, so memory freed on another stream isn't written under its
    queued reads (an out-of-bounds read once on a loaded GPU)."""
    from p2p import prompts
    group, device = scheduler.pp_group, scheduler.pp_group.device
    frm = S.into_head if group.is_last_rank else group.device_group
    n, reqs = S.shapes[srcs[0]][0], scheduler.cur_batch_for_debug.batch_size()
    upto, sizes = _rows_of(S.coming.get(_rids(scheduler), n), n)      # the rows the head sent of its trees
    bounds, alloc = _bounds(upto), torch.zeros if upto < n or sizes else torch.empty
    lay, works = _Lay(reqs, bounds, sizes), [[] for _ in bounds]
    with (scheduler.pp_comm_stream_ctx if on is None else torch.cuda.stream(on)):
        parts = [{k: alloc(lay.buffer(n), *shape, dtype=dtype, device=device)
                  for k, (dtype, shape) in S.shapes[src][1].items()} for src in srcs]
        for src, bufs in zip(srcs, parts):
            assert not S.inbox[src], f"messages from rank {src} waiting while its input comes in pieces"
            for k, (a, b) in enumerate(zip([0] + bounds, bounds)):
                if lay.sent(a, b):          # (a piece of rows no request was sent comes as nothing)
                    works[k] += [dist.irecv(t[lay.span(a, b)], group.ranks[src], group=frm) for t in bufs.values()]
                    S.pieces["received"] += 1
        incoming = {"bounds": bounds, "works": works, "parts": parts, "multi": len(parts) > 1, "reqs": reqs, "n": n,
                    "lay": lay}
        if whole:
            _wait(works)
            out = parts[0] if len(parts) == 1 else _summed(parts, scheduler.tp_worker.model_runner.dtype)
            out = {k: lay.ordered(v, n) if torch.is_tensor(v) else v for k, v in out.items()}
        else:
            with torch.cuda.stream(scheduler.forward_stream):       # summed there, piece by piece (_sum_piece)
                out = parts[0] if len(parts) == 1 else {"hidden_states": alloc(
                    lay.buffer(n), *parts[0]["hidden_states"].shape[1:], dtype=scheduler.tp_worker.model_runner.dtype,
                    device=device)}
            S.incoming = {**incoming, "out": out}
        event = scheduler._pp_record_comm_event() if on is None else torch.cuda.current_stream().record_event()
    for t in (*(t for bufs in parts for t in bufs.values()), *out.values()):
        if hasattr(t, "record_stream"):
            t.record_stream(scheduler.forward_stream)
    if S.held and not _in(works[0]):        # the head would wait for this pass: the held trees go first
        _drafted(scheduler)
    if group.is_last_rank and on is None and S.overtake and prompts.due() and prompts.keeps_up(scheduler, 0, 0.5):
        from sglang.srt.runtime_context import get_parallel
        if not get_parallel().pp_async_batch_depth:      # (else its outputs go after this, before its forward)
            prompts.pumped([w for ws in works for w in ws] if whole else works[0], scheduler.forward_stream)
    return {**out, "__msg_type__": "proxy"}, event


def _in(works: list, ms: float = 4.0) -> bool:
    """Whether these receives complete within ms: the time the GPU may still take for the head's last pass."""
    end = time.perf_counter() + ms / 1e3
    while not all(w.is_completed() for w in works):
        if time.perf_counter() > end:
            return False
        time.sleep(5e-5)
    return True


def _in_pieces(model, original, named: dict, incoming) -> object:
    """The target model's forward on a streamed pass, on its rows as they come: each run on every request's rows up to
    a piece's end (a tree's first rows are a tree), linear attention's state put back after it unless it is the pass. A
    rank runs each piece once it has come (behind: all those come at once) and sends its new rows on at once; its last
    run is the pass, the only one whose calls feed the replica's updates. The head, on a greedy verify, follows the
    model's choices (p2p.stream.settled): once every request's branch ends, that run is the pass, its other rows zero
    and their links cut; pieces not waited for stay queued (S.trailing)."""
    from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
    fb = named["forward_batch"]
    if incoming is None:
        if not (S.stream and S.primed and S.planned):
            return original(**named)
        if fb.batch_size not in S.compiled:     # a count first met in a pass that came whole (_composed_rows)
            kept, given = S.received, named.get("pp_proxy_tensors")
            _compiled(original, named, fb, *_side(S.scheduler.tp_worker.model_runner, fb, _bounds(_tokens(fb))),
                      family.layers(model), given.tensors if given is not None else {"hidden_states": kept})
            S.received = kept               # rank 0's input (the zeros' took its place)
        return _whole_in_pieces_out(original, named, fb)
    runner, group = S.scheduler.tp_worker.model_runner, S.scheduler.pp_group
    head, me = group.is_last_rank, group.rank_in_group
    n, bounds, works, reqs, lay = _tokens(fb), incoming["bounds"], incoming["works"], incoming["reqs"], incoming["lay"]
    # fewer: the tree's best rows only, the links past them cut (_after_input)
    assert bounds[-1] <= n and (head or reqs == fb.batch_size), (bounds, n, reqs)
    backends, whole = _side(runner, fb, bounds)
    deferred, dsts, layers, outs, done, want = head and S.deferred, [], family.layers(model), [], 0, 0
    if head:
        info, S.deferred = fb.spec_info, False
        trees = list(zip(*(t.reshape(reqs, -1).tolist()
                           for t in (info.draft_token, info.retrieve_next_token, info.retrieve_next_sibling))))
        S.trailing = [x for x in S.trailing if not all(w.is_completed() for ws in x["works"] for w in ws)]
    elif S.primed:
        dsts = targets(S.ranks, me, True)
    _compiled(original, named, fb, backends, None if deferred else whole, layers, incoming["out"])
    come = lambda i: all(w.is_completed() for w in works[i])
    behind = not head and come(0)           # its input began coming before it got there: it runs all at once
    while True:
        k = m = next(i for i, b in enumerate(bounds) if b > want)
        while m + 1 < len(bounds) and (behind or come(m + 1)):
            m += 1                          # and every later piece that has come already
        S.pieces["merged"] += m - k
        end, last = bounds[m], not head and m == len(bounds) - 1
        sub, metadata = (fb, whole) if end == n and not deferred else \
            _set_up(runner, backends, fb, end, m, S.cut[m] if S.cut is not None else None)
        for b, x in zip(backends, metadata):
            b.forward_metadata = x
        for i in range(done, m + 1):
            with _clocked("waits") if head else contextlib.nullcontext():    # the head's GPU waiting (_hold_limit)
                for w in works[i]:
                    w.wait()
            _sum_piece(incoming, bounds[i - 1] if i else 0, bounds[i], runner.dtype)
        done, S.discard = m + 1, not (head or last)     # the replica's updates: the pass's calls only
        with contextlib.ExitStack() as undo:
            if not last:
                undo.enter_context(family.restored_state(*layers, verify=True))
            out = _run(original, named, sub, {key: lay.upto(t, end) for key, t in incoming["out"].items()})
            if head:
                S.pieces["runs"] += 1
                choices = out.next_token_logits[:reqs * end].argmax(-1).view(reqs, end).tolist()   # the CPU waits here
                settles = [stream.settled(*tree, choice) for tree, choice in zip(trees, choices)]
                if all(at is not None for at, _ in settles):
                    undo.pop_all()          # the settling run's state stays
                    break
                want = max(w for at, w in settles if at is None)
        S.discard = False
        if head:
            continue
        rows, start = _one_tensor(out.tensors, me), bounds[k - 1] if k else 0
        for a, b in zip([start] + bounds[k:m], bounds[k:m + 1]):    # as the pieces came: the next ranks' receives
            if dsts and lay.sent(a, b):
                _send_piece(group, {key: lay.new(t, end, a, b) for key, t in rows.items()}, dsts)
        outs.append({key: t.reshape(reqs, end, *t.shape[1:])[:, start:end] for key, t in rows.items()})
        if last:
            S.streamed = tuple(dsts)
            # each row as the run that sent it made it, the rows not sent as zeros, one request after another
            return PPProxyTensors({key: _padded(torch.cat([o[key] for o in outs], 1), n) for key in outs[0]})
        want = end
    for b, x in zip(backends, whole):
        b.forward_metadata = x
    S.pieces["passes"] += 1
    _learn(trees, choices)
    S.pieces["rows"] += end
    S.pieces["of"] += n
    if end < n:
        for links in (info.retrieve_next_token, info.retrieve_next_sibling):
            links.masked_fill_(links >= end, -1)
        out = _copy.copy(out)
        for name, v in vars(out).items():
            if torch.is_tensor(v) and v.dim() and v.shape[0] == reqs * end:
                setattr(out, name, _padded(v.reshape(reqs, end, *v.shape[1:]), n))
        S.trailing.append(incoming)
    return out


def _run(original, named: dict, sub, rows: dict):
    """The target model's forward on a piece's forward batch sub, its input rows (rank 0's through its stub embedding,
    _received)."""
    from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
    if S.scheduler.pp_group.rank_in_group == 0:
        S.received, given = rows["hidden_states"], {}
    else:
        given = {"pp_proxy_tensors": PPProxyTensors(rows)}
    return original(**{**named, "input_ids": sub.input_ids, "positions": sub.positions, "forward_batch": sub, **given})


def _wait(works: list) -> None:
    """Every receive of an input coming in pieces: [[a work per tensor] per piece]."""
    for w in (w for ws in works for w in ws):
        w.wait()


def _sum_piece(incoming: dict, a: int, b: int, dtype) -> None:
    """Rows a..b of a step input coming in pieces from several ranks: their parts summed as _summed sums whole ones."""
    if incoming["multi"]:
        at = incoming["lay"].span(a, b)
        rows = [{"hidden_states": p["hidden_states"][at]} for p in incoming["parts"]]
        incoming["out"]["hidden_states"][at] = _summed(rows, dtype)["hidden_states"]


class _Lay:
    """Where a pass's rows lie as they come: piece [a, b) is rows a..b of every request's tree, one request after
    another (reqs requests, pieces ending at bounds; sizes: each request's rows sent, or None: all up to bounds[-1]);
    how a run's rows, every request's 0..end, are taken from them (upto) and sent on (new)."""

    def __init__(self, reqs: int, bounds: list, sizes: tuple = None):
        self.reqs, self.bounds, self.sizes, self.cached, self.starts, at = reqs, list(bounds), sizes, {}, [0], 0
        for a, b in zip([0] + self.bounds, self.bounds):
            at += reqs * (b - a) if sizes is None else sum(self.count(s, a, b) for s in sizes)
            self.starts.append(at)

    @staticmethod
    def count(size: int, a: int, b: int) -> int:
        return min(max(size - a, 0), b - a)

    def buffer(self, n: int) -> int:
        """The rows of a buffer for the pass as it comes: every request's n, or those sent and a row of zeros."""
        return self.reqs * n if self.sizes is None else self.starts[-1] + 1

    def span(self, a: int, b: int) -> slice:
        """Where the pieces from row a to row b (piece ends, or 0) lie in it."""
        i = lambda x: 0 if x == 0 else self.bounds.index(x) + 1
        return slice(self.starts[i(a)], self.starts[i(b)])

    def sent(self, a: int, b: int) -> bool:
        at = self.span(a, b)
        return at.stop > at.start

    def upto(self, rows, end: int):
        """A copy of every request's rows 0..end (a piece's end), one request after another, the rows not sent zeros."""
        if self.reqs == 1:
            m = end if self.sizes is None else min(end, self.sizes[0])
            return rows[:m].clone() if m == end else torch.cat([rows[:m], rows.new_zeros(end - m, *rows.shape[1:])])
        if self.sizes is None:
            index, made = _order(self.reqs, tuple(self.bounds[:self.bounds.index(end) + 1]), rows.device)
            if made is not None:
                torch.cuda.current_stream().wait_event(made)
        else:
            index = self._index(("upto", end), rows.device, lambda: [
                self._place(i, j) if j < s else self.starts[-1] for i, s in enumerate(self.sizes) for j in range(end)])
        return rows.index_select(0, index)

    def new(self, t, end: int, a: int, b: int):
        """The piece [a, b) of a run's rows (every request's rows 0..end), as it is sent."""
        if self.reqs == 1:
            return t[a:b if self.sizes is None else min(b, self.sizes[0])]
        if self.sizes is None:
            return t.reshape(self.reqs, end, *t.shape[1:])[:, a:b].reshape(-1, *t.shape[1:])
        return t.index_select(0, self._index(("new", end, a), t.device, lambda: [
            i * end + j for i, s in enumerate(self.sizes) for j in range(a, min(b, s))]))

    def ordered(self, rows, n: int):
        """The pass's rows as they came, one request after another again, the rows not sent as zeros."""
        if self.reqs == 1 and self.sizes is None:
            return rows
        end = self.bounds[-1]
        return _padded(self.upto(rows, end).view(self.reqs, end, *rows.shape[1:]), n)

    def _place(self, i: int, j: int) -> int:
        """Where request i's row j lies as it came."""
        k = next(k for k, b in enumerate(self.bounds) if j < b)
        a, b = ([0] + self.bounds)[k], self.bounds[k]
        return self.starts[k] + sum(self.count(s, a, b) for s in self.sizes[:i]) + j - a

    def _index(self, key, device, make):
        """An index of this layout, made once for every pass laid out alike (requests' sizes and piece ends recur),
        pinned, so the copy doesn't hold the CPU until the GPU gets there."""
        if key not in self.cached:
            whole = (key, self.reqs, tuple(self.bounds), self.sizes, device)
            if whole in _INDEXES:
                _INDEXES.move_to_end(whole)
            else:
                t = torch.tensor(make(), dtype=torch.long)
                _INDEXES[whole] = t.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else t
                if len(_INDEXES) > 4096:    # ~4 MB of the GPU at most
                    _INDEXES.popitem(last=False)
            self.cached[key] = _INDEXES[whole]
        return self.cached[key]


_INDEXES, _ORDERS = collections.OrderedDict(), {}


def _order(reqs: int, bounds: tuple, device) -> tuple:
    """(upto's index of every row sent, the event of its making): request r's row t of piece [a, b) lies at
    reqs * a + r * (b - a) + t - a."""
    if (reqs, bounds, device) not in _ORDERS:
        parts, a = [], 0
        for b in bounds:
            parts.append(torch.arange(reqs * (b - a), device=device).view(reqs, b - a) + reqs * a)
            a = b
        made = torch.cuda.current_stream().record_event() if device.type == "cuda" else None
        _ORDERS[reqs, bounds, device] = torch.cat(parts, 1).reshape(-1), made
    return _ORDERS[reqs, bounds, device]


def _padded(t, n: int):
    """Every request's rows (requests, rows, ...) with zeros up to n rows, one request after another."""
    if t.shape[1] < n:
        t = torch.cat([t, t.new_zeros(t.shape[0], n - t.shape[1], *t.shape[2:])], 1)
    return t.reshape(-1, *t.shape[2:])


def _side(runner, fb, bounds: list) -> tuple:
    """(the attention backends, SGLang's set-up of each for the whole pass). The side stream, on which the other pieces
    are set up, waits for what that set-up reads and cuts the tree's links for every piece; last pass's set-ups go."""
    backends = list(getattr(runner.attn_backend, "attn_backend_list", None) or [runner.attn_backend])
    S.side = S.side or torch.cuda.Stream()
    S.side.wait_event(torch.cuda.current_stream().record_event())
    S.alive = []
    with torch.cuda.stream(S.side):
        S.cut = stream.cuts(fb, bounds) if bounds[0] < _tokens(fb) else None
    return backends, [b.forward_metadata for b in backends]


def _set_up(runner, backends: list, fb, end: int, k, links) -> tuple:
    """(piece k's forward batch, each attention backend's set-up for it), made on the side stream (links: the tree's
    cut at end; None: cut here). FlashInfer plans into wrappers of the piece's own, so no plan is overwritten first."""
    main = torch.cuda.current_stream()
    with torch.cuda.stream(S.side):
        sub = stream.subtree(runner, fb, end, links, mask=not S.linear_only)
        own = [] if S.linear_only else [b for b in backends if hasattr(b, "prefill_wrappers_verify")]
        kept = [b.prefill_wrappers_verify for b in own]
        for b in own:
            if (id(b), k) not in S.planners:
                S.planners[id(b), k] = [_planner(runner, b, w) for w in b.prefill_wrappers_verify]
            b.prefill_wrappers_verify = S.planners[id(b), k]
        S.piecing = True
        try:
            runner.attn_backend.init_forward_metadata(sub)
        finally:
            S.piecing = False
            for b, w in zip(own, kept):
                b.prefill_wrappers_verify = w
        metadata = [b.forward_metadata for b in backends]
        ready = S.side.record_event()
    main.wait_event(ready)
    S.alive.append((sub, metadata))
    return sub, metadata


def _planner(runner, backend, w):
    """A FlashInfer wrapper like w for a piece of its own, its plan buffer (FlashInfer's: 8 MiB, as much pinned) cut to
    _plan_bytes for SGLang's fa2 prefill; too small a buffer fails the plan, never its result."""
    from sglang.srt.runtime_context import get_spec
    p = type(w)(backend.workspace_buffer, "NHD", backend=backend.prefill_backend)
    heads = [(m.tp_q_head_num, m.tp_k_head_num) for m in runner.model.modules() if type(m).__name__ == "RadixAttention"]
    if backend.prefill_backend != "fa2" or not heads or not runner.max_running_requests:
        return p
    reqs, sms = runner.max_running_requests, torch.cuda.get_device_properties(runner.device).multi_processor_count
    size = _plan_bytes(reqs, reqs * get_spec().speculative_num_draft_tokens, heads, sms)
    if size < p._int_workspace_buffer.numel():
        p.reset_workspace_buffer(backend.workspace_buffer, torch.empty(size, dtype=torch.uint8, device=runner.device))
    return p


def _plan_bytes(reqs: int, rows: int, heads: list, sms: int) -> int:
    """Twice the most bytes of its int buffer an fa2 prefill plan of at most reqs requests and rows rows takes
    (FlashInfer's PrefillPlan: three int32 tile indices a CTA, CTAs at most the split cap of 2 a SM over the KV heads
    or the batch's tiles of 16 packed rows or more, and offsets over the requests and rows), in 64 KiB."""
    ctas = max(max(2 * sms // kv, -(-rows * (q // kv) // 16) + reqs) for q, kv in heads)
    return -(-2 * (13 * ctas + 4 * (reqs + rows) + 128) // (64 << 10)) * (64 << 10)


def _tokens(fb) -> int:
    """The tokens of a pass a request: its verify tree's, or a decode's."""
    if getattr(fb.spec_info, "draft_token_num", None):
        return fb.spec_info.draft_token_num
    return fb.input_ids.shape[0] // fb.batch_size


def _compiled(original, named: dict, fb, backends: list, whole: list, layers, rows: dict) -> None:
    """A rank's first streamed pass of each number of requests first runs every length a piece can end at on zeros,
    its links cut as pieces have them: linear attention's Triton kernels compile per length, stride and some counts
    (up to 30 s each), which met while serving would hold the ring up. Their state is put back."""
    reqs, n = fb.batch_size, _tokens(fb)
    if reqs in S.compiled:
        return
    S.compiled.add(reqs)
    S.compiles += 1
    runner, ends = S.scheduler.tp_worker.model_runner, _bounds(n)
    with torch.cuda.stream(S.side):
        cut = stream.cuts(fb, ends)
    for i, end in enumerate(ends):
        sub, metadata = (fb, whole) if end == n and whole is not None else \
            _set_up(runner, backends, fb, end, ("compile", end), cut[i] if end < n else None)
        for b, x in zip(backends, metadata):
            b.forward_metadata = x
        S.discard = S.warming = True        # no update for the replica from these; their compiles aren't late
        try:
            with family.restored_state(*layers, verify=True):
                _run(original, named, sub, {key: t.new_zeros(reqs * end, *t.shape[1:]) for key, t in rows.items()
                                            if torch.is_tensor(t)})
        finally:
            S.discard = S.warming = False
    for b, x in zip(backends, whole or []):
        b.forward_metadata = x


def _late_compiles() -> None:
    """Counts and logs the Triton kernels a streamed verify or its commit compiles past _compiled, of those it compiled
    (S.pieces["late"]: every rank waits for each while serving, up to 30 s on Qwen3.8)."""
    try:
        import triton.knobs as knobs
    except ImportError:
        return
    before = knobs.runtime.jit_cache_hook

    def spec(c: dict) -> dict:              # a specialization: its constants, and its arguments' attributes
        attrs = (c.get("configs") or [{}])[0]
        return {f"c{k}": str(v) for k, v in c["constants"].items()} | \
            ({f"a{k}": str(v) for k, v in attrs.items()} if isinstance(attrs, dict) else {})

    def hook(**kwargs):
        name = kwargs["fn"].name
        if S.warming:
            S.warmed.setdefault(name, []).append(spec(kwargs["compile"]))
        elif S.verifying and name in S.warmed:
            S.pieces["late"] += 1
            s = spec(kwargs["compile"])
            apart = lambda w: {k: (w.get(k), s.get(k)) for k in {*w, *s} if w.get(k) != s.get(k)}
            at = [f"{f.name}:{f.lineno}" for f in traceback.extract_stack() if f"{os.sep}p2p{os.sep}" in f.filename]
            logging.getLogger(__name__).warning(
                f"p2p: Triton kernel {name} compiled for a streamed verify past its warm-up, at "
                f"{' <- '.join(reversed(at[-8:]))}; apart from the nearest it compiled (warmed, now): "
                f"{str(min(map(apart, S.warmed[name]), key=len))[:1500]}")
        return before(**kwargs) if before else None
    knobs.runtime.jit_cache_hook = hook


def _whole_in_pieces_out(original, named: dict, fb) -> object:
    """A pass this rank runs whole (its input came whole, or it runs several steps): run once, then its output sent
    on in pieces."""
    group = S.scheduler.pp_group
    out = original(**named)
    dsts, start, n = targets(S.ranks, group.rank_in_group, True), 0, _tokens(fb)
    tensors = _one_tensor(out.tensors, group.rank_in_group)
    lay = _Lay(fb.batch_size, _bounds(S.pass_rows or n), S.pass_sizes)
    for end in lay.bounds:
        if lay.sent(start, end):
            _send_piece(group, {key: lay.new(t, n, start, end) for key, t in tensors.items()}, dsts)
        start = end
    S.streamed = tuple(dsts)
    return out


def _send_piece(group, rows: dict, dsts: list) -> None:
    """A piece's new rows to each rank in dsts, a message per tensor, once the current stream has made them; the
    head's on its own link."""
    tensors, head = [t.contiguous() for t in rows.values()], group.world_size - 1
    S.pieces["sent"] += len(dsts)
    for into, to in ((False, group.device_group), (True, S.into_head)):
        ds = [group.ranks[d] for d in dsts if (d == head) == into]
        if ds:
            pp.keep(pp.send(tensors, ds, to))


# The head's embedding: the ring's input.

class _Later:
    """The head's input, received in its forward once it has sent the embedding of that pass's tokens."""

    def __init__(self, scheduler):
        self.scheduler = scheduler


def _received():
    class Received(torch.nn.Module):
        """Rank 0's embedding: what the head embedded and sent for this pass (its first tokens, for a piece of it)."""

        def forward(self, input_ids):
            x, n = S.received, input_ids.shape[0]
            assert x is not None and x.shape[0] >= n, "rank 0 runs only on the head's embedding"
            if x.shape[0] == n:
                S.received = None
            return x[:n]
    return Received()


def _proxies(original, scheduler):
    """Rank 0 receives its input from the head like the other ranks, and its stub embedding hands it to the model."""
    group = scheduler.pp_group
    if group.is_last_rank:
        return _Later(scheduler)
    if not group.is_first_rank:
        return original(scheduler)
    d, scheduler.pp_proxy_recv_event = scheduler._pp_recv_typed_dict(expected_kind="proxy",
                                                                     all_gather_group=scheduler.attn_tp_group)
    S.received = d["hidden_states"]
    return None


def _forward(original, runner, forward_batch, *args, **kwargs):
    """A forward (a verify pass's with linear attention's scratch by position, _by_position); after the first of each
    kind, and each new kind of piece compiled, torch gives the GPU memory it caches back."""
    verify = forward_batch.forward_mode.is_target_verify() and not runner.is_draft_worker
    with _by_position() if verify else contextlib.nullcontext():
        out = _forward_on(original, runner, forward_batch, *args, **kwargs)
    kind = (forward_batch.forward_mode, S.compiles)
    if S.ranks is not None and not runner.is_draft_worker and kind not in S.trimmed:
        S.trimmed.add(kind)                 # its probes, compiles and their buffers are done with
        torch.cuda.empty_cache()
    return out


def _forward_on(original, runner, forward_batch, *args, **kwargs):
    """The head's forward: embed the pass's tokens and send them to the first step's ranks (unless they left as
    drafted, or its prompt went round outside the loop); then receive this rank's own input and run."""
    from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
    from p2p import prompts
    later = kwargs.get("pp_proxy_tensors")
    if not isinstance(later, _Later):
        return original(runner, forward_batch, *args, **kwargs)
    scheduler, rids = later.scheduler, _rids(later.scheduler)
    if S.overtake:
        prompts.first_passes(scheduler)     # let in as the head read its own round
        prompts.prefilled(scheduler, forward_batch)
    if forward_batch.forward_mode.is_target_verify() and _composed(scheduler) is not None:
        S.gone.add(rids)                    # its requests' rows left with other passes
    _stale(scheduler)
    if rids in S.gone:                      # this pass left when the head drafted it (_send_tree)
        S.gone.discard(rids)
    elif S.overtake and prompts.batch(scheduler):   # its prompt went round outside SGLang's loop
        S.pieces["oob_prefills"] += 1
        with scheduler.pp_comm_stream_ctx:
            pp.flush()
    else:
        x = runner.model.get_input_embeddings()(forward_batch.input_ids)
        made = scheduler.device_module.current_stream()
        with scheduler.pp_comm_stream_ctx:
            scheduler.device_module.current_stream().wait_stream(made)
            _send_rows(scheduler, x, _streams(scheduler) and forward_batch.forward_mode.is_target_verify(),
                       reqs=forward_batch.batch_size)
            pp.flush()                      # the other ranks' outputs and requests, while this pass is under way
    d, S.arrives = scheduler._pp_recv_typed_dict(expected_kind="proxy", all_gather_group=scheduler.attn_tp_group)
    kwargs["pp_proxy_tensors"] = PPProxyTensors(d)
    return original(runner, forward_batch, *args, **kwargs)


def _send_rows(scheduler, x, streamed: bool, n: int = 0, rids: tuple = (), reqs: int = 1, sizes: tuple = None) -> None:
    """The head's embedding of a pass's rows (x: the first of n a request, or all, of reqs requests one after another;
    sizes: each request's rows sent) to the first step's ranks; a streamed pass's in pieces, the first a message that
    names the pass and tells its rows, the rest raw behind it."""
    group = scheduler.pp_group
    dsts = targets(S.ranks, group.rank_in_group, streamed or _stepwise(scheduler))
    at, sent = 0, x.shape[0] // reqs
    lay = _Lay(reqs, _bounds(sent) if streamed else [sent], sizes)
    for b in lay.bounds:
        rows = {"hidden_states": x if b == sent and at == 0 and sizes is None else lay.new(x, sent, at, b)}
        if at == 0:                         # packed here, not by SGLang's send: this may run inside its draft
            told = sizes if sizes is not None else sent
            packed = pp.pack(group, {**rows, "__msg_type__": "proxy", "__rids__": rids or _rids(scheduler),
                                     **({"__rows__": (told, n or sent, reqs)} if streamed and sent > b else {})})
            pp.keep(pp.send_packed(group, packed, list(dsts)))
            pp.flush(near=True)             # behind the first rows: what the next steps' ranks wait for (pp.NEAR)
        elif lay.sent(at, b):
            _send_piece(group, rows, dsts)
        at = b


# The head: its verify, its drafts sent ahead as next passes, its tokens streamed as verified.

def _verified(original, worker, batch, *args, **kwargs):
    """SGLang's verify on the head: its result is what the next tree's first rows take along as the pass's output; its
    ring trip timed; its tokens and new lengths copied to the CPU at once (_shown, _Copied)."""
    out = original(worker, batch, *args, **kwargs)
    if S.scheduler is None or not S.scheduler.pp_group.is_last_rank:
        return out
    S.result = batch, out
    t = S.left.pop(tuple(r.rid for r in batch.reqs), None)
    if t is not None:
        S.trips.append(1000 * (time.perf_counter() - t))
    if getattr(out, "accept_lens", None) is not None and any(_showable(r) for r in batch.reqs):
        kept = []
        for t in (out.next_token_ids, out.accept_lens):
            kept.append(torch.empty(t.shape, dtype=t.dtype, pin_memory=True))
            kept[-1].copy_(t, non_blocking=True)
        at = [(r, len(r.output_ids)) for r in batch.reqs]
        S.shown.append((at, *kept, torch.cuda.current_stream().record_event()))
    lens = getattr(out, "new_seq_lens", None)
    if lens is not None and lens.is_cuda and lens.numel():    # copied now, before the draft extend is queued
        cpu = torch.empty(lens.shape, dtype=lens.dtype, pin_memory=True)
        cpu.copy_(lens, non_blocking=True)
        out.new_seq_lens = lens.as_subclass(_Copied)
        out.new_seq_lens.__dict__.update(cpu_copy=cpu, copied=torch.cuda.current_stream().record_event())
    return out


def _showable(r) -> bool:
    """Whether the head may stream a request's tokens ahead of SGLang's loop: streamed, and nothing asked of its tokens
    that SGLang's processing of a pass adds (logprobs, hidden states, a grammar's end)."""
    return r.stream and not r.return_logprob and not r.return_hidden_states and r.grammar is None \
        and r.beam_group is None and not r.return_sampling_mask and r.customized_info is None \
        and not (r.finished() or r.to_finish or r.is_retracted)


def _shown() -> None:
    """The head: verified passes' tokens, once on the CPU, streamed by SGLang's own streamer on a copy of each request,
    not a ring trip later as SGLang's loop processes the pass (which then sends nothing, _accept); of a pass that ends
    its request, the end goes with SGLang's."""
    while S.shown and S.shown[0][-1].query():
        reqs, tokens, lens, _ = S.shown.popleft()
        stride = tokens.numel() // len(reqs)
        for i, (r, at) in enumerate(reqs):
            if not _showable(r) or len(r.output_ids) != at:     # (processed meanwhile, or aborted)
                continue
            new, req = tokens[i * stride:i * stride + int(lens[i])].tolist(), _copy.copy(r)
            req.output_ids = r.output_ids[:]
            req.output_ids.extend(new)
            req.update_finish_state(len(new))
            if req.finished():
                kind = type(req.finished_reason).__name__
                done = len(req.output_ids) if req.finished_len is None else req.finished_len
                upto = done - (kind != "FINISH_LENGTH")
                if kind not in ("FINISH_MATCHED_TOKEN", "FINISH_LENGTH") or upto <= at:
                    continue
                req.output_ids, req.finished_reason, req.finished_len = req.output_ids[:upto], None, None
            S.scheduler.output_streamer.stream_output([req], False)
            for k in ("send_token_offset", "send_decode_id_offset", "surr_offset", "read_offset", "surr_and_decode_ids",
                      "cur_decode_ids_len"):
                setattr(r, k, getattr(req, k))
            S.pieces["shown"] += req.send_token_offset > at


def _accept(original, acc, *args, req, **kwargs):
    """SGLang's streamer takes a request's output: not one whose tokens all went out ahead (_shown), and not ended."""
    if req.stream and not req.finished() and 0 < len(req.output_ids) <= req.send_token_offset:
        return None
    return original(acc, *args, req=req, **kwargs)


class _Copied(torch.Tensor):
    """The head's new sequence lengths with their CPU copy taken already (_verified): their first .to("cpu") returns
    it, so the CPU waits for that copy only, not for the drafter's work queued behind it."""
    __torch_function__ = torch._C._disabled_torch_function_impl

    def to(self, *args, **kwargs):
        cpu, copied = self.__dict__.pop("cpu_copy", None), self.__dict__.pop("copied", None)
        if cpu is not None and args == ("cpu",) and not kwargs:
            if copied is not None:
                copied.synchronize()
            return cpu
        return super().to(*args, **kwargs)


def _generated(original, worker, batch, *args, **kwargs):
    """SGLang's forward of a pass on the head (verify, then the next tree's draft): held trees are drafted before any
    other kind of pass (_held: one too big to hold); its new lengths carry the CPU copy taken before the draft."""
    if S.held and (batch.forward_mode.is_extend() or batch.is_extend_in_batch
                   or batch.batch_size() > max(1, DRAFT_BATCH // 2)):
        _drafted(S.scheduler)
    out = original(worker, batch, *args, **kwargs)
    lens = getattr(out, "new_seq_lens", None)
    if lens is not None and lens is batch.seq_lens and batch.seq_lens_cpu is not None and S.scheduler is not None \
            and S.scheduler.pp_group.is_last_rank:
        out.new_seq_lens = lens.as_subclass(_Copied)
        out.new_seq_lens.cpu_copy = batch.seq_lens_cpu.clone()
    return out


def _prepared(original, scheduler, result, batch):
    """SGLang's output of a pass, marked on the head if it has left already (_send_tree), or will with its tree (held),
    so that _send skips it."""
    out = original(scheduler, result, batch)
    if S.early_out:
        S.early_out, out["__sent__"] = False, True
    held = next((h for h in S.held if h["result"] is result), None)
    if held is not None:
        out["__held__"] = held
    return out


def _sends_tree(topk: int, size: int) -> bool:
    """Whether the head sends the trees (or chains) it has just drafted (_send_tree): a streamed pass's, after its
    verify. Sent from the draft, a pass lets the head turn to another; from its next forward, one at a time is out."""
    scheduler = S.scheduler
    return scheduler is not None and scheduler.pp_group.is_last_rank and S.result is not None and topk >= 1 \
        and _streams(scheduler) and size == scheduler.cur_batch_for_debug.batch_size()


def _live(scheduler) -> set:
    """The requests running in any of the pipeline loop's slots."""
    batches = (b for b in (*scheduler.running_mbs, *scheduler.mbs) if b is not None)
    return {r.rid for b in batches for r in b.reqs if not r.finished()}


def _rows_now(n: int) -> int:
    """The rows the head's next pass verifies of a tree of n, on average: all of them, or P2P_PP_ROWS."""
    if not S.rows:
        return n
    sizes = _lengths(n)
    return max([b for b in sizes if b <= S.rows] or sizes[:1])


def _lengths(n: int) -> list:
    """The rows a pass of a tree of n may run a request: pieces' ends, so every length has compiled, more than the first
    piece, and at least a sixteenth of the tree (what 128 requests at once on 150 Mbit/s links fit)."""
    return [b for b in _bounds(n)[1:] if b >= n // 16]


def _rows_of(rows, n: int) -> tuple:
    """(the rows a pass runs a request, each request's rows sent or None) of a pass's rows as the head sends them: a
    count, or each request's, run up to the least length that holds them all."""
    if not isinstance(rows, (tuple, list)):
        return rows, None
    return min([b for b in _lengths(n) if b >= max(rows)] or [n]), tuple(rows)


def _pinned(values: list, device):
    """A small tensor on the device, copied from pinned memory: a pageable copy would hold the CPU till the GPU gets
    there."""
    return torch.tensor(values).pin_memory().to(device, non_blocking=True)


def _laid_out(score_list, token_list, parents, index) -> tuple:
    """Trees laid out by value, each request to send the rows worth the threshold that would have sent the last 64
    trees the rows wanted on average (S.laid: per request its rows, and its rows' keys, q and parents to learn from;
    the CPU waits for the draft to read them). (index, the draft tokens)"""
    n, m = index.shape[0], index.shape[1]
    target = _rows_now(m + 1)
    if S.table is None:
        S.table, S.cal = torch.full((stream.KEYS,), -1.0, device=index.device), [[0] * stream.KEYS for _ in range(3)]
    if S.fresh is not None:                 # learned since: copied in stream order, behind the last pass's reads
        S.table.copy_(torch.tensor(S.fresh).pin_memory(), non_blocking=True)
        S.fresh = None
    index, values, keys, qs, ups = stream.valued(score_list, parents, index, S.table)
    S.recent = [v for v in S.recent if v.shape[1] == m] + [values]
    while sum(v.shape[0] for v in S.recent[1:]) >= 64:
        S.recent.pop(0)
    seen = torch.cat(S.recent)
    take = min(seen.numel(), seen.shape[0] * (target - 1))
    threshold = torch.topk(seen.flatten(), take).values[-1] if take else seen.new_tensor(2.0)
    sizes = 1 + (values >= threshold).sum(1)
    got = torch.cat([sizes.view(-1, 1).float(), keys.float(), qs, ups.float()], 1).cpu()     # the CPU waits here
    S.laid = [(int(g[0]), g[1:1 + m].long().tolist(), g[1 + m:1 + 2 * m].tolist(), g[1 + 2 * m:].long().tolist())
              for g in got], target
    return index, torch.gather(torch.cat(token_list, dim=1)[:n], 1, index)


def _learn(trees: list, choices: list) -> None:
    """What a verified pass tells of its trees' rows laid out by value (p2p.stream.learn), learned on the head."""
    laid, _ = S.drafted.pop(_rids(S.scheduler), (None, None))
    if laid is None or S.pass_sizes != tuple(r[0] for r in laid):     # (an older tree's: this pass went whole)
        return
    for (_, keys, qs, ups), tree, choice in zip(laid, trees, choices):
        stream.learn(S.cal, keys, qs, ups, tree[0], choice, stream.branch(*tree, choice))
    S.learned += 1
    if S.learned % 16 == 0:
        S.fresh = stream.table(S.cal)


def _rows_for(n: int, rids: tuple, at: slice = slice(None)):
    """The rows a pass of rids sends a request of its trees of n: P2P_PP_ROWS's count, or by value each request's own
    (S.laid; at: theirs of the batch laid out), kept to learn from once verified."""
    if not S.rows or S.laid is None:
        return _rows_now(n)
    laid, target = S.laid
    S.drafted[rids] = laid[at], target
    return tuple(r[0] for r in laid[at])


def _send_tree(batch, result, rids: tuple, drafts, parents, index, rows: int, keep: list = None) -> tuple:
    """The trees just drafted for a pass's requests: their next pass, sent before this launch ends so the head can turn
    to another (_send_next), with this pass's output, which SGLang's own send then skips (_prepared); keep: a held
    request's place among the head's own outputs."""
    chain = torch.cat([result.next_draft_input.bonus_tokens.view(-1, 1).to(drafts.dtype), drafts], dim=1).flatten()
    result.next_verify_chain, result.next_verify_parent_list = chain, parents
    result.next_verify_top_scores_index = index
    return (lambda: S.scheduler._pp_prepare_tensor_dict(result, batch)), chain, rids, rows, keep


def _send_next(nexts: list) -> None:
    """Next passes, each (output, chain, rids, rows, keep): their outputs to every rank as one message (_bundle), then
    each pass's rows (the first `rows` of each tree, or each request's own)."""
    from p2p import prompts
    scheduler, xs = S.scheduler, []
    for _, chain, rids, rows, _ in nexts:
        S.coming[rids] = rows               # the head's own receive of that pass, and its verify (_after_input)
        S.left[rids] = time.perf_counter()
        _sent(rids, rows)
        upto, sizes = _rows_of(rows, chain.shape[0] // len(rids))
        S.pieces["trees"] += len(rids)
        S.pieces["tree_rows"] += sum(sizes) if sizes else upto * len(rids)
        xs.append(scheduler.tp_worker.model_runner.model.get_input_embeddings()(stream.firsts(chain, len(rids), upto)))
    made = scheduler.device_module.current_stream()
    with scheduler.pp_comm_stream_ctx:
        scheduler.device_module.current_stream().wait_stream(made)
        outputs = []
        for output, _, rids, rows, keep in nexts:
            output = {**(output() if callable(output) else output), "__msg_type__": "output"}
            # Read here, on the comm stream (_slim), but made on another: SGLang lets go of some of them once the draft
            # returns, and their memory went to the next batch's slots before the comm stream got there (11-24 hangs).
            _used_on(output, torch.cuda.current_stream())
            outputs.append({**_slim(output), "__next__": (rids, rows)})
            if keep is not None:            # as _send keeps an output (read here, perhaps after the caller let go)
                keep[:] = {k: v.clone() if hasattr(v, "clone") else v for k, v in output.items()}, \
                    scheduler._pp_record_comm_event()
        _to_all(scheduler, _bundle(outputs))
        pp.ahead(scheduler.pp_loop_size)
        S.early_out = any(keep is None for *_, keep in nexts)
        for x, (_, chain, rids, rows, _) in zip(xs, nexts):
            n = chain.shape[0] // len(rids)
            _send_rows(scheduler, x, True, n, rids, len(rids), _rows_of(rows, n)[1])
            S.gone.add(rids)
        if S.overtake:
            prompts.first_passes(scheduler)     # of requests let in as the rounds were read (pp.ahead)
        pp.flush()                          # the other ranks' outputs and requests, now that the passes are under way


def _organized(original, score_list, token_list, parents_list, num_draft_token):
    """SGLang's choice of a tree from every candidate drafted: on the head a streamed pass's tree leaves here, laid out
    by value with P2P_PP_ROWS; held requests' once drafted (_drafted). In the head's draft graphs: their candidates,
    kept for each replay by batch size."""
    out = original(score_list, token_list, parents_list, num_draft_token)
    if torch.cuda.is_current_stream_capturing():
        S.captured[score_list[0].shape[0]] = score_list, token_list
    elif S.batched or _sends_tree(score_list[0].shape[-1], out[2].shape[0]):
        parents, index, drafts = out
        if S.rows:
            index, drafts = _laid_out(score_list, token_list, parents, index)
            out = parents, index, drafts
        if not S.batched:
            rids = _rids(S.scheduler)
            _send_next([_send_tree(*S.result, rids, drafts, parents, index, _rows_for(num_draft_token, rids))])
    if not S.batched:                       # held requests' drafts may run within another's launch (_held)
        S.result = None
    return out


def _held(original, worker, batch, *args, **kwargs):
    """The head's draft of a pass's next trees, held while another pass's input is in already, so a busy head drafts
    several in one batch for about what one costs (16 ms for one, 21 for 16 on Qwen3.8), up to DRAFT_BATCH requests
    or as many passes as it needs (_hold_limit)."""
    S.drafter = worker
    size = batch.batch_size()
    top = max(1, DRAFT_BATCH // size)       # passes a batch of drafts takes
    most = top if S.batched or not kwargs.get("with_topology") else _hold_limit(top, size)
    if S.batched or most < 2 or not kwargs.get("with_topology") or worker.topk < 2 \
            or not _sends_tree(worker.topk, size) or len(_live(S.scheduler)) <= size:
        if S.held and not S.batched:
            _drafted(S.scheduler)
        with _clocked("drafts"):
            return original(worker, batch, *args, **kwargs)
    (_, result), S.result = S.result, None
    S.held.append({"batch": _copy.copy(batch), "result": result, "rids": _rids(S.scheduler), "out": [None, None]})
    if len(S.held) < most and sum(len(h["rids"]) for h in S.held) + size <= DRAFT_BATCH:
        # room for another pass: placeholders, _drafted sets what SGLang takes from them
        empty = torch.empty(0, dtype=torch.long)
        return SimpleNamespace(draft_token=None), empty, empty
    return _drafted(S.scheduler, now=S.held[-1])


def _hold_limit(top: int, size: int) -> int:
    """The most passes whose drafts the head holds for one batch: as many as it needs, chosen every round of at least
    16 passes (_hold_size), back to all after a mostly idle round; HOLD_ALL (tests): DRAFT_BATCH's worth."""
    if HOLD_ALL:
        return top
    now = time.perf_counter()
    h = S.hold = S.hold or {"k": top, "t0": now, "last": now, "gap": 0.0, "passes": 0, "waits": [], "drafts": [],
                            "idle": 0.0, "costs": collections.deque(maxlen=8)}
    h["passes"], h["gap"], h["last"] = h["passes"] + 1, max(h["gap"], now - h["last"]), now
    live = len(_live(S.scheduler))
    if h["passes"] >= max(16, -(-live // size)):
        took = lambda pairs: [a.elapsed_time(b) for a, b in pairs if b.query()]
        wall, drafts, wait = (now - h["t0"]) * 1e3, took(h["drafts"]), sum(took(h["waits"])) + h["idle"]
        k = top if h["gap"] * 1e3 > wall / 2 else _hold_size(h["passes"], wall, wait, drafts, top, h["k"])
        if k and drafts and wall > wait:    # a pass's verify and draft (p2p.prompts.keeps_up)
            h["costs"].append((wall - wait - sum(drafts)) / h["passes"] + sum(drafts) / len(drafts))
        if k and k != h["k"]:
            logging.getLogger(__name__).info(f"p2p hold: {live} requests, {h['passes']} passes in {wall:.0f} ms, "
                                             f"{100 * wait / wall:.0f}% waiting for input, {len(drafts)} drafts of "
                                             f"{sum(drafts) / max(len(drafts), 1):.1f} ms: up to {k} drafts at once")
        h.update(k=k or h["k"], t0=now, gap=0.0, passes=0, waits=[], drafts=[], idle=0.0)
    return min(h["k"], top)


def _hold_size(passes: int, wall: float, wait: float, drafts: list, most: int, now: int) -> int:
    """The fewest drafts at once (1, 2, 4, ... most) with which a round's passes fit 95% of it, each its own work v
    and a draft's share d / k; all if none do, or if behind (more than now, under 2% waiting); 0 without drafts
    timed. Holding more only delays the held requests' trees."""
    if not drafts or wall <= wait:
        return 0
    d = sum(drafts) / len(drafts)
    v = max(0.0, (wall - wait - sum(drafts)) / passes)
    sizes = sorted({2 ** i for i in range(most.bit_length()) if 2 ** i <= most} | {most})
    k = next((k for k in sizes if (v + d / k) * passes <= 0.95 * wall), most)
    return most if k > now and wait < 0.02 * wall else k


@contextlib.contextmanager
def _clocked(kind: str):
    """The head's GPU time in this block, on the current stream, for its round's record (_hold_limit)."""
    h = S.hold
    if h is None:
        yield
        return
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    try:
        yield
    finally:
        end.record()
        h[kind].append((start, end))


def _drafted(scheduler, now: dict = None):
    """The held requests' trees, drafted in one batch and sent (_send_next). now: the request whose launch is drafting
    them, whose output SGLang sends after this: (its tree as SGLang's draft returns it)."""
    from sglang.srt.speculative import eagle_worker_v2 as v2
    held, S.held, worker = S.held, [], S.drafter
    batch = held[0]["batch"] if len(held) == 1 else _merged([h["batch"] for h in held])
    if len(held) > 1:
        S.pieces["held"] += batch.batch_size()
        S.pieces["batches"] += 1
    was, S.batched = S.batched, True
    try:
        with scheduler.forward_stream_ctx, v2.draft_tp_context(worker.parallel_layout), \
                v2.speculative_moe_backend_context(), v2.speculative_moe_a2a_backend_context():
            tree, parents, index = worker.draft(batch, with_topology=True)
            drafts, nexts, at = tree.draft_token.view(batch.batch_size(), -1)[:, 1:], [], 0
            for h in held:                  # each pass's requests, in turn
                part, at = slice(at, at + len(h["rids"])), at + len(h["rids"])
                one = drafts[part], parents[part].clone(), index[part].clone()
                nexts.append(_send_tree(h["batch"], h["result"], h["rids"], *one,
                                        _rows_for(drafts.shape[1] + 1, h["rids"], part),
                                        keep=None if h is now else h["out"]))
            _send_next(nexts)
    finally:
        S.batched = was
    if now is not None:
        return SimpleNamespace(draft_token=now["result"].next_verify_chain), *one[1:]


def _merged(batches: list):
    """Requests' batches as of their tail drafts, as one batch to draft them in (what SGLang's merge_batch makes of
    what a draft reads), leaving theirs as they were."""
    b, cat = _copy.copy(batches[0]), lambda name: torch.cat([getattr(x, name) for x in batches])
    b.reqs = [r for x in batches for r in x.reqs]
    b.req_pool_indices, b.seq_lens, b.seq_lens_cpu = cat("req_pool_indices"), cat("seq_lens"), cat("seq_lens_cpu")
    b.seq_lens_sum = int(b.seq_lens_cpu.sum())
    for name in ("req_pool_indices_cpu", "orig_seq_lens"):
        if getattr(b, name, None) is not None:
            setattr(b, name, cat(name))
    if b.multimodal_inputs is not None:
        b.multimodal_inputs = [m for x in batches for m in x.multimodal_inputs]
    b.out_cache_loc, b.input_ids, b.return_logprob = None, None, False
    for name in [k for k in vars(b) if k.startswith("mamba_")]:
        setattr(b, name, None)
    b.spec_info = _copy.copy(batches[0].spec_info)
    for x in batches[1:]:
        b.spec_info.merge_batch(x.spec_info)
    return b


def _draft_graphs(original, worker):
    """SGLang's CUDA graphs of the head's draft, for up to DRAFT_BATCH requests, captured while every other model stays
    eager (our hooks need it), with the logits buffer its graphs share. At most the requests SGLang runs: else it
    captures up to its request rows, which prompts' slots add to (p2p.prompts._more_rows), past its eager buffers."""
    from sglang.srt.model_executor.graph_shared_output import GraphSharedOutput
    from sglang.srt.runtime_context import get_exec, get_parallel
    if get_parallel().pp_rank != get_parallel().pp_size - 1:
        return original(worker)
    config = get_exec().graph.cuda_graph_config.decode
    kept = config.backend, config.bs, config.max_bs
    most = min(DRAFT_BATCH, worker.draft_runner.max_running_requests)
    sizes = sorted({min(2 ** k, most) for k in range(most.bit_length() + 1)})
    config.backend, config.bs, config.max_bs = "full", sizes, sizes[-1]
    try:
        if worker.draft_runner.graph_shared_output is None:
            worker.draft_runner.graph_shared_output = GraphSharedOutput.create_for_model_runner(worker.draft_runner)
        return original(worker)
    finally:
        config.backend, config.bs, config.max_bs = kept


def _chain_drafted(original, worker, forward_batch):
    """The head's chain (topk 1) drafted eagerly: SGLang assembles it without organize_draft_results, so it leaves
    here (_leaves), as a tree leaves _organized."""
    out = original(worker, forward_batch)
    if worker.topk != 1 or torch.cuda.is_current_stream_capturing() or forward_batch.forward_mode.is_idle():
        return out
    return _leaves(out, worker.topk, copy=False)


def _graph_drafted(original, runner, forward_batch):
    """The head's draft replayed from its CUDA graph: the tree leaves now (_leaves)."""
    return _leaves(original(runner, forward_batch), runner.eagle_worker.topk, copy=True)


def _leaves(out, topk: int, copy: bool):
    """A draft's (parents, index, drafts, ...): its tree leaves now (_send_tree), or once its batch is drafted
    (_drafted); with P2P_PP_ROWS laid out by value. A graph's outputs are its own buffers: copies go on."""
    parents, index, drafts, *rest = out
    if not (S.batched or _sends_tree(topk, drafts.shape[0])):
        return out
    if S.rows and topk > 1:
        index, drafts = _laid_out(*S.captured[min(k for k in S.captured if k >= drafts.shape[0])], parents, index)
    if copy:
        parents, index, drafts = parents.clone(), index.clone(), drafts.clone()
    if not S.batched:
        rids = _rids(S.scheduler)
        _send_next([_send_tree(*S.result, rids, drafts, parents, index, _rows_for(drafts.shape[1] + 1, rids))])
        S.result = None
    return (parents, index, drafts, *rest)


# The copied layer's K/V or linear-attention state for its replica: a prefill's sent from its rank (_feed); a pass's
# made on the replica's rank from the same input, by the copy with the state's rows of the copied layer (_made).

def _made(me, h, named: dict) -> None:
    """The replica's rank, on a pass: the copied layer's update for it (its K/V writes, or its linear call's inputs) as
    that layer makes it: the twin runs up to its first write, kept for _drain to apply instead (replica.first_write)."""
    from p2p import replica
    if not S.staged:
        raise NotImplementedError(f"layer {S.copied}: no column-parallel projection beside its attention module, so "
                                  "the replica's rank can't make its K/V or linear-attention state")
    fb = named["forward_batch"]
    if replica.probed(S.found, me, lambda: replica._run(me, h, named), fb):
        S.twin = None
    if S.twin is None:
        S.twin, S.twin_bytes = replica.twin(me, S.staged, S.found[0])
    S.made = {"__msg_type__": "update", **replica.first_write(lambda: replica._run(S.twin, h, named), S.twin, fb)}
    S.updates["made"] += 1


def _feed(scheduler) -> None:
    """The copied layer's rank, after a prefill: its K/V or state to the replica's rank, on a stream of its own, not
    among the works the scheduler waits on: a large update completes only once the replica's rank drains it, and
    that rank may be waiting on this one (a deadlock on Qwen3.8)."""
    if S.feeds is None or _passes(scheduler.cur_batch_for_debug):     # a pass's the replica's rank makes (_made)
        return
    made = torch.cuda.current_stream()
    made.wait_stream(scheduler.forward_stream)      # a prefill's state is read from the pool here, after it
    taken, S.taken = S.taken, {}
    if "slots" in taken:
        slots, cache = taken["slots"], scheduler.tp_worker.model_runner.req_to_token_pool.mamba2_layer_cache(S.copied)
        update = {"kind": "state", "slots": slots, "temporal": cache.temporal[slots],
                  **{f"conv{i}": c[slots] for i, c in enumerate(cache.conv)}}
    else:
        assert taken.get("kv"), f"layer {S.copied} wrote no K/V through its pool's set_kv_buffer (a fused writer?)"
        update = {"kind": "kv", "calls": len(taken["kv"]),
                  **{f"{j}:{k}": v for j, call in enumerate(taken["kv"]) for k, v in call.items()}}
    S.post = S.post or torch.cuda.Stream()
    S.post.wait_stream(made)
    with torch.cuda.stream(S.post):
        pp.keep(scheduler.pp_group.send_tensor_dict({"__msg_type__": "update", **update}, dst=S.feeds,
                                                    all_gather_group=scheduler.attn_tp_group, async_send=True))
    S.updates["sent"] += 1


def _kv_written(original, layer, loc, cache_k, cache_v, *args, **kwargs):
    """The copied layer's rank: its pool's set_kv_buffer, keeping what that layer writes in a prefill (_feed)."""
    from p2p import prompts
    if S.planned and not S.discard and layer.layer_id == S.copied and S.feeds is not None \
            and not prompts.P.forward and not _passes(S.scheduler.cur_batch_for_debug):
        from p2p import replica
        S.taken.setdefault("kv", []).append(replica.kv_call(layer, loc, cache_k, cache_v, args, kwargs, clone=True))
    return original(layer, loc, cache_k, cache_v, *args, **kwargs)


def _drain(scheduler, rids=None) -> None:
    """Apply the copied layer's updates so far, in order, up to the last of a pass of rids (None: all): a pass's made
    here (_made), a prefill's received from the copied layer's rank on a stream of its own."""
    if not (S.planned and S.fed is not None and S.pending):
        return
    n = len(S.pending) if rids is None else max((i + 1 for i, (r, *_) in enumerate(S.pending) if r == rids), default=0)
    current = scheduler.device_module.current_stream()
    for _ in range(n):
        of, ended, d, *ahead = S.pending.popleft()
        if d is None or ahead:              # from the copied layer's rank
            if d is None:
                S.feed = S.feed or torch.cuda.Stream()
                with torch.cuda.stream(S.feed):
                    d = _take(scheduler.pp_group, S.fed, "update")
            current.wait_stream(S.feed)
            current.wait_stream(scheduler.pp_comm_stream)   # or it came while a prefill's input was read (_take)
        current.wait_event(ended)           # that pass is done with the replica's K/V and state here
        for t in d.values():
            for t in t if isinstance(t, (tuple, list)) else (t,):
                if torch.is_tensor(t) and t.is_cuda:
                    t.record_stream(current)
        _apply(scheduler, d, of)
    if n:
        scheduler.forward_stream.wait_stream(current)   # and the next pass sees them


def _apply(scheduler, d: dict, rids: tuple) -> None:
    runner = scheduler.tp_worker.model_runner
    if d["kind"] == "kv":
        from sglang.srt.mem_cache.memory_pool import KVWriteLoc
        for j in range(d["calls"]):
            c = {k.split(":", 1)[1]: v for k, v in d.items() if k.startswith(f"{j}:")}
            loc = KVWriteLoc(c["loc"], c["swa_loc"], c["full_loc"], physical=c["physical"]) if c["wrapped"] \
                else c["loc"]
            layer = next(m for m in S.layer.modules() if getattr(m, "layer_id", None) == c["layer"] and
                         hasattr(m, "tp_k_head_num"))      # the copy's RadixAttention: the same layer, pruned
            runner.token_to_kv_pool.set_kv_buffer(layer, loc, c["k"], c["v"], *(c[f"arg{i}"] for i in range(c["args"])),
                                                  **{k: c[f"kw:{k}"] for k in c["keys"]})
    elif d["kind"] == "state":
        cache = runner.req_to_token_pool.mamba2_layer_cache(S.copied)
        for i, c in enumerate(cache.conv):
            c[d["slots"]] = d[f"conv{i}"]
        cache.temporal[d["slots"]] = d["temporal"]
    else:                   # the replica's own call of that pass, on the copied layer's inputs (_made)
        call = S.calls.get(rids, {}).get(S.copied)
        if call is None:                    # a pass whose requests went on without its commit (_commit)
            return
        call = call[:4] + (tuple(d[f"arg{i}"] for i in range(d["args"])), {k: d[f"kw:{k}"] for k in d["keys"]})
        if call[1].forward_mode.is_target_verify():     # run at its commit, into the scratch (_commit)
            S.calls[rids][S.copied], S.wrote[_wrote(S.copied)] = call, None
        else:
            del S.calls[rids]
            _replayed(call)


# A verify pass leaves linear attention's state alone and keeps it per step in SGLang's scratch until its commit picks
# the accepted step's. Pipelined, SGLang keeps that scratch a row per running request (201 MB a request and linear layer
# on Qwen3.8 at 64 rows). Here it holds one launch's requests, by position, and a pass's calls run again into it at
# its commit (their inputs kept till then: 2 MB a request and layer); on ranks but the head one request's rows serve all
# linear layers, verified a request at a time and committed after its call runs again.

def _linear(original, attn, forward_batch, *args, **kwargs):
    """A linear-attention call. The copied layer's in a prefill: its rank keeps its state's slots (_feed). A pass's is
    kept to run again (_replayed): a verify pass's on scratch rows by position, and on the replica's rank the copied
    layer's, given its inputs by the pass's update (_made, _apply)."""
    from p2p import prompts
    passes, verify = _passes(forward_batch), forward_batch.forward_mode.is_target_verify()
    if S.replaying or S.scheduler is None:
        return original(attn, forward_batch, *args, **kwargs)
    copied = S.planned and not S.discard and attn.layer_id == S.copied and S.copied is not None
    from sglang.srt.model_executor.forward_context import get_forward_context
    ctx = get_forward_context()
    backend = getattr(ctx.attn_backend, "linear_attn_backend", ctx.attn_backend)
    if copied and S.feeds is not None and not passes and not prompts.P.forward:     # (in pieces: once a piece)
        slots = backend.forward_metadata.mamba_cache_indices
        S.taken["slots"] = torch.cat([S.taken["slots"], slots]).unique() if "slots" in S.taken else slots.clone()
    updated = copied and S.fed is not None and passes
    if not (verify and S.scratch or updated):
        return original(attn, forward_batch, *args, **kwargs)
    fb = _copy.copy(forward_batch)          # run again after other requests' passes, which reuse this tensor
    fb.req_pool_indices = forward_batch.req_pool_indices.clone()
    if getattr(fb, "residual_stream", None) is not None:
        fb.residual_stream = None           # the layer's hidden states (set_written), which the call doesn't read
    rids = _rids(S.scheduler)
    S.calls.setdefault(rids, {})[attn.layer_id] = (attn, fb, _cloned(backend.forward_metadata), ctx,
                                                   *((None, None) if updated else (args, kwargs)))  # update's: _apply
    if not verify:
        return original(attn, forward_batch, *args, **kwargs)
    assert S.scratch, "a verify pass under pipelining needs SGLANG_ENABLE_PP_SPEC"
    assert S.one or forward_batch.batch_size <= S.scratch_rows, \
        f"a verify pass of {forward_batch.batch_size} requests, with linear attention's scratch for {S.scratch_rows}"
    S.wrote[_wrote(attn.layer_id)] = (attn.layer_id, _written(rids, forward_batch.batch_size - 1))
    with family.restored_state(attn, verify=True):         # by position where so (_forward)
        if S.one and forward_batch.batch_size > 1:
            return _each_request((attn, forward_batch, backend.forward_metadata, ctx, args, kwargs), backend,
                                 lambda c: original(c[0], c[1], *c[4], **c[5]))
        return original(attn, forward_batch, *args, **kwargs)


def _written(rids: tuple, i: int = 0):
    """What S.wrote keeps of the scratch rows a pass of rids wrote: the pass, or with S.one its request i."""
    return (rids, i) if S.one else rids


def _wrote(layer: int) -> int:
    """S.wrote's key for a linear layer's scratch: one for all where they share it (S.shared)."""
    return -1 if S.shared else layer


def _each_request(call: tuple, backend, run) -> torch.Tensor:
    """A verify call of several requests run a request at a time (S.one), each on scratch row 0: the call's output,
    theirs one after another."""
    kept, outs, rows = backend.forward_metadata, [], _tokens_in(call) // call[1].batch_size
    try:
        for part in _requests(call):
            backend.forward_metadata = part[2]
            outs.append(run(part))
    finally:
        backend.forward_metadata = kept

    def joined(parts):
        dim = 0 if parts[0].shape[0] == rows else 1         # (rows, ...) or (1, rows, ...)
        assert parts[0].shape[dim] == rows, (parts[0].shape, rows)
        return torch.cat(parts, dim)
    return tuple(map(joined, zip(*outs))) if isinstance(outs[0], tuple) else joined(outs)


def _tokens_in(call: tuple) -> int:
    """The tokens of a linear-attention call: its first tensor input's rows (mixed_qkv, by place or by name)."""
    return next(t for t in (*call[4], *call[5].values()) if torch.is_tensor(t)).shape[0]


def _apart(t: torch.Tensor, n: int) -> list:
    """t's parts for n requests, its rows in n equal runs, each 16-byte aligned as Triton specializes a pointer (one
    that isn't compiles a kernel of its own while serving): views where they are, else rows of a padded copy."""
    k, flat = t.shape[0] // n, t.reshape(n, -1)
    width = flat.shape[1] * t.element_size()
    if n == 1 or width % 16 == 0 and t.data_ptr() % 16 == 0:
        return list(t.split(k))
    pad = flat.new_empty(n, -(-width // 16) * 16 // t.element_size())
    pad[:, :flat.shape[1]] = flat
    return [pad[i, :flat.shape[1]].view(k, *t.shape[1:]) for i in range(n)]


def _requests(call: tuple) -> list:
    """Each request's part of a verify call of several (S.one): its forward batch, linear attention's set-up and
    inputs, cut where a tensor has a row, or a run of rows, a request."""
    attn, fb, metadata, ctx, args, kwargs = call
    n = fb.batch_size
    rows = _tokens_in(call) // n

    def parts(t, what: str = ""):
        if torch.is_tensor(t) and t.dim() and t.shape[0] in (n, n * rows):
            return _apart(t, n)
        assert not what, f"linear attention's {what} {tuple(t.shape)}: not split by request ({n} of {rows} rows)"
        return [t] * n
    fbs, sets = [_copy.copy(fb) for _ in range(n)], [_copy.copy(metadata) for _ in range(n)]
    for sub in fbs:
        sub.batch_size = 1
    for k in ("req_pool_indices", "seq_lens", "seq_lens_cpu", "input_ids", "positions", "out_cache_loc"):
        for sub, x in zip(fbs, parts(getattr(fb, k, None))):
            setattr(sub, k, x)
    for k, v in vars(metadata).items():
        if torch.is_tensor(v) and v.dim() and v.numel():
            for sub, x in zip(sets, [v[:2] - v[0]] * n if k == "query_start_loc" else parts(v, f"set-up {k}")):
                setattr(sub, k, x)
    ins, named = [parts(a) for a in args], {k: parts(v) for k, v in kwargs.items()}
    return [(attn, fbs[i], sets[i], ctx, tuple(a[i] for a in ins), {k: v[i] for k, v in named.items()})
            for i in range(n)]


def _replayed(call: tuple) -> None:
    """A pass's linear-attention call run again, on its own set-up: on a verify pass its scratch rows (and conv state)
    as that call left them, or as the copied layer's would with that layer's inputs; on a decode, the copied layer's."""
    from sglang.srt.model_executor.forward_context import forward_context
    attn, fb, metadata, ctx, args, kwargs = call
    backend = getattr(ctx.attn_backend, "linear_attn_backend", ctx.attn_backend)
    kept, S.replaying = backend.forward_metadata, True
    try:
        with forward_context(ctx), _by_position() if fb.forward_mode.is_target_verify() else contextlib.nullcontext():
            backend.forward_metadata = metadata
            attn(fb, *args, **kwargs)
    finally:
        backend.forward_metadata, S.replaying = kept, False


def _by_position():
    """_positional where linear attention's verify scratch holds one launch (S.scratch); else nothing."""
    return _positional() if S.scratch else contextlib.nullcontext()


@contextlib.contextmanager
def _positional():
    """SGLang's verify scratch for linear attention, and its commit, by position in the batch, as without pipelining."""
    name, kept = "SGLANG_ENABLE_PP_SPEC", os.environ.get("SGLANG_ENABLE_PP_SPEC")
    os.environ[name] = "false"
    try:
        yield
    finally:
        if kept is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = kept


def _scratch_rows(running: int) -> int:
    """The most requests linear attention's verify scratch holds here of this many running: one, its verify run a
    request at a time (S.one); on the head, which commits at once, a microbatch's (SGLang's own if unset)."""
    from sglang.srt.runtime_context import get_parallel
    p = get_parallel()
    if S.one and p.pp_rank != p.pp_size - 1:
        return 1
    return max(1, min(running, p.pp_max_micro_batch_size or max(running // p.pp_size, 1)))


def _scratch_pool(original, pool, *args, **kwargs):
    """SGLang's linear-attention state pool, with verify scratch for one launch's requests (_scratch_rows)."""
    from sglang.srt.runtime_context import get_parallel
    assert not kwargs.get("enable_linear_replayssm_spec"), "p2p verifies trees; SGLang's ReplaySSM: chains only"
    S.one = get_parallel().pp_rank != get_parallel().pp_size - 1
    if kwargs.get("speculative_num_draft_tokens") is not None and S.ranks is not None:
        S.scratch_rows = _scratch_rows(kwargs["spec_state_size"])
        kwargs["spec_state_size"] = S.scratch_rows - S.one     # SGLang adds a padding row: S.one's one row is that
    out = original(pool, *args, **kwargs)
    if S.one and S.scratch_rows is not None:
        _share_scratch(pool)
    return out


def _share_scratch(pool) -> None:
    """Verified a request at a time (S.one), one request's rows of linear attention's verify scratch for all the
    rank's layers: a call reads and writes them within itself, and a commit runs each layer's call again just before
    it commits that layer (_state_committed)."""
    cache = getattr(pool, "mamba_cache", None)
    t = getattr(cache, "intermediate_ssm", None)
    if t is None or t.dim() < 3 or not t.numel():
        return
    shape, dtype, device = t.shape, t.dtype, t.device
    pool.mamba_cache = dataclasses.replace(cache, intermediate_ssm=None)
    del t, cache
    torch.cuda.empty_cache()
    one = torch.zeros(shape[2:], dtype=dtype, device=device)
    pool.mamba_cache, S.shared = dataclasses.replace(pool.mamba_cache, intermediate_ssm=one.expand(shape)), True


def _scratch_budget(original, configurator, rest: float) -> float:
    """The GPU memory left for the KV cache once SGLang sets aside its linear-attention state pool: where it sizes that
    by the requests running, its verify scratch only for one launch's (_scratch_pool)."""
    from sglang.srt.mem_cache.kv_cache_configurator import _pd_prefill_skips_mamba_spec_state
    from sglang.srt.runtime_context import get_memory, get_parallel, get_schedule, get_spec
    by_requests = get_schedule().max_mamba_cache_size is None and get_memory().disable_radix_cache \
        and get_schedule().max_running_requests is not None
    out = original(configurator, rest)
    if not by_requests or S.ranks is None or configurator.spec_algorithm.is_none() \
            or _pd_prefill_skips_mamba_spec_state():
        return out
    params = configurator.mambaish_config.mamba2_cache_params
    stage = max(sum(r.start <= i < r.end for i in params.layers) for r in S.ranks)    # as SGLang charges a stage
    per_request = params.mamba_cache_per_req * stage / max(len(params.layers), 1)
    k, p = get_schedule().max_mamba_cache_size, get_parallel()
    held = 1 / max(stage, 1) if S.one and p.pp_rank != p.pp_size - 1 else _scratch_rows(k)    # _share_scratch
    return out + per_request * (k - held) * get_spec().speculative_num_draft_tokens / (1 << 30)


def _cloned(metadata):
    """A copy of linear attention's set-up for its commit to run the call again on, each tensor with its strides
    (Triton takes them as constants: a contiguous copy would compile again while serving)."""
    out = _copy.copy(metadata)
    for k, v in vars(metadata).items():
        if torch.is_tensor(v) and 0 not in v.stride():
            setattr(out, k, torch.empty_strided(v.shape, v.stride(), dtype=v.dtype, device=v.device).copy_(v))
        elif hasattr(v, "clone"):
            setattr(out, k, v.clone())
    return out


def _commit(original, worker, batch, *args, **kwargs):
    """A verify pass's linear-attention state committed: after the copied layer's updates so far (_drain), the pass's
    calls run again into the scratch, but where it wrote it last, and SGLang commits from it by position on the
    pass's set-up; all on the forward stream, behind the passes queued there, which use the same scratch rows."""
    if S.scheduler is None:                 # (as its passes ran: _linear)
        with _by_position():
            return original(worker, batch, *args, **kwargs)
    rids = tuple(r.rid for r in batch.reqs)
    _drain(S.scheduler, rids)
    calls = S.calls.pop(rids, {})
    for old in [k for k in S.calls if not set(k).isdisjoint(rids)]:     # their passes that were never committed
        del S.calls[old]
    assert calls or not S.wrote or S.scheduler.pp_group.is_last_rank, f"no linear-attention calls kept for {rids}"
    if not calls:                           # no linear attention here (or none to run again)
        with _by_position():
            return original(worker, batch, *args, **kwargs)
    current, forward = torch.cuda.current_stream(), S.scheduler.forward_stream
    forward.wait_stream(current)
    for t in (*args, *kwargs.values(), batch.req_pool_indices, batch.seq_lens):
        if torch.is_tensor(t):
            t.record_stream(forward)
    attn, fb, metadata, ctx, *_ = next(iter(calls.values()))
    backend = getattr(ctx.attn_backend, "linear_attn_backend", ctx.attn_backend)
    assert all(c[4] is not None for c in calls.values()), f"no update came for {rids}'s copied layer (_apply)"
    S.verifying = True                      # its calls run again: _late_compiles
    try:
        with torch.cuda.stream(forward):
            if S.one and (fb.batch_size > 1 or S.shared):
                S.committing = (rids, calls)    # a request at a time, or a layer at a time (_state_committed)
            else:
                for layer, call in calls.items():
                    if S.wrote.get(_wrote(layer)) != (layer, _written(rids)):
                        _replayed(call)
                        S.wrote[_wrote(layer)] = (layer, _written(rids))
            kept, backend.forward_metadata = backend.forward_metadata, metadata
            try:
                with _by_position():
                    return original(worker, batch, *args, **kwargs)
            finally:
                backend.forward_metadata, S.committing = kept, None
    finally:
        S.verifying = False


def _state_committed(original, backend, last_correct_step_indices, mamba_track_indices, mamba_steps_to_track, model,
                     req_pool_indices=None):
    """SGLang's commit of a verify pass's linear-attention state from the scratch, by position. A pass verified a
    request at a time (S.one) commits so: each request's calls run again into scratch row 0 (but the last one's, if
    nothing has run since), then its own commit; where the layers share that row (S.shared), a layer at a time."""
    args = dict(mamba_track_indices=mamba_track_indices, mamba_steps_to_track=mamba_steps_to_track, model=model,
                req_pool_indices=req_pool_indices)
    if S.committing is None:
        return original(backend, last_correct_step_indices, **args)
    rids, calls = S.committing
    linear, n = backend.linear_attn_backend, last_correct_step_indices.shape[0]
    assert all(c[1].batch_size == n for c in calls.values()), (n, [c[1].batch_size for c in calls.values()])
    pool = linear.req_to_token_pool
    kept, whole = linear.forward_metadata, pool.mamba_pool.mamba_cache
    try:
        each = {layer: _requests(call) for layer, call in calls.items()}
        for i in range(n):
            mine = {k: v[i:i + 1] if torch.is_tensor(v) else v for k, v in args.items()}
            for layer, parts in each.items():
                if S.wrote.get(_wrote(layer)) != (layer, (rids, i)):
                    _replayed(parts[i])
                    S.wrote[_wrote(layer)] = (layer, (rids, i))
                if S.shared:
                    linear.forward_metadata = parts[i][2]
                    pool.mamba_pool.mamba_cache = _layer_of(whole, pool.mamba2_layer_index(layer))
                    original(backend, last_correct_step_indices[i:i + 1], **mine)
                    pool.mamba_pool.mamba_cache = whole
            if not S.shared:
                linear.forward_metadata = next(iter(each.values()))[i][2]
                original(backend, last_correct_step_indices[i:i + 1], **mine)
    finally:
        linear.forward_metadata, pool.mamba_pool.mamba_cache = kept, whole


def _layer_of(cache, j: int):
    """SGLang's linear-attention state of all layers as of one, layer j (_state_committed), on the shared row."""
    cut = lambda v: None if v is None else [x[j:j + 1] for x in v] if isinstance(v, list) else v[j:j + 1]
    out = {f.name: cut(getattr(cache, f.name)) for f in dataclasses.fields(cache)}
    return dataclasses.replace(cache, **out | {"intermediate_ssm": cache.intermediate_ssm[:1, :1]})


def _kv_move(original, pool, *args, **kwargs):
    """SGLang's K/V move after a tree's verify in launches of at most KV_MOVE tokens: at its own 256 it spills
    10.8 KB a thread, kept for every thread the GPU runs (2.3 GB on an A100); compiled here, not while serving."""
    from sglang.srt.mem_cache import memory_pool
    real = memory_pool.copy_all_layer_kv_cache_func
    memory_pool.copy_all_layer_kv_cache_func = lambda *a, **k: None
    try:
        out = original(pool, *args, **kwargs)
    finally:
        memory_pool.copy_all_layer_kv_cache_func = real
    cfg = getattr(pool, "_kv_copy_config", None)
    if cfg:
        cfg["num_locs_upper"] = upto = min(cfg["num_locs_upper"], KV_MOVE)
        loc = torch.zeros(upto, dtype=torch.int64, device=pool.device)        # slot 0 onto itself, as SGLang warms up
        for upper in (1 << i for i in range(upto.bit_length())):
            for n in sorted({upper, max(upper - 1, 1)}):     # a count of a multiple of 16 compiles on its own
                real(pool.data_ptrs, pool.data_strides, loc, loc, n, upper, cfg)
    return out


# Memory: FlashInfer's buffers, set-ups the head defers.

def _idle_flashinfer(backend) -> int:
    """FlashInfer's buffers on a rank whose layers have linear attention only, given back (their bytes): it never plans
    there (_linear_set_up). Not on the head, whose drafter shares that workspace."""
    from sglang.srt.runtime_context import get_resources
    full, freed = getattr(backend, "full_attn_backend", backend), 0
    wrappers = [w for v in vars(full).values() for w in (v if isinstance(v, (list, tuple)) else (v,))
                if hasattr(w, "_int_workspace_buffer")]
    shared = get_resources().buffers
    own = ("_int_workspace_buffer", "_kv_lens_buffer", "_float_workspace_buffer")
    for owner, names in [(w, own) for w in wrappers] + [(full, ("workspace_buffer",))]:
        for name in names:
            t = getattr(owner, name, None)
            if torch.is_tensor(t) and t.is_cuda and t.numel():
                setattr(owner, name, t.new_empty(0))
                freed += t.untyped_storage().nbytes() if all(t is not x for x in shared.values()) else 0
    for name, t in list(shared.items()):
        if name == "flashinfer_workspace" and torch.is_tensor(t):
            freed += t.untyped_storage().nbytes()
            del shared[name]
    return freed


def _sized_workspace(runner) -> "int | None":
    """FlashInfer's workspace on a rank with full attention but not the head, cut to the most a split-KV plan can use
    (partial outputs of max_batch_size_if_split CTAs, at twice the bound): its bytes (SGLang's: 384 MiB)."""
    import flashinfer
    backend = getattr(runner.attn_backend, "full_attn_backend", runner.attn_backend)
    wrappers = [w for v in vars(backend).values() for w in (v if isinstance(v, (list, tuple)) else (v,))
                if hasattr(w, "reset_workspace_buffer")]
    paged = next((w for w in wrappers if isinstance(w, flashinfer.BatchPrefillWithPagedKVCacheWrapper)), None)
    attn = next((m for m in runner.model.modules() if type(m).__name__ == "RadixAttention"), None)
    if paged is None or attn is None:
        return None
    heads, kv_heads, dim, dim_v = attn.tp_q_head_num, attn.tp_k_head_num, attn.qk_head_dim, attn.v_head_dim
    n, dev = 1 << 20, runner.device
    i32 = lambda *x: torch.tensor(x, dtype=torch.int32, device=dev)
    paged.plan(i32(0, 1), i32(0, n), torch.zeros(n, dtype=torch.int32, device=dev), i32(1), heads, kv_heads, dim, 1,
               head_dim_vo=dim_v, q_data_type=runner.dtype, kv_data_type=runner.kv_cache_dtype)
    padded = int([int(x) for x in paged._plan_info][0])
    rows = -(-2 * padded * 128 // (heads // kv_heads))
    size = (rows * heads * (dim_v + 1) * 4 + (1 << 20)) // (1 << 20) * (1 << 20)
    from sglang.srt.runtime_context import get_resources
    shared, old = get_resources().buffers, getattr(backend, "workspace_buffer", None)
    if old is None or size >= old.numel():
        return None
    new = torch.empty(size, dtype=torch.uint8, device=dev)
    for w in wrappers:
        if getattr(w, "_float_workspace_buffer", None) is old:
            w.reset_workspace_buffer(new, w._int_workspace_buffer)
    backend.workspace_buffer = new
    for name, t in list(shared.items()):
        if t is old:
            shared[name] = new
    return size


def _linear_set_up(original, backend, forward_batch):
    """A rank whose layers have linear attention only sets that up alone: FlashInfer would plan for layers it doesn't
    hold, reading back from the GPU behind every pass queued there."""
    if S.linear_only and not forward_batch.forward_mode.is_draft_extend_v2():
        return backend.linear_attn_backend.init_forward_metadata(forward_batch)
    return original(backend, forward_batch)


def _deferred(original, backend, forward_batch):
    """FlashInfer's set-up of the head's streamed verify waits until a run takes all its rows: the head mostly stops
    before that, and each run has its rows' own (_set_up), so planning the whole pass (~1.4 ms) was mostly unread."""
    scheduler = S.scheduler
    if S.piecing or S.incoming is None or scheduler is None \
            or not scheduler.pp_group.is_last_rank or not forward_batch.forward_mode.is_target_verify() \
            or not _early(scheduler):
        return original(backend, forward_batch)
    S.deferred = True


# Building and loading: the head embeds, rank 0 holds no table, a replica's rank never holds the copied layer whole.

def _embedding(model) -> tuple:
    """(parent module, attribute) of the model's input embedding: SGLang's get_input_embeddings()."""
    assert hasattr(model, "get_input_embeddings"), f"{type(model).__name__} has no get_input_embeddings()"
    embed = model.get_input_embeddings()
    parent, _, attr = next(n for n, m in model.named_modules() if m is embed).rpartition(".")
    return model.get_submodule(parent), attr


def _construct(original, loader, **kwargs):
    """The target model, built and loaded by SGLang as on a stage that embeds (the head) or doesn't (rank 0)."""
    from sglang.srt.distributed.parallel_state import get_pp_group
    if S.target is None:
        S.stages.append(_device_memory("before the model"))
    g = get_pp_group()
    if S.target is None and g.world_size > 1 and g.rank_in_group in (0, g.world_size - 1):
        S.pretend = {"is_first_rank": g.rank_in_group == g.world_size - 1}
    try:
        return original(loader, **kwargs)
    finally:
        S.pretend = {}


def _head(model):
    """The model's output head: SGLang's ParallelLMHead."""
    from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
    heads = [m for m in model.modules() if isinstance(m, ParallelLMHead)]
    assert len(heads) == 1, f"{type(model).__name__}: {len(heads)} output heads"
    return heads[0]


def _built(original, num_hidden_layers, layer_fn, *args, **kwargs):
    """SGLang's decoder layers: on a replica's rank that loads its replica (P2P_PP_REPLICAS) the copied layer's
    projections are made, loaded and post-processed on the CPU (_on_cpu, _post_load), as the replica replaces them."""
    pp_size = kwargs.get("pp_size", args[1] if len(args) > 1 else None)
    if S.target is not None or not os.environ.get("P2P_PP_REPLICAS") or not pp_size or pp_size < 2:
        return original(num_hidden_layers, layer_fn, *args, **kwargs)

    def built(idx, prefix):
        from sglang.srt.runtime_context import get_parallel
        i = get_parallel().pp_rank
        if partners(S.ranks, i)[1] is None or idx != S.ranks[i].start:
            return layer_fn(idx=idx, prefix=prefix)
        S.building = True
        try:
            layer = layer_fn(idx=idx, prefix=prefix)
        finally:
            S.building = False
        S.on_cpu = {id(m) for m in layer.modules()}
        _viewed_to_gpu(layer)
        return layer
    return original(num_hidden_layers, functools.wraps(layer_fn)(built), *args, **kwargs)


def _viewed_to_gpu(layer) -> None:
    """Weights built on the CPU that a module keeps a plain view of (RadixLinearAttention, of its convolution's) go to
    the GPU now, their views made again over them: a view wouldn't follow a weight moved later (_load)."""
    device = torch.device("cuda", torch.cuda.current_device())
    built = {p.untyped_storage().data_ptr(): p for p in layer.parameters() if p.device.type == "cpu" and p.numel()}
    on = lambda t: built.get(t.untyped_storage().data_ptr()) if torch.is_tensor(t) and t.device.type == "cpu" else None
    for m in layer.modules():
        for name, v in list(vars(m).items()):
            views = v if isinstance(v, (tuple, list)) else (v,)
            if name.startswith("_") or not any(on(t) is not None for t in views):
                continue
            again = []
            for t in views:
                p = on(t)
                if p is not None and p.device.type == "cpu":
                    assert p.is_contiguous() and p.storage_offset() == 0, name
                    p.data = p.data.to(device)
                again.append(t if p is None else p if t is p
                             else p.data.as_strided(t.size(), t.stride(), t.storage_offset()))
            setattr(m, name, type(v)(again) if isinstance(v, (tuple, list)) else again[0])


def _on_cpu(original, method, layer, *args, **kwargs):
    """An unquantized projection's weights, made on the CPU while the copied layer is built on a replica's rank."""
    if not S.building:
        return original(method, layer, *args, **kwargs)
    with torch.device("cpu"):
        return original(method, layer, *args, **kwargs)


def _post_load(original, module, target_device):
    """SGLang's post-load step for a module's weights: on the CPU for the copied layer's built there (_built)."""
    return original(module, torch.device("cpu") if id(module) in S.on_cpu else target_device)


def _load(original, model, weights, target_device):
    """The target model's weights. On a replica's rank the prepared replica replaces the copied layer's projections
    (P2P_PP_REPLICAS); the head ties its embedding to its head if the model does; rank 0 embeds what the head sends."""
    if S.ranks is None or S.target is not None:            # not routed, or a drafter after its target
        return original(model, weights, target_device)
    from p2p import prepare, replica
    from sglang.srt.runtime_context import get_parallel
    S.target, i = model, get_parallel().pp_rank
    out = original(model, weights, target_device)
    _after_input(model)
    folder, copied = os.environ.get("P2P_PP_REPLICAS"), family.layers(model)[S.ranks[i].start]
    on_cpu = 0
    if partners(S.ranks, i)[1] is not None:
        S.staged = replica.staged(copied)   # before a replica replaces the copied layer's projections
        if folder:
            on_cpu = sum(t.numel() * t.element_size() for t in copied.parameters() if t.device.type == "cpu")
            S.prepared = prepare.install_replica(model, os.path.join(folder, f"layer{S.ranks[i].start}.safetensors"),
                                                 os.environ.get("P2P_PP_REPLICA_FORM", "compact"), device=target_device)
            assert S.prepared["layer"] == S.ranks[i].start, S.prepared["layer"]
            for m in copied.modules():      # what the replica keeps of it, built on the CPU
                for t in (*m._parameters.values(), *m._buffers.values()):
                    if t is not None and t.device.type == "cpu":
                        t.data = t.data.to(target_device)
            S.on_cpu = set()
    if i < len(S.ranks) - 1 and not any(type(m).__name__ == "RadixAttention" for m in model.modules()):
        from sglang.srt.environ import envs     # linear attention only: FlashInfer never plans here (_linear_set_up)
        envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.set(IDLE_WORKSPACE)
    if i == len(S.ranks) - 1:
        config = model.config               # under pipelining SGLang loads a tied table into the head only
        configs = (c for c in (config, getattr(config, "text_config", None)) if c is not None)
        if any(getattr(c, "tie_word_embeddings", False) for c in configs):
            model.get_input_embeddings().weight = _head(model).weight
            torch.cuda.empty_cache()
        model.get_embed_and_head = lambda: (model.get_input_embeddings().weight, _head(model).weight)
    elif i == 0:
        setattr(*_embedding(model), _received())
    S.loaded = {"peak": torch.cuda.max_memory_allocated(), "after": torch.cuda.memory_allocated(), "on_cpu": on_cpu}
    S.stages.append(_device_memory("loaded"))
    return out


# A spread member's share of replica.py's sum, on decode and verify passes; prefill runs its layers alone.

def install_plan(scheduler, layers, plan: "dict | None", sums: dict) -> None:
    """Apply a plan on this rank: its whole groups as on one GPU, or its member of a spread step; with no plan the
    spread ranks run one layer each, in sequence."""
    from p2p import prompts, replica
    from sglang.srt.runtime_context import get_parallel
    if S.scheduler is not None:
        _drain(S.scheduler)                 # the last pass's update under the plan before
    replica.remove(layers)
    i = get_parallel().pp_rank
    r = S.ranks[i]
    S.scheduler, S.planned = scheduler, bool(plan and plan["groups"])
    S.feeds, S.fed = partners(S.ranks, i)
    S.taken, S.pending, S.layouts, S.twin, S.made, S.calls, S.wrote = {}, collections.deque(), {}, None, None, {}, {}
    prompts.P.leaves = None
    group, me = steps(S.groups, len(layers))[r.first], layers[r.start]
    if S.feeds is not None or S.fed is not None:
        S.copied, S.layer = r.start, me
    pool = scheduler.tp_worker.model_runner.token_to_kv_pool
    if S.feeds is not None and not isinstance(pool.set_kv_buffer, functools.partial):
        pool.set_kv_buffer = functools.partial(_kv_written, pool.set_kv_buffer)
    if S.fed is not None:                   # the replica's rank never runs the copied layer exact
        me.forward = functools.partial(_skip, me)
    if not S.planned:
        return
    assert plan["groups"] == S.groups, "install the plan in P2P_PP_PLAN: the ranks' layers were laid out for it"
    if r.member is None:
        replica.install(layers, plan, sums, [g for g in plan["groups"] if r.start <= g[0] and g[-1] < r.end])
        return
    if S.fed is None:
        if S.feeds is not None:             # its state's blocks GEMMs of their own, as the replica's rank makes them
            replica.split(me, S.found[0])
        me.forward = functools.partial(_member, me, r.member, None)
        return
    keep = plan["keep"][str(S.copied)]
    if S.prepared is not None:
        assert S.prepared["keep"] == keep, f"the replica in P2P_PP_REPLICAS keeps {S.prepared['keep']}, the plan {keep}"
    else:
        assert min(keep.values()) >= 100, \
            f"layer {S.copied}'s replica is pruned: prepare it ahead of time (p2p replicas) and set P2P_PP_REPLICAS"
    own = layers[group[-1]]
    me.forward = functools.partial(_member, me, r.member, own)
    own.forward = functools.partial(_through, own)


def _member(me, k: int, own, *args, **kw):
    """Member k's part of the step, in the model's dtype: l(h) for the first, l(h) - h for the middle ones, own(x) - x
    for the last, where x = copy(h) runs on the replica. In prefill the last member passes its input on."""
    from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
    from p2p import prompts, replica
    named = replica._by_name(me, args, kw)
    fb, h = named["forward_batch"], named["hidden_states"]
    if not _passes(fb):
        if own is not None and prompts.P.twin:
            prompts.made(me, named)
        if own is None and prompts.P.forward and S.feeds is not None and prompts.probed(me, named):
            replica.split(me, S.found[0])          # as the replica's rank finds the same on this piece
        return h if own is not None else type(me).forward(me, **named)
    out, residual = residual_batch.stream_of(fb).export(h)
    h = out if residual is None else out + residual
    if own is None:
        if S.feeds is not None and not S.discard and \
                replica.probed(S.found, me, lambda: replica._run(me, h, named), fb):
            replica.split(me, S.found[0])          # as the replica's rank finds the same on this pass (_made)
        y = replica._run(me, h, named)
        part = y if k == 0 else (y.float() - h.float()).to(y.dtype)
    else:
        if not S.discard:                      # the copied layer's update for this pass, made here
            _made(me, h, named)
        with family.restored_state(me):        # the copy's guess for this token leaves no trace in the layer's state
            x = replica._run(me, h, named)
        part = (replica._run(own, x, named).float() - x.float()).to(x.dtype)
    return residual_batch.set_written(part, fb)


def _through(layer, *args, **kw):
    """The last member's own layer: its part was made in the copied layer's call, so it passes it on."""
    from p2p import replica
    named = replica._by_name(layer, args, kw)
    return named["hidden_states"] if _passes(named["forward_batch"]) else type(layer).forward(layer, **named)


def _skip(layer, *args, **kw):
    from p2p import replica
    return replica._by_name(layer, args, kw)["hidden_states"]


def _handoff(boundary, forward_batch):
    """The boundary a stage's input is restored at (p2p.pp HANDOFF): where layers run in sequence, the replica's rank
    starts at its own layer, not the one it copies (but on that layer's input for a prompt, p2p.prompts.made)."""
    from p2p import prompts
    if S.fed is not None and not prompts.P.twin and not (S.planned and _passes(forward_batch)):
        from sglang.srt.runtime_context import get_parallel
        layers, r = family.layers(S.target), S.ranks[get_parallel().pp_rank]
        name = next(k for k, v in vars(layers[r.start]).items() if v is boundary)
        boundary = getattr(layers[r.prefill], name)
    return boundary


# What a rank holds (p2p_held).

def p2p_held(self, path: str, reset: bool = False) -> None:
    """Write path/pp<rank>.json: per layer its zero share and bytes, the embedding's, the twin's rows and blocks,
    loading, verify scratch, GPU memory by part and stage, spilling kernels, what ran (S.pieces), and on the head a
    pass's verify and draft (ms), its trips and kept prompts. reset: no zero counts, the peak counted afresh."""
    from sglang.srt.runtime_context import get_parallel
    from p2p import prompts
    from p2p.plugin import _layers
    model = self.tp_worker.model_runner.model
    used = {"allocated": torch.cuda.memory_allocated(), "peak": torch.cuda.max_memory_allocated(),   # before the zero
            "reserved": torch.cuda.memory_reserved()}                                               # counts below
    S.stages.append(_device_memory("held"))
    embedding = sum(p.numel() * p.element_size() for p in model.get_input_embeddings().parameters())
    out, compact_bytes = {}, 0
    for i, layer in enumerate(_layers(self)):
        if type(layer).__name__ == "PPMissingLayer":
            continue
        modules = dict(layer.named_modules())
        each = {p.path: p for p in family.projections(layer).values()}.values()
        ws = [getattr(modules[p.path], p.param) for p in each]
        n = sum(w.numel() for w in ws)
        compact = sum(m.quant_method.nbytes() for m in layer.modules()
                      if hasattr(getattr(m, "quant_method", None), "nbytes"))
        compact_bytes += compact            # a compact replica's tiles: not the module's parameters or buffers
        out[i] = {"zero": sum((w == 0).sum().item() for w in ws) / n if n and not reset else None,
                  "bytes": sum(w.numel() * w.element_size() for w in layer.parameters()) + compact}
    runner = self.tp_worker.model_runner
    pool = getattr(runner.req_to_token_pool, "mamba_pool", None)
    cache = getattr(pool, "mamba_cache", None)
    spec = [getattr(cache, "intermediate_ssm", None), *(getattr(pool, "_intermediate_conv_window_phys", None) or ())]
    scratch, ssm = _gpu_bytes([t for t in spec if t is not None], 1), spec[0]    # storages: views share them
    sets = None if ssm is None or not ssm.numel() else \
        ssm.untyped_storage().nbytes() // (ssm[0, 0].numel() * ssm.element_size())
    seen = set()                            # each storage counted once, in the first part it is in
    gpu = {"weights": _gpu_bytes(model, seen=seen), "state": _gpu_bytes(cache, seen=seen) - scratch,
           "requests": _gpu_bytes(runner.req_to_token_pool, seen=seen),
           "kv": _gpu_bytes(runner.token_to_kv_pool, seen=seen), **used}
    name = os.path.join(path, f"pp{get_parallel().pp_rank}.json")
    with open(name + ".part", "w") as f:
        json.dump({"layers": out, "embedding": embedding, "state_rows": S.twin_bytes, "compact": compact_bytes,
                   "pid": os.getpid(), "stages": S.stages, "spills": _spills(), "idle_freed": S.idle_freed,
                   "workspace_sized": S.workspace_sized, "state_blocks": {p: sorted(b) for p, b in S.found[0].items()},
                   "loaded": S.loaded, "scratch": scratch, "scratch_rows": S.scratch_rows, "scratch_sets": sets,
                   "gpu": gpu, "updates": S.updates, "pieces": S.pieces | prompts.P.pieces, "learned": S.learned,
                   "pair": [list(S.hold["costs"]) if S.hold else [], list(S.trips)], "pc": prompts.kept()}, f)
    os.replace(name + ".part", name)
    if reset:
        torch.cuda.reset_peak_memory_stats()


def _device_memory(stage: str) -> dict:
    """The GPU memory the driver has given this process at a stage (the device's used bytes, so others' too), what
    torch holds of it, and the local memory kept for every thread the GPU can run (cuCtxGetLimit's stack)."""
    if not torch.cuda.is_initialized():
        return {"stage": stage}
    free, total = torch.cuda.mem_get_info()
    stack, props = ctypes.c_size_t(), torch.cuda.get_device_properties(torch.cuda.current_device())
    ctypes.CDLL("libcuda.so.1").cuCtxGetLimit(ctypes.byref(stack), 0)                  # CU_LIMIT_STACK_SIZE
    return {"stage": stage, "device_used": total - free, "reserved": torch.cuda.memory_reserved(),
            "allocated": torch.cuda.memory_allocated(), "stack": stack.value,
            "local": stack.value * props.multi_processor_count * props.max_threads_per_multi_processor}


def _spills() -> list:
    """The Triton kernels this process loaded that spill registers or use local memory: [name, spills, local bytes a
    thread] (cuFuncGetAttribute)."""
    import gc
    from triton.runtime.jit import JITFunction

    def jit(o) -> bool:
        try:
            return isinstance(o, JITFunction)
        except ReferenceError:              # a weak proxy whose object is gone
            return False
    cuda, out = ctypes.CDLL("libcuda.so.1"), []
    for fn in [o for o in gc.get_objects() if jit(o)]:
        for caches in list(fn.device_caches.values()):
            for k in list(caches[0].values()):
                if not getattr(k, "function", None):
                    continue
                local = ctypes.c_int()
                cuda.cuFuncGetAttribute(ctypes.byref(local), 3, ctypes.c_void_p(k.function))  # LOCAL_SIZE_BYTES
                if k.n_spills or local.value:
                    out.append([k.name, k.n_spills, local.value])
    return sorted(out, key=lambda r: -r[2])


def _gpu_bytes(obj, depth: int = 4, seen=None) -> int:
    """The bytes of the GPU tensors an object holds (a module's parameters and buffers; else its attributes, a few
    levels down), each storage once."""
    seen = set() if seen is None else seen
    if torch.is_tensor(obj):
        if not obj.is_cuda or obj.untyped_storage().data_ptr() in seen:
            return 0
        seen.add(obj.untyped_storage().data_ptr())
        return obj.untyped_storage().nbytes()
    if isinstance(obj, torch.nn.Module):
        return sum(_gpu_bytes(t, 0, seen) for t in (*obj.parameters(), *obj.buffers()))
    if depth == 0 or obj is None or isinstance(obj, (str, bytes, int, float, bool)):
        return 0
    items = list(obj.values()) if isinstance(obj, dict) else list(obj) if isinstance(obj, (list, tuple)) else \
        list(vars(obj).values()) if hasattr(obj, "__dict__") else ()     # copies: SGLang may change them meanwhile
    return sum(_gpu_bytes(v, depth - 1, seen) for v in items)
