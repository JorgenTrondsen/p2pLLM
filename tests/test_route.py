"""A plan's steps across pipeline ranks (p2p.route). The layout on CPU; on four GPUs, one spread step against the same
plan on one GPU, for each tiny family and kind of copy (attention, linear attention, sliding window, routed experts),
and for the first pair, which the head embeds for. Requests go one at a time, so both run the same batches. The exact
model, full copies and prepared replicas expanded to dense must give one GPU's numbers exactly; compact replicas round
differently. Needs P2P_TEST_TOKENIZER, as test_sglang does:

    CUDA_VISIBLE_DEVICES=0,1,2,3 pytest tests/test_route.py -s
"""
import json
import os
import random
import time
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from p2p.route import Rank, layout, partners, sources, targets

GROUPS = [[0, 1], [2, 3], [4, 5], [6, 7]]


def test_a_spread_pair_gets_a_rank_per_member():
    assert layout(GROUPS, "2", 8) == [Rank(0, 2, 0, 0, None, 0), Rank(2, 3, 1, 1, 0, 2), Rank(2, 4, 1, 1, 1, 3),
                                      Rank(4, 8, 2, 3, None, 4)]


def test_members_run_at_once_on_passes_and_in_order_in_prefill():
    ranks = layout(GROUPS, "2", 8)
    assert [sources(ranks, i, True) for i in range(4)] == [[3], [0], [0], [1, 2]]     # rank 0's input: the head's
    assert [targets(ranks, i, True) for i in range(4)] == [[2, 1], [3], [3], [0]]     # embedding of the next tokens;
    # the replica's rank, which runs two layers, is served first
    assert [sources(ranks, i, False) for i in range(4)] == [[3], [0], [1], [2]]    # prefill: each layer on its rank
    assert [targets(ranks, i, False) for i in range(4)] == [[1], [2], [3], [0]]
    assert [partners(ranks, i) for i in range(4)] == [(None, None), (2, None), (None, 1), (None, None)]


def test_the_head_embeds_for_a_spread_first_pair():
    ranks = layout(GROUPS, "0", 8, "4")                     # and the rest cut in two at layer 4
    assert ranks == [Rank(0, 1, 0, 0, 0, 0), Rank(0, 2, 0, 0, 1, 1), Rank(2, 4, 1, 1, None, 2), Rank(4, 8, 2, 3, None, 4)]
    assert [sources(ranks, i, True) for i in range(4)] == [[3], [3], [0, 1], [2]]
    assert [targets(ranks, i, True) for i in range(4)] == [[2], [2], [3], [1, 0]]
    assert [sources(ranks, i, False) for i in range(4)] == [[3], [0], [1], [2]]
    assert [targets(ranks, i, False) for i in range(4)] == [[1], [2], [3], [0]]
    assert [partners(ranks, i) for i in range(4)] == [(1, None), (None, 0), (None, None), (None, None)]


def test_a_spread_triple_and_single_layers():
    ranks = layout([[0, 1], [2, 3, 4], [5, 6]], "all", 8)
    assert [(r.start, r.end, r.member) for r in ranks] == [(0, 1, 0), (0, 2, 1), (2, 3, 0), (3, 4, 1), (3, 5, 2),
                                                           (5, 6, 0), (5, 7, 1), (7, 8, None)]
    assert sources(ranks, 5, True) == [2, 3, 4]
    assert targets(ranks, 0, True) == [4, 2, 3]             # the triple's replica rank first, the others in order
    assert [targets(ranks, i, False) for i in range(2, 5)] == [[3], [4], [5]]
    assert [partners(ranks, i) for i in range(2, 5)] == [(None, None), (4, None), (None, 3)]   # layer 3 feeds its copy
    singles = layout([[2, 3]], "all", 6)                    # layers 1 and 4 each on a rank of their own
    assert [(r.start, r.end) for r in singles] == [(0, 1), (1, 2), (2, 3), (2, 4), (4, 5), (5, 6)]


def test_the_last_step_cannot_be_spread_and_runs_are_cut_at_steps():
    with pytest.raises(ValueError):
        layout(GROUPS, "6", 8)
    with pytest.raises(ValueError):
        layout(GROUPS, "0", 8, "5")                         # inside the pair [4, 5]
    assert [(r.start, r.end) for r in layout(GROUPS, "2", 8, "6")] == [(0, 2), (2, 3), (2, 4), (4, 6), (6, 8)]


def test_other_ranks_get_a_verify_output_slim_and_whole_again():
    """The head's output of a verify pass to the other ranks (two requests' trees of 64 rows, 16 steps of 4): what they
    read back as the head made it on receipt, from one tensor of about 230 bytes a request; the rest as zeros (the next
    tree's tokens, the tokens past the most a pass accepts)."""
    from p2p.route import _loose, _slim
    n, m, reqs = 64, 17, 2
    index = torch.full((reqs, m), -1, dtype=torch.int32)
    index[0, :3], index[1, :1] = torch.tensor([0, 5, 9]), torch.tensor([n])
    out = {"next_token_ids": torch.arange(reqs * n, dtype=torch.int32) + 200000,
           "spec_accept_lens": torch.tensor([3, 1], dtype=torch.int32), "spec_new_seq_lens": torch.tensor([400, 90]),
           "spec_bonus_tokens": torch.tensor([7, 8]), "spec_accept_index": index,
           "spec_next_chain": torch.arange(reqs * n) * 3000,
           "spec_next_parents": torch.arange(61).repeat(reqs, 1) * 4 - 1,
           "spec_next_top_scores": torch.arange(63).repeat(reqs, 1) * 3, "draft_topk_p": torch.rand(reqs, 4),
           "draft_hidden_states": torch.zeros(reqs, 16, dtype=torch.bfloat16), "__msg_type__": "output",
           "__next__": (("a", "b"), 6)}
    slim = _slim(dict(out))
    assert [k for k, v in slim.items() if torch.is_tensor(v)] == ["__ints__"] and slim["__ints__"].dtype == torch.uint8
    assert slim["__ints__"].numel() == reqs * (m * 4 + 4 + 4 + 1 + m + 61 + 63)
    back = _loose(slim)
    assert back.keys() == {k for k in out if not k.startswith("draft_")}
    unread = {"spec_next_chain": torch.zeros(reqs * n, dtype=torch.int64),
              "next_token_ids": out["next_token_ids"].view(reqs, n).clone().index_fill_(1, torch.arange(m, n), 0).view(-1)}
    for k, v in back.items():
        want = unread.get(k, out[k])
        assert (v.dtype, v.shape, v.tolist()) == (want.dtype, want.shape, want.tolist()) if torch.is_tensor(v) else v == want
    assert _slim({"next_token_ids": out["next_token_ids"]}) == {"next_token_ids": out["next_token_ids"]}   # a prefill's


def test_a_pair_sent_as_its_sums_parts_gives_the_next_layer_the_same_sums():
    """route._parts: hidden states and residual sent as the low and high part of their float32 sum reach the same sum,
    in float32 and in bfloat16, over wide gaps, signs, zeros, tiny values and sums past bfloat16's range."""
    from p2p.route import _parts
    torch.manual_seed(0)
    same = lambda a, b: bool(((a == b) | (torch.isnan(a) & torch.isnan(b))).all())
    for sh, sr in [(1, 1), (1e-3, 10), (1e-20, 1e20), (1e-38, 1e-38), (3e38, 3e38)]:
        h, r = ((torch.randn(64, 512) * x).to(torch.bfloat16) for x in (sh, sr))
        h[0, :8], r[1, :8], r[2, :8] = 0, float("nan"), -h[2, :8]
        got = _parts({"hidden_states": h, "residual": r, "other": 1})
        lo, hi = got["hidden_states"], got["residual"]
        assert got["other"] == 1 and same(lo.float() + hi.float(), h.float() + r.float()) and same(lo + hi, h + r)
    pair = {"hidden_states": torch.ones(2), "residual": torch.ones(2)}
    assert _parts(pair) is pair                     # (float32: as it was)


def test_a_prompt_is_alone_at_its_rank_while_no_other_comes_in_or_waits_to_be_sent():
    """prompts._lonely (SHORT_SHARE only then): other prompts coming in on any receiving thread,
    going round (the head) or with messages waiting in the sender make it not alone; its own never do."""
    from p2p.prompts import P, _lonely
    kept = P.rx, P.coming
    try:
        P.rx, P.coming = [{"a": 1}, {}], {}
        assert _lonely("a", {}) and _lonely("a", {"a": [1]}) and not _lonely("a", {"a": [1], "b": [1]})
        P.rx[1]["b"] = 1
        assert not _lonely("a", {}) and not _lonely("b", {})
        P.rx, P.coming = [{}], {"a": 1}
        assert _lonely("a", {}) and not _lonely("c", {"c": [1]})
    finally:
        P.rx, P.coming = kept


def test_several_messages_go_as_one_and_come_apart_in_order():
    """Several requests' outputs from the head as one message, each whole again on receipt; one goes as it is."""
    from p2p.route import _bundle, _unbundled
    msgs = [{"__msg_type__": "output", "__ints__": torch.arange(i + 3), "__next__": ((f"r{i}",), 6), "a:b": i}
            for i in range(3)]
    assert _bundle(msgs[:1]) is msgs[0]
    back = _unbundled(_bundle(msgs))
    assert [m.keys() for m in back] == [m.keys() for m in msgs]
    assert all(b["__ints__"].tolist() == m["__ints__"].tolist() and b["__next__"] == m["__next__"] and b["a:b"] == m["a:b"]
               for b, m in zip(back, msgs))


def _frames_peer(rank: int, port: int, out, coded: bool) -> None:
    import torch.distributed as dist
    from p2p import net, prompts
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    if coded:                       # the coded network's library, as a node over it has loaded
        os.environ.update(NCCL_NET="Coded", NCCL_NET_PLUGIN=net.plugin())
    prompts.P.head_bytes, prompts.P.codec = 8 * prompts.OOB_HEAD_INTS + prompts.OOB_RID, prompts._codec()
    size = 300
    rng = torch.Generator().manual_seed(0)
    given = [(f"r{i}" * (i + 1), torch.randn(n, 64, generator=rng).bfloat16(), bounds)
               for i, (n, bounds) in enumerate(((7, [4, 7]), (2, [2]), (16, [1, 5, 16])))]
    order = [(s, i) for i in range(3) for s in range(3) if i < len(given[s][2])]     # the prompts' pieces interleaved
    if rank == 0:
        works = []
        for s, i in order:
            rid, t, bounds = given[s]
            works.append(dist.isend(prompts._header(rid, s, 100 * s, len(t), i, (s, s - 1, 2 * s, s + 1)), 1,
                                    tag=prompts.TAG_HEAD))
            rows = t[bounds[i - 1] if i else 0:bounds[i]].contiguous()
            blob = rows if prompts.P.codec is None else prompts._coded(rows)
            works += [dist.isend(c, 1, tag=prompts.TAG_ROWS) for c in prompts._chunks(blob, size)]
        for w in works:
            w.wait()
    else:                           # as prompts._receiver: each piece's header, then its rows into its prompt's
        g = dist.group.WORLD
        heads = prompts._Ring(g, 0, prompts.TAG_HEAD, prompts.P.head_bytes, 2)
        chunks = prompts._Ring(g, 0, prompts.TAG_ROWS, size, 3)
        got = {}
        for _ in order:
            got_rid, slot, cell, n, i, kept = prompts._unheader(heads.take())
            if i == 0:
                got[slot] = (got_rid, cell, torch.empty(n, 64, dtype=torch.bfloat16), kept)
            bounds = given[slot][2]
            chunks.fill(got[slot][2][bounds[i - 1] if i else 0:bounds[i]])
        for s, (rid, t, bounds) in enumerate(given):
            got_rid, cell, rows, kept = got[s]
            out.put((got_rid == rid, len(rows) == len(t), cell == 100 * s and kept == (s, s - 1, 2 * s, s + 1),
                     torch.equal(rows.view(torch.int16), t.view(torch.int16))))
        out.close()
        out.join_thread()
    os._exit(0)                 # (receives still posted)


def test_prompts_share_the_slots_cells_in_stretches_that_join_again():
    from p2p.prompts import P, _freed, _taken
    import collections
    kept = P.free, P.room, P.held
    try:
        P.free, P.room, P.held = collections.deque(range(3)), [[0, 100]], {}
        assert [_taken(n) for n in (40, 50, 20)] == [(0, 0), (1, 40), None]     # 10 cells left
        assert _taken(10) == (2, 90) and _taken(1) is None and not P.room      # no slot left either
        _freed(0)
        assert _taken(41) is None and _taken(30) == (0, 0) and P.room == [[30, 10]]
        _freed(1)           # free: 30..89 (60) and nothing else; then the smallest that fits
        assert P.room == [[30, 60]] and _taken(5) == (1, 30)
        _freed(1)
        _freed(2)
        assert P.room == [[30, 70]] and _taken(50) == (1, 30) and P.room == [[80, 20]]
        _freed(0)           # 0..29 and 80..99 free: a short prompt takes the smaller
        assert P.room == [[0, 30], [80, 20]] and _taken(5)[1] == 80
        P.room, P.free, P.held = [], collections.deque(), {0: (0, 30), 1: (30, 50), 2: (80, 20)}
        for slot in (1, 2, 0):
            _freed(slot)
        assert P.room == [[0, 100]] and sorted(P.free) == [0, 1, 2] and not P.held
    finally:
        P.free, P.room, P.held = kept


def test_kept_prompts_are_found_by_what_begins_a_prompt_and_make_room_in_turn(monkeypatch):
    """P2P_PP_PREFIX on the head: a new prompt starts from the longest kept prompt it begins with, and the token after
    it (but the last PREFIX_BACK kept); room comes from kept prompts no request holds, those a later turn has passed
    first, then the least used; one never kept is given up with its request."""
    from p2p import prompts
    from p2p.prompts import P, _pc_match, _pc_ready, _pc_take, _pc_unpin, _pc_pin
    import collections
    names = ("pc", "pc_room", "pc_free", "pc_versions", "pc_index", "pc_lengths", "pc_users", "pc_clock")
    kept = {k: getattr(P, k) for k in names}
    for name, value in (("PREFIX_TOKENS", 100), ("PREFIX_BACK", 2), ("PREFIX_MIN", 0)):
        monkeypatch.setattr(prompts, name, value)
    try:
        P.pc, P.pc_room, P.pc_free = {}, [[0, 100]], collections.deque(range(2))
        P.pc_versions, P.pc_index, P.pc_lengths, P.pc_users, P.pc_clock = collections.Counter(), {}, \
            collections.Counter(), {}, 0
        turn1 = list(range(10, 40))                         # 30 tokens: 28 kept, matched with the 29th
        assert _pc_take("a", turn1, 0) == 0 and P.pc[0]["n"] == 28 and P.pc[0]["cell"] == 0
        assert _pc_match(turn1 + [7]) == (-1, 0)            # not ready (not kept on every rank yet)
        _pc_ready(0, P.pc[0]["version"], -1)
        turn2 = turn1[:-1] + [99, 98, 97]                   # its last token written again otherwise
        assert _pc_match(turn2) == (0, 28) and _pc_match(turn1[:28] + [5]) == (-1, 0)
        _pc_pin("b", 0)
        assert _pc_take("b", turn2, 28) == 1 and P.pc[1]["cell"] == 28     # 30 kept: from 28 on
        _pc_ready(1, P.pc[1]["version"], 0)
        assert P.pc[0]["old"] and _pc_match(turn2 + [1, 2]) == (1, 30)
        short = list(range(500, 510))                       # 8 kept: no slot free, both held
        assert _pc_take("c", short, 0) == -1
        _pc_unpin("a")
        _pc_unpin("b")                                      # held by none now: the passed one makes room, the other stays
        assert _pc_take("c", short, 0) == 0 and set(P.pc) == {0, 1} and P.pc[0]["cell"] == 0
        assert _pc_match(turn1 + [7]) == (-1, 0) and _pc_match(turn2 + [1, 2]) == (1, 30)   # (the first, gone)
        _pc_unpin("c")                                      # never kept: given up with its request
        assert set(P.pc) == {1} and list(P.pc_free) == [0] and P.pc_room == [[0, 28], [58, 42]]
        assert _pc_take("d", list(range(1000, 1200)), 0) == -1             # longer than all the cells
        monkeypatch.setattr(prompts, "PREFIX_MIN", 20)
        assert _pc_take("e", list(range(2000, 2021)), 0) == -1             # 19 kept: fewer than PREFIX_MIN
        idle, held = ({"ids": (), "n": n, "cell": c, "pins": p, "ready": True, "version": 1, "old": False, "used": 1}
                      for n, c, p in ((40, 0, 0), (20, 40, 1)))
        P.pc, P.pc_room, P.pc_free = {0: idle, 1: held}, [[60, 40]], collections.deque()
        assert _pc_take("f", list(range(3000, 3052)), 0) == -1 and set(P.pc) == {0, 1}   # 50: giving up the idle one
        #                                                     leaves 40 and 40 apart, so it stays
    finally:
        for k, v in kept.items():
            setattr(P, k, v)


@pytest.mark.parametrize("coded", [False, True])
def test_a_prompts_header_and_rows_come_whole_into_receives_kept_posted(coded):
    """A rows link (CPU, gloo): prompts' pieces interleaved (as a rank runs several prompts' at once), each after its
    header, in chunks of a receive's size (the last as long as is left), raw or coded as the coded network codes passes
    (p2p/net.c), come into receives posted ahead, fewer than its chunks, each into its own prompt whole."""
    import socket
    import torch.multiprocessing as mp
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    procs = [ctx.Process(target=_frames_peer, args=(r, port, out, coded)) for r in range(2)]
    for p in procs:
        p.start()
    got = [out.get(timeout=60) for _ in range(3)]
    for p in procs:
        p.join(timeout=60)
    assert got == [(True, True, True, True)] * 3


def test_a_pieces_planner_holds_what_its_plans_take():
    """A piece's FlashInfer planner's int buffer (route._plan_bytes) holds every fa2 plan of at most its requests and
    rows, by FlashInfer's own count, over random batches (split over long KV or not, ragged, a GQA group or none);
    planned in it, attention gives the bits of FlashInfer's 8 MiB buffer."""
    import flashinfer
    from p2p.route import _plan_bytes
    sms, rng, most = torch.cuda.get_device_properties(0).multi_processor_count, random.Random(0), 0
    i32 = lambda x: torch.tensor(x, dtype=torch.int32)
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(torch.empty(128 << 20, dtype=torch.uint8, device="cuda"), "NHD",
                                                       backend="fa2")
    for q, kv in [(24, 4), (8, 8), (64, 1)]:
        for reqs, draft in [(1, 2), (8, 24), (64, 64), (128, 8)]:
            bound = _plan_bytes(reqs, reqs * draft, [(q, kv)], sms)
            for _ in range(60):
                n = rng.randint(1, reqs)
                rows = [rng.choice([1, draft, rng.randint(1, draft)]) for _ in range(n)]
                kvs = [rng.choice([r, rng.randint(r, 65536)]) for r in rows]
                need = w.workspace_size(i32([0] + [sum(rows[:i + 1]) for i in range(n)]),
                                        i32([0] + [sum(kvs[:i + 1]) for i in range(n)]), i32([0]), i32([1] * n), q, kv,
                                        128, 1, q_data_type=torch.bfloat16)[1]
                assert need <= bound, (q, kv, reqs, draft, rows, kvs, need, bound)
                most = max(most, need / bound)
    q, kv, rows, kvs = 24, 4, [64, 1, 33, 64], [4000, 1, 40000, 64]
    qo, kvi = i32([0, 64, 65, 98, 162]).cuda(), i32([0, 4000, 4001, 44001, 44065]).cuda()
    cache = torch.randn(44065, 2, kv, 128, device="cuda").to(torch.bfloat16)
    x = torch.randn(162, q, 128, device="cuda").to(torch.bfloat16)
    outs = []
    for size in (8 << 20, _plan_bytes(4, 4 * 64, [(q, kv)], sms)):
        w.reset_workspace_buffer(w._float_workspace_buffer, torch.empty(size, dtype=torch.uint8, device="cuda"))
        w.plan(qo, kvi, torch.arange(44065, dtype=torch.int32, device="cuda"), i32([1] * 4).cuda(), q, kv, 128, 1,
               q_data_type=torch.bfloat16)
        outs.append(w.run(x, cache))
    assert torch.equal(*outs) and most > 0.01, most


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("end", ["length", "stop token", "stop string", "last token", "none"])
def test_the_head_streams_a_passs_tokens_once_and_its_end_with_sglangs(monkeypatch, end, late):
    """Verified passes' tokens go out at once (route._shown), not again as SGLang processes the pass (route._accept):
    then only what ends a request does (its end alone if its tokens are all out). Late ones, processed before they come to the CPU, go out
    then. The same tokens, text window and end as SGLang streams them."""
    from array import array
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.managers.scheduler_components.output_streamer import _GenerationStreamAccumulator as Acc
    from sglang.srt.sampling.sampling_params import SamplingParams
    from p2p import route
    tok = SimpleNamespace(eos_token_id=2, additional_stop_token_ids=None, decode=lambda ids: "".join(chr(i) for i in ids),
                          encode=lambda t, **kw: [ord(c) for c in t])
    passes = [[65, 66, 67], [68], [69, 70, 71, 72]] + [[73, 74, 75, 76]] * (end == "none")
    limit, stop, text = {"length": (6, None, None), "stop token": (40, [70], None), "stop string": (40, None, ["GH"]),
                         "last token": (8, None, None), "none": (40, None, None)}[end]

    def run(show: bool) -> list:
        out = []

        def stream(reqs, _logprobs):
            acc = Acc(return_logprob=False, return_hidden_states=False, return_routed_experts=False,
                      return_indexer_topk=False, spec_algorithm=SimpleNamespace(is_none=lambda: True),
                      disaggregation_mode=None, default_stream_interval=1, default_force_stream_interval=50,
                      get_cached_tokens_details=lambda r: None, is_request_level_customized_info_key=lambda k: False,
                      current_weight_version=None)
            for r in reqs:
                if not (r.finished() and r.finished_output):
                    route._accept(Acc.accept, acc, req=r)
            out.extend(zip(map(list, acc.output_ids), map(list, acc.decode_ids_list), acc.finished_reasons))
        sp = SamplingParams(max_new_tokens=limit, stop_token_ids=stop, stop=text)
        sp.normalize(tok)
        r = Req("a", "", array("q", [10, 11, 12]), sp, stream=True, vocab_size=1000, eos_token_ids={2})
        r.tokenizer = tok
        monkeypatch.setattr(route.S, "scheduler", SimpleNamespace(output_streamer=SimpleNamespace(stream_output=stream)))
        monkeypatch.setattr(route.S, "shown", route.collections.deque())
        for new in passes:
            come = not late
            if show:
                tokens = torch.tensor(new + [0] * (8 - len(new)))
                route.S.shown.append(([(r, len(r.output_ids))], tokens, torch.tensor([len(new)]),
                                      SimpleNamespace(query=lambda: come)))
                route._shown()
                assert late or r.output_ids[:] == array("q", sum(passes[:passes.index(new)], []))
            r.output_ids.extend(new)        # SGLang processes the pass
            r.update_finish_state(len(new))
            stream([r], False)
            come = True
            route._shown()
            if r.finished():
                break
        return out
    ahead, sglang = run(True), run(False)
    join = lambda out, k: [t for x in out for t in x[k]]
    assert join(ahead, 0) == join(sglang, 0) and join(ahead, 1) == join(sglang, 1)
    assert [x[2] for x in ahead if x[2]] == [x[2] for x in sglang if x[2]] and not any(x[2] for x in ahead[:-1])
    assert all(x[0] for x in ahead[:-1]) and bool(ahead[-1][0]) == (late or end in ("stop token", "stop string", "none"))
    if not late:        # out at once: all but a stop token, or a pass a stop string ended
        assert len(ahead) == {"length": 4, "stop token": 4, "stop string": 3, "last token": 4, "none": 4}[end], ahead


@pytest.mark.parametrize("mixer", ["attention", "linear"])
def test_the_replicas_rank_makes_the_copied_layers_state_inputs_bit_for_bit(mixer):
    """The copied layer's input projections (the column-parallel ones beside its attention module, by type) compute
    each run of blocks kept, or not, as a GEMM of its own; the copy holding just the kept blocks (a twin) gets the same
    bits for them, zeros for the rest. A projection kept whole is SGLang's own GEMM, a request at a time. Nothing is left unplanned."""
    from sglang.srt.layers.linear import ColumnParallelLinear
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from p2p import replica
    torch.manual_seed(0)

    class Proj(ColumnParallelLinear):
        def __init__(self, sizes: list, cols: int):
            torch.nn.Module.__init__(self)
            self.output_partition_sizes, self.gather_output, self.skip_bias_add, self.bias = sizes, False, False, None
            self.quant_method = UnquantizedLinearMethod()
            self.weight = torch.nn.Parameter(torch.randn(sum(sizes), cols).to(torch.bfloat16), requires_grad=False)

        def forward(self, x):
            return torch.nn.functional.linear(x, self.weight), None

    def layer():
        m, mix, m.mlp = torch.nn.Module(), torch.nn.Module(), torch.nn.Module()
        m.mlp.gate_up_proj = Proj([96, 96], 64)            # beside no attention module: not an input
        if mixer == "attention":
            mix.qkv_proj, mix.attn, m.self_attn = Proj([32, 16, 16], 64), type("RadixAttention", (torch.nn.Module,), {})(), mix
        else:
            mix.in_proj_qkvz, mix.in_proj_ba = Proj([16, 16, 32, 32], 64), Proj([4, 4], 64)
            mix.attn, m.linear_attn = type("RadixLinearAttention", (torch.nn.Module,), {})(), mix
        return m
    exact, copy = layer(), layer()          # the copy: the replica, its own (pruned) weights
    found = replica.inputs(exact)
    assert found == ({"self_attn.qkv_proj": [(0, 32), (32, 48), (48, 64)]} if mixer == "attention" else
                     {"linear_attn.in_proj_qkvz": [(0, 16), (16, 32), (32, 64), (64, 96)],
                      "linear_attn.in_proj_ba": [(0, 4), (4, 8)]})
    staged = replica.staged(exact)
    needed = {path: {i for i in range(len(blocks)) if i % 2} for path, blocks in found.items()}     # every other one
    replica.split(exact, needed)
    twin, held = replica.twin(copy, staged, needed)
    x = torch.randn(7, 64).to(torch.bfloat16)
    for path, blocks in found.items():
        mine, theirs = exact.get_submodule(path)(x)[0], twin.get_submodule(path)(x)[0]
        for i, (a, b) in enumerate(blocks):
            assert torch.equal(mine[:, a:b], theirs[:, a:b]) if i in needed[path] else not theirs[:, a:b].any()
        whole = torch.nn.functional.linear(x, exact.get_submodule(path).weight)
        assert torch.allclose(mine.float(), whole.float(), rtol=2e-2, atol=2e-2)     # SGLang's GEMM, within rounding
    assert held == sum(2 * 64 * (b - a) for path, blocks in found.items() for i, (a, b) in enumerate(blocks)
                       if i in needed[path])
    assert all(type(copy.get_submodule(p)) is Proj for p in found)     # the twin leaves the copy as it was
    whole = {path: set(range(len(blocks))) for path, blocks in found.items()}     # all kept: SGLang's own GEMM
    replica.split(exact, whole)
    twin = replica.twin(copy, staged, whole)[0]
    own = {p: exact.get_submodule(p) for p in found}
    assert all(torch.equal(m(x)[0], type(m).forward(m, x)[0]) for m in own.values())
    for at in (None, [0, 3, 7]):            # two requests' rows: each as it is alone
        with mock.patch.object(replica, "SEGMENTS", at):
            assert all(torch.equal(twin.get_submodule(p)(x)[0], m(x)[0]) for p, m in own.items())
            joined = {p: m(x)[0] for p, m in own.items()}
    assert all(torch.equal(joined[p][a:b], type(m).forward(m, x[a:b])[0])
               for p, m in own.items() for a, b in ((0, 3), (3, 7)))
    replica.split(exact, needed)
    replica.remove(torch.nn.ModuleList([exact]))
    assert not any("forward" in m.__dict__ for m in exact.modules())


def test_the_head_holds_only_the_drafts_it_needs():
    """The head's holds: the fewest drafts at once (of 1, 2, 4, 8, 16) with which the head's passes fit 95% of a
    round, a pass its own work and its share of a draft (about the same at any size); all if it hardly waited for
    input (behind, it can't tell how many more passes come). The cut rig's numbers: a pass
    costs it ~14 ms and a draft ~16; 32 requests on a 675 ms ring come every 21 ms, 64 every 10.5."""
    from p2p.route import _hold_size
    assert _hold_size(32, 32 * 30, 0, [16] * 32, 16, 1) == 16     # drafting each alone it falls behind: all of them
    assert _hold_size(32, 720, 200, [21] * 2, 16, 16) == 4        # 16 at once with time to spare: down to 4 at once
    assert _hold_size(32, 715, 140, [16.6] * 8, 16, 4) == 4       # in fours it keeps up: so it stays
    assert _hold_size(32, 732, 7, [18] * 13, 16, 4) == 4          # and does with hardly a wait (s28: 1%)
    assert _hold_size(32, 32 * 25.4, 60, [16.4] * 16, 16, 2) == 2  # in pairs on an 812 ms ring it keeps up
    assert _hold_size(32, 32 * 25.4, 300, [16] * 32, 16, 1) == 1  # a ring it waits for: none held
    assert _hold_size(64, 64 * 14.7, 0, [21] * 4, 16, 16) == 16   # behind even at 16: all of them
    assert _hold_size(16, 1000, 0, [], 16, 4) == 0                # no draft timed: no change
    assert _hold_size(16, 16 * 30, 20, [16] * 16, 12, 1) == 2 and _hold_size(64, 64 * 14.7, 0, [21] * 4, 12, 12) == 12


def test_a_pass_of_several_requests_comes_piece_by_piece_and_runs_one_request_after_another():
    """Three requests' trees of 6 rows, 5 of them sent, in pieces of 2 (the last 1): each piece holds every request's
    rows of it, as a run sends it; a run takes every request's first rows, one request after another, as SGLang lays a
    batch out; and the whole pass is that again, the rows not sent as zeros. With each request's own rows sent (4, 1
    and 5), the rows past them are left out of the pieces and run as zeros. One request: rows as they are."""
    from p2p.route import _Lay
    from p2p.stream import firsts
    reqs, n, bounds = 3, 6, [2, 4, 5]
    rows = torch.arange(reqs * n * 2, dtype=torch.float32).view(reqs * n, 2) + 1   # one request after another
    run = lambda end: firsts(rows, reqs, end)                                       # what a run up to end makes
    for sizes in (None, (4, 1, 5)):
        lay, kept = _Lay(reqs, bounds, sizes), rows.view(reqs, n, 2).clone()
        kept[:, 5:] = 0
        for i, size in enumerate(sizes or ()):
            kept[i, size:] = 0
        pieces = [lay.new(run(b), b, a, b) for a, b in zip([0] + bounds, bounds)]
        come = torch.cat(pieces + ([torch.zeros(1, 2)] if sizes else []))          # as a rank keeps them
        assert sizes is None or come.shape[0] == lay.buffer(n) == 4 + 1 + 5 + 1
        sent = [i for i, size in enumerate(sizes or [n] * reqs) if size > 2]
        assert torch.equal(come[lay.span(2, 4)], kept[sent, 2:4].reshape(-1, 2)) and lay.sent(2, 4)
        for end in bounds:
            assert torch.equal(lay.upto(come, end), firsts(kept.view(-1, 2), reqs, end))
        assert torch.equal(lay.ordered(come, n), kept.view(-1, 2))
    one = _Lay(1, [2, 4, 6])
    assert torch.equal(one.upto(rows, 4), rows[:4]) and one.ordered(rows, 6) is rows and one.new(rows, 6, 2, 4).shape[0] == 2
    short = _Lay(1, [2, 4, 6], (3,))
    assert torch.equal(short.upto(rows, 4), torch.cat([rows[:3], torch.zeros(1, 2)])) and not short.sent(4, 6)


# On four GPUs.

def _wait(path: str) -> str:
    for _ in range(600):
        if os.path.exists(path):
            return path
        time.sleep(0.1)
    raise TimeoutError(path)


def _hidden(m, items: list, plan, tmp: str, tag: str) -> dict:
    """The final hidden states per solution token, teacher forced under a plan, one request at a time."""
    path = f"{tmp}/{tag}.pt"
    m.rpc("p2p_plan", plan=plan)
    # the first prompt goes whole between ranks (prompts._layout): unforced, so it is neither scored nor kept
    m.engine.generate(input_ids=[[1000, 1001]], sampling_params={"temperature": 0, "max_new_tokens": 1})
    m.rpc("p2p_record", on=True)
    for r in items:
        m.force([{**r, "id": f"{tag}/{r['id']}"}])
    m.rpc("p2p_record", on=False)
    m.rpc("p2p_save_reference", path=path)
    return {k.split("/")[1]: v.float() for k, v in torch.load(_wait(path)).items() if k.startswith(tag + "/")}


CASES = {"qwen3": ("qwen3", GROUPS, "2", ""), "qwen3_5": ("qwen3_5", GROUPS, "2", ""),   # copies layer 2
         "qwen3_5 attention copy": ("qwen3_5", [[0, 1], [3, 4], [6, 7]], "3", ""),        # copies layer 3
         "qwen3 first pair": ("qwen3", GROUPS, "0", "4"),       # copies layer 0: the head embeds for both members
         "qwen3_5 first pair": ("qwen3_5", GROUPS, "0", "4"),
         "gemma4 first pair": ("gemma4", GROUPS, "0", "4"),      # a sliding-window copy; Gemma scales its embedding
         "gemma4 full attention copy": ("gemma4", [[0, 1], [3, 4], [6, 7]], "3", ""),
         "qwen3_5_moe": ("qwen3_5_moe", GROUPS, "2", ""),         # routed experts in the copy, every one used per token
         "qwen3_5_moe first pair": ("qwen3_5_moe", GROUPS, "0", "4")}


@pytest.fixture(scope="module", params=list(CASES))
def runs(request, tmp_path_factory):
    """"one": {"exact", "full", "pruned"} and "routed": {"exact", "full"}: hidden states per request; "prepared":
    {"dense", "compact"}: under the pruned plan, with its replica prepared ahead of time (p2p.prepare) and expanded or
    kept compact; "held": {form: {rank: {"layers": {layer: {"zero", "bytes"}}, "embedding": bytes}}} under those;
    "copied": the copied layer; "exact", "replica": the ranks holding it exact and as the replica."""
    if torch.cuda.device_count() < 4:
        pytest.skip("needs four GPUs")
    from test_sglang import _checkpoint, _plan
    from p2p import prepare
    from p2p.engine import Model
    (kind, groups, spread, split), tmp = CASES[request.param], str(tmp_path_factory.mktemp("route"))
    path = _checkpoint(kind)
    rng = random.Random(0)
    token = lambda: rng.randrange(1000, 100000)
    items = [{"id": i, "prompt": [token() for _ in range(8 + 5 * i)], "sol": [token() for _ in range(16 + 3 * i)]}
             for i in range(4)]
    plans = {"exact": None, "full": _plan(groups), "pruned": _plan(groups, keep=33)}
    json.dump(plans["full"], open(f"{tmp}/plan.json", "w"))
    json.dump(plans["pruned"], open(f"{tmp}/pruned.json", "w"))
    args = dict(tp=1, batch=4, max_total_tokens=8192, skip_server_warmup=True, dtype="float16")
    out = {"prepared": {}, "held": {}}
    m = Model(path, **args)
    try:
        m.calibrate([[token() for _ in range(64)] for _ in range(8)], f"{tmp}/calib.pt")
        out["one"] = {name: _hidden(m, items, p, tmp, f"one_{name}") for name, p in plans.items()}
    finally:
        m.close()
    prepare.replicas(SimpleNamespace(model=path, plan=f"{tmp}/pruned.json", calib=f"{tmp}/calib.pt", out=f"{tmp}/replicas",
                                     layers=[int(spread)], dtype="float16", mem_fraction=0.5))
    env = {"P2P_PP_SPREAD": spread, "P2P_PP_SPLIT": split, "P2P_PP_PLAN": f"{tmp}/plan.json",
           "P2P_PP_STREAM": "0"}                   # forced passes of one token: whole
    for form in ("", "dense", "compact"):
        replicas = {"P2P_PP_REPLICAS": f"{tmp}/replicas", "P2P_PP_REPLICA_FORM": form, "P2P_PP_PLAN": f"{tmp}/pruned.json",
                    "P2P_PP_CALIB": f"{tmp}/calib.pt"} if form else {}     # a deployment's plan is its replicas' plan
        with mock.patch.dict(os.environ, env | replicas):
            m = Model(path, pp_size=4, **args)
            try:
                m.rpc("p2p_load_calibration", path=f"{tmp}/calib.pt")       # for the groups stages run whole
                if not form:
                    out["routed"] = {name: _hidden(m, items, plans[name], tmp, f"routed_{name}") for name in ("exact", "full")}
                    continue
                out["prepared"][form] = _hidden(m, items, plans["pruned"], tmp, f"prepared_{form}")
                os.makedirs(f"{tmp}/held_{form}")
                m.rpc("p2p_held", path=f"{tmp}/held_{form}")
                out["held"][form] = {i: json.load(open(_wait(f"{tmp}/held_{form}/pp{i}.json"))) for i in range(4)}
            finally:
                m.close()
    ranks = layout(groups, spread, 8, split)
    exact, replica = (next(i for i in range(4) if partners(ranks, i)[j] is not None) for j in (0, 1))
    return SimpleNamespace(**out, copied=int(spread), exact=exact, replica=replica)


def _diff(a: dict, b: dict, at=slice(None)) -> float:
    assert a.keys() == b.keys()
    return max((a[k][at] - b[k][at]).abs().max().item() for k in a)


def test_the_exact_model_matches_one_gpu(runs):
    assert _diff(runs.routed["exact"], runs.one["exact"]) == 0


def test_full_copies_match_one_gpu_within_rounding(runs):
    """Under a plan a prompt goes between ranks as one tensor (route._one_tensor): the next layer's norm reads the sum
    rounded to the model's dtype, a rounding step on some values, far less than pruning changes."""
    err, pruning = _err(runs.routed["full"], runs.one["full"]), _err(runs.one["pruned"], runs.one["full"])
    print(f"\nfull copies against one GPU: {err:.6f}; pruning's own change: {pruning:.4f}")
    assert err < 0.02 * pruning


def test_prepared_replicas_expanded_match_one_gpu(runs):
    """Pruned ahead of time from the checkpoint, they are the replicas pruned on one GPU, weight for weight: off by
    the prompts' rounding (as full copies are) only."""
    err, full = _err(runs.prepared["dense"], runs.one["pruned"]), _err(runs.routed["full"], runs.one["full"])
    print(f"\nprepared replicas against one GPU: {err:.6f}; full copies': {full:.6f}")
    assert err < 3 * full + 1e-4
    assert _diff(runs.prepared["dense"], runs.one["full"]) > 0      # pruning changed something


def test_the_replicas_rank_holds_the_copied_layer_only_pruned(runs):
    held = {(rank, int(layer)): x["zero"] for rank, h in runs.held["dense"].items() for layer, x in h["layers"].items()}
    assert held[runs.replica, runs.copied] > 0.6                # the last member's rank: keep 33
    assert all(zero < 0.01 for (rank, layer), zero in held.items() if (rank, layer) != (runs.replica, runs.copied))


def test_only_the_head_holds_the_embedding(runs):
    assert [runs.held["compact"][i]["embedding"] > 0 for i in range(4)] == [False, False, False, True]


def _err(a: dict, b: dict) -> float:
    return max(((a[k] - b[k]).norm() / b[k].norm()).item() for k in b)


def test_compact_replicas_match_one_gpu_within_rounding(runs):
    """The compact kernel rounds differently: far less than pruning itself changes, on one GPU."""
    err, pruning = _err(runs.prepared["compact"], runs.one["pruned"]), _err(runs.one["pruned"], runs.one["full"])
    print(f"\ncompact against one GPU: {err:.4f}; pruning's own change: {pruning:.4f}")
    assert 0 < err < 0.1 * pruning


def test_a_compact_replica_costs_about_its_size(runs):
    exact = runs.held["compact"][runs.exact]["layers"][str(runs.copied)]["bytes"]
    replica = runs.held["compact"][runs.replica]["layers"][str(runs.copied)]["bytes"]     # compact, keep 33
    assert replica < 0.6 * exact


def test_the_replicas_rank_makes_each_passs_update_itself(runs):
    """On passes nothing goes from the copied layer's rank to the replica's, which makes each pass's update from the
    copied layer's state rows: only prefills' updates are sent (4 requests at most, in one batch or more, and the
    first prompt, _hidden)."""
    exact, replica = runs.held["compact"][runs.exact], runs.held["compact"][runs.replica]
    assert replica["updates"]["made"] > 0 and exact["updates"]["made"] == 0
    assert 0 < exact["updates"]["sent"] <= 5 and replica["updates"]["sent"] == 0
    assert replica["state_rows"] > 0 and exact["state_rows"] == 0
    assert replica["state_rows"] < 0.5 * exact["layers"][str(runs.copied)]["bytes"]
    # what the K/V or state come from, the same on both ranks: an attention layer's k, v, not q; a linear-attention
    # layer's q, k, v, not z, which SGLang hands its call but only gates the output with
    blocks = replica["state_blocks"]
    assert blocks and blocks == exact["state_blocks"]
    assert all(0 not in b for p, b in blocks.items() if p.endswith("qkv_proj"))
    assert all(b == [0, 1, 2] for p, b in blocks.items() if p.endswith("in_proj_qkvz"))


def test_the_replicas_rank_never_holds_the_copied_layer_whole(runs):
    """It builds, loads and post-processes the copied layer's projections on the CPU, as its compact replica replaces
    them, so they never reach the GPU: the most of its weights there while loading is what they are after, but for
    SGLang's own passing needs (a fixed 256 MiB here, far more than these tiny layers)."""
    exact, replica = runs.held["compact"][runs.exact], runs.held["compact"][runs.replica]
    loaded, layer = replica["loaded"], exact["layers"][str(runs.copied)]["bytes"]
    print(f"\nthe copied layer: {layer} bytes exact, {loaded['on_cpu']} loaded on the CPU on the replica's rank; beyond "
          f"what that rank holds after loading, {loaded['peak'] - loaded['after']} bytes at most while loading, and "
          f"{exact['loaded']['peak'] - exact['loaded']['after']} on the copied layer's rank")
    assert loaded["on_cpu"] >= 0.9 * layer and exact["loaded"]["on_cpu"] == 0


def _const(**kw) -> dict:
    """P2P_PP_CONST for route's constants at a tiny scale."""
    return {"P2P_PP_CONST": ";".join(f"{k}={v!r}" for k, v in kw.items())} if kw else {}


@pytest.mark.parametrize("draft", ["chain", "tree", "chain streamed", "chain fewer"])
def test_drafting_gives_one_gpus_tokens(tmp_path, draft):
    """Tiny Qwen3.5 drafting 3 with its MTP layer, under a full copy of layer 0 and a prepared pruned one: verify
    passes go step to step too, and the copy keeps its own K/V and state only within a pass. A chain, a tree (2
    candidates a step, 6 tokens a pass, in bfloat16 as SGLang's tree kernel needs), chains streamed in pieces, sent from
    the head's draft graphs as trees are, and sending 2 rows a request (P2P_PP_ROWS), the rest of the ring's window run
    on zeros and never committed. Prompts go apart (P2P_PP_PROMPT_SUM=0), so one GPU's tokens bit for bit."""
    tree, fewer = draft == "tree", draft.endswith("fewer")
    streamed = "streamed" in draft or fewer     # P2P_PP_ROWS takes the rows of passes sent from the draft
    if torch.cuda.device_count() < 4:
        pytest.skip("needs four GPUs")
    from test_sglang import _plan
    from test_spec import _with_mtp
    from p2p import prepare
    from p2p.engine import Model, speculative
    path, plans = _with_mtp(), {"full": _plan(GROUPS), "pruned": _plan(GROUPS, keep=33)}
    json.dump(plans["full"], open(f"{tmp_path}/plan.json", "w"))
    json.dump(plans["pruned"], open(f"{tmp_path}/pruned.json", "w"))
    rng = random.Random(0)
    windows = [[rng.randrange(1000, 100000) for _ in range(64)] for _ in range(8)]
    prompts = [[rng.randrange(1000, 20000) for _ in range(8 + 5 * i)] for i in range(4)]
    params = [{"temperature": 0, "max_new_tokens": 12 + 4 * i, "ignore_eos": True} for i in range(4)]
    dtype = "bfloat16" if tree else "float16"
    args = dict(tp=1, batch=4, max_total_tokens=8192, skip_server_warmup=True, dtype=dtype,
                **speculative(path, "mtp", 3, topk=2 if tree else 1, tokens=6 if tree else 0))
    env = {"P2P_PP_SPREAD": "0", "P2P_PP_SPLIT": "4", "P2P_PP_PLAN": f"{tmp_path}/plan.json",
           "SGLANG_ENABLE_PP_SPEC": "1", "P2P_PP_PROMPT_SUM": "0", "P2P_PP_STREAM": "1,2" if streamed else "0",
           **({"P2P_PP_ROWS": "2"} if fewer else {})}
    ready = lambda form: env | {"P2P_PP_REPLICAS": f"{tmp_path}/replicas", "P2P_PP_REPLICA_FORM": form,
                                "P2P_PP_PLAN": f"{tmp_path}/pruned.json", "P2P_PP_CALIB": f"{tmp_path}/calib.pt"}
    ids = {}
    for name, extra, patch, kinds in [("one", {}, {}, ("full", "pruned")), ("routed", {"pp_size": 4}, env, ("full",)),
                                      ("dense", {"pp_size": 4}, ready("dense"), ("pruned",)),
                                      ("compact", {"pp_size": 4}, ready("compact"), ("pruned",))]:
        with mock.patch.dict(os.environ, patch):
            m = Model(path, **args, **extra)
            try:
                if name == "one":
                    m.calibrate(windows, f"{tmp_path}/calib.pt")
                m.rpc("p2p_load_calibration", path=f"{tmp_path}/calib.pt")
                for kind in kinds:
                    m.rpc("p2p_plan", plan=plans[kind])
                    ids[name, kind] = [m.engine.generate(input_ids=[x], sampling_params=y)[0]["output_ids"]
                                       for x, y in zip(prompts, params)]
                if name != "one":
                    os.makedirs(f"{tmp_path}/held_{name}")
                    m.rpc("p2p_held", path=f"{tmp_path}/held_{name}")
                    held = [json.load(open(_wait(f"{tmp_path}/held_{name}/pp{i}.json"))) for i in range(4)]
                    assert [h["scratch_rows"] for h in held] == [1] * 4, held      # one launch's scratch rows
                    # verified a request at a time, the ranks but the head hold one request's rows for all their linear
                    # layers (the replica's rank: its own and the copy's)
                    sets = [h["scratch_sets"] for h in held[:-1] if h["scratch_sets"] is not None]
                    assert sets and set(sets) == {1}, held
                    # rank 0 holds linear attention only: FlashInfer's buffers given back; never on the head
                    assert held[0]["idle_freed"] > 0 and held[-1]["idle_freed"] == 0, [h["idle_freed"] for h in held]
                    # a full-attention rank other than the head: FlashInfer's workspace cut to what its plans can use
                    assert any(h["workspace_sized"] for h in held[:-1]), [h["workspace_sized"] for h in held]
                    # SGLang's K/V move after a tree's verify in launches that spill no more than NCCL's kernels
                    moves = [x for h in held for x in h["spills"] if x[0] == "copy_all_layer_kv_cache_tiled"]
                    assert all(local <= 1520 for _, _, local in moves), moves
                    if streamed:                # each pass left from the head's draft
                        assert held[-1]["pieces"]["trees"] > 0, held[-1]["pieces"]
                    if fewer:                   # the head sent fewer rows than the chain's 4
                        sent = held[-1]["pieces"]
                        print(f"\n{name}: {sent['tree_rows'] / sent['trees']:.2f} rows a request-pass sent")
                        assert 1 < sent["tree_rows"] / sent["trees"] < 3.5, sent
            finally:
                m.close()
        if name == "one":
            prepare.replicas(SimpleNamespace(model=path, plan=f"{tmp_path}/pruned.json", calib=f"{tmp_path}/calib.pt",
                                             out=f"{tmp_path}/replicas", layers=[0], dtype=dtype, mem_fraction=0.5))
    assert ids["routed", "full"] == ids["one", "full"]
    assert ids["dense", "pruned"] == ids["one", "pruned"]
    assert ids["one", "pruned"] != ids["one", "full"]
    # A compact replica rounds differently, so greedy tokens may part ways; they must all be there.
    assert [len(x) for x in ids["compact", "pruned"]] == [len(x) for x in ids["one", "pruned"]]
    agree = [next((j for j, (u, v) in enumerate(zip(x, y)) if u != v), len(x))
             for x, y in zip(ids["compact", "pruned"], ids["one", "pruned"])]
    print(f"\ndrafting with compact replicas: tokens agreeing with one GPU before they part: {agree} of "
          f"{[len(x) for x in ids['one', 'pruned']]}")


@pytest.mark.parametrize("groups,spread,split", [(GROUPS, "0", "4"), (GROUPS, "2", ""), ([[0, 1]], "0", "3"),
                                                 ([[0, 1]], "0", "4")],
                         ids=["first pair", "pair 2", "plain layer", "several plain steps"])
def test_streamed_passes_give_one_gpus_tokens(tmp_path, groups, spread, split):
    """Verify passes streamed in pieces (P2P_PP_STREAM): tiny Qwen3.5 drafting a tree with its MTP layer, a full copy
    spread, on four layouts (a pair's members, a group whole, a plain layer, a rank of several steps). In pieces of 2,
    with the head's early stop and without, one GPU's tokens exactly. With the root in a piece of its own it takes
    cuBLAS's one-row matmuls, which round otherwise, so its tokens may part and only their number is checked. The same
    tokens (first pair) drafting over half the vocabulary only. Prompts go apart (P2P_PP_PROMPT_SUM=0), so bit for
    bit."""
    if torch.cuda.device_count() < 4:
        pytest.skip("needs four GPUs")
    from test_sglang import _plan
    from test_spec import _with_mtp
    from p2p.engine import Model, speculative
    path, plan = _with_mtp(), _plan(groups)
    json.dump(plan, open(f"{tmp_path}/plan.json", "w"))
    torch.save(list(range(0, 100000, 2)), f"{tmp_path}/map.pt")          # half the vocabulary to draft over
    rng = random.Random(0)
    windows = [[rng.randrange(1000, 100000) for _ in range(64)] for _ in range(8)]
    prompts = [[rng.randrange(1000, 20000) for _ in range(8 + 5 * i)] for i in range(4)]
    params = [{"temperature": 0, "max_new_tokens": 12 + 4 * i, "ignore_eos": True} for i in range(4)]
    args = dict(tp=1, batch=4, max_total_tokens=8192, skip_server_warmup=True, dtype="bfloat16",
                **speculative(path, "mtp", 3, topk=2, tokens=6))
    env = {"P2P_PP_SPREAD": spread, "P2P_PP_SPLIT": split, "P2P_PP_PLAN": f"{tmp_path}/plan.json",
           "SGLANG_ENABLE_PP_SPEC": "1", "P2P_PP_PROMPT_SUM": "0"}
    ids, pieces = {}, {}
    for name, extra, patch in [("one", {}, {}), ("2", {"pp_size": 4}, env | {"P2P_PP_STREAM": "2"}),
                               ("late", {"pp_size": 4}, env | {"P2P_PP_STREAM": "2", "P2P_PP_EARLY": "0"}),
                               ("1", {"pp_size": 4}, env | {"P2P_PP_STREAM": "1,2"})] + (
            [("mapped", {"pp_size": 4, **speculative(path, "mtp", 3, topk=2, tokens=6, token_map=f"{tmp_path}/map.pt")},
              env | {"P2P_PP_STREAM": "2"})] if groups == GROUPS and spread == "0" else []):
        with mock.patch.dict(os.environ, patch):
            m = Model(path, **(args | extra))
            try:
                if name == "one":
                    m.calibrate(windows, f"{tmp_path}/calib.pt")
                m.rpc("p2p_load_calibration", path=f"{tmp_path}/calib.pt")
                m.rpc("p2p_plan", plan=plan)
                ids[name] = [m.engine.generate(input_ids=[x], sampling_params=y)[0]["output_ids"]
                             for x, y in zip(prompts, params)]
                if name != "one":
                    os.makedirs(f"{tmp_path}/held_{name}")
                    m.rpc("p2p_held", path=f"{tmp_path}/held_{name}")
                    held = [json.load(open(_wait(f"{tmp_path}/held_{name}/pp{i}.json"))) for i in range(4)]
                    pieces[name] = [h["pieces"] for h in held]
                    assert [h["scratch_rows"] for h in held] == [1] * 4     # a microbatch of one request (4 / 4)
            finally:
                m.close()
    print(f"\npieces sent and received per rank: {pieces}")
    assert all(p["sent"] for p in pieces["2"]) and all(p["received"] for p in pieces["2"])   # the head's embedding too
    head, late = pieces["2"][3], pieces["late"][3]
    assert head["passes"] and head["rows"] < head["of"] and not late.get("passes")       # the head stopped early
    assert ids["2"] == ids["one"] and ids["late"] == ids["one"] and ids.get("mapped", ids["one"]) == ids["one"]
    assert [len(x) for x in ids["1"]] == [len(x) for x in ids["one"]]
    agree = [next((j for j, (u, v) in enumerate(zip(x, y)) if u != v), len(x)) for x, y in zip(ids["1"], ids["one"])]
    print(f"the root alone, then pieces of 2: tokens agreeing with one GPU before they part: {agree} of "
          f"{[len(x) for x in ids['one']]}")


def test_requests_at_once_keep_their_tokens(tmp_path):
    """Several requests at once, each on passes of its own (SGLang's microbatches of one request): tiny Qwen3.5 drafting
    a tree, the first pair spread, in pieces of 2, over sockets as between machines. With prompts sent apart
    (P2P_PP_PROMPT_SUM=0), every request gives the tokens it gives alone on one GPU: the tree sent whole with the head
    waiting for every row (tiny drafts are never accepted, so with the early stop only the root would count), two at a
    time; eight at once with the head holding drafts to draft several together (HOLD_ALL); passes of 4 rows a request
    on average (P2P_PP_ROWS), each request's own as many as its draft is worth; over the coded network (p2p.net); and
    with a rank taking the head's outputs from another, which passes them on (RELAY). With prompts going round whole
    outside SGLang's loop (P2P_PP_OVERTAKE, 3 at once, so some wait for a slot and slots are used again): one GPU's
    tokens, each request going straight into decode with its first token sampled once its prompt was back, streamed, its
    prefill a copy of what each rank made of its prompt; the replica's rank making the copied layer's K/V or state for
    each prompt itself (made), or taking it sent (sent, or by bytes). In pieces as one tensor, rounded, several prompts'
    pieces a forward (OOB_BATCH), and a first piece of 4 rows then 16s over the coded network: all there. Passes of
    four requests each (SGLang's microbatches of 4), streamed with the early stop and without, and of 4 rows a request:
    a piece of four rounds otherwise than their whole pass, so tokens may part from the same passes run whole; they
    must all be there. Passes of two, drafted alone or held: as many trees for the same tokens. Requests let in on a
    microbatch of their own (P2P_PP_PAIR=own) or joining another's (join: their first passes composed). Prompts kept
    for later ones that begin with them (P2P_PP_PREFIX). No rank compiles again, for a streamed pass or its commit, a
    Triton kernel that its first pass of as many requests compiled (route._compiled)."""
    if torch.cuda.device_count() < 4:
        pytest.skip("needs four GPUs")
    import asyncio
    from test_sglang import _plan
    from test_spec import _with_mtp
    from p2p import net
    from p2p.engine import Model, speculative
    path, plan = _with_mtp(), _plan(GROUPS)
    json.dump(plan, open(f"{tmp_path}/plan.json", "w"))
    rng = random.Random(0)
    windows = [[rng.randrange(1000, 100000) for _ in range(64)] for _ in range(8)]
    prompts = [[rng.randrange(1000, 20000) for _ in range(8 + 5 * i)] for i in range(8)]
    params = [{"temperature": 0, "max_new_tokens": 12 + 4 * i, "ignore_eos": True} for i in range(8)]
    long = {"temperature": 0, "max_new_tokens": 96, "ignore_eos": True}
    args = dict(tp=1, batch=8, max_total_tokens=8192, skip_server_warmup=True, dtype="bfloat16",
                **speculative(path, "mtp", 3, topk=2, tokens=6))
    routed, grouped = {"pp_size": 4, "pp_max_micro_batch_size": 1}, {"pp_size": 4, "pp_max_micro_batch_size": 4}
    paired = {"pp_size": 4, "pp_max_micro_batch_size": 2}
    env = {"P2P_PP_SPREAD": "0", "P2P_PP_SPLIT": "4", "P2P_PP_PLAN": f"{tmp_path}/plan.json",
           "SGLANG_ENABLE_PP_SPEC": "1", "P2P_PP_STREAM": "2", "NCCL_P2P_DISABLE": "1", "NCCL_SHM_DISABLE": "1",
           "NCCL_IB_DISABLE": "1", "NCCL_NET": "Socket", "NCCL_SOCKET_IFNAME": "lo", "P2P_PP_PROMPT_SUM": "0"}
    eight, summed, coded = {"P2P_PP_MICROBATCHES": "8"}, {"P2P_PP_PROMPT_SUM": "1"}, net.env() | {"P2P_PP_MBPS": "1000"}
    tiny = dict(OOB_TOKENS=64, OOB_BATCH=1, PROMPT_PIECE=())    # prompts round outside SGLang's loop, whole, a forward
                                                                # each: as one GPU
    taken = lambda **kw: {"P2P_PP_OVERTAKE": "3"} | _const(**tiny | kw)
    ids, held, scratch, relayed, late, oob = {}, {}, {}, {}, {}, {}
    shown = dict.fromkeys(("overtaken", "overtaken eight", "overtaken own", "overtaken join"))     # streamed
    for name, extra, patch in [("one", {}, {}), ("whole", routed, env | {"P2P_PP_EARLY": "0"}),   # every row counts
                               ("summed", routed, env | {"P2P_PP_EARLY": "0"} | summed),
                               ("eight", routed, env | eight | _const(HOLD_ALL=True)),
                               ("fewer", routed, env | eight | {"P2P_PP_EARLY": "0", "P2P_PP_ROWS": "4"}),
                               ("coded", routed, env | eight | net.env()),
                               ("relayed", routed, env | eight | _const(NEAR=0, RELAY=1)),
                               ("overtaken", routed, env | {"P2P_PP_EARLY": "0"} | taken(PROMPT_STATE="sent")),
                               ("overtaken eight", routed, env | eight | coded | taken(HOLD_ALL=True)),
                               ("overtaken pieces", routed, env | eight | summed | taken(PROMPT_PIECE=(16,), OOB_BATCH=16)),
                               ("overtaken small first", routed, env | eight | coded | summed
                                | taken(PROMPT_PIECE=(4, 16), OOB_BATCH=16)),
                               ("groups whole", grouped, env | {"P2P_PP_STREAM": "0"}),
                               ("groups", grouped, env), ("groups late", grouped, env | {"P2P_PP_EARLY": "0"}),
                               ("groups fewer", grouped, env | {"P2P_PP_EARLY": "0", "P2P_PP_ROWS": "4"}),
                               ("groups sized", grouped, env | {"P2P_PP_ROWS": "4"}),     # learned: stops early
                               ("overtaken own", paired, env | eight | {"P2P_PP_PAIR": "own"} | taken(PROMPT_STATE="made")),
                               ("overtaken join", paired, env | eight | {"P2P_PP_PAIR": "join"} | taken()),
                               ("overtaken kept", routed, env | {"P2P_PP_EARLY": "0", "P2P_PP_PREFIX": "8"}
                                | taken(PREFIX_TOKENS=512, PREFIX_BACK=2, PREFIX_MIN=1)),
                               ("pairs", paired, env | {"P2P_PP_MICROBATCHES": "4"} | _const(DRAFT_BATCH=1)),
                               ("pairs held", paired, env | {"P2P_PP_MICROBATCHES": "4"} | _const(HOLD_ALL=True))]:
        with mock.patch.dict(os.environ, patch):
            m = Model(path, **args, **extra)
            try:
                if name == "one":
                    m.calibrate(windows, f"{tmp_path}/calib.pt")
                m.rpc("p2p_load_calibration", path=f"{tmp_path}/calib.pt")
                m.rpc("p2p_plan", plan=plan)
                tokens = lambda outs: [o["output_ids"] for o in outs]
                if name == "one":
                    ids[name] = [m.engine.generate(input_ids=[x], sampling_params=y)[0]["output_ids"]
                                 for x, y in zip([*prompts, prompts[3]], [*params, long])]
                    continue
                # the first prompt goes round in the loop (prompts.settle): the same one in every variant
                m.engine.generate(input_ids=[[1000, 1001]], sampling_params={"temperature": 0, "max_new_tokens": 1})

                async def streamed(x, y):
                    async for out in await m.engine.async_generate(input_ids=x, sampling_params=y, stream=True):
                        pass
                    return out

                async def every():
                    return await asyncio.gather(*(streamed(x, y) for x, y in zip(prompts, params)))
                ids[name] = tokens(m.engine.generate(input_ids=prompts, sampling_params=params) if name not in shown
                                   else m.engine.loop.run_until_complete(every()))
                os.makedirs(f"{tmp_path}/held_{name}")
                m.rpc("p2p_held", path=f"{tmp_path}/held_{name}")
                each = [json.load(open(_wait(f"{tmp_path}/held_{name}/pp{r}.json"))) for r in range(4)]
                head, pieces = each[3], each[3]["pieces"]
                scratch[name], scratch[name, 0] = head["scratch_rows"], each[0]["scratch_rows"]
                relayed[name] = each[0]["pieces"].get("relayed", 0)
                late[name] = [e["pieces"].get("late", 0) for e in each]
                oob[name] = [tuple(e["pieces"].get(k, 0) for k in ("oob_sent", "oob_runs", "oob_copied", "oob_admitted",
                                                                   "oob_prefills", "oob_batches", "oob_made",
                                                                   "oob_stated")) for e in each]
                if name in shown:
                    shown[name] = tuple(pieces.get(k, 0) for k in ("oob_firsts", "shown", "own", "composed"))
                held[name] = pieces.get("held", 0), pieces.get("passes", 0), pieces.get("trees", 0), head["learned"], \
                    pieces.get("tree_rows", 0) / max(pieces.get("trees", 0), 1), pieces.get("composed", 0)

                async def later():          # the second arrives while the first runs
                    first = asyncio.ensure_future(m.engine.async_generate(input_ids=prompts[3], sampling_params=long))
                    await asyncio.sleep(0.3)
                    return [await m.engine.async_generate(input_ids=prompts[0], sampling_params=params[0]), await first]
                ids[name] += tokens(m.engine.loop.run_until_complete(later()))
                if name == "overtaken kept":        # the later two began with prompts kept: their own, earlier
                    os.makedirs(f"{tmp_path}/held_{name} later")
                    m.rpc("p2p_held", path=f"{tmp_path}/held_{name} later")
                    pc = [json.load(open(_wait(f"{tmp_path}/held_{name} later/pp{r}.json")))["pieces"] for r in range(4)]
                    kept = [tuple(p.get(k, 0) for k in ("pc_kept", "pc_hits", "pc_hit_tokens")) for p in pc]
            finally:
                m.close()
    print(f"\npasses the head drafted with others', ran in pieces, trees, learned from, rows a tree: {held}")
    print(f"kernels compiled again for streamed passes past each rank's first of as many requests: {late}")
    one = ids["one"][:8] + [ids["one"][0], ids["one"][8]]     # as every variant's: eight, then the two later ones
    assert ids["whole"] == one                                # prompts sent apart: one GPU's tokens
    for name in ("eight", "fewer", "coded", "relayed"):
        assert ids[name] == ids["whole"], name
    assert held["eight"][0] and held["pairs held"][0] and not held["pairs"][0], held   # drafts held and drafted together
    assert held["pairs held"][2] <= 1.1 * held["pairs"][2], held                        # each pair's own trees still
    # linear attention's verify scratch holds one launch's requests on the head (a microbatch's); one request's on the
    # other ranks, whose verify runs a request at a time
    assert scratch["eight"] == 1 and scratch["groups"] == 4 and scratch["groups whole", 0] == 1, scratch
    # each request's own rows, as many as its draft is worth: 4 a request on average, learned from passes that stop early
    assert all(1 < held[x][4] < 6 for x in ("fewer", "groups fewer", "groups sized")) and held["groups sized"][3], \
        held                                            # (row values are learned from passes that stop early)
    assert relayed["relayed"] and not relayed["eight"], relayed     # rank 0 passed the head's outputs on (RELAY)
    assert [len(x) for x in ids["summed"]] == [len(x) for x in one]     # as one tensor: rounded, all there
    # prompts went round outside SGLang's loop: the head sent each request's (but the first's, which went in the loop),
    # every rank ran each, and each prefill copied it (ranks) or ran on its rows come back (the head); none otherwise
    print(f"prompts round outside the loop (sent, pieces run, prefills copied, let in, prefills on rows come back, "
          f"forwards, made, states taken) per rank: {oob}")
    made = [k for k in oob if k.startswith("overtaken")]
    for name in made:                                               # the eight (counted before the later two)
        *ranks, (sent, _, _, admitted, prefills, *_) = oob[name]
        assert sent == admitted == 8, (name, oob[name])
        assert prefills == 8 or name == "overtaken join" and 4 <= prefills < 8, (name, oob[name])   # two in one's prefill
        assert all(not s and runs >= 8 and copied == prefills for s, runs, copied, *_ in ranks), (name, oob[name])
    for name in ("overtaken pieces", "overtaken small first"):      # several prompts' pieces a forward on some rank
        assert any(r[5] < r[1] for r in oob[name][:3]), (name, oob[name])
    assert all(r[5] == r[1] for r in oob["overtaken eight"][:3]), oob["overtaken eight"]
    # the replica's rank (1), and no other, took in the K/V or state of the layer it copies: made from every piece's
    # input (made), sent for every prompt (sent), or by bytes (auto: the state, ~9 KB, is fewer bytes than a prompt's
    # input, 1 KB a token, past ~10 tokens: the 8-token prompt made, the others sent)
    for name in made:
        mode = {"overtaken": "sent", "overtaken own": "made"}.get(name, "auto")
        took = [r[6] == r[1] and not r[7] if mode == "made" else r[7] == 8 and not r[6] if mode == "sent"
                else bool(r[6] and r[7]) for r in oob[name][:3]]
        assert took == [False, True, False], (name, mode, oob[name])
    assert not any(map(any, oob["whole"])), oob["whole"]
    # streamed: each request's first token went out ahead, and later ones as the head verified them; with two a
    # microbatch, requests had one each (own) or joined another's (join: their first passes composed)
    print(f"first tokens and passes' tokens sent ahead, own microbatches, composed passes: {shown}")
    for name, (firsts, sent, own, _) in shown.items():
        assert firsts and sent >= 8, (name, shown[name])
    assert shown["overtaken own"][2] == 8 and not shown["overtaken join"][2], shown
    assert shown["overtaken join"][3] > shown["overtaken own"][3], shown
    for name in ("overtaken", "overtaken eight", "overtaken own"):
        assert ids[name] == one, name                         # apart: one GPU's tokens
    # prompts kept (P2P_PP_PREFIX) by every rank, the eight; the later two each started from its own earlier one (all but
    # its last 2 tokens: 21 and 6), the rest of it gone round
    print(f"prompts kept per rank, and the head's that started from one, and their tokens not sent: {kept}")
    assert [k for k, _, _ in kept] == [8] * 4 and kept[-1][1:] == (2, 27), kept
    for name in ("overtaken kept", "overtaken join", "overtaken pieces", "overtaken small first", "pairs", "pairs held"):
        assert [len(x) for x in ids[name]] == [len(x) for x in one], name       # rounded otherwise: all there
    # passes of four went in pieces, as drafted (but run whole), and the head stopped early on them (but late)
    assert held["groups"][2] and not held["groups whole"][2], held
    assert held["groups"][1] and not held["groups late"][1] and not held["groups whole"][1], held
    for name in ("groups", "groups late", "groups fewer", "groups sized"):          # a piece of four rounds as other row counts do
        assert [len(x) for x in ids[name]] == [len(x) for x in ids["groups whole"]], name
    # every length and layout a streamed pass and its commit run was compiled by its rank's first pass of as many
    # requests (one compiled later stalls the ring while serving)
    assert not any(any(v) for v in late.values()), late
