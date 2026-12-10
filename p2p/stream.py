"""The tree arithmetic of streaming a verify pass in pieces (p2p.route, P2P_PP_STREAM).

SGLang lays a verify tree out parents first, so a pass's first b tokens are a tree of their own: piece k is SGLang's
verify of the first b_k tokens of each request's tree (subtree), whose rows past b_(k-1) are new. settled tells when
the rows so far decide a greedy pass. valued lays a tree out by how likely each row is to be accepted (learn, table:
from the passes so far), so that a request's pass can send only its likeliest rows.
p2p_stream_check (one GPU, for tests) compares every piece's rows with the whole pass's.
"""
from __future__ import annotations

import copy
import functools
import inspect
import json

import torch

from p2p import family


def pieces(n: int, sizes) -> list:
    """Where each piece of a pass of n tokens ends: pieces of `sizes` tokens (one size, or one per piece with the last
    repeated)."""
    sizes = [sizes] if isinstance(sizes, int) else list(sizes)
    out, at = [], 0
    while at < n:
        at = min(n, at + sizes[min(len(out), len(sizes) - 1)])
        out.append(at)
    return out


def settled(tokens: list, first_child: list, next_sibling: list, choice: list) -> tuple:
    """(the row a greedy pass's accepted branch ends at, or None; the row needed next), from the model's choice at the
    first len(choice) rows: the branch follows the child whose token is the choice, and ends where none is."""
    row = 0
    while row < len(choice):
        child = first_child[row]
        while child != -1 and tokens[child] != choice[row]:
            child = next_sibling[child]
        if child == -1:
            return row, row
        row = child
    return None, row


def branch(tokens: list, first_child: list, next_sibling: list, choice: list) -> list:
    """The rows of a greedy pass's accepted branch, the root first, as settled follows it through the rows chosen."""
    rows, row = [0], 0
    while row < len(choice):
        child = first_child[row]
        while child != -1 and tokens[child] != choice[row]:
            child = next_sibling[child]
        if child == -1:
            break
        rows.append(child)
        row = child
    return rows


QBINS = (0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.97, 0.99)   # the drafter's probability's bins (bench/pp/trees.py)
KEYS = 25 * (len(QBINS) + 1) * 4                                    # depth (to 24), its bin, rank among siblings (to 3)
_BINS = {}


def _bins(device):
    """QBINS on device, made once: copied from a list each call, the CPU would wait there for the stream (the draft)."""
    if device not in _BINS:
        _BINS[device] = torch.tensor(QBINS, device=device)
    return _BINS[device]


def valued(score_list, parent_list, index, table):
    """SGLang's trees (index: each request's drafted candidates it verifies; score_list and parent_list as
    organize_draft_results takes and makes them) laid out by value, best first: (index, each row's value, and of every
    row but the root its key, q and parent row, for learn). A candidate's value is the product along its path of how
    often one of its key is accepted when its parent is (table, -1 where none was seen: its own q); parents still come
    first, as a value never rises along a path."""
    b = index.shape[0]                      # a graph's buffers may hold more (padded) requests
    scores = torch.cat(score_list, dim=1).flatten(1)[:b].float()
    topk, j = score_list[0].shape[-1], torch.arange(scores.shape[1], device=scores.device)
    par = parent_list[:b, j // topk]        # candidate j's parent, -1 the root (SGLang's layout)
    q = scores / torch.where(par >= 0, scores.gather(1, par.clamp(min=0)), 1.0).clamp_min(1e-30)
    depth = torch.where(j < topk, 1, 2 + (j - topk) // (topk * topk)).clamp(max=24)
    bins = torch.bucketize(q, _bins(q.device), right=True)
    key = (depth * (len(QBINS) + 1) + bins) * 4 + (j % topk).clamp(max=3)
    f = table[key]
    s, p = torch.where(f >= 0, f, q).clamp(1e-30, 1.0).double().log(), par
    for _ in range(5):                      # each candidate's sum over its path, its reach doubled a round (to 32 deep)
        s = s + torch.where(p >= 0, s.gather(1, p.clamp(min=0)), 0.0)
        p = torch.where(p >= 0, p.gather(1, p.clamp(min=0)), p)
    s = s.gather(1, index)                  # a child after its parent at equal values (a q of 1 within rounding)
    order = torch.sort(-(s - 1e-9 * depth[index]), dim=1, stable=True).indices
    index, values = index.gather(1, order), s.gather(1, order).exp()    # float64: deep rows' values are tiny
    at = torch.full_like(scores, -1, dtype=torch.long).scatter_(
        1, index, torch.arange(1, index.shape[1] + 1, device=index.device).expand_as(index).contiguous())
    up = par.gather(1, index)
    parents = torch.where(up >= 0, at.gather(1, up.clamp(min=0)), 0)
    return index, values, key.gather(1, index), q.gather(1, index), parents


def learn(cal: list, keys: list, qs: list, parents: list, tokens: list, choice: list, branch: list) -> None:
    """What a greedy pass tells: each row whose parent is on its accepted branch is accepted when its token is the
    model's choice there, whether it was sent or not. cal: hits, seen and the sum of q per key; keys, qs, parents: of
    rows 1.. (valued); tokens: of every row; choice: the model's at the rows run."""
    hits, seen, qsum = cal
    on = set(branch)
    for m in range(1, len(tokens)):
        p = parents[m - 1]
        if p in on and p < len(choice):
            k = keys[m - 1]
            seen[k] += 1
            qsum[k] += qs[m - 1]
            hits[k] += tokens[m] == choice[p]


def table(cal: list) -> list:
    """How often a candidate of each key is accepted when its parent is, shrunk to the drafter's own q where seen
    rarely; -1 where never seen."""
    return [(h + 4 * qs / s) / (s + 4) if s else -1.0 for h, s, qs in zip(*cal)]


def cuts(fb, bounds: list):
    """For each piece end b of fb's verify trees (k requests), their links (next token, next sibling) with those past b
    dropped, as subtree takes them: (pieces, 2k, tokens), in one kernel for the pass. The plain copy of the piece ends
    holds the CPU until the side stream gets there, and so keeps it from planning a pass's pieces into buffers the last
    pass's copies still read (copied in stream order instead, a test pass hit an illegal address)."""
    info = fb.spec_info
    links = torch.cat([info.retrieve_next_token, info.retrieve_next_sibling])
    ends = torch.tensor(bounds, device=links.device).view(-1, 1, 1)
    return torch.where(links >= ends, -1, links)


def subtree(runner, fb, b: int, links=None, mask: bool = True):
    """The verify ForwardBatch of the first b tokens of each of fb's k trees (SGLang lays them out one request after
    another): tokens, positions, K/V writes (those columns of SGLang's write window), each tree mask's first rows
    (unless mask is False: no full attention reads it), and the links past them dropped (links: this end's, cuts)."""
    from sglang.srt.mem_cache.kv_loc_plan import TokenSpan
    info = fb.spec_info
    n, k = info.draft_token_num, fb.batch_size
    if b == n:
        return fb
    assert 0 < b < n and fb.kv_loc_cols is None, (k, b, n)
    sub = copy.copy(fb)
    sub.input_ids, sub.positions = firsts(fb.input_ids, k, b), firsts(fb.positions, k, b)
    if fb.mrope_positions is not None:
        m = fb.mrope_positions
        sub.mrope_positions = m[:, :b] if k == 1 else \
            m.view(m.shape[0], k, n)[:, :, :b].reshape(m.shape[0], k * b).contiguous()
    fb.kv_loc_plan.bind(sub, runner.kv_index_translator, cols=TokenSpan(0, b) if k == 1 else slice(0, b))
    cut = lambda links: torch.where(links[:, :b] >= b, -1, links[:, :b])
    s = sub.spec_info = copy.copy(info)
    s.draft_token, s.positions = firsts(info.draft_token, k, b), firsts(info.positions, k, b)
    s.custom_mask = _masks(info.custom_mask, fb.seq_lens_cpu.tolist(), n, b) if mask else None
    s.retrieve_index = info.retrieve_index[:, :b]           # rows of the whole batch: r * n + j, now r * b + j
    if k > 1:
        s.retrieve_index = s.retrieve_index - (n - b) * torch.arange(k, device=s.retrieve_index.device).view(k, 1)
    if links is None:
        s.retrieve_next_token, s.retrieve_next_sibling = cut(info.retrieve_next_token), cut(info.retrieve_next_sibling)
    else:
        s.retrieve_next_token, s.retrieve_next_sibling = links[:k, :b], links[k:, :b]
    s.draft_token_num = s.num_tokens_per_req = s.num_tokens_for_logprob_per_req = b
    if info.prepared_out_cache_loc is not None:
        s.prepared_out_cache_loc = firsts(info.prepared_out_cache_loc, k, b)
    return sub


def firsts(t, k: int, b: int):
    """The first b rows of each of k requests' n rows each, from their rows one request after another (contiguous, as
    kernels take them)."""
    return t[:b] if k == 1 else t.view(k, -1, *t.shape[1:])[:, :b].reshape(k * b, *t.shape[1:]).contiguous()


def _masks(mask, seqs: list, n: int, b: int):
    """The tree masks of each request's first b tokens: SGLang's are one after another, n x (seq + n) each."""
    out, at = [], 0
    for seq in seqs:
        out.append(mask[at: at + n * (seq + n)].view(n, seq + n)[:b, : seq + b].reshape(-1))
        at += n * (seq + n)
    return out[0] if len(out) == 1 else torch.cat(out)


def _rows(out):
    """The per-token tensors of a target forward's output: logits (and hidden states, if kept) on the last stage, the
    proxy tensors elsewhere."""
    if hasattr(out, "next_token_logits"):
        return {k: v for k, v in (("logits", out.next_token_logits), ("hidden", getattr(out, "hidden_states", None)))
                if v is not None}
    return dict(out.tensors)


class _Check:
    size = 0
    found = []          # per verify pass: per piece, {name: max |piece - whole| / max |whole|} over its new rows


def p2p_stream_check(self, size: int = 0, path: str = "") -> None:
    """Scheduler RPC: from now on run every verify pass in pieces of `size` tokens a request before running it
    whole (0: stop); path: write what was found."""
    if path:
        json.dump(_Check.found, open(path, "w"))
        return
    runner = self.tp_worker.model_runner
    model = runner.model
    if not hasattr(model, "_p2p_whole_forward"):
        model._p2p_whole_forward = original = model.forward

        @functools.wraps(original)
        def forward(*args, **kwargs):
            named = inspect.signature(original).bind(*args, **kwargs).arguments
            fb = named["forward_batch"]
            if not (_Check.size and fb.forward_mode.is_target_verify()):
                return original(*args, **kwargs)
            got, start, k, n = {}, 0, fb.batch_size, fb.spec_info.draft_token_num
            new = lambda v, end, a, b: v.view(k, end, *v.shape[1:])[:, a:b]     # every request's rows a..b
            for end in pieces(n, _Check.size):
                sub = subtree(runner, fb, end)
                runner.attn_backend.init_forward_metadata(sub)
                with family.restored_state(*family.layers(model)):
                    rows = _rows(original(**{**named, "input_ids": sub.input_ids, "positions": sub.positions,
                                             "forward_batch": sub}))
                got[start, end] = {key: new(v[:k * end], end, start, end).float().clone() for key, v in rows.items()}
                start = end
            runner.attn_backend.init_forward_metadata(fb)
            out = original(*args, **kwargs)
            whole = {key: v[:k * n] for key, v in _rows(out).items()}
            _Check.found.append([{key: ((v - new(whole[key], n, a, b).float()).abs().max() /
                                        new(whole[key], n, a, b).float().abs().max().clamp_min(1e-30)).item()
                                  for key, v in g.items()} | {"rows": [a, b], "requests": k}
                                 for (a, b), g in got.items()])
            return out
        model.forward = forward
    _Check.size, _Check.found = size, []
