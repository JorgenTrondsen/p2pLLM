"""SGLang hooks and RPC methods, loaded in every scheduler process through the `sglang.srt.plugins` entry point.

A plan's groups run in parallel inside SGLang's forward (install_groups). Requests with custom_params {"force": [token
ids]} are teacher forced. While a reference is being recorded their final hidden states are kept; otherwise each decode
step scores KL(reference || model) against them. Under SGLang's NGRAM speculative decoding (p2p scan/kl --draft-k),
forced requests draft their own solution instead, and every verify pass is scored and kept whole, as with a real drafter.
"""
from __future__ import annotations

import functools
import inspect
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F


class _State:
    scheduler = None
    logits_call = None         # the last LogitsProcessor call: (original, self, input_ids, hidden states, lm head, batch)
    reference = {}             # {rid: [final hidden state per solution token after the first]}
    recording = False
    scored = []                # per scored batch: (request ids, reference indices, [rows, 4]: KL, the exact model's
                               # top probability, its top token, the plan's top token)


S = _State()


# A plan's groups, on decode steps and speculative decoding's verify passes; prefill stays exact. Every member of a
# group (a layer, or a block of layers run in sequence) reads the group's input h, as the residual stream the layers
# pass on (step_input), and the next step reads h' = b_0(h) + sum_{k>0} (b_k(h) - h), added in float32, each difference
# rounded to the model's dtype first, as a node sends it to the next step's (p2p.route).

def by_name(layer, args: tuple, kw: dict) -> dict:
    """A layer call's arguments by name, since families pass them differently."""
    named = dict(inspect.signature(type(layer).forward).bind(layer, *args, **kw).arguments)
    named.pop("self")
    return {**named, **named.pop("kwargs", {})}


def run(module, x, named: dict):
    """module as a plain function of x: starts mid-stack and completes its output's TP sum and residual."""
    from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
    x = x.clone()                          # the stream may update its residual in place
    fb = named["forward_batch"]
    residual_batch.set_written(x, fb)
    out = type(module).forward(module, **{**named, "hidden_states": x})
    out, residual = residual_batch.stream_of(fb).export(out)
    return out if residual is None else out + residual


def run_block(block: list, h, named: dict):
    """A block's layers run in sequence on h."""
    for layer in block:
        h = run(layer, h, named)
    return h


def step_input(layer, h, fb, entry: bool = False):
    """A step's input at its first layer as the residual stream that layers pass on: the output and residual summed;
    at the layer stack's entry (its stream not started, or entry: h is the embedding) the stream the stack starts from
    h, as SGLang's read of the layer's first stage makes it (init_residual: hyper-connections widen h into their
    streams, a plain residual keeps it)."""
    from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
    from sglang.srt.layers.layer_boundary.stage import StageBoundary
    stream = residual_batch.stream_of(fb)
    entry = entry or (stream.residual is None and stream.pending is None)
    out, residual = stream.export(h)
    h = out if residual is None else out + residual
    if not entry:
        return h
    stage = next(v for v in vars(layer).values() if isinstance(v, StageBoundary))
    return stage.declaration.read.init_residual(h)


def _member(group: list, layer, *args, **kw):
    """One of a group's layers called: the group's first layer computes the step; the others pass it on."""
    from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
    named = by_name(layer, args, kw)
    fb, h = named["forward_batch"], named["hidden_states"]
    if not (fb.forward_mode.is_decode() or fb.forward_mode.is_target_verify()):
        return type(layer).forward(layer, **named)
    if layer is not group[0][0]:
        return h
    h = step_input(layer, h, fb)
    total = run_block(group[0], h, named).float()
    for block in group[1:]:
        total += (run_block(block, h, named).float() - h.float()).to(h.dtype)
    return residual_batch.set_written(total.to(h.dtype), fb)


def install_groups(layers, groups: list) -> None:
    """Run each group's members in parallel, replacing any groups installed before: a member is a layer, or a list of
    consecutive layers run in sequence."""
    remove_groups(layers)
    for group in groups:
        members = [[layers[i] for i in (m if isinstance(m, list) else [m])] for m in group]
        for layer in (x for block in members for x in block):
            layer.forward = functools.partial(_member, members, layer)


def remove_groups(layers) -> None:
    for layer in layers:
        layer.__dict__.pop("forward", None)


def _forced(reqs) -> list:
    return [(r.sampling_params.custom_params or {}).get("force") for r in reqs]


def _logits(original, proc, input_ids, hidden_states, lm_head, metadata, *args, **kwargs):
    S.logits_call = original, proc, input_ids, hidden_states, lm_head, metadata
    out = original(proc, input_ids, hidden_states, lm_head, metadata, *args, **kwargs)
    if metadata.forward_mode.is_target_verify() and getattr(S.scheduler, "cur_batch_for_debug", None) is not None:
        _verify(out.next_token_logits, hidden_states)       # not SGLang's CUDA graph warm-ups and captures: no batch
    return out


def _sample(original, runner, logits_output, fb):
    reqs = S.scheduler.cur_batch_for_debug.reqs if S.scheduler else ()
    forced = _forced(reqs)
    if not any(f is not None for f in forced):
        return original(runner, logits_output, fb)
    if fb.forward_mode.is_decode():
        _score([(i, r.rid, len(r.output_ids) - 1) for i, r in enumerate(reqs)], logits_output.next_token_logits)
    ids = original(runner, logits_output, fb)
    ids[:] = torch.as_tensor([f[len(r.output_ids)] for f, r in zip(forced, reqs)], device=ids.device, dtype=ids.dtype)
    return ids


def _drafts(original, worker, batch):
    """Forced requests draft the next tokens of their solution, as a chain."""
    drafts, mask = original(worker, batch)
    forced, n = _forced(batch.reqs), worker.draft_token_num
    if not any(f is not None for f in forced):
        return drafts, mask
    drafts = [(list(r.output_ids[-1:]) + f[len(r.output_ids):] + [0] * n)[:n] for r, f in zip(batch.reqs, forced)]
    return np.array(drafts, dtype=np.int64).ravel(), np.tile(np.tril(np.ones((n, n), dtype=bool)).ravel(), len(drafts))


def _verify(logits, hidden) -> None:
    """A verify pass of forced requests: score each position whose next token is in the solution, then make that token
    the model's choice, so the pass keeps all its drafts."""
    reqs = S.scheduler.cur_batch_for_debug.reqs
    forced = _forced(reqs)
    if not any(f is not None for f in forced):
        return
    width = len(logits) // len(reqs)
    rows = [(i * width + j, r.rid, len(r.output_ids) - 1 + j, f[len(r.output_ids) + j])
            for i, (r, f) in enumerate(zip(reqs, forced)) for j in range(min(width, len(f) - len(r.output_ids)))]
    if not rows:
        return
    _score([x[:3] for x in rows], logits)
    at = [x[0] for x in rows]
    logits[at] = 0
    logits[at, [x[3] for x in rows]] = 1


def _score(rows: list, logits) -> None:
    """rows: (row of the batch, request id, index into its reference) per scored token. While recording, keep the final
    hidden states; otherwise keep each one's KL(reference || model) and top tokens."""
    logits_fn, proc, input_ids, hidden, lm_head, metadata = S.logits_call
    at = [row for row, _, _ in rows]
    if S.recording:
        for row, rid, _ in rows:
            S.reference.setdefault(rid, []).append(hidden[row].cpu())
        return
    lq = F.log_softmax(logits[at].float(), -1)     # a copy: the reference call below may reuse the logits buffer
    ref = hidden.clone()
    ref[at] = torch.stack([S.reference[rid][i] for _, rid, i in rows]).to(hidden)
    lp = F.log_softmax(logits_fn(proc, input_ids, ref, lm_head, metadata).next_token_logits[at].float(), -1)
    top = lp.max(-1)
    S.scored.append(([rid for _, rid, _ in rows], [i for _, _, i in rows], torch.stack(
        [(lp.exp() * (lp - lq)).sum(-1), top.values.exp(), top.indices.float(), lq.argmax(-1).float()], 1).cpu()))


def _without_pp(original, worker, batch, *args, pp_proxy_tensors=None, **kwargs):
    """SGLang 0.5.23 passes pp_proxy_tensors (None without pipeline parallelism) to every drafting worker, but the one for
    Gemma 4's assistant (FROZEN_KV_MTP) takes no such argument."""
    assert pp_proxy_tensors is None
    return original(worker, batch, *args, **kwargs)


def _layers(scheduler):
    from p2p import family
    return family.layers(scheduler.tp_worker.model_runner.model)


def _on_rank0(scheduler) -> bool:
    """The rank that writes results: the first of the TP group that holds the logits (the last pipeline stage)."""
    return scheduler.tp_group.rank_in_group == 0 and scheduler.pp_group.is_last_rank


def _save(obj, path: str) -> None:
    """Write whole, then rename: under pipeline parallelism an RPC returns before the last stage has run it."""
    torch.save(obj, path + ".part")
    os.replace(path + ".part", path)


def p2p_start(self) -> None:
    from p2p import route
    S.scheduler = self
    if route.S.ranks is not None:
        route.install_plan(self, _layers(self), None)


def p2p_shapes(self, path: str) -> None:
    """{layer: {"type"}} -> path."""
    if _on_rank0(self):
        json.dump({str(i): {"type": type(layer).__name__} for i, layer in enumerate(_layers(self))}, open(path, "w"))


def p2p_plan(self, plan: "dict | None" = None) -> None:
    """Install a plan, {"groups": [[members run in parallel: layers, or blocks of layers]]}, or the exact model."""
    from p2p import route
    remove_groups(_layers(self))
    torch.cuda.empty_cache()
    if route.S.ranks is not None:
        route.install_plan(self, _layers(self), plan)
    elif plan:
        install_groups(_layers(self), plan["groups"])


def p2p_record(self, on: bool) -> None:
    """Start or stop recording the reference from the next forced requests."""
    S.recording = on


def p2p_save_reference(self, path: str) -> None:
    if _on_rank0(self):
        _save({k: torch.stack(v) for k, v in S.reference.items()}, path)


def p2p_load_reference(self, path: str) -> None:
    S.reference = {k: list(v) for k, v in torch.load(path).items()}


def p2p_result(self, path: str, tokens: str = "") -> None:
    """Write {"kl", "top1", "tokens"} since the last call to path, and to tokens (if given) each scored token's:
    {"rid", "index" (into its reference), "kl", "p" (the exact model's top probability), "exact", "plan" (top tokens)}."""
    t = torch.cat([x[2] for x in S.scored]) if S.scored else torch.zeros(0, 4)
    if _on_rank0(self):
        n = max(len(t), 1)
        json.dump({"kl": t[:, 0].double().sum().item() / n, "top1": (t[:, 2] == t[:, 3]).sum().item() / n,
                   "tokens": len(t)}, open(path, "w"))
        if tokens:
            _save({"rid": [r for x in S.scored for r in x[0]], "index": [i for x in S.scored for i in x[1]],
                   "kl": t[:, 0], "p": t[:, 1], "exact": t[:, 2].long(), "plan": t[:, 3].long()}, tokens)
    S.scored = []


def install() -> None:
    from p2p import route
    route.install_launcher()                # in the process that launches the schedulers: their sockets, queues
    if "sglang.srt.managers.scheduler" not in sys.modules:         # this process doesn't run the model
        return
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    HookRegistry.register("sglang.srt.model_executor.model_runner.ModelRunner.sample", _sample, HookType.AROUND)
    HookRegistry.register("sglang.srt.layers.logits_processor.LogitsProcessor.forward", _logits, HookType.AROUND)
    HookRegistry.register("sglang.srt.speculative.frozen_kv_mtp_worker_v2.FrozenKVMTPWorkerV2.forward_batch_generation",
                          _without_pp, HookType.AROUND)
    HookRegistry.register("sglang.srt.speculative.ngram_worker.NGRAMWorker._prepare_draft_tokens", _drafts, HookType.AROUND)
    for fn in (p2p_start, p2p_shapes, p2p_plan, p2p_record, p2p_save_reference, p2p_load_reference, p2p_result):
        setattr(Scheduler, fn.__name__, fn)
    from p2p import pp, route, stream
    Scheduler.p2p_stream_check = stream.p2p_stream_check
    pp.install()
    route.install()
