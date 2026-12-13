"""A verify pass leaves linear attention's state alone and keeps it per step in SGLang's scratch until its commit picks
the accepted step's. Pipelined, SGLang keeps that scratch a row per running request (201 MB a request and linear layer
on Qwen3.8 at 64 rows). Here it holds one launch's requests, by position, and a pass's calls run again into it at
its commit (their inputs kept till then: 2 MB a request and layer); on ranks but the head one request's rows serve all
linear layers, verified a request at a time and committed after its call runs again.
"""
from __future__ import annotations

import copy as _copy
import dataclasses

import torch

from p2p import family
from p2p.route import S, _by_position, _rids


def _linear(original, attn, forward_batch, *args, **kwargs):
    """A linear-attention call. A verify pass's is kept to run again at its commit, on scratch rows by position
    (_replayed)."""
    if S.replaying or S.scheduler is None or not (forward_batch.forward_mode.is_target_verify() and S.scratch):
        return original(attn, forward_batch, *args, **kwargs)
    from sglang.srt.model_executor.forward_context import get_forward_context
    ctx = get_forward_context()
    backend = getattr(ctx.attn_backend, "linear_attn_backend", ctx.attn_backend)
    fb = _copy.copy(forward_batch)          # run again after other requests' passes, which reuse this tensor
    fb.req_pool_indices = forward_batch.req_pool_indices.clone()
    if getattr(fb, "residual_stream", None) is not None:
        fb.residual_stream = None           # the layer's hidden states (set_written), which the call doesn't read
    rids = _rids(S.scheduler)
    S.calls.setdefault(rids, {})[attn.layer_id] = (attn, fb, _cloned(backend.forward_metadata), ctx, args, kwargs)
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
    """A verify pass's linear-attention call run again, on its own set-up: its scratch rows (and conv state) as that
    call left them."""
    from sglang.srt.model_executor.forward_context import forward_context
    attn, fb, metadata, ctx, args, kwargs = call
    backend = getattr(ctx.attn_backend, "linear_attn_backend", ctx.attn_backend)
    kept, S.replaying = backend.forward_metadata, True
    try:
        with forward_context(ctx), _by_position():
            backend.forward_metadata = metadata
            attn(fb, *args, **kwargs)
    finally:
        backend.forward_metadata, S.replaying = kept, False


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
    """A verify pass's linear-attention state committed: the pass's calls run again into the scratch, but where it
    wrote it last, and SGLang commits from it by position on the pass's set-up; all on the forward stream, behind the
    passes queued there, which use the same scratch rows."""
    if S.scheduler is None:                 # (as its passes ran: _linear)
        with _by_position():
            return original(worker, batch, *args, **kwargs)
    rids = tuple(r.rid for r in batch.reqs)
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
    S.verifying = True                      # its calls run again: diag.late_compiles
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


def install(on) -> None:
    """Linear attention's calls, their commit and its scratch, hooked through on (p2p.route.install)."""
    on("layers.radix_linear_attention.RadixLinearAttention.forward", _linear)
    on("speculative.spec_utils.commit_mamba_states_after_verify", _commit)
    on("layers.attention.hybrid_linear_attn_backend.HybridLinearAttnBackend.update_mamba_state_after_mtp_verify",
       _state_committed)
    if S.scratch:
        on("mem_cache.memory_pool.MambaPool.__init__", _scratch_pool)
        on("mem_cache.kv_cache_configurator.KVCacheConfigurator._handle_max_mamba_cache", _scratch_budget)
