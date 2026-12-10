"""Run groups of layers in parallel inside SGLang's own forward, on decode steps and speculative decoding's verify passes.

Every member of a group reads the group's input h. The last member's node also holds a shrunk copy of the member before
it, which gives that member a better input: h~ = copy(h). The next step reads

    h' = l_0(h) + sum_{k>0} (l_k(x_k) - x_k),    x_k = h~ for the last member, else h

added in float32, each difference rounded to the model's dtype first, as a node sends it to the next step's (p2p.route).
Prefill stays exact. The copy restarts from the copied layer's state every step, as the replica's node keeps it: it runs
just before that layer, on the same K/V and state slots, and leaves no trace. A verify pass carries several tokens, and
the copy keeps its own K/V and state for them, as that node makes the copied layer's for the pass only after it. The
copied layer computes the blocks of its projections that its K/V or state come from, where they lie beside others, as
GEMMs of their own (split), so that the replica's node, holding just those blocks, makes them bit for bit (twin).
"""
from __future__ import annotations

import copy
import functools
import inspect
from types import SimpleNamespace

import torch
import torch.nn as nn
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch

from p2p import family, wanda


def _shallow(m: nn.Module) -> nn.Module:
    """A copy of a module tree that shares every tensor until one is replaced."""
    c = copy.copy(m)
    c._parameters, c._buffers = dict(m._parameters), dict(m._buffers)
    c._modules = {k: _shallow(v) for k, v in m._modules.items()}
    if c.__dict__.pop("_p2p_split", None) is not None:     # a copy runs SGLang's own projections (split)
        c.__dict__.pop("forward")
    return c


def shrink(layer: nn.Module, keep: dict, sums: dict, i: int) -> nn.Module:
    """A copy of layer i that keeps `keep[projection]` percent of each projection's weights. sums: Calibration.finish()."""
    c = _shallow(layer)
    c.__dict__.pop("forward", None)
    modules = dict(c.named_modules())
    weights = {}
    for name, p in family.projections(layer).items():
        if keep[name] < 100:
            module = modules[p.path]
            if (p.path, p.param) not in weights:
                weights[p.path, p.param] = getattr(module, p.param).data.clone()
            w, group = weights[p.path, p.param], family.split_group(module, p)
            w[p.rows] = wanda.prune(w[p.rows], keep[name], wanda.channel_norms(sums[i, p.key], w, group), group)
    for (path, param), w in weights.items():
        setattr(modules[path], param, nn.Parameter(w, requires_grad=False))
    return c


def _by_name(layer: nn.Module, args: tuple, kw: dict) -> dict:
    """A layer call's arguments by name, since families pass them differently."""
    named = dict(inspect.signature(type(layer).forward).bind(layer, *args, **kw).arguments)
    named.pop("self")
    return {**named, **named.pop("kwargs", {})}


def _run(module: nn.Module, x, named: dict):
    """module as a plain function of x: starts mid-stack and completes its output's TP sum and residual."""
    x = x.clone()                          # the stream may update its residual in place
    fb = named["forward_batch"]
    residual_batch.set_written(x, fb)
    out = type(module).forward(module, **{**named, "hidden_states": x})
    out, residual = residual_batch.stream_of(fb).export(out)
    return out if residual is None else out + residual


def _member(group: list, replica: nn.Module, k: int, *args, **kw):
    layer = group[k]
    named = _by_name(layer, args, kw)
    fb, h = named["forward_batch"], named["hidden_states"]
    if not (fb.forward_mode.is_decode() or fb.forward_mode.is_target_verify()):
        return type(layer).forward(layer, **named)
    if k:                                  # the first member did the work
        return h
    out, residual = residual_batch.stream_of(fb).export(h)
    h = out if residual is None else out + residual
    copied = group[-2]                     # split as the copied layer's node computes it, once the blocks are known
    if probed(_FOUND.setdefault(id(copied), [{}, set()]), copied, lambda: _run(copied, h, named), fb):
        split(copied, _FOUND[id(copied)][0])
    with family.restored_state(group[-2]):
        h_copy = _run(replica, h, named)
    total = _run(group[0], h, named).float()
    for layer in group[1:-1]:
        total += (_run(layer, h, named).float() - h.float()).to(h.dtype)
    total += (_run(group[-1], h_copy, named).float() - h_copy.float()).to(h.dtype)
    return residual_batch.set_written(total.to(h.dtype), fb)


def install(layers: nn.ModuleList, plan: dict, sums: dict, groups: "list | None" = None) -> None:
    """Apply a plan (see search.plan), replacing any plan installed before; only `groups` of it, if given."""
    remove(layers)
    for group in plan["groups"] if groups is None else groups:
        copied = group[-2]
        replica = shrink(layers[copied], plan["keep"][str(copied)], sums, copied)
        split(layers[copied], _FOUND.get(id(layers[copied]), [{}])[0])
        members = [layers[i] for i in group]
        for k, layer in enumerate(members):
            layer.forward = functools.partial(_member, members, replica, k)


def remove(layers: nn.ModuleList) -> None:
    for layer in layers:
        layer.__dict__.pop("forward", None)
        for m in layer.modules():
            if m.__dict__.pop("_p2p_split", False):
                m.__dict__.pop("forward")


# The replica's node makes the copied layer's K/V or linear-attention inputs itself, from the input both get. It holds,
# exact, the blocks of the copied layer's input projections its K/V or state come from: the column-parallel projections
# beside each of the layer's attention modules (SGLang's RadixAttention and RadixLinearAttention write its K/V or state),
# in the output blocks SGLang declares for them. Which blocks, the first pass of each kind finds (needed), on every node
# that computes the copied layer or its copy alike; the others go into the call as zeros. The copied layer computes a run of kept blocks lying beside others as a
# GEMM of its own (split), as the replica's node does, so that both get the same bits; a projection kept or left whole
# stays SGLang's own GEMM.

_FOUND = {}                 # on one GPU, per copied layer (id): [the blocks found so far (needed), the kinds of pass]
SEGMENTS = None             # p2p.route, on prompts' pieces whose K/V or state the replica's node makes: the bounds of
                            # each request's rows, whose kept blocks are computed apart (_apart)


def inputs(layer: nn.Module) -> dict:
    """{path: [(first row, end) of each output block]} of the layer's input projections (see above)."""
    from sglang.srt.layers.linear import ColumnParallelLinear
    out = {}
    for path, m in layer.named_modules():
        if type(m).__name__ in ("RadixAttention", "RadixLinearAttention"):
            parent = path.rpartition(".")[0]
            for name, c in layer.get_submodule(parent).named_children():
                if isinstance(c, ColumnParallelLinear) and not c.gather_output:
                    ends = [sum(c.output_partition_sizes[:i + 1]) for i in range(len(c.output_partition_sizes))]
                    out[f"{parent}.{name}" if parent else name] = list(zip([0] + ends[:-1], ends))
    return out


def probed(found: list, layer: nn.Module, run, fb) -> bool:
    """On the first pass of each kind (decode, verify, a prompt's extend): add the blocks the layer's first write on it
    comes from to found ([needed blocks, kinds seen]); whether they grew. run(): the layer (or its copy) on this pass's
    input."""
    fm = fb.forward_mode
    kind = "verify" if fm.is_target_verify() else "decode" if fm.is_decode() else "extend"
    if kind in found[1]:
        return False
    found[1].add(kind)
    if not inputs(layer):                   # none to find, nor to split
        return False
    grown = {p: found[0].get(p, set()) | which for p, which in needed(layer, run, fb).items()}
    if all(grown[p] <= found[0].get(p, set()) for p in grown):
        return False
    found[0] = {**found[0], **grown}
    return True


def needed(layer: nn.Module, run, fb) -> dict:
    """{path: block indices} of the layer's input projections that what its first write on this pass leaves comes from:
    each block of each projection run before that write is replaced in turn by noise, and the K/V written, or the
    linear-attention state left, compared (a block SGLang hands that call but which feeds only its output, such as
    Qwen3.5's z, isn't needed). A write that depends on any other projection stops here, as no node could make it from
    these blocks."""
    from sglang.srt.layers.linear import LinearBase
    blocks, paths, ran = inputs(layer), {id(m): p for p, m in layer.named_modules()}, []
    hooks = [m.register_forward_pre_hook(lambda m, _: ran.append(m)) for m in layer.modules() if isinstance(m, LinearBase)]
    try:
        base = first_write(run, layer, fb, state=True)
    finally:
        for hook in hooks:
            hook.remove()
    out = {}
    for m in dict.fromkeys(ran):
        path = paths[id(m)]
        for i, (a, b) in enumerate(blocks.get(path, [(0, None)])):
            hook = m.register_forward_hook(functools.partial(_noise, a, b))
            try:
                same = _same(first_write(run, layer, fb, state=True), base)
            finally:
                hook.remove()
            if not same and path not in blocks:
                raise NotImplementedError(f"{type(layer).__name__}: its K/V or linear-attention state come from {path}, "
                                          "not from a column-parallel projection beside its attention module")
            if not same:
                out.setdefault(path, set()).add(i)
    return out


class _Written(Exception):
    def __init__(self, write: dict):
        self.write = write


def first_write(run, layer: nn.Module, fb, state: bool = False) -> dict:
    """What run() (the layer, or a copy of it, on a pass's input) writes first, which it then doesn't: K/V through
    the KV pool's set_kv_buffer, or the arguments of a RadixLinearAttention call (p2p.route's update); state: for that
    call, the state it leaves (family.written), which is then put back."""
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool
    pool = get_token_to_kv_pool()           # the one the attention backends write through
    radix = [m for m in layer.modules() if type(m).__name__ == "RadixLinearAttention"]

    def kv(lyr, loc, k, v, *args, **kwargs):
        raise _Written({"kind": "kv", "calls": 1, **{f"0:{n}": t for n, t in kv_call(lyr, loc, k, v, args, kwargs).items()}})

    def call(m, _fb, *args, **kwargs):
        if not state:
            raise _Written({"kind": "call", "args": len(args), "keys": sorted(kwargs), **{f"arg{i}": a for i, a in
                            enumerate(args)}, **{f"kw:{k}": v for k, v in kwargs.items()}})
        verify = _fb.forward_mode.is_target_verify()
        with family.restored_state(m, verify=verify):
            type(m).forward(m, _fb, *args, **kwargs)
            left = family.written(m, fb=_fb)
        raise _Written({"kind": "state", **{f"s{i}": t for i, t in enumerate(left)}})
    kept = pool.__dict__.get("set_kv_buffer")
    pool.set_kv_buffer = kv
    for m in radix:
        m.forward = functools.partial(call, m)
    try:
        run()
    except _Written as w:
        return w.write
    finally:
        if kept is None:
            del pool.set_kv_buffer
        else:
            pool.set_kv_buffer = kept
        for m in radix:
            m.__dict__.pop("forward", None)
    raise AssertionError(f"{type(layer).__name__} wrote no K/V and called no linear attention")


def kv_call(layer, loc, k, v, args: tuple, kwargs: dict, clone: bool = False) -> dict:
    """A KV pool set_kv_buffer call, as p2p.route's update carries it and repeats it."""
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc, unwrap_write_loc, write_loc_is_physical
    keep = (lambda t: t.clone()) if clone else (lambda t: t)
    at, swa, full = unwrap_write_loc(loc)
    call = {"layer": layer.layer_id, "loc": at, "swa_loc": swa, "full_loc": full, "physical": write_loc_is_physical(loc),
            "wrapped": isinstance(loc, KVWriteLoc), "k": keep(k), "v": keep(v) if v is not None else None,
            "args": len(args), "keys": sorted(kwargs)}
    return call | {f"arg{i}": a for i, a in enumerate(args)} | {f"kw:{k}": v for k, v in kwargs.items()}


def split(layer: nn.Module, needed: dict) -> None:
    """The copied layer's input projections as GEMMs of their runs of blocks kept (needed) or not, where both lie in
    one projection; the others SGLang's own (one kept whole, a request at a time under SEGMENTS)."""
    for path, m in layer.named_modules():
        if m.__dict__.pop("_p2p_split", None) is not None:
            m.__dict__.pop("forward")
    for path, blocks in inputs(layer).items():
        runs = _runs(blocks, needed.get(path, set()))
        m = layer.get_submodule(path)
        if len(runs) < 2:
            if runs and runs[0][2]:
                m.forward = functools.partial(_whole, m)
                m._p2p_split = runs
            continue
        if type(m.quant_method).__name__ != "UnquantizedLinearMethod":
            raise NotImplementedError(f"{path}: the replica's node makes only unquantized projections' blocks")
        m.forward = functools.partial(_blocks, m, runs)
        m._p2p_split = runs


def staged(layer: nn.Module) -> dict:
    """{path: (weight, bias or None, blocks)} of the copied layer's input projections, copied to the CPU before a
    replica replaces them: the replica's node keeps on the GPU only the blocks its state comes from (twin)."""
    return {path: (m.weight.detach().cpu(), m.bias.detach().cpu() if _added(m) else None, blocks)
            for path, blocks in inputs(layer).items() for m in [layer.get_submodule(path)]}


def twin(copy: nn.Module, staged: dict, needed: dict) -> tuple:
    """(the copy with the copied layer's input-projection blocks that its state comes from, exact, in the copied layer's
    runs (split), and the rest zero; their bytes on the GPU): a run of it up to its first write makes that layer's K/V or
    linear-attention inputs. needed: {path: block indices}, of projections in staged."""
    t, held = _shallow(copy), 0
    device = next(copy.parameters()).device
    for path, which in needed.items():
        w, b, blocks = staged[path]
        keep = [(s, e, w[s:e].to(device), None if b is None else b[s:e].to(device))
                for s, e, kept in _runs(blocks, which) if kept]
        held += sum(t.numel() * t.element_size() for run in keep for t in run[2:] if t is not None)
        parent, _, name = path.rpartition(".")
        t.get_submodule(parent)._modules[name] = _Rows(keep, blocks[-1][1])
    return t, held


class _Rows(nn.Module):
    def __init__(self, keep: list, n: int):
        super().__init__()
        self.keep, self.n = keep, n

    def forward(self, x):
        out = x.new_zeros(*x.shape[:-1], self.n)
        for s, e, w, b in self.keep:
            out[..., s:e] = _apart(lambda y: _mm(y, w, b), x)
        return out, None


def _runs(blocks: list, which: set) -> list:
    """[(first row, end, kept)] of a projection's consecutive blocks kept (which) or not."""
    out = []
    for i, (s, e) in enumerate(blocks):
        if out and out[-1][2] == (i in which):
            out[-1] = (out[-1][0], e, out[-1][2])
        else:
            out.append((s, e, i in which))
    return out


def _blocks(m: nn.Module, runs: list, x):
    parts = []
    for s, e, kept in runs:
        w, b = m.weight[s:e], m.bias[s:e] if _added(m) else None
        parts.append(_apart(lambda y: _mm(y, w, b), x) if kept else _mm(x, w, b))
    return torch.cat(parts, dim=-1), m.bias if m.skip_bias_add else None


def _whole(m: nn.Module, x):
    """A projection whose blocks are all kept: SGLang's own (_apart)."""
    return _apart(lambda y: type(m).forward(m, y), x)


def _apart(f, x):
    """f(x); under SEGMENTS f of each request's rows, joined, so the copied layer's node and the replica's get the same
    bits from them however they batch prompts' pieces (a GEMM's can depend on its rows)."""
    if SEGMENTS is None or len(SEGMENTS) <= 2:
        return f(x)
    assert x.shape[0] == SEGMENTS[-1], f"{x.shape[0]} rows, not the requests' {SEGMENTS[-1]}"
    outs = [f(x[a:b]) for a, b in zip(SEGMENTS[:-1], SEGMENTS[1:])]
    if isinstance(outs[0], tuple):
        return (torch.cat([o[0] for o in outs]), *outs[0][1:])
    return torch.cat(outs)


def _added(m: nn.Module) -> bool:
    return m.bias is not None and not m.skip_bias_add


def _mm(x, w, bias=None):
    """x by rows w of an unquantized projection, as SGLang computes such a projection."""
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    return UnquantizedLinearMethod().apply(SimpleNamespace(weight=w), x, bias)


def _noise(a: int, b, module, args, out):
    y = (out[0] if isinstance(out, tuple) else out).clone()
    y[..., a:b] = torch.randn_like(y[..., a:b])
    return (y, *out[1:]) if isinstance(out, tuple) else y


def _same(x, y) -> bool:
    if torch.is_tensor(x) or torch.is_tensor(y):
        return torch.is_tensor(x) and torch.is_tensor(y) and x.shape == y.shape and torch.equal(x, y)
    if isinstance(x, (tuple, list)) or isinstance(y, (tuple, list)):
        return type(x) is type(y) and len(x) == len(y) and all(_same(a, b) for a, b in zip(x, y))
    if isinstance(x, dict) or isinstance(y, dict):
        return isinstance(x, dict) and isinstance(y, dict) and x.keys() == y.keys() and all(_same(x[k], y[k]) for k in x)
    return x == y
