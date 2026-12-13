"""What we need to know about a model family: its decoder layers and linear-attention state."""
from __future__ import annotations

import contextlib

import torch.nn as nn


def layers(model: nn.Module) -> nn.ModuleList:
    """The decoder layers: the longest module list of layers with a gate_up_proj and down_proj MLP (a vision tower can
    be longer). Under pipeline parallelism the layers a rank doesn't hold are placeholders."""
    held = lambda m: next((x for x in m if type(x).__name__ != "PPMissingLayer"), None)
    found = [m for m in model.modules() if isinstance(m, nn.ModuleList) and held(m) is not None
             and {"gate_up_proj", "down_proj"} <= {path.rsplit(".", 1)[-1] for path, _ in held(m).named_modules()}]
    if not found:
        raise ValueError(f"{type(model).__name__}: no decoder layers with a gate_up_proj and down_proj MLP")
    return max(found, key=len)


@contextlib.contextmanager
def restored_state(*layers: nn.Module, verify: bool = False):
    """Undo what running a verify pass more than once (p2p.stream: SGLang's tree convolution moves the conv state on)
    does to linear-attention layers' conv and recurrent state at this batch's slots; verify: a verify pass, which leaves
    the recurrent state alone (disable_state_update). Attention layers need nothing: a pass run again writes the same
    K/V."""
    states, slots = _states(layers)
    if not states:
        yield
        return
    saved = [(t, t[slots]) for state in states for t in (*state.conv, *(() if verify else (state.temporal,)))]
    yield
    for t, values in saved:
        t[slots] = values


def _states(layers) -> tuple:
    """([SGLang's linear-attention state of each RadixLinearAttention in layers], this batch's slots in it)."""
    linear = [m for layer in layers for m in layer.modules() if type(m).__name__ == "RadixLinearAttention"]
    if not linear:
        return [], None
    from sglang.srt.model_executor.forward_context import get_attn_backend
    backend = get_attn_backend()
    backend = getattr(backend, "linear_attn_backend", backend)
    pool = backend.req_to_token_pool
    return [pool.mamba2_layer_cache(m.layer_id) for m in linear], backend.forward_metadata.mamba_cache_indices.long()
