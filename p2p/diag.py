"""What a rank holds and did, for measurements and the tests (p2p_held), and the Triton kernels compiled late while
serving (late_compiles)."""
from __future__ import annotations

import ctypes
import json
import logging
import os
import traceback

import torch

from p2p.route import S


def p2p_held(self, path: str, reset: bool = False) -> None:
    """Write path/pp<rank>.json: per layer its bytes, the embedding's, loading, verify scratch, GPU memory by part and
    stage, spilling kernels, what ran (S.pieces), and on the head a pass's verify and draft (ms), its trips and kept
    prompts. reset: the peak counted afresh."""
    from sglang.srt.runtime_context import get_parallel
    from p2p import prompts
    from p2p.plugin import _layers
    model = self.tp_worker.model_runner.model
    used = {"allocated": torch.cuda.memory_allocated(), "peak": torch.cuda.max_memory_allocated(),
            "reserved": torch.cuda.memory_reserved()}
    S.stages.append(device_memory("held"))
    embedding = sum(p.numel() * p.element_size() for p in model.get_input_embeddings().parameters())
    out = {i: {"bytes": sum(w.numel() * w.element_size() for w in layer.parameters())}
           for i, layer in enumerate(_layers(self)) if type(layer).__name__ != "PPMissingLayer"}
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
        json.dump({"layers": out, "embedding": embedding, "pid": os.getpid(), "stages": S.stages, "spills": _spills(),
                   "idle_freed": S.idle_freed, "workspace_sized": S.workspace_sized, "loaded": S.loaded,
                   "scratch": scratch, "scratch_rows": S.scratch_rows, "scratch_sets": sets,
                   "gpu": gpu, "pieces": S.pieces | prompts.P.pieces, "learned": S.learned,
                   "pair": [list(S.hold["costs"]) if S.hold else [], list(S.trips)], "pc": prompts.kept()}, f)
    os.replace(name + ".part", name)
    if reset:
        torch.cuda.reset_peak_memory_stats()


def late_compiles() -> None:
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


def device_memory(stage: str) -> dict:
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
