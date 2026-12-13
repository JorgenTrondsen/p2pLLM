"""Plans on a real SGLang engine, on tiny checkpoints with large random weights (dummy weights are so small that a layer
hardly changes its input, and any wiring would pass). On two GPUs, with a tokenizer in P2P_TEST_TOKENIZER:

    CUDA_VISIBLE_DEVICES=0,1 pytest tests/test_sglang.py
"""
import itertools
import os
import random
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from p2p import plugin
from p2p.engine import Model

ROOT = ".cache/tiny"
TOKENIZER = os.environ.get("P2P_TEST_TOKENIZER", "Qwen/Qwen3.5-2B")
TOL = 0.005                  # rounding in float16, 8x finer than bf16's (FlashInfer has no float32): a wiring fault shows
PAIRS = [[[0, 1]], [[2, 3]], [[3, 4]], [[0, 1], [2, 3], [4, 5], [6, 7]]]      # linear and attention members, then all
SEEN = {}                    # hidden states per (kind, tp), to compare TP sizes
tags = itertools.count()


def _checkpoint(kind: str, layers: int = 8) -> str:
    """A tiny checkpoint of a family, saved once. Heads of 64: FlashInfer has no kernel for 32. layers: a multiple of 4."""
    path = f"{ROOT}/{kind}" + (f"_{layers}layers" if layers != 8 else "")
    if os.path.exists(f"{path}/config.json"):
        return path
    from transformers import (AutoTokenizer, Gemma4Config, Gemma4ForConditionalGeneration, Qwen3Config, Qwen3ForCausalLM,
                              Qwen3_5Config, Qwen3_5ForConditionalGeneration, Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration)
    text = dict(vocab_size=248320, hidden_size=256, intermediate_size=512, num_hidden_layers=layers, num_attention_heads=4,
                num_key_value_heads=2, head_dim=64, initializer_range=0.1, max_position_embeddings=4096)
    if kind == "qwen3":
        model = Qwen3ForCausalLM(Qwen3Config(**text, rope_parameters={"rope_type": "default", "rope_theta": 10000.0}))
    elif kind == "gemma4":       # the real model's head sizes, wider on full attention, and its k = v
        layer_types = (["sliding_attention"] * 3 + ["full_attention"]) * (layers // 4)
        model = Gemma4ForConditionalGeneration(Gemma4Config(text_config={
            **text, "layer_types": layer_types, "head_dim": 256, "global_head_dim": 512, "num_global_key_value_heads": 2,
            "sliding_window": 1024, "attention_k_eq_v": True, "final_logit_softcapping": 30.0, "hidden_size_per_layer_input": 0},
            vision_config={"num_hidden_layers": 1}))
    else:
        layer_types = (["linear_attention"] * 3 + ["full_attention"]) * (layers // 4)
        rope = {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25, "mrope_interleaved": True,
                "mrope_section": [3, 3, 2]}
        vision = dict(depth=12, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=256)
        # Every expert runs for every token: routing is all or nothing, so rounding would flip experts and hide wiring faults.
        moe = dict(num_experts=4, num_experts_per_tok=4, moe_intermediate_size=128, shared_expert_intermediate_size=128)
        config, cls = (Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration) if kind == "qwen3_5_moe" else \
            (Qwen3_5Config, Qwen3_5ForConditionalGeneration)
        model = cls(config(
            text_config={**text, **(moe if kind == "qwen3_5_moe" else {}), "layer_types": layer_types, "linear_conv_kernel_dim": 4,
                         "linear_key_head_dim": 32, "linear_value_head_dim": 32, "linear_num_key_heads": 2,
                         "linear_num_value_heads": 2, "full_attention_interval": 4, "rope_parameters": rope, "attn_output_gate": True},
            vision_config=vision))
    model.to(torch.bfloat16).save_pretrained(path)
    AutoTokenizer.from_pretrained(TOKENIZER).save_pretrained(path)
    return path


def _hidden(e, plan: "dict | None") -> dict:
    """The final hidden states per token under a plan."""
    tag, path = f"t{next(tags)}", f"{e.tmp}/hidden.pt"
    e.m.rpc("p2p_plan", plan=plan)
    e.m.rpc("p2p_record", on=True)
    e.m.force([{**r, "id": f"{tag}/{r['id']}"} for r in e.items])
    e.m.rpc("p2p_record", on=False)
    e.m.rpc("p2p_save_reference", path=path)
    return {k.split("/")[1]: v.float() for k, v in torch.load(path).items() if k.startswith(tag + "/")}


def _err(a: dict, b: dict) -> float:
    """The largest relative difference over the requests."""
    assert a.keys() == b.keys()
    return max(((a[k] - b[k]).norm() / b[k].norm()).item() for k in a)


@pytest.fixture(scope="module", params=[("qwen3_5", 1), ("qwen3_5", 2), ("qwen3", 1), ("qwen3", 2), ("gemma4", 1), ("gemma4", 2), ("qwen3_5_moe", 1), ("qwen3_5_moe", 2)], ids=str)
def e(request, tmp_path_factory):
    kind, tp = request.param
    rng = random.Random(0)
    token = lambda: rng.randrange(1000, 100000)
    items = [{"id": i, "prompt": [token() for _ in range(8 + 5 * i)], "sol": [token() for _ in range(16 + 3 * i)]} for i in range(4)]
    m = Model(_checkpoint(kind), tp=tp, batch=4, max_total_tokens=8192, skip_server_warmup=True, dtype="float16")
    tmp = str(tmp_path_factory.mktemp(f"{kind}_{tp}"))
    # Rounding differs between TP sizes, and these random models amplify it (up to 0.3% on Qwen3 and Qwen3.5, 0.5% on
    # the MoE, which sums more terms, 1.2% on Gemma), while a wiring fault is another order.
    env = SimpleNamespace(m=m, kind=kind, tp=tp, items=items, tmp=tmp, tol={"qwen3_5_moe": 2 * TOL, "gemma4": 4 * TOL}.get(kind, TOL))
    env.exact = _hidden(env, None)
    yield env
    m.close()


def test_forced_tokens_are_kept(e):
    e.m.rpc("p2p_record", on=True)            # recording: nothing to score against yet
    outs = e.m.force([{**r, "id": f"forced/{r['id']}"} for r in e.items])
    e.m.rpc("p2p_record", on=False)
    assert [o["output_ids"] for o in outs] == [r["sol"] for r in e.items]


def test_exact_run_is_repeatable(e):
    assert _err(_hidden(e, None), e.exact) < TOL


def test_no_groups_matches_stock(e):
    prompts = [r["prompt"] for r in e.items]
    e.m.rpc("p2p_plan")
    stock = e.m.generate(prompts, 12)
    e.m.rpc("p2p_plan", plan={"groups": []})
    assert [o["output_ids"] for o in e.m.generate(prompts, 12)] == [o["output_ids"] for o in stock]


BLOCKS = [[[[0, 1], [2, 3]]], [[[2, 3], [4, 5], [6, 7]]]]     # 2-layer blocks run in parallel


@pytest.mark.parametrize("groups", PAIRS + [[[0, 1, 2], [4, 5, 6]]] + BLOCKS, ids=str)
def test_a_plan_changes_the_model_and_goes_again(e, groups):
    """Its layers in parallel change what the model computes; installing no plan gives the exact model back."""
    assert _err(_hidden(e, {"groups": groups}), e.exact) > 10 * TOL
    assert _err(_hidden(e, None), e.exact) < TOL


@pytest.mark.parametrize("block", [[0, 1], [2, 3], [3, 4]], ids=str)
def test_a_lone_block_is_its_layers_in_sequence(e, block):
    """A group of one block runs its layers one after the other, as the exact model does, up to rounding: each layer's
    output and residual are added in the model's dtype before the next reads them."""
    assert _err(_hidden(e, {"groups": [[block]]}), e.exact) < e.tol


def test_a_plan_is_the_same_at_any_tp(e):
    """Each member's output summed over TP ranks before the group's sum: a fault in that shows between TP sizes."""
    if e.kind == "gemma4":
        pytest.skip("its exact model already differs 8% between TP sizes here: large random weights amplify rounding")
    SEEN[e.kind, e.tp] = _hidden(e, {"groups": PAIRS[3]})
    other = SEEN.get((e.kind, 3 - e.tp))
    if other is None:
        pytest.skip("the other TP size hasn't run yet")
    assert _err(SEEN[e.kind, e.tp], other) < 2 * e.tol


def test_kl_scoring(e):
    path = f"{e.tmp}/reference.pt"
    e.m.record_reference(e.items, path)
    e.m.rpc("p2p_load_reference", path=path)
    floor = e.m.measure(e.items, None)
    assert floor["tokens"] == sum(len(r["sol"]) - 1 for r in e.items)
    assert floor["kl"] < 5e-4 and floor["top1"] > 1 - 2 * e.tol
    planned = e.m.measure(e.items, {"groups": PAIRS[3]}, tokens=f"{e.tmp}/tokens.pt")
    assert planned["kl"] > max(10 * floor["kl"], 1e-3)
    _per_token_matches(torch.load(f"{e.tmp}/tokens.pt"), planned, e.items)


def _per_token_matches(t: dict, result: dict, items: list) -> None:
    """Each solution token after the first scored once, adding up to the plan's KL and top-1."""
    by = {}
    for rid, i in zip(t["rid"], t["index"]):
        by.setdefault(rid, []).append(i)
    assert {r: sorted(v) for r, v in by.items()} == {str(x["id"]): list(range(len(x["sol"]) - 1)) for x in items}
    assert t["kl"].double().mean().item() == pytest.approx(result["kl"], rel=1e-6)
    assert (t["exact"] == t["plan"]).double().mean().item() == pytest.approx(result["top1"])
    assert ((t["p"] > 0) & (t["p"] <= 1)).all()


class _Layer(nn.Module):
    def __init__(self, scale: float):
        super().__init__()
        self.scale = scale

    def forward(self, hidden_states, forward_batch):
        return self.scale * hidden_states + hidden_states ** 2


def _stream(monkeypatch, started: bool) -> None:
    import sglang.srt.layers.layer_boundary.residual as residual
    stream = SimpleNamespace(export=lambda out: (out, None), residual="written" if started else None, pending=None)
    monkeypatch.setattr(residual, "batch", SimpleNamespace(set_written=lambda x, fb: x, stream_of=lambda fb: stream))


@pytest.fixture
def plain_stream(monkeypatch):
    """SGLang's residual stream as plain hidden states, mid-stack: a layer wrote it."""
    _stream(monkeypatch, True)


@pytest.fixture
def new_stream(monkeypatch):
    """The stream at the layer stack's entry, not started: its input is the embedding."""
    _stream(monkeypatch, False)


def _widening(scale: float) -> _Layer:
    """A layer whose first stage starts the stack's stream by widening its input in two, as hyper-connections do."""
    from sglang.srt.layers.layer_boundary.stage import StageBoundary
    layer = _Layer(scale)
    layer.stage = StageBoundary.__new__(StageBoundary)
    layer.stage.declaration = SimpleNamespace(read=SimpleNamespace(init_residual=lambda h: torch.cat([h, h])))
    return layer


def _batch(mode: str):
    return SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: mode == "decode", is_target_verify=lambda: mode == "verify"))


@pytest.mark.parametrize("mode", ["decode", "verify"])
def test_triple_matches_the_formula(plain_stream, mode):
    """On decode steps, and on speculative decoding's verify passes: every member reads h."""
    a, b, c = _Layer(0.5), _Layer(0.7), _Layer(0.9)
    h = torch.tensor([0.1, -0.4, 0.3], dtype=torch.float64)
    group, fb = [[a], [b], [c]], _batch(mode)
    got = plugin._member(group, a, h, fb)
    assert torch.allclose(got, (a(h, fb) + (b(h, fb) - h) + (c(h, fb) - h)).to(got.dtype))
    assert plugin._member(group, b, got, fb) is got
    assert plugin._member(group, c, got, fb) is got


@pytest.mark.parametrize("mode", ["decode", "verify"])
def test_blocks_run_their_layers_in_sequence(plain_stream, mode):
    """Blocks of two: each runs its layers one after the other on h, and the step adds their changes."""
    a, b, c, d = _Layer(0.5), _Layer(0.7), _Layer(0.9), _Layer(0.3)
    h = torch.tensor([0.1, -0.4, 0.3], dtype=torch.float64)
    group, fb = [[a, b], [c, d]], _batch(mode)
    got = plugin._member(group, a, h, fb)
    assert torch.allclose(got, (b(a(h, fb), fb) + (d(c(h, fb), fb) - h)).to(got.dtype))
    assert all(plugin._member(group, x, got, fb) is got for x in (b, c, d))


@pytest.mark.parametrize("mode", ["decode", "verify"])
def test_a_group_at_the_stacks_entry_reads_the_stream_it_starts(new_stream, mode):
    """At the layer stack's entry h is the embedding: every member reads the stream the stack starts from it, as its
    first stage makes it (Qwen4's hyper-connections widen it into 4 streams), and the step adds changes to that."""
    a, b, c, d = (_widening(s) for s in (0.5, 0.7, 0.9, 0.3))
    h = torch.tensor([0.1, -0.4, 0.3], dtype=torch.float64)
    w, fb = torch.cat([h, h]), _batch(mode)
    got = plugin._member([[a, b], [c, d]], a, h, fb)
    assert torch.allclose(got, (b(a(w, fb), fb) + (d(c(w, fb), fb) - w)).to(got.dtype))


def test_prefill_runs_layers_alone(plain_stream):
    a, b = _Layer(0.5), _Layer(0.7)
    h = torch.tensor([0.1, -0.4])
    assert torch.equal(plugin._member([[a], [b]], b, h, _batch("extend")), b(h, None))
