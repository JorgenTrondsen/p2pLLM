"""Streaming a verify pass in pieces (p2p.stream): where a pass is cut, when its first rows settle it, and (one GPU) each
piece as SGLang's verify of the pass's first tokens, whose new rows are the whole pass's, within rounding."""
import json
import random

import pytest
import torch


def test_pieces_are_where_a_pass_is_cut():
    from p2p.stream import pieces
    assert pieces(6, 1) == [1, 2, 3, 4, 5, 6] and pieces(6, 4) == [4, 6] and pieces(6, 6) == [6] and pieces(3, 8) == [3]
    assert pieces(12, (1, 2, 4)) == [1, 3, 7, 11, 12] and pieces(1, (1, 2, 4)) == [1] and pieces(6, (2,)) == [2, 4, 6]


def test_a_pass_takes_the_rows_of_its_branch():
    """The accepted branch's rows, the root first, as the model's choices follow the tree."""
    from p2p.stream import branch
    tree = [5, 7, 8, 9, 4], [1, 3, -1, 4, -1], [-1, 2, -1, -1, -1]
    assert branch(*tree, [7, 9, 0, 4, 1]) == [0, 1, 3, 4] and branch(*tree, [8, 0, 1]) == [0, 2] and branch(*tree, [6]) == [0]


def test_a_tree_is_laid_out_by_value_and_learns_from_its_passes():
    """Two candidates a step, three steps: candidate j's parent is parents[j // 2] (SGLang's layout). With nothing
    learned a row's value is the drafter's score, and laid out by it the tree keeps parents first; a key learned to be
    rarely accepted sends its candidate's subtree back. A pass then counts the rows whose parent is on its accepted
    branch, accepted where the model chose their token, sent or not."""
    from p2p.stream import KEYS, QBINS, learn, table, valued
    scores = torch.tensor([[0.6, 0.3, 0.27, 0.21, 0.24, 0.015, 0.216, 0.027, 0.144, 0.072]])
    score_list = [scores[:, :2].view(1, 1, 2), scores[:, 2:].view(1, 4, 2)]
    parents, index, none = torch.tensor([[-1, 0, 1, 2, 4]]), torch.tensor([[0, 1, 2, 3, 4]]), torch.full((KEYS,), -1.0)
    idx, values, keys, qs, ups = valued(score_list, parents, index, none)
    assert idx.tolist() == [[0, 1, 2, 4, 3]] and ups.tolist() == [[0, 0, 1, 2, 1]]
    assert torch.allclose(values, torch.tensor([[0.6, 0.3, 0.27, 0.24, 0.21]], dtype=values.dtype))
    first = (1 * (len(QBINS) + 1) + 6) * 4      # depth 1, q 0.6 in [0.5, 0.7), first of its siblings
    assert keys[0, 0].item() == first and torch.allclose(qs[0], torch.tensor([0.6, 0.3, 0.45, 0.8, 0.35]))
    rare = none.clone()
    rare[first] = 0.1
    idx2, values2, _, _, ups2 = valued(score_list, parents, index, rare)
    assert idx2.tolist() == [[1, 4, 0, 2, 3]] and ups2.tolist() == [[0, 1, 0, 3, 3]]
    assert (values2 >= 0.2).sum().item() == 2   # at a threshold of 0.2 the pass sends the root and two rows
    cal, k, q = [[0] * KEYS, [0] * KEYS, [0.0] * KEYS], keys[0].tolist(), qs[0].tolist()
    learn(cal, k, q, ups[0].tolist(), [10, 11, 12, 13, 14, 15], [12, 99, 77], [0, 2])
    # rows 1 and 2 (the root's children) and 4 (row 2's): the model chose row 2's token, not row 1's or row 4's
    assert sum(cal[1]) == 3 and sum(cal[0]) == 1 and cal[0][k[1]] == 1
    t = table(cal)
    assert abs(t[k[1]] - (1 + 4 * q[1]) / 5) < 1e-6 and t[k[0]] == 0.0 + 4 * q[0] / 5 and t[KEYS - 1] == -1.0


def test_a_pass_is_settled_where_its_accepted_branch_ends():
    """The root (token 5) with children 7 and 8 (rows 1, 2); row 1 has the child 9 (row 3), row 3 the child 4 (row 4)."""
    from p2p.stream import settled
    tree = [5, 7, 8, 9, 4], [1, 3, -1, 4, -1], [-1, 2, -1, -1, -1]
    assert settled(*tree, [6]) == (0, 0)                    # the model's choice at the root isn't drafted
    assert settled(*tree, [8]) == (None, 2)                 # it is row 2's token: that row is needed
    assert settled(*tree, [8, 0, 1]) == (2, 2)              # and row 2 has no children
    assert settled(*tree, [7, 9]) == (None, 3)              # the branch goes on beyond the rows that have come
    assert settled(*tree, [7, 9, 0, 4]) == (None, 4)
    assert settled(*tree, [7, 9, 0, 3]) == (3, 3)
    assert settled(*tree, [7, 9, 0, 4, 1]) == (4, 4)        # the whole tree always settles


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("size,together", [(1, 1), (2, 1), (4, 1), (2, 3), (1, 3)],
                         ids=["1", "2", "4", "2 of 3 requests", "1 of 3 requests"])
def test_each_piece_gives_the_whole_pass_rows(tmp_path, size, together):
    """Tiny Qwen3.5 (linear and full attention) drafting a tree with its MTP layer: 2 candidates a step, 3 steps, 6
    tokens a pass, in bfloat16 as SGLang's tree convolution kernel needs. One request at a time, or three at once, so
    that a pass verifies several requests' trees and a piece is the first tokens of each."""
    from test_spec import _with_mtp
    from p2p.engine import Model, speculative
    path = _with_mtp()
    rng = random.Random(0)
    prompts = [[rng.randrange(1000, 20000) for _ in range(8 + 5 * i)] for i in range(3)]
    params = {"temperature": 0, "max_new_tokens": 16, "ignore_eos": True}
    m = Model(path, tp=1, batch=together, max_total_tokens=4096, skip_server_warmup=True, dtype="bfloat16",
              **speculative(path, "mtp", 3, topk=2, tokens=6))
    try:
        m.rpc("p2p_stream_check", size=size)
        for p in ([prompts] if together > 1 else [[p] for p in prompts]):
            m.engine.generate(input_ids=p, sampling_params=[params] * len(p))
        m.rpc("p2p_stream_check", path=f"{tmp_path}/found.json")
    finally:
        m.close()
    found = json.load(open(f"{tmp_path}/found.json"))
    assert len(found) >= 3 and all(len(f) == len(range(0, 6, size)) for f in found)
    assert max(p["requests"] for f in found for p in f) == together
    one = [p for f in found for p in f if p["rows"][1] == 1]     # a piece of the root alone
    rest = [p for f in found for p in f if p["rows"][1] > 1]
    worst = lambda ps: {k: max(p[k] for p in ps) for k in ("logits", "hidden")} if ps else {}
    print(f"\npieces of {size}: {len(found)} passes, largest difference from the whole pass: the root alone "
          f"{worst(one)}, the rest {worst(rest)}")
    # Exact, but for a piece of one token, whose matmuls take cuBLAS's one-row path and round otherwise; several
    # requests' pieces are matmuls of other row counts than their whole pass (8, 16 rows of 24): they round otherwise
    # too, by as much (a request's rows taken wrong would be off by about the rows' size).
    if together == 1:
        assert all(v == 0 for v in worst(rest).values())
    assert all(v < 5e-2 for v in worst(one).values()) and all(v < 1e-1 for v in worst(rest).values())
