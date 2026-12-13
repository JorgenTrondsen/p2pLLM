"""The scan's plans one step further (p2p.scan.moves): against every plan of pairs by brute force; blocks of layers as
nodes."""
import itertools
import random

import pytest

from p2p.scan import blocks, in_layers, moves


def _plans(L: int) -> list:
    """Every plan of layers 0..L-1 into single layers and pairs, as groups in layer order."""
    out = []
    for n in range(1, L + 1):
        for sizes in itertools.product((1, 2), repeat=n):
            if sum(sizes) == L:
                starts = itertools.accumulate(sizes[:-1], initial=0)
                out.append([list(range(p, p + k)) for p, k in zip(starts, sizes) if k > 1])
    return out


@pytest.mark.parametrize("seed", range(5))
def test_moves_are_the_plans_one_hop_further_that_keep_every_group(seed):
    L, plans = 9, _plans(9)
    groups = random.Random(seed).choice([p for p in plans if len(p) <= 3])
    got = moves(groups, L)
    # one new pair: every group stays as it is
    want = [p for p in plans if len(p) == len(groups) + 1 and all(g in p for g in groups)]
    assert sorted(got) == sorted(want) and len(got) == len({str(p) for p in got})


def test_moves_from_the_exact_model_are_every_pair():
    assert moves([], 4) == [[[0, 1]], [[1, 2]], [[2, 3]]]


def test_pairs_do_not_grow():
    assert moves([[1, 2]], 4) == []
    assert moves([[0, 1]], 4) == [[[0, 1], [2, 3]]]


def test_blocks_are_the_exact_deployments_nodes():
    assert blocks(8, 2) == [[0, 1], [2, 3], [4, 5], [6, 7]] and blocks(5, 2) == [[0, 1], [2, 3], [4]]
    assert blocks(3, 1) == [[0], [1], [2]]


def test_groups_of_blocks_in_layers():
    """Members are blocks of layers; with single layers, plain layer ids as plans had them."""
    assert in_layers([[0, 1], [2, 3, 4]], blocks(10, 2)) == [[[0, 1], [2, 3]], [[4, 5], [6, 7], [8, 9]]]
    assert in_layers([[0, 1]], blocks(4, 1)) == [[0, 1]]
