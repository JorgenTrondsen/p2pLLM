"""scan, then eval, end to end through the command line: tiny models and a small JSONL dataset, on the first GPU of
CUDA_VISIBLE_DEVICES. Needs a tokenizer in P2P_TEST_TOKENIZER, as test_sglang does."""
import json
import os

import pytest
from test_sglang import _checkpoint

from p2p import data
from p2p.scan import blocks, in_layers, moves
from p2p.cli import main


@pytest.mark.parametrize("kind", ["qwen3", "gemma4", "qwen3_5_moe"])
def test_scan_then_eval(tmp_path, kind):
    questions = tmp_path / "questions.jsonl"
    questions.write_text("".join(json.dumps({"question": f"What is {i} + 1?", "answer": str(i + 1)}) + "\n" for i in range(8)))
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    common = ["--model", _checkpoint(kind), "--data", str(questions), "--gpus", gpu, "--batch", "4",
              "--max-total-tokens", "4096", "--mem-fraction", "0.5"]
    scan, exact, planned = (str(tmp_path / d) for d in ("scan", "exact", "planned"))

    assert main(["scan", *common, "--out", scan, "--n", "4", "--max-sol", "16"]) == 0
    rows = json.load(open(f"{scan}/trajectory.json"))["rows"]
    assert [r["k"] for r in rows] == [1, 2] and rows[0]["tried"] == 3     # 2-layer blocks: up to half the 4; every pair
    nodes, before = blocks(8, 2), []
    for r in rows:
        plan = json.load(open(f"{scan}/plans/k{r['k']}.json"))
        assert plan["groups"] == r["groups"]
        assert r["groups"] in [in_layers(m, nodes) for m in moves(before, 4)]     # one step further than the one before
        before = [[m[0] // 2 for m in g] for g in r["groups"]]

    assert main(["eval", *common, "--out", exact, "--max-new", "8"]) == 0
    assert main(["eval", *common, "--out", planned, "--max-new", "8", "--plan", f"{scan}/plans/k2.json",
                 "--against", exact]) == 0
    assert len(data.lines(f"{planned}/shard_*.jsonl")) == 8


def test_eval_with_drafts(tmp_path, capsys):
    """The tiny model drafts for itself."""
    questions, model, out = tmp_path / "questions.jsonl", _checkpoint("qwen3"), str(tmp_path / "spec")
    questions.write_text("".join(json.dumps({"question": f"What is {i} + 1?", "answer": str(i + 1)}) + "\n" for i in range(8)))
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    assert main(["eval", "--model", model, "--data", str(questions), "--gpus", gpu, "--batch", "4", "--max-total-tokens", "4096",
                 "--mem-fraction", "0.5", "--out", out, "--max-new", "8", "--draft", model, "--draft-k", "3"]) == 0
    assert any(r["passes"] for r in data.lines(f"{out}/shard_*.jsonl"))
    assert "tokens per pass" in capsys.readouterr().out
