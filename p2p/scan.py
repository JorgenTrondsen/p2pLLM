"""p2p scan: which layers to run in parallel at the least KL, one step saved at a time. p2p kl: a plan's KL.

A node holds a block of --block consecutive layers, run in sequence; the exact model is one step a block. A group is a
pair of neighbouring blocks run in parallel on their own nodes in one step, each reading the step's input: it saves a
step.
"""
from __future__ import annotations

import contextlib
import glob
import hashlib
import json
import os

from p2p import data
from p2p.engine import Workers, solution


def _items(a, tok) -> list:
    """The first a.n problems with at least a.min_sol solution tokens: {"id", "prompt", "sol"}, shortest first."""
    questions = {r["id"]: r["question"] for r in data.load(a.data)}
    rows = sorted((r for r in data.lines(a.solutions) if len(r["ids"]) >= a.min_sol), key=lambda r: r["id"])[:a.n]
    items = [{"id": r["id"], "prompt": data.prompt_ids(tok, questions[r["id"]]), "sol": r["ids"][:a.max_sol]} for r in rows]
    return sorted(items, key=lambda r: len(r["prompt"]) + len(r["sol"]))


def _prepare(a, m, k: int) -> None:
    """Shapes, exact solutions and the reference, each only if missing."""
    m.rpc("p2p_shapes", path=f"{a.out}/shapes.json")
    if not glob.glob(a.solutions):
        rows = data.load(a.data)[:a.n]
        outs = m.generate([data.prompt_ids(m.tok, r["question"]) for r in rows], a.max_sol)
        with open(a.solutions, "w") as f:
            for r, o in zip(rows, outs):
                f.write(json.dumps({"id": r["id"], "ids": solution(o)}) + "\n")
    if not os.path.exists(a.reference):
        m.record_reference(_items(a, m.tok), a.reference)


def _setup(a) -> None:
    a.solutions = a.solutions or f"{a.out}/solutions.jsonl"
    a.reference = f"{a.out}/reference_{a.n}_{a.max_sol}_{a.min_sol}.pt"
    a.results = f"{a.out}/passes{a.draft_k}" if a.draft_k else f"{a.out}/results"     # the two never mix
    os.makedirs(a.out, exist_ok=True)
    if not glob.glob(a.solutions) or not all(map(os.path.exists, [f"{a.out}/shapes.json", a.reference])):
        with contextlib.closing(Workers(a, _prepare, 1)) as w:
            w.run([()])


def _results(a) -> dict:
    return {r["name"]: r for r in data.lines(f"{a.results}_*.jsonl")}


def _measure(a, m, k: int, arms: list) -> None:
    """Measure arms on worker k's model, each saved to its results file as it comes."""
    m.rpc("p2p_load_reference", path=a.reference)
    items = _items(a, m.tok)
    for arm in arms:
        row = {**m.measure(items, arm.get("plan")), **arm}
        with open(f"{a.results}_{k}.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{arm['name']}] KL {row['kl']:.5f}  top-1 {row['top1']:.4f}", flush=True)


def measure(a, arms: list, workers: Workers) -> dict:
    """Measure the arms not yet in the results on workers (of _measure); {arm name: result}."""
    saved = _results(a)
    todo = list({x["name"]: x for x in arms if x["name"] not in saved}.values())
    if todo:
        workers.run([(todo[k::workers.n],) for k in range(workers.n)])
    return _results(a)


def moves(groups: list, L: int) -> list:
    """Every plan of blocks 0..L-1 that saves one step more than groups: a new pair of neighbours that run alone.
    Each plan's groups are in order."""
    alone = set(range(L)) - {i for g in groups for i in g}
    return [sorted(groups + [[s, s + 1]]) for s in range(L - 1) if {s, s + 1} <= alone]


def blocks(L: int, size: int) -> list:
    """Layers 0..L-1 as the exact deployment's nodes: size consecutive layers each (the last may hold fewer)."""
    return [list(range(i, min(i + size, L))) for i in range(0, L, size)]


def in_layers(groups: list, nodes: list) -> list:
    """Groups of blocks as a plan's groups: each member a block's layers, or a layer alone where blocks are single."""
    single = all(len(x) == 1 for x in nodes)
    return [[nodes[b][0] if single else nodes[b] for b in g] for g in groups]


def _whole(model: str, steps: int, groups: list) -> dict:
    plan = {"model": model, "groups": groups}
    return {"name": f"plan_S{steps}_{hashlib.sha1(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:8]}",
            "plan": plan}


def scan(a) -> int:
    """From the exact model, one step saved at a time up to --most: every way to save it (moves) measured whole,
    the lowest kept: <out>/plans/k<k>.json, and the KL by k in <out>/trajectory.json. Replayed on the saved results,
    so a stopped scan resumes."""
    _setup(a)
    L = len(json.load(open(f"{a.out}/shapes.json")))
    nodes = blocks(L, a.block)
    n = len(nodes)
    os.makedirs(f"{a.out}/plans", exist_ok=True)
    groups, rows = [], []
    with contextlib.closing(Workers(a, _measure, n)) as workers:
        for k in range(1, (a.most or n // 2) + 1):
            arms = [(m, _whole(a.model, n - k, in_layers(m, nodes))) for m in moves(groups, n)]
            if not arms:
                break
            got = measure(a, [{"name": "exact"}] + [w for _, w in arms], workers)   # exact: the floor, measured once
            floor = got["exact"]["kl"]
            groups, best = min(arms, key=lambda x: got[x[1]["name"]]["kl"])
            r = got[best["name"]]
            rows.append({"k": k, "steps": n - k, "kl": r["kl"] - floor, "top1": r["top1"], "tried": len(arms),
                         "groups": best["plan"]["groups"]})
            json.dump(best["plan"], open(f"{a.out}/plans/k{k}.json", "w"), indent=0)
            json.dump({"floor": floor, "layers": L, "block": a.block, "steps": n, "rows": rows},
                      open(f"{a.out}/trajectory.json", "w"), indent=1)
            print(f"k {k} ({n - k} steps): KL above the floor {rows[-1]['kl']:.5f} (floor {floor:.5f}), top-1 "
                  f"{r['top1']:.4f}, the lowest of {len(arms)}: {rows[-1]['groups']}", flush=True)
    print(f"plans -> {a.out}/plans/k<k>.json, KL by k -> {a.out}/trajectory.json", flush=True)
    return 0


def kl(a) -> int:
    """KL of one plan (and the exact floor) against the exact model."""
    _setup(a)
    plan = json.load(open(a.plan))
    with contextlib.closing(Workers(a, _measure, 2)) as workers:
        got = measure(a, [{"name": "exact"}, {"name": os.path.basename(a.plan), "plan": plan}], workers)
    floor, r = got["exact"]["kl"], got[os.path.basename(a.plan)]
    print(f"{r['name']}: KL {r['kl']:.5f}  above floor {r['kl'] - floor:.5f}  top-1 {r['top1']:.4f}  floor {floor:.5f}  {r['tokens']} tokens")
    return 0
