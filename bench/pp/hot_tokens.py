"""The token ids a smaller drafting vocabulary keeps, for SGLang's --speculative-token-map (p2p.engine.speculative's
token_map): the drafter's output head then reads only their rows of the table, so a draft step costs that share of the
head's read. The model still verifies over its whole vocabulary, so its output is unchanged; a token outside the map is
never drafted, and a pass ends there.

    python bench/pp/hot_tokens.py --model M --text shard.parquet [--tokens 20000000] [--sizes 16384,32768,65536]
        [--outputs 'runs/q38/exact/shard_*.jsonl' --from-id 128] --out runs/hot/hot

Counts token frequencies in three sources, each weighed the same: the documents of --text (a `text` column), GSM8K's
training problems with their solutions, and (--outputs: p2p eval's shards) what the model itself wrote for the problems
from --from-id on, so the ones before it stay unseen for measuring. Writes <out>_<size>.pt for each size: the most
frequent ids and every special token, as SGLang's load_token_map reads them. Prints the share of each source's tokens
each size covers, and of the unseen problems' output.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch


def main() -> None:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--text", required=True)
    p.add_argument("--tokens", type=int, default=20_000_000, help="tokens of --text to count")
    p.add_argument("--sizes", default="16384,32768,65536")
    p.add_argument("--outputs", default="", help="p2p eval shards of the model's own output (rows with id and ids)")
    p.add_argument("--from-id", type=int, default=128, help="count --outputs from this problem on")
    p.add_argument("--out", required=True, help="files <out>_<size>.pt, for SGLang's --speculative-token-map")
    a = p.parse_args()
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from p2p import data
    tok = AutoTokenizer.from_pretrained(a.model)
    sources = {}

    def count(name: str, ids: list) -> None:
        sources.setdefault(name, np.zeros(len(tok), dtype=np.int64))
        np.add.at(sources[name], np.concatenate([np.asarray(x, dtype=np.int64) for x in ids]), 1)

    encode = lambda texts: tok(texts, add_special_tokens=False)["input_ids"]
    train = load_dataset("openai/gsm8k", "main", split="train")
    count("gsm8k train", encode([r["question"] + data.GSM8K_SUFFIX + "\n" + r["answer"] for r in train]))
    docs = [r["text"] for r in data._rows(a.text)]
    for at in range(0, len(docs), 512):
        count("text", encode(docs[at:at + 512]))
        if sources["text"].sum() >= a.tokens:
            break
    unseen = None
    if a.outputs:
        rows = [json.loads(line) for f in sorted(glob.glob(a.outputs)) for line in open(f)]
        count("outputs", [r["ids"] for r in rows if r["id"] >= a.from_id])
        unseen = np.zeros(len(tok), dtype=np.int64)
        np.add.at(unseen, np.concatenate([np.asarray(r["ids"], dtype=np.int64) for r in rows if r["id"] < a.from_id]), 1)
    print(", ".join(f"{name}: {c.sum()} tokens" for name, c in sources.items()))
    share = sum(c / c.sum() for c in sources.values())
    special = sorted(set(tok.all_special_ids) | set(tok.get_added_vocab().values()))
    order = np.argsort(-share, kind="stable")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    for size in (int(x) for x in a.sizes.split(",")):
        keep = sorted(set(order[:size - len(special)].tolist()) | set(special))
        torch.save(keep, f"{a.out}_{size}.pt")
        covered = {name: c[keep].sum() / c.sum() for name, c in sources.items()}
        if unseen is not None:
            covered["unseen outputs"] = unseen[keep].sum() / unseen.sum()
        print(f"{a.out}_{size}.pt: {len(keep)} ids ({len(special)} special); covers "
              + ", ".join(f"{name} {x:.3%}" for name, x in covered.items()))


if __name__ == "__main__":
    main()
