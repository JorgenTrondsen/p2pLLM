"""torchrun --nproc-per-node GPUS train.py MODEL OUT RECORDS..: trains the drafter of MODEL, a Hugging Face checkpoint with an
MTP layer, on the answers p2p-record wrote down. From random places in them it guesses 16 tokens on, and learns the
probabilities the model gave each next token; a guess counts by how likely those before it are to hold. With --type it
learns with its weights rounded as in the GGUF, so that it loses less there. OUT: a checkpoint of the drafter alone, at its
best on answers held out"""
import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint

from drafter import Drafter
from merge import GGMLQuantizationType, rounded

TOP = 32            # as in record.cpp
HELD_OUT = 128      # texts to measure on
FLOOR = 0.1         # the least a guess counts
ROUND = 25          # steps before the rounding is worked out anew


def record(width):
    return np.dtype([("token", "<i4"), ("pos", "<i4"), ("n_prompt", "<i4"), ("top", "<i4", TOP), ("p", "<f4", TOP),
                     ("state", "<i2", width)])


def batch(texts, places, rng):
    """texts padded to the longest, their lengths, and places in each answer: the last token before a chain of guesses"""
    def pad(key):
        out = np.zeros((len(texts), max(map(len, texts)), *texts[0][key].shape[1:]), texts[0][key].dtype)
        for row, x in zip(out, texts):
            row[:len(x)] = x[key]
        return torch.from_numpy(out)

    at = torch.tensor([rng.choices(range(x["n_prompt"][0] - 1, len(x) - 1), k=places) for x in texts])
    end = torch.tensor([[len(x)] for x in texts])
    x = pad("token").long(), pad("state").view(torch.bfloat16), pad("top").long(), pad("p"), at, end
    return [x.cuda() for x in x]


def loss(drafter, ahead, tokens, states, top, p, at, end):
    def guess(out, truth, i):
        """how far the guesses are from the model's probabilities, and how likely the true tokens are to the drafter"""
        logp = drafter.logits(out).log_softmax(-1)
        far = -(p.gather(1, i.expand(-1, -1, TOP)) * logp.gather(-1, top.gather(1, i.expand(-1, -1, TOP)))).sum(-1)
        return far, logp.gather(-1, truth[..., None])[..., 0].detach()

    total = weight = 0
    reach = torch.ones_like(at, dtype=torch.float)
    for i, out in enumerate(drafter(tokens, states, at, ahead)):
        there = at + i + 1 < end
        last = (at + i).clamp(max=tokens.shape[1] - 2)
        far, logp = checkpoint(guess, out, tokens.gather(1, last + 1), last[..., None], use_reentrant=False)
        w = there * reach.clamp(min=FLOOR)
        total, weight = total + (w * far).sum(), weight + w.sum()
        reach = reach * logp.exp()
    return total / weight


@torch.no_grad()
def chain(drafter, ahead, texts):
    """the tokens a chain of guesses gives on average: those that hold, and the model's own after them"""
    held = count = 0
    for x in texts:
        tokens, states, *_, at, end = batch([x], 64, random.Random(0))
        holds = torch.ones_like(at, dtype=torch.bool)
        for i, out in enumerate(drafter(tokens, states, at, ahead)):
            holds &= at + i + 1 < end
            holds &= drafter.logits(out).argmax(-1) == tokens.gather(1, (at + i + 1).clamp(max=tokens.shape[1] - 1))
            held += holds.sum()
        count += at.numel()
    sums = torch.stack([held, torch.tensor(count, device="cuda")])
    dist.all_reduce(sums)
    return 1 + (sums[0] / sums[1]).item()


@torch.no_grad()
def rounding(exact, to):
    """what rounding adds to each weight, worked out on the first GPU's computer for all"""
    added = {}
    for name, x in exact.items():
        add = added[name] = torch.zeros_like(x)
        if x.dim() > 1 and "gate.weight" not in name:       # vectors and the experts' router stay exact
            if dist.get_rank() == 0:
                add.copy_(torch.from_numpy(rounded(x.cpu().numpy(), to))).sub_(x)
            dist.broadcast(add, 0)
    return added


def save(drafter, model, out):
    out.mkdir(parents=True, exist_ok=True)
    for file in Path(model).iterdir():      # its config and tokenizer, for the converter
        if ".safetensors" not in file.name and not (out / file.name).exists():
            (out / file.name).symlink_to(file.resolve())
    save_file(drafter.weights(), out / "model.safetensors", metadata={"format": "pt"})


def main():
    a = argparse.ArgumentParser()
    a.add_argument("model")
    a.add_argument("out", type=Path)
    a.add_argument("records", nargs="+")
    a.add_argument("--steps", type=int, default=2000)
    a.add_argument("--every", type=int, default=250, help="steps between measurements")
    a.add_argument("--texts", type=int, default=24, help="texts a step, over all GPUs")
    a.add_argument("--places", type=int, default=64, help="chains a text")
    a.add_argument("--ahead", type=int, default=16, help="guesses a chain")
    a.add_argument("--lr", type=float, default=2e-5)
    a.add_argument("--type", help="the drafter's type in the GGUF, such as Q5_K")
    a = a.parse_args()
    dist.init_process_group("nccl")
    rank, ranks = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    say = print if rank == 0 else lambda *_, **__: None

    drafter = Drafter(a.model).cuda()
    texts = []
    for file in a.records:
        x = np.memmap(file, record(drafter.mtp.layers[0].hnorm.weight.numel()), "r")
        starts = np.flatnonzero(x["pos"] == 0)
        texts += [x[s:e] for s, e in zip(starts, [*starts[1:], len(x)]) if e - s > x["n_prompt"][s] + 8]
    random.Random(0).shuffle(texts)
    held_out, texts = texts[:HELD_OUT][rank::ranks], texts[HELD_OUT:]
    times = a.steps * a.texts / len(texts)
    say(f"{len(texts)} texts, {sum(map(len, texts))} tokens, {times:.1f} times over", flush=True)

    # the weights learn in 32 bits and run in 16
    weights = {name: x for name, x in drafter.named_parameters() if x.requires_grad}
    exact = {name: x.detach().float().clone() for name, x in weights.items()}
    added = dict.fromkeys(exact, 0)         # by the rounding

    @torch.no_grad()
    def put(added):
        for name, x in weights.items():
            x.copy_(exact[name] + added[name])

    if a.type:
        added = rounding(exact, GGMLQuantizationType[a.type])
        put(added)
    optimizer = torch.optim.AdamW(exact.values(), lr=a.lr, betas=(0.9, 0.95), fused=True)
    warm_up = min(100, a.steps // 10 + 1)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: min(1, (i + 1) / warm_up) * (0.55 + 0.45 * math.cos(math.pi * i / a.steps)))

    start, best, rng = time.time(), chain(drafter, a.ahead, held_out), random.Random(1)
    say(f"before: a chain: {best:.3f} tokens", flush=True)
    recent, order = [], []
    for step in range(1, a.steps + 1):
        if len(order) < a.texts:            # texts of like length together, in a new random order each time over
            groups = sorted(rng.sample(texts, len(texts)), key=lambda x: len(x) // 64)
            groups = [groups[i:i + a.texts] for i in range(0, len(groups), a.texts)]
            order = [x for group in rng.sample(groups, len(groups)) for x in group]
        mine, order = order[:a.texts][rank::ranks], order[a.texts:]
        value = loss(drafter, a.ahead, *batch(mine, a.places, random.Random(step * ranks + rank)))
        value.backward()
        for x, y in zip(exact.values(), weights.values()):
            x.grad, y.grad = y.grad.float() / ranks, None
            dist.all_reduce(x.grad)
        torch.nn.utils.clip_grad_norm_(exact.values(), 1.0)
        optimizer.step()
        schedule.step()
        if a.type and (step % ROUND == 0 or step == a.steps):
            added = rounding(exact, GGMLQuantizationType[a.type])
        put(added)
        recent.append(value.item())
        if step % a.every == 0 or step == a.steps:
            now = chain(drafter, a.ahead, held_out)
            say(f"step {step}, {time.time() - start:.0f} s: loss {np.mean(recent):.3f}, a chain: {now:.3f} tokens", flush=True)
            if now > best and rank == 0:
                put(dict.fromkeys(exact, 0))        # merge.py rounds them itself
                save(drafter, a.model, a.out)
                put(added)
            best, recent = max(best, now), []
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
