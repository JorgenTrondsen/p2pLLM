"""One request at a time through SGLang's pipeline parallelism: ms per token and per pass.

    bench/pp/netns.sh D python bench/pp/bench.py --model M --pp 4 --out results.jsonl [--draft mtp]
        [--plan plan.json [--calib calib.pt] [--spread 0 [--split 4] [--replicas dir]]] [--partition 1,1,2,4] [--gsm8k n]
        [--together 2]

--plan installs a plan (without --calib it must keep every weight); --spread and --split place it on the ranks
(p2p.route), --partition sets the layers per rank otherwise. ms per token = (time for 96 new tokens - time for 32) / 64,
median of --repeats; with drafting, ms per pass likewise from SGLang's verify-pass counts. The prompt is 32 random
tokens, or the first n GSM8K questions, whose drafts are accepted as real text's are. --together then sends the prompts
that many at once and gives each request's ms per pass beside the same alone (--alone: the first n prompts timed alone).
Appends one JSON row to --out.
"""
import argparse
import json
import os
import random
import statistics
import time


def arguments(p: argparse.ArgumentParser) -> None:
    """The deployment's options (bench/pp/overhead.py takes them too)."""
    p.add_argument("--model", required=True)
    p.add_argument("--name", default="", help="the model's name in the results (default: the path's last part)")
    p.add_argument("--pp", type=int, default=4)
    p.add_argument("--draft", default="")
    p.add_argument("--draft-k", type=int, default=16)
    p.add_argument("--draft-topk", type=int, default=1, help="candidates kept per draft step: above 1, a tree")
    p.add_argument("--draft-tokens", type=int, default=0, help="tokens a tree's pass verifies (default k + 1)")
    p.add_argument("--token-map", default="", help="draft over these token ids only: a file (SGLang's "
                   "speculative_token_map; bench/pp/hot_tokens.py writes one); default all of them")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--max-total-tokens", type=int, default=8192)
    p.add_argument("--mem-fraction", type=float, default=0.85)
    p.add_argument("--log-level", default="warning", help="SGLang's (info: its free GPU memory at each start-up stage)")
    p.add_argument("--watchdog-timeout", type=float, default=300.0, help="SGLang's: s a scheduler may go without a "
                   "step (a rank's first streamed pass compiles every piece length, up to 30 s each)")
    p.add_argument("--plan", default="")
    p.add_argument("--calib", default="")
    p.add_argument("--spread", default="")
    p.add_argument("--split", default="")
    p.add_argument("--partition", default="")
    p.add_argument("--replicas", default="", help="replicas prepared ahead of time (p2p replicas), for --spread")
    p.add_argument("--replica-form", default="compact")
    p.add_argument("--batch", type=int, default=4, help="SGLang's max running requests (drafting on one GPU: 1, as its "
                   "linear-attention state is kept per request and drafted token)")
    p.add_argument("--cuda-graph", action="store_true", help="SGLang's CUDA graphs (no plan: our routing runs eager)")
    p.add_argument("--chunked-prefill", type=int, default=0, help="SGLang's chunked prefill: a prompt goes in passes of "
                   "at most this many tokens (default SGLang's)")
    p.add_argument("--micro-batch", type=int, default=0, help="requests in one of SGLang's microbatches, so in one pass "
                   "(default SGLang's: --batch over --pp)")


def engine(a):
    """The deployment that a's options describe, started, with its plan installed."""
    if a.spread:
        os.environ["P2P_PP_SPREAD"], os.environ["P2P_PP_PLAN"], os.environ["P2P_PP_SPLIT"] = a.spread, a.plan, a.split
        if a.calib:
            os.environ["P2P_PP_CALIB"] = a.calib            # a rank that runs pruned groups whole installs them at start
    if a.replicas:
        os.environ["P2P_PP_REPLICAS"], os.environ["P2P_PP_REPLICA_FORM"] = a.replicas, a.replica_form
    if a.partition:
        os.environ["SGLANG_PP_LAYER_PARTITION"] = a.partition
    if a.draft:
        os.environ["SGLANG_ENABLE_PP_SPEC"] = "1"
    from p2p.engine import Model, speculative
    m = Model(a.model, tp=1, batch=a.batch, pp_size=a.pp, max_total_tokens=a.max_total_tokens, mem_fraction_static=a.mem_fraction,
              skip_server_warmup=True, dtype=a.dtype, disable_cuda_graph=not a.cuda_graph, log_level=a.log_level,
              watchdog_timeout=a.watchdog_timeout,
              **({"pp_max_micro_batch_size": a.micro_batch} if a.micro_batch else {}),
              **({"chunked_prefill_size": a.chunked_prefill} if a.chunked_prefill else {}),
              **speculative(a.model, a.draft, a.draft_k if a.draft else 0, a.draft_topk, a.draft_tokens, a.token_map))
    if a.calib:
        m.rpc("p2p_load_calibration", path=a.calib)
    if a.plan:
        m.rpc("p2p_plan", plan=json.load(open(a.plan)))
    if a.spread and a.draft:
        _warm(m, a)
    return m


def _warm(m, a) -> None:
    """As SGLang's server warm-up p2p_pieces (p2p.route._warm_up), which an Engine doesn't run: one request, then each
    number at once a microbatch holds, so that every rank compiles every piece length before anything is timed."""
    rng, most = random.Random(0), a.micro_batch or max(1, a.batch // a.pp)
    for k in range(1, most + 1):
        m.engine.generate(input_ids=[[rng.randrange(1000, 20000) for _ in range(32)] for _ in range(k)],
                          sampling_params={"temperature": 0, "max_new_tokens": 48, "ignore_eos": True})


def _streamed(m, prompts: list, tokens: int) -> list:
    """The prompts sent at once and streamed: per request, its first and last outputs' times and token counts, its
    outputs, verify passes (SGLang's, at the end) and ids. First output to last is its decode, without the prefill."""
    got = [None] * len(prompts)
    for c in m.engine.generate(input_ids=prompts, stream=True, sampling_params={
            "temperature": 0, "max_new_tokens": tokens, "ignore_eos": True}):
        t, i, n = time.perf_counter(), c.get("index", 0), c["meta_info"]["completion_tokens"]
        g = got[i] = got[i] or {"t0": t, "n0": n, "outputs": 0}
        g.update(t1=t, n1=n, outputs=g["outputs"] + 1, ids=c["output_ids"], passes=c["meta_info"].get("spec_verify_ct"),
                 rid=c["meta_info"].get("id"))
    return got


def _together(m, prompts: list, n: int, repeats: int, alone: dict) -> dict:
    """The prompts sent n at once, streamed. Per request: ms per pass and per token from its first output to its last
    (_streamed: on slow links the prefill is most of a request's time, and varies) beside the same alone (96 new tokens
    against 32), and whether its 96 tokens are the ones it gave alone."""
    got = {i: [] for i in range(len(prompts))}
    m.engine.generate(input_ids=prompts[:n], sampling_params={"temperature": 0, "max_new_tokens": 8})   # warm up: new links
    for _ in range(repeats):
        for at in range(0, len(prompts), n):
            for i, o in enumerate(_streamed(m, prompts[at:at + n], 96), at):
                got[i].append(o)
    each, timed = range(len(prompts)), {i for i, _ in alone}
    med = lambda i, f: statistics.median(f(o) for o in got[i])
    was = [statistics.median(r["s"] for r in alone[i, 96]) - statistics.median(r["s"] for r in alone[i, 32])
           if i in timed else None for i in each]
    was_passes = [alone[i, 96][-1]["passes"] - alone[i, 32][-1]["passes"] if i in timed else None for i in each]
    per = lambda seconds, count: [1000 * x / c if x is not None and c else None for x, c in zip(seconds, count)]
    ids = lambda i: got[i][-1]["ids"]
    return {"n": n, "ms_per_pass": [med(i, lambda o: 1000 * (o["t1"] - o["t0"]) / max(1, o["outputs"] - 1)) for i in each],
            "ms_per_token": [med(i, lambda o: 1000 * (o["t1"] - o["t0"]) / max(1, o["n1"] - o["n0"])) for i in each],
            "alone_ms_per_pass": per(was, was_passes), "alone_ms_per_token": per(was, [64] * len(was)),
            "same": [ids(i) == alone[i, 96][-1]["ids"] if i in timed else None for i in each],
            "agree": [next((j for j, (a, b) in enumerate(zip(ids(i), alone[i, 96][-1]["ids"])) if a != b), 96)
                      if i in timed else None for i in each],     # tokens before a request parts from what it gave alone
            "streamed": {i: v for i, v in got.items()}}


def main() -> None:
    p = argparse.ArgumentParser()
    arguments(p)
    p.add_argument("--gsm8k", type=int, default=0, help="time on the first n GSM8K questions, not a random prompt")
    p.add_argument("--together", type=int, default=1, help="then send the prompts this many at once too: each request's "
                   "ms per pass beside the same alone")
    p.add_argument("--alone", type=int, default=0, help="time only the first n prompts alone (default all)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    m = engine(a)
    if a.gsm8k:
        from p2p import data
        prompts = [data.prompt_ids(m.tok, r["question"]) for r in data.load("gsm8k")[:a.gsm8k]]
    else:
        rng = random.Random(0)
        prompts = [[rng.randrange(1000, 20000) for _ in range(32)]]
    timed = range(a.alone or len(prompts))
    runs = {(i, n): [] for i in timed for n in (32, 96)}
    m.engine.generate(input_ids=[prompts[0]], sampling_params={"temperature": 0, "max_new_tokens": 8})    # warm up
    for _ in range(a.repeats):
        for (i, n), rs in runs.items():
            t = time.perf_counter()
            o = m.engine.generate(input_ids=[prompts[i]], sampling_params={"temperature": 0, "max_new_tokens": n,
                                                                          "ignore_eos": True})[0]
            rs.append({"s": time.perf_counter() - t, "passes": o["meta_info"].get("spec_verify_ct", 0),
                       "ids": o["output_ids"]})
    together = _together(m, prompts, a.together, a.repeats, runs) if a.together > 1 else None
    m.close()
    med = {k: statistics.median(r["s"] for r in rs) for k, rs in runs.items()}
    last = {k: rs[-1] for k, rs in runs.items()}
    each_ids = [last[i, 96]["ids"] for i in timed]
    tokens = (96 - 32) * len(timed)
    passes = sum(last[i, 96]["passes"] - last[i, 32]["passes"] for i in timed)
    med = {n: sum(med[i, n] for i in timed) for n in (32, 96)}
    last = {n: last[timed[-1], n] for n in (32, 96)}
    row = {"model": a.name or os.path.basename(a.model.rstrip("/")), "pp": a.pp, "draft": a.draft,
           "plan": a.plan, "spread": a.spread, "split": a.split, "partition": a.partition,
           "replicas": a.replica_form if a.replicas else "", "cuda_graph": a.cuda_graph,
           "draft_k": a.draft_k if a.draft else 0, "draft_topk": a.draft_topk, "draft_tokens": a.draft_tokens, "token_map": a.token_map, "delay_ms": float(os.environ.get("P2P_NET_DELAY_MS", "nan")),   # netns.sh's
           "gsm8k": a.gsm8k, "stream": os.environ.get("P2P_PP_STREAM", ""), "early": os.environ.get("P2P_PP_EARLY", "1"),
           "mbps": float(os.environ.get("P2P_PP_MBPS", "0") or 0),
           "ms_per_token": 1000 * (med[96] - med[32]) / tokens,
           "ms_per_pass": 1000 * (med[96] - med[32]) / passes if passes else None,
           "tokens_per_pass": tokens / passes if passes else None,
           "seconds": {f"{i}:{n}": [r["s"] for r in rs] for (i, n), rs in runs.items()},
           "ids": last[96]["ids"], "each_ids": each_ids, "rows": os.environ.get("P2P_PP_ROWS", ""), "together": together}
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps({k: row[k] for k in ("draft", "delay_ms", "ms_per_token", "ms_per_pass", "tokens_per_pass")}
                     | ({"together": {k: together[k] for k in ("ms_per_pass", "alone_ms_per_pass", "same")}}
                        if together else {})))


if __name__ == "__main__":
    main()
