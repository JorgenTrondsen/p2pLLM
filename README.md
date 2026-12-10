# p2pLLM

Given a number of **steps** and a **replica size**, find which layers of a model to run in parallel, and how to shrink each replica, so the model loses as little accuracy as possible. Then serve the model with one layer per machine, where a token costs one network hop per step instead of one per layer.

When each layer sits on a different machine, every layer costs a network hop. Running a group of neighbouring layers at once costs one hop for the whole group, so fewer steps means less latency. Every member of a group reads the group's input `h`, and the last member's machine also holds a shrunk copy (a *replica*) of the member before it, which gives that member a better input:

```
h' = l_0(h) + Σ_{k>0} (l_k(x_k) − x_k)      x_k = replica(h) for the last member, h for the others
```

Replicas are shrunk with Wanda pruning, and budget shifting decides what percentage of weights each projection keeps. The project is a thin plugin on the [SGLang](https://github.com/sgl-project/sglang) wheel (0.5.23). SGLang provides the engine, batching, caches, kernels, speculative decoding and pipeline parallelism; the plugin adds the plan search, the replicas, and the routing that puts a plan's layers on separate machines.

The work has three parts:

1. **Find a plan** (`p2p scan`): which layers to group, and how to prune each replica.
2. **Check it** (`p2p eval`): accuracy and KL against the exact model, with or without speculative decoding.
3. **Deploy it** (SGLang's pipeline parallelism plus `P2P_PP_*` settings): one layer per node, each step one hop.

## Install

Needs Linux with glibc 2.34+, Python 3.11+, CUDA and `nvcc`. SGLang compiles its kernels on first use, and so does the replicas' kernel.

```bash
uv venv --python 3.12 .venv
VIRTUAL_ENV=$PWD/.venv uv pip install --prerelease=allow -e . pytest
source env.sh    # activates .venv and sets CUDA_HOME, PATH and HF_HOME; edit it if CUDA isn't in /usr/local/cuda
```

## Find a plan

```bash
p2p scan --model MODEL --data gsm8k --steps 32 --replica-size 0.40 \
    --calib-text text.parquet --calib-n 128 --calib-len 2048 \
    --tp 2 --batch 16 --mem-fraction 0.75 --max-total-tokens 70000 --out runs/x
```

`--calib-text` is a `.jsonl` or `.parquet` file with a `text` column, used for Wanda's calibration. On a sparse MoE model, use text like your dataset, but not the data you test on, because different topics route to different experts. The scan:

1. Generates exact solutions on the first `--n` problems (64 by default) and records the exact model's hidden states.
2. Collects calibration sums on the generic text.
3. Measures every budget split on sample layers at shallow, mid and deep positions, and keeps the best splits for each layer type.
4. Measures every pair and triple of neighbouring layers with those splits, alone, as KL above the noise floor.
5. Finds the 16 splits into exactly `--steps` steps with the least summed KL (`--candidates`), with every replica within `--replica-size`. The budget counts what a replica's node also holds exact: the rows of the copied layer that its K/V or state come from (below), found on a few passes per kind of layer before the scan (`state.json`).
6. Measures each of them whole, and keeps the one with the least real KL. Groups interact, so a plan's real KL can be far from its sum.
7. Searches each group's split freely, starting from its best menu split (`--refine-rounds`, 3 by default). Each round tries every projection 5 points lower, and moves budget from the projection whose cut cost least KL for its size to the one whose cut cost most.
8. Measures the refined plan whole, keeps it if its KL is lower, and writes `runs/x/plan.json`.

Results are saved per measurement, so rerunning the same command resumes where it stopped.

- **Scored in passes.** Plans are meant to run with speculative decoding, so by default every measurement is scored in passes of 16 drafted tokens plus one (`--draft-k 16`), with replicas on their own state inside each pass, as they are when drafting. Each solution drafts itself, so any model works without a drafter. For a plan that will run without drafting, add `--draft-k 0` to score one token at a time.
- **GPU memory.** There is one worker per GPU by default (`--gpus 0,1,2,3`); `--tp 2` spreads each worker over two GPUs. Replicas stay dense in GPU memory during a scan, so a whole plan needs more memory than the model alone. If steps 6 and 8 run out of memory, rerun the same command with `--tp 2`: it resumes from there.

## Evaluate a plan

```bash
p2p eval --model MODEL --out runs/exact          # the exact model, as the reference
p2p eval --model MODEL --plan runs/x/plan.json --calib runs/x/calib.pt --out runs/x/eval --against runs/exact
p2p report runs/x/eval --against runs/exact      # reprint the comparison
```

`--against` pairs the two runs problem by problem and reports the points gained or lost, with a McNemar p-value. We count a plan as passing if it loses no more than 1 point and the loss isn't significant (p above .05). `--max-new` caps each answer, at 1,024 tokens by default. To measure only KL on a plan, use `p2p kl --plan plan.json --calib calib.pt --out runs/y`. Compare KL within one model, not across models.

`--data` is `gsm8k`, or a `.jsonl` or `.parquet` file with a `question` column and an optional `answer` column.

A plan is plain JSON. `groups` lists the layers run together, and `keep` gives the percentage of weights kept per projection, for the replica of each group's second-to-last layer:

```json
{"model": "...", "groups": [[0, 1], [10, 11, 12]],
 "keep": {"0": {"q": 16, "k": 7, "v": 7, "z": 33, "out": 55, "gate": 36, "up": 36, "down": 36},
          "11": {"q": 33, "k": 33, "v": 33, "o": 33, "gate": 33, "up": 33, "down": 33}}}
```

On a sparse MoE model, `keep` also has `egate`, `eup` and `edown` for the routed experts. Each expert is pruned on its own, using only the tokens routed to it.

## Speculative decoding

```bash
p2p eval --model MODEL --plan runs/x/plan.json --calib runs/x/calib.pt --out runs/x/mtp16 --against runs/exact \
    --draft mtp [--draft-k 16] [--draft-topk 4 --draft-tokens 32]
```

SGLang drafts `--draft-k` tokens in a chain (16 by default), then the model checks them all in one pass. It keeps the drafts up to the first one it disagrees with, plus one token of its own, so answers come out the same as without drafting. A pass goes through every step once, so with one network hop per step:

```
time per token ≈ (steps × hop time + the rest of a pass) / tokens kept per pass
```

- **A tree instead of a chain.** With `--draft-topk` above 1, each draft step keeps that many candidates, and a pass verifies the likeliest `--draft-tokens` of them, root included. The network is most of a pass, so tokens kept per pass are the main lever.
- **Replicas inside a pass.** The copied layer's state for a pass's tokens is made only after the pass. So a replica starts each pass from the copied layer's exact state, and keeps its own state for the rest of the pass.
- **Drafters.** `--draft mtp` drafts with the checkpoint's own MTP layer. `--draft mtp:PATH` drafts with a native drafter that ships as its own checkpoint, such as Google's assistant for Gemma 4. `--draft PATH` drafts with a small model of the same vocabulary, which SGLang 0.5.23 supports only for drafters with full attention.
- **Decoding is greedy,** and our hooks turn off CUDA graphs, so wall-clock times on one machine aren't realistic.

## Deployment

In deployment each step runs on its own machines, on SGLang's pipeline parallelism (PP), where each pipeline stage is a
machine. The plugin changes how stages talk and what each one holds, through SGLang's hook registry and `P2P_PP_*`
environment variables, the same on every node (`p2p/route.py`, `p2p/prompts.py`, `p2p/pp.py`, `p2p/stream.py`).

- **One delay a hop.** Requests go over NCCL, and each set of tensors as two NCCL messages, its sizes and then one buffer
  with the metadata and every tensor, so a hop costs one one-way delay (SGLang's own gloo metadata costs about three).
- **A spread step costs one hop.** `P2P_PP_SPREAD` puts each member of a step on a stage of its own; each stage sends its
  part to every stage of the next step, which sums them. The last stage is the head: it holds the last step, the output
  head and the embedding, takes requests in, and sends them and each pass's outputs to every stage, so a pass starts and
  ends there. Steps that aren't spread sit whole on one stage (`P2P_PP_SPLIT` cuts such runs).
- **The replica restarts from the copied layer's state every token.** The replica's stage makes the copied layer's K/V,
  or its linear-attention state's inputs, itself from the same input: it holds just the blocks of that layer's input
  projections they come from, found on the first pass of each kind by type (SGLang's `RadixAttention`,
  `RadixLinearAttention` and the column-parallel projections beside them), and computes them bit for bit as the copied
  layer's stage does. After a prompt it takes what it can't make cheaper sent.
- **A pass without waiting.** A pass's input is received ahead, laid out as the last one; a verify pass goes in pieces
  (`P2P_PP_STREAM=1,1,2`), each run as it comes (SGLang lays a tree out parents first, so a pass's first tokens are a
  tree of their own); the head stops once the accepted branch is settled, sends each request's next tree as it drafts
  it from SGLang's CUDA graphs, holds drafts to batch them when it is busy, and sends a request the rows its draft is
  worth (`P2P_PP_ROWS`, on average). Every piece length compiles before serving (`--warmups p2p_pieces`).
- **Requests at once.** Each has passes of its own in SGLang's microbatches (`P2P_PP_MICROBATCHES`, up to
  `--pp-max-micro-batch-size` requests each): alone while the head keeps up, else joining another (`P2P_PP_PAIR=auto`).
  Linear attention's verify scratch holds one request's rows on a stage, its verify run a request at a time.
- **New requests don't hold passes up** (`P2P_PP_OVERTAKE`). A prompt goes round outside SGLang's loop, in pieces, into
  memory set aside, taking the uplink between passes' messages and a share of it when they wait; once back, the head
  samples its first token, streams it, and lets the request straight into decode. Prompts that begin with a kept one
  (a chat's next turn) send only the rest (`P2P_PP_PREFIX`). Tokens stream as the head verifies them.
- **The coded network** (`p2p/net.c`, an NCCL network plugin `p2p/net.py` builds): every message between nodes coded
  losslessly on the wire (16-bit values in byte planes, Huffman-coded), about 0.65 of the bytes for hidden states. A
  node uses it with `p2p.net.env()`; when simulating, it also paces the uplink at `P2P_PP_MBPS`.

Nothing in the deployment is written per model family: the embedding, K/V writes, replicas and trees all come from
SGLang's own code. A family needs its projection names in `TABLE` (`p2p/family.py`) and SGLang's layer boundary API.

### Replicas prepared ahead of time

```bash
p2p replicas --model <checkpoint> --plan plan.json --calib calib.pt --out replicas [--layers 32] [--dtype auto]
# writes replicas/layer<i>.safetensors for each copied layer (or only those named)
```

Each projection is pruned with Wanda exactly as a plan prunes it on one GPU, and stored compact: each row's kept weights
plus a 1-bit mask, so a 40% replica is about 40% of its layer on disk and on the GPU. At deployment
(`P2P_PP_REPLICAS=replicas`) the replica's stage builds the copied layer on the CPU and a CUDA kernel
(`p2p/compact.cu`) multiplies by the compact weights. `P2P_PP_REPLICA_FORM=dense` expands them instead, as a check.

### Launching nodes

Each node runs SGLang's own launcher with the same settings:

```bash
P2P_PP_SPREAD=all P2P_PP_PLAN=plan.json P2P_PP_REPLICAS=replicas P2P_PP_ROWS=15 P2P_PP_MICROBATCHES=64 \
P2P_PP_OVERTAKE=16 P2P_PP_PREFIX=64 SGLANG_ENABLE_PP_SPEC=1 \
    python -m sglang.launch_server --model-path <checkpoint> --pp-size 64 --nnodes 64 --node-rank <r> \
    --dist-init-addr <node 0's address>:<port> --pp-max-micro-batch-size 2 \
    --speculative-algorithm EAGLE --speculative-draft-model-path <checkpoint> \
    --speculative-num-steps 16 --speculative-eagle-topk 4 --speculative-num-draft-tokens 64 \
    --speculative-token-map hot_32768.pt --warmups p2p_pieces --watchdog-timeout 1800 \
    --json-model-override-args '{"language_model_only": true}' ...
```

`language_model_only` keeps the Qwen3.5 family from building its vision tower (0.9 GB on Qwen3.8). A node's first
streamed pass compiles every piece length, up to 30 s each, hence the watchdog. `bench/pp/hot_tokens.py` writes the
drafting vocabulary (the 32k most common ids: the drafter's head reads an eighth of its table; the model still
verifies over all of it). On every node: `net.ipv4.tcp_slow_start_after_idle=0`, TCP buffers up to 64 MB
(`tcp_rmem`, `tcp_wmem`: `"4096 131072 67108864"`; a node warns at start when they are smaller), and CPUs kept out of
deep sleep (the coded network codes every message between passes).

### Settings

| Variable | What it does |
|---|---|
| `P2P_PP_SPREAD`, `P2P_PP_PLAN` | The groups to spread (`all`, or their first layers), and the plan |
| `P2P_PP_SPLIT` | Layers where a run of whole steps is cut onto another stage |
| `P2P_PP_REPLICAS`, `P2P_PP_REPLICA_FORM`, `P2P_PP_CALIB` | Prepared replicas (`dense`: expanded, a check); calibration sums for pruned groups a stage runs whole |
| `P2P_PP_STREAM` | A verify pass's pieces in tokens (`1,1,2`, the last repeated; `0`: whole) |
| `P2P_PP_ROWS` | Rows a pass verifies a request, on average, each request's by its draft's value (unset: all) |
| `P2P_PP_MICROBATCHES` | Slots for passes on the ring at once (2) |
| `P2P_PP_PAIR` | A new request's slot: `auto` (default), `own` or `join` |
| `P2P_PP_OVERTAKE` | Prompts going round outside SGLang's loop at once (0: none) |
| `P2P_PP_PREFIX` | Prompts kept for later ones that begin with them (0: none; with `P2P_PP_OVERTAKE`) |
| `P2P_PP_EARLY` | `1` (default): the head stops once a greedy pass is settled; `0`: waits for every piece |
| `P2P_PP_PROMPT_SUM` | `1` (default): a prompt goes on as one tensor, hidden states and residual summed in the model's dtype (half the bytes, a rounding step); `0`: apart, bit for bit |
| `P2P_PP_MBPS`, `P2P_NET_CODE` | Simulating (`bench/pp/netns.sh`): the coded network, pacing each uplink at this rate |
| `P2P_PP_CONST` | Tests: `route.py`'s and `prompts.py`'s constants at a tiny scale |

### Limits

- **One GPU per stage,** SGLang's own scheduler loop (not disaggregated prefill and decode), text only, no request
  timeouts (SGLang checks them on the first stage).
- **Prompts outside the loop** need plain sampling: requests with logprobs, grammars, penalties, logit biases or seeds,
  and prompts longer than the set-aside memory, go through the loop, where passes wait behind them.
- **A pass of several requests isn't bit-exact in pieces:** its pieces are matmuls of other sizes and round otherwise.
- **Several requests at once need NCCL over a network** (sockets, as `bench/pp/netns.sh` sets): on one machine's direct
  GPU links a send not yet received stalls the sender's GPU.
- **Prompts' share of the uplink** is arbitrated only where the coded network paces it (`P2P_PP_MBPS`); on real links
  prompts and passes share the uplink as TCP does.
- **Exact blocks for the replica's stage** need unquantized input projections; trees need bfloat16 on models with linear
  attention (SGLang's tree kernel); a kernel that writes K/V without SGLang's write call isn't seen.
- **Not run on real machines yet.** Nodes are simulated on one machine, with delays and link rates emulated.

## Layout

| File | Job |
|---|---|
| `p2p/search.py` | Replica sizes, budget splits and the search for the best plan (no torch, no SGLang) |
| `p2p/family.py` | Finds a model's layers and projections |
| `p2p/wanda.py` | Calibration sums and pruning |
| `p2p/replica.py` | Builds replicas, runs a group inside SGLang's forward, and the replica's exact blocks |
| `p2p/plugin.py` | SGLang hooks and the calls into each scheduler process |
| `p2p/engine.py` | Starts engines and runs generation, forced runs and calibration |
| `p2p/scan.py`, `p2p/evaluate.py`, `p2p/cli.py` | The commands |
| `p2p/pp.py` | How stages talk under a plan, and what the head sends when |
| `p2p/route.py` | A plan's steps across stages: layout, the head's ring, passes in pieces, drafts, replicas' updates |
| `p2p/prompts.py` | Prompts outside SGLang's loop: their own links, slots, first tokens, kept prompts |
| `p2p/stream.py` | The tree arithmetic of streaming a pass in pieces |
| `p2p/net.c`, `p2p/net.py` | The coded network, and its build |
| `p2p/prepare.py` | Replicas pruned ahead of time (`p2p replicas`) and installed on their stage |
| `p2p/compact.py`, `p2p/compact.cu` | Pruned weights stored compactly, and the CUDA kernel that multiplies by them |
| `bench/pp/` | Tools for checking and measuring a deployment (below) |

## Tests

```bash
pytest tests/test_search.py tests/test_wanda.py    # CPU only

# Tiny models on a real engine, at TP 1 and 2, and four pipeline stages (skipped on fewer GPUs).
CUDA_VISIBLE_DEVICES=0,1,2,3 P2P_TEST_TOKENIZER=<tokenizer path> pytest tests -s
```

| Tests | What they check |
|---|---|
| `test_search.py`, `test_wanda.py`, `test_cli.py` | The plan search, pruning and the command line |
| `test_sglang.py`, `test_spec.py` | Plans inside SGLang at TP 1 and 2 on tiny Qwen3, Qwen3.5, Gemma 4 and Qwen3.5 MoE; drafting |
| `test_route.py` | Spread steps against the same plan on one GPU, for each tiny family: bit for bit with full copies and dense replicas, close with compact ones; drafting, streamed passes and the early stop give one GPU's tokens, also with requests at once, prompts going round outside the loop, kept prompts, and over the coded network |
| `test_stream.py` | Pieces and settled rows on hand-made trees; a piece's rows equal the whole pass's |
| `test_net.py` | The coded network under NCCL: every message arrives exactly; hidden states code to fewer bytes |
| `test_compact.py` | Packing round-trips; the CUDA kernel and the MoE expansion match dense arithmetic |

On a real model (`bench/pp/`, one machine with several GPUs):

```bash
# The same tokens as one GPU? A plan on one GPU, then on 4 stages with its first pair spread.
python bench/pp/same.py --model M --plan plan.json --calib calib.pt --spread 0 --split 34 --pp 4 \
    --replicas replicas --replica-form dense --out same.json

# Timing over an emulated network: every packet delayed 20 ms one way (no root needed).
bench/pp/netns.sh 20 python bench/pp/bench.py --model M --pp 4 --plan plan.json --calib calib.pt \
    --spread 0 --split 34 --replicas replicas --draft mtp --out results.jsonl
```

| Tool | Job |
|---|---|
| `same.py` | A plan on one GPU against the same plan routed: the first token where they differ |
| `bench.py`, `netns.sh` | ms per token and per pass over an emulated delay (and the engine the run scripts start) |
| `hot_tokens.py` | Drafting vocabularies for SGLang's `--speculative-token-map`: the most common token ids |

Runs write under `runs/`, which git ignores.
