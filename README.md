# p2pLLM

A model served by nodes far apart, each holding a few of its layers: llama.cpp computes, libp2p connects.

## How it works

**Nodes hold layer ranges.** In our llama.cpp fork (`third_party/llama.cpp`, branch `p2p`) a model loads with
`llama_model_params.layer_start` and `layer_end`, and only those layers' weights, KV cache and recurrent state are
allocated. The other layers are *phantoms*: tensors with a shape and no data. The graph is built for the whole model as
usual, then cut: layer `layer_start` reads the batch's embeddings (the previous node's hidden states; layer 0: the tokens'), layer `layer_end`'s
input becomes the output, and every op that needs a phantom is dropped. `node/engine.cpp` wraps this in a small C API for
the networking.

**Any model whose layers pass on one hidden state works**, also as several streams side by side (Qwen4, DeepSeek-V4). Nothing is
written for one model: `scripts/archs.sh` splits a tiny model of every architecture llama.cpp can make one of and compares it with
the whole, bit for bit (141 of 158 the same, among them Qwen3.5, Qwen4, Llama, Gemma 3, DeepSeek-V3.2 and V4, GLM-5, Mistral, MiniMax
and gpt-oss). Models whose later layers read other layers' outputs or their caches again are refused when they load (among them
Kimi K3, DeepSeek-V4.1 and Gemma 4's small models). Token ids go along as far as layers read them: Qwen4's second layer looks up the
last two and three of them in an 11 GB table that stays in the file. Only the node with that layer holds it, and needs it in free
RAM or on a fast local disk: from a network drive it held the whole path up. Drafting needs a model with MTP layers and a
cache that can take draft trees (attention, Qwen3.5's linear attention, Qwen4's sparse attention); without, a path makes a token a
pass.

**The bootstrap delegates, by latency.** The layers are cut in fixed ranges (`--cuts`), and any node holding one can be followed by
any node holding the next. To know who is near whom without linking everyone to everyone, the bootstrap keeps 12 references, nodes
far apart from each other: every node that joins measures its delay to them, then to the 12 nodes that look closest. Two nodes about
as far from each reference are near each other, so the delays show where a node is, its provider's routes included.

A new node gets the range that makes the fastest path through it, less so the more nodes near it hold that range already, and never
one held by over 2 more nodes than the rarest is: else few would hold some where nodes are far from each other. So nodes
in one place (a city, a provider there) first hold a stretch of the layers, then more of them, and from as many nodes as there are
ranges on all: the network starts as one group and splits into one for each place, whose paths leave it only when it's full. A node without
requests moves to a range with fewer holders if that makes the path through it at least 5% faster; the first nodes wait until there's
one for every range and are placed together; a range that loses its last node is taken by one whose own another node holds too.

Each node links to 8 nodes holding the range before its own and 8 holding the one after. Links go both ways, so those need no word
of it: they time the new node, report it, and paths take it from then on. Connections that only served to measure close again.
`net/src/layout.rs` has the rules, without networking.

**Each prompt gets its own path.** A client sends its prompt to the bootstrap, which picks a node for every range: the fastest
way round, each node's requests counted in (0.1 ms each), none full. Its last node is the path's head: it holds the last
layers, the output and the token embeddings. It sends the path ahead of the prompt, so each node knows where the request's rows go
next, then the prompt's embeddings to the node with the first layers; each node runs its layers and sends the hidden states to the next; back at
the head, it picks the token, sends it to the client and round again. The client links to the head directly and takes the
tokens over a stream a request; a request whose client is gone stops. A token costs one link delay a node. Nodes run the rows
of requests on different paths together.

**Answers outlive nodes.** A node tells the one before it how many of its frames it has computed. None for 2 s while some
wait, or a broken stream: that node tells the bootstrap, which takes the requests off their paths, and the clients ask again
with the tokens they have. These run as a prompt on a new path, which makes every node's cache anew, and the answer goes on.
Nodes beat every 5 s; one that goes quiet for 15 s is forgotten. A node stopped with Ctrl-C takes no more requests and leaves
once those it has are done. If the bootstrap goes, running answers go on, new ones wait for it.

**Prompts go in pieces.** The head sends a prompt in pieces of 8 rows, and every node
sends a piece on as soon as it has run it. All nodes and links then work on a long prompt at once, so its first
token costs one link delay per node plus a single pass of the prompt over one link, rather than the whole prompt's
transfer at every hop. And other requests' passes wait for a small piece at most, not a whole prompt. A node that falls
behind runs the pieces that wait together.

**Passes are speculative.** The head drafts a tree with the model's own MTP layers, in `--draft` steps (16): each runs
the 4 likeliest guesses not run yet, wherever in the tree they are, and adds the likeliest tokens after
them. A pass carries the `--tree` likeliest rows (64) with the last token made at its root. The drafter is too sure of
itself, so the head counts how often guesses like each one held and ranks by that. Every node runs a row as continuing
from its parent, not the row before it: attention sees only a row's ancestors, linear attention runs it from the state
before the pass through its ancestors. Back at the head, the model's pick after each row (greedy) says which child to
follow from the root: the path's tokens and the model's own token after it are kept, so a pass gives 1 to 17 tokens,
and the next pass's first piece tells the nodes which rows stay.

A pass leaves the head as it's made: its root at once, the rest as soon as a draft step shows that they'll be in it.
Back at the head the rows run as they come, and the pass is decided once its path's last row has run.

**Requests run together.** A node runs the rows that wait, of any requests, in one batch: each row reads its own request's
cache and state, so requests needn't be equally far or have as many rows in. Nothing waits for a batch to fill: what comes
during a run goes into the next. A node takes up to 16 rows at once, more only if it falls behind. After a run it stays awake
for more rows for 5 ms, which keeps a CPU core busy under load: asleep, the core slows down, and the next run with it. The
head drafts a step at a time for every request whose pass it's drafting, and one it has decided joins at the next step; the
rows back wait for a few steps, to be checked together, rather than for whole passes to be drafted.

**Passes shrink under load.** With many requests a link can't carry 64 rows of each in the time a pass takes round, and then
every pass waits. So the head times each pass's root round its path: once the trips get slower than the fastest, only
likelier guesses go, until hardly any rows queue, and less likely ones again when there's room. A request whose next words are
easy to guess then sends more rows than one whose aren't. It needs no settings: it finds what the path takes, whether its
links or its GPUs are the limit.

**Hidden states go small.** llama.cpp keeps them in f32. A node sends each value as a number of even steps, 5.5 to its row's
median value, Huffman-coded by zstd: about 5.4 bits a value instead of 32. A value of 127 steps or more takes a byte more,
the few over 382 go as bf16. The rounding changes the model's likeliest next token a bit less than twice as often as
8-bit weights do. Where the state is several streams (Qwen4), each has its own steps. `--wire f32` sends the states exactly,
and a path gives the whole model's tokens, but for near ties: how many rows run together depends on timing.

**Links are direct.** Peers have libp2p identities and talk over QUIC or TCP (Noise, yamux). Every node also listens
through the bootstrap's relay and gives that address with its others when it joins. A node dials those it's told to link to at
all of them: behind NAT the connection through the relay comes first, the two ends hole-punch over it (DCUtR), and it closes
before any data goes. The relay carries hole punching only (a circuit ends after 128 KiB or 2 minutes). Two nodes that get no
direct link in 20 s are never next to each other on a path. One that can't link to any of the nodes around it gets other
layers; after three times, or with no direct link to any node at all, it's dropped from the network. A client that can't link
to a head asks for another.

Hidden states passed between nodes are a text token's: on M-RoPE models (Qwen3.5 family) a node passes each row a
token's positions, `[p, p, p, 0]`, which llama.cpp only expands itself for token ids.

## Build

```bash
scripts/setup.sh    # our llama.cpp at its commit, the CUDA build (CUDA_ARCH=80; CUDA=OFF for CPU), the Rust binaries
```

Rust: rustup, stable. After changing llama.cpp: commit and push in `third_party/llama.cpp` (branch `p2p`), then commit the
new submodule commit here.

## Run

```bash
p2p-bootstrap --model ID --layers 64 --cuts 16,32,48 --external /ip4/<public ip>/udp/4001/quic-v1
p2p-node --bootstrap /ip4/<ip>/udp/4001/quic-v1/p2p/<bootstrap id> --model model.gguf --model-id ID
p2p-client --bootstrap /ip4/<ip>/udp/4001/quic-v1/p2p/<bootstrap id> --model ID --prompt "..." --max-new 64
```

## Test

```bash
# A model as two nodes (cut in the middle) against the whole, bit for bit, and draft trees of several requests in one batch
# against chains; then the same for every architecture
build/p2p-test model.gguf
scripts/archs.sh

# A bootstrap, nodes and a client on one machine's GPUs, every link 5 ms one way and 150 Mbit/s (scripts/link.c, no root
# needed): the baseline for speed. The client prints first-token and decode times. With NODE_ARGS="--wire f32" every path
# gives the same tokens, drafting or not, but for near ties (rows run as they come, so how many together depends on
# timing). PROMPTS=file: one request a line. NODES=6: more nodes than ranges
scripts/net.sh model.gguf 16,32,48 runs/node/net --max-new 64 --requests 8

# A node is lost in the middle of an answer (KILL; STOP: it hangs; INT: it leaves), or the head, or two: the same tokens
NODES=8 HURT="STOP 1" scripts/net.sh model.gguf 16,32,48 runs/node/stop --max-new 200
NODES=8 HURT="KILL 0,head" scripts/net.sh model.gguf 16,32,48 runs/node/kill --max-new 200

# NAT: nodes reachable only through the bootstrap's relay, hole punching to direct links; pairs that can't link
NODE_ARGS="--relay-only 1" scripts/net.sh model.gguf 16,32,48 runs/node/relay
NODES=8 BLOCK="1-2 c-3" scripts/net.sh model.gguf 16,32,48 runs/node/block

# Which nodes get which layers and prompts which paths, in simulated networks of up to 1,024 nodes
cargo test --release --lib --manifest-path net/Cargo.toml -- --nocapture
```

## Train a drafter

A model's MTP drafter guesses more tokens right once it has learned from the model's own answers: `train/` does that for any
model that Transformers (5.27 or later) and llama.cpp both know with one MTP layer, sparse, dense or with several streams. It
needs a file of prompts like those the model will get, the model as GGUF, and its original checkpoint for the drafter's
weights. `--type` names the type the drafter has in that GGUF: it then learns with its weights rounded that way, and keeps what
it learned in the file. The nodes run the new file as they ran the old one, with the same memory.

```bash
python train/prompts.py CHECKPOINT prompts.jsonl > prompts.txt      # a line each: {"prompt": "..", "enable_thinking": false}
CUDA_VISIBLE_DEVICES=0 build/p2p-record model.gguf prompts.txt records.0 0/2 &      # the model answers, a share on each GPU
CUDA_VISIBLE_DEVICES=1 build/p2p-record model.gguf prompts.txt records.1 1/2 & wait
torchrun --nproc-per-node 2 train/train.py CHECKPOINT drafter records.* --type Q5_K
python train/merge.py drafter model.gguf model-tuned.gguf
```

## Code

| Path | |
|---|---|
| `net/src/bin/p2p-bootstrap.rs`, `net/src/layout.rs` | The delegator: joining, requests and lost nodes, the relay; which node holds which layers, and the paths |
| `net/src/bin/p2p-node/` | A node: its links (`main.rs`), the rows it runs and, on a head, the requests (`work.rs`), the engine (`engine.rs`) |
| `net/src/bin/p2p-client.rs` | Sends prompts to the bootstrap, takes the head's tokens, times each request |
| `net/src/proto.rs`, `net/src/wire.rs`, `net/src/swarm.rs` | Messages and frames; hidden states' formats and coding; the libp2p swarm every peer runs and its direct links |
| `node/engine.cpp`, `node/test.cpp` | The C API over llama.cpp; the test of what a path relies on in it |
| `train/` | Training a model's drafter on its own answers: recording them, the training, and the new model file |
| `third_party/llama.cpp` | Our fork (branch `p2p`): layer ranges, tree passes of any requests together (linear attention over trees as its own op), one sampler for all requests, graphs reused at other sizes, no CUDA stack reserved |
| `scripts/net.sh`, `scripts/link.c` | A network on one machine's GPUs; its links: delay, bandwidth, pairs that can't link |
| `scripts/archs.sh` | The test on every architecture |
