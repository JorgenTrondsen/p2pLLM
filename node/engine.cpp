// p2p engine over our llama.cpp (see engine.h).
#include "engine.h"

#include "llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <numeric>
#include <vector>

static constexpr int32_t TREE_K = 4;    // guesses a draft step runs, of each tree; twice as many candidates after each

// the sampler, on the GPU, of all rows at once: each row's likeliest token (k = 0), or its k likeliest and their
// log-probabilities over the whole vocabulary, read back as the sampled candidates and logits
static llama_sampler * picker(int32_t k) {
    static llama_sampler_i iface = [] {
        llama_sampler_i i = {};
        i.name          = [](const llama_sampler *) { return "picker"; };
        i.backend_init  = [](llama_sampler *, ggml_backend_buffer_type_t, uint32_t) { return true; };
        i.backend_apply = [](llama_sampler * s, ggml_context * ctx, ggml_cgraph *, llama_sampler_data * d) {
            ggml_tensor * logits = d->logits;
            d->logits = nullptr;
            if (s->ctx == nullptr) {
                d->sampled = ggml_argmax(ctx, logits);
                return;
            }
            d->candidates = ggml_top_k(ctx, logits, (int) (intptr_t) s->ctx);
            ggml_tensor * lp = ggml_log(ctx, ggml_soft_max(ctx, logits));
            d->logits = ggml_get_rows(ctx, ggml_reshape_3d(ctx, lp, 1, lp->ne[0], lp->ne[1]), d->candidates);
        };
        return i;
    }();
    llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain, llama_sampler_init(&iface, (void *) (intptr_t) k));
    return chain;
}

struct p2p_engine {
    llama_model       * model = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_context     * ctx = nullptr, * dft = nullptr;   // the range's; the drafter's: the MTP layers, their own cache
    llama_batch_ext   * bt  = nullptr, * bx  = nullptr;   // their batches
    llama_sampler     * pick = nullptr, * pick_dft = nullptr;   // the last range picks on the GPU, not from logits here
    int32_t n_in = 0, n_out = 0, n_embd_h = 0, n_draft = 0;     // values of a row in and out, of the drafter's states
    bool    first = false, last = false;
    bool    ids   = false;        // rows go in with a token id too: for layers that read them, and as layer 0's are text (any id)
    bool    tree  = false;        // every batch goes as rows of tree passes

    // a draft tree: its nodes, how many have run and how many are rows of the pass
    struct node {
        int32_t tok, parent, depth;
        float   score;                // log-probability from the root
        int32_t kind = 0;             // of guess (see below)
        int32_t drow = -1, row = -1;  // its row in the drafter's batches, in the pass
        std::vector<float> h = {};    // the drafter's hidden state after it
    };
    struct tree_t {
        std::vector<node> nodes;
        int32_t pos = 0, n_drow = 0, n_rows = 0, n_steps = 0;
    };
    // the drafter is too sure of itself, the more the further ahead: how many guesses of each kind (as likely to the
    // drafter, as highly ranked among their siblings, as deep) there were after rows kept, and how many the model picked
    struct { float seen = 0, held = 0; } kinds[23 * 8 * 8];
    struct seq {
        std::vector<p2p_token> pass;  // the rows run since the last keep, and the hidden states after them
        std::vector<float> h;
        std::vector<float> h_last;    // the hidden state of the last row kept: the drafter pairs it with the next token
        tree_t draft;
    };
    std::vector<seq> seqs;
};

static bool load(p2p_engine * e, const char * model, int32_t layer_start, int32_t layer_end, int32_t gpu, int32_t n_seq,
                 int32_t n_ctx_seq, int32_t n_draft, int32_t n_tree) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    mp.split_mode   = LLAMA_SPLIT_MODE_NONE;
    mp.main_gpu     = gpu;
    mp.layer_start  = layer_start;
    mp.layer_end    = layer_end;
    mp.load_mtp     = n_draft > 0;     // held by the last range only
    e->model = llama_model_load_from_file(model, mp);
    if (!e->model) return false;
    e->vocab    = llama_model_get_vocab(e->model);
    e->first    = layer_start == 0;
    e->last     = layer_end < 0 || layer_end >= llama_model_n_layer(e->model);
    e->ids      = e->first || layer_start <= llama_model_layer_last_token(e->model);
    e->n_in     = llama_model_n_embd_inp(e->model);
    e->n_out    = e->last ? llama_model_n_embd(e->model) : llama_model_n_embd_out(e->model);
    e->n_embd_h = llama_model_n_embd_nextn(e->model);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx        = (uint32_t) (n_seq * n_ctx_seq);
    cp.n_batch      = 2048;
    cp.n_ubatch     = LLAMA_MAX_TREE_ROWS;       // rows run at once, of any sequences; compute buffers are reserved for them
    cp.kv_unified   = true;                 // so that they can be of any
    cp.n_seq_max    = (uint32_t) n_seq;
    cp.rs_tree      = n_draft > 0;
    cp.n_rs_seq     = (uint32_t) (n_draft > 0 ? n_tree - 1 : 0);        // a pass's rows stay pending in recurrent layers
    cp.embeddings   = !e->last;
    cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    e->ctx = llama_init_from_model(e->model, cp);
    if (!e->ctx) return false;
    e->bt   = llama_batch_ext_init(e->ctx);
    e->tree = n_draft > 0 && llama_memory_seq_tree_keep(llama_get_memory(e->ctx), 0, 0);
    if (!e->last) return true;
    if (!llama_set_sampler(e->ctx, -1, e->pick = picker(0))) return false;

    // the drafter, if the model has MTP layers and its caches take tree passes
    if (!e->tree || llama_model_n_layer_nextn(e->model) == 0) {
        return true;
    }
    cp.ctx_type  = LLAMA_CONTEXT_TYPE_MTP;
    cp.ctx_other = e->ctx;
    cp.n_rs_seq  = 0;     // the MTP layers have no recurrent state
    e->dft = llama_init_from_model(e->model, cp);
    if (!e->dft || !llama_set_sampler(e->dft, -1, e->pick_dft = picker(2 * TREE_K))) return false;
    llama_set_embeddings_nextn(e->ctx, true, false);   // every row's, for the drafter's catch-up
    llama_set_embeddings_nextn(e->dft, true, true);
    e->bx      = llama_batch_ext_init(e->dft);
    e->n_draft = n_draft;
    e->seqs.resize(n_seq);
    for (auto & s : e->seqs) s.h_last.resize(e->n_embd_h);
    return true;
}

p2p_engine * p2p_engine_open(const char * model, int32_t layer_start, int32_t layer_end, int32_t gpu, int32_t n_seq,
                             int32_t n_ctx_seq, int32_t n_draft, int32_t n_tree) {
    if (n_draft > 0 && (n_tree < 2 || n_tree > LLAMA_MAX_TREE_ROWS)) {
        fprintf(stderr, "p2p_engine: a tree of 2..%d rows\n", LLAMA_MAX_TREE_ROWS);
        return nullptr;
    }
    llama_backend_init();
    auto * e = new p2p_engine();
    if (!load(e, model, layer_start, layer_end, gpu, n_seq, n_ctx_seq, n_draft, n_tree)) {
        p2p_engine_close(e);
        return nullptr;
    }
    return e;
}

void p2p_engine_close(p2p_engine * e) {
    if (e->bx)  llama_batch_ext_free(e->bx);
    if (e->bt)  llama_batch_ext_free(e->bt);
    if (e->dft) llama_free(e->dft);
    if (e->ctx) llama_free(e->ctx);
    if (e->pick) llama_sampler_free(e->pick);
    if (e->pick_dft) llama_sampler_free(e->pick_dft);
    llama_model_free(e->model);
    delete e;
}

int32_t p2p_engine_n_embd (const p2p_engine * e) { return llama_model_n_embd(e->model); }
int32_t p2p_engine_n_in   (const p2p_engine * e) { return e->n_in; }
int32_t p2p_engine_n_out  (const p2p_engine * e) { return e->n_out; }
int32_t p2p_engine_n_ids  (const p2p_engine * e) { return llama_model_layer_last_token(e->model) + 1; }
int32_t p2p_engine_n_draft(const p2p_engine * e) { return e->n_draft; }
bool    p2p_engine_first  (const p2p_engine * e) { return e->first; }
bool    p2p_engine_last   (const p2p_engine * e) { return e->last; }

// the rows of a call (see engine.h) through the range, outputs (hidden states or picks) for those that want one
static int32_t decode(p2p_engine * e, int32_t n, const p2p_token * toks, const float * hidden) {
    llama_batch_ext_clear(e->bt);
    const auto set_output = e->last ? llama_batch_ext_set_output_logits : llama_batch_ext_set_output_embd;
    std::map<int32_t, int32_t> plain;   // rows of no pass: with trees they go as a chain, kept whole
    for (int32_t i = 0; i < n; i++) {
        p2p_token t = toks[i];
        if (e->tree && t.row < 0) {
            t.row = plain[t.seq]++;
            t.par = t.row - 1;
        }
        const llama_embd h = {hidden ? hidden + (size_t) i * e->n_in : nullptr, 1, (size_t) e->n_in};
        const bool ids = !hidden || e->ids;
        const int32_t idx = ids ? llama_batch_ext_add_token(e->bt, t.seq, t.id) : llama_batch_ext_add_embd(e->bt, t.seq, h);
        // a hidden state between nodes is a text token's: on M-RoPE models a token's positions, [p, p, p, 0]
        const llama_pos p[4] = {t.pos, t.pos, t.pos, 0};
        if (idx < 0 || (ids && hidden && !llama_batch_ext_set_embd_token(e->bt, idx, h)) ||
            !llama_batch_ext_set_pos(e->bt, idx, p) || !set_output(e->bt, idx, !e->last || t.pick) ||
            (t.row >= 0 && !llama_batch_ext_set_tree(e->bt, idx, t.row, t.par))) {
            fprintf(stderr, "p2p_engine: batch row %d refused (seq %d, pos %d)\n", i, t.seq, t.pos);
            return -1;
        }
        if (e->dft) {
            auto & pass = e->seqs[t.seq].pass;
            pass.resize(t.row);
            pass.push_back(t);
        }
    }
    const int32_t rc = llama_process(e->ctx, LLAMA_PROCESS_TYPE_DECODE, e->bt);
    for (const auto & [seq, rows] : plain) {
        if (rc == 0 && p2p_engine_keep(e, seq, ~0ull >> (LLAMA_MAX_TREE_ROWS - rows)) != 0) return -1;
    }
    return rc;
}

int32_t p2p_engine_run(p2p_engine * e, int32_t n, const p2p_token * toks, const float * hidden, float * out) {
    const int32_t rc = decode(e, n, toks, hidden);
    for (int32_t i = 0; i < n && rc == 0; i++) {
        std::copy_n(llama_get_embeddings_ith(e->ctx, i), e->n_out, out + (size_t) i * e->n_out);
    }
    return rc;
}

int32_t p2p_engine_embed(const p2p_engine * e, int32_t n, const int32_t * ids, float * out) {
    return llama_model_get_tok_embd_rows(e->model, ids, n, out) > 0 ? 0 : -1;
}

int32_t p2p_engine_keep(p2p_engine * e, int32_t seq, uint64_t rows) {
    return llama_memory_seq_tree_keep(llama_get_memory(e->ctx), seq, rows) ? 0 : -1;
}

// a row of the drafter's batch: token tok at pos, paired with the hidden state h of the row before it; a tree row if
// row >= 0, whose likeliest next tokens are picked
static bool add_row(p2p_engine * e, int32_t seq, int32_t tok, llama_pos pos, const float * h, int32_t row = -1, int32_t par = -1) {
    const int32_t idx = llama_batch_ext_add_token(e->bx, seq, tok);
    return idx >= 0 && llama_batch_ext_set_pos(e->bx, idx, &pos) &&
           llama_batch_ext_set_embd_state(e->bx, idx, {h, 1, (size_t) e->n_embd_h}) &&
           llama_batch_ext_set_output_logits(e->bx, idx, row >= 0) &&
           (row < 0 || llama_batch_ext_set_tree(e->bx, idx, row, par));
}

// the drafter takes the rows kept of each sequence's pass, each token with the hidden state of the row before it, and
// forgets its drafts since the last keep
static bool catch_up(p2p_engine * e, const std::map<int32_t, uint64_t> & kept) {
    llama_batch_ext_clear(e->bx);
    for (const auto & [seq, rows] : kept) {
        auto & s = e->seqs[seq];
        const float * h = s.h_last.data();
        llama_memory_seq_rm(llama_get_memory(e->dft), seq, s.pass[0].pos, -1);
        for (size_t r = 0; r < s.pass.size(); r++) {
            if (((rows >> r) & 1) == 0) continue;
            if (!add_row(e, seq, s.pass[r].id, s.pass[r].pos, h)) return false;
            h = s.h.data() + r * e->n_embd_h;
        }
        s.h_last.assign(h, h + e->n_embd_h);
    }
    return kept.empty() || llama_process(e->dft, LLAMA_PROCESS_TYPE_DECODE, e->bx) == 0;
}

int32_t p2p_engine_head_run(p2p_engine * e, int32_t n, const p2p_token * toks, const float * hidden, int32_t * picks) {
    const int32_t rc = decode(e, n, toks, hidden);
    if (rc != 0) return rc;
    std::map<int32_t, uint64_t> plain;
    for (int32_t i = 0; i < n; i++) {
        picks[i] = toks[i].pick ? llama_get_sampled_token_ith(e->ctx, i) : -1;
        if (toks[i].pick && picks[i] < 0) return -1;
        if (!e->dft) continue;
        const int32_t seq = toks[i].seq;
        const int32_t row = toks[i].row >= 0 ? toks[i].row : (int32_t) __builtin_popcountll(plain[seq]);
        if (toks[i].row < 0) plain[seq] |= 1ull << row;
        const float * h = llama_get_embeddings_nextn_ith(e->ctx, i);
        auto & s = e->seqs[seq];
        s.pass[row].pick = picks[i];
        s.h.resize((size_t) row * e->n_embd_h);
        s.h.insert(s.h.end(), h, h + e->n_embd_h);
    }
    return !e->dft || catch_up(e, plain) ? 0 : -2;
}

int32_t p2p_engine_head_keep(p2p_engine * e, int32_t n_seqs, const int32_t * seqs, const uint64_t * rows) {
    std::map<int32_t, uint64_t> kept;
    for (int32_t i = 0; i < n_seqs; i++) {
        if (rows[i] == 0) continue;
        if (p2p_engine_keep(e, seqs[i], rows[i]) != 0) return -1;
        kept[seqs[i]] = rows[i];
        if (!e->dft) continue;
        const auto & s = e->seqs[seqs[i]];
        for (const auto & nd : s.draft.nodes) {
            const int32_t par = nd.parent < 0 ? -1 : s.draft.nodes[nd.parent].row;
            if (par < 0 || ((rows[i] >> par) & 1) == 0) continue;
            e->kinds[nd.kind].seen++;
            e->kinds[nd.kind].held += s.pass[par].pick == nd.tok;
        }
    }
    return !e->dft || catch_up(e, kept) ? 0 : -2;
}

// the n likeliest nodes of a tree, parents before their children
static std::vector<int32_t> likeliest(const std::vector<p2p_engine::node> & nodes, int32_t n) {
    std::vector<int32_t> order(nodes.size());
    std::iota(order.begin(), order.end(), 0);
    n = std::min(n, (int32_t) order.size());
    std::partial_sort(order.begin(), order.begin() + n, order.end(), [&](int32_t a, int32_t b) {
        return nodes[a].score != nodes[b].score ? nodes[a].score > nodes[b].score : a < b;
    });
    order.resize(n);
    return order;
}

// the nodes a tree's next draft step runs: the likeliest that haven't, if a child could still be a row of the pass
static std::vector<int32_t> to_run(const p2p_engine * e, const p2p_engine::tree_t & d, int32_t max_rows, float cut) {
    std::vector<int32_t> run;
    if (d.n_steps == e->n_draft) return run;
    for (int32_t f : likeliest(d.nodes, max_rows - 1)) {
        if (d.nodes[f].score < cut || (int32_t) run.size() == std::min(TREE_K, LLAMA_MAX_TREE_ROWS - d.n_drow)) break;
        if (d.nodes[f].drow < 0) run.push_back(f);
    }
    return run;
}

int32_t p2p_engine_head_draft(p2p_engine * e, int32_t n_seqs, const int32_t * seqs, int32_t n_roots, const p2p_token * roots,
                              int32_t max_rows, const float * likely, p2p_token * out, bool * more) {
    if (!e->dft) return 0;
    for (int32_t i = 0; i < n_roots; i++) {
        auto & d = e->seqs[seqs[i]].draft;
        d = {};
        d.pos   = roots[i].pos;
        d.nodes = {{roots[i].id, -1, 0, 0.0f}};
    }

    // the step runs nodes of every sequence's tree, wherever in it they are (each with its parent's state), and adds the
    // likeliest tokens after each, scored by how likely such a guess has held: at first what the drafter says
    llama_batch_ext_clear(e->bx);
    std::vector<std::pair<p2p_engine::tree_t *, int32_t>> batch;
    for (int32_t i = 0; i < n_seqs; i++) {
        auto & s = e->seqs[seqs[i]];
        for (int32_t f : to_run(e, s.draft, max_rows, std::log(likely[i]))) {
            auto & nd = s.draft.nodes[f];
            nd.drow = s.draft.n_drow++;
            const auto * parent = nd.parent < 0 ? nullptr : &s.draft.nodes[nd.parent];
            if (!add_row(e, seqs[i], nd.tok, s.draft.pos + nd.depth, (parent ? parent->h : s.h_last).data(), nd.drow,
                         parent ? parent->drow : -1)) {
                return -1;
            }
            batch.push_back({&s.draft, f});
        }
        s.draft.n_steps++;
    }
    if (!batch.empty() && llama_process(e->dft, LLAMA_PROCESS_TYPE_DECODE, e->bx) != 0) return -2;
    for (int32_t b = 0; b < (int32_t) batch.size(); b++) {
        const auto [d, f] = batch[b];
        const float * h = llama_get_embeddings_nextn_ith(e->dft, b);
        d->nodes[f].h.assign(h, h + e->n_embd_h);
        const llama_token * tok = llama_get_sampled_candidates_ith(e->dft, b);
        const float       * lp  = llama_get_sampled_logits_ith(e->dft, b);
        std::vector<std::pair<float, int32_t>> next;
        for (uint32_t j = 0; j < llama_get_sampled_candidates_count_ith(e->dft, b); j++) next.push_back({lp[j], tok[j]});
        std::sort(next.rbegin(), next.rend());
        for (int32_t rank = 0; rank < (int32_t) next.size(); rank++) {
            const float   p     = std::exp(next[rank].first);
            const int32_t depth = d->nodes[f].depth + 1;
            const int32_t odds  = std::lround(std::clamp(2 * std::log(p / (1 - p)), -11.0f, 11.0f)) + 11;
            const int32_t kind  = (odds * 8 + std::min(rank, 7)) * 8 + std::min((int32_t) std::log2(depth), 7);
            const auto  & k     = e->kinds[kind];
            const float   score = d->nodes[f].score + std::log(std::min((k.held + 20 * p) / (k.seen + 20), 0.9995f));
            d->nodes.push_back({next[rank].second, f, depth, score, kind});
        }
    }

    // the passes grow: the likeliest nodes over the cut whose parents are in. A node yet to come descends from one still to
    // run and scores lower, so one scoring at least as high as those is sure to be among the likeliest max_rows; one over
    // 2 / max_rows nearly is
    int32_t n = 0;
    for (int32_t i = 0; i < n_seqs; i++) {
        auto & d = e->seqs[seqs[i]].draft;
        const float cut  = std::log(likely[i]);
        const auto  open = to_run(e, d, max_rows, cut);
        const float bar  = open.empty() ? -INFINITY : std::min(d.nodes[open[0]].score, std::log(2.0f / max_rows));
        for (int32_t f : likeliest(d.nodes, max_rows)) {
            auto & nd = d.nodes[f];
            if (d.n_rows == max_rows || nd.score < std::max(cut, bar)) break;
            if (nd.row >= 0 || (nd.parent >= 0 && d.nodes[nd.parent].row < 0)) continue;
            nd.row   = d.n_rows++;
            out[n++] = {seqs[i], nd.tok, d.pos + nd.depth, nd.row, nd.parent < 0 ? -1 : d.nodes[nd.parent].row, 1};
        }
        more[i] = !open.empty() && d.n_rows < max_rows;
    }
    return n;
}

void p2p_engine_free_seq(p2p_engine * e, int32_t seq) {
    llama_synchronize(e->ctx);
    llama_memory_seq_rm(llama_get_memory(e->ctx), seq, -1, -1);
    if (e->dft) {
        llama_memory_seq_rm(llama_get_memory(e->dft), seq, -1, -1);
        e->seqs[seq].h_last.assign(e->n_embd_h, 0.0f);
    }
}

int32_t p2p_engine_tokenize(const p2p_engine * e, const char * text, int32_t len, int32_t * out, int32_t max) {
    return llama_tokenize(e->vocab, text, len, out, max, true, true);
}

bool p2p_engine_is_eog(const p2p_engine * e, int32_t token) { return llama_vocab_is_eog(e->vocab, token); }
