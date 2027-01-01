// p2p-test MODEL [CUT] [ROWS]: what a path relies on in our llama.cpp, on any model (random token ids, no tokenizer).
// split: the model as two nodes, layers [0, CUT) and [CUT, n) (default: the middle), the second one's token embeddings and then
//        hidden states passed between them,
//        against the whole model (its graph built anew every time): a prompt, then tokens, one or a few at a time,
//        and a second sequence after it; the logits must be the same bit for bit
// tree:  random tree passes of ROWS rows (default 24) of three sequences together, any number of rows of each a batch, each
//        row against its path run as a chain; after the first a path is kept and a second tree follows. Only as close as
//        batch shapes allow: max diff of the logits, relative to their range
// Prints one line; exit code 0 if both hold (a model can refuse either: it says so). CUDA_VISIBLE_DEVICES= for the CPU.
#include "ggml-backend.h"
#include "llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using ids    = std::vector<int32_t>;
using values = std::vector<std::vector<float>>;

// a token of a batch; a row of seq's tree pass if row >= 0
struct token {
    int32_t id, pos, seq = 0, row = -1, par = -1;
};

static int n_vocab;

static llama_model * load(const char * path, int32_t start, int32_t end, int gpu) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    mp.split_mode   = LLAMA_SPLIT_MODE_NONE;
    mp.main_gpu     = gpu;
    mp.layer_start  = start;
    mp.layer_end    = end;
    llama_model * m = llama_model_load_from_file(path, mp);
    if (!m) exit(1);
    return m;
}

static llama_context * context(llama_model * m, bool hidden, bool tree) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx        = 1536;
    cp.n_ubatch     = LLAMA_MAX_TREE_ROWS;
    cp.n_seq_max    = tree ? 3 : 1;
    cp.kv_unified   = true;
    cp.embeddings   = hidden;
    cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    cp.rs_tree      = tree;
    cp.n_rs_seq     = tree ? LLAMA_MAX_TREE_ROWS - 1 : 0;
    return llama_init_from_model(m, cp);
}

// a batch, of token ids or hidden states h, or both: each token's logits or hidden state
static values run(llama_context * ctx, const std::vector<token> & toks, const values * h = nullptr, bool ids = true, bool hidden = false) {
    llama_batch_ext * b = llama_batch_ext_init(ctx);
    const auto set_output = hidden ? llama_batch_ext_set_output_embd : llama_batch_ext_set_output_logits;
    bool ok = true;
    for (size_t i = 0; i < toks.size() && ok; i++) {
        const token & t = toks[i];
        const llama_embd e = {h ? (*h)[i].data() : nullptr, 1, h ? (*h)[i].size() : 0};
        const int32_t x = ids ? llama_batch_ext_add_token(b, t.seq, t.id) : llama_batch_ext_add_embd(b, t.seq, e);
        const llama_pos p[4] = {t.pos, t.pos, t.pos, 0};
        ok = x >= 0 && (!ids || !h || llama_batch_ext_set_embd_token(b, x, e)) && llama_batch_ext_set_pos(b, x, p) && set_output(b, x, true) &&
             (t.row < 0 || llama_batch_ext_set_tree(b, x, t.row, t.par));
    }
    if (!ok || llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) != 0) {
        printf("a batch failed\n");
        exit(1);
    }
    llama_batch_ext_free(b);
    values out;
    const int n_embd = llama_model_n_embd_out(llama_get_model(ctx));
    for (size_t i = 0; i < toks.size(); i++) {
        const float * f = hidden ? llama_get_embeddings_ith(ctx, i) : llama_get_logits_ith(ctx, i);
        out.emplace_back(f, f + (hidden ? n_embd : n_vocab));
    }
    return out;
}

static values embed(const llama_model * m, const std::vector<token> & toks) {
    values out(toks.size(), std::vector<float>(llama_model_n_embd(m)));
    for (size_t i = 0; i < toks.size(); i++) llama_model_get_tok_embd_rows(m, &toks[i].id, 1, out[i].data());
    return out;
}

static double diff(const std::vector<float> & a, const std::vector<float> & b) {
    const auto [lo, hi] = std::minmax_element(b.begin(), b.end());
    double d = 0;
    for (size_t i = 0; i < a.size(); i++) d = std::max(d, (double) std::fabs(a[i] - b[i]));
    return d / (*hi - *lo);
}

static std::vector<token> chain(const ids & v, int32_t pos, int32_t seq = 0, bool tree = false) {
    std::vector<token> out;
    for (int32_t i = 0; i < (int32_t) v.size(); i++) out.push_back({v[i], pos + i, seq, tree ? i : -1, i - 1});
    return out;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s MODEL [CUT] [ROWS]\n", argv[0]);
        return 1;
    }
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l == GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }, nullptr);
    llama_backend_init();
    int n_gpu = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        n_gpu += ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU;
    }
    const auto gpu = [&](int k) { return n_gpu > 0 ? k % n_gpu : 0; };
    std::mt19937 rng(1);
    const auto random_ids = [&](size_t n) {
        ids v;
        for (size_t i = 0; i < n; i++) v.push_back((int32_t) (rng() % n_vocab));
        return v;
    };

    llama_model * model = load(argv[1], 0, -1, 0);
    n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int32_t cut = argc > 2 ? atoi(argv[2]) : llama_model_n_layer(model) / 2;
    const int     n   = argc > 3 ? atoi(argv[3]) : 24;
    setenv("LLAMA_GRAPH_REUSE_DISABLE", "1", 1);
    llama_context * whole = context(model, false, false);
    unsetenv("LLAMA_GRAPH_REUSE_DISABLE");
    bool ok = true;

    {
        llama_model   * ma = load(argv[1], 0, cut, gpu(1)), * mb = load(argv[1], cut, -1, gpu(2));
        const bool ids = cut <= llama_model_layer_last_token(mb);
        llama_context * a  = context(ma, true, false), * b = context(mb, false, false);
        double d = 0;
        int32_t pos = 0;
        for (size_t some : {24, 1, 1, 3, 2, 64, 64, 64, 64, 3, 1, 2, 0, 24, 1, 3}) {   // past 256 tokens the caches' views grow
            if (!a || !b) break;
            if (some == 0) {   // the sequence ends, another takes its place
                for (llama_context * c : {a, b, whole}) llama_memory_seq_rm(llama_get_memory(c), 0, -1, -1);
                pos = 0;
                continue;
            }
            if (llama_model_rope_type(model) == LLAMA_ROPE_TYPE_NONE && pos + (int32_t) some > llama_model_n_ctx_train(model)) break;
            const auto   toks = chain(random_ids(some), pos);
            pos += (int32_t) some;
            auto first = toks;
            if (llama_model_layer_last_token(mb) < 0) for (auto & t : first) t.id = 0;   // no layer reads them
            const values e = embed(mb, toks), h = run(a, first, &e, true, true), got = run(b, toks, &h, ids), want = run(whole, toks);
            for (size_t i = 0; i < got.size(); i++) d = std::max(d, diff(got[i], want[i]));
        }
        printf("split at %d of %d: %s", cut, llama_model_n_layer(model), !a || !b ? "refused" : d == 0 ? "the same bit for bit" : "DIFFERENT");
        ok = d == 0;
        if (a) llama_free(a);
        if (b) llama_free(b);
        llama_model_free(ma);
        llama_model_free(mb);
    }

    llama_context * tree = context(model, false, true);
    llama_memory_t  mem  = llama_get_memory(tree);
    if (!llama_memory_seq_tree_keep(mem, 0, 0)) {
        printf("; no tree passes\n");
        return ok ? 0 : 2;
    }
    double d = 0;
    std::vector<ids> kept;
    for (int32_t q = 0; q < 3; q++) {
        kept.push_back(random_ids(60 - 4*q));   // the caches' views grow during the test
        run(tree, chain(kept[q], 0, q, true));
        ok = llama_memory_seq_tree_keep(mem, q, (1ull << kept[q].size()) - 1) && ok;
    }
    for (int piece : {5, 1, n}) {
        // in each sequence a tree: each row continues one of the three before it. Its rows go in order, up to piece a batch
        std::vector<std::vector<token>> t(3);
        for (int32_t q = 0; q < 3; q++) {
            for (int32_t r = 0; r < n; r++) {
                const int32_t par = r == 0 ? -1 : r - 1 - (int32_t) (rng() % std::min(r, 3));
                t[q].push_back({(int32_t) (rng() % n_vocab), par < 0 ? (int32_t) kept[q].size() : t[q][par].pos + 1, q, r, par});
            }
        }
        const auto path = [&](const token & x) {
            ids p;
            for (int32_t r = x.row; r >= 0; r = t[x.seq][r].par) p.insert(p.begin(), r);
            return p;
        };
        for (size_t at[3] = {}; at[0] + at[1] + at[2] < (size_t) 3*n;) {
            std::vector<token> batch;
            for (int32_t q = 0; q < 3; q++) {
                const size_t some = piece == n ? n : rng() % (piece + 1);
                for (size_t r = 0; r < some && at[q] < (size_t) n; r++) batch.push_back(t[q][at[q]++]);
            }
            if (batch.empty()) continue;
            const values got = run(tree, batch);
            for (size_t i = 0; i < batch.size(); i++) {
                ids v = kept[batch[i].seq];
                for (int32_t r : path(batch[i])) v.push_back(t[batch[i].seq][r].id);
                llama_memory_clear(llama_get_memory(whole), true);
                d = std::max(d, diff(got[i], run(whole, chain(v, 0)).back()));
            }
        }
        for (int32_t q = 0; q < 3; q++) {
            uint64_t mask = 0;
            for (int32_t r : path(t[q][n - 1])) {
                mask |= 1ull << r;
                kept[q].push_back(t[q][r].id);
            }
            ok = llama_memory_seq_tree_keep(mem, q, mask) && ok;
        }
    }
    ok = ok && d < 1e-2;
    printf("; trees of %d rows: max diff %.1e of the range%s\n", n, d, ok ? "" : " FAILED");
    return ok ? 0 : 2;
}
