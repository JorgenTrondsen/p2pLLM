// p2p-record MODEL PROMPTS OUT [PART/PARTS [MAX_NEW [SEQS]]]: what a drafter learns from. The model answers the prompts (token
//        ids, a line each) with its likeliest tokens. OUT: a record for every token of prompt and answer: the token, its
//        position, the prompt's length, the TOP likeliest next tokens with their probabilities (0 inside the prompt), and the
//        hidden state the drafter reads after it, in bf16. PART/PARTS: only a share of the prompts, for a GPU each
#include "llama-ext.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <vector>

static constexpr int TOP = 32;

// picks on the GPU: each row's TOP likeliest tokens and their probabilities
static llama_sampler * top_sampler() {
    static llama_sampler_i iface = [] {
        llama_sampler_i i = {};
        i.name          = [](const llama_sampler *) { return "top"; };
        i.backend_init  = [](llama_sampler *, ggml_backend_buffer_type_t, uint32_t) { return true; };
        i.backend_apply = [](llama_sampler *, ggml_context * ctx, ggml_cgraph *, llama_sampler_data * d) {
            ggml_tensor * p = ggml_soft_max(ctx, d->logits);
            d->candidates = ggml_top_k(ctx, d->logits, TOP);
            d->logits     = ggml_get_rows(ctx, ggml_reshape_3d(ctx, p, 1, p->ne[0], p->ne[1]), d->candidates);
        };
        return i;
    }();
    llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain, llama_sampler_init(&iface, nullptr));
    return chain;
}

struct record {
    int32_t token, pos, n_prompt, top[TOP];
    float   p[TOP];
};

struct text {
    std::vector<int32_t>     tokens;
    size_t                   n_prompt = 0, n_run = 0;
    std::vector<record>      records;
    std::vector<ggml_bf16_t> states;
};

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s MODEL PROMPTS OUT [PART/PARTS [MAX_NEW [SEQS]]]\n", argv[0]);
        return 1;
    }
    int part = 0, parts = 1;
    if (argc > 4) sscanf(argv[4], "%d/%d", &part, &parts);
    const size_t max_new = argc > 5 ? atoi(argv[5]) : 512;
    const int    n_seq   = argc > 6 ? atoi(argv[6]) : 64;

    llama_log_set([](ggml_log_level l, const char * s, void *) {
        if (l == GGML_LOG_LEVEL_ERROR) fputs(s, stderr);
    }, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx        = n_seq * 2048;
    cp.n_batch      = 2048;
    cp.kv_unified   = true;
    cp.n_seq_max    = n_seq;
    cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx || !llama_set_sampler(ctx, -1, top_sampler())) return 1;
    llama_set_embeddings_nextn(ctx, true, false);

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t       width = llama_model_n_embd_nextn(model);
    llama_batch_ext *   batch = llama_batch_ext_init(ctx);
    std::ifstream       prompts(argv[2]);
    FILE *              out = fopen(argv[3], "wb");
    std::vector<text>   seqs(n_seq);
    std::string         line;
    size_t              n_lines = 0, n_texts = 0, n_tokens = 0;

    while (true) {
        llama_batch_ext_clear(batch);
        std::vector<int> rows;                                      // each row's sequence
        for (int s = 0; s < n_seq; s++) {
            text & t = seqs[s];
            while (t.tokens.empty() && std::getline(prompts, line)) {
                if ((int) (n_lines++ % parts) != part) continue;
                std::istringstream in(line);
                for (int32_t id; in >> id;) t.tokens.push_back(id);
                if (t.tokens.size() + max_new > 2048) t.tokens.clear();      // longer: left out
                t.n_prompt = t.tokens.size();
            }
            for (size_t i = t.n_run; i < t.tokens.size() && rows.size() < cp.n_batch; i++, rows.push_back(s)) {
                const int32_t   row = llama_batch_ext_add_token(batch, s, t.tokens[i]);
                const llama_pos p = (llama_pos) i, pos[4] = {p, p, p, 0};       // M-RoPE models read all four
                llama_batch_ext_set_pos(batch, row, pos);
                llama_batch_ext_set_output_logits(batch, row, i + 1 >= t.n_prompt);
            }
        }
        if (rows.empty()) break;
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) return 1;

        for (size_t i = 0; i < rows.size(); i++) {
            text & t = seqs[rows[i]];
            record r = {t.tokens[t.n_run], (int32_t) t.n_run, (int32_t) t.n_prompt, {}, {}};
            t.states.resize(t.states.size() + width);
            ggml_fp32_to_bf16_row(llama_get_embeddings_nextn_ith(ctx, i), t.states.data() + t.n_run * width, width);
            if (++t.n_run >= t.n_prompt) {
                std::copy_n(llama_get_sampled_candidates_ith(ctx, i), TOP, r.top);
                std::copy_n(llama_get_sampled_logits_ith(ctx, i), TOP, r.p);
                if (t.n_run < t.n_prompt + max_new && !llama_vocab_is_eog(vocab, r.token)) {
                    t.tokens.push_back(r.top[std::max_element(r.p, r.p + TOP) - r.p]);
                }
            }
            t.records.push_back(r);
        }
        for (int s = 0; s < n_seq; s++) {
            text & t = seqs[s];
            if (t.tokens.empty() || t.n_run < t.tokens.size()) continue;
            for (size_t i = 0; i < t.n_run; i++) {
                fwrite(&t.records[i], sizeof(record), 1, out);
                fwrite(t.states.data() + i * width, sizeof(ggml_bf16_t), width, out);
            }
            n_tokens += t.n_run;
            if (++n_texts % 100 == 0) fprintf(stderr, "%zu texts, %zu tokens\n", n_texts, n_tokens);
            llama_memory_seq_rm(llama_get_memory(ctx), s, -1, -1);
            t = {};
        }
    }
    fprintf(stderr, "%zu texts, %zu tokens, states of %d values\n", n_texts, n_tokens, width);
    return fclose(out);
}
