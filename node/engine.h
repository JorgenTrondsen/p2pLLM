// p2p engine: a C API over our llama.cpp for a node holding layers [layer_start, layer_end) of a model, so the
// networking (Rust) needn't know llama.cpp's structs. One engine per process; calls from one thread.
#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct p2p_engine p2p_engine;

// load layers [layer_start, layer_end) (layer_end < 0: through the last, with the output) on GPU gpu, with room for
// n_seq sequences of n_ctx_seq tokens; NULL on failure. n_draft > 0: speculative decoding with draft trees of up to
// n_tree rows (2..64), in n_draft steps of 4 guesses, 8 candidates after each: every node runs a pass's rows
// as a tree (llama_batch_ext_set_tree) and keeps the path the model agreed with, and the last range drafts with the
// model's MTP layers (none in the model, or caches that can't take tree passes: it doesn't draft).
p2p_engine * p2p_engine_open(const char * model, int32_t layer_start, int32_t layer_end, int32_t gpu, int32_t n_seq,
                             int32_t n_ctx_seq, int32_t n_draft, int32_t n_tree);
void p2p_engine_close(p2p_engine * e);

int32_t p2p_engine_n_embd (const p2p_engine * e);    // values of a hidden state, of each of its streams
int32_t p2p_engine_n_in   (const p2p_engine * e);    // values a row comes with: several streams side by side on some models (Qwen4: 4)
int32_t p2p_engine_n_out  (const p2p_engine * e);    // values it goes on with: one stream to the first node, its token's embedding
int32_t p2p_engine_n_ids  (const p2p_engine * e);    // rows go through this many layers with their token ids (Qwen4: 2, for its n-grams; else 0)
int32_t p2p_engine_n_draft(const p2p_engine * e);    // how deep the last range drafts (0: it doesn't)
bool    p2p_engine_first  (const p2p_engine * e);    // holds layer 0
bool    p2p_engine_last   (const p2p_engine * e);    // holds the output and the token embeddings: gives tokens

// A row of a call: token id (and a hidden state, given beside) of sequence seq at position pos. In a tree pass it's row
// `row` of seq's open one and continues its row par (-1: the pass's root; row 0 opens a pass); else row -1 (a prompt's, or
// passes without drafting). pick: the last node gives the token it picks after it.
typedef struct {
    int32_t seq, id, pos, row, par, pick;
} p2p_token;

// The rows of a call, up to 64, are of any sequences, in any number each, a sequence's in order: of one
// pass, or no pass and then, when drafting, no more than n_tree.

// a node before the last: run n rows from their hidden states before the range (n x n_in; the first node: the tokens' embeddings);
// out gets those after it (n x n_out). Their ids count only up to layer n_ids. 0 on success.
int32_t p2p_engine_run(p2p_engine * e, int32_t n, const p2p_token * rows, const float * hidden, float * out);

// a node before the last: close seq's open pass, its rows in the bit set rows (a path from row 0) stay, the others go. 0 on
// success.
int32_t p2p_engine_keep(p2p_engine * e, int32_t seq, uint64_t rows);

// the last node: the embeddings of n tokens (n x n_out), for the first node. 0 on success.
int32_t p2p_engine_embed(const p2p_engine * e, int32_t n, const int32_t * ids, float * out);

// the last node: run n rows (as above; hidden NULL if it holds the whole model) and pick the token after those that want one (greedy) into picks (else
// -1). 0 on success.
int32_t p2p_engine_head_run(p2p_engine * e, int32_t n, const p2p_token * rows, const float * hidden, int32_t * picks);

// the last node: keep, for the passes of n_seqs sequences decided together (rows 0: nothing open); the drafter takes the
// rows that stay. 0 on success.
int32_t p2p_engine_head_keep(p2p_engine * e, int32_t n_seqs, const int32_t * seqs, const uint64_t * rows);

// the last node: one draft step of the trees of n_seqs sequences, together: of the first n_roots, after a keep, new ones from these
// roots (the last tokens made, id and pos); of the others those begun (after n_draft steps nothing runs). A pass takes the guesses at
// least likely[i] (0..1) to be reached, up to max_rows with the likeliest of the whole tree: the step's new ones into out
// (n_seqs x max_rows), a sequence's after another's, parents before their children, likeliest first (row 0, the root, with
// the first step); more: whether a next step would run guesses of it. Returns how many, < 0 on failure.
int32_t p2p_engine_head_draft(p2p_engine * e, int32_t n_seqs, const int32_t * seqs, int32_t n_roots, const p2p_token * roots,
                              int32_t max_rows, const float * likely, p2p_token * out, bool * more);

// forget sequence seq (its cache rows); the next use starts at position 0
void p2p_engine_free_seq(p2p_engine * e, int32_t seq);

// the model's tokenizer: tokens written (up to max), or minus the number needed, with the model's BOS and the names of special
// tokens read as such; whether a token ends generation
int32_t p2p_engine_tokenize(const p2p_engine * e, const char * text, int32_t len, int32_t * out, int32_t max);
bool    p2p_engine_is_eog  (const p2p_engine * e, int32_t token);

#ifdef __cplusplus
}
#endif
