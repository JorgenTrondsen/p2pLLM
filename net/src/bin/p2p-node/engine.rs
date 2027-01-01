//! The engine (node/engine.h): layers [start, end) of a model on a GPU, over our llama.cpp.
use std::ffi::{c_char, CString};

use crate::work::Opts;

#[repr(C)]
struct Raw {
    _p: [u8; 0],
}

/// Rows a call takes at most (LLAMA_MAX_TREE_ROWS)
pub const ROWS: usize = 64;

/// A row of a call (p2p_token): token id of sequence seq at position pos; row `row` of the sequence's open tree pass,
/// continuing its row par, or -1; pick (0 or 1): the head gives the token it picks after it
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Row {
    pub seq: i32,
    pub id: i32,
    pub pos: i32,
    pub row: i32,
    pub par: i32,
    pub pick: i32,
}

extern "C" {
    fn p2p_engine_open(model: *const c_char, start: i32, end: i32, gpu: i32, n_seq: i32, n_ctx_seq: i32, n_draft: i32,
                       n_tree: i32) -> *mut Raw;
    fn p2p_engine_close(e: *mut Raw);
    fn p2p_engine_n_embd(e: *const Raw) -> i32;
    fn p2p_engine_n_in(e: *const Raw) -> i32;
    fn p2p_engine_n_out(e: *const Raw) -> i32;
    fn p2p_engine_n_ids(e: *const Raw) -> i32;
    fn p2p_engine_n_draft(e: *const Raw) -> i32;
    fn p2p_engine_first(e: *const Raw) -> bool;
    fn p2p_engine_last(e: *const Raw) -> bool;
    fn p2p_engine_run(e: *mut Raw, n: i32, rows: *const Row, hidden: *const f32, out: *mut f32) -> i32;
    fn p2p_engine_embed(e: *const Raw, n: i32, ids: *const i32, out: *mut f32) -> i32;
    fn p2p_engine_keep(e: *mut Raw, seq: i32, rows: u64) -> i32;
    fn p2p_engine_head_run(e: *mut Raw, n: i32, rows: *const Row, hidden: *const f32, picks: *mut i32) -> i32;
    fn p2p_engine_head_keep(e: *mut Raw, n_seqs: i32, seqs: *const i32, rows: *const u64) -> i32;
    fn p2p_engine_head_draft(e: *mut Raw, n_seqs: i32, seqs: *const i32, n_roots: i32, roots: *const Row, max_rows: i32,
                             likely: *const f32, out: *mut Row, more: *mut bool) -> i32;
    fn p2p_engine_free_seq(e: *mut Raw, seq: i32);
    fn p2p_engine_tokenize(e: *const Raw, text: *const c_char, len: i32, out: *mut i32, max: i32) -> i32;
    fn p2p_engine_is_eog(e: *const Raw, token: i32) -> bool;
}

pub struct Engine {
    raw: *mut Raw,
    /// values of a hidden state (of each stream), and of all that a row comes with and goes on with
    pub n_embd: usize,
    pub n_in: usize,
    pub n_out: usize,
    /// layers that rows go through with their token ids
    pub n_ids: i32,
    /// how deep the head drafts (0: it doesn't)
    pub n_draft: usize,
    pub first: bool,
    pub last: bool,
}

/// hidden states beside a call's rows: none (empty) on a one-node path
fn states(h: &[f32]) -> *const f32 {
    if h.is_empty() { std::ptr::null() } else { h.as_ptr() }
}

impl Engine {
    /// layers [start, end) (see engine.h)
    pub fn open(o: &Opts, start: i32, end: i32) -> anyhow::Result<Self> {
        let path = CString::new(o.model.as_str())?;
        let raw = unsafe { p2p_engine_open(path.as_ptr(), start, end, o.gpu, o.seqs, o.ctx, o.draft, o.tree) };
        anyhow::ensure!(!raw.is_null(), "couldn't load layers [{start}, {end}) of {}", o.model);
        unsafe {
            Ok(Engine {
                raw,
                n_embd: p2p_engine_n_embd(raw) as usize,
                n_in: p2p_engine_n_in(raw) as usize,
                n_out: p2p_engine_n_out(raw) as usize,
                n_ids: p2p_engine_n_ids(raw),
                n_draft: p2p_engine_n_draft(raw) as usize,
                first: p2p_engine_first(raw),
                last: p2p_engine_last(raw),
            })
        }
    }

    /// a node before the last: run rows of any sequences, up to ROWS, from their hidden states before the range (n_in a row);
    /// those after it (n_out a row)
    pub fn run(&mut self, rows: &[Row], hidden: &[f32]) -> anyhow::Result<Vec<f32>> {
        let mut out = vec![0f32; rows.len() * self.n_out];
        let rc = unsafe { p2p_engine_run(self.raw, rows.len() as i32, rows.as_ptr(), states(hidden), out.as_mut_ptr()) };
        anyhow::ensure!(rc == 0, "{} rows failed ({rc})", rows.len());
        Ok(out)
    }

    /// the head: the embeddings of tokens (n_out each), for the first node
    pub fn embed(&self, ids: &[i32]) -> anyhow::Result<Vec<f32>> {
        let mut out = vec![0f32; ids.len() * self.n_out];
        let rc = unsafe { p2p_engine_embed(self.raw, ids.len() as i32, ids.as_ptr(), out.as_mut_ptr()) };
        anyhow::ensure!(rc == 0, "no embeddings of {} tokens", ids.len());
        Ok(out)
    }

    /// close seq's open pass: its rows in `rows` (a bit a row) stay, the others go
    pub fn keep(&mut self, seq: i32, rows: u64) -> anyhow::Result<()> {
        let rc = unsafe { p2p_engine_keep(self.raw, seq, rows) };
        anyhow::ensure!(rc == 0, "couldn't keep rows {rows:#x} of seq {seq}");
        Ok(())
    }

    /// the head: run rows (as run; no hidden states on a one-node path); the token the model picks after those that want
    /// one (else -1)
    pub fn head_run(&mut self, rows: &[Row], hidden: &[f32]) -> anyhow::Result<Vec<i32>> {
        let mut picks = vec![0i32; rows.len()];
        let rc = unsafe { p2p_engine_head_run(self.raw, rows.len() as i32, rows.as_ptr(), states(hidden), picks.as_mut_ptr()) };
        anyhow::ensure!(rc == 0, "{} rows failed ({rc}) on the head", rows.len());
        Ok(picks)
    }

    /// the head: keep for each of seqs (rows 0: nothing open); the drafter takes the rows that stay
    pub fn head_keep(&mut self, seqs: &[i32], rows: &[u64]) -> anyhow::Result<()> {
        let rc = unsafe { p2p_engine_head_keep(self.raw, seqs.len() as i32, seqs.as_ptr(), rows.as_ptr()) };
        anyhow::ensure!(rc == 0, "the head couldn't keep ({rc}) rows of seqs {seqs:?}");
        Ok(())
    }

    /// the head: a draft step of the trees of seqs together, new ones of the first, after a keep, from these roots, and those
    /// begun of the others: the new rows of each pass, up to max_rows in all, each as likely to be reached as `likely` says for
    /// its sequence, a sequence's after another's, parents first; and whether there's more to draft for each
    pub fn head_draft(&mut self, seqs: &[i32], roots: &[Row], max_rows: usize, likely: &[f32]) -> anyhow::Result<(Vec<Row>, Vec<bool>)> {
        let (mut out, mut more) = (vec![Row::default(); seqs.len() * max_rows], vec![false; seqs.len()]);
        let n = unsafe {
            p2p_engine_head_draft(self.raw, seqs.len() as i32, seqs.as_ptr(), roots.len() as i32, roots.as_ptr(), max_rows as i32,
                                  likely.as_ptr(), out.as_mut_ptr(), more.as_mut_ptr())
        };
        anyhow::ensure!(n >= 0, "the head failed ({n}) to draft for seqs {seqs:?}");
        out.truncate(n as usize);
        Ok((out, more))
    }

    pub fn free_seq(&mut self, seq: i32) {
        unsafe { p2p_engine_free_seq(self.raw, seq) }
    }

    pub fn tokenize(&self, text: &str) -> Vec<i32> {
        let mut out = vec![0i32; text.len() + 16];
        let p = text.as_ptr() as *const c_char;
        let mut n = unsafe { p2p_engine_tokenize(self.raw, p, text.len() as i32, out.as_mut_ptr(), out.len() as i32) };
        if n < 0 {
            out.resize((-n) as usize, 0);
            n = unsafe { p2p_engine_tokenize(self.raw, p, text.len() as i32, out.as_mut_ptr(), out.len() as i32) };
        }
        out.truncate(n.max(0) as usize);
        out
    }

    pub fn is_eog(&self, token: i32) -> bool {
        unsafe { p2p_engine_is_eog(self.raw, token) }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        unsafe { p2p_engine_close(self.raw) }
    }
}
