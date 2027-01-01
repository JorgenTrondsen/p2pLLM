//! The compute thread: the engine, and what a node does with the rows it receives. On a path's head also the requests:
//! prompts and passes go round from here, and the tokens to the clients.
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    sync::{atomic::{AtomicU64, Ordering::Relaxed}, mpsc as std_mpsc},
    time::{Duration, Instant},
};

use libp2p::PeerId;
use p2p::{
    proto::{Frame, Rows, Tree},
    wire,
};
use tokio::sync::mpsc;

use crate::engine::{Engine, Row, ROWS};

/// Rows a node runs at once while it keeps up: for more llama.cpp loads cuBLAS, 140 MB of host memory (and a few MB of
/// kernels for every other number of rows, so powers of 2)
const FEW: usize = 16;
/// Rows of a prompt that go round together: few, as they hold up every other request's pass at each link
const PIECE: usize = 8;
/// Draft steps the head takes, while it has passes to draft, before it runs the rows that came back: few, as they wait for it,
/// and not one, as a run takes about as long as two steps
const CHECK: usize = 4;
/// Runs the head does at most before it looks at what came in: with long prompts waiting it would seem stuck for seconds
const TURN: usize = 8;
/// How long this thread stays awake for more rows after a run: asleep its core slows down, and the next run with it
const AWAKE: Duration = Duration::from_millis(5);

/// The options of the node's work (see main.rs)
#[derive(Clone)]
pub struct Opts {
    pub model: String,
    pub gpu: i32,
    pub seqs: i32,
    pub ctx: i32,
    pub exact: bool,
    pub draft: i32,
    pub tree: i32,
}

/// Told once a frame is computed
pub type Took = mpsc::UnboundedSender<()>;

pub enum In {
    /// from the node before this one on a request's path
    Frame(Took, Frame),
    /// head: a client's request, its path, and the tokens it has from a path that was lost
    Start { req: u64, path: Vec<PeerId>, prompt: String, made: Vec<i32>, max_new: i32 },
    /// head: the client of a request is gone
    Gone(u64),
    /// requests that are off
    Drop(Vec<u64>),
    /// asks for Out::Holds, which shows too that this thread goes on
    Holds,
    /// other layers to load: this thread ends
    Stop,
}

pub enum Out {
    Next(PeerId, Frame),
    Client(u64, Frame),
    /// layers loaded: the range, whether this node can be a head
    Loaded((i32, i32), bool),
    Holds(Vec<u64>),
    /// head: a request is done and gone from its path; any node: one that it can't run
    Done(u64),
    Cant(u64),
    /// for the links (main.rs): a request whose client is gone; the next node doesn't take what it's sent
    Gone(u64),
    Stuck(PeerId),
    Fatal(String),
}

/// A request here: its sequence, the next node of its path, the frames it has had
struct Here {
    seq: i32,
    next: PeerId,
    n: u32,
}

/// A client's request, on the head
#[derive(Default)]
struct Req {
    req: u64,
    path: Vec<PeerId>,
    max_new: usize,
    made: usize,
    /// the rows going round: the prompt, then a pass at a time: a tree of drafted tokens, its root the last token made (the
    /// root alone without drafting); and the tokens the model picks after those that have run
    pass: Vec<Row>,
    picks: Vec<i32>,
    /// frames sent; rows in since, by frame, their hidden states still packed; rows of a decided pass still to come round
    n: u32,
    wait: usize,
    came: VecDeque<(usize, bool, Vec<u8>)>,
    skip: usize,
    /// when the pass's root left; whether there's more of it to draft
    sent: Option<Instant>,
    drafting: bool,
    passes: usize,
}

impl Req {
    /// the rows the model agrees with, from the root: decided once the last one's pick is no child's token (None: a
    /// row it needs hasn't run yet)
    fn path(&self) -> Option<Vec<usize>> {
        let mut path = vec![0];
        loop {
            let r = *path.last().unwrap();
            let pick = *self.picks.get(r)?;
            match (r + 1..self.pass.len()).find(|&c| self.pass[c].par == r as i32 && self.pass[c].id == pick) {
                Some(c) => path.push(c),
                None => return Some(path),
            }
        }
    }
}

/// How likely to be reached a drafted row must be to go, on the head, for the requests of a path. Once the roots' trips get
/// slower than the fastest, rows wait somewhere (a link, a node, the head): then as likely as it takes for the passes to have
/// on average the rows the path takes. A pass whose next tokens are easy to guess has more, another fewer
struct Pace {
    /// rows of passes the path takes at once; at first a guess
    most: f64,
    /// s of a root's trip until the head has run it: the fastest; the fastest of those that left since the last change
    best: f64,
    trip: f64,
    since: Instant,
}

impl Pace {
    fn new() -> Self {
        Pace { most: 2048.0, best: f64::INFINITY, trip: f64::INFINITY, since: Instant::now() }
    }

    /// the rows the path takes of each of n requests' passes, at most `tree`
    fn rows(&self, n: usize, tree: usize) -> f64 {
        (self.most / n.max(1) as f64).max(4.0).min(tree as f64)
    }

    /// how likely a row of theirs must be: where the path takes only R rows of a pass 1 / R, as about R are likelier than that;
    /// at least 0.08%, as on a short path a pass waits for its drafting
    fn likely(&self, n: usize, tree: usize) -> f32 {
        let rows = self.rows(n, tree);
        if rows < tree as f64 { 1.0 / rows as f32 } else { 8e-4 }
    }

    /// a root has run that left at `sent`, n requests on the path; alone: no other is on this head, so this is what a trip
    /// takes. After two trips at the same pace: of the rows on the path as many as would make it 10% slower than the fastest
    /// can stay, and two a request may queue
    fn back(&mut self, sent: Instant, n: usize, alone: bool, tree: usize) {
        let trip = sent.elapsed().as_secs_f64();
        self.best = if alone { trip } else { self.best.min(trip) };
        if sent >= self.since {
            self.trip = self.trip.min(trip);
        }
        let trip = self.trip;
        if self.since.elapsed().as_secs_f64() < 2.0 * trip {
            return;
        }
        let rows = self.rows(n, tree);
        let ours = rows * n as f64;
        let stay = ours * 1.1 * self.best / trip + (2 * n).max(64) as f64;
        if stay < ours || rows < tree as f64 {
            self.most = stay;
        }
        tracing::debug!(n, rows, now = self.rows(n, tree), best = self.best, trip, "pace");
        // the roots that leave once what's queued now is gone tell how the new pace does
        self.since = Instant::now() + Duration::from_secs_f64((trip - self.best).max(0.0));
        self.trip = f64::INFINITY;
    }
}

struct Work {
    e: Engine,
    o: Opts,
    me: PeerId,
    /// the layer after its last
    end: i32,
    coder: wire::Coder,
    out: mpsc::UnboundedSender<Out>,
    free: Vec<i32>,
    here: HashMap<u64, Here>,
    /// not on a head: frames in, whose rows run together; those taken in, to tell of after the next run
    waiting: VecDeque<(Took, Frame)>,
    taken: Vec<Took>,
    /// head: its requests by sequence, and the pace of each path
    reqs: BTreeMap<i32, Req>,
    paces: HashMap<Vec<PeerId>, Pace>,
    /// head: draft steps since the last check
    steps: usize,
}

impl Work {
    fn send(&self, o: Out) {
        let _ = self.out.send(o);
    }

    /// a request takes a free sequence; None: no room, or this node isn't on its path
    fn enter(&mut self, req: u64, path: &[PeerId]) -> Option<(i32, PeerId)> {
        let i = path.iter().position(|p| *p == self.me)?;
        let (seq, next) = (self.free.pop()?, path[(i + 1) % path.len()]);
        self.here.insert(req, Here { seq, next, n: 0 });
        Some((seq, next))
    }

    fn exit(&mut self, req: u64) {
        if let Some(h) = self.here.remove(&req) {
            self.e.free_seq(h.seq);
            self.reqs.remove(&h.seq);
            self.free.push(h.seq);
        }
    }

    /// the sequence of a frame's request; None: the request is off, or (then it goes) a frame before this one got lost
    fn seq_of(&mut self, f: &Rows) -> Option<i32> {
        let h = self.here.get_mut(&f.req)?;
        h.n += 1;
        if h.n == f.n {
            return Some(h.seq);
        }
        tracing::warn!(req = f.req, n = f.n, had = h.n - 1, "frames lost");
        self.exit(f.req);
        self.send(Out::Cant(f.req));
        None
    }

    /// rows of a sequence from the head to the path's first node (on a one-node path they're in at the head at once); keep:
    /// the rows of its last pass that stay
    fn feed(&mut self, rows: &[Row], keep: u64) -> anyhow::Result<()> {
        let r = self.reqs.get_mut(&rows[0].seq).unwrap();
        r.n += 1;
        let (req, n) = (r.req, r.n);
        let of = |f: fn(&Row) -> i32| rows.iter().map(f).collect::<Vec<i32>>();
        let tree = (rows[0].row >= 0).then(|| Tree { row0: rows[0].row, par: of(|r| r.par), keep });
        let mut f = Rows { req, n, pos: of(|r| r.pos), tree, ids: vec![], exact: self.o.exact, bytes: vec![] };
        if self.e.first {
            self.rows(f);
        } else {
            let ids = of(|r| r.id);
            f.bytes = self.coder.encode(&self.e.embed(&ids)?, f.exact);
            f.ids = if self.e.n_ids > 0 { ids } else { vec![] };
            self.send(Out::Next(self.here[&req].next, Frame::Rows(f)));
        }
        Ok(())
    }

    /// the head: rows back round wait for what else is in, of any requests, to run together
    fn rows(&mut self, f: Rows) {
        let n = f.pos.len();
        let Some(r) = self.seq_of(&f).and_then(|seq| self.reqs.get_mut(&seq)) else { return }; // done
        if r.skip > 0 {
            r.skip -= n;
        } else {
            r.wait += n;
            r.came.push_back((n, f.exact, f.bytes));
        }
    }

    /// not the head: the first of the rows waiting run, of any requests, and their hidden states go on to each one's next
    /// node: 1, 2, 4, .. FEW at once, more only if this node falls behind
    fn run_waiting(&mut self) -> anyhow::Result<()> {
        let n_rows = |f: &(Took, Frame)| if let Frame::Rows(f) = &f.1 { f.pos.len() } else { 0 };
        let total = self.waiting.iter().map(n_rows).sum::<usize>().max(1);
        let most = if total > 3 * FEW { ROWS } else { FEW.min(1 << total.ilog2()) };
        let (mut frames, mut rows, mut hidden): (Vec<Rows>, Vec<Row>, Vec<f32>) = Default::default();
        while let Some((took, f)) = self.waiting.pop_front() {
            let run = |req| frames.iter().filter(|w| w.req == req).map(|w| w.pos.len()).sum::<usize>(); // its rows in this run
            let f = match f {
                Frame::Path { req, path } => {
                    match self.enter(req, &path) {
                        Some((_, next)) if Some(&next) == path.last() => {} // the head knows
                        Some((_, next)) => self.send(Out::Next(next, Frame::Path { req, path })),
                        None => self.send(Out::Cant(req)),
                    }
                    self.taken.push(took);
                    continue;
                }
                Frame::Done { req } if run(req) == 0 => {
                    if let Some(next) = self.here.get(&req).map(|h| h.next) {
                        self.send(Out::Next(next, Frame::Done { req }));
                        self.exit(req);
                    }
                    self.taken.push(took);
                    continue;
                }
                // a pass opens once the rows of the one before have run; a prompt runs no more rows at once than a pass has
                Frame::Rows(f) if rows.is_empty() || rows.len() + f.pos.len() <= most && match &f.tree {
                    Some(t) => t.row0 > 0 || run(f.req) == 0,
                    None => run(f.req) + f.pos.len() <= self.o.tree as usize,
                } => f,
                f => {
                    self.waiting.push_front((took, f));
                    break;
                }
            };
            self.taken.push(took);
            let Some(seq) = self.seq_of(&f) else { continue };
            if let Some(t) = f.tree.as_ref().filter(|t| t.keep != 0) {
                self.e.keep(seq, t.keep)?;
            }
            hidden.extend(self.coder.decode(&f.bytes, f.pos.len() * self.e.n_in / self.e.n_embd, f.exact)?);
            rows.extend(f.pos.iter().enumerate().map(|(i, &pos)| {
                let (row, par) = f.tree.as_ref().map_or((-1, -1), |t| (t.row0 + i as i32, t.par[i]));
                Row { seq, id: f.ids.get(i).copied().unwrap_or(0), pos, row, par, pick: 0 }
            }));
            frames.push(f);
        }
        if rows.is_empty() {
            return Ok(());
        }
        let t = Instant::now();
        let out = self.e.run(&rows, &hidden)?;
        tracing::debug!(frames = frames.len(), n = rows.len(), run_ms = 1e3 * t.elapsed().as_secs_f64(), "ran");
        let mut out = &out[..];
        for f in frames {
            let (mine, rest) = out.split_at(f.pos.len() * self.e.n_out);
            out = rest;
            let Some(next) = self.here.get(&f.req).map(|h| h.next) else { continue };
            let ids = if self.end < self.e.n_ids { f.ids } else { vec![] };
            let (exact, bytes) = (self.o.exact, self.coder.encode(mine, self.o.exact));
            self.send(Out::Next(next, Frame::Rows(Rows { ids, exact, bytes, ..f })));
        }
        Ok(())
    }

    /// the head: the rows waiting run, and then a draft step for every request whose pass isn't all drafted: those this decided
    /// and those begun before. While there are any, rows wait CHECK steps, and only once a pass of theirs is all drafted
    fn run_head(&mut self) -> anyhow::Result<()> {
        let mut decided = vec![];
        let due = self.steps >= CHECK && self.reqs.values().any(|r| r.wait > 0 && !r.drafting);
        if due || !self.reqs.values().any(|r| r.drafting) {
            self.steps = 0;
            for _ in 0..TURN {
                if !self.run_some(&mut decided)? {
                    break;
                }
            }
        }
        self.draft(&decided)
    }

    /// up to ROWS of the rows waiting run at once, of all requests but those decided; false if none wait
    fn run_some(&mut self, decided: &mut Vec<(i32, u64)>) -> anyhow::Result<bool> {
        let (mut rows, mut hidden, mut parts) = (vec![], vec![], vec![]);
        for (&seq, r) in self.reqs.iter_mut().filter(|(s, _)| decided.iter().all(|d| d.0 != **s)) {
            let (most, mut n) = ((ROWS - rows.len()).min(self.o.tree as usize), 0);
            while let Some((k, exact, bytes)) = r.came.pop_front_if(|f| n + f.0 <= most) {
                if !self.e.first {
                    hidden.extend(self.coder.decode(&bytes, k * self.e.n_in / self.e.n_embd, exact)?);
                }
                n += k;
            }
            if n > 0 {
                rows.extend_from_slice(&r.pass[r.picks.len()..][..n]);
                r.wait -= n;
                parts.push((seq, n));
            }
        }
        if rows.is_empty() {
            return Ok(false);
        }
        let t = Instant::now();
        let picks = self.e.head_run(&rows, &hidden)?;
        tracing::debug!(seqs = parts.len(), n = rows.len(), run_ms = 1e3 * t.elapsed().as_secs_f64(), "head ran");
        let mut picks = &picks[..];
        for (seq, n) in parts {
            let (mine, rest) = picks.split_at(n);
            picks = rest;
            let (on_path, alone) = (self.decoding(&self.reqs[&seq].path), self.reqs.len() == 1);
            let r = self.reqs.get_mut(&seq).unwrap();
            if let Some(sent) = r.sent.take() {
                self.paces.get_mut(&r.path).unwrap().back(sent, on_path, alone, self.o.tree as usize);
            }
            r.picks.extend_from_slice(mine);
            decided.extend(self.decide(seq)?.map(|keep| (seq, keep)));
        }
        Ok(true)
    }

    /// seq's rows so far have run. A prompt's last gives the first token. A pass is decided once the path the model agrees
    /// with is: its last row's pick is no child's token. The path's tokens go to the client, and unless it's done the next
    /// pass's root goes round at once, with the path's rows, which stay (returned: a bit a row, 0 after a prompt)
    fn decide(&mut self, seq: i32) -> anyhow::Result<Option<u64>> {
        let r = self.reqs.get_mut(&seq).unwrap();
        let prompt = r.made == 0;
        let path = if prompt { (r.picks.len() == r.pass.len()).then(|| vec![r.pass.len() - 1]) } else { r.path() };
        let Some(path) = path else { return Ok(None) }; // more to come
        let tree = self.e.n_draft > 0;
        let keep = if tree && !prompt { path.iter().fold(0, |m, &x| m | 1 << x) } else { 0 };
        let got: Vec<i32> = path.iter().map(|&x| r.picks[x]).collect();
        let pos = r.pass[path[path.len() - 1]].pos + 1;
        tracing::debug!(seq, pos = r.pass[0].pos, n = r.pass.len(), ?path, ?got, "pass at the head");
        r.skip = r.pass.len() - r.picks.len() - r.wait;
        r.wait = 0;
        r.came.clear();
        r.passes += !prompt as usize;
        for &tok in &got {
            r.made += 1;
            let end = r.made >= r.max_new || self.e.is_eog(tok);
            let _ = self.out.send(Out::Client(r.req, Frame::Token { tok: Some(tok), end }));
            if end {
                self.finish(seq);
                return Ok(None);
            }
        }
        let root = Row { seq, id: got[got.len() - 1], pos, row: if tree { 0 } else { -1 }, par: -1, pick: 1 };
        (r.pass, r.picks, r.sent) = (vec![root], vec![], Some(Instant::now()));
        self.feed(&[root], keep)?;
        tracing::debug!(seq, pos, "pass out");
        Ok(Some(keep))
    }

    /// a path's requests past their prompt
    fn decoding(&self, path: &[PeerId]) -> usize {
        self.reqs.values().filter(|r| r.made > 0 && r.path == path).count()
    }

    /// the rows that stay of the passes decided go to the drafter, then a draft step for these and all it's at: the new rows, as
    /// likely as their path's pace asks, go out at once
    fn draft(&mut self, decided: &[(i32, u64)]) -> anyhow::Result<()> {
        let (mut seqs, keep): (Vec<i32>, Vec<u64>) = decided.iter().copied().unzip();
        if !seqs.is_empty() {
            self.e.head_keep(&seqs, &keep)?;
        }
        if self.e.n_draft == 0 {
            return Ok(());
        }
        let roots: Vec<Row> = seqs.iter().map(|s| self.reqs[s].pass[0]).collect();
        seqs.extend(self.reqs.iter().filter(|(s, r)| r.drafting && decided.iter().all(|d| d.0 != **s)).map(|(&s, _)| s));
        if seqs.is_empty() {
            return Ok(());
        }
        let tree = self.o.tree as usize;
        let likely = |path: &Vec<PeerId>| self.paces[path].likely(self.decoding(path), tree);
        let least: Vec<f32> = seqs.iter().map(|s| likely(&self.reqs[s].path)).collect();
        let (new, more) = self.e.head_draft(&seqs, &roots, tree, &least)?;
        self.steps += 1;
        for (s, more) in seqs.iter().zip(more) {
            self.reqs.get_mut(s).unwrap().drafting = more;
        }
        for rows in new.chunk_by(|a, b| a.seq == b.seq) {
            let rows = &rows[(rows[0].row == 0) as usize..]; // the root went out already
            let Some(first) = rows.first() else { continue };
            self.reqs.get_mut(&first.seq).unwrap().pass.extend_from_slice(rows);
            rows.chunks(1).try_for_each(|row| self.feed(row, 0))?;
        }
        tracing::debug!(seqs = seqs.len(), new = roots.len(), rows = new.len(), likely = least[0], "drafts out");
        Ok(())
    }

    /// seq's request is done: it goes round as Done for the others to free it, and is gone here once back: rows of its last
    /// pass come before it
    fn finish(&mut self, seq: i32) {
        let r = self.reqs.remove(&seq).unwrap();
        tracing::info!(req = r.req, made = r.made, passes = r.passes,
                       tokens_a_pass = (r.made - r.made.min(1)) as f64 / r.passes.max(1) as f64, "request done");
        if self.e.first {
            self.exit(r.req);
            return self.send(Out::Done(r.req));
        }
        self.send(Out::Next(self.here[&r.req].next, Frame::Done { req: r.req }));
    }

    /// a client's request: its prompt and the tokens it has go round, the path ahead of them
    fn start(&mut self, req: u64, path: Vec<PeerId>, prompt: String, made: Vec<i32>, max_new: i32) -> anyhow::Result<()> {
        let mut ids = self.e.tokenize(&prompt);
        ids.extend(made);
        let room = self.o.ctx - self.o.tree - ids.len() as i32;
        if ids.is_empty() || room < 1 {
            tracing::warn!(req, tokens = ids.len(), "no room for the prompt");
            self.send(Out::Client(req, Frame::Token { tok: None, end: true }));
            self.send(Out::Done(req));
            return Ok(());
        }
        let Some((seq, next)) = self.enter(req, &path) else {
            self.send(Out::Cant(req));
            return Ok(());
        };
        if path.len() > 1 {
            self.send(Out::Next(next, Frame::Path { req, path: path.clone() }));
        }
        if self.paces.len() > 64 {
            self.paces.retain(|p, _| self.reqs.values().any(|r| r.path == *p));
        }
        self.paces.entry(path.clone()).or_insert_with(Pace::new);
        let row = |(i, &id): (usize, &i32)| Row { seq, id, pos: i as i32, row: -1, par: -1, pick: (i + 1 == ids.len()) as i32 };
        let pass: Vec<Row> = ids.iter().enumerate().map(row).collect();
        self.reqs.insert(seq, Req { req, path, max_new: max_new.min(room) as usize, pass: pass.clone(), ..Default::default() });
        pass.chunks(PIECE.min(self.o.tree as usize)).try_for_each(|piece| self.feed(piece, 0))
    }

    fn handle(&mut self, m: In) -> anyhow::Result<()> {
        match m {
            In::Start { req, path, prompt, made, max_new } => self.start(req, path, prompt, made, max_new)?,
            In::Gone(req) => {
                if let Some(seq) = self.reqs.iter().find(|(_, r)| r.req == req).map(|(&s, _)| s) {
                    self.finish(seq);
                }
            }
            In::Drop(reqs) => reqs.into_iter().for_each(|req| self.exit(req)),
            In::Holds => self.send(Out::Holds(self.here.keys().copied().collect())),
            In::Frame(took, f) if !self.e.last => self.waiting.push_back((took, f)),
            In::Frame(took, f) => {
                self.taken.push(took);
                match f {
                    Frame::Rows(f) => self.rows(f),
                    Frame::Done { req } if self.here.contains_key(&req) => {
                        self.exit(req);
                        self.send(Out::Done(req));
                    }
                    _ => {}
                }
            }
            In::Stop => {} // run() returns
        }
        Ok(())
    }
}

/// Load layers [start, end) and work until In::Stop; runs counts up as it does
pub fn run(o: Opts, me: PeerId, start: i32, end: i32, rx: std_mpsc::Receiver<In>, out: mpsc::UnboundedSender<Out>, runs: &AtomicU64) -> anyhow::Result<()> {
    let e = Engine::open(&o, start, end)?;
    tracing::info!(first = e.first, head = e.last, drafts = e.n_draft, "layers [{start}, {end}) loaded");
    let mut w = Work { me, end, coder: wire::Coder::new(e.n_embd)?, e, out, free: (0..o.seqs).rev().collect(), here: HashMap::new(),
                       waiting: VecDeque::new(), taken: vec![], reqs: BTreeMap::new(), paces: HashMap::new(), steps: 0, o };
    w.send(Out::Loaded((start, end), w.e.last));
    let mut ran = Instant::now();
    // all that's in first, then a run; what comes meanwhile is in for the next
    loop {
        let idle = w.waiting.is_empty() && !w.reqs.values().any(|r| r.drafting || r.wait > 0);
        let mut first = None;
        while idle && first.is_none() {
            first = if ran.elapsed() < AWAKE { rx.try_recv().ok() } else { Some(rx.recv()?) };
        }
        for m in first.into_iter().chain(rx.try_iter()) {
            if matches!(m, In::Stop) {
                return Ok(());
            }
            w.handle(m)?;
        }
        if w.e.last { w.run_head()? } else { w.run_waiting()? }
        runs.fetch_add(1, Relaxed);
        w.taken.drain(..).for_each(|t| _ = t.send(()));
        ran = Instant::now();
    }
}
