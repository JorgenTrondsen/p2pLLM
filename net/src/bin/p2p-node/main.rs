//! p2p-node: holds a range of layers (see the README for how it works). It joins a bootstrap, measures how far some other
//! nodes are, gets its layers, and links directly to nodes holding those before and after. Requests come with the path they
//! take: it runs their rows and sends them on to the next node of each one's path (work.rs). A node with the last layers is
//! the head of the paths that end in it: it takes the requests and streams their tokens to the clients. Ctrl-C: it leaves
//! once its requests are done (twice: at once).
//!
//!   p2p-node --bootstrap /ip4/../p2p/<id> --model PATH [--model-id ID] [--gpu 0] [--seqs 8] [--ctx 4096]
//!            [--ip 0.0.0.0] [--port 0] [--key FILE] [OPTIONS]
//!   --wire steps           hidden states in even steps, a byte a value; f32: exact
//!   --draft 16             draft trees this deep with the model's MTP layers (0: none; every node the same)
//!   --tree 64              rows of a pass, at most 64 (fewer the more requests there are)
//!   --layers 16,32         hold these layers, not those the bootstrap finds most useful
//!   --relay-only 1         give no address but the bootstrap relay's, as behind NAT (to test hole punching on one machine)
mod engine;
mod work;

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{atomic::{AtomicU64, Ordering::Relaxed}, mpsc as std_mpsc, Arc, Mutex},
    time::Duration,
};

use futures::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, StreamExt};
use libp2p::{
    core::transport::ListenerId,
    multiaddr::Protocol,
    request_response::{Event, Message},
    swarm::SwarmEvent,
    Multiaddr, PeerId, Stream, Swarm,
};
use p2p::{
    proto::{self, Frame, Member, Request, Response},
    swarm::{self as net, BehaviourEvent, Link, LINK_WAIT},
    Args,
};
use tokio::{
    sync::{mpsc, oneshot, watch},
    time::{timeout, Instant},
};
use work::{In, Opts, Out, Took};

/// How long the next node may leave frames waiting without computing any
const TAKE_WAIT: Duration = Duration::from_secs(2);
/// Between two beats, unless something changes
const BEAT: u32 = 5;
/// How long a connection stays that only served to measure
const IDLE: Duration = Duration::from_secs(60);

fn options(a: &Args) -> anyhow::Result<Opts> {
    let exact = match a.get("wire", "steps".to_string()).as_str() {
        "steps" => false,
        "f32" => true,
        w => anyhow::bail!("--wire {w}: steps or f32"),
    };
    Ok(Opts { model: a.req("model")?, gpu: a.get("gpu", 0), seqs: a.get("seqs", 8), ctx: a.get("ctx", 4096), exact,
              draft: a.get("draft", 16), tree: a.get("tree", 64) })
}

/// The compute thread of the layers held now, for frames coming in
type Compute = watch::Receiver<Option<std_mpsc::Sender<In>>>;
/// Requests on a head whose client's stream hasn't come yet
type Waiting = Arc<Mutex<HashMap<(PeerId, u64), oneshot::Sender<Stream>>>>;

/// Writes frames to the next node of their paths, in order, over one stream, and reads back how many it has computed. A
/// stream that breaks or a node that computes none for TAKE_WAIT: Out::Stuck, and the frames are lost
async fn to_next(mut control: libp2p_stream::Control, p: PeerId, mut rx: mpsc::UnboundedReceiver<Frame>, out: mpsc::UnboundedSender<Out>) {
    if let Some(s) = net::open(&mut control, p, proto::PATH, 0).await {
        let (mut r, mut w) = s.split();
        let (took_tx, mut took) = watch::channel(0u64);
        tokio::spawn(async move {
            while let Ok(Frame::Took(n)) = proto::read_frame(&mut r).await {
                took_tx.send_modify(|t| *t += n);
            }
        });
        // since when the frames waiting there have seen none computed
        let (mut sent, mut since) = (0u64, Instant::now());
        loop {
            let waiting = sent > *took.borrow();
            tokio::select! {
                biased; // the news first: on a full link there's always a frame to write
                r = took.changed() => {
                    if r.is_err() {
                        break;
                    }
                    since = Instant::now();
                }
                _ = tokio::time::sleep_until(since + TAKE_WAIT), if waiting => break,
                f = rx.recv() => {
                    let Some(f) = f else { return };
                    if !waiting {
                        since = Instant::now();
                    }
                    sent += 1;
                    if !matches!(timeout(TAKE_WAIT, proto::write_frame(&mut w, &f)).await, Ok(Ok(_))) {
                        break;
                    }
                }
            }
        }
    }
    let _ = out.send(Out::Stuck(p));
}

/// Takes the streams of nodes before this one on some paths
async fn from_prev(mut streams: libp2p_stream::IncomingStreams, me: PeerId, compute: Compute, runs: Arc<AtomicU64>) {
    while let Some((peer, s)) = streams.next().await {
        let (r, w) = s.split();
        let (took, tooks) = mpsc::unbounded_channel();
        tokio::spawn(tell_took(w, tooks, runs.clone()));
        tokio::spawn(take_frames(r, peer, me, compute.clone(), took));
    }
}

/// Hands the frames a node sends to the compute thread, which tells once each is computed
async fn take_frames(mut r: impl AsyncRead + Unpin, peer: PeerId, me: PeerId, compute: Compute, took: Took) {
    while let Ok(f) = proto::read_frame(&mut r).await {
        let ok = match &f {
            Frame::Open(_) => continue,
            Frame::Path { path, .. } => path.windows(2).any(|p| p == [peer, me]) || path.first() == Some(&me) && path.last() == Some(&peer),
            f => matches!(f, Frame::Rows(_) | Frame::Done { .. }),
        };
        let to = compute.borrow().clone();
        if !ok || !to.is_some_and(|to| to.send(In::Frame(took.clone(), f)).is_ok()) {
            return tracing::warn!(%peer, "frames refused: not from the node before this one, or no layers here");
        }
    }
}

/// Tells a node before this one, a few times a second, how many of its frames are computed; and where there were none but
/// the compute thread ran others' (runs: counted), that: 0
async fn tell_took(mut w: impl AsyncWrite + Unpin, mut tooks: mpsc::UnboundedReceiver<()>, runs: Arc<AtomicU64>) {
    let mut had = 0;
    loop {
        let mut n = tokio::select! {
            t = tooks.recv() => if t.is_some() { 1 } else { return },
            _ = tokio::time::sleep(TAKE_WAIT / 4) => 0,
        };
        tokio::time::sleep(TAKE_WAIT / 20).await;
        while tooks.try_recv().is_ok() {
            n += 1;
        }
        let ran = runs.load(Relaxed);
        let idle = std::mem::replace(&mut had, ran) == ran;
        if (n > 0 || !idle) && proto::write_frame(&mut w, &Frame::Took(n)).await.is_err() {
            return;
        }
    }
}

/// Hands each client's stream, opened for a request, to the request's writer
async fn client_streams(mut streams: libp2p_stream::IncomingStreams, waiting: Waiting) {
    while let Some((peer, mut s)) = streams.next().await {
        let waiting = waiting.clone();
        tokio::spawn(async move {
            if let Ok(Ok(Frame::Open(req))) = timeout(LINK_WAIT, proto::read_frame(&mut s)).await {
                if let Some(tx) = waiting.lock().unwrap().remove(&(peer, req)) {
                    let _ = tx.send(s);
                }
            }
        });
    }
}

/// Writes a request's tokens to the stream its client opened for it. No stream in LINK_WAIT, or a broken one: the client
/// is gone, and the request goes (Out::Gone). The request off: the stream ends without a last token, and the client asks again
async fn client_writer(req: u64, stream: oneshot::Receiver<Stream>, mut rx: mpsc::UnboundedReceiver<Frame>, out: mpsc::UnboundedSender<Out>) {
    if let Ok(Ok(mut s)) = timeout(LINK_WAIT, stream).await {
        while let Some(f) = rx.recv().await {
            let end = matches!(f, Frame::Token { end: true, .. });
            if proto::write_frame(&mut s, &f).await.is_err() {
                break;
            }
            if end {
                let _ = s.close().await;
                return;
            }
        }
    }
    let _ = out.send(Out::Gone(req));
}

fn via_relay(addr: &Multiaddr) -> bool {
    addr.iter().any(|p| matches!(p, Protocol::P2pCircuit))
}

struct Node {
    o: Opts,
    model_id: String,
    relay_only: bool,
    wants: Option<(i32, i32)>,
    boot: PeerId,
    bootstrap: Multiaddr,
    swarm: Swarm<net::Behaviour>,
    links: net::Links,
    /// listening through the bootstrap's relay (for hole punching): its address is among those that go with Join
    relay: Option<ListenerId>,
    addrs: Vec<Multiaddr>,
    /// what the bootstrap said last: its turn, the layers, the nodes to stay linked to
    turn: u64,
    range: Option<(i32, i32)>,
    link: Vec<Member>,
    /// the layers loaded, whether with the output; the thread that computes, what it's sent and sends, its runs counted
    loaded: Option<(i32, i32)>,
    head: bool,
    worker: Option<std::thread::JoinHandle<()>>,
    compute: watch::Sender<Option<std_mpsc::Sender<In>>>,
    out: mpsc::UnboundedSender<Out>,
    runs: Arc<AtomicU64>,
    /// the stream to each next node, and on a head the writer of each request and the stream it waits for
    nexts: HashMap<PeerId, mpsc::UnboundedSender<Frame>>,
    clients: HashMap<u64, mpsc::UnboundedSender<Frame>>,
    waiting: Waiting,
    /// what the last beat said of the layers and links
    said: Option<(Option<(i32, i32)>, HashMap<PeerId, bool>)>,
    ticks: u32,
    leaving: bool,
    gone: bool,
}

impl Node {
    fn tell(&mut self, r: Request) {
        net::send(&mut self.swarm, &self.boot, r);
    }

    fn to_work(&self, m: In) -> bool {
        self.compute.borrow().as_ref().is_some_and(|to| to.send(m).is_ok())
    }

    /// the stream to p, opened if there's none
    fn next(&mut self, p: PeerId) -> &mpsc::UnboundedSender<Frame> {
        self.nexts.entry(p).or_insert_with(|| {
            let (tx, rx) = mpsc::unbounded_channel();
            tokio::spawn(to_next(self.swarm.behaviour().stream.new_control(), p, rx, self.out.clone()));
            tx
        })
    }

    fn join(&mut self) {
        self.tell(Request::Join { model: self.model_id.clone(), addrs: self.addrs.clone(), seats: self.o.seqs as usize,
                                  layers: self.loaded.or(self.range).or(self.wants), fixed: self.wants.is_some() });
    }

    fn event(&mut self, ev: SwarmEvent<BehaviourEvent>) -> anyhow::Result<()> {
        let changed = self.links.on(&mut self.swarm, &ev);
        changed.into_iter().for_each(|l| self.linked(l));
        match ev {
            SwarmEvent::ConnectionEstablished { peer_id, .. } if peer_id == self.boot && self.relay.is_none() => {
                self.relay = Some(self.swarm.listen_on(self.bootstrap.clone().with(Protocol::P2pCircuit))?);
            }
            SwarmEvent::ConnectionClosed { peer_id, num_established: 0, .. } if peer_id == self.boot => {
                tracing::warn!("lost the bootstrap: joining again");
                if let Some(l) = self.relay.take() {
                    self.swarm.remove_listener(l);
                }
            }
            SwarmEvent::NewListenAddr { address, .. } if via_relay(&address) => {
                tracing::info!(%address, "reachable through the relay");
                self.addrs = self.swarm.listeners().filter(|a| !self.relay_only || via_relay(a)).cloned().collect();
                // QUIC first: fewer round trips to connect, no head-of-line blocking between streams
                self.addrs.sort_by_key(|a| !a.iter().any(|p| p == Protocol::QuicV1));
                self.join();
            }
            SwarmEvent::Behaviour(BehaviourEvent::Ctrl(Event::Message { peer, message, .. })) => match message {
                Message::Response { response: Response::Refused(why), .. } => anyhow::bail!("the bootstrap refused: {why}"),
                Message::Response { response: Response::Unknown, .. } => self.join(),
                Message::Response { .. } => {}
                Message::Request { request, channel, .. } => {
                    let response = if peer == self.boot { self.request(request) } else { Response::Refused("not from the bootstrap".into()) };
                    net::answer(&mut self.swarm, channel, response);
                }
            },
            _ => {}
        }
        Ok(())
    }

    /// what the bootstrap asks
    fn request(&mut self, request: Request) -> Response {
        match request {
            Request::Place { turn, .. } if turn <= self.turn => {} // an older one, come late
            Request::Place { turn, layers, link, probe } => {
                (self.turn, self.link) = (turn, link.clone());
                if layers != self.range {
                    self.load(layers);
                }
                for m in link.iter().chain(&probe) {
                    let up = self.links.make(&mut self.swarm, m);
                    up.into_iter().for_each(|l| self.linked(l));
                }
            }
            Request::Forward { req, path, client, prompt, made, max_new } if self.loaded.is_some() && self.head => {
                // the client opens a stream for the request's tokens, over a direct link it makes
                let ((tx, rx), (stream_tx, stream)) = (mpsc::unbounded_channel(), oneshot::channel());
                self.waiting.lock().unwrap().insert((client, req), stream_tx);
                tokio::spawn(client_writer(req, stream, rx, self.out.clone()));
                self.clients.insert(req, tx);
                self.to_work(In::Start { req, path, prompt, made, max_new });
            }
            Request::Drop { reqs } => {
                reqs.iter().for_each(|r| _ = self.clients.remove(r));
                self.to_work(In::Drop(reqs));
            }
            Request::Leave => {
                tracing::info!("no request left: gone");
                self.gone = true;
            }
            _ => return Response::Refused("not a head, or not for a node".into()),
        }
        Response::Ok
    }

    /// other layers (None: none): the compute thread of those before ends first. No request is on it
    fn load(&mut self, layers: Option<(i32, i32)>) {
        tracing::info!(?layers, "assigned");
        (self.range, self.loaded) = (layers, None);
        self.nexts.clear();
        self.to_work(In::Stop);
        let (tx, rx) = std_mpsc::channel();
        self.compute.send_replace(layers.map(|_| tx));
        if let Some((start, end)) = layers {
            let (o, me, out, runs) = (self.o.clone(), *self.swarm.local_peer_id(), self.out.clone(), self.runs.clone());
            let old = self.worker.take();
            self.worker = Some(std::thread::spawn(move || {
                let _ = old.map(|h| h.join());
                if let Err(e) = work::run(o, me, start, end, rx, out.clone(), &runs) {
                    let _ = out.send(Out::Fatal(e.to_string()));
                }
            }));
        }
    }

    /// a stream to each node it's to stay linked to: it keeps the connection, and the first rows needn't wait for one
    fn linked(&mut self, l: Link) {
        tracing::debug!(?l, "link");
        let (Link::Up(p) | Link::Down(p) | Link::Failed(p)) = l;
        match (l, self.link.iter().find(|m| m.peer == p)) {
            (Link::Up(_), Some(_)) => _ = self.next(p),
            (Link::Down(_), Some(m)) => _ = self.links.make(&mut self.swarm, m),
            _ => {}
        }
    }

    /// what the compute thread and the streams say
    fn out(&mut self, m: Out) -> anyhow::Result<()> {
        match m {
            Out::Next(p, f) => _ = self.next(p).send(f), // ended: Stuck is on its way
            Out::Client(req, f) => {
                let end = matches!(f, Frame::Token { end: true, .. });
                let _ = self.clients.get(&req).map(|tx| tx.send(f));
                if end {
                    self.clients.remove(&req);
                }
            }
            Out::Gone(req) => {
                self.waiting.lock().unwrap().retain(|k, _| k.1 != req);
                if self.clients.remove(&req).is_some() {
                    tracing::warn!(req, "the client is gone: its request too");
                    self.to_work(In::Gone(req));
                }
            }
            Out::Stuck(p) => {
                tracing::warn!(%p, "the next node doesn't take what it's sent: telling the bootstrap");
                self.nexts.remove(&p);
                self.tell(Request::Stuck { peer: p });
            }
            Out::Done(req) => self.tell(Request::Done { req }),
            Out::Cant(req) => self.tell(Request::Drop { reqs: vec![req] }),
            Out::Holds(reqs) => self.beat(reqs),
            Out::Loaded(range, last) if self.range == Some(range) => (self.loaded, self.head) = (Some(range), last),
            Out::Loaded(..) => {}
            Out::Fatal(e) => anyhow::bail!(e),
        }
        Ok(())
    }

    fn beat(&mut self, reqs: Vec<u64>) {
        self.tell(Request::Beat { layers: self.loaded, ms: self.links.ms.clone(), reqs });
    }

    /// every second. A beat every few, and soon after a change: layers loaded, a peer linked or not. The compute thread gives
    /// the requests it holds: one that hangs stops the beats
    fn second(&mut self) {
        self.ticks += 1;
        let late = self.links.late(&mut self.swarm);
        late.into_iter().for_each(|l| self.linked(l));
        if !self.swarm.is_connected(&self.boot) {
            let _ = self.swarm.dial(self.bootstrap.clone());
        }
        let now = Some((self.loaded, self.links.ms.iter().map(|(p, ms)| (*p, ms.is_finite())).collect()));
        if self.turn > 0 && (self.ticks % BEAT == 0 || self.said != now) {
            self.said = now;
            if self.loaded.is_none() || !self.to_work(In::Holds) {
                self.beat(vec![]);
            }
        }
    }

    /// Ctrl-C; again, or without the bootstrap: at once
    fn leave(&mut self) {
        if std::mem::replace(&mut self.leaving, true) || !self.swarm.is_connected(&self.boot) {
            return self.gone = true;
        }
        tracing::info!("leaving once the requests here are done (again: at once)");
        self.tell(Request::Leave);
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    net::logging();
    let a = Args::parse()?;
    let o = options(&a)?;
    let bootstrap: Multiaddr = a.req("bootstrap")?.parse()?;
    let stem = Path::new(&o.model).file_stem().unwrap_or_default().to_string_lossy().into_owned();
    let (model_id, relay_only) = (a.opt("model-id").unwrap_or(stem), a.get("relay-only", 0) == 1);
    let range = |l: String| l.split_once(',').and_then(|(s, e)| Some((s.parse().ok()?, e.parse().ok()?))).ok_or(anyhow::anyhow!("--layers {l}: start,end"));
    let wants = a.opt("layers").map(range).transpose()?;

    let key = net::identity(a.opt("key").map(PathBuf::from).as_deref())?;
    let me = key.public().to_peer_id();
    let mut swarm = net::build(key, false, IDLE)?;
    net::listen(&mut swarm, &a.get("ip", "0.0.0.0".to_string()), a.get("port", 0))?;
    swarm.dial(bootstrap.clone())?;
    tracing::info!(model_id, relay_only, exact = o.exact, draft = o.draft, tree = o.tree, "node {me}");

    let mut control = swarm.behaviour().stream.new_control();
    let (compute, compute_rx) = watch::channel(None);
    let (out, mut out_rx) = mpsc::unbounded_channel();
    let (waiting, runs): (Waiting, Arc<AtomicU64>) = Default::default();
    tokio::spawn(from_prev(control.accept(proto::PATH)?, me, compute_rx, runs.clone()));
    tokio::spawn(client_streams(control.accept(proto::GEN)?, waiting.clone()));
    let mut n = Node {
        boot: net::peer_of(&bootstrap)?, o, model_id, relay_only, wants, bootstrap, swarm, compute, out, runs, waiting,
        links: net::Links::default(), relay: None, addrs: vec![], turn: 0, range: None, link: vec![], loaded: None, head: false,
        worker: None, nexts: HashMap::new(), clients: HashMap::new(), said: None, ticks: 0, leaving: false, gone: false,
    };
    let mut tick = tokio::time::interval(Duration::from_secs(1));
    while !n.gone {
        tokio::select! {
            ev = n.swarm.select_next_some() => n.event(ev)?,
            Some(m) = out_rx.recv() => n.out(m)?,
            _ = tick.tick() => n.second(),
            _ = tokio::signal::ctrl_c() => n.leave(),
        }
    }
    n.to_work(In::Stop);
    let _ = n.worker.map(|h| h.join()); // it frees its GPU memory before the program ends
    Ok(())
}
