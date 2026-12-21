//! p2p-bootstrap: the delegator. A joining node first measures how far it is from the references, as every node does, and
//! from those that then look closest; then it gets the layers (a range of --cuts) that help most where it is, and nodes
//! holding those before and after to link to (layout.rs). The first nodes get theirs together once there's one for every
//! range; a node without requests gets others where these help more. A client's prompt takes the fastest path through nodes
//! with room: it goes to the path's head, the node with the output, which streams the tokens straight back. A node that no
//! longer takes rows, leaves or stops beating: the requests through it are off, and their clients ask again with the tokens
//! they have. A node that no other can link to is dropped. The bootstrap's relay carries hole punching only.
//!
//!   p2p-bootstrap --model ID --layers N --cuts 16,32,48 [--ip 0.0.0.0] [--port 4001] [--key bootstrap.key]
//!                 [--timeout 15] [--external /ip4/<public ip>/udp/4001/quic-v1,...]
use std::{
    collections::{HashMap, VecDeque},
    path::PathBuf,
    time::{Duration, Instant, SystemTime},
};

use futures::StreamExt;
use libp2p::{
    request_response::{Event, Message, OutboundFailure, OutboundRequestId, ResponseChannel},
    swarm::SwarmEvent,
    Multiaddr, PeerId, Swarm,
};
use p2p::{
    layout::{Layout, Node},
    proto::{Member, Request, Response},
    swarm::{self as net, BehaviourEvent, LINK_WAIT},
    Args,
};

/// How long nodes have to measure each other before they're placed with what there is
const SETTLE: Duration = Duration::from_secs(6);
/// How long a link isn't used again after the node at its end took no more rows; and how long such a node, or one whose
/// connection closed, has to be heard of again (more than between two beats)
const SHUN: Duration = Duration::from_secs(30);
const BACK: Duration = Duration::from_secs(7);
/// s between two looks for a node that would help more with other layers
const MOVE: usize = 5;
/// How long a prompt waits for a path before its client hears that there's none
const WAIT: Duration = Duration::from_secs(30);

/// A node's connection, and what it was told (its layers, links and load: layout.rs)
struct Peer {
    addrs: Vec<Multiaddr>,
    seen: Instant,
    /// since when it measures, or has its layers; how often it has measured; how often it had layers nobody linked it to
    since: Instant,
    probed: usize,
    tries: usize,
    /// the nodes to stay linked to, and to measure now; these and its range as it was told last
    link: Vec<PeerId>,
    probe: Vec<PeerId>,
    told: Option<(Option<usize>, Vec<PeerId>, Vec<PeerId>)>,
    shun: HashMap<PeerId, Instant>,
    /// requests it has from before this bootstrap started
    older: usize,
}

/// A prompt no path had room for yet, and the way to answer its client
struct Prompt {
    since: Instant,
    client: PeerId,
    prompt: String,
    made: Vec<i32>,
    max_new: i32,
    avoid: Vec<PeerId>,
    channel: ResponseChannel<Response>,
}

/// A request on its path
struct Req {
    client: PeerId,
    path: Vec<PeerId>,
}

struct State {
    swarm: Swarm<net::Behaviour>,
    model: String,
    ranges: Vec<(i32, i32)>,
    l: Layout<PeerId>,
    peers: HashMap<PeerId, Peer>,
    reqs: HashMap<u64, Req>,
    waiting: VecDeque<Prompt>,
    /// requests sent to their heads: the client waiting for the answer; drops sent to nodes: how many requests
    forwarded: HashMap<OutboundRequestId, (ResponseChannel<Response>, u64)>,
    dropping: HashMap<OutboundRequestId, isize>,
    /// nodes out of the network, and why
    dropped: HashMap<PeerId, String>,
    /// requests' ids and places' turns rise across restarts of the bootstrap too; the first id given
    next: u64,
    first: u64,
    timeout: Duration,
    ticks: usize,
}

impl State {
    fn next(&mut self) -> u64 {
        self.next += 1;
        self.next
    }

    fn member(&self, p: &PeerId) -> Option<Member> {
        Some(Member { peer: *p, addrs: self.peers.get(p)?.addrs.clone() })
    }

    fn control(&mut self, ev: Event<Request, Response>) {
        match ev {
            Event::Message { peer, message: Message::Request { request, channel, .. }, .. } => self.request(peer, request, channel),
            Event::Message { peer, message: Message::Response { request_id, response }, .. } => self.response(peer, request_id, Ok(response)),
            Event::OutboundFailure { peer, request_id, error, .. } => self.response(peer, request_id, Err(error)),
            _ => {}
        }
    }

    fn request(&mut self, p: PeerId, request: Request, channel: ResponseChannel<Response>) {
        let response = match request {
            Request::Join { model, .. } | Request::Generate { model, .. } if model != self.model => {
                Response::Refused(format!("this bootstrap serves {}, not {model}", self.model))
            }
            Request::Join { .. } | Request::Beat { .. } if self.dropped.contains_key(&p) => Response::Refused(self.dropped[&p].clone()),
            Request::Join { addrs, seats, layers, fixed, .. } => {
                self.join(p, addrs, seats, layers, fixed);
                Response::Ok
            }
            Request::Beat { layers, ms, reqs } => self.beat(p, layers, ms, reqs),
            Request::Stuck { peer } => {
                self.stuck(p, peer);
                Response::Ok
            }
            Request::Leave => {
                if let Some(n) = self.l.nodes.get_mut(&p) {
                    (n.leaving, n.up) = (true, false);
                }
                Response::Ok
            }
            Request::Done { req } => {
                if self.reqs.get(&req).is_some_and(|r| r.path.last() == Some(&p)) {
                    let path = self.reqs.remove(&req).unwrap().path;
                    self.busy(&path, -1);
                    self.serve();
                }
                Response::Ok
            }
            Request::Drop { mut reqs } => {
                reqs.retain(|r| self.reqs.get(r).is_some_and(|r| r.path.contains(&p)));
                self.off(reqs);
                Response::Ok
            }
            Request::Generate { prompt, made, max_new, avoid, .. } => {
                self.waiting.push_back(Prompt { since: Instant::now(), client: p, prompt, made, max_new, avoid, channel });
                return self.serve(); // the client hears back once there's a path, and the head answers
            }
            Request::Forward { .. } | Request::Place { .. } => Response::Refused("not for a bootstrap".into()),
        };
        net::answer(&mut self.swarm, channel, response);
    }

    /// p's answer to what it was sent, or why there's none
    fn response(&mut self, p: PeerId, id: OutboundRequestId, r: Result<Response, OutboundFailure>) {
        if let Some((channel, req)) = self.forwarded.remove(&id) {
            let answer = match (&r, self.member(&p)) {
                (Ok(Response::Ok), Some(head)) => Response::Accepted { req, head },
                _ => {
                    self.off(vec![req]);
                    Response::Refused(format!("the head didn't take it: {r:?}"))
                }
            };
            net::answer(&mut self.swarm, channel, answer);
        } else if let Some(n) = self.dropping.remove(&id) {
            self.busy(&[p], -n);
            self.serve();
        } else if let (Err(error), Some(peer)) = (r, self.peers.get_mut(&p)) {
            tracing::warn!(%p, %error, "not delivered: again");
            peer.told = None; // again with the next tick
        }
    }

    fn join(&mut self, p: PeerId, addrs: Vec<Multiaddr>, seats: usize, layers: Option<(i32, i32)>, fixed: bool) {
        let now = Instant::now();
        if let Some(peer) = self.peers.get_mut(&p) {
            (peer.addrs, peer.seen, peer.told) = (addrs, now, None);
            return self.news();
        }
        self.l.nodes.insert(p, Node::new(seats, fixed));
        let peer = Peer { addrs, seen: now, since: now, probed: 0, tries: 0, link: vec![], probe: vec![], told: None,
                          shun: HashMap::new(), older: 0 };
        self.peers.insert(p, peer);
        tracing::info!(%p, nodes = self.peers.len(), "joined");
        match self.ranges.iter().position(|r| Some(*r) == layers) {
            Some(k) => self.place(p, k),
            None => self.probe(p),
        }
        self.news();
    }

    /// p measures others: the references, then those that look closest; all of them while nobody holds layers
    fn probe(&mut self, p: PeerId) {
        let placed = self.l.nodes.values().any(|n| n.block.is_some());
        let new = if placed { self.l.probes(p) } else { self.peers.keys().copied().filter(|q| *q != p).collect() };
        let peer = self.peers.get_mut(&p).unwrap();
        (peer.since, peer.probed, peer.probe) = (Instant::now(), peer.probed + 1, new);
    }

    /// has p measured what it was to, or had the time?
    fn measured(&self, p: &PeerId) -> bool {
        let peer = &self.peers[p];
        peer.since.elapsed() > SETTLE || peer.probe.iter().all(|q| !self.peers.contains_key(q) || self.l.far(*p, *q).is_some())
    }

    fn place(&mut self, p: PeerId, k: usize) {
        tracing::info!(%p, range = ?self.ranges[k], "assigned");
        self.l.nodes.get_mut(&p).unwrap().up = false;
        let link = self.l.place(p, k);
        let peer = self.peers.get_mut(&p).unwrap();
        (peer.link, peer.probe, peer.since) = (link, vec![], Instant::now());
        self.l.refer(p);
    }

    /// what nodes must be told: their layers and the nodes to link to, where these changed
    fn news(&mut self) {
        for p in self.peers.keys().copied().collect::<Vec<_>>() {
            let peer = &self.peers[&p];
            let now = (self.l.nodes[&p].block, peer.link.clone(), peer.probe.clone());
            if peer.told.as_ref() != Some(&now) {
                let members = |v: &[PeerId]| v.iter().filter_map(|q| self.member(q)).collect();
                let (layers, link, probe) = (now.0.map(|k| self.ranges[k]), members(&now.1), members(&now.2));
                let turn = self.next();
                net::send(&mut self.swarm, &p, Request::Place { turn, layers, link, probe });
                self.peers.get_mut(&p).unwrap().told = Some(now);
            }
        }
    }

    /// what a node says of itself
    fn beat(&mut self, p: PeerId, layers: Option<(i32, i32)>, mut ms: HashMap<PeerId, f32>, mut reqs: Vec<u64>) -> Response {
        ms.retain(|q, _| self.peers.contains_key(q));
        self.l.heard(p, ms);
        let (Some(peer), Some(n)) = (self.peers.get_mut(&p), self.l.nodes.get_mut(&p)) else { return Response::Unknown };
        peer.seen = Instant::now();
        peer.shun.retain(|_, t| t.elapsed() < SHUN);
        n.up = !n.leaving && n.block.is_some_and(|k| layers == Some(self.ranges[k]));
        let older = reqs.iter().filter(|&&r| r < self.first).count();
        n.busy = n.busy + older - std::mem::replace(&mut peer.older, older);
        // paths take only links that stay
        let (me, others) = (&self.peers[&p], &self.peers);
        n.ms.retain(|q, _| !me.shun.contains_key(q) && (me.link.contains(q) || others[q].link.contains(&p)));
        // requests it holds that are off
        reqs.retain(|r| *r >= self.first && !self.reqs.contains_key(r));
        if !reqs.is_empty() {
            net::send(&mut self.swarm, &p, Request::Drop { reqs });
        }
        Response::Ok
    }

    /// next takes no more rows from p
    fn stuck(&mut self, p: PeerId, next: PeerId) {
        let (Some(peer), Some(n)) = (self.peers.get_mut(&p), self.l.nodes.get_mut(&p)) else { return };
        tracing::warn!(%p, %next, "takes no more rows");
        peer.shun.insert(next, Instant::now());
        n.ms.remove(&next);
        self.doubt(&next, BACK); // its compute thread answers for its beats
        self.off(self.through(|path| (0..path.len()).any(|i| path[i] == p && path[(i + 1) % path.len()] == next)));
    }

    /// p takes no request until it's heard of again, and is gone if that takes longer than wait
    fn doubt(&mut self, p: &PeerId, wait: Duration) {
        if let (Some(n), Some(peer)) = (self.l.nodes.get_mut(p), self.peers.get_mut(p)) {
            n.up = false;
            peer.seen = Instant::now().checked_sub(self.timeout.saturating_sub(wait)).map_or(peer.seen, |s| s.min(peer.seen));
        }
    }

    fn gone(&mut self, p: PeerId, why: &str) {
        self.peers.remove(&p);
        self.l.remove(p);
        tracing::warn!(%p, why, nodes = self.peers.len(), "gone");
        self.off(self.through(|path| path.contains(&p)));
    }

    /// no other node can link to p: it's out of the network, and told so with its next beat
    fn expel(&mut self, p: PeerId, why: &str) {
        let why = format!("dropped from the network: {why}");
        self.gone(p, &why);
        self.dropped.insert(p, why);
    }

    fn through(&self, f: impl Fn(&[PeerId]) -> bool) -> Vec<u64> {
        self.reqs.iter().filter(|(_, r)| f(&r.path)).map(|(&id, _)| id).collect()
    }

    /// these requests are off: each node of their paths frees them, and the clients ask again
    fn off(&mut self, reqs: Vec<u64>) {
        let mut drops: HashMap<PeerId, Vec<u64>> = HashMap::new();
        for req in reqs {
            let Some(r) = self.reqs.remove(&req) else { continue };
            tracing::warn!(req, "off: a node of its path is lost");
            net::send(&mut self.swarm, &r.client, Request::Drop { reqs: vec![req] });
            r.path.into_iter().for_each(|p| drops.entry(p).or_default().push(req));
        }
        for (p, reqs) in drops {
            let n = reqs.len() as isize;
            self.dropping.insert(net::send(&mut self.swarm, &p, Request::Drop { reqs }), n);
        }
    }

    /// a path's nodes have n more requests on them
    fn busy(&mut self, path: &[PeerId], n: isize) {
        for p in path {
            if let Some(node) = self.l.nodes.get_mut(p) {
                node.busy = node.busy.saturating_add_signed(n);
            }
        }
    }

    /// each prompt that waits gets the fastest path with room, in turn, as long as there is one
    fn serve(&mut self) {
        let mut full = false;
        for p in std::mem::take(&mut self.waiting) {
            let path = if full { None } else { self.l.route(&p.avoid) };
            let Some(path) = path else {
                full |= p.avoid.is_empty();
                if p.since.elapsed() > WAIT {
                    net::answer(&mut self.swarm, p.channel, Response::Refused("no path through nodes with room".into()));
                } else if self.swarm.is_connected(&p.client) {
                    self.waiting.push_back(p);
                }
                continue;
            };
            let (req, head) = (self.next(), path[path.len() - 1]);
            tracing::debug!(req, path = ?path.iter().map(|p| p.to_string()[46..].to_string()).collect::<Vec<_>>(), "path");
            let fwd = Request::Forward { req, path: path.clone(), client: p.client, prompt: p.prompt, made: p.made, max_new: p.max_new };
            self.forwarded.insert(net::send(&mut self.swarm, &head, fwd), (p.channel, req));
            self.busy(&path, 1);
            self.reqs.insert(req, Req { client: p.client, path });
        }
    }

    /// every second
    fn second(&mut self) {
        self.ticks += 1;
        let late: Vec<PeerId> = self.peers.iter().filter(|(_, p)| p.seen.elapsed() > self.timeout).map(|(p, _)| *p).collect();
        for p in late {
            self.gone(p, "no heartbeat");
            let _ = self.swarm.disconnect_peer_id(p);
        }
        let new: Vec<PeerId> = self.l.nodes.iter().filter(|(_, n)| n.block.is_none() && !n.leaving).map(|(p, _)| *p).collect();
        if self.l.nodes.values().any(|n| n.block.is_some()) {
            self.newcomers(new);
            self.improve();
            self.unlinked();
        } else if let Some(path) = if new.iter().all(|p| self.measured(p)) { self.l.first() } else { None } {
            path.iter().enumerate().for_each(|(k, p)| self.l.nodes.get_mut(p).unwrap().block = Some(k));
            path.iter().enumerate().for_each(|(k, p)| self.place(*p, k));
        }
        for (p, _) in self.l.nodes.iter().filter(|(_, n)| n.leaving && n.busy == 0) {
            net::send(&mut self.swarm, p, Request::Leave);
        }
        self.news();
        self.serve();
    }

    /// nodes without layers that have measured what they were to: more to measure, then layers
    fn newcomers(&mut self, new: Vec<PeerId>) {
        for p in new.into_iter().filter(|p| self.measured(p)).collect::<Vec<_>>() {
            let linked = self.l.nodes[&p].far.values().any(|ms| ms.is_finite());
            if self.peers.len() > 1 && !linked {
                if self.peers[&p].since.elapsed() > LINK_WAIT + SETTLE {
                    self.expel(p, "no direct link to any other node");
                }
            } else if self.peers[&p].probed < 2 {
                self.probe(p);
            } else {
                self.place(p, self.l.join(p));
            }
        }
    }

    /// ranges nobody holds get a node, and one without requests may help more elsewhere. And the references change: a few
    /// nodes at a time measure the new ones
    fn improve(&mut self) {
        if let Some((p, k)) = self.l.uncovered() {
            self.place(p, k);
        }
        if let Some((p, k)) = if self.ticks % MOVE == 0 { self.l.better() } else { None } {
            self.place(p, k);
        }
        self.l.refill();
        for p in self.l.lacking(16) {
            if self.measured(&p) {
                self.probe(p);
            }
        }
    }

    /// a node that can't reach those with the layers around its own gets others, and after a few it's dropped
    fn unlinked(&mut self) {
        for p in self.l.cut() {
            let peer = self.peers.get_mut(&p).unwrap();
            if peer.since.elapsed() < LINK_WAIT + SETTLE {
                continue;
            }
            peer.tries += 1;
            if peer.tries > 2 {
                let tries = peer.tries;
                self.expel(p, &format!("no direct link to the nodes around it, {tries} times"));
                continue;
            }
            tracing::warn!(%p, "no direct link to the nodes around it: other layers");
            (peer.link, peer.probed) = (vec![], 0);
            self.l.nodes.get_mut(&p).unwrap().block = None;
            self.probe(p);
        }
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    net::logging();
    let a = Args::parse()?;
    let n_layer: i32 = a.req("layers")?.parse()?;
    let mut starts = vec![0];
    for c in a.get("cuts", String::new()).split(',').filter(|c| !c.is_empty()) {
        starts.push(c.parse::<i32>()?);
    }
    let ranges: Vec<(i32, i32)> =
        starts.iter().enumerate().map(|(k, &s)| (s, starts.get(k + 1).copied().unwrap_or(n_layer))).collect();
    anyhow::ensure!(ranges.iter().all(|(s, e)| s < e && *e <= n_layer), "cuts must rise within 0..{n_layer}");

    let key = net::identity(a.opt("key").map(PathBuf::from).as_deref())?;
    let me = key.public().to_peer_id();
    let mut swarm = net::build(key, true, net::HOUR)?;
    net::listen(&mut swarm, &a.get("ip", "0.0.0.0".to_string()), a.get("port", 4001))?;
    // where nodes and clients reach the bootstrap from outside (a public address), comma separated
    let external: Vec<Multiaddr> =
        a.get("external", String::new()).split(',').filter(|x| !x.is_empty()).map(|x| x.parse()).collect::<Result<_, _>>()?;
    external.iter().for_each(|x| swarm.add_external_address(x.clone()));

    let now = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH)?.as_micros() as u64;
    let mut st = State {
        swarm,
        model: a.req("model")?,
        l: Layout::new(ranges.len(), now),
        ranges,
        peers: HashMap::new(),
        reqs: HashMap::new(),
        waiting: VecDeque::new(),
        forwarded: HashMap::new(),
        dropping: HashMap::new(),
        dropped: HashMap::new(),
        next: now,
        first: now,
        timeout: Duration::from_secs(a.get("timeout", 15)),
        ticks: 0,
    };
    tracing::info!(model = st.model, ranges = ?st.ranges, "bootstrap {me}");

    let mut tick = tokio::time::interval(Duration::from_secs(1));
    loop {
        tokio::select! {
            ev = st.swarm.select_next_some() => match ev {
                SwarmEvent::Behaviour(BehaviourEvent::Ctrl(ev)) => st.control(ev),
                SwarmEvent::Behaviour(BehaviourEvent::Relay(e)) => tracing::debug!(?e, "relay"),
                SwarmEvent::NewListenAddr { address, .. } => {
                    // the bootstrap is reachable where it listens (or at --external): the relay hands these out
                    if external.is_empty() {
                        st.swarm.add_external_address(address.clone());
                    }
                    println!("listening on {address}/p2p/{me}");
                }
                // a node may come back, its layers still loaded
                SwarmEvent::ConnectionClosed { peer_id, num_established: 0, .. } => {
                    let leaving = st.l.nodes.get(&peer_id).is_some_and(|n| n.leaving);
                    st.doubt(&peer_id, if leaving { Duration::ZERO } else { BACK });
                }
                _ => {}
            },
            _ = tick.tick() => st.second(),
        }
    }
}
