//! The libp2p swarm every peer runs: QUIC and TCP (Noise, yamux), identify, ping, a relay client with hole punching
//! (DCUtR) for peers behind NAT, a relay server on the bootstrap, control requests and raw streams; and the direct links
//! between peers, the only ones data goes over.
use std::{
    collections::HashMap,
    path::Path,
    time::{Duration, Instant},
};

use libp2p::{
    dcutr, identify, identity, noise, ping, relay,
    request_response::{self, OutboundRequestId, ProtocolSupport, ResponseChannel},
    swarm::{behaviour::toggle::Toggle, dial_opts::DialOpts, ConnectionId, NetworkBehaviour, SwarmEvent},
    tcp, yamux, Multiaddr, PeerId, StreamProtocol, Swarm, SwarmBuilder,
};

use crate::proto::{self, Frame, Member, Request, Response, CTRL};

/// How long a direct link may take to make, hole punching included (a round of DCUtR tries a direct connection three
/// times, each up to QUIC's 5 s handshake); and how often a peer is dialed again meanwhile
pub const LINK_WAIT: Duration = Duration::from_secs(20);
const REDIAL: Duration = Duration::from_secs(2);
/// How often peers are timed
const PING: Duration = Duration::from_secs(3);
pub const HOUR: Duration = Duration::from_secs(3600);

#[derive(NetworkBehaviour)]
pub struct Behaviour {
    pub identify: identify::Behaviour,
    pub ping: ping::Behaviour,
    pub relay: Toggle<relay::Behaviour>,
    pub relay_client: relay::client::Behaviour,
    pub dcutr: dcutr::Behaviour,
    pub ctrl: request_response::cbor::Behaviour<Request, Response>,
    pub stream: libp2p_stream::Behaviour,
}

/// A swarm with this identity; relay_server: relay others' connections (the bootstrap); idle: how long a connection that no
/// stream uses stays (a node's to those it only measured)
pub fn build(key: identity::Keypair, relay_server: bool, idle: Duration) -> anyhow::Result<Swarm<Behaviour>> {
    let swarm = SwarmBuilder::with_existing_identity(key)
        .with_tokio()
        .with_tcp(tcp::Config::default().nodelay(true), noise::Config::new, yamux::Config::default)?
        .with_quic()
        .with_dns()?
        .with_relay_client(noise::Config::new, yamux::Config::default)?
        .with_behaviour(|key, relay_client| {
            let id = key.public().to_peer_id();
            // the relay carries hole punching only: a circuit ends after 2 minutes or 128 KiB (libp2p's defaults)
            let relay_config = relay::Config { max_reservations: 4096, max_circuits: 1024, ..Default::default() };
            Behaviour {
                identify: identify::Behaviour::new(identify::Config::new("/p2pllm/0.1.0".into(), key.public())),
                ping: ping::Behaviour::new(ping::Config::new().with_interval(PING)),
                relay: Toggle::from(relay_server.then(|| relay::Behaviour::new(id, relay_config))),
                relay_client,
                dcutr: dcutr::Behaviour::new(id),
                ctrl: request_response::cbor::Behaviour::new(
                    [(CTRL, ProtocolSupport::Full)],
                    request_response::Config::default().with_request_timeout(Duration::from_secs(120)),
                ),
                stream: libp2p_stream::Behaviour::new(),
            }
        })?
        .with_swarm_config(|c| c.with_idle_connection_timeout(idle))
        .build();
    Ok(swarm)
}

/// The identity in path (protobuf encoding), made and saved if the file doesn't exist; None: a new one each run
pub fn identity(path: Option<&Path>) -> anyhow::Result<identity::Keypair> {
    let Some(path) = path else { return Ok(identity::Keypair::generate_ed25519()) };
    if path.exists() {
        return Ok(identity::Keypair::from_protobuf_encoding(&std::fs::read(path)?)?);
    }
    let key = identity::Keypair::generate_ed25519();
    std::fs::write(path, key.to_protobuf_encoding()?)?;
    Ok(key)
}

/// Listen on TCP and QUIC at ip, port 0 = any
pub fn listen(swarm: &mut Swarm<Behaviour>, ip: &str, port: u16) -> anyhow::Result<()> {
    swarm.listen_on(format!("/ip4/{ip}/udp/{port}/quic-v1").parse()?)?;
    swarm.listen_on(format!("/ip4/{ip}/tcp/{port}").parse()?)?;
    Ok(())
}

/// The peer id at the end of an address (/p2p/<id>)
pub fn peer_of(addr: &Multiaddr) -> anyhow::Result<PeerId> {
    match addr.iter().last() {
        Some(libp2p::multiaddr::Protocol::P2p(id)) => Ok(id),
        _ => anyhow::bail!("{addr} doesn't end in /p2p/<peer id>"),
    }
}

/// A request to p; its answer, or that there's none, comes as an event with this id
pub fn send(swarm: &mut Swarm<Behaviour>, p: &PeerId, r: Request) -> OutboundRequestId {
    swarm.behaviour_mut().ctrl.send_request(p, r)
}

/// The answer to a request; whoever asked may be gone
pub fn answer(swarm: &mut Swarm<Behaviour>, channel: ResponseChannel<Response>, r: Response) {
    let _ = swarm.behaviour_mut().ctrl.send_response(channel, r);
}

/// A change to a direct link
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Link {
    /// made: a direct connection and none through the relay left, so streams go direct
    Up(PeerId),
    /// the peer's last direct connection closed
    Down(PeerId),
    /// no direct link in LINK_WAIT
    Failed(PeerId),
}

/// The connections to other peers, and the direct links being made: until when, the peer's addresses (its relay address
/// among them), when last dialed. A connection through the relay is only for hole punching (DCUtR), and closes once a
/// direct one is up
#[derive(Default)]
pub struct Links {
    /// ms one way to the peers with a direct link, the least lately; infinite: none could be made
    pub ms: HashMap<PeerId, f32>,
    conns: HashMap<ConnectionId, (PeerId, bool)>,
    making: HashMap<PeerId, (Instant, Vec<Multiaddr>, Instant)>,
}

impl Links {
    fn direct(&self, p: &PeerId) -> bool {
        self.conns.values().any(|c| *c == (*p, false))
    }

    fn of(&self, p: PeerId, relayed: bool) -> Vec<ConnectionId> {
        self.conns.iter().filter(|(_, c)| **c == (p, relayed)).map(|(&c, _)| c).collect()
    }

    fn close_relayed(&self, swarm: &mut Swarm<Behaviour>, p: PeerId) -> bool {
        let relayed = self.of(p, true);
        relayed.iter().for_each(|&c| _ = swarm.close_connection(c));
        !relayed.is_empty()
    }

    /// make a direct link to m: Up at once if there is one, else Up or Failed follows
    pub fn make(&mut self, swarm: &mut Swarm<Behaviour>, m: &Member) -> Option<Link> {
        if self.direct(&m.peer) && self.of(m.peer, true).is_empty() {
            return Some(Link::Up(m.peer));
        }
        let now = Instant::now();
        self.making.insert(m.peer, (now + LINK_WAIT, m.addrs.clone(), now - REDIAL));
        self.dial(swarm, m.peer);
        None
    }

    /// dial a peer being linked to, unless connected or dialed in the last REDIAL
    fn dial(&mut self, swarm: &mut Swarm<Behaviour>, p: PeerId) {
        let connected = self.conns.values().any(|c| c.0 == p);
        let Some(m) = self.making.get_mut(&p).filter(|m| !connected && m.2.elapsed() >= REDIAL) else { return };
        m.2 = Instant::now();
        let _ = swarm.dial(DialOpts::peer_id(p).addresses(m.1.clone()).build());
    }

    /// what a swarm event means for the links
    pub fn on(&mut self, swarm: &mut Swarm<Behaviour>, ev: &SwarmEvent<BehaviourEvent>) -> Option<Link> {
        let p = match ev {
            SwarmEvent::ConnectionEstablished { peer_id, connection_id, endpoint, .. } => {
                self.conns.insert(*connection_id, (*peer_id, endpoint.is_relayed()));
                *peer_id
            }
            SwarmEvent::ConnectionClosed { peer_id, connection_id, endpoint, .. } => {
                self.conns.remove(connection_id);
                if !endpoint.is_relayed() && !self.direct(peer_id) {
                    self.ms.remove(peer_id);
                    return Some(Link::Down(*peer_id));
                }
                *peer_id
            }
            SwarmEvent::Behaviour(BehaviourEvent::Ping(ping::Event { peer, connection, result: Ok(rtt) })) => {
                if self.conns.get(connection) == Some(&(*peer, false)) {
                    let (now, least) = (rtt.as_secs_f32() * 500.0, self.ms.get(peer).copied().unwrap_or(f32::INFINITY));
                    self.ms.insert(*peer, now.min(least * 1.02));
                }
                return None;
            }
            // the side making the link dials again (late)
            SwarmEvent::Behaviour(BehaviourEvent::Dcutr(dcutr::Event { remote_peer_id, result: Err(e) })) => {
                tracing::debug!(peer = %remote_peer_id, %e, "hole punching failed");
                self.close_relayed(swarm, *remote_peer_id);
                return None;
            }
            _ => return None,
        };
        if !self.direct(&p) || self.close_relayed(swarm, p) {
            return None;
        }
        self.making.remove(&p).map(|_| Link::Up(p))
    }

    /// every few seconds: the links not made in LINK_WAIT fail (or are up, if a direct connection just came); peers still
    /// being linked to that no connection is left to are dialed again (hole punching can fail at once, before a new peer
    /// knows its own address)
    pub fn late(&mut self, swarm: &mut Swarm<Behaviour>) -> Vec<Link> {
        let now = Instant::now();
        let (late, on): (Vec<PeerId>, Vec<PeerId>) = self.making.keys().partition(|p| now > self.making[p].0);
        on.into_iter().for_each(|p| self.dial(swarm, p));
        let fail = |p: PeerId| {
            self.making.remove(&p);
            self.close_relayed(swarm, p);
            if self.direct(&p) {
                return Link::Up(p);
            }
            self.ms.insert(p, f32::INFINITY);
            Link::Failed(p)
        };
        late.into_iter().map(fail).collect()
    }
}

/// A stream to p (over a direct link) for protocol, its first frame Open(n); None after a few tries (one may land on a
/// relayed connection as it closes)
pub async fn open(control: &mut libp2p_stream::Control, p: PeerId, protocol: StreamProtocol, n: u64) -> Option<libp2p::Stream> {
    for attempt in 1..=3 {
        if let Ok(Ok(mut s)) = tokio::time::timeout(Duration::from_secs(10), control.open_stream(p, protocol.clone())).await {
            if proto::write_frame(&mut s, &Frame::Open(n)).await.is_ok() {
                return Some(s);
            }
        }
        tokio::time::sleep(Duration::from_millis(250 * attempt)).await;
    }
    tracing::warn!(%p, %protocol, "no stream");
    None
}

pub fn logging() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .with_writer(std::io::stderr)
        .try_init();
}
