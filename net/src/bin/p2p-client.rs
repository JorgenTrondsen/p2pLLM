//! p2p-client: sends --requests prompts to the bootstrap, which picks each a path; the client links to the path's head
//! directly (dialed, or hole-punched over the bootstrap's relay) and takes the tokens from it, a stream a request. Where it
//! can't, or a node of the path is lost, it asks again, with the tokens it has: the answer goes on over another path. Prints
//! as JSON each request's time to first token and its decode ms per token (first token to last), apart, the longest wait
//! between two tokens and how often a request was asked again; then request 0's ids.
//!
//!   p2p-client --bootstrap ADDR --model ID [--prompt TEXT] [--max-new 64] [--requests 1] [--ip 0.0.0.0] [--port 0]
//!              [--wait 300] (s to wait for a path) [--timeout 120] (s for a token)
use std::{
    collections::HashMap,
    time::{Duration, Instant},
};

use futures::StreamExt;
use libp2p::{
    request_response::{Event, Message, OutboundRequestId},
    swarm::SwarmEvent,
    Multiaddr, PeerId,
};
use p2p::{
    proto::{self, Frame, Request, Response},
    swarm::{self as net, BehaviourEvent, Link},
    Args,
};
use tokio::sync::mpsc;

const PROMPT: &str = "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for \
her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How \
much in dollars does she make every day at the farmers' market?";
/// Times in a row a request is asked again without a token made in between
const AGAIN: usize = 5;

fn median(mut v: Vec<f64>) -> Option<f64> {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (!v.is_empty()).then(|| v[v.len() / 2])
}

/// A request: its id on the path it has now and the head there (None: none yet), whether its stream is open; when it was
/// first asked, is asked next, how often again and since the last token
#[derive(Default)]
struct Req {
    id: Option<u64>,
    head: Option<PeerId>,
    open: bool,
    asked: Option<Instant>,
    ask: Option<Instant>,
    again: usize,
    in_vain: usize,
    times: Vec<Instant>,
    ids: Vec<i32>,
    done: bool,
}

impl Req {
    /// its path is lost: it's asked again at once
    fn lost(&mut self) -> anyhow::Result<()> {
        (self.id, self.head, self.open, self.ask) = (None, None, false, Some(Instant::now()));
        (self.again, self.in_vain) = (self.again + 1, self.in_vain + 1);
        anyhow::ensure!(self.in_vain <= AGAIN, "a request was lost {AGAIN} times in a row");
        Ok(())
    }
}

/// What came for a request: a token and whether it's the last; None: the stream broke, or the request is off
type Got = (u64, Option<(Option<i32>, bool)>);

/// The tokens of request id from the head, over a stream for it
async fn take(mut control: libp2p_stream::Control, head: PeerId, id: u64, tx: mpsc::UnboundedSender<Got>) {
    if let Some(mut s) = net::open(&mut control, head, proto::GEN, id).await {
        while let Ok(Frame::Token { tok, end }) = proto::read_frame(&mut s).await {
            if tx.send((id, Some((tok, end)))).is_err() || end {
                return;
            }
        }
    }
    let _ = tx.send((id, None));
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    net::logging();
    let a = Args::parse()?;
    let bootstrap: Multiaddr = a.req("bootstrap")?.parse()?;
    let boot = net::peer_of(&bootstrap)?;
    let model = a.req("model")?;
    let (max_new, requests) = (a.get("max-new", 64i32), a.get("requests", 1i32));
    let prompt = a.get("prompt", PROMPT.to_string());
    let deadline = Instant::now() + Duration::from_secs(a.get("wait", 300));
    let token_timeout = Duration::from_secs(a.get("timeout", 120));

    let mut swarm = net::build(net::identity(None)?, false, net::HOUR)?;
    net::listen(&mut swarm, &a.get("ip", "0.0.0.0".to_string()), a.get("port", 0))?;
    swarm.dial(bootstrap.clone())?;
    let control = swarm.behaviour().stream.new_control();
    let (tok_tx, mut tok_rx) = mpsc::unbounded_channel::<Got>();

    let mut reqs: Vec<Req> = (0..requests).map(|_| Req { ask: Some(Instant::now()), ..Default::default() }).collect();
    let mut asked: HashMap<OutboundRequestId, usize> = HashMap::new();
    let (mut links, mut avoid) = (net::Links::default(), Vec::<PeerId>::new());
    let (mut last_token, mut dialed) = (Instant::now(), Instant::now());
    let mut tick = tokio::time::interval(Duration::from_millis(100));
    while reqs.iter().any(|r| !r.done) {
        let mut changed = vec![];
        tokio::select! {
            ev = swarm.select_next_some() => {
                changed.extend(links.on(&mut swarm, &ev));
                match ev {
                    // the bootstrap went while it was asked
                    SwarmEvent::Behaviour(BehaviourEvent::Ctrl(Event::OutboundFailure { request_id, .. })) => {
                        if let Some(q) = asked.remove(&request_id) {
                            reqs[q].ask = Some(Instant::now() + Duration::from_secs(1));
                        }
                    }
                    SwarmEvent::Behaviour(BehaviourEvent::Ctrl(Event::Message { message: Message::Response { request_id, response }, .. })) => {
                        let Some(q) = asked.remove(&request_id) else { continue };
                        match response {
                            Response::Accepted { req, head } => {
                                (reqs[q].id, reqs[q].head) = (Some(req), Some(head.peer));
                                changed.extend(links.make(&mut swarm, &head));
                            }
                            Response::Refused(why) => {
                                anyhow::ensure!(Instant::now() < deadline, "request {q} refused: {why}");
                                tracing::debug!(q, why, "refused, again in 1 s");
                                reqs[q].ask = Some(Instant::now() + Duration::from_secs(1));
                            }
                            other => anyhow::bail!("unexpected answer {other:?}"),
                        }
                    }
                    SwarmEvent::Behaviour(BehaviourEvent::Ctrl(Event::Message { peer, message: Message::Request { request, channel, .. }, .. })) => {
                        if let Request::Drop { reqs: off } = request {
                            for r in reqs.iter_mut().filter(|r| peer == boot && !r.done && r.id.is_some_and(|id| off.contains(&id))) {
                                r.lost()?;
                            }
                        }
                        net::answer(&mut swarm, channel, Response::Ok);
                    }
                    _ => {}
                }
            }
            Some((id, got)) = tok_rx.recv() => {
                let Some(r) = reqs.iter_mut().find(|r| r.id == Some(id)) else { continue }; // of a path that was lost
                let Some((tok, end)) = got else {
                    r.lost()?;
                    continue;
                };
                last_token = Instant::now();
                r.times.push(last_token);
                r.ids.push(tok.ok_or_else(|| anyhow::anyhow!("the head can't run the request: no room for its prompt"))?);
                (r.done, r.in_vain) = (end, 0);
            }
            _ = tick.tick() => {
                let waiting = reqs.iter().any(|r| r.head.is_some() && !r.done);
                anyhow::ensure!(!waiting || last_token.elapsed() < token_timeout, "no token for {} s", token_timeout.as_secs());
                changed.extend(links.late(&mut swarm));
                if reqs.iter().any(|r| r.ask.is_some()) && !swarm.is_connected(&boot) {
                    anyhow::ensure!(Instant::now() < deadline, "the bootstrap can't be reached");
                    if dialed.elapsed() > Duration::from_secs(2) {
                        dialed = Instant::now();
                        let _ = swarm.dial(bootstrap.clone());
                    }
                    continue;
                }
                for (q, r) in reqs.iter_mut().enumerate() {
                    if r.ask.is_some_and(|t| Instant::now() >= t) {
                        (r.ask, r.asked) = (None, r.asked.or(Some(Instant::now())));
                        last_token = Instant::now();
                        let req = Request::Generate { model: model.clone(), prompt: prompt.clone(), made: r.ids.clone(),
                                                      max_new: max_new - r.ids.len() as i32, avoid: avoid.clone() };
                        asked.insert(net::send(&mut swarm, &boot, req), q);
                    }
                }
            }
        }
        // a head linked to: its requests' streams open; one no direct link reaches: its requests are asked again, without it
        for l in changed {
            for r in reqs.iter_mut().filter(|r| !r.open && r.head.is_some()) {
                match l {
                    Link::Up(p) if r.head == Some(p) => {
                        r.open = true;
                        tokio::spawn(take(control.clone(), p, r.id.unwrap(), tok_tx.clone()));
                    }
                    Link::Failed(p) if r.head == Some(p) => {
                        anyhow::ensure!(Instant::now() < deadline, "no direct link to the head {p}");
                        tracing::warn!(%p, "no direct link to the head: asking for another");
                        avoid.push(p);
                        (r.id, r.head, r.ask) = (None, None, Some(Instant::now()));
                    }
                    _ => {}
                }
            }
        }
    }

    let ms = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1e3;
    let ttft = reqs.iter().map(|r| ms(r.asked.unwrap(), r.times[0])).collect();
    let decode = reqs.iter().filter(|r| r.times.len() > 1).map(|r| ms(r.times[0], r.times[r.times.len() - 1]) / (r.times.len() - 1) as f64).collect();
    let gap = reqs.iter().flat_map(|r| r.times.windows(2).map(|t| ms(t[0], t[1]))).fold(0.0, f64::max);
    println!(
        "{{\"requests\": {}, \"ttft_ms_median\": {:.1}, \"decode_ms_per_token_median\": {}, \"longest_gap_ms\": {gap:.0}, \"asked_again\": {}, \"tokens\": [{}]}}",
        requests,
        median(ttft).unwrap(),
        median(decode).map_or("null".into(), |d| format!("{d:.2}")),
        reqs.iter().map(|r| r.again).sum::<usize>(),
        reqs.iter().map(|r| r.ids.len().to_string()).collect::<Vec<_>>().join(", "),
    );
    println!("ids: {}", reqs[0].ids.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" "));
    Ok(())
}
