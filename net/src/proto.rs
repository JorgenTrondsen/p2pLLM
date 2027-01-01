//! What peers say. Control (request-response, CBOR, `CTRL`): joining, places, requests. Data (raw streams, `PATH` and
//! `GEN`, over direct links only): frames, each its length and then its postcard encoding.
use std::collections::HashMap;

use futures::{AsyncReadExt, AsyncWriteExt};
use libp2p::{Multiaddr, PeerId, StreamProtocol};
use serde::{Deserialize, Serialize};

pub const CTRL: StreamProtocol = StreamProtocol::new("/p2pllm/ctrl/1");
pub const PATH: StreamProtocol = StreamProtocol::new("/p2pllm/path/1");
pub const GEN: StreamProtocol = StreamProtocol::new("/p2pllm/gen/1");

/// A peer id and where to reach it
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct Member {
    pub peer: PeerId,
    pub addrs: Vec<Multiaddr>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub enum Request {
    /// node -> bootstrap: takes `seats` requests of this model at once; where to reach it (its relay address among them);
    /// the layers it holds already; fixed: that it wants and keeps (--layers)
    Join { model: String, addrs: Vec<Multiaddr>, seats: usize, layers: Option<(i32, i32)>, fixed: bool },
    /// node -> bootstrap, every few seconds and on a change: the layers it has loaded; ms one way to the peers it has a
    /// direct link to (infinite: none could be made); the requests it holds
    Beat { layers: Option<(i32, i32)>, ms: HashMap<PeerId, f32>, reqs: Vec<u64> },
    /// node -> bootstrap: the node after it on some paths no longer takes what it's sent
    Stuck { peer: PeerId },
    /// node -> bootstrap: it wants to leave; and back, once no request is on it: it may
    Leave,
    /// bootstrap -> node: its layers [start, end) (None: for now it only measures), the nodes to stay linked to, and some
    /// just to measure. turn rises with every message: a node goes by the latest
    Place { turn: u64, layers: Option<(i32, i32)>, link: Vec<Member>, probe: Vec<Member> },
    /// client -> bootstrap: run this prompt, on from the tokens it has already; avoid: heads it can't link to
    Generate { model: String, prompt: String, made: Vec<i32>, max_new: i32, avoid: Vec<PeerId> },
    /// bootstrap -> the head of a path, its last node: a client's request
    Forward { req: u64, path: Vec<PeerId>, client: PeerId, prompt: String, made: Vec<i32>, max_new: i32 },
    /// head -> bootstrap: the request is done and gone from its path
    Done { req: u64 },
    /// bootstrap -> the nodes of a path and the client: these requests are off; node -> bootstrap: it can't run them
    Drop { reqs: Vec<u64> },
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub enum Response {
    Ok,
    /// to Generate: the request's id and the head that runs it, which the client links to and takes the tokens from
    Accepted { req: u64, head: Member },
    Refused(String),
    /// to Beat: from a node that hasn't joined, or no longer counts
    Unknown,
}

/// What goes over a data stream: PATH from a node to the next, GEN from a path's head to a client
#[derive(Serialize, Deserialize, Debug, Clone)]
pub enum Frame {
    /// first on every stream, which shows that it works: on GEN, from the client, the request it's for
    Open(u64),
    /// ahead of a request's rows: the nodes it goes through, its head last
    Path { req: u64, path: Vec<PeerId> },
    Rows(Rows),
    /// round the path from the head back to it: the request is done
    Done { req: u64 },
    /// back on a PATH stream: so many more of the frames that came are computed
    Took(u64),
    /// to a client: a token (None: the request can't be run); end: the last
    Token { tok: Option<i32>, end: bool },
}

/// Rows of a request to run, each at its position: of a tree pass, or a prompt's. n: the request's n-th frame, so that one
/// that got lost shows
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct Rows {
    pub req: u64,
    pub n: u32,
    pub pos: Vec<i32>,
    pub tree: Option<Tree>,
    /// token ids, as far as layers read them: on Qwen4 to the node with its n-gram table (else none)
    pub ids: Vec<i32>,
    /// hidden states as wire codes them, in steps or exact; from the head to the first node: the tokens' embeddings
    pub exact: bool,
    #[serde(with = "serde_bytes")]
    pub bytes: Vec<u8>,
}

/// Rows row0.. of a tree pass: each row's parent (-1: the pass's root has none); and, on a pass's first rows, those of
/// the pass before it that stay (a bit a row; 0: none, as after a prompt)
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct Tree {
    pub row0: i32,
    pub par: Vec<i32>,
    pub keep: u64,
}

pub async fn read_frame<R: futures::AsyncRead + Unpin>(r: &mut R) -> anyhow::Result<Frame> {
    let mut n = [0u8; 4];
    r.read_exact(&mut n).await?;
    let mut b = vec![0u8; u32::from_le_bytes(n) as usize];
    r.read_exact(&mut b).await?;
    Ok(postcard::from_bytes(&b)?)
}

pub async fn write_frame<W: futures::AsyncWrite + Unpin>(w: &mut W, f: &Frame) -> anyhow::Result<()> {
    let b = postcard::to_stdvec(f)?;
    w.write_all(&(b.len() as u32).to_le_bytes()).await?;
    w.write_all(&b).await?;
    Ok(w.flush().await?)
}
