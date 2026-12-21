//! Nodes far apart serving a model together, over libp2p. The bootstrap delegates: it gives each joining node the layers
//! that help most where it is and nodes to link to, and each prompt a path through nodes that cover the model. The path's
//! last node, its head, streams the tokens straight back. Hidden states go node to node, one link a hop.
pub mod layout;
pub mod proto;
pub mod swarm;
pub mod wire;

/// Command-line options as --key value pairs: get(key) or the default
pub struct Args(std::collections::HashMap<String, String>);

impl Args {
    pub fn parse() -> anyhow::Result<Self> {
        let v: Vec<String> = std::env::args().skip(1).collect();
        anyhow::ensure!(v.len() % 2 == 0, "options go as --key value pairs");
        let mut m = std::collections::HashMap::new();
        for p in v.chunks(2) {
            let k = p[0].strip_prefix("--").ok_or_else(|| anyhow::anyhow!("expected --key, got {}", p[0]))?;
            m.insert(k.to_string(), p[1].clone());
        }
        Ok(Args(m))
    }

    pub fn get<T: std::str::FromStr>(&self, key: &str, default: T) -> T {
        self.0.get(key).and_then(|v| v.parse().ok()).unwrap_or(default)
    }

    pub fn req(&self, key: &str) -> anyhow::Result<String> {
        self.0.get(key).cloned().ok_or_else(|| anyhow::anyhow!("--{key} is required"))
    }

    pub fn opt(&self, key: &str) -> Option<String> {
        self.0.get(key).cloned()
    }
}
