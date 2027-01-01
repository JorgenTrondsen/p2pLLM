//! Which layers each node holds and which nodes a prompt goes through, by measured latency: no networking here. The layers
//! go in blocks 0..n, a cycle (the head, holding the last, sends to the first); a path is a node a block, each with a
//! direct link to the next. Every node measures the same few references, and two nodes about as far from each of them are
//! near each other: so places (a city, a provider in it) show, and each comes to hold all blocks once it has the nodes.
use std::{collections::HashMap, hash::Hash};

/// ms a pass takes longer for every request its node already has (measured: 32 nodes, 64 requests)
const LOAD: f32 = 0.1;
/// the reference nodes, which every node measures, and the nodes a new one measures of those that then look closest
const REFS: usize = 12;
const PROBES: usize = 12;
/// the nodes to link to on either side: the closest, and some others for when those are full
const CLOSE: usize = 6;
const OTHERS: usize = 2;
/// ms a pass that a block is worth less to a node for another one that holds it, as near as its closest
const HELD: f32 = 15.0;
/// how many more nodes than hold the rarest block may hold one that a new node still takes
const SPREAD: usize = 2;
const NONE: usize = usize::MAX;

#[derive(Clone)]
pub struct Node<I> {
    pub block: Option<usize>,
    /// it asked for its block, and keeps it
    pub fixed: bool,
    /// it takes requests: its layers are loaded, and it's not leaving
    pub up: bool,
    pub leaving: bool,
    pub busy: usize,
    pub seats: usize,
    /// ms one way to the nodes it has a direct link to, to all it has measured, and (an estimate) to those it's to link to
    pub ms: HashMap<I, f32>,
    pub far: HashMap<I, f32>,
    pub plan: HashMap<I, f32>,
}

impl<I> Node<I> {
    pub fn new(seats: usize, fixed: bool) -> Self {
        Node { block: None, fixed, up: false, leaving: false, busy: 0, seats, ms: HashMap::new(), far: HashMap::new(), plan: HashMap::new() }
    }
}

pub struct Layout<I> {
    pub blocks: usize,
    pub nodes: HashMap<I, Node<I>>,
    pub refs: Vec<I>,
    pub seed: u64,
}

/// The nodes with a block, by index: those holding each, and each one's links to holders of the next
struct Graph<I> {
    ids: Vec<I>,
    at: Vec<Vec<usize>>,
    to: Vec<Vec<(usize, f32)>>,
}

fn least<T>(it: impl Iterator<Item = (f32, T)>) -> Option<(f32, T)> {
    it.min_by(|a, b| a.0.total_cmp(&b.0))
}

impl<I: Copy + Eq + Ord + Hash> Layout<I> {
    pub fn new(blocks: usize, seed: u64) -> Self {
        Layout { blocks, nodes: HashMap::new(), refs: vec![], seed: seed | 1 }
    }

    fn random(&mut self, n: usize) -> usize {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 7;
        self.seed ^= self.seed << 17;
        (self.seed >> 11) as usize % n.max(1)
    }

    /// n of v at random
    fn some(&mut self, mut v: Vec<I>, n: usize) -> Vec<I> {
        v.sort();
        (0..n.min(v.len())).map(|_| { let i = self.random(v.len()); v.swap_remove(i) }).collect()
    }

    /// ms between two nodes, whichever has measured it
    pub fn far(&self, a: I, b: I) -> Option<f32> {
        self.nodes.get(&a)?.far.get(&b).or(self.nodes.get(&b)?.far.get(&a)).copied()
    }

    /// ms from x to every node, measured or estimated from the nodes both have measured: near each other if about as far from
    /// each of them, farther by as much as they differ most; no nearer than x's closest. Infinite: no direct link can be
    /// made, or too little in common
    fn about(&self, x: I) -> HashMap<I, f32> {
        let mine: Vec<(I, f32)> = self.nodes[&x].far.iter().filter(|(_, d)| d.is_finite()).map(|(y, d)| (*y, *d)).collect();
        let least = mine.iter().map(|m| m.1).fold(f32::INFINITY, f32::min);
        let guess = |n: &Node<I>| {
            let both: Vec<f32> = mine.iter().filter_map(|(v, a)| n.far.get(v).filter(|b| b.is_finite()).map(|b| (a - b).abs())).collect();
            if both.len() < 3 { f32::INFINITY } else { least + both.into_iter().fold(0.0, f32::max) }
        };
        self.nodes.iter().filter(|(y, _)| **y != x).map(|(y, n)| (*y, self.far(x, *y).unwrap_or_else(|| guess(n)))).collect()
    }

    /// x goes, and all that was measured to it
    pub fn remove(&mut self, x: I) {
        self.nodes.remove(&x);
        self.refs.retain(|r| *r != x);
        self.nodes.values_mut().for_each(|n| _ = (n.ms.remove(&x), n.far.remove(&x), n.plan.remove(&x)));
    }

    /// what x has measured: the nodes it has a direct link to now
    pub fn heard(&mut self, x: I, ms: HashMap<I, f32>) {
        if let Some(n) = self.nodes.get_mut(&x) {
            n.far.extend(ms.iter().map(|(y, d)| (*y, *d)));
            n.ms = ms;
        }
    }

    /// x holds layers: the references stay nodes far apart, so it takes the place of one of the two closest of them if it's
    /// farther from all others
    pub fn refer(&mut self, x: I) {
        self.refs.retain(|r| *r != x);
        let alone = |x: I, but: I| {
            let others = self.refs.iter().filter(|r| **r != x && **r != but);
            others.map(|r| self.far(x, *r).unwrap_or(0.0)).fold(f32::INFINITY, f32::min)
        };
        if self.refs.len() < REFS {
            self.refs.push(x);
        } else if let Some((gap, i)) = least(self.refs.iter().enumerate().map(|(i, r)| (alone(*r, *r), i))) {
            if alone(x, self.refs[i]) > 1.2 * gap {
                self.refs[i] = x;
            }
        }
    }

    /// a reference has gone: another node takes its place
    pub fn refill(&mut self) {
        if self.refs.len() < REFS {
            let others = self.nodes.iter().filter(|(x, n)| n.up && !self.refs.contains(x)).map(|(x, _)| *x).collect();
            self.some(others, 1).into_iter().for_each(|x| self.refer(x));
        }
    }

    /// does x lack most references?
    fn lost(&self, x: I) -> bool {
        2 * self.refs.iter().filter(|r| **r != x && !self.nodes[&x].far.contains_key(r)).count() > self.refs.len()
    }

    /// nodes that came before today's references, a few: to measure them too
    pub fn lacking(&self, n: usize) -> Vec<I> {
        self.nodes.iter().filter(|(x, n)| n.up && self.lost(**x)).map(|(x, _)| *x).take(n).collect()
    }

    /// nodes for x to measure: the references, and once it has, those that look closest (if none do, some at random)
    pub fn probes(&mut self, x: I) -> Vec<I> {
        let new = |y: &I| *y != x && !self.nodes[&x].far.contains_key(y);
        if self.lost(x) {
            return self.refs.iter().copied().filter(new).collect();
        }
        let mut near: Vec<(I, f32)> = self.about(x).into_iter().filter(|(y, d)| new(y) && d.is_finite()).collect();
        near.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        near.truncate(PROBES);
        if near.is_empty() && self.nodes[&x].far.is_empty() {
            let others = self.nodes.keys().copied().filter(|y| *y != x).collect();
            return self.some(others, PROBES);
        }
        near.into_iter().map(|(y, _)| y).collect()
    }

    /// the blocks after and before k
    fn beside(&self, k: usize) -> Vec<usize> {
        let n = self.blocks;
        if n == 1 { vec![] } else { vec![(k + 1) % n, (k + n - 1) % n] }
    }

    /// nodes without requests that have no link to the block before or after theirs, though others hold it
    pub fn cut(&self) -> Vec<I> {
        let held = self.held(|n| n.up);
        let holds = |y: &I, q| self.nodes.get(y).is_some_and(|n| n.up && n.block == Some(q));
        let lacks = |n: &Node<I>, q: usize| held[q] > 0 && !n.ms.iter().any(|(y, ms)| ms.is_finite() && holds(y, q));
        let cut = |n: &Node<I>| n.up && n.busy == 0 && n.block.is_some_and(|k| self.beside(k).into_iter().any(|q| lacks(n, q)));
        self.nodes.iter().filter(|(_, n)| cut(n)).map(|(x, _)| *x).collect()
    }

    /// x gets block k; returned: the nodes for it to link to, of those holding the blocks before and after
    pub fn place(&mut self, x: I, k: usize) -> Vec<I> {
        self.nodes.get_mut(&x).unwrap().block = Some(k);
        let (about, mut out) = (self.about(x), vec![]);
        for q in self.beside(k) {
            let mut v: Vec<I> = self.nodes.iter().filter(|(y, n)| **y != x && n.block == Some(q)).map(|(y, _)| *y).collect();
            let far = |y: &I| about.get(y).copied().unwrap_or(f32::INFINITY);
            v.sort_by(|a, b| far(a).total_cmp(&far(b)).then(a.cmp(b)));
            let rest = v.split_off(CLOSE.min(v.len()));
            out.extend(v);
            out.extend(self.some(rest, OTHERS));
        }
        out.sort();
        out.dedup();
        for y in out.iter().filter(|y| about[y].is_finite()) {
            self.nodes.get_mut(&x).unwrap().plan.insert(*y, about[y]);
            self.nodes.get_mut(y).unwrap().plan.insert(x, about[y]);
        }
        out
    }

    /// the nodes that are ok and their links; planned: those to come too. load: ms more for each request a node has
    fn graph(&self, ok: impl Fn(&Node<I>) -> bool, planned: bool, load: f32) -> Graph<I> {
        let mut ids: Vec<I> = self.nodes.iter().filter(|(_, n)| n.block.is_some() && ok(n)).map(|(i, _)| *i).collect();
        ids.sort();
        let index: HashMap<I, usize> = ids.iter().enumerate().map(|(i, x)| (*x, i)).collect();
        let block = |i: usize| self.nodes[&ids[i]].block.unwrap();
        let mut at = vec![vec![]; self.blocks];
        (0..ids.len()).for_each(|i| at[block(i)].push(i));
        let links = |i: usize| {
            let next = (block(i) + 1) % self.blocks;
            let n = &self.nodes[&ids[i]];
            let plan = n.plan.iter().filter(|(y, _)| planned && !n.ms.contains_key(y));
            let to = n.ms.iter().chain(plan).filter_map(|(y, d)| index.get(y).map(|&j| (j, d + load * self.nodes[y].busy as f32)));
            to.filter(|&(j, _)| block(j) == next).collect()
        };
        let to = (0..ids.len()).map(links).collect();
        Graph { ids, at, to }
    }

    /// ms of the fastest cycle through a node if it held block k, by how far it is from others
    fn through(&self, g: &Graph<I>, about: &HashMap<I, f32>, k: usize) -> f32 {
        let n = self.blocks;
        let far = |i: usize| about.get(&g.ids[i]).copied().unwrap_or(f32::INFINITY);
        let mut ms = vec![f32::INFINITY; g.ids.len()];
        g.at[(k + 1) % n].iter().for_each(|&i| ms[i] = far(i));
        for s in 1..n - 1 {
            for &i in &g.at[(k + s) % n] {
                for &(j, d) in &g.to[i] {
                    ms[j] = ms[j].min(ms[i] + d);
                }
            }
        }
        g.at[(k + n - 1) % n].iter().map(|&i| ms[i] + far(i)).fold(f32::INFINITY, f32::min)
    }

    /// the first nodes, once there's one for every block and they have measured each other: in the order with the least ms
    pub fn first(&self) -> Option<Vec<I>> {
        const APART: f32 = 1e6; // no direct link
        let (n, mut ids): (usize, Vec<I>) = (self.blocks, self.nodes.keys().copied().collect());
        ids.sort();
        if ids.len() < n {
            return None;
        }
        // the same both ways, though each end measures: else exchanging links may never end
        let ms = |a: I, b: I| self.far(a, b).unwrap_or(APART);
        let d: Vec<Vec<f32>> = ids.iter().map(|&a| ids.iter().map(|&b| ms(a, b).max(ms(b, a))).collect()).collect();
        let cycle = |start: usize| {
            let mut p = vec![start];
            while p.len() < n {
                let next = least((0..ids.len()).filter(|i| !p.contains(i)).map(|i| (d[p[p.len() - 1]][i], i)));
                p.push(next.unwrap().1);
            }
            // two links that cross are exchanged for the two that don't, until none do
            let mut better = n > 3;
            while std::mem::take(&mut better) {
                for i in 0..n - 1 {
                    for j in i + 2..if i == 0 { n - 1 } else { n } {
                        let (a, b, c, e) = (p[i], p[i + 1], p[j], p[(j + 1) % n]);
                        if d[a][c] + d[b][e] + 1e-3 < d[a][b] + d[c][e] {
                            p[i + 1..=j].reverse();
                            better = true;
                        }
                    }
                }
            }
            ((0..if n > 1 { n } else { 0 }).map(|i| d[p[i]][p[(i + 1) % n]]).sum::<f32>(), p)
        };
        least((0..ids.len()).map(cycle)).filter(|(ms, _)| *ms < APART).map(|(_, p)| p.into_iter().map(|i| ids[i]).collect())
    }

    /// each block for x: ms of the fastest cycle through it there; and what it costs, more for each of the nodes nearest to it
    /// (as many as it takes to hold all, and those about as near) that has the block already. So a place mends and extends
    /// the part of a path it has, until it has all of it, and then holds each block about as often
    fn cost(&self, x: I) -> Vec<(f32, f32)> {
        let (g, about) = (self.graph(|n| !n.leaving, true, 0.0), self.about(x));
        let known = about.iter().filter(|(_, d)| d.is_finite());
        let mut near: Vec<(f32, usize)> = known.filter_map(|(y, d)| Some((d.max(0.1), self.nodes[y].block?))).collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        let edge = near.get(self.blocks.max(2) - 2).map_or(f32::INFINITY, |n| 1.25 * n.0);
        near.retain(|n| n.0 <= edge);
        let mut ms: Vec<(f32, f32)> = (0..self.blocks).map(|k| self.through(&g, &about, k)).map(|ms| (ms, ms)).collect();
        near.iter().for_each(|(d, k)| ms[*k].1 += HELD * near[0].0 / d);
        ms
    }

    /// how many nodes hold each block
    fn held(&self, ok: impl Fn(&Node<I>) -> bool) -> Vec<usize> {
        let mut held = vec![0; self.blocks];
        self.nodes.values().filter(|n| ok(n)).filter_map(|n| n.block).for_each(|k| held[k] += 1);
        held
    }

    /// the block a new node takes: one that nobody holds, else the one that costs least (if it has measured nobody, the one
    /// held least), but none held far more often than the rarest: where nodes are far from each other, few would hold some
    pub fn join(&self, x: I) -> usize {
        let (ms, held) = (self.cost(x), self.held(|n| !n.leaving));
        let best = |&a: &usize, &b: &usize| (held[a] > 0).cmp(&(held[b] > 0)).then(ms[a].1.total_cmp(&ms[b].1)).then(held[a].cmp(&held[b]));
        let most = held.iter().min().unwrap() + SPREAD;
        (0..self.blocks).filter(|&k| held[k] <= most).min_by(best).unwrap()
    }

    /// a node without requests whose cycle gets at least 5% faster with a block that fewer nodes hold than its own: and that
    /// block. A few are tried, at random
    pub fn better(&mut self) -> Option<(I, usize)> {
        let held = self.held(|n| n.up);
        let idle = self.nodes.iter().filter(|(_, n)| n.up && !n.fixed && n.busy == 0 && n.block.is_some()).map(|(x, _)| *x).collect();
        for x in self.some(idle, 4) {
            let k = self.nodes.get_mut(&x).unwrap().block.take().unwrap();
            let ms = self.cost(x);
            self.nodes.get_mut(&x).unwrap().block = Some(k);
            let can = |q: &usize| held[*q] < held[k] && ms[*q].0 < 0.95 * ms[k].0;
            if let Some((_, to)) = least((0..self.blocks).filter(can).map(|q| (ms[q].1, q))) {
                return Some((x, to));
            }
        }
        None
    }

    /// a block nobody holds, and the node to take it: of those without requests whose own block another holds too, the one
    /// that fits best
    pub fn uncovered(&self) -> Option<(I, usize)> {
        let g = self.graph(|n| !n.leaving, true, 0.0);
        let k = g.at.iter().position(Vec::is_empty)?;
        let twice = g.at.iter().filter(|v| v.len() > 1).flatten().map(|&i| g.ids[i]);
        let spare = twice.filter(|x| self.nodes[x].busy == 0 && !self.nodes[x].fixed).take(16);
        least(spare.map(|x| (self.through(&g, &self.about(x), k), x))).map(|(_, x)| (x, k))
    }

    /// the nodes a prompt goes through, the holder of block 0 first and the head last: the fastest cycle over direct links,
    /// each node's requests counted in, none full, and not with a head to avoid
    pub fn route(&self, avoid: &[I]) -> Option<Vec<I>> {
        let (n, g) = (self.blocks, self.graph(|n| n.up && n.busy < n.seats, false, LOAD));
        let from = |&head: &usize| {
            let (mut ms, mut back) = (vec![f32::INFINITY; g.ids.len()], vec![NONE; g.ids.len()]);
            let mut now = vec![head];
            for k in 0..n {
                for &i in &now {
                    let so_far = if k == 0 { 0.0 } else { ms[i] };
                    for &(j, d) in &g.to[i] {
                        if so_far + d < ms[j] {
                            (ms[j], back[j]) = (so_far + d, i);
                        }
                    }
                }
                now = g.at[k].clone();
            }
            let mut p = vec![head];
            while p.len() < n && ms[head] < f32::INFINITY {
                p.push(back[p[p.len() - 1]]);
            }
            p.reverse();
            (if n == 1 { LOAD * self.nodes[&g.ids[head]].busy as f32 } else { ms[head] }, p)
        };
        let best = least(g.at[n - 1].iter().filter(|&&i| !avoid.contains(&g.ids[i])).map(from))?;
        (best.0 < f32::INFINITY).then(|| best.1.into_iter().map(|i| g.ids[i]).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BLOCKS: usize = 32;

    /// Nodes in cities, each with two providers: 4.5 ms one way within a city and provider, 4 more between its two, 20 and more
    /// to other cities
    struct World {
        l: Layout<usize>,
        at: Vec<(f32, f32, usize, f32)>,
        cities: usize,
        /// links are up at once; else when all have joined
        links: bool,
    }

    impl World {
        fn ms(&self, a: usize, b: usize) -> f32 {
            let (a, b) = (self.at[a], self.at[b]);
            a.3 + b.3 + (a.0 - b.0).hypot(a.1 - b.1)
        }

        fn probe(&mut self, x: usize, ys: &[usize]) {
            for &y in ys {
                let d = self.ms(x, y);
                self.l.nodes.get_mut(&x).unwrap().far.insert(y, d);
                self.l.nodes.get_mut(&y).unwrap().far.insert(x, d);
            }
        }

        fn take(&mut self, x: usize, k: usize) {
            let near = self.l.place(x, k);
            if self.links {
                self.link(x, near);
            }
        }

        fn link(&mut self, x: usize, near: Vec<usize>) {
            self.probe(x, &near);
            for y in near {
                let d = self.ms(x, y);
                self.l.nodes.get_mut(&x).unwrap().ms.insert(y, d);
                self.l.nodes.get_mut(&y).unwrap().ms.insert(x, d);
            }
        }

        /// a node joins, at one of the cities (the first 40: all at one)
        fn arrive(&mut self) {
            let x = self.at.len();
            let c = if x < 40 { 0 } else { self.l.random(self.cities) };
            let (a, mut f) = (6.283 * c as f32 / self.cities as f32, || self.l.random(1000) as f32 / 1e3);
            let at = (12.0 * self.cities as f32 / 3.0).max(12.0);
            self.at.push((at * a.cos() + f(), at * a.sin() + f() + if f() < 0.5 { 4.0 } else { 0.0 }, c, 1.5 + f()));
            self.l.nodes.insert(x, Node { up: true, ..Node::new(64, false) });
            if x < BLOCKS {
                self.probe(x, &(0..x).collect::<Vec<_>>());
                self.l.refer(x);
                if let Some(p) = self.l.first() {
                    (0..2).for_each(|_| p.iter().enumerate().for_each(|(k, x)| self.take(*x, k)));
                }
                return;
            }
            for _ in 0..2 {
                let p = self.l.probes(x);
                self.probe(x, &p);
            }
            let k = self.l.join(x);
            self.take(x, k);
            self.l.refer(x);
            for y in self.l.lacking(4) {
                let p = self.l.probes(y);
                self.probe(y, &p);
            }
            if let Some((y, k)) = self.l.better() {
                self.take(y, k);
            }
        }

        fn leave(&mut self) {
            let ids: Vec<usize> = self.l.nodes.keys().copied().collect();
            let x = self.l.some(ids, 1)[0];
            self.l.remove(x);
            if let Some((y, k)) = self.l.uncovered() {
                self.take(y, k);
            }
        }

        /// of as many requests as half fill the network: ms a hop, and the share whose path stays in a city; every path over
        /// links and through nodes with room
        fn paths(&mut self) -> (f32, f32) {
            let (n, mut ms, mut local) = (32 * self.l.held(|_| true).into_iter().min().unwrap(), 0.0, 0.0);
            for _ in 0..n {
                let p = self.l.route(&[]).expect("a path");
                for (k, x) in p.iter().enumerate() {
                    let (node, next) = (&self.l.nodes[x], p[(k + 1) % BLOCKS]);
                    assert!(node.block == Some(k) && node.busy < node.seats && node.ms.contains_key(&next));
                    ms += self.ms(*x, next);
                }
                local += p.iter().all(|x| self.at[*x].2 == self.at[p[0]].2) as usize as f32;
                p.iter().for_each(|x| self.l.nodes.get_mut(x).unwrap().busy += 1);
            }
            self.l.nodes.values_mut().for_each(|n| n.busy = 0);
            (ms / (n * BLOCKS) as f32, local / n as f32)
        }
    }

    /// ms a hop and the share of paths in one city, the mean over a few worlds of so many nodes and cities, each node replaced
    /// `churn` times
    fn run(nodes: usize, cities: usize, churn: usize, links: bool) -> (f32, f32) {
        let one = |seed: u64| {
            let mut w = World { l: Layout::new(BLOCKS, seed * 7919 + 13), at: vec![], cities, links };
            (0..nodes).for_each(|_| w.arrive());
            w.links = true;
            for x in if links { 0..0 } else { 0..nodes } {
                let near = w.l.nodes[&x].plan.keys().copied().collect();
                w.link(x, near);
            }
            (0..nodes * churn).for_each(|_| { w.leave(); w.arrive() });
            assert!(w.l.held(|_| true).iter().all(|n| *n > 0) && w.l.refs.iter().all(|r| w.l.nodes.contains_key(r)));
            // nobody comes or goes: nodes stop moving
            let moves = (0..700).filter(|i| w.l.better().is_some_and(|(y, k)| { w.take(y, k); *i >= 600 })).count();
            assert!(moves <= 3, "{moves} moves in a network at rest");
            w.paths()
        };
        let r: Vec<(f32, f32)> = std::thread::scope(|s| {
            let worlds: Vec<_> = (1..=6).map(|i| s.spawn(move || one(i))).collect();
            worlds.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let (ms, local) = (r.iter().map(|x| x.0).sum::<f32>() / 6.0, r.iter().map(|x| x.1).sum::<f32>() / 6.0);
        let how = if links { "" } else { ", joined at once" };
        println!("{nodes:4} nodes, {cities:2} cities, replaced {churn}x{how}: {ms:.1} ms a hop, {:3.0}% of paths in one city", 100.0 * local);
        (ms, local)
    }

    #[test]
    fn places_split_off() {
        // nodes, cities, times each is replaced, links up at once; at most ms a hop, at least that share of paths in one city
        for (nodes, cities, churn, links, most, local) in [
            (32, 4, 0, true, 5.5, 1.0), (64, 4, 0, true, 7.5, 0.0), (192, 4, 0, true, 5.5, 0.8), (320, 4, 0, true, 5.2, 0.95),
            (512, 10, 0, true, 5.5, 0.8), (320, 4, 0, false, 5.2, 0.95), (64, 4, 2, true, 9.0, 0.0), (256, 4, 2, true, 5.8, 0.75),
        ] {
            let (ms, here) = run(nodes, cities, churn, links);
            assert!(ms <= most && here >= local, "{nodes} nodes in {cities} cities, replaced {churn}x: {ms} ms a hop, {here} local");
        }
    }

    #[test]
    fn scattered_nodes_hold_all_evenly() {
        // most alone in their city
        for seed in 1..=10 {
            let mut w = World { l: Layout::new(BLOCKS, seed * 7919 + 13), at: vec![], cities: 160, links: true };
            (0..8 * BLOCKS).for_each(|_| w.arrive());
            let held = w.l.held(|_| true);
            assert!(held.iter().all(|n| (5..=10).contains(n)), "{held:?}");
        }
    }

    #[test]
    fn one_place_holds_all_evenly() {
        for seed in 0..50 {
            let mut l = Layout::new(4, seed);
            for x in 0..12 {
                l.nodes.insert(x, Node { up: true, ..Node::new(64, false) });
                for y in 0..x {
                    let d = 4.8 + l.random(600) as f32 / 1e3;
                    l.nodes.get_mut(&x).unwrap().far.insert(y, d);
                    l.nodes.get_mut(&y).unwrap().far.insert(x, d);
                }
                match x {
                    0..=2 => {}
                    3 => l.first().unwrap().into_iter().enumerate().for_each(|(k, x)| _ = l.place(x, k)),
                    _ => _ = { let k = l.join(x); l.place(x, k) },
                }
                assert!(x != 7 || l.held(|_| true) == [2; 4], "{:?}", l.held(|_| true));
            }
            assert_eq!(l.held(|_| true), [3; 4]);
        }
    }

    #[test]
    fn first_nodes_measure_each_way() {
        // each end measures a link itself, so the two differ a little
        for seed in 0..300 {
            let mut l = Layout::new(20, seed);
            (0..20).for_each(|x| _ = l.nodes.insert(x, Node::new(64, false)));
            for (x, y) in (0..400).map(|i| (i / 20, i % 20)).filter(|(x, y)| x != y) {
                let d = 5.0 + l.random(300) as f32 / 1e3;
                l.nodes.get_mut(&x).unwrap().far.insert(y, d);
            }
            assert_eq!(l.first().unwrap().len(), 20);
        }
    }

    #[test]
    fn small_and_broken() {
        let node = |block, up| Node { block, up, ..Node::new(2, false) };
        // one block: the node with the fewest requests, until all are full
        let mut l = Layout::new(1, 1);
        l.nodes.insert(1, node(Some(0), true));
        l.nodes.insert(2, Node { busy: 1, ..node(Some(0), true) });
        assert_eq!(l.first().unwrap().len(), 1);
        assert_eq!(l.route(&[]), Some(vec![1]));
        l.nodes.get_mut(&1).unwrap().busy = 2;
        assert_eq!(l.route(&[]), Some(vec![2]));
        assert_eq!(l.route(&[2]), None);
        l.nodes.get_mut(&2).unwrap().up = false;
        assert_eq!(l.route(&[]), None);
        // three blocks: no path while a link is missing, and nobody placed next to a node it can't reach
        let mut l = Layout::new(3, 1);
        (1..=3).for_each(|i| _ = l.nodes.insert(i, node(None, true)));
        let link = |l: &mut Layout<i32>, a: i32, b: i32| {
            for (a, b) in [(a, b), (b, a)] {
                let ms = l.nodes[&a].ms.iter().map(|(y, d)| (*y, *d)).chain([(b, 5.0)]).collect();
                l.heard(a, ms);
            }
        };
        link(&mut l, 1, 2);
        link(&mut l, 2, 3);
        assert_eq!(l.first(), None);
        link(&mut l, 3, 1);
        let p = l.first().unwrap();
        p.iter().enumerate().for_each(|(k, x)| l.nodes.get_mut(x).unwrap().block = Some(k));
        assert_eq!(l.route(&[]), Some(p.clone()));
        l.nodes.get_mut(&p[0]).unwrap().ms.remove(&p[1]);
        assert_eq!(l.route(&[]), None);
        // the holder of block 1 leaves, nobody to spare; a new node takes its place, and one that has measured nobody the
        // least held
        l.remove(p[1]);
        assert!(l.uncovered().is_none() && !l.nodes[&p[0]].far.contains_key(&p[1]));
        l.nodes.insert(9, node(None, true));
        link(&mut l, 9, p[0]);
        link(&mut l, 9, p[2]);
        assert_eq!(l.join(9), 1);
        l.nodes.get_mut(&9).unwrap().block = Some(1);
        l.nodes.insert(10, node(Some(0), true));
        l.nodes.insert(11, node(None, true));
        assert_ne!(l.join(11), 0);
        // nodes that haven't measured the references are to
        l.nodes.insert(12, node(None, true));
        l.refs.clear();
        l.refer(9);
        l.refer(p[0]);
        let mut lack = l.lacking(9);
        lack.sort();
        assert_eq!((l.refs.clone(), lack), (vec![9, p[0]], vec![10, 11, 12]));
    }
}
