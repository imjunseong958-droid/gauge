//! Minimum s-t cut of a sparse graph, found as a maximum flow by the method of Boykov and
//! Kolmogorov ("An Experimental Comparison of Min-Cut/Max-Flow Algorithms for Energy Minimization
//! in Vision", IEEE PAMI 26(9), 2004).
//!
//! Two forests are kept, one rooted at the source and one at the sink, each made of nodes that can
//! still be reached from (or still reach) their terminal through edges with room left. A round
//! takes one active node and lets its forest spread to free neighbours; once a neighbour belongs to
//! the other forest, the path through both is pushed full. Edges it fills cut nodes off from their
//! roots; those nodes are re-hung on another node of the same forest or let go. The forests outlive
//! each push, and that is why the method is quick on the near-regular grids pictures make. Each
//! node remembers when its distance to the root was last known (§3.2.3 of the paper), so a new
//! parent is the one nearest the root.
//!
//! Every capacity is a whole number (callers scale their energies to fit), so an edge is full
//! exactly when nothing is left on it and the same graph always gives the same cut.

use std::collections::VecDeque;

/// End of a node's list of edges.
const END: u32 = u32::MAX;

/// Where a node hangs in its forest.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Hook {
    /// In neither forest.
    Loose,
    /// Joined straight to its terminal.
    Terminal,
    /// Cut off from its root, waiting to be re-hung.
    Orphan,
    /// Joined to its parent by this edge, which leaves the node.
    Edge(u32),
}

#[derive(Clone, Copy)]
struct Vertex {
    hook: Hook,
    /// The forest it is in, while `hook` is not `Loose`.
    forest: Segment,
    /// What its terminal edges can still carry: above zero from the source, below zero to the
    /// sink.
    terminal: i64,
    /// Waiting in the queue of nodes to grow from.
    queued: bool,
    /// The round its distance below the root was last known in, and that distance.
    stamp: u32,
    depth: u32,
}

/// A graph for one min-cut computation.
pub struct Graph {
    vertices: Vec<Vertex>,
    /// First edge leaving each node, threaded through `next`.
    first: Vec<u32>,
    /// Per edge: the node it enters, what it can still carry, and the next edge leaving the same
    /// node. Edges come in pairs, `e` and `e ^ 1` the two ways along one link.
    to: Vec<u32>,
    room: Vec<i32>,
    next: Vec<u32>,
    total: i64,
    round: u32,
    waiting: VecDeque<u32>,
    cut_off: VecDeque<u32>,
}

/// Which side of the cut a node ended on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Segment {
    Source,
    Sink,
}

impl Segment {
    /// What an edge `e` leaving a node of this forest can carry away from the root: `e` itself on
    /// the source side, its reverse on the sink side.
    fn away(self, e: u32) -> u32 {
        match self {
            Segment::Source => e,
            Segment::Sink => e ^ 1,
        }
    }
}

impl Graph {
    pub fn new(nodes: usize, edges_hint: usize) -> Graph {
        let loose = Vertex {
            hook: Hook::Loose,
            forest: Segment::Source,
            terminal: 0,
            queued: false,
            stamp: 0,
            depth: 0,
        };
        Graph {
            vertices: vec![loose; nodes],
            first: vec![END; nodes],
            to: Vec::with_capacity(edges_hint * 2),
            room: Vec::with_capacity(edges_hint * 2),
            next: Vec::with_capacity(edges_hint * 2),
            total: 0,
            round: 0,
            waiting: VecDeque::new(),
            cut_off: VecDeque::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.vertices.len()
    }
    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty()
    }

    /// Terminal capacities of node `i`: `source` is paid when `i` ends on the sink side, `sink`
    /// when it ends on the source side.
    pub fn add_tweights(&mut self, i: usize, source: i64, sink: i64) {
        // Whatever both terminals offer flows straight through: only the difference is kept.
        let held = self.vertices[i].terminal;
        let from_source = source + held.max(0);
        let to_sink = sink + (-held).max(0);
        self.total += from_source.min(to_sink);
        self.vertices[i].terminal = from_source - to_sink;
    }

    /// An edge between `i` and `j` with capacity `cap` from i to j and `rev` from j to i.
    pub fn add_edge(&mut self, i: usize, j: usize, cap: i32, rev: i32) {
        debug_assert!(i != j);
        for (from, into, can) in [(i, j, cap), (j, i, rev)] {
            let e = self.to.len() as u32;
            self.to.push(into as u32);
            self.room.push(can);
            self.next.push(self.first[from]);
            self.first[from] = e;
        }
    }

    /// The edge after `e` around the same node, moving `at` on.
    #[inline]
    fn advance(&self, at: &mut u32) -> Option<u32> {
        let e = *at;
        if e == END {
            return None;
        }
        *at = self.next[e as usize];
        Some(e)
    }

    #[inline]
    fn enqueue(&mut self, v: u32) {
        let vertex = &mut self.vertices[v as usize];
        if !vertex.queued {
            vertex.queued = true;
            self.waiting.push_back(v);
        }
    }

    #[inline]
    fn hung(&self, v: u32) -> bool {
        self.vertices[v as usize].hook != Hook::Loose
    }

    /// The next queued node still in a forest, or `None` when the queue runs dry.
    fn next_waiting(&mut self) -> Option<u32> {
        while let Some(v) = self.waiting.pop_front() {
            self.vertices[v as usize].queued = false;
            if self.hung(v) {
                return Some(v);
            }
        }
        None
    }

    /// Compute the maximum flow (= the minimum cut's cost).
    pub fn maxflow(&mut self) -> i64 {
        for v in 0..self.vertices.len() as u32 {
            let vertex = &mut self.vertices[v as usize];
            if vertex.terminal == 0 {
                continue;
            }
            vertex.forest = if vertex.terminal > 0 {
                Segment::Source
            } else {
                Segment::Sink
            };
            vertex.hook = Hook::Terminal;
            vertex.stamp = 0;
            vertex.depth = 1;
            self.enqueue(v);
        }
        // A node that just led to a push may lead to another, so it is tried again first.
        let mut again: Option<u32> = None;
        loop {
            let from = match again.take().filter(|v| self.hung(*v)) {
                Some(v) => v,
                None => match self.next_waiting() {
                    Some(v) => v,
                    None => return self.total,
                },
            };
            let bridge = self.spread(from);
            self.round = self.round.wrapping_add(1);
            if let Some(bridge) = bridge {
                again = Some(from);
                self.push(bridge);
                self.rehang();
            }
        }
    }

    /// Let `from`'s forest take in its free neighbours. Returns the edge, pointing from the source
    /// forest into the sink forest, where the two meet, if they do.
    fn spread(&mut self, from: u32) -> Option<u32> {
        let here = self.vertices[from as usize];
        let side = here.forest;
        let mut at = self.first[from as usize];
        while let Some(e) = self.advance(&mut at) {
            if self.room[side.away(e) as usize] <= 0 {
                continue;
            }
            let there = &mut self.vertices[self.to[e as usize] as usize];
            if there.hook == Hook::Loose {
                there.forest = side;
                there.hook = Hook::Edge(e ^ 1);
                there.stamp = here.stamp;
                there.depth = here.depth + 1;
                let v = self.to[e as usize];
                self.enqueue(v);
            } else if there.forest != side {
                return Some(side.away(e));
            } else if there.stamp <= here.stamp && there.depth > here.depth {
                there.hook = Hook::Edge(e ^ 1);
                there.stamp = here.stamp;
                there.depth = here.depth + 1;
            }
        }
        None
    }

    /// The least any edge from `start` up to its root, or the root's terminal, can carry away from
    /// the root.
    fn narrowest(&self, start: u32, side: Segment) -> i64 {
        let mut least = i64::MAX;
        let mut v = start;
        while let Hook::Edge(up) = self.vertices[v as usize].hook {
            least = least.min(i64::from(self.room[side.away(up ^ 1) as usize]));
            v = self.to[up as usize];
        }
        let terminal = self.vertices[v as usize].terminal;
        least.min(match side {
            Segment::Source => terminal,
            Segment::Sink => -terminal,
        })
    }

    /// Send `amount` along the path from `start` to its root, orphaning every node, from `start`
    /// up, whose edge to its parent (or terminal) it fills.
    fn drain(&mut self, start: u32, side: Segment, amount: i64) {
        let step = amount as i32;
        let mut v = start;
        while let Hook::Edge(up) = self.vertices[v as usize].hook {
            let along = side.away(up ^ 1);
            self.room[(along ^ 1) as usize] += step;
            self.room[along as usize] -= step;
            if self.room[along as usize] == 0 {
                self.orphan(v);
            }
            v = self.to[up as usize];
        }
        let terminal = &mut self.vertices[v as usize].terminal;
        match side {
            Segment::Source => *terminal -= amount,
            Segment::Sink => *terminal += amount,
        }
        if *terminal == 0 {
            self.orphan(v);
        }
    }

    /// Push as much as fits along the path through `bridge`: the source half first, then the sink
    /// half, which is the order its orphans are re-hung in.
    fn push(&mut self, bridge: u32) {
        let halves = [
            (self.to[(bridge ^ 1) as usize], Segment::Source),
            (self.to[bridge as usize], Segment::Sink),
        ];
        let amount = halves
            .iter()
            .map(|&(start, side)| self.narrowest(start, side))
            .fold(i64::from(self.room[bridge as usize]), i64::min);
        let step = amount as i32;
        self.room[(bridge ^ 1) as usize] += step;
        self.room[bridge as usize] -= step;
        for (start, side) in halves {
            self.drain(start, side, amount);
        }
        self.total += amount;
    }

    fn orphan(&mut self, v: u32) {
        self.vertices[v as usize].hook = Hook::Orphan;
        self.cut_off.push_back(v);
    }

    /// How far `start` is below its root, if it still has one, stamping each node passed with this
    /// round and its distance.
    fn depth_now(&mut self, start: u32) -> Option<u32> {
        let mut steps = 0u32;
        let mut v = start;
        loop {
            let vertex = self.vertices[v as usize];
            if vertex.stamp == self.round {
                steps += vertex.depth;
                break;
            }
            steps += 1;
            match vertex.hook {
                Hook::Terminal => {
                    let root = &mut self.vertices[v as usize];
                    root.stamp = self.round;
                    root.depth = 1;
                    break;
                }
                Hook::Edge(up) => v = self.to[up as usize],
                Hook::Orphan | Hook::Loose => return None,
            }
        }
        let mut depth = steps;
        let mut v = start;
        while self.vertices[v as usize].stamp != self.round {
            let vertex = &mut self.vertices[v as usize];
            vertex.stamp = self.round;
            vertex.depth = depth;
            depth -= 1;
            let Hook::Edge(up) = vertex.hook else {
                unreachable!("a node on a stamped path hangs by an edge");
            };
            v = self.to[up as usize];
        }
        Some(steps)
    }

    /// Re-hang every orphan on the neighbour of its forest nearest the root that can feed it, or
    /// let it go.
    fn rehang(&mut self) {
        while let Some(v) = self.cut_off.pop_front() {
            let side = self.vertices[v as usize].forest;
            // The edge flow would take into `v` from a parent `e` leads to.
            let feeds = |e: u32| side.away(e ^ 1);
            let mut best: Option<(u32, u32)> = None;
            let mut at = self.first[v as usize];
            while let Some(e) = self.advance(&mut at) {
                if self.room[feeds(e) as usize] <= 0 {
                    continue;
                }
                let u = self.to[e as usize];
                let near = self.vertices[u as usize];
                if near.forest != side || near.hook == Hook::Loose {
                    continue;
                }
                if let Some(depth) = self.depth_now(u)
                    && best.is_none_or(|(_, least)| depth < least)
                {
                    best = Some((e, depth));
                }
            }
            if let Some((e, depth)) = best {
                let vertex = &mut self.vertices[v as usize];
                vertex.hook = Hook::Edge(e);
                vertex.stamp = self.round;
                vertex.depth = depth + 1;
                continue;
            }
            // Nothing feeds it: it leaves the forest. Neighbours that could feed it grow again,
            // and those hanging from it are orphans in turn.
            self.vertices[v as usize].stamp = 0;
            let mut at = self.first[v as usize];
            while let Some(e) = self.advance(&mut at) {
                let u = self.to[e as usize];
                let near = self.vertices[u as usize];
                if near.forest != side || near.hook == Hook::Loose {
                    continue;
                }
                if self.room[feeds(e) as usize] > 0 {
                    self.enqueue(u);
                }
                if let Hook::Edge(up) = near.hook
                    && self.to[up as usize] == v
                {
                    self.orphan(u);
                }
            }
            self.vertices[v as usize].hook = Hook::Loose;
        }
    }

    /// The side of node `i` after [`Graph::maxflow`] (free nodes go to the sink).
    pub fn segment(&self, i: usize) -> Segment {
        let vertex = &self.vertices[i];
        if vertex.hook == Hook::Loose {
            Segment::Sink
        } else {
            vertex.forest
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small graph to cut: per node what each terminal charges, and links `(i, j, i→j, j→i)`.
    struct Case {
        terminals: Vec<(i64, i64)>,
        links: Vec<(usize, usize, i32, i32)>,
    }

    impl Case {
        /// What putting the nodes where `on_source` says costs.
        fn cost(&self, on_source: impl Fn(usize) -> bool) -> i64 {
            let terminals: i64 = self
                .terminals
                .iter()
                .enumerate()
                .map(|(i, &(source, sink))| if on_source(i) { sink } else { source })
                .sum();
            let links: i64 = self
                .links
                .iter()
                .map(|&(i, j, there, back)| match (on_source(i), on_source(j)) {
                    (true, false) => i64::from(there),
                    (false, true) => i64::from(back),
                    _ => 0,
                })
                .sum();
            terminals + links
        }

        /// The cheapest of every way to place the nodes.
        fn cheapest(&self) -> i64 {
            let n = self.terminals.len();
            (0u32..1 << n)
                .map(|mask| self.cost(|i| mask >> i & 1 == 1))
                .min()
                .unwrap_or(0)
        }
    }

    /// Xorshift, for graphs that are the same on every run.
    struct Dice(u64);

    impl Dice {
        fn roll(&mut self, below: u64) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x % below
        }
    }

    #[test]
    fn matches_brute_force_on_random_graphs() {
        let mut dice = Dice(12345);
        for _ in 0..300 {
            let n = 2 + dice.roll(9) as usize;
            let terminals = (0..n)
                .map(|_| (dice.roll(20) as i64, dice.roll(20) as i64))
                .collect();
            let mut links = vec![];
            for _ in 0..dice.roll(20) {
                let (i, j) = (dice.roll(n as u64) as usize, dice.roll(n as u64) as usize);
                if i != j {
                    links.push((i, j, dice.roll(15) as i32, dice.roll(15) as i32));
                }
            }
            let case = Case { terminals, links };
            let mut graph = Graph::new(n, case.links.len());
            for (i, &(source, sink)) in case.terminals.iter().enumerate() {
                graph.add_tweights(i, source, sink);
            }
            for &(i, j, there, back) in &case.links {
                graph.add_edge(i, j, there, back);
            }
            let flow = graph.maxflow();
            assert_eq!(flow, case.cheapest());
            // The labeling realises the cut.
            assert_eq!(case.cost(|i| graph.segment(i) == Segment::Source), flow);
        }
    }
}
