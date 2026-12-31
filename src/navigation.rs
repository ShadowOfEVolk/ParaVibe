//! Learned navigation, in the spirit of Parabot's map graph.
//!
//! `Graph` observes where players and bots actually walk (`observe`), builds a
//! graph of navpoints connected by verified edges, remembers damage spots
//! (`danger`) and answers "where do I walk next" through `Route::steer`
//! (A* weighted by distance, danger and jump flags). The graph persists to a
//! line-based text file that tolerates corruption. When the graph is empty or
//! unusable, `steer` falls back to trace-based exploration.
//!
//! # API
//! - `Graph::default()` — empty graph; `graph.len()` — node count.
//! - `graph.observe(slot, pos, grounded, now, &geo)` — learn from any
//!   player/bot slot; grounded positions become nodes, verified transitions
//!   become edges (flagged longjump when the gap exceeds ~170 units).
//! - `graph.forget(slot)` — drop a slot's tracker.
//! - `graph.danger(pos, damage, now)` — damage memory (decays in ~2 min);
//!   match-local, never persisted (server time resets between matches).
//! - `graph.save(path)` / `Graph::load(path)` — atomic text persistence of
//!   nodes and edges (written to `path.tmp`, then renamed); corrupt or
//!   truncated records are skipped on load.
//! - `Route::default()` — per-bot state; `route.steer(&graph, pos, goal,
//!   longjump, now, &geo) -> Vec3` — next world-space waypoint. `goal = None`
//!   roams the least-visited nodes; stuck bots drop the blocking edge and
//!   sidestep; an empty/unusable graph falls back to trace exploration.

use std::cell::RefCell;
/// Total order for floats so A* can use them as binary-heap keys.
struct Key(f32);
impl Eq for Key {}
impl Ord for Key {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}
// PartialEq must agree with the total order: NaN == NaN here, -0.0 == 0.0.
impl PartialEq for Key {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}
impl PartialOrd for Key {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

use std::collections::{BinaryHeap, HashMap};
use std::io::{self, BufRead, BufWriter, Write};
use std::path::{Path, PathBuf};

use glam::Vec3;

use crate::world::Geometry;

const CELL: f32 = 64.0;
const NODE_MERGE_DIST_SQ: f32 = 24.0 * 24.0;
/// Horizontal gap above which an edge requires a longjump.
const LONGJUMP_DIST: f32 = 170.0;
const FLAG_LONGJUMP: u8 = 1;
/// Minimum hull-trace fraction for an edge to count as connected.
const CONNECT_FRACTION: f32 = 0.95;
/// Horizontal speed (units/s) above which a transition is a teleport
/// (including death -> respawn), never a real edge.
const TELEPORT_SPEED: f32 = 600.0;
const WAYPOINT_REACH_SQ: f32 = 40.0 * 40.0;
/// Seconds without progress before a bot counts as stuck.
const STUCK_TIME: f32 = 1.5;
const STUCK_MOVE_SQ: f32 = 16.0 * 16.0;
/// Damage memory fully decays after this many seconds.
const DANGER_DECAY: f32 = 120.0;
const MAX_FILE_SIZE: u64 = 64 * 1024 * 1024;
/// Default trace-exploration reach per waypoint.
const EXPLORE_DIST: f32 = 256.0;
/// Exploration reach when longjump is allowed: far enough that the run clears
/// the ~350 longjump threshold instead of stopping at a hop distance.
const EXPLORE_LJ_DIST: f32 = 448.0;
/// Minimum seconds between expensive A* recomputations (5/s max).
const ASTAR_MIN_INTERVAL: f32 = 0.2;
/// Recent exploration targets remembered to avoid retracing our own path.
const TRAIL_LEN: usize = 8;
/// Height of the head-level clearance probe above the feet trace.
const HEAD_PROBE_Z: f32 = 48.0;

fn cell(p: Vec3) -> (i32, i32, i32) {
    (
        (p.x / CELL).floor() as i32,
        (p.y / CELL).floor() as i32,
        (p.z / CELL).floor() as i32,
    )
}

#[derive(Clone, Copy, Debug, Default)]
struct Node {
    pos: Vec3,
    seen: u32,
    last_visit: f32,
}

#[derive(Clone, Copy, Debug, Default)]
struct Edge {
    cost: f32,
    flags: u8,
}

#[derive(Clone, Debug)]
struct SlotState {
    node: u32,
    pos: Vec3,
    time: f32,
}

/// Observed navigation graph for one map.
#[derive(Default)]
pub struct Graph {
    nodes: Vec<Node>,
    index: HashMap<(i32, i32, i32), u32>,
    /// Out-adjacency: node -> successor nodes (for A* expansion). RefCell so
    /// route steering (a shared &Graph) can drop edges it finds broken.
    adj: RefCell<HashMap<u32, Vec<u32>>>,
    edges: RefCell<HashMap<(u32, u32), Edge>>,
    /// Damage memory per cell: (accumulated damage, time of last hit).
    danger: HashMap<(i32, i32, i32), (f32, f32)>,
    slots: HashMap<i32, SlotState>,
}

impl Graph {
    fn node_at(&self, pos: Vec3) -> Option<u32> {
        if let Some(&id) = self.index.get(&cell(pos)) {
            if self.nodes[id as usize].pos.distance_squared(pos) <= NODE_MERGE_DIST_SQ {
                return Some(id);
            }
        }
        // Fall back to a linear scan for nodes near a cell border.
        self.nodes
            .iter()
            .position(|n| n.pos.distance_squared(pos) <= NODE_MERGE_DIST_SQ)
            .map(|i| i as u32)
    }

    fn node_or_create(&mut self, pos: Vec3, now: f32) -> u32 {
        if let Some(id) = self.node_at(pos) {
            let n = &mut self.nodes[id as usize];
            n.seen += 1;
            n.last_visit = now;
            return id;
        }
        let id = self.nodes.len() as u32;
        self.nodes.push(Node {
            pos,
            seen: 1,
            last_visit: now,
        });
        self.index.insert(cell(pos), id);
        id
    }

    fn add_edge(&self, from: u32, to: u32, longjump: bool) {
        let dist = self.nodes[from as usize]
            .pos
            .distance(self.nodes[to as usize].pos);
        if dist < f32::EPSILON {
            return;
        }
        let flags = if longjump { FLAG_LONGJUMP } else { 0 };
        let mut edges = self.edges.borrow_mut();
        // Prefer the cheaper direction if the reverse edge already exists.
        let entry = edges
            .entry((from, to))
            .or_insert(Edge { cost: dist, flags });
        if dist + 8.0 < entry.cost {
            *entry = Edge { cost: dist, flags };
        }
        self.adj.borrow_mut().entry(from).or_default().push(to);
    }

    fn remove_edge(&self, from: u32, to: u32) {
        self.edges.borrow_mut().remove(&(from, to));
        if let Some(list) = self.adj.borrow_mut().get_mut(&from) {
            list.retain(|&n| n != to);
        }
    }

    /// Verify an observed transition and record or repair the edge.
    /// A blocked trace (new obstacle, closed door) removes the stale edge.
    fn verify_transition(&self, from: u32, to: u32, geo: &impl Geometry) {
        let (a, b) = (self.nodes[from as usize].pos, self.nodes[to as usize].pos);
        let horizontal = Vec3::new(b.x - a.x, b.y - a.y, 0.0).length();
        let longjump = horizontal > LONGJUMP_DIST;
        let t = geo.hull(a, b, false);
        if !t.all_solid && t.fraction >= CONNECT_FRACTION && !geo.hazardous(t.end) {
            self.add_edge(from, to, longjump);
        } else {
            // The segment is blocked in this direction; the reverse segment is
            // the same line, so the opposite edge is stale too.
            self.remove_edge(from, to);
            self.remove_edge(to, from);
        }
    }

    /// Record an observation: where slot `slot` (a player or bot index) is,
    /// whether it stands on ground, at time `now`.
    pub fn observe(&mut self, slot: i32, pos: Vec3, grounded: bool, now: f32, geo: &impl Geometry) {
        if !grounded {
            // Mid-air observations only update the tracker, never the graph.
            if let Some(s) = self.slots.get_mut(&slot) {
                s.pos = pos;
                s.time = now;
            }
            return;
        }
        let node = self.node_or_create(pos, now);
        let prev = self.slots.get_mut(&slot).map(|s| {
            let p = (s.node, s.time);
            s.node = node;
            s.pos = pos;
            s.time = now;
            p
        });
        match prev {
            None => {
                self.slots.insert(
                    slot,
                    SlotState {
                        node,
                        pos,
                        time: now,
                    },
                );
            }
            Some((prev, prev_t)) => {
                let dt = now - prev_t;
                if prev != node && dt > 0.0 && dt < 10.0 {
                    // Reject teleports (death -> respawn, spawn jumps): any
                    // plausible move stays under TELEPORT_SPEED units/s,
                    // even a longjump or a fast drop (only upward speed is
                    // speed-capped, so tall drops still connect).
                    let (a, b) = (self.nodes[prev as usize].pos, self.nodes[node as usize].pos);
                    let mv = b - a;
                    let dh = Vec3::new(mv.x, mv.y, 0.0).length();
                    if dh / dt <= TELEPORT_SPEED && mv.z / dt <= TELEPORT_SPEED {
                        self.verify_transition(prev, node, geo);
                    }
                }
            }
        }
    }

    /// Forget a slot (player left, bot respawned into a new identity).
    pub fn forget(&mut self, slot: i32) {
        self.slots.remove(&slot);
    }

    /// Remember damage taken at `pos`. Decays over [`DANGER_DECAY`] seconds.
    pub fn danger(&mut self, pos: Vec3, damage: f32, now: f32) {
        if damage <= 0.0 {
            return;
        }
        let e = self.danger.entry(cell(pos)).or_insert((0.0, now));
        e.0 += damage;
        e.1 = now;
    }

    /// Danger at `pos` at time `now`, linearly decayed to zero.
    fn danger_at(&self, pos: Vec3, now: f32) -> f32 {
        match self.danger.get(&cell(pos)) {
            Some(&(d, t)) => {
                let age = (now - t).max(0.0);
                d * (1.0 - age / DANGER_DECAY).max(0.0)
            }
            None => 0.0,
        }
    }

    /// Node closest to `pos`, or None when the graph is empty.
    fn nearest_node(&self, pos: Vec3) -> Option<u32> {
        let mut best: Option<(f32, u32)> = None;
        for (i, n) in self.nodes.iter().enumerate() {
            let d = n.pos.distance_squared(pos);
            if best.map_or(true, |(bd, _)| d < bd) {
                best = Some((d, i as u32));
            }
        }
        best.map(|(_, id)| id)
    }

    /// A* from `start` to `goal`, cost = distance amplified by node danger,
    /// longjump edges skipped unless `allow_longjump`.
    fn astar(&self, start: u32, goal: u32, allow_longjump: bool, now: f32) -> Option<Vec<u32>> {
        if start == goal {
            return Some(vec![start, goal]);
        }
        let mut dist: HashMap<u32, f32> = HashMap::new();
        let mut came: HashMap<u32, u32> = HashMap::new();
        let h = |n: u32| {
            self.nodes[n as usize]
                .pos
                .distance(self.nodes[goal as usize].pos)
        };
        let mut open: BinaryHeap<(std::cmp::Reverse<Key>, u32)> = BinaryHeap::new();
        dist.insert(start, 0.0);
        open.push((std::cmp::Reverse(Key(h(start))), start));
        while let Some((_, n)) = open.pop() {
            if n == goal {
                let mut path = vec![n];
                let mut cur = n;
                while let Some(&p) = came.get(&cur) {
                    path.push(p);
                    cur = p;
                }
                path.reverse();
                return Some(path);
            }
            let g = dist[&n];
            let nexts = self.adj.borrow().get(&n).cloned().unwrap_or_default();
            for &next in &nexts {
                let edges = self.edges.borrow();
                let edge = match edges.get(&(n, next)) {
                    Some(e) if allow_longjump || e.flags & FLAG_LONGJUMP == 0 => e,
                    _ => continue,
                };
                let dmul =
                    1.0 + (self.danger_at(self.nodes[next as usize].pos, now) / 25.0).min(4.0);
                let ng = g + edge.cost * dmul;
                if ng < *dist.get(&next).unwrap_or(&f32::INFINITY) {
                    dist.insert(next, ng);
                    came.insert(next, n);
                    open.push((std::cmp::Reverse(Key(ng + h(next))), next));
                }
            }
        }
        None
    }

    /// Number of navpoints in the graph.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// True when no navpoints have been learned.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Save the graph as line-based text. Atomic: written to `path.tmp`, then
    /// renamed over the target so a crash mid-save cannot corrupt the file.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        // Atomic: write a temp file, flush it, then rename over the target —
        // a crash mid-save leaves the previous graph intact.
        let mut tmp = path.as_os_str().to_os_string();
        tmp.push(".tmp");
        let tmp = PathBuf::from(tmp);
        {
            let f = std::fs::File::create(&tmp)?;
            let mut w = BufWriter::new(f);
            writeln!(w, "PVG1")?;
            for (id, n) in self.nodes.iter().enumerate() {
                writeln!(
                    w,
                    "N {} {:.1} {:.1} {:.1} {} {:.2}",
                    id, n.pos.x, n.pos.y, n.pos.z, n.seen, n.last_visit
                )?;
            }
            for ((a, b), e) in self.edges.borrow().iter() {
                writeln!(w, "E {} {} {:.1} {}", a, b, e.cost, e.flags)?;
            }
            w.flush()?;
        }
        std::fs::rename(&tmp, path)
    }

    /// Load a graph. Malformed, truncated or corrupted records are skipped;
    /// as long as the header survives, the rest of the graph loads.
    pub fn load(path: &Path) -> io::Result<Graph> {
        let meta = std::fs::metadata(path)?;
        if meta.len() > MAX_FILE_SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "graph file too large",
            ));
        }
        let f = std::fs::File::open(path)?;
        let mut g = Graph::default();
        let mut header_ok = false;
        for line in std::io::BufReader::new(f).lines() {
            let line = line?;
            let mut it = line.split_whitespace();
            match it.next() {
                Some("PVG1") => header_ok = true,
                Some("N") => {
                    let (Some(x), Some(y), Some(z)) = (it.next(), it.next(), it.next()) else {
                        continue;
                    };
                    let Ok(x) = x.parse::<f32>() else { continue };
                    let Ok(y) = y.parse::<f32>() else { continue };
                    let Ok(z) = z.parse::<f32>() else { continue };
                    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                        continue;
                    }
                    let seen = it.next().and_then(|s| s.parse().ok()).unwrap_or(1);
                    let last = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                    let id = g.nodes.len() as u32;
                    g.nodes.push(Node {
                        pos: Vec3::new(x, y, z),
                        seen,
                        last_visit: last,
                    });
                    g.index.insert(cell(g.nodes[id as usize].pos), id);
                }
                Some("E") => {
                    let (Some(a), Some(b)) = (it.next(), it.next()) else {
                        continue;
                    };
                    let (Ok(a), Ok(b)) = (a.parse::<u32>(), b.parse::<u32>()) else {
                        continue;
                    };
                    let Ok(cost) = it.next().unwrap_or("").parse::<f32>() else {
                        continue;
                    };
                    if !cost.is_finite()
                        || a >= g.nodes.len() as u32
                        || b >= g.nodes.len() as u32
                        || a == b
                    {
                        continue;
                    }
                    let flags = it.next().and_then(|s| s.parse().ok()).unwrap_or(0);
                    g.edges.borrow_mut().insert(
                        (a, b),
                        Edge {
                            cost,
                            flags: flags & FLAG_LONGJUMP,
                        },
                    );
                    g.adj.borrow_mut().entry(a).or_default().push(b);
                }
                _ => {} // unknown or corrupt line: skip (danger is match-local)
            }
        }
        if !header_ok {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "missing PVG1 header",
            ));
        }
        Ok(g)
    }
}

/// Per-bot navigation state: current route, stuck detection, exploration.
#[derive(Default)]
pub struct Route {
    path: Vec<u32>,
    idx: usize,
    last_pos: Vec3,
    stuck_since: Option<f32>,
    stuck_count: u32,
    /// Deterministic xorshift for exploration direction selection.
    rng: u64,
    has_pos: bool,
    /// Persistent roam heading for `goal = None`, so exploration keeps its
    /// direction across frames instead of re-rolling every call.
    heading: Vec3,
    /// Midpoints of recent explore waypoints: directions leading back to
    /// these are penalized so the bot does not orbit its own trail.
    trail: Vec<Vec3>,
    /// Time of the last A* run; recomputation is throttled to 5/s.
    last_astar: Option<f32>,
    /// Total A* runs (test observability for the throttle).
    astar_calls: u32,
}

impl Route {
    fn rnd(&mut self) -> u32 {
        // xorshift64*
        let mut x = self.rng;
        if x == 0 {
            x = 0x9E3779B97F4A7C15;
        }
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        ((x.wrapping_mul(0x2545F4914F6CDD1D)) >> 32) as u32
    }

    fn clear_path(&mut self) {
        self.path.clear();
        self.idx = 0;
    }

    /// Trace-based exploration used when the graph has nothing useful.
    /// Scores 16 candidate directions around the preferred heading by free
    /// trace length, head-level clearance, progress toward the goal and
    /// distance from our own recent trail, and commits to the best one —
    /// even when nothing is fully clear, so we never just push 32 units
    /// into a wall.
    fn explore(
        &mut self,
        pos: Vec3,
        goal: Option<Vec3>,
        longjump: bool,
        geo: &impl Geometry,
    ) -> Vec3 {
        let max_dist = if longjump {
            EXPLORE_LJ_DIST
        } else {
            EXPLORE_DIST
        };
        let mut base = match goal {
            Some(g) => {
                let d = g - pos;
                Vec3::new(d.x, d.y, 0.0)
            }
            None => {
                let h = self.heading;
                if h.length_squared() > 0.5 {
                    h
                } else {
                    let a = (self.rnd() % 360) as f32 * std::f32::consts::TAU / 360.0;
                    let d = Vec3::new(a.cos(), a.sin(), 0.0);
                    self.heading = d;
                    d
                }
            }
        };
        if base.length_squared() < 1.0 {
            base = Vec3::X;
        }
        base = base.normalize();
        let mut best: Option<(f32, Vec3, f32)> = None; // (score, dir, fraction)
        for step in 0..16u32 {
            let ang = (step as f32) * 22.5f32.to_radians() * if step % 2 == 1 { -1.0 } else { 1.0 };
            // f32::sin_cos returns (sin, cos): bind (s, c), not (c, s),
            // or every candidate direction is rotated by 90 degrees.
            let (s, c) = ang.sin_cos();
            let dir = Vec3::new(base.x * c - base.y * s, base.x * s + base.y * c, 0.0).normalize();
            let t = geo.hull(pos, pos + dir * max_dist, false);
            if t.fraction < 0.15 {
                continue; // solid wall right ahead
            }
            let mut score = t.fraction;
            // A blocked head-level probe (low ceiling, doorway top) makes the
            // far half of the run unreliable: downscore, don't reject.
            let head = pos + Vec3::new(0.0, 0.0, HEAD_PROBE_Z);
            if geo
                .trace(head, t.end + Vec3::new(0.0, 0.0, HEAD_PROBE_Z))
                .fraction
                < CONNECT_FRACTION
            {
                score *= 0.4;
            }
            if let Some(g) = goal {
                let d = g - pos;
                let toward = Vec3::new(d.x, d.y, 0.0);
                if toward.length_squared() > 1.0 {
                    score *= 1.0 + 0.5 * dir.dot(toward.normalize()).max(0.0);
                }
            }
            // Penalize directions leading back to recently visited spots.
            for &tp in &self.trail {
                let away = tp - pos;
                let flat = Vec3::new(away.x, away.y, 0.0);
                if flat.length_squared() < max_dist * max_dist && dir.dot(flat.normalize()) > 0.3 {
                    score *= 0.3;
                }
            }
            if best.map_or(true, |(bs, _, _)| score > bs) {
                best = Some((score, dir, t.fraction));
            }
        }
        let Some((_, dir, frac)) = best else {
            return pos + base * 32.0; // everything solid right ahead
        };
        if goal.is_none() {
            self.heading = dir;
        }
        if self.trail.len() >= TRAIL_LEN {
            self.trail.remove(0);
        }
        self.trail.push(pos);
        if frac >= CONNECT_FRACTION {
            pos + dir * max_dist
        } else {
            // Commit to the most open direction for as far as it goes.
            pos + dir * (max_dist * frac - 24.0).max(48.0)
        }
    }

    /// Decide where to walk next: a world-space point. `goal = None` selects
    /// roaming (rotation between the least-recently-visited nodes). Detects
    /// stuck states and reacts by dropping the current edge and sidestepping.
    /// Falls back to trace exploration when the graph is empty or unusable.
    pub fn steer(
        &mut self,
        graph: &Graph,
        pos: Vec3,
        goal: Option<Vec3>,
        longjump: bool,
        now: f32,
        geo: &impl Geometry,
    ) -> Vec3 {
        if !self.has_pos {
            self.has_pos = true;
            self.last_pos = pos;
        }

        // Stuck detection: little movement over STUCK_TIME seconds.
        if pos.distance_squared(self.last_pos) >= STUCK_MOVE_SQ {
            self.last_pos = pos;
            self.stuck_since = None;
        } else if let Some(t) = self.stuck_since {
            if now - t >= STUCK_TIME {
                self.stuck_since = None;
                self.stuck_count = self.stuck_count.saturating_add(1);
                // Drop the edge to the waypoint we failed to reach.
                if let Some(&wp) = self.path.get(self.idx) {
                    if let Some(cur) = graph.node_at(pos) {
                        graph.remove_edge(cur, wp);
                    }
                }
                self.clear_path();
                self.heading = Vec3::ZERO;
                self.rng = self.rng.wrapping_add(0x1234_5678_9ABC_DEF1);
                return self.explore(pos, goal, longjump, geo);
            }
        } else {
            self.stuck_since = Some(now);
        }

        if graph.is_empty() {
            return self.explore(pos, goal, longjump, geo);
        }

        if self.path.is_empty() {
            // A* is expensive: run it at most 5 times per second. Between
            // runs keep exploring in the last heading instead of losing
            // direction.
            if self
                .last_astar
                .map_or(false, |t| now - t < ASTAR_MIN_INTERVAL)
            {
                return self.explore(pos, goal, longjump, geo);
            }
            self.last_astar = Some(now);
            self.astar_calls += 1;
            let Some(start) = graph.nearest_node(pos) else {
                return self.explore(pos, goal, longjump, geo);
            };
            let target = match goal {
                Some(g) => match graph.nearest_node(g) {
                    Some(t) => t,
                    None => return self.explore(pos, goal, longjump, geo),
                },
                None => match graph.roaming_node(start, now) {
                    Some(t) => t,
                    None => return self.explore(pos, goal, longjump, geo),
                },
            };
            if start == target {
                // One node only (likely the bot's own spot): nothing to route,
                // explore instead of steering into the bot's own position.
                self.clear_path();
                return self.explore(pos, goal, longjump, geo);
            }
            match graph.astar(start, target, longjump, now) {
                Some(p) => {
                    self.path = p;
                    self.idx = 0;
                }
                None => return self.explore(pos, goal, longjump, geo),
            }
        }

        // Advance past waypoints already reached.
        while self.idx < self.path.len() {
            let wp = self.path[self.idx];
            if graph.nodes[wp as usize].pos.distance_squared(pos) <= WAYPOINT_REACH_SQ {
                self.idx += 1;
            } else {
                break;
            }
        }
        if self.idx >= self.path.len() {
            self.clear_path();
            // Direct run at the goal when the route is done.
            return match goal {
                Some(g) if geo.hull(pos, g, false).fraction >= 0.95 && !geo.hazardous(g) => g,
                _ => self.explore(pos, goal, longjump, geo),
            };
        }
        graph.nodes[self.path[self.idx] as usize].pos
    }
}

impl Graph {
    /// Least-recently-visited node other than `exclude`, skipping recently
    /// damaged spots; used for roaming when there is no goal.
    fn roaming_node(&self, exclude: u32, now: f32) -> Option<u32> {
        let mut best: Option<(f32, u32)> = None;
        for (i, n) in self.nodes.iter().enumerate() {
            let id = i as u32;
            if id == exclude || self.danger_at(n.pos, now) > 25.0 {
                continue;
            }
            if best.map_or(true, |(t, _)| n.last_visit < t) {
                best = Some((n.last_visit, id));
            }
        }
        best.map(|(_, id)| id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::Trace;

    /// Open geometry: everything walkable, no hazards.
    struct Flat;
    impl Geometry for Flat {
        fn trace(&self, _from: Vec3, to: Vec3) -> Trace {
            Trace {
                fraction: 1.0,
                end: to,
                normal: Vec3::Z,
                start_solid: false,
                all_solid: false,
                hit: 0,
            }
        }
        fn hull(&self, _from: Vec3, to: Vec3, _duck: bool) -> Trace {
            Trace {
                fraction: 1.0,
                end: to,
                normal: Vec3::Z,
                start_solid: false,
                all_solid: false,
                hit: 0,
            }
        }
        fn hazardous(&self, point: Vec3) -> bool {
            point.z < -50.0
        }
    }

    /// A vertical wall at x = W blocking every crossing segment.
    struct Wall(f32);
    impl Geometry for Wall {
        fn trace(&self, from: Vec3, to: Vec3) -> Trace {
            self.hull(from, to, false)
        }
        fn hull(&self, from: Vec3, to: Vec3, _duck: bool) -> Trace {
            if (from.x < self.0) != (to.x < self.0) {
                let t = (self.0 - from.x) / (to.x - from.x);
                Trace {
                    fraction: t,
                    end: from + (to - from) * t,
                    normal: Vec3::X,
                    start_solid: false,
                    all_solid: false,
                    hit: 1,
                }
            } else {
                Flat.hull(from, to, false)
            }
        }
        fn hazardous(&self, point: Vec3) -> bool {
            Flat.hazardous(point)
        }
    }

    fn walk(g: &mut Graph, slot: i32, t0: f32, points: &[Vec3], geo: &impl Geometry) {
        for (i, p) in points.iter().enumerate() {
            g.observe(slot, *p, true, t0 + i as f32, geo);
        }
    }

    #[test]
    fn observes_nodes_and_bidirectional_edges() {
        let mut g = Graph::default();
        let a = Vec3::ZERO;
        let b = Vec3::new(100.0, 0.0, 0.0);
        walk(&mut g, 1, 0.0, &[a, b], &Flat);
        walk(&mut g, 2, 0.0, &[b, a], &Flat);
        assert_eq!(g.len(), 2);
        assert!(g.edges.borrow().contains_key(&(0, 1)) && g.edges.borrow().contains_key(&(1, 0)));
    }

    #[test]
    fn longjump_flag_on_wide_gaps() {
        let mut g = Graph::default();
        walk(
            &mut g,
            1,
            0.0,
            &[Vec3::ZERO, Vec3::new(200.0, 0.0, 0.0)],
            &Flat,
        );
        assert_eq!(
            g.edges.borrow()[&(0, 1)].flags & FLAG_LONGJUMP,
            FLAG_LONGJUMP
        );
        let mut g2 = Graph::default();
        walk(
            &mut g2,
            1,
            0.0,
            &[Vec3::ZERO, Vec3::new(100.0, 0.0, 0.0)],
            &Flat,
        );
        assert_eq!(g2.edges.borrow()[&(0, 1)].flags, 0);
    }

    #[test]
    fn blocked_connection_is_not_added() {
        let mut g = Graph::default();
        walk(
            &mut g,
            1,
            0.0,
            &[Vec3::new(0.0, 0.0, 0.0), Vec3::new(200.0, 0.0, 0.0)],
            &Wall(100.0),
        );
        assert_eq!(g.len(), 2, "both spots are observed");
        assert!(g.edges.borrow().is_empty(), "no edge across the wall");
    }

    #[test]
    fn stale_edge_removed_on_blocked_transition() {
        let mut g = Graph::default();
        walk(
            &mut g,
            1,
            0.0,
            &[Vec3::ZERO, Vec3::new(100.0, 0.0, 0.0)],
            &Flat,
        );
        assert!(g.edges.borrow().contains_key(&(0, 1)));
        // Same slot walks back, but now a wall blocks the way.
        walk(
            &mut g,
            1,
            2.0,
            &[Vec3::new(100.0, 0.0, 0.0), Vec3::ZERO],
            &Wall(50.0),
        );
        assert!(!g.edges.borrow().contains_key(&(0, 1)));
    }

    #[test]
    fn a_star_avoids_danger() {
        let mut g = Graph::default();
        // Two branches to the goal B: the direct one through the dangerous
        // node M, and a longer safe detour through C.
        let a = Vec3::new(0.0, 0.0, 0.0);
        let m = Vec3::new(100.0, 0.0, 0.0);
        let b = Vec3::new(200.0, 0.0, 0.0);
        let c = Vec3::new(100.0, 100.0, 0.0);
        walk(&mut g, 1, 0.0, &[a, m, b], &Flat);
        walk(&mut g, 2, 3.0, &[a, c], &Flat);
        walk(&mut g, 2, 5.0, &[c, b], &Flat);
        g.danger(m, 100.0, 0.0);
        let path = g.astar(0, 2, false, 0.5).unwrap();
        assert_eq!(path, vec![0, 3, 2], "detour through the safe node");
    }

    #[test]
    fn longjump_edges_skipped_when_not_allowed() {
        let mut g = Graph::default();
        walk(
            &mut g,
            1,
            0.0,
            &[Vec3::new(0.0, 0.0, 0.0), Vec3::new(200.0, 0.0, 0.0)],
            &Flat,
        );
        assert!(g.astar(0, 1, false, 0.0).is_none());
        assert!(g.astar(0, 1, true, 0.0).is_some());
    }

    #[test]
    fn steer_follows_route_and_rotates_without_goal() {
        let mut g = Graph::default();
        // 100-unit gaps: no longjump flag, so the graph built from the bot's
        // own walk history is usable by steer (longjump = false).
        walk(
            &mut g,
            1,
            0.0,
            &[Vec3::new(0.0, 0.0, 0.0), Vec3::new(100.0, 0.0, 0.0)],
            &Flat,
        );
        let mut r = Route::default();
        let mut now = 0.0;
        let mut wpt = r.steer(
            &g,
            Vec3::ZERO,
            Some(Vec3::new(100.0, 0.0, 0.0)),
            false,
            now,
            &Flat,
        );
        assert!(wpt.x > 0.0, "first steer heads toward the route");
        assert!(
            wpt.distance(Vec3::ZERO) > 1.0,
            "actively moves even when the graph is its own walk history"
        );
        // Walk the route to completion. Once the goal node is reached there
        // is nothing left to route, so steer may roam/explore again — but it
        // must have actively delivered the bot to the goal first.
        let goal = Vec3::new(100.0, 0.0, 0.0);
        let mut reached = false;
        for _ in 0..10 {
            now += 0.2;
            wpt = r.steer(&g, wpt, Some(goal), false, now, &Flat);
            reached |= wpt.distance(goal) < 40.0;
        }
        assert!(reached, "route completes at the goal");
        // Reached the end: no goal now, must return a finite roam point.
        let roam = r.steer(
            &g,
            Vec3::new(200.0, 0.0, 0.0),
            None,
            false,
            now + 1.0,
            &Flat,
        );
        assert!(roam.is_finite());
    }

    #[test]
    fn steer_reacts_to_stuck_by_changing_target() {
        let mut g = Graph::default();
        walk(
            &mut g,
            1,
            0.0,
            &[Vec3::ZERO, Vec3::new(150.0, 0.0, 0.0)],
            &Flat,
        );
        let mut r = Route::default();
        let mut now = 0.0;
        r.steer(
            &g,
            Vec3::ZERO,
            Some(Vec3::new(150.0, 0.0, 0.0)),
            false,
            now,
            &Flat,
        );
        // Stand still long enough to trip stuck detection: no movement between calls.
        now += STUCK_TIME + 0.1;
        r.steer(
            &g,
            Vec3::ZERO,
            Some(Vec3::new(150.0, 0.0, 0.0)),
            false,
            now,
            &Flat,
        );
        now += STUCK_TIME;
        let after = r.steer(
            &g,
            Vec3::ZERO,
            Some(Vec3::new(150.0, 0.0, 0.0)),
            false,
            now,
            &Flat,
        );
        assert!(after.is_finite());
        // The stuck reaction removed the broken edge to the unreachable waypoint.
        assert!(!g.edges.borrow().contains_key(&(0, 1)));
    }

    #[test]
    fn empty_graph_falls_back_to_exploration() {
        let g = Graph::default();
        let mut r = Route::default();
        let p = r.steer(
            &g,
            Vec3::ZERO,
            Some(Vec3::new(300.0, 0.0, 0.0)),
            false,
            0.0,
            &Flat,
        );
        assert!(p.is_finite());
        assert!(p.x > 0.0, "explores toward the goal when possible");
        let p2 = r.steer(&g, Vec3::ZERO, None, false, 0.5, &Flat);
        assert!(p2.is_finite() && p2.length() > 1.0);
    }

    #[test]
    fn exploration_slides_along_walls() {
        let g = Graph::default();
        let mut r = Route::default();
        let p = r.steer(
            &g,
            Vec3::ZERO,
            Some(Vec3::new(300.0, 0.0, 0.0)),
            false,
            0.0,
            &Wall(100.0),
        );
        assert!(p.is_finite(), "always returns a walkable-ish point");
    }

    #[test]
    fn save_load_roundtrip_and_corruption_tolerant() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("pvg_test_{}.nav", std::process::id()));

        let mut g = Graph::default();
        walk(
            &mut g,
            1,
            0.0,
            &[
                Vec3::ZERO,
                Vec3::new(200.0, 0.0, 0.0),
                Vec3::new(200.0, 150.0, 0.0),
            ],
            &Flat,
        );
        g.danger(Vec3::new(200.0, 0.0, 0.0), 40.0, 3.0);
        g.save(&path).unwrap();
        let g2 = Graph::load(&path).unwrap();
        assert_eq!(g2.len(), 3);
        assert_eq!(g2.edges.borrow().len(), g.edges.borrow().len());
        // Damage memory is match-local: never persisted, always empty on load.
        assert_eq!(g2.danger_at(Vec3::new(200.0, 0.0, 0.0), 3.0), 0.0);
        let _ = std::fs::remove_file(&path);

        // Corrupted: garbage tail and a chopped middle line must still load.
        let mut g = Graph::default();
        walk(
            &mut g,
            1,
            0.0,
            &[Vec3::ZERO, Vec3::new(100.0, 0.0, 0.0)],
            &Flat,
        );
        g.save(&path).unwrap();
        let good = std::fs::read_to_string(&path).unwrap();
        let mut broken = good.replace("E 0 1", "E ? ?"); // corrupt the edge line
        broken.push_str("N not numbers at all\nGARBAGE\n");
        std::fs::write(&path, &broken).unwrap();
        let g2 = Graph::load(&path).unwrap();
        assert_eq!(g2.len(), 2, "nodes survive a corrupt edge line");
        assert!(g2.edges.borrow().is_empty(), "corrupt edge dropped");
        let _ = std::fs::remove_file(&path);

        // Missing header -> error.
        std::fs::write(&path, "N 1.0 2.0 3.0 1 0\n").unwrap();
        assert!(Graph::load(&path).is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn teleports_create_no_edges() {
        let mut g = Graph::default();
        // Death at one spot, respawn far away a second later: both spots are
        // observed, but the impossible speed means no edge between them.
        walk(
            &mut g,
            3,
            0.0,
            &[Vec3::new(400.0, 0.0, 0.0), Vec3::new(1200.0, 0.0, 0.0)],
            &Flat,
        );
        assert_eq!(g.len(), 2);
        assert!(g.edges.borrow().is_empty());
    }

    #[test]
    fn single_node_graph_explores_instead_of_steering_into_itself() {
        let mut g = Graph::default();
        walk(&mut g, 1, 0.0, &[Vec3::ZERO], &Flat);
        let mut r = Route::default();
        let p = r.steer(
            &g,
            Vec3::ZERO,
            Some(Vec3::new(300.0, 0.0, 0.0)),
            false,
            0.0,
            &Flat,
        );
        assert!(p.is_finite());
        assert!(p.x > 100.0, "explores toward the goal, not its own node");
        let roam = r.steer(&g, Vec3::ZERO, None, false, 0.5, &Flat);
        assert!(roam.is_finite() && roam.length() > 1.0);
    }

    #[test]
    fn forget_clears_slot_tracking() {
        let mut g = Graph::default();
        walk(&mut g, 5, 0.0, &[Vec3::ZERO], &Flat);
        g.forget(5);
        assert!(!g.slots.contains_key(&5));
    }

    #[test]
    fn explore_picks_open_direction_not_the_wall() {
        let g = Graph::default();
        let mut r = Route::default();
        let p = r.steer(
            &g,
            Vec3::ZERO,
            Some(Vec3::new(300.0, 0.0, 0.0)),
            false,
            0.0,
            &Wall(100.0),
        );
        assert!(p.is_finite());
        // The waypoint must not sit right against the wall (the old 32-unit
        // nudge into x=100) — it should travel along the open span.
        assert!(p.length() > 150.0, "long wall slide, got {p}");
        assert!(p.x < 100.0, "does not try to push through the wall: {p}");
    }

    #[test]
    fn explore_gives_long_runs_when_longjump_allowed() {
        let g = Graph::default();
        let mut r = Route::default();
        let p = r.steer(&g, Vec3::ZERO, None, true, 0.0, &Flat);
        assert!(
            p.length() > 350.0,
            "LJ exploration beats the longjump threshold, got {}",
            p.length()
        );
        let mut r2 = Route::default();
        let p2 = r2.steer(&g, Vec3::ZERO, None, false, 0.0, &Flat);
        assert!(
            p2.length() < 350.0,
            "normal exploration stays at walk reach, got {}",
            p2.length()
        );
    }

    #[test]
    fn exploration_does_not_eternally_retrace() {
        let g = Graph::default();
        let mut r = Route::default();
        let mut now = 0.0;
        let mut pos = Vec3::ZERO;
        let mut prev_dir = Vec3::ZERO;
        for _ in 0..12 {
            now += 0.3;
            let wpt = r.steer(&g, pos, None, false, now, &Flat);
            let dir = (wpt - pos).normalize();
            if prev_dir.length_squared() > 0.5 {
                assert!(
                    dir.dot(prev_dir) > -0.5,
                    "exploration doubled straight back: {dir} after {prev_dir}"
                );
            }
            prev_dir = dir;
            pos = wpt;
        }
    }

    #[test]
    fn astar_is_throttled_but_direction_kept() {
        let mut g = Graph::default();
        // Single-node graph: every call fails to build a route (the only
        // node is the bot's own spot), so each one wants a fresh A* — which
        // must stay capped at 5/s.
        walk(&mut g, 1, 0.0, &[Vec3::ZERO], &Flat);
        let mut r = Route::default();
        let goal = Some(Vec3::new(300.0, 0.0, 0.0));
        let mut now = 0.0;
        for i in 0..40 {
            now += 0.05; // 2s -> at most ~10 A* runs
            let p = r.steer(&g, Vec3::ZERO, goal, false, now, &Flat);
            assert!(p.is_finite(), "direction kept between A* runs at step {i}");
        }
        assert!(
            r.astar_calls <= 11,
            "A* recompute capped at 5/s, ran {} times in 2s",
            r.astar_calls
        );
    }
}
