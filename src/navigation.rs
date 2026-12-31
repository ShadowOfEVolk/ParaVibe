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
//!   roams the least-visited frontier nodes, keeping a committed target and
//!   continuing the current heading (no purposeless U-turns); stuck bots drop
//!   the blocking edge and sidestep; an empty/unusable graph falls back to
//!   trace exploration. `route.steer_with_experience(..., &experience)`
//!   layers the bot's persistent personal danger onto route costs and roam
//!   target choice; plain `steer` routes without it.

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
/// Nodes visited within this window are skipped when picking a roam target.
const ROAM_FRESH_VISIT: f32 = 8.0;
/// Clear line of sight up to this distance means walk straight at the goal.
const DIRECT_GOAL_DIST: f32 = 240.0;
/// Goal moves farther than this (or Some<->None): cached path is stale.
const GOAL_CHANGE_DIST: f32 = 96.0;
/// Seconds without closing in on the current waypoint before dropping the path.
const WP_STALL_TIME: f32 = 2.0;
/// Height of the head-level clearance probe above the feet trace.
const HEAD_PROBE_Z: f32 = 48.0;
/// Orbit detection: actively moving but confined within this radius of the
/// anchor for ORBIT_TIME seconds means we are circling.
const ORBIT_RADIUS_SQ: f32 = 180.0 * 180.0;
const ORBIT_TIME: f32 = 4.0;
/// Seconds to ignore the local goal after an orbit escape, so the fresh
/// heading gets us out of the loop before the goal pulls us back in.
const ORBIT_ESCAPE_TIME: f32 = 3.0;
/// Chosen explore waypoints stay pinned this long while the way is clear:
/// re-tracing every frame makes direction flip-flop when rays or A* jump.
const PIN_TIME: f32 = 0.5;
/// Getting this close to the pinned waypoint counts as arrival: pick fresh.
const PIN_REACH_SQ: f32 = 48.0 * 48.0;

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
        let mut adj = self.adj.borrow_mut();
        let list = adj.entry(from).or_default();
        if !list.contains(&to) {
            list.push(to);
        }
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
            let p = (s.node, s.pos, s.time);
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
            Some((prev, prev_pos, prev_t)) => {
                let dt = now - prev_t;
                if prev != node && dt > 0.0 && dt < 10.0 {
                    // Reject teleports (death -> respawn, spawn jumps) using
                    // the slot's actual consecutive positions: node centers
                    // can sit 24+ units apart from a single small step, which
                    // misread one frame of walking as teleport speed. Only
                    // upward speed is capped, so tall drops still connect.
                    let mv = pos - prev_pos;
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
    #[cfg(test)]
    fn astar(&self, start: u32, goal: u32, allow_longjump: bool, now: f32) -> Option<Vec<u32>> {
        self.astar_with(start, goal, allow_longjump, now, None)
    }

    /// A* with an optional personal danger map layered onto the transient
    /// graph danger: both scale edge cost the same way (capped each).
    fn astar_with(
        &self,
        start: u32,
        goal: u32,
        allow_longjump: bool,
        now: f32,
        xp: Option<&crate::experience::Experience>,
    ) -> Option<Vec<u32>> {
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
                let p = self.nodes[next as usize].pos;
                let personal = xp.map_or(0.0, |x| x.danger(p));
                let dmul =
                    1.0 + (self.danger_at(p, now) / 25.0).min(4.0) + (personal / 25.0).min(4.0);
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

    /// Number of verified edges (server diagnostics).
    pub fn edge_count(&self) -> usize {
        self.edges.borrow().len()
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
                    let mut adj = g.adj.borrow_mut();
                    let list = adj.entry(a).or_default();
                    if !list.contains(&b) {
                        list.push(b);
                    }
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
    /// Goal the cached path was computed for.
    last_goal: Option<Vec3>,
    /// Stall tracking toward the current waypoint (`progress_best < 0` = unset).
    progress_wp: u32,
    progress_best: f32,
    progress_since: f32,
    /// Position we last left the ORBIT_RADIUS bubble from; circling watch.
    anchor: Vec3,
    anchor_since: f32,
    /// Until this time the local goal is ignored: free roam out of a loop.
    ignore_goal_until: f32,
    /// Latched explore waypoint (see PIN_TIME) and its explore reach.
    pinned: Option<Vec3>,
    pinned_until: f32,
    pinned_dist: f32,
    /// Committed roam target node: kept until reached or stale, so free
    /// exploration does not re-plan a new course at every junction.
    roam_target: Option<u32>,
    /// Node A* could not reach: skipped when picking the next roam target.
    roam_skip: Option<u32>,
    /// Smoothed recent movement direction (flat): prefer continuing forward.
    momentum: Vec3,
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
        self.pinned = None;
        self.roam_target = None;
    }

    /// Latch an explore waypoint for PIN_TIME so steering stops dithering.
    fn pin(&mut self, wp: Vec3, max_dist: f32, now: f32) {
        self.pinned = Some(wp);
        self.pinned_until = now + PIN_TIME;
        self.pinned_dist = max_dist;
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
        now: f32,
        geo: &impl Geometry,
    ) -> Vec3 {
        let max_dist = if longjump {
            EXPLORE_LJ_DIST
        } else {
            EXPLORE_DIST
        };
        // Keep the chosen waypoint for a short window instead of re-tracing
        // 16 rays every frame.
        if let Some(p) = self.pinned {
            if now < self.pinned_until
                && self.pinned_dist == max_dist
                && pos.distance_squared(p) > PIN_REACH_SQ
                && geo.hull(pos, p, false).fraction >= CONNECT_FRACTION
            {
                return p;
            }
            self.pinned = None;
        }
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
        if base.length_squared() < 1e-6 {
            base = Vec3::X;
        }
        base = base.normalize();
        // Free roam with a committed heading: straight ahead still clear ->
        // keep going instead of rescoring all candidates every frame.
        if goal.is_none() && self.heading.length_squared() > 0.5 {
            let t = geo.hull(pos, pos + base * max_dist, false);
            if t.fraction >= CONNECT_FRACTION {
                let wp = pos + base * max_dist;
                self.pin(wp, max_dist, now);
                return wp;
            }
        }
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
            let wp = pos + base * 32.0; // everything solid right ahead
            self.pin(wp, max_dist, now);
            return wp;
        };
        if goal.is_none() {
            self.heading = dir;
        }
        if self.trail.len() >= TRAIL_LEN {
            self.trail.remove(0);
        }
        self.trail.push(pos);
        let wp = if frac >= CONNECT_FRACTION {
            pos + dir * max_dist
        } else {
            // Commit to the most open direction for as far as it goes.
            pos + dir * (max_dist * frac - 24.0).max(48.0)
        };
        self.pin(wp, max_dist, now);
        wp
    }

    /// Decide where to walk next: a world-space point. `goal = None` selects
    /// roaming (rotation between the least-recently-visited nodes). Detects
    /// stuck states and reacts by dropping the current edge and sidestepping.
    /// Falls back to trace exploration when the graph is empty or unusable.
    #[cfg(test)]
    pub fn steer(
        &mut self,
        graph: &Graph,
        pos: Vec3,
        goal: Option<Vec3>,
        longjump: bool,
        now: f32,
        geo: &impl Geometry,
    ) -> Vec3 {
        let xp = crate::experience::Experience::default();
        self.steer_with_experience(graph, pos, goal, longjump, now, geo, &xp)
    }

    /// Like `steer`, but routes with the bot's persistent personal experience:
    /// individually dangerous spots amplify edge cost and safe detours win
    /// over personally hazardous shortcuts.
    pub fn steer_with_experience(
        &mut self,
        graph: &Graph,
        pos: Vec3,
        goal: Option<Vec3>,
        longjump: bool,
        now: f32,
        geo: &impl Geometry,
        experience: &crate::experience::Experience,
    ) -> Vec3 {
        if !self.has_pos {
            self.has_pos = true;
            self.last_pos = pos;
            self.anchor = pos;
            self.anchor_since = now;
        }

        if let Some(g) = goal.filter(|g| g.distance_squared(pos) < 16.0 * 16.0) {
            self.anchor = pos;
            self.anchor_since = now;
            self.stuck_since = None;
            self.clear_path();
            return g;
        }
        let moved_sq = pos.distance_squared(self.last_pos);
        // Smoothed movement heading, used to prefer forward continuation and
        // avoid purposeless U-turns when the current leg ends.
        let step = pos - self.last_pos;
        let flat_step = Vec3::new(step.x, step.y, 0.0);
        if flat_step.length_squared() > 1.0 {
            let d = flat_step.normalize();
            self.momentum = if self.momentum.length_squared() > 0.5 {
                (self.momentum * 0.7 + d * 0.3).normalize()
            } else {
                d
            };
        }
        // Stuck detection: little movement over STUCK_TIME seconds.
        if moved_sq >= STUCK_MOVE_SQ {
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
                return self.explore(pos, goal, longjump, now, geo);
            }
        } else {
            self.stuck_since = Some(now);
        }

        // A moved or appearing/vanishing goal invalidates the cached path.
        let goal_changed = match (self.last_goal, goal) {
            (Some(a), Some(b)) => a.distance_squared(b) > GOAL_CHANGE_DIST * GOAL_CHANGE_DIST,
            (None, None) => false,
            _ => true,
        };
        if goal_changed {
            self.clear_path();
        }
        self.last_goal = goal;

        // Orbit escape: while ignoring the local goal, roam freely so a
        // fresh heading carries us out of the loop.
        if now < self.ignore_goal_until {
            return self.explore(pos, None, longjump, now, geo);
        }
        // Circling watch: actively moving but staying within ORBIT_RADIUS of
        // the anchor for ORBIT_TIME seconds means we are going in circles.
        if moved_sq > 0.25 {
            if pos.distance_squared(self.anchor) >= ORBIT_RADIUS_SQ {
                self.anchor = pos;
                self.anchor_since = now;
            } else if now - self.anchor_since >= ORBIT_TIME {
                self.anchor_since = now;
                self.clear_path();
                self.heading = Vec3::ZERO;
                self.trail.clear();
                self.last_astar = None;
                self.ignore_goal_until = now + ORBIT_ESCAPE_TIME;
                return self.explore(pos, None, longjump, now, geo);
            }
        }

        // Safe, clear goal within reach: walk straight at it instead of
        // routing/explore overshooting around it.
        if let Some(g) = goal {
            let d = g - pos;
            let flat = Vec3::new(d.x, d.y, 0.0);
            let mid = pos + flat * 0.5;
            if flat.length_squared() <= DIRECT_GOAL_DIST * DIRECT_GOAL_DIST
                && geo.hull(pos, g, false).fraction >= 0.95
                && !geo.hazardous(g)
                && experience.danger(g) < 25.0
                && experience.danger(mid) < 25.0
            {
                self.clear_path();
                return g;
            }
        }

        // Circling detection: approaching the current waypoint but never
        // closing the last stretch counts as a stall even while moving.
        if self.idx < self.path.len() {
            let wp = self.path[self.idx];
            let d = graph.nodes[wp as usize].pos.distance(pos);
            if self.progress_best < 0.0 || self.progress_wp != wp {
                self.progress_wp = wp;
                self.progress_best = d;
                self.progress_since = now;
            } else if d < self.progress_best - 1.0 {
                self.progress_best = d;
                self.progress_since = now;
            } else if now - self.progress_since >= WP_STALL_TIME {
                self.clear_path();
                // Free exploration state too, so the sidestep picks a fresh
                // direction instead of re-entering the same orbit.
                self.heading = Vec3::ZERO;
                self.trail.clear();
                self.last_astar = None;
                self.progress_best = -1.0;
                return self.explore(pos, goal, longjump, now, geo);
            }
        } else {
            self.progress_best = -1.0;
        }

        if graph.is_empty() {
            return self.explore(pos, goal, longjump, now, geo);
        }

        if self.path.is_empty() {
            // A* is expensive: run it at most 5 times per second. Between
            // runs keep exploring in the last heading instead of losing
            // direction.
            if self
                .last_astar
                .map_or(false, |t| now - t < ASTAR_MIN_INTERVAL)
            {
                return self.explore(pos, goal, longjump, now, geo);
            }
            self.last_astar = Some(now);
            self.astar_calls += 1;
            let Some(start) = graph.nearest_node(pos) else {
                return self.explore(pos, goal, longjump, now, geo);
            };
            let target = match goal {
                Some(g) => match graph.nearest_node(g) {
                    Some(t) => t,
                    None => return self.explore(pos, goal, longjump, now, geo),
                },
                None => match self.roam_node(graph, start, pos, now, experience) {
                    Some(t) => t,
                    None => return self.explore(pos, goal, longjump, now, geo),
                },
            };
            if start == target {
                // One node only (likely the bot's own spot): nothing to route,
                // explore instead of steering into the bot's own position.
                self.clear_path();
                return self.explore(pos, goal, longjump, now, geo);
            }
            match graph.astar_with(start, target, longjump, now, Some(experience)) {
                Some(p) => {
                    self.path = p;
                    self.idx = 0;
                    self.roam_skip = None;
                }
                None => {
                    // A committed roam target we cannot reach must not be
                    // re-picked every throttle window: drop and blacklist it.
                    if goal.is_none() {
                        self.roam_skip = Some(target);
                        self.roam_target = None;
                    }
                    return self.explore(pos, goal, longjump, now, geo);
                }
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
                Some(g)
                    if geo.hull(pos, g, false).fraction >= 0.95
                        && !geo.hazardous(g)
                        && experience.danger(g) < 25.0 =>
                {
                    g
                }
                _ => self.explore(pos, goal, longjump, now, geo),
            };
        }
        graph.nodes[self.path[self.idx] as usize].pos
    }
}

impl Graph {
    /// Least-recently-visited node other than `exclude`, skipping recently
    /// damaged spots; used for roaming when there is no goal.
    #[cfg(test)]
    fn roaming_node(&self, exclude: u32, now: f32) -> Option<u32> {
        self.pick_roam(exclude, now, Vec3::ZERO, Vec3::ZERO, None, None)
    }

    /// Frontier roam target: linked, stale (least-recently-visited first),
    /// not damaged in this match or personally dangerous, optionally skipping
    /// a known-unreachable node. With a direction, continuing forward is
    /// preferred and turning back is heavily penalized, so roam commits to a
    /// course instead of U-turning at every junction.
    fn pick_roam(
        &self,
        exclude: u32,
        now: f32,
        from: Vec3,
        dir: Vec3,
        xp: Option<&crate::experience::Experience>,
        skip: Option<u32>,
    ) -> Option<u32> {
        // Nodes touched by any edge; isolated spots (e.g. a stale (0,0,0)
        // node left over from an old save) are unreachable and never roam
        // targets.
        let adj = self.adj.borrow();
        let mut linked = vec![false; self.nodes.len()];
        for (&a, list) in adj.iter() {
            if (a as usize) < linked.len() {
                linked[a as usize] = true;
            }
            for &b in list {
                if (b as usize) < linked.len() {
                    linked[b as usize] = true;
                }
            }
        }
        let dir_ok = dir.length_squared() > 0.5;
        let mut best: Option<(f32, u32)> = None;
        for (i, n) in self.nodes.iter().enumerate() {
            let id = i as u32;
            let personal = xp.map_or(0.0, |x| x.danger(n.pos));
            if id == exclude
                || Some(id) == skip
                || self.danger_at(n.pos, now) + personal > 25.0
                || !linked[i]
            {
                continue;
            }
            // Fresh only within this epoch: timestamps from a future map
            // session must not count as fresh visits.
            let age = now - n.last_visit;
            if age.abs() < ROAM_FRESH_VISIT {
                continue;
            }
            let mut s = -n.last_visit;
            if dir_ok {
                let u = n.pos - from;
                let flat = Vec3::new(u.x, u.y, 0.0);
                if flat.length_squared() > 1.0 {
                    let d = flat.normalize().dot(dir);
                    if d < -0.2 {
                        s -= 1000.0;
                    } else {
                        s += 10.0 * d.max(0.0);
                    }
                }
            }
            if best.map_or(true, |(bs, _)| s > bs) {
                best = Some((s, id));
            }
        }
        best.map(|(_, id)| id)
    }
}

impl Route {
    /// Committed roam target for `goal = None`: keep the previously chosen
    /// node while it stays valid; otherwise pick a fresh frontier node that
    /// continues the current heading. The steering throttle keeps this cheap.
    fn roam_node(
        &mut self,
        graph: &Graph,
        start: u32,
        pos: Vec3,
        now: f32,
        xp: &crate::experience::Experience,
    ) -> Option<u32> {
        if let Some(t) = self.roam_target {
            let n = &graph.nodes[t as usize];
            let adj = graph.adj.borrow();
            let linked = adj.get(&t).map_or(false, |l| !l.is_empty())
                || adj.values().any(|l| l.contains(&t));
            let visited_fresh = (now - n.last_visit).abs() < ROAM_FRESH_VISIT;
            let reached = n.pos.distance_squared(pos) <= WAYPOINT_REACH_SQ;
            let dangerous = graph.danger_at(n.pos, now) + xp.danger(n.pos) > 25.0;
            if linked && !visited_fresh && !reached && !dangerous {
                return Some(t);
            }
            self.roam_target = None;
        }
        let dir = if self.momentum.length_squared() > 0.5 {
            self.momentum
        } else if self.heading.length_squared() > 0.5 {
            self.heading
        } else {
            Vec3::ZERO
        };
        let t = graph.pick_roam(start, now, pos, dir, Some(xp), self.roam_skip)?;
        self.roam_target = Some(t);
        Some(t)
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
        let goal = Vec3::X * 300.0;
        walk(&mut g, 1, 0.0, &[Vec3::ZERO, Vec3::X * 150.0, goal], &Flat);
        let mut r = Route::default();
        assert!(g.edges.borrow().contains_key(&(0, 1)));
        let mut now = 0.0;
        r.steer(&g, Vec3::ZERO, Some(goal), false, now, &Flat);
        now += STUCK_TIME + 0.1;
        r.steer(&g, Vec3::ZERO, Some(goal), false, now, &Flat);
        now += STUCK_TIME;
        let after = r.steer(&g, Vec3::ZERO, Some(goal), false, now, &Flat);
        assert!(after.is_finite());
        // The stuck reaction removed the broken edge to the unreachable waypoint.
        assert!(!g.edges.borrow().contains_key(&(0, 1)));
    }

    #[test]
    fn steer_does_not_circle_back_on_fresh_trail() {
        let mut g = Graph::default();
        // Fresh trail: nodes observed just before roaming starts.
        walk(
            &mut g,
            1,
            0.0,
            &[
                Vec3::ZERO,
                Vec3::new(100.0, 0.0, 0.0),
                Vec3::new(200.0, 0.0, 0.0),
            ],
            &Flat,
        );
        let mut r = Route::default();
        let mut pos = Vec3::new(200.0, 0.0, 0.0);
        let mut now = 0.0;
        let mut prev_dir: Option<Vec3> = None;
        for _ in 0..30 {
            now += 0.25;
            let target = r.steer(&g, pos, None, false, now, &Flat);
            assert!(target.is_finite());
            let dir = target - pos;
            assert!(dir.length_squared() > 1.0, "steer keeps the bot moving");
            let dn = dir.normalize();
            if let Some(pd) = prev_dir {
                assert!(
                    dn.dot(pd) > -0.05,
                    "turned back toward the fresh trail: dir {:?} after {:?}",
                    dn,
                    pd
                );
            }
            prev_dir = Some(dn);
            // Advance the bot along the commanded direction each tick.
            pos += dn * 40.0;
        }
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

    /// Flat geometry that counts hull traces.
    struct Probe(std::cell::Cell<usize>);
    impl Geometry for Probe {
        fn trace(&self, from: Vec3, to: Vec3) -> Trace {
            self.hull(from, to, false)
        }
        fn hull(&self, from: Vec3, to: Vec3, duck: bool) -> Trace {
            self.0.set(self.0.get() + 1);
            Flat.hull(from, to, duck)
        }
        fn hazardous(&self, point: Vec3) -> bool {
            Flat.hazardous(point)
        }
    }

    /// Clear on even hull calls, walled to a tenth of the way on odd ones:
    /// re-scoring every frame would flip-flop the chosen direction.
    struct Alternating(std::cell::Cell<usize>);
    impl Geometry for Alternating {
        fn trace(&self, from: Vec3, to: Vec3) -> Trace {
            self.hull(from, to, false)
        }
        fn hull(&self, from: Vec3, to: Vec3, _duck: bool) -> Trace {
            self.0.set(self.0.get() + 1);
            if self.0.get() % 2 == 0 {
                Flat.hull(from, to, false)
            } else {
                Trace {
                    fraction: 0.1,
                    end: from + (to - from) * 0.1,
                    normal: Vec3::X,
                    start_solid: false,
                    all_solid: false,
                    hit: 1,
                }
            }
        }
        fn hazardous(&self, point: Vec3) -> bool {
            Flat.hazardous(point)
        }
    }

    /// Solid disc (r = 20) at the origin and an outer wall at radius `r`
    /// with a gap of half-width `gap_half` centered at angle `gap_at`.
    struct Ring {
        r: f32,
        gap_at: f32,
        gap_half: f32,
    }

    /// First crossing of the circle `radius` along the segment, if any.
    fn circle_cross(from: Vec3, to: Vec3, radius: f32) -> Option<f32> {
        let d = to - from;
        let a = d.length_squared();
        if a < 1e-6 {
            return None;
        }
        let b = from.dot(d);
        let c = from.length_squared() - radius * radius;
        let disc = b * b - a * c;
        if disc < 0.0 {
            return None;
        }
        let t = if c < 0.0 {
            (-b + disc.sqrt()) / a
        } else {
            (-b - disc.sqrt()) / a
        };
        if (0.0..=1.0).contains(&t) {
            Some(t)
        } else {
            None
        }
    }

    impl Geometry for Ring {
        fn trace(&self, from: Vec3, to: Vec3) -> Trace {
            self.hull(from, to, false)
        }
        fn hull(&self, from: Vec3, to: Vec3, _duck: bool) -> Trace {
            let mut hit: Option<f32> = None;
            if let Some(t) = circle_cross(from, to, self.r) {
                let p = from + (to - from) * t;
                let mut da = p.y.atan2(p.x) - self.gap_at;
                if da > std::f32::consts::PI {
                    da -= std::f32::consts::TAU;
                }
                if da < -std::f32::consts::PI {
                    da += std::f32::consts::TAU;
                }
                if da.abs() > self.gap_half {
                    hit = Some(t);
                }
            }
            if let Some(t) = circle_cross(from, to, 20.0) {
                if hit.map_or(true, |h| t < h) {
                    hit = Some(t);
                }
            }
            match hit {
                Some(t) => Trace {
                    fraction: t,
                    end: from + (to - from) * t,
                    normal: Vec3::X,
                    start_solid: false,
                    all_solid: false,
                    hit: 1,
                },
                None => Flat.hull(from, to, false),
            }
        }
        fn hazardous(&self, point: Vec3) -> bool {
            Flat.hazardous(point)
        }
    }

    #[test]
    fn explore_pin_stable_within_window_and_repicked_after() {
        let g = Graph::default();
        let geo = Probe(std::cell::Cell::new(0));
        let mut r = Route::default();
        let mut now = 0.0;
        let w1 = r.steer(&g, Vec3::ZERO, None, false, now, &geo);
        let after_first = geo.0.get();
        assert!(after_first >= 1);
        now += 0.1;
        let w2 = r.steer(&g, Vec3::new(1.0, 0.0, 0.0), None, false, now, &geo);
        assert_eq!(w2, w1, "pinned waypoint kept within the window");
        assert_eq!(geo.0.get() - after_first, 1, "no re-scoring while pinned");
        now += 0.6; // PIN_TIME expired
        let w3 = r.steer(&g, Vec3::new(2.0, 0.0, 0.0), None, false, now, &geo);
        assert_ne!(w3, w1, "fresh waypoint after the window");
        assert!(w3.is_finite());
    }

    #[test]
    fn explore_pin_resets_on_wall() {
        let mut r = Route::default();
        r.heading = Vec3::X;
        let w1 = r.explore(Vec3::ZERO, None, false, 0.0, &Flat);
        assert!((w1 - Vec3::new(256.0, 0.0, 0.0)).length() < 1.0);
        let w2 = r.explore(Vec3::new(1.0, 0.0, 0.0), None, false, 0.1, &Flat);
        assert_eq!(w2, w1, "pin kept while clear");
        // A wall across the pinned segment: pin dropped, no leading through.
        let w3 = r.explore(Vec3::new(1.0, 0.0, 0.0), None, false, 0.2, &Wall(100.0));
        assert!(w3.x < 100.0, "does not lead through the wall: {w3}");
        assert_ne!(w3, w1);
    }

    #[test]
    fn explore_survives_alternating_geometry_without_flip_flop() {
        let g = Graph::default();
        let geo = Alternating(std::cell::Cell::new(0));
        let mut r = Route::default();
        let mut now = 0.0;
        let mut pos = Vec3::ZERO;
        let mut prev: Option<Vec3> = None;
        for _ in 0..12 {
            now += 0.1;
            let wpt = r.steer(&g, pos, None, false, now, &geo);
            assert!(wpt.is_finite());
            let dir = (wpt - pos).normalize();
            if let Some(pd) = prev {
                assert!(dir.dot(pd) > 0.6, "flip-flopped: {dir} after {pd}");
            }
            prev = Some(dir);
            pos += dir * 5.0;
        }
    }

    #[test]
    fn orbit_escape_leaves_artificial_circle() {
        let geo = Ring {
            r: 70.0,
            gap_at: 0.0,
            gap_half: 0.5,
        };
        let g = Graph::default();
        let mut r = Route::default();
        let mut now = 0.0;
        let mut pos = Vec3::new(-65.0, 0.0, 0.0);
        let mut orbit_fired = false;
        let mut escaped = false;
        for _ in 0..400 {
            now += 0.1;
            let wpt = r.steer(&g, pos, Some(Vec3::ZERO), false, now, &geo);
            assert!(wpt.is_finite());
            if r.ignore_goal_until > now {
                // Escape window: actually walk toward the chosen waypoint,
                // never through the wall.
                orbit_fired = true;
                let step = (wpt - pos).normalize() * 50.0 * 0.1;
                pos = geo.hull(pos, pos + step, false).end;
            } else {
                // Goal-chasing phase: the center is walled off, so the bot
                // orbits the ring (the reported bug).
                let ang = 50.0 * 0.1 / pos.length();
                let (s, c) = ang.sin_cos();
                pos = Vec3::new(pos.x * c - pos.y * s, pos.x * s + pos.y * c, 0.0);
            }
            if pos.length() > 70.0 {
                escaped = true;
                break;
            }
        }
        assert!(orbit_fired, "orbit detection fired inside the r=70 ring");
        assert!(escaped, "escaped the ring through the gap");
    }

    #[test]
    fn observe_100hz_connects_path_and_rejects_teleport() {
        let mut g = Graph::default();
        // 100 Hz observations at max ground speed (270 u/s): 2.7 units per
        // frame, a node boundary every ~9 frames. One frame of walking must
        // never read as teleport speed even across node centers.
        let mut now = 0.0;
        for i in 0..100 {
            g.observe(1, Vec3::new(2.7 * i as f32, 0.0, 0.0), true, now, &Flat);
            now += 0.01;
        }
        assert!(g.edge_count() > 0, "continuous walking forms edges");
        let first = g.nearest_node(Vec3::ZERO).unwrap();
        let last = g.nearest_node(Vec3::new(2.7 * 99.0, 0.0, 0.0)).unwrap();
        assert_ne!(first, last);
        assert!(
            g.astar(first, last, false, now).is_some(),
            "A* connects the walked path end to end"
        );

        // Death -> respawn jump: far beyond TELEPORT_SPEED, never an edge.
        let mut g2 = Graph::default();
        g2.observe(1, Vec3::ZERO, true, 0.0, &Flat);
        g2.observe(1, Vec3::new(1200.0, 0.0, 0.0), true, 0.01, &Flat);
        assert!(g2.edges.borrow().is_empty(), "teleport rejected");
    }

    #[test]
    fn repeated_observations_do_not_duplicate_adj() {
        let mut g = Graph::default();
        walk(
            &mut g,
            1,
            0.0,
            &[Vec3::ZERO, Vec3::new(100.0, 0.0, 0.0)],
            &Flat,
        );
        walk(
            &mut g,
            1,
            5.0,
            &[Vec3::ZERO, Vec3::new(100.0, 0.0, 0.0)],
            &Flat,
        );
        let adj = g.adj.borrow();
        assert_eq!(adj.get(&0).map(Vec::len), Some(1), "no adj duplicates");
        assert_eq!(adj.get(&1).map(Vec::len), Some(1), "no adj duplicates");
    }

    #[test]
    fn roaming_skips_isolated_and_future_stamped_nodes() {
        let mut g = Graph::default();
        walk(
            &mut g,
            1,
            0.0,
            &[Vec3::ZERO, Vec3::new(100.0, 0.0, 0.0)],
            &Flat,
        );
        walk(&mut g, 2, 1.0, &[Vec3::new(500.0, 500.0, 0.0)], &Flat);
        let now = 20.0;
        assert_eq!(
            g.roaming_node(0, now),
            Some(1),
            "chooses the connected node, not the isolated one"
        );
        // A future last_visit (other map epoch) is not "fresh": selectable.
        g.nodes[1].last_visit = now + 1000.0;
        assert!(
            g.roaming_node(0, now).is_some(),
            "future stamps don't block roaming"
        );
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

    #[test]
    fn personal_danger_redirects_one_profile_but_not_the_other() {
        let mut g = Graph::default();
        // Straight corridor (ids 0..=8, 160u hops) with the middle stretch
        // (ids 3..=5) personally hurt, plus a southern detour arc (ids 9..=14)
        // around it. Hazard memory spreads over ~128u cells, so the detour
        // keeps >150u clearance from every hurt spot while every edge stays
        // at walkable range (no longjump edges). The goal is placed past the
        // corridor end so the direct-run shortcut cannot bypass routing.
        let corr: Vec<Vec3> = (0..9)
            .map(|i| Vec3::new(160.0 * i as f32, 0.0, 0.0))
            .collect();
        let det = [
            Vec3::new(340.0, -160.0, 0.0),
            Vec3::new(420.0, -280.0, 0.0),
            Vec3::new(560.0, -320.0, 0.0),
            Vec3::new(700.0, -320.0, 0.0),
            Vec3::new(820.0, -280.0, 0.0),
            Vec3::new(940.0, -160.0, 0.0),
        ];
        walk(&mut g, 1, 0.0, &corr, &Flat);
        walk(&mut g, 2, 3.0, &[corr[2], det[0]], &Flat);
        walk(&mut g, 2, 5.0, &[det[0], det[1]], &Flat);
        walk(&mut g, 2, 7.0, &[det[1], det[2]], &Flat);
        walk(&mut g, 2, 9.0, &[det[2], det[3]], &Flat);
        walk(&mut g, 2, 11.0, &[det[3], det[4]], &Flat);
        walk(&mut g, 2, 13.0, &[det[4], det[5]], &Flat);
        walk(&mut g, 2, 15.0, &[det[5], corr[6]], &Flat);
        let mut scared = crate::experience::Experience::default();
        for m in &corr[3..=5] {
            scared.hurt(*m, 100.0);
            scared.hurt(*m, 100.0);
        }
        let calm = crate::experience::Experience::default();
        let mut rs = Route::default();
        let mut rc = Route::default();
        let now = 20.0;
        rs.steer_with_experience(
            &g,
            corr[0],
            Some(Vec3::new(1400.0, 0.0, 0.0)),
            false,
            now,
            &Flat,
            &scared,
        );
        rc.steer_with_experience(
            &g,
            corr[0],
            Some(Vec3::new(1400.0, 0.0, 0.0)),
            false,
            now,
            &Flat,
            &calm,
        );
        assert!(
            rs.path.contains(&9) && !rs.path.contains(&4),
            "scared profile detours around the personally hurt corridor"
        );
        assert!(
            rc.path.contains(&4),
            "calm profile keeps the direct corridor"
        );
    }

    #[test]
    fn roam_avoids_personally_dangerous_node_and_turns_forward() {
        let mut g = Graph::default();
        // West-east corridor learned long ago; a clean branch north. The
        // hurt spot sits on the east node itself: hazard memory spreads over
        // ~128u cells, so the east node filters out as dangerous while the
        // north branch (212u away) stays below the danger threshold.
        walk(
            &mut g,
            1,
            0.0,
            &[
                Vec3::new(-160.0, 0.0, 0.0),
                Vec3::ZERO,
                Vec3::new(160.0, 0.0, 0.0),
            ],
            &Flat,
        );
        walk(
            &mut g,
            2,
            1.0,
            &[Vec3::ZERO, Vec3::new(0.0, 140.0, 0.0)],
            &Flat,
        );
        let now = 300.0; // all visits stale
        let mut xp = crate::experience::Experience::default();
        xp.hurt(Vec3::new(160.0, 0.0, 0.0), 100.0);
        let mut r = Route::default();
        r.momentum = Vec3::X; // approaching the junction heading east
        let wp = r.steer_with_experience(&g, Vec3::ZERO, None, false, now, &Flat, &xp);
        assert_eq!(
            r.roam_target,
            Some(3),
            "frontier north branch chosen over the hurt east node and the stale west one"
        );
        assert!(wp.y > 0.0, "waypoint leads to the north branch");
    }

    #[test]
    fn roam_continues_forward_at_fork_instead_of_u_turn() {
        let mut g = Graph::default();
        // Junction at x=200: backward branch northwest, forward branch east.
        walk(
            &mut g,
            1,
            0.0,
            &[
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(100.0, 0.0, 0.0),
                Vec3::new(200.0, 0.0, 0.0),
            ],
            &Flat,
        );
        walk(
            &mut g,
            2,
            1.0,
            &[Vec3::new(200.0, 0.0, 0.0), Vec3::new(100.0, 50.0, 0.0)],
            &Flat,
        );
        walk(
            &mut g,
            2,
            2.0,
            &[Vec3::new(200.0, 0.0, 0.0), Vec3::new(300.0, 0.0, 0.0)],
            &Flat,
        );
        let now = 300.0;
        let mut r = Route::default();
        r.momentum = Vec3::X;
        let wp = r.steer_with_experience(
            &g,
            Vec3::new(200.0, 0.0, 0.0),
            None,
            false,
            now,
            &Flat,
            &crate::experience::Experience::default(),
        );
        assert_eq!(
            r.roam_target,
            Some(4),
            "fork taken forward, not back along the visited branch"
        );
        assert!(wp.x > 200.0);
        // The committed target holds on the next (throttled) frame.
        let wp2 = r.steer_with_experience(
            &g,
            Vec3::new(200.0, 0.0, 0.0),
            None,
            false,
            now + 0.1,
            &Flat,
            &crate::experience::Experience::default(),
        );
        assert_eq!(wp2, Vec3::new(300.0, 0.0, 0.0), "no flip-flop at the fork");
    }

    #[test]
    fn unknown_territory_explores_stably() {
        let g = Graph::default();
        let mut xp = crate::experience::Experience::default();
        xp.hurt(Vec3::new(1000.0, 0.0, 0.0), 100.0);
        let mut r = Route::default();
        let w1 = r.steer_with_experience(&g, Vec3::ZERO, None, false, 0.0, &Flat, &xp);
        let w2 = r.steer_with_experience(&g, Vec3::ZERO, None, false, 0.1, &Flat, &xp);
        assert!(w1.is_finite(), "explore still moves in unknown territory");
        assert!(
            w1.distance(w2) < 1.0,
            "explore keeps its waypoint while the way is clear"
        );
    }
}
