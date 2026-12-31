//! Learned navigation, in the spirit of Parabot's map graph.
//!
//! `Graph` observes where players and bots actually walk (`observe`), builds a
//! graph of navpoints connected by verified edges and answers "where do I
//! walk next" through `Route::steer` (A* weighted by distance and jump
//! flags). The graph persists to a
//! line-based text file that tolerates corruption. When the graph is empty or
//! unusable, `steer` falls back to trace-based exploration.
//!
//! # API
//! - `Graph::default()` — empty graph; `graph.len()` — node count.
//! - `graph.observe(slot, pos, grounded, on_ladder, now, &geo)` — learn from any
//!   player/bot slot; grounded positions become nodes, verified transitions
//!   become edges (flagged longjump when the gap exceeds ~170 units).
//!   Grounded -> airborne -> grounded traces learn jump edges (FLAG_JUMP,
//!   FLAG_LONGJUMP when the gap needs a longjump) from two or more observed
//!   traversals of the same arc; teleports, ladders and hazardous landings
//!   are rejected. `Route::jump_request` / `Route::jump_is_longjump` tell
//!   the brain when the route's next segment needs a jump.
//! - `graph.forget(slot)` — drop a slot's tracker.
//! - `graph.save(path)` / `Graph::load(path)` — atomic text persistence of
//!   nodes and edges (written to `path.tmp`, then renamed); corrupt or
//!   truncated records are skipped on load.
//! - `Route::default()` — per-bot state; `route.steer(&graph, pos, goal,
//!   longjump, now, &geo) -> Vec3` — next world-space waypoint. `goal = None`
//!   roams the least-visited frontier nodes, keeping a committed target and
//!   continuing the current heading (no purposeless U-turns); stuck bots drop
//!   the blocking edge and sidestep; an empty/unusable graph falls back to
//!   trace exploration. `route.steer_with_experience(..., &experience)` is
//!   the same routing with the experience handle for roam activity
//!   preference; plain `steer` roams without it. Route segments are lazily
//!   validated against `Geometry::unsafe_path` (lava, active trigger_hurt)
//!   one segment per steer call: an unsafe walking edge is dropped and the
//!   route replanned, while learned jump arcs over hazards stay usable.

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
/// Edge whose traversal needs a jump (ordinary hop or longjump).
const FLAG_JUMP: u8 = 2;
/// Widest gap a longjump can cross (movement.rs LJ ceiling): wider arcs are
/// impossible, so they are never learned.
const JUMP_MAX_GAP: f32 = 320.0;
/// Maximum upward rise a jump arc can cover (jump apex ~45u, crouch-jump ~64).
const JUMP_MAX_RISE: f32 = 64.0;
/// Minimum horizontal gap for a distinct jump edge: shorter gaps are plain
/// walking transitions.
const JUMP_MIN_GAP: f32 = 64.0;
/// Longest airborne window that can still be a jump (not falling off a cliff
/// or disconnecting): 3 s covers even the slowest long arcs.
const JUMP_MAX_AIR_TIME: f32 = 3.0;
/// Distinct observed traversals required before a jump edge is trusted.
const JUMP_MIN_EVIDENCE: u32 = 2;
/// Bounded cap on stored per-arc evidence counters.
const JUMP_EVIDENCE_CAP: usize = 256;
/// Distance from the takeoff node within which the route requests the jump
/// (takeoff snap distance, held while the bot lines up and takes off).
const JUMP_REQUEST_DIST: f32 = 36.0;
/// Minimum hull-trace fraction for an edge to count as connected.
const CONNECT_FRACTION: f32 = 0.95;
/// Horizontal speed (units/s) above which a transition is a teleport
/// (including death -> respawn), never a real edge.
const TELEPORT_SPEED: f32 = 600.0;
const WAYPOINT_REACH_SQ: f32 = 40.0 * 40.0;
/// Seconds without progress before a bot counts as stuck.
const STUCK_TIME: f32 = 1.5;
const STUCK_MOVE_SQ: f32 = 16.0 * 16.0;
/// Roam bonus for a spot with own witnessed fight activity (0..1): patrol
/// gravitates to busy areas over dead ones at equal staleness.
const ROAM_ACTIVITY_BONUS: f32 = 50.0;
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
/// Personal recent-position memory: ~1 Hz samples over this many seconds.
const RECENT_WINDOW: f32 = 30.0;
const RECENT_SAMPLE_DT: f32 = 1.0;
const RECENT_SAMPLES: usize = 32;
/// A recent sample shades this 3D radius around itself (floors respected).
const RECENT_RADIUS_SQ: f32 = 400.0 * 400.0;
/// Roam penalty per fully-fresh personal sample inside the radius: dwarfs
/// the staleness ordering so the bot leaves its own footprint behind.
const RECENT_VISIT_PENALTY: f32 = 400.0;
/// Staleness cap for roam scoring: anything older (or from a previous map
/// session) counts equally stale and cannot dominate the direction terms.
const ROAM_STALE_CAP: f32 = 600.0;
/// Clear line of sight up to this distance means walk straight at the goal.
const DIRECT_GOAL_DIST: f32 = 240.0;
/// Coarse roam district size: room-scale loop escape operates at this grain,
/// above the per-node recent radius.
const DISTRICT: f32 = 512.0;
/// Weight per recent second spent inside a district, capped at DISTRICT_CAP
/// seconds: nodes in a paced district are shaded out of roam picks.
const DISTRICT_VISIT_PENALTY: f32 = 150.0;
const DISTRICT_CAP: f32 = 3.0;
/// Stale districts farther than this get a proportionate bonus so a distant
/// frontier beats a barely-staler node in the same room.
const ROAM_DISTANT_SPAN: f32 = 1024.0;
const ROAM_DISTANT_BONUS: f32 = 80.0;
/// U-turn cost when picking a new course: keeps a course across ordinary
/// junctions while staying under the distant-zone bonus, so a stale far
/// district reachable only backwards still wins when forward is exhausted.
const ROAM_BACK_PENALTY: f32 = 40.0;
/// Soft penalty for districts another bot's committed roam target occupies:
/// spreads simultaneous patrol destinations without hard-blocking anything.
const ROAM_RESERVE_PENALTY: f32 = 250.0;
/// Ephemeral cross-bot district reservation lifetime and bound.
const RESERVE_TTL: f32 = 25.0;
const RESERVE_CAP: usize = 32;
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
/// Witnessed fight activity at or above this keeps a dead-end branch as a
/// patrol target: fresh activity beats dead-end avoidance.
const DEAD_ACTIVITY_KEEP: f32 = 0.15;
/// Seconds between early-turn-back runway checks: never per frame.
const DEAD_RECHECK: f32 = 1.0;
/// Longest chain the dead-end walk follows; longer reads as unexplored
/// frontier, not a terminal corridor.
const DEAD_CHAIN_CAP: u32 = 48;

/// Walks a corridor from `start` (entered from `prev`; that reverse link is
/// ignored). `Some(_)` when the walk reaches an observed node with no way
/// onward but back, without looping or branching; `None` when it hits a
/// junction, a loop, a longer-than-cap corridor, or a node never observed
/// outbound (an unknown one-way frontier stays alive).
fn chain_terminates(adj: &HashMap<u32, Vec<u32>>, start: u32, prev: u32) -> Option<u32> {
    let (mut cur, mut back) = (start, prev);
    for _ in 0..DEAD_CHAIN_CAP {
        let Some(list) = adj.get(&cur) else {
            return None; // never observed outbound: unknown one-way frontier
        };
        let mut next = None;
        for &n in list {
            if n == back {
                continue; // reverse link to the node we came from
            }
            if n == start || !adj.get(&n).is_some_and(|links| links.contains(&cur)) {
                return None; // loop or an unexplored one-way exit
            }
            if next.is_some() {
                return None; // junction: a through route exists
            }
            next = Some(n);
        }
        let Some(n) = next else {
            return Some(cur); // observed, but no way onward: terminal
        };
        back = cur;
        cur = n;
    }
    None
}

/// True when `t` lies on a terminal chain off a junction: with at most two
/// links, some direction walks (ignoring reverse links) to an observed node
/// with no way onward, without looping. The whole chain downranks, not just
/// its final node; junctions with 3+ links always keep a through route.
fn dead_end_target(graph: &Graph, t: u32) -> bool {
    let adj = graph.adj.borrow();
    match adj.get(&t) {
        Some(l) if l.len() <= 2 => l.iter().any(|&p| {
            adj.get(&p).is_some_and(|links| links.contains(&t))
                && chain_terminates(&adj, t, p).is_some()
        }),
        _ => false, // junction with 3+ links, or unknown outbound: live
    }
}
/// Getting this close to the pinned waypoint counts as arrival: pick fresh.
const PIN_REACH_SQ: f32 = 48.0 * 48.0;

fn cell(p: Vec3) -> (i32, i32, i32) {
    (
        (p.x / CELL).floor() as i32,
        (p.y / CELL).floor() as i32,
        (p.z / CELL).floor() as i32,
    )
}

/// Coarse spatial bucket for roam-level decisions (escape loops, spread
/// simultaneous destinations): far coarser than the `cell` grid.
fn district(p: Vec3) -> (i32, i32, i32) {
    (
        (p.x / DISTRICT).floor() as i32,
        (p.y / DISTRICT).floor() as i32,
        (p.z / DISTRICT).floor() as i32,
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

/// Takeoff record for a grounded -> airborne -> grounded trace: where the
/// slot left the ground, whether any part of the flight touched a ladder.
#[derive(Clone, Copy, Debug, Default)]
struct AirTrace {
    node: u32,
    pos: Vec3,
    time: f32,
    ladder: bool,
    /// Mid-flight teleport-speed move seen: the arc is physically impossible.
    bad: bool,
}

#[derive(Clone, Debug)]
struct SlotState {
    node: u32,
    pos: Vec3,
    time: f32,
    /// Set while the slot is airborne: the last grounded spot it left.
    air: Option<AirTrace>,
}

fn airborne_warp(delta: Vec3, dt: f32) -> bool {
    let limit = TELEPORT_SPEED * dt;
    dt <= 0.0 || delta.truncate().length_squared() > limit * limit || delta.z.abs() > limit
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
    slots: HashMap<i32, SlotState>,
    /// Observed traversals per arc (takeoff, landing): a jump edge is only
    /// trusted after JUMP_MIN_EVIDENCE distinct traversals. Bounded, and
    /// never persisted: a loaded graph's jump edges were already vetted.
    jump_evidence: HashMap<(u32, u32), u32>,
    /// Ephemeral, never-persisted district reservations: district -> expiry.
    /// Each committed roam target shades its district for other bots so
    /// simultaneous patrol destinations spread out. Not bots' positions.
    reservations: RefCell<HashMap<(i32, i32, i32), f32>>,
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

    fn add_edge(&self, from: u32, to: u32, flags: u8) {
        let dist = self.nodes[from as usize]
            .pos
            .distance(self.nodes[to as usize].pos);
        if dist < f32::EPSILON {
            return;
        }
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
            self.add_edge(from, to, if longjump { FLAG_LONGJUMP } else { 0 });
        } else {
            // The segment is blocked in this direction; the reverse segment is
            // the same line, so the opposite edge is stale too.
            self.remove_edge(from, to);
            self.remove_edge(to, from);
        }
    }

    /// Evaluate a completed grounded -> airborne -> grounded trace and, when
    /// it is a plausible, safe, repeated jump arc, record the jump edge.
    /// Returns true when the trace is a candidate jump arc at all (so the
    /// straight-hull transition check must not run and remove the edge).
    fn learn_jump(
        &mut self,
        air: AirTrace,
        landing: u32,
        pos: Vec3,
        on_ladder: bool,
        now: f32,
        geo: &impl Geometry,
    ) -> bool {
        if air.ladder || air.bad || on_ladder || air.node == landing {
            return false;
        }
        let dt = now - air.time;
        if dt <= 0.0 || dt > JUMP_MAX_AIR_TIME {
            return false;
        }
        let takeoff = self.nodes[air.node as usize].pos;
        let mv = pos - air.pos;
        let dh = Vec3::new(mv.x, mv.y, 0.0).length();
        // Teleport mid-flight (disconnect, death move) is never a jump.
        if dh / dt > TELEPORT_SPEED || mv.z / dt > TELEPORT_SPEED {
            return false;
        }
        if dh < JUMP_MIN_GAP || dh > JUMP_MAX_GAP {
            return false;
        }
        // No jump climbs more than a crouch-jump, and both ends must be
        // safe: void/hazard endpoints are not shortcuts.
        if pos.z - air.pos.z > JUMP_MAX_RISE || geo.hazardous(takeoff) || geo.hazardous(pos) {
            return false;
        }
        let key = (air.node, landing);
        if self.jump_evidence.len() >= JUMP_EVIDENCE_CAP {
            self.jump_evidence.clear();
        }
        let count = self.jump_evidence.entry(key).or_insert(0);
        *count = count.saturating_add(1);
        if *count >= JUMP_MIN_EVIDENCE {
            let flags = FLAG_JUMP | if dh > LONGJUMP_DIST { FLAG_LONGJUMP } else { 0 };
            self.add_edge(air.node, landing, flags);
        }
        true
    }

    /// Record an observation: where slot `slot` (a player or bot index) is,
    /// whether it stands on ground or a ladder, at time `now`.
    pub fn observe(
        &mut self,
        slot: i32,
        pos: Vec3,
        grounded: bool,
        on_ladder: bool,
        now: f32,
        geo: &impl Geometry,
    ) {
        if !grounded || on_ladder {
            // Mid-air (and ladder) observations only update the tracker and
            // the takeoff record; ladder motion is never a jump arc.
            if let Some(s) = self.slots.get_mut(&slot) {
                let prev_pos = s.pos;
                let prev_t = s.time;
                s.pos = pos;
                s.time = now;
                let bad = airborne_warp(pos - prev_pos, now - prev_t);
                if let Some(a) = s.air.as_mut() {
                    a.ladder |= on_ladder;
                    a.bad |= bad;
                } else if !grounded {
                    s.air = Some(AirTrace {
                        node: s.node,
                        pos: prev_pos,
                        time: prev_t,
                        ladder: on_ladder,
                        bad,
                    });
                } else {
                    // Grounded on a ladder: any pending arc is not a jump.
                    s.air = None;
                }
            }
            return;
        }
        let node = self.node_or_create(pos, now);
        let prev = self.slots.get_mut(&slot).map(|s| {
            let p = (s.node, s.pos, s.time);
            let air = s.air.take();
            s.node = node;
            s.pos = pos;
            s.time = now;
            (p, air)
        });
        match prev {
            None => {
                self.slots.insert(
                    slot,
                    SlotState {
                        node,
                        pos,
                        time: now,
                        air: None,
                    },
                );
            }
            Some(((prev, prev_pos, prev_t), air)) => {
                // A completed airborne arc learns a jump edge; the straight
                // hull over the arc's gap is usually blocked, so the normal
                // transition check must not run (it removes "stale" edges).
                let dt = now - prev_t;
                if air
                    .as_ref()
                    .is_some_and(|a| a.bad || airborne_warp(pos - prev_pos, dt))
                {
                    return;
                }
                let jumped = air.is_some_and(|a| self.learn_jump(a, node, pos, false, now, geo));
                if !jumped && prev != node && dt > 0.0 && dt < 10.0 {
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

    /// A* from `start` to `goal`, cost = distance; longjump edges skipped
    /// unless `allow_longjump`. Hazard avoidance is not priced here: the
    /// route validates its next segment lazily (see `Route`).
    fn astar(&self, start: u32, goal: u32, allow_longjump: bool) -> Option<Vec<u32>> {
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
                let ng = g + edge.cost;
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
    ///
    /// Node ids are read from disk and remapped, so a malformed record in the
    /// middle never drops later valid ids or rewires edges. A contiguous run
    /// from id 0 where `x == id` is a dump shifted out by the old loader's
    /// broken id handling; it is dropped only when unmistakable (>= 32
    /// records), and the genuine nodes after it are kept.
    pub fn load(path: &Path) -> io::Result<Graph> {
        let meta = std::fs::metadata(path)?;
        if meta.len() > MAX_FILE_SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "graph file too large",
            ));
        }
        let f = std::fs::File::open(path)?;
        let mut header_ok = false;
        let mut rows: Vec<(u32, f32, f32, f32, u32, f32)> = Vec::new();
        let mut edge_rows: Vec<(u32, u32, f32, u8)> = Vec::new();
        for line in std::io::BufReader::new(f).lines() {
            let line = line?;
            let mut it = line.split_whitespace();
            match it.next() {
                Some("PVG1") => header_ok = true,
                Some("N") => {
                    let Some(id) = it.next().and_then(|s| s.parse::<u32>().ok()) else {
                        continue;
                    };
                    let (Some(x), Some(y), Some(z)) = (it.next(), it.next(), it.next()) else {
                        continue;
                    };
                    let (Ok(x), Ok(y), Ok(z)) =
                        (x.parse::<f32>(), y.parse::<f32>(), z.parse::<f32>())
                    else {
                        continue;
                    };
                    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                        continue;
                    }
                    let seen = it.next().and_then(|s| s.parse().ok()).unwrap_or(1);
                    let last = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                    rows.push((id, x, y, z, seen, last));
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
                    if !cost.is_finite() {
                        continue;
                    }
                    let flags = it.next().and_then(|s| s.parse().ok()).unwrap_or(0);
                    edge_rows.push((a, b, cost, flags));
                }
                _ => {} // unknown or corrupt line: skip
            }
        }
        if !header_ok {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "missing PVG1 header",
            ));
        }
        let mut legacy = 0;
        for (i, r) in rows.iter().enumerate() {
            if r.0 as usize == i && r.1 == r.0 as f32 {
                legacy += 1;
            } else {
                break;
            }
        }
        if legacy < 32 {
            legacy = 0;
        }
        let mut g = Graph::default();
        let mut ids: HashMap<u32, u32> = HashMap::new();
        for &(id, x, y, z, seen, last) in &rows[legacy..] {
            if ids.contains_key(&id) {
                continue;
            }
            let idx = g.nodes.len() as u32;
            ids.insert(id, idx);
            g.nodes.push(Node {
                pos: Vec3::new(x, y, z),
                seen,
                last_visit: last,
            });
            g.index.insert(cell(g.nodes[idx as usize].pos), idx);
        }
        for (a, b, cost, flags) in edge_rows {
            let (Some(&a), Some(&b)) = (ids.get(&a), ids.get(&b)) else {
                continue;
            };
            if a == b {
                continue;
            }
            g.edges.borrow_mut().insert(
                (a, b),
                Edge {
                    cost,
                    // Keep only flags this loader knows: jump + longjump.
                    flags: flags & (FLAG_LONGJUMP | FLAG_JUMP),
                },
            );
            let mut adj = g.adj.borrow_mut();
            let list = adj.entry(a).or_default();
            if !list.contains(&b) {
                list.push(b);
            }
        }
        Ok(g)
    }
}

impl Route {
    /// Look beyond the next steering waypoint, but never through a turn or jump.
    pub(crate) fn straight_runway(&self, graph: &Graph, pos: Vec3, dest: Vec3) -> f32 {
        let Some(&first) = self.path.get(self.idx) else {
            return 0.0;
        };
        if graph.nodes[first as usize].pos != dest || (dest.z - pos.z).abs() > 18.0 {
            return 0.0;
        }
        let dir = (dest - pos).truncate().normalize_or_zero();
        let mut reach = (dest - pos).truncate().length();
        let edges = graph.edges.borrow();
        for pair in self.path[self.idx..].windows(2) {
            if !edges.get(&(pair[0], pair[1])).is_some_and(|e| e.flags == 0) {
                break;
            }
            let offset = graph.nodes[pair[1] as usize].pos - pos;
            let along = offset.truncate().dot(dir);
            if along <= reach
                || offset.z.abs() > 18.0
                || offset.truncate().perp_dot(dir).abs() > 24.0
            {
                break;
            }
            reach = along;
            if reach >= 800.0 {
                break;
            }
        }
        reach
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
    /// When the current roam target was picked: commitment changes (like the
    /// paced-district escape) need this age, so a fresh pick is never undone
    /// by its own reservation before the bot even sets out.
    roam_since: f32,
    /// Nodes A* could not reach: bounded blacklist when picking roam targets.
    roam_skip: Vec<u32>,
    /// Whether the committed roam target lies on a terminal dead-end chain
    /// (see `dead_end_target`): drives the early turn-back out of the
    /// corridor instead of walking to its end and back.
    roam_dead: bool,
    /// Earliest time the turn-back runway check runs again.
    dead_gate: f32,
    /// Personal recent-position ring: ~1 Hz samples over RECENT_WINDOW,
    /// drives a decayed "been here lately" penalty in roam and explore.
    recent: [(Vec3, f32); RECENT_SAMPLES],
    recent_next: usize,
    /// How many ring entries are populated: zeroed entries must never read
    /// as visits to the origin.
    recent_len: usize,
    last_sample: f32,
    has_sample: bool,
    /// Reused directed-reachability scratch for roam picks: no per-pick
    /// allocation on graphs with thousands of nodes.
    roam_scratch: ReachScratch,
    /// Smoothed recent movement direction (flat): prefer continuing forward.
    momentum: Vec3,
    /// Set when the goal materially changed: the next route computation
    /// bypasses the A* throttle, so a new goal replans immediately instead
    /// of exploring aimlessly for up to ASTAR_MIN_INTERVAL.
    replan: bool,
    /// Latched each steer call: the route's next segment is a learned jump
    /// edge and we are within jump-initiation range of its takeoff node.
    jump_pending: bool,
    /// Whether the pending jump segment needs a longjump run-up.
    jump_lj: bool,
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
        self.roam_dead = false;
    }

    /// Latch an explore waypoint for PIN_TIME so steering stops dithering.
    fn pin(&mut self, wp: Vec3, max_dist: f32, now: f32) {
        self.pinned = Some(wp);
        self.pinned_until = now + PIN_TIME;
        self.pinned_dist = max_dist;
    }

    /// Decay-weighted personal "recently visited" pull toward `dir` from
    /// `pos`: the 3D distance keeps floors apart, the weight decays over
    /// RECENT_WINDOW so stale samples stop mattering (old-epoch stamps are
    /// excluded by the age check).
    fn recent_pull(&self, pos: Vec3, dir: Vec3, now: f32) -> f32 {
        let mut w = 0.0;
        for &(p, t) in &self.recent[..self.recent_len] {
            let age = now - t;
            if age <= 0.0 || age > RECENT_WINDOW {
                continue;
            }
            let u = p - pos;
            if u.length_squared() > RECENT_RADIUS_SQ {
                continue;
            }
            let flat = Vec3::new(u.x, u.y, 0.0);
            if flat.length_squared() > 1.0 {
                let d = dir.dot(flat.normalize());
                if d > 0.3 {
                    w += (1.0 - age / RECENT_WINDOW) * d;
                }
            }
        }
        w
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
        // keep going instead of rescoring all candidates every frame —
        // unless that heading runs into our own recent footprint.
        let recent_pull = self.recent_pull(pos, base, now);
        if goal.is_none() && self.heading.length_squared() > 0.5 && recent_pull < 0.2 {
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
            // Personal recent areas steer free exploration away from the
            // bot's own last half minute.
            if goal.is_none() {
                let pull = self.recent_pull(pos, dir, now);
                if pull > 0.0 {
                    score *= 1.0 - (0.7 * pull).min(0.7);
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

    /// True when the current route's next segment is a learned jump edge and
    /// the bot is within jump-initiation range of its takeoff node. Consumer
    /// contract (brain): issue the jump only while grounded and aligned with
    /// the takeoff -> landing direction; when [`Route::jump_is_longjump`] is
    /// true the segment needs longjump run-up speed, otherwise a plain jump
    /// suffices. Cleared on every steer call, so it is never stale.
    pub fn jump_request(&self) -> bool {
        self.jump_pending
    }

    /// Whether the pending jump segment requires a longjump (run-up speed).
    pub fn jump_is_longjump(&self) -> bool {
        self.jump_lj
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
        // Jump request latch: recomputed every call, never stale, even when
        // this call returns early into exploration.
        self.jump_pending = false;
        // Personal recent-region memory: sample ~1 Hz over a ~30 s window.
        if !self.has_sample || now - self.last_sample >= RECENT_SAMPLE_DT {
            self.recent[self.recent_next] = (pos, now);
            self.recent_next = (self.recent_next + 1) % RECENT_SAMPLES;
            if self.recent_len < RECENT_SAMPLES {
                self.recent_len += 1;
            }
            self.last_sample = now;
            self.has_sample = true;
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
            self.replan = true;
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
                let progressing =
                    self.idx < self.path.len() && now - self.progress_since < WP_STALL_TIME;
                let committed = goal.is_some()
                    || self
                        .roam_target
                        .is_some_and(|_| now - self.roam_since < ORBIT_TIME);
                if committed && progressing {
                    // Progressing toward a live pursuit or fresh course:
                    // re-arm the watch and keep the route; the waypoint-stall
                    // check below still catches never-closing loops.
                    self.anchor = pos;
                    self.anchor_since = now;
                } else {
                    self.anchor_since = now;
                    // A materially new destination survives the escape: only
                    // the looped heading is discarded, not the course we
                    // just chose.
                    let fresh = self
                        .roam_target
                        .filter(|_| now - self.roam_since < ORBIT_TIME);
                    self.clear_path();
                    self.roam_target = fresh;
                    self.heading = Vec3::ZERO;
                    self.trail.clear();
                    self.last_astar = None;
                    self.ignore_goal_until = now + ORBIT_ESCAPE_TIME;
                    return self.explore(pos, None, longjump, now, geo);
                }
            }
        }

        // Safe, clear goal within reach: walk straight at it instead of
        // routing/explore overshooting around it.
        if let Some(g) = goal {
            let d = g - pos;
            let flat = Vec3::new(d.x, d.y, 0.0);
            if flat.length_squared() <= DIRECT_GOAL_DIST * DIRECT_GOAL_DIST
                && geo.hull(pos, g, false).fraction >= 0.95
                && !geo.unsafe_path(pos, g)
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
            let throttled = self
                .last_astar
                .is_some_and(|t| now - t < ASTAR_MIN_INTERVAL);
            if throttled && !self.replan {
                return self.explore(pos, goal, longjump, now, geo);
            }
            self.replan = false;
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
                None => match self.roam_node(graph, start, pos, now, experience, longjump) {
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
            match graph.astar(start, target, longjump) {
                Some(p) => {
                    self.path = p;
                    self.idx = 0;
                    self.roam_skip.clear();
                }
                None => {
                    // Committed roam targets we cannot reach must not be
                    // re-picked every throttle window: drop and blacklist a
                    // bounded set so pick_roam cannot cycle through them.
                    if goal.is_none() {
                        if !self.roam_skip.contains(&target) {
                            self.roam_skip.push(target);
                        }
                        if self.roam_skip.len() > 4 {
                            self.roam_skip.remove(0);
                        }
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
        // Early turn-back out of a committed patrol whose corridor dead-ends:
        // when the terminal end is clearly visible ahead along the route and
        // the branch is empty, reverse toward the junction now instead of
        // walking to the wall and back. Re-checks are gated, so this neither
        // scans the graph per frame nor reacquires the same dead target.
        if goal.is_none()
            && self.roam_dead
            // At least one corridor node behind us, so "back" has somewhere
            // to go: path[idx-1] is where we stand, path[idx-2] is behind.
            && self.idx >= 2
            && self.idx < self.path.len()
            && now >= self.dead_gate
        {
            self.dead_gate = now + DEAD_RECHECK;
            let end_id = *self.path.last().unwrap();
            // Follow only the direction of travel: walking OUT of a dead end
            // must never trigger another reversal.
            let terminal = chain_terminates(
                &graph.adj.borrow(),
                self.path[self.idx],
                self.path[self.idx - 1],
            );
            // Activity anywhere ahead on the remaining leg keeps the course:
            // a witnessed fight beats dead-end avoidance.
            let ahead = experience.activity(graph.nodes[self.path[self.idx] as usize].pos, now);
            if terminal.is_some_and(|id| {
                let end = graph.nodes[id as usize].pos;
                ahead < DEAD_ACTIVITY_KEEP
                    && experience.activity(end, now) < DEAD_ACTIVITY_KEEP
                    && geo
                        .trace(pos + Vec3::Z * 28.0, end + Vec3::Z * 28.0)
                        .fraction
                        >= 0.999
            }) {
                let back = graph.nodes[self.path[self.idx - 2] as usize].pos;
                self.clear_path();
                if !self.roam_skip.contains(&end_id) {
                    self.roam_skip.push(end_id);
                    if self.roam_skip.len() > 4 {
                        self.roam_skip.remove(0);
                    }
                }
                let back_flat = Vec3::new(back.x - pos.x, back.y - pos.y, 0.0);
                self.heading = if back_flat.length_squared() > 1.0 {
                    back_flat.normalize()
                } else {
                    Vec3::ZERO
                };
                return back;
            }
        }
        // After the advance pass the segment being crossed is
        // path[idx-1] -> path[idx]: request its jump while we sit at (or
        // have just left) the takeoff node. This holds across the lining-up
        // frames on the takeoff and across the arc itself, and drops as soon
        // as the bot ends up far from the takeoff (wrong spot, landed past).
        self.jump_pending = false;
        let seg = match self.idx {
            0 if self.path.len() >= 2 => Some((self.path[0], self.path[1])),
            i if i >= 1 && i < self.path.len() => Some((self.path[i - 1], self.path[i])),
            _ => None,
        };
        // Lazy hazard validation: check only the segment being crossed, one
        // unsafe_path call per steer. An unsafe walking segment (lava, an
        // active trigger_hurt, including on loaded graphs) drops the edge
        // and the route; learned jump arcs over hazards are never checked.
        if let Some((from, to)) = seg {
            let edge_jump = graph
                .edges
                .borrow()
                .get(&(from, to))
                .is_some_and(|e| e.flags & FLAG_JUMP != 0);
            let landing = graph.nodes[to as usize].pos;
            let unsafe_leg = if edge_jump {
                geo.hazardous(landing)
            } else {
                geo.unsafe_path(pos, landing)
            };
            if unsafe_leg {
                if self.idx > 0 {
                    graph.remove_edge(from, to);
                }
                self.clear_path();
                return self.explore(pos, goal, longjump, now, geo);
            }
            if graph.nodes[from as usize].pos.distance_squared(pos)
                <= JUMP_REQUEST_DIST * JUMP_REQUEST_DIST
            {
                if let Some(e) = graph.edges.borrow().get(&(from, to)) {
                    if e.flags & FLAG_JUMP != 0 {
                        self.jump_pending = true;
                        self.jump_lj = e.flags & FLAG_LONGJUMP != 0;
                    }
                }
            }
        }
        if self.idx >= self.path.len() {
            self.clear_path();
            // Direct run at the goal when the route is done.
            return match goal {
                Some(g) if geo.hull(pos, g, false).fraction >= 0.95 && !geo.unsafe_path(pos, g) => {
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
        self.pick_roam(
            exclude,
            now,
            Vec3::ZERO,
            Vec3::ZERO,
            None,
            &[],
            &[],
            true,
            &mut ReachScratch::default(),
        )
    }

    /// Frontier roam target: linked, stale (least-recently-visited first),
    /// optionally skipping a known-unreachable node. District-level shading
    /// escapes a paced-in
    /// room even when the per-node radius misses it, distant stale districts
    /// get a proportionate bonus, and reversing through a known corridor is
    /// allowed (moderate U-turn cost) once forward is exhausted. Districts
    /// reserved by other bots' committed targets are softly avoided, so
    /// simultaneous patrol destinations spread without hard blocking.
    fn pick_roam(
        &self,
        exclude: u32,
        now: f32,
        from: Vec3,
        dir: Vec3,
        xp: Option<&crate::experience::Experience>,
        skip: &[u32],
        recent: &[(Vec3, f32)],
        allow_longjump: bool,
        reach: &mut ReachScratch,
    ) -> Option<u32> {
        // Mark everything reachable from `exclude` along actual directed
        // edges (longjump gated): only those can ever be roam targets, and
        // the expensive scoring below runs for this set alone.
        let adj = self.adj.borrow();
        let edges = self.edges.borrow();
        reach.epoch = reach.epoch.wrapping_add(1);
        let epoch = reach.epoch;
        if reach.mark.len() < self.nodes.len() {
            reach.mark.resize(self.nodes.len(), 0);
        }
        let mut stack = std::mem::take(&mut reach.stack);
        if (exclude as usize) < self.nodes.len() {
            stack.push(exclude);
        }
        while let Some(v) = stack.pop() {
            if (v as usize) >= self.nodes.len() || reach.mark[v as usize] == epoch {
                continue;
            }
            reach.mark[v as usize] = epoch;
            if let Some(list) = adj.get(&v) {
                for &s in list {
                    if reach.mark.get(s as usize).is_none_or(|&m| m == epoch) {
                        continue;
                    }
                    let lj = edges
                        .get(&(v, s))
                        .is_some_and(|e| e.flags & FLAG_LONGJUMP != 0);
                    if lj && !allow_longjump {
                        continue;
                    }
                    stack.push(s);
                }
            }
        }
        reach.stack = stack;
        let dir_ok = dir.length_squared() > 0.5;
        // District keys/weights of this bot's recent samples: fixed-size
        // stack arrays, no per-pick heap allocation.
        let mut dkeys = [(0i32, 0i32, 0i32); RECENT_SAMPLES];
        let mut dweights = [0.0f32; RECENT_SAMPLES];
        let mut districts = 0usize;
        for &(p, t) in recent {
            let sa = now - t;
            if sa <= 0.0 || sa > RECENT_WINDOW {
                continue;
            }
            dkeys[districts] = district(p);
            dweights[districts] = 1.0 - sa / RECENT_WINDOW;
            districts += 1;
        }
        let res = self.reservations.borrow();
        let mut best: Option<(f32, u32)> = None;
        let mut terminal: Option<(f32, u32)> = None;
        for (i, n) in self.nodes.iter().enumerate() {
            let id = i as u32;
            // Cheap reachability/blacklist filters first; personal-history
            // checks only for plausible candidates.
            if reach.mark[i] != epoch || id == exclude || skip.contains(&id) {
                continue;
            }
            // Small clock offsets should not make a fresh trail a new destination.
            let age = now - n.last_visit;
            if age.abs() < ROAM_FRESH_VISIT {
                continue;
            }
            // Bounded staleness: prior-session timestamps must not swamp
            // the direction and personal-history terms below.
            let mut s = age.clamp(0.0, ROAM_STALE_CAP);
            // Witnessed-fight activity makes a zone attractive for patrol.
            let activity = xp.map_or(0.0, |x| x.activity(n.pos, now));
            s += ROAM_ACTIVITY_BONUS * activity;
            let u = n.pos - from;
            let flat = Vec3::new(u.x, u.y, 0.0);
            if flat.length_squared() > 1.0 {
                // Distance bonus: stale zones far from here beat a
                // barely-staler node in the same room.
                s += ROAM_DISTANT_BONUS * (flat.length() / ROAM_DISTANT_SPAN).min(1.0);
                if dir_ok {
                    let d = flat.normalize().dot(dir);
                    if d < -0.2 {
                        // Moderate U-turn cost: a known reverse corridor to a
                        // much staler district must still be able to win.
                        s -= ROAM_BACK_PENALTY;
                    } else {
                        s += 10.0 * d.max(0.0);
                    }
                }
            }
            // District shading from our own recent trail: room-scale loops
            // larger than the per-node radius still count as revisited.
            let dkey = district(n.pos);
            let mut dw = 0.0;
            for k in 0..districts {
                if dkeys[k] == dkey {
                    dw += dweights[k];
                }
            }
            s -= DISTRICT_VISIT_PENALTY * dw.min(DISTRICT_CAP);
            // Soft spread: another bot is already committed to this district.
            if res.get(&dkey).is_some_and(|&exp| exp > now) {
                s -= ROAM_RESERVE_PENALTY;
            }
            // Decay-weighted personal visits: a region this bot paced in
            // recently is worth leaving; old-epoch stamps (age < 0) count
            // for nothing.
            let mut visits = 0.0;
            for &(p, t) in recent {
                let sa = now - t;
                if sa <= 0.0 || sa > RECENT_WINDOW {
                    continue;
                }
                let distance_sq = n.pos.distance_squared(p);
                if distance_sq < RECENT_RADIUS_SQ {
                    visits += (1.0 - sa / RECENT_WINDOW) * (1.0 - distance_sq / RECENT_RADIUS_SQ);
                }
            }
            s -= RECENT_VISIT_PENALTY * visits;
            if best.is_none_or(|(bs, _)| s > bs) {
                if activity < DEAD_ACTIVITY_KEEP && dead_end_target(self, id) {
                    if terminal.is_none_or(|(bs, _)| s > bs) {
                        terminal = Some((s, id));
                    }
                } else {
                    best = Some((s, id));
                }
            }
        }
        best.or(terminal).map(|(_, id)| id)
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
        longjump: bool,
    ) -> Option<u32> {
        if let Some(t) = self.roam_target {
            let n = &graph.nodes[t as usize];
            let adj = graph.adj.borrow();
            let linked = adj.get(&t).map_or(false, |l| !l.is_empty())
                || adj.values().any(|l| l.contains(&t));
            let visited_fresh = (now - n.last_visit).abs() < ROAM_FRESH_VISIT;
            let reached = n.pos.distance_squared(pos) <= WAYPOINT_REACH_SQ;
            // Commitment must not hold us inside a district we have been
            // pacing in: that is a loop, not a course. Drop and repick —
            // district shading then sends the pick elsewhere.
            let mut paced = 0.0;
            if !reached {
                let dkey = district(n.pos);
                for &(p, st) in &self.recent[..self.recent_len] {
                    let sa = now - st;
                    if sa <= 0.0 || sa > RECENT_WINDOW {
                        continue;
                    }
                    if district(p) == dkey {
                        paced += 1.0 - sa / RECENT_WINDOW;
                    }
                }
            }
            // A target with witnessed fight activity stays committed until
            // reached even when its node reads freshly visited (a bystander
            // standing near the fight refreshes `last_visit`): patrol keeps
            // moving toward recent fights instead of reversing away.
            let fight = xp.activity(n.pos, now) >= DEAD_ACTIVITY_KEEP;
            if linked && !reached && paced < DISTRICT_CAP && (fight || !visited_fresh) {
                return Some(t);
            }
            // The paced-district escape only fires for a commitment that has
            // had time to play out: a brand-new pick must not be instantly
            // invalidated by its own district reservation or by pacing
            // samples taken before it existed.
            if paced >= DISTRICT_CAP && now - self.roam_since < 2.0 {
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
        let t = graph.pick_roam(
            start,
            now,
            pos,
            dir,
            Some(xp),
            &self.roam_skip,
            &self.recent[..self.recent_len],
            longjump,
            &mut self.roam_scratch,
        )?;
        self.roam_dead = dead_end_target(graph, t)
            && xp.activity(graph.nodes[t as usize].pos, now) < DEAD_ACTIVITY_KEEP;
        self.roam_target = Some(t);
        self.roam_since = now;
        // Reserve the target's district for a while so other bots picking a
        // roam target in the same instant spread out. Bounded and expiring.
        let key = district(graph.nodes[t as usize].pos);
        let mut res = graph.reservations.borrow_mut();
        if res.len() >= RESERVE_CAP {
            res.retain(|_, &mut exp| exp > now);
            if res.len() >= RESERVE_CAP {
                if let Some(k) = res.keys().next().copied() {
                    res.remove(&k);
                }
            }
        }
        res.insert(key, now + RESERVE_TTL);
        Some(t)
    }
}

/// Reused directed-reachability marks for roam picks: version-stamped so
/// clearing between picks is free.
#[derive(Default)]
struct ReachScratch {
    mark: Vec<u32>,
    epoch: u32,
    stack: Vec<u32>,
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
            g.observe(slot, *p, true, false, t0 + i as f32, geo);
        }
    }

    #[test]
    fn runway_stops_before_a_turn_or_a_learned_jump() {
        let mut g = Graph::default();
        let points = [
            Vec3::ZERO,
            Vec3::X * 120.0,
            Vec3::X * 240.0,
            Vec3::new(240.0, 120.0, 0.0),
            Vec3::new(240.0, 240.0, 0.0),
        ];
        walk(&mut g, 1, 0.0, &points, &Flat);
        let route = Route {
            path: vec![0, 1, 2, 3, 4],
            idx: 1,
            ..Route::default()
        };
        assert_eq!(route.straight_runway(&g, points[0], points[1]), 240.0);
        g.edges.borrow_mut().get_mut(&(1, 2)).unwrap().flags = FLAG_JUMP;
        assert_eq!(route.straight_runway(&g, points[0], points[1]), 120.0);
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
    fn longjump_edges_skipped_when_not_allowed() {
        let mut g = Graph::default();
        walk(
            &mut g,
            1,
            0.0,
            &[Vec3::new(0.0, 0.0, 0.0), Vec3::new(200.0, 0.0, 0.0)],
            &Flat,
        );
        assert!(g.astar(0, 1, false).is_none());
        assert!(g.astar(0, 1, true).is_some());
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
    fn load_rejects_legacy_shifted_prefix_and_keeps_valid_suffix() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("pvg_legacy_{}.nav", std::process::id()));

        // Legacy bug signature: a long contiguous run from id 0 where x == id
        // (the old loader shifted coordinates), followed by genuine nodes.
        let mut s = String::from("PVG1\n");
        for i in 0..40u32 {
            s.push_str(&format!("N {} {} 0.0 0.0 1 0.0\n", i, i));
        }
        for i in 40..45u32 {
            s.push_str(&format!("N {} {}.0 0.0 0.0 1 0.0\n", i, 1000 + i));
        }
        s.push_str("E 40 41 10.0 0\nE 41 42 10.0 0\n");
        // Edges touching the corrupted prefix must be dropped, not rewired.
        s.push_str("E 0 41 10.0 0\nE 39 44 10.0 0\n");
        std::fs::write(&path, &s).unwrap();
        let g = Graph::load(&path).unwrap();
        assert_eq!(g.len(), 5, "legacy prefix dropped, genuine suffix kept");
        assert!(
            g.nodes.iter().all(|n| n.pos.x >= 1000.0),
            "no phantom origin nodes"
        );
        assert_eq!(g.edges.borrow().len(), 2, "edges touching prefix dropped");
        assert_eq!(
            g.astar(0, 2, false).unwrap(),
            vec![0, 1, 2],
            "suffix ids remapped densely and routable"
        );
        let _ = std::fs::remove_file(&path);

        // A short run (3 records) with x == id is legitimate: keep it.
        let mut s = String::from("PVG1\n");
        for i in 0..3u32 {
            s.push_str(&format!("N {} {} 0.0 0.0 1 0.0\n", i, i));
        }
        std::fs::write(&path, &s).unwrap();
        let g = Graph::load(&path).unwrap();
        assert_eq!(g.len(), 3, "short x == id match is not discarded");
        let _ = std::fs::remove_file(&path);

        // Malformed node in the middle: later valid ids survive; only edges
        // touching the hole are dropped and the rest stay wired correctly.
        let s = "PVG1\n\
                 N 0 0.0 0.0 0.0 1 0.0\n\
                 N 1 10.0 0.0 0.0 1 0.0\n\
                 N 2 not a node\n\
                 N 3 20.0 0.0 0.0 1 0.0\n\
                 N 4 30.0 0.0 0.0 1 0.0\n\
                 E 0 1 10.0 0\n\
                 E 1 2 5.0 0\n\
                 E 1 4 20.0 0\n";
        std::fs::write(&path, s).unwrap();
        let g = Graph::load(&path).unwrap();
        assert_eq!(
            g.len(),
            4,
            "later valid ids survive a malformed middle node"
        );
        assert_eq!(
            g.edges.borrow().len(),
            2,
            "only edges into the hole dropped"
        );
        assert_eq!(g.astar(0, 3, false).unwrap(), vec![0, 1, 3]);
        let _ = std::fs::remove_file(&path);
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
        g.save(&path).unwrap();
        let g2 = Graph::load(&path).unwrap();
        assert_eq!(g2.len(), 3);
        for (saved, loaded) in g.nodes.iter().zip(&g2.nodes) {
            assert_eq!(loaded.pos, saved.pos);
            assert_eq!(loaded.seen, saved.seen);
            assert!((loaded.last_visit - saved.last_visit).abs() < 0.006);
        }
        assert_eq!(g2.edges.borrow().len(), g.edges.borrow().len());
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

    /// A ledge of height `h` across x = `x`: straight grounded hulls that
    /// cross it below the top are blocked; everything else is open. Jump
    /// arcs over the top are therefore invisible to the straight-hull check.
    struct Ledge {
        x: f32,
        top: f32,
    }
    impl Geometry for Ledge {
        fn trace(&self, from: Vec3, to: Vec3) -> Trace {
            self.hull(from, to, false)
        }
        fn hull(&self, from: Vec3, to: Vec3, _duck: bool) -> Trace {
            if (from.x < self.x) != (to.x < self.x) {
                let t = (self.x - from.x) / (to.x - from.x);
                let z = from.z + (to.z - from.z) * t;
                if z < self.top {
                    return Trace {
                        fraction: t,
                        end: from + (to - from) * t,
                        normal: Vec3::X,
                        start_solid: false,
                        all_solid: false,
                        hit: 1,
                    };
                }
            }
            Flat.hull(from, to, false)
        }
        fn hazardous(&self, point: Vec3) -> bool {
            Flat.hazardous(point)
        }
    }

    /// One grounded -> airborne -> grounded traversal of an arc over the
    /// ledge from `a` to `b`, starting grounded at `a` at time `t0`.
    fn jump_over(g: &mut Graph, slot: i32, a: Vec3, b: Vec3, t0: f32, geo: &Ledge) {
        let mid = (a + b) * 0.5 + Vec3::new(0.0, 0.0, 40.0);
        g.observe(slot, a, true, false, t0, geo);
        g.observe(slot, mid, false, false, t0 + 0.3, geo);
        g.observe(slot, b, true, false, t0 + 0.6, geo);
    }

    #[test]
    fn observed_jump_arc_learns_edge_after_evidence() {
        let geo = Ledge {
            x: 100.0,
            top: 64.0,
        };
        let a = Vec3::ZERO;
        let b = Vec3::new(150.0, 0.0, 48.0);
        let mut g = Graph::default();
        // Straight hull is blocked: no walking edge from the arc's landing.
        jump_over(&mut g, 1, a, b, 0.0, &geo);
        assert!(
            g.edges.borrow().is_empty(),
            "single traversal is not trusted"
        );
        // Second observed traversal of the same arc: jump edge learned,
        // ordinary jump (no longjump flag, gap 150 < 170).
        jump_over(&mut g, 2, a, b, 2.0, &geo);
        let flags = g.edges.borrow()[&(0, 1)].flags;
        assert_eq!(flags & FLAG_JUMP, FLAG_JUMP);
        assert_eq!(flags & FLAG_LONGJUMP, 0);
        // Ordinary jumps are usable without the longjump capability.
        assert!(g.astar(0, 1, false).is_some());
    }

    #[test]
    fn long_jump_arc_flagged_and_gated() {
        let geo = Ledge {
            x: 100.0,
            top: 64.0,
        };
        let a = Vec3::ZERO;
        let b = Vec3::new(280.0, 0.0, 32.0);
        let mut g = Graph::default();
        jump_over(&mut g, 1, a, b, 0.0, &geo);
        jump_over(&mut g, 2, a, b, 2.0, &geo);
        let flags = g.edges.borrow()[&(0, 1)].flags;
        assert_eq!(flags & FLAG_JUMP, FLAG_JUMP);
        assert_eq!(flags & FLAG_LONGJUMP, FLAG_LONGJUMP);
        // Wide arc impossible beyond the LJ ceiling is never learned.
        let mut g2 = Graph::default();
        jump_over(
            &mut g2,
            1,
            Vec3::ZERO,
            Vec3::new(400.0, 0.0, 0.0),
            0.0,
            &Ledge {
                x: 100.0,
                top: 64.0,
            },
        );
        jump_over(
            &mut g2,
            2,
            Vec3::ZERO,
            Vec3::new(400.0, 0.0, 0.0),
            2.0,
            &Ledge {
                x: 100.0,
                top: 64.0,
            },
        );
        assert!(g2.edges.borrow().is_empty());
        // And the route gates: with longjump capability the LJ segment is
        // routed and requested; without it, it never appears.
        let mut r_lj = Route::default();
        r_lj.steer(&g, a, Some(b), true, 10.0, &geo);
        assert!(r_lj.jump_request(), "LJ-capable route requests the jump");
        assert!(r_lj.jump_is_longjump());
        let mut r_no = Route::default();
        r_no.steer(&g, a, Some(b), false, 10.0, &geo);
        assert!(!r_no.jump_request(), "no LJ capability, no LJ request");
    }

    #[test]
    fn route_requests_jump_at_takeoff() {
        let geo = Ledge {
            x: 100.0,
            top: 64.0,
        };
        let a = Vec3::ZERO;
        let b = Vec3::new(150.0, 0.0, 48.0);
        let mut g = Graph::default();
        jump_over(&mut g, 1, a, b, 0.0, &geo);
        jump_over(&mut g, 2, a, b, 2.0, &geo);
        let mut r = Route::default();
        // Tick 1: route onto the takeoff. Tick 2: still standing on the
        // takeoff (half-turned, lining up): the request must hold.
        r.steer(&g, a, Some(b), false, 10.0, &geo);
        assert!(r.jump_request(), "at the takeoff of a jump segment");
        assert!(!r.jump_is_longjump(), "ordinary jump, not LJ");
        r.steer(&g, a, Some(b), false, 10.2, &geo);
        assert!(r.jump_request(), "second tick on the takeoff still holds");
        assert_eq!(r.path.len(), 2, "route kept while lining up");
        // Moving far from the takeoff drops the request.
        r.steer(&g, Vec3::new(0.0, 500.0, 0.0), Some(b), false, 10.4, &geo);
        assert!(!r.jump_request(), "moved far from the takeoff");
    }

    #[test]
    fn direct_goal_shortcut_does_not_bypass_blocked_arc() {
        let geo = Ledge {
            x: 100.0,
            top: 64.0,
        };
        let a = Vec3::ZERO;
        let b = Vec3::new(150.0, 0.0, 48.0);
        let mut g = Graph::default();
        jump_over(&mut g, 1, a, b, 0.0, &geo);
        jump_over(&mut g, 2, a, b, 2.0, &geo);
        let mut r = Route::default();
        // Goal within DIRECT_GOAL_DIST, but the straight hull hits the
        // ledge: the shortcut must not clear the route or lose the request.
        let w = r.steer(&g, a, Some(b), false, 10.0, &geo);
        assert!(w.is_finite());
        assert_eq!(r.path.len(), 2, "route through the jump segment kept");
        assert!(r.jump_request(), "jump requested despite nearby goal");
    }

    #[test]
    fn airborne_teleport_is_never_a_jump_edge() {
        let geo = Ledge {
            x: 100.0,
            top: 64.0,
        };
        let a = Vec3::ZERO;
        let b = Vec3::new(150.0, 0.0, 48.0);
        let mut g = Graph::default();
        // Mid-flight the slot teleports: far beyond TELEPORT_SPEED.
        g.observe(1, a, true, false, 0.0, &geo);
        g.observe(1, Vec3::new(2000.0, 0.0, 500.0), false, false, 0.1, &geo);
        g.observe(1, b, true, false, 0.6, &geo);
        jump_over(&mut g, 2, a, b, 2.0, &geo);
        assert!(g.edges.borrow().is_empty(), "teleport arc rejected");
    }

    #[test]
    fn ladder_flight_is_never_a_jump_edge() {
        let geo = Ledge {
            x: 100.0,
            top: 64.0,
        };
        let a = Vec3::ZERO;
        let b = Vec3::new(150.0, 0.0, 48.0);
        let mut g = Graph::default();
        // Same arc shape, but the airborne motion is on a ladder.
        g.observe(1, a, true, false, 0.0, &geo);
        g.observe(
            1,
            (a + b) * 0.5 + Vec3::new(0.0, 0.0, 40.0),
            false,
            true,
            0.3,
            &geo,
        );
        g.observe(1, b, true, false, 0.6, &geo);
        jump_over(&mut g, 2, a, b, 2.0, &geo);
        assert!(g.edges.borrow().is_empty(), "ladder climb is not a jump");
    }

    #[test]
    fn dangerous_landing_is_never_a_jump_edge() {
        // Ledge whose gap floor is lava spanning the landing spot.
        let geo = LavaLedge {
            lo: 140.0,
            hi: 160.0,
            top: 100.0,
        };
        let a = Vec3::ZERO;
        let b = Vec3::new(150.0, 0.0, 48.0);
        let mut g = Graph::default();
        jump_over_lava(&mut g, 1, a, b, 1.0, &geo);
        jump_over_lava(&mut g, 2, a, b, 3.0, &geo);
        assert!(g.edges.borrow().is_empty(), "hazardous landing rejected");
    }

    /// Open hulls everywhere, but a lava pool `lo < x < hi` wide and
    /// `|y| < 80` deep. Walking edges across the pool get learned (hull is
    /// clear, endpoints safe) exactly like stale edges on loaded graphs;
    /// route-time lazy validation via `unsafe_path` must reject them, while
    /// a wide southern detour stays safe.
    struct LavaStrip {
        lo: f32,
        hi: f32,
    }
    impl Geometry for LavaStrip {
        fn trace(&self, from: Vec3, to: Vec3) -> Trace {
            Flat.trace(from, to)
        }
        fn hull(&self, from: Vec3, to: Vec3, duck: bool) -> Trace {
            Flat.hull(from, to, duck)
        }
        fn hazardous(&self, point: Vec3) -> bool {
            point.x > self.lo && point.x < self.hi && point.y.abs() < 80.0
        }
    }

    /// Solid ledge across `lo < x < hi` below `top`, with lava in the gap
    /// (hazardous anywhere inside the band): jump arcs clear the top, so
    /// they are learnable even though the straight hull and the gap floor
    /// are deadly.
    struct LavaLedge {
        lo: f32,
        hi: f32,
        top: f32,
    }
    impl Geometry for LavaLedge {
        fn trace(&self, from: Vec3, to: Vec3) -> Trace {
            self.hull(from, to, false)
        }
        fn hull(&self, from: Vec3, to: Vec3, _duck: bool) -> Trace {
            if (from.x < self.hi) != (to.x < self.hi) {
                let t = (self.lo - from.x) / (to.x - from.x);
                let z = from.z + (to.z - from.z) * t;
                if z < self.top {
                    return Trace {
                        fraction: t,
                        end: from + (to - from) * t,
                        normal: Vec3::X,
                        start_solid: false,
                        all_solid: false,
                        hit: 1,
                    };
                }
            }
            Flat.hull(from, to, false)
        }
        fn hazardous(&self, point: Vec3) -> bool {
            point.x > self.lo && point.x < self.hi
        }
    }

    /// One grounded -> airborne -> grounded traversal over an open gap with
    /// lava underneath, from `a` to `b`, starting grounded at `a`.
    fn jump_over_lava(g: &mut Graph, slot: i32, a: Vec3, b: Vec3, t0: f32, geo: &LavaLedge) {
        let mid = (a + b) * 0.5 + Vec3::new(0.0, 0.0, 40.0);
        g.observe(slot, a, true, false, t0, geo);
        g.observe(slot, mid, false, false, t0 + 0.3, geo);
        g.observe(slot, b, true, false, t0 + 0.6, geo);
    }

    #[test]
    fn route_rejects_unsafe_walking_edges_and_detours() {
        let geo = LavaStrip { lo: 40.0, hi: 60.0 };
        let mut g = Graph::default();
        // Direct corridor crosses the lava strip (edges learned: open hulls,
        // safe endpoints — like loaded graphs); a southern detour avoids it.
        walk(
            &mut g,
            1,
            0.0,
            &[
                Vec3::ZERO,
                Vec3::new(100.0, 0.0, 0.0),
                Vec3::new(200.0, 0.0, 0.0),
            ],
            &geo,
        );
        walk(
            &mut g,
            2,
            3.0,
            &[Vec3::ZERO, Vec3::new(100.0, -200.0, 0.0)],
            &geo,
        );
        walk(
            &mut g,
            2,
            5.0,
            &[Vec3::new(100.0, -200.0, 0.0), Vec3::new(200.0, 0.0, 0.0)],
            &geo,
        );
        assert!(g.edges.borrow().contains_key(&(0, 1)));
        let mut r = Route::default();
        let goal = Vec3::new(250.0, 0.0, 0.0);
        let mut now = 0.0;
        let mut pos = Vec3::ZERO;
        let mut reached = false;
        for _ in 0..40 {
            now += 0.2;
            let wpt = r.steer(&g, pos, Some(goal), false, now, &geo);
            let dir = (wpt - pos).normalize();
            pos += dir * 80.0;
            reached |= pos.distance_squared(goal) < 60.0 * 60.0;
        }
        assert!(
            !g.edges.borrow().contains_key(&(0, 1)),
            "unsafe walking edge dropped at route time"
        );
        assert!(reached, "bot detoured around the lava to the goal");
        // Loaded-graph shape: a walking edge inserted without observation is
        // rejected the same way on its first route validation.
        let mut g2 = Graph::default();
        let a = g2.node_or_create(Vec3::ZERO, 0.0);
        let b = g2.node_or_create(Vec3::new(100.0, 0.0, 0.0), 0.0);
        g2.add_edge(a, b, 0);
        let mut r2 = Route::default();
        r2.steer(
            &g2,
            Vec3::ZERO,
            Some(Vec3::new(150.0, 0.0, 0.0)),
            false,
            0.0,
            &geo,
        );
        assert!(
            g2.edges.borrow().is_empty(),
            "loaded unsafe walking edge dropped on first validation"
        );
    }

    #[test]
    fn jump_edges_over_hazards_stay_usable() {
        let geo = LavaLedge {
            lo: 40.0,
            hi: 60.0,
            top: 64.0,
        };
        let a = Vec3::ZERO;
        let b = Vec3::new(150.0, 0.0, 48.0);
        let mut g = Graph::default();
        jump_over_lava(&mut g, 1, a, b, 0.0, &geo);
        jump_over_lava(&mut g, 2, a, b, 2.0, &geo);
        assert_eq!(
            g.edges.borrow()[&(0, 1)].flags & FLAG_JUMP,
            FLAG_JUMP,
            "jump arc over lava learned"
        );
        let mut r = Route::default();
        r.steer(&g, a, Some(b), false, 10.0, &geo);
        assert!(
            g.edges.borrow().contains_key(&(0, 1)),
            "jump segment is not hazard-validated like a walking edge"
        );
        assert!(
            r.jump_request(),
            "route over the lava keeps the jump request"
        );
    }

    #[test]
    fn jump_flags_survive_save_load() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("pvg_jump_{}.nav", std::process::id()));
        let geo = Ledge {
            x: 100.0,
            top: 64.0,
        };
        let a = Vec3::ZERO;
        let b = Vec3::new(280.0, 0.0, 32.0);
        let mut g = Graph::default();
        jump_over(&mut g, 1, a, b, 0.0, &geo);
        jump_over(&mut g, 2, a, b, 2.0, &geo);
        g.save(&path).unwrap();
        let g2 = Graph::load(&path).unwrap();
        assert_eq!(
            g2.edges.borrow()[&(0, 1)].flags,
            FLAG_JUMP | FLAG_LONGJUMP,
            "jump + LJ flags persist"
        );
        assert!(g2.astar(0, 1, true).is_some(), "routable after load");
        let _ = std::fs::remove_file(&path);

        // Backwards compatibility: a legacy file with plain flags loads as
        // before, unknown flag bits are dropped, known ones survive.
        std::fs::write(
            &path,
            "PVG1\nN 0 0.0 0.0 0.0 1 0.0\nN 1 100.0 0.0 0.0 1 0.0\n\
             E 0 1 100.0 0\nE 1 0 100.0 3\nE 0 1 100.0 4\n",
        )
        .unwrap();
        let g3 = Graph::load(&path).unwrap();
        let e = g3.edges.borrow();
        assert_eq!(e[&(0, 1)].flags, 0, "plain legacy edge unchanged");
        assert_eq!(e[&(1, 0)].flags, FLAG_LONGJUMP | FLAG_JUMP, "3 = LJ+JUMP");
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
            g.observe(
                1,
                Vec3::new(2.7 * i as f32, 0.0, 0.0),
                true,
                false,
                now,
                &Flat,
            );
            now += 0.01;
        }
        assert!(g.edge_count() > 0, "continuous walking forms edges");
        let first = g.nearest_node(Vec3::ZERO).unwrap();
        let last = g.nearest_node(Vec3::new(2.7 * 99.0, 0.0, 0.0)).unwrap();
        assert_ne!(first, last);
        assert!(
            g.astar(first, last, false).is_some(),
            "A* connects the walked path end to end"
        );

        // Death -> respawn jump: far beyond TELEPORT_SPEED, never an edge.
        let mut g2 = Graph::default();
        g2.observe(1, Vec3::ZERO, true, false, 0.0, &Flat);
        g2.observe(1, Vec3::new(1200.0, 0.0, 0.0), true, false, 0.01, &Flat);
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

    /// Fork: start node 0, two reachable choices — node 1 at the origin,
    /// node 2 at +X. Picks root at node 0 (the excluded start).
    fn fork_graph() -> Graph {
        let mut g = Graph::default();
        walk(
            &mut g,
            1,
            0.0,
            &[
                Vec3::new(-150.0, 0.0, 0.0),
                Vec3::ZERO,
                Vec3::new(150.0, 0.0, 0.0),
            ],
            &Flat,
        );
        g.nodes[1].last_visit = 20.0;
        g.nodes[2].last_visit = 10.0;
        g
    }

    fn pick(g: &Graph, r: &mut Route, lj: bool) -> Option<u32> {
        g.pick_roam(
            0,
            100.0,
            Vec3::ZERO,
            Vec3::ZERO,
            None,
            &[],
            &r.recent[..r.recent_len],
            lj,
            &mut r.roam_scratch,
        )
    }

    #[test]
    fn recent_sample_redirects_roam_and_expires() {
        let g = fork_graph();
        let mut r = Route::default();
        // Node 2 is staler: the baseline pick with no personal history.
        assert_eq!(pick(&g, &mut r, false), Some(2));
        // Fresh personal samples right at node 2: leave it, take node 1.
        for i in 0..3usize {
            r.recent[i] = (g.nodes[2].pos, 99.0);
        }
        r.recent_len = 3;
        assert_eq!(
            pick(&g, &mut r, false),
            Some(1),
            "recently paced area is left"
        );
        // The same samples past RECENT_WINDOW: expired, node 2 wins again.
        for s in &mut r.recent[..3] {
            s.1 = 100.0 - RECENT_WINDOW - 0.5;
        }
        assert_eq!(
            pick(&g, &mut r, false),
            Some(2),
            "expired sample stops biasing"
        );
        // Future stamps (previous map epoch) never count as visits.
        for s in &mut r.recent[..3] {
            s.1 = 150.0;
        }
        assert_eq!(pick(&g, &mut r, false), Some(2), "old-epoch stamp ignored");
    }

    #[test]
    fn roam_still_picks_when_one_choice_was_recently_visited() {
        let mut g = fork_graph();
        // Push the second choice past the personal radius; samples at node
        // 1 shade it (distance ~0) but cannot reach node 2 (500u > 400).
        g.nodes[2].pos = Vec3::new(500.0, 0.0, 0.0);
        g.nodes[1].last_visit = 50.0; // staler: baseline pick
        g.nodes[2].last_visit = 90.0;
        let mut r = Route::default();
        assert_eq!(pick(&g, &mut r, true), Some(1));
        for i in 0..3usize {
            r.recent[i] = (g.nodes[1].pos, 99.0);
        }
        r.recent_len = 3;
        assert_eq!(
            pick(&g, &mut r, true),
            Some(2),
            "nearby-only fallback: the choice outside the shaded radius wins"
        );
    }

    #[test]
    fn different_personal_histories_pick_different_nodes() {
        let g = fork_graph();
        let mut a = Route::default();
        a.recent[0] = (g.nodes[1].pos, 99.0);
        a.recent_len = 1;
        let mut b = Route::default();
        b.recent[0] = (g.nodes[2].pos, 99.0);
        b.recent_len = 1;
        assert_eq!(pick(&g, &mut a, false), Some(2));
        assert_eq!(
            pick(&g, &mut b, false),
            Some(1),
            "opposite history, opposite pick"
        );
    }

    #[test]
    fn roam_follows_directed_reachability() {
        let mut g = Graph::default();
        walk(
            &mut g,
            1,
            0.0,
            &[Vec3::ZERO, Vec3::new(150.0, 0.0, 0.0)],
            &Flat,
        );
        // Disconnected older cluster, linked internally: must never be a
        // roam target because no directed edge leads to it from node 0.
        walk(
            &mut g,
            2,
            5.0,
            &[Vec3::new(800.0, 800.0, 0.0), Vec3::new(900.0, 800.0, 0.0)],
            &Flat,
        );
        let mut r = Route::default();
        assert_eq!(
            pick(&g, &mut r, false),
            Some(1),
            "reachable via the directed edge"
        );
        g.remove_edge(0, 1);
        assert_eq!(
            pick(&g, &mut r, false),
            None,
            "no directed edge: the old cluster is not picked either"
        );
    }

    #[test]
    fn roam_respects_longjump_gate() {
        let mut g = Graph::default();
        // 300u gap: connected only through a longjump edge.
        walk(
            &mut g,
            1,
            0.0,
            &[Vec3::new(200.0, 200.0, 0.0), Vec3::new(500.0, 200.0, 0.0)],
            &Flat,
        );
        let mut r = Route::default();
        assert_eq!(
            pick(&g, &mut r, false),
            None,
            "longjump-only neighbor unreachable on foot"
        );
        assert_eq!(
            pick(&g, &mut r, true),
            Some(1),
            "reachable when longjump allowed"
        );
    }

    /// A room district (district (0,0), nodes 2..6) whose only way out toward
    /// the far district runs backwards along the corridor (nodes 1, 0). The
    /// bot has paced in the room, so every room node is shaded by district;
    /// the far node is much staler and must win despite the U-turn cost.
    fn room_loop_graph() -> Graph {
        let mut g = Graph::default();
        walk(
            &mut g,
            1,
            0.0,
            &[
                Vec3::new(-450.0, 0.0, 0.0),
                Vec3::new(-300.0, 0.0, 0.0),
                Vec3::new(-150.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(150.0, 0.0, 0.0),
                Vec3::new(150.0, 150.0, 0.0),
                Vec3::new(0.0, 150.0, 0.0),
            ],
            &Flat,
        );
        // The escape must have been traversed in the outbound direction.
        walk(
            &mut g,
            2,
            1.0,
            &[
                Vec3::ZERO,
                -150.0 * Vec3::X,
                -300.0 * Vec3::X,
                -450.0 * Vec3::X,
            ],
            &Flat,
        );
        // The exit leads to a junction, not an empty cul-de-sac.
        let exit = -450.0 * Vec3::X;
        walk(
            &mut g,
            3,
            97.0,
            &[exit, exit + Vec3::Y * 100.0, exit, exit - Vec3::Y * 100.0],
            &Flat,
        );
        // Room nodes mildly stale, far node much staler.
        for n in &mut g.nodes[3..7] {
            n.last_visit = 80.0;
        }
        g.nodes[0].last_visit = 0.0;
        g
    }

    #[test]
    fn busy_zone_attracts_over_equally_stale_dead_zone() {
        let mut g = fork_graph();
        g.nodes[1].last_visit = 50.0;
        g.nodes[2].last_visit = 50.0;
        let mut xp = crate::experience::Experience::default();
        // Node 1: own death; node 2: witnessed fight (kill + sightings —
        // sight records activity at the seen enemy's position, so the enemy
        // must be at node 2).
        xp.hurt(g.nodes[1].pos, 100.0);
        xp.kill(g.nodes[2].pos);
        xp.sight(g.nodes[1].pos, g.nodes[2].pos, 99.0);
        xp.sight(
            g.nodes[1].pos + Vec3::new(20.0, 0.0, 0.0),
            g.nodes[2].pos,
            99.5,
        );
        let mut r = Route::default();
        assert_eq!(
            g.pick_roam(
                0,
                100.0,
                Vec3::ZERO,
                Vec3::ZERO,
                Some(&xp),
                &[],
                &[],
                false,
                &mut r.roam_scratch,
            ),
            Some(2),
            "activity pulls patrol toward the busy zone over the dead one"
        );
    }

    #[test]
    fn room_loop_escapes_via_reverse_corridor() {
        let g = room_loop_graph();
        let mut r = Route::default();
        // Paced in the room district: three 1 Hz samples inside it.
        for i in 0..3usize {
            r.recent[i] = (Vec3::new(50.0 + 30.0 * i as f32, 50.0, 0.0), 99.0);
        }
        r.recent_len = 3;
        // Facing deeper into the room (+X): the escape is a reverse move.
        let t = g.pick_roam(
            3,
            100.0,
            Vec3::new(10.0, 10.0, 0.0),
            Vec3::X,
            None,
            &[],
            &r.recent[..r.recent_len],
            false,
            &mut r.roam_scratch,
        );
        assert_eq!(
            t,
            Some(0),
            "stale far district wins through the reverse corridor"
        );
        // Commitment: roam_node holds the escaped-to target across calls.
        let xp = crate::experience::Experience::default();
        r.heading = Vec3::X;
        let t1 = r.roam_node(&g, 3, Vec3::new(10.0, 10.0, 0.0), 100.0, &xp, false);
        let t2 = r.roam_node(&g, 3, Vec3::new(10.0, 10.0, 0.0), 100.5, &xp, false);
        assert_eq!(t1, Some(0));
        assert_eq!(t2, Some(0), "commitment keeps the escape target");
    }

    #[test]
    fn two_bots_reserve_different_districts() {
        let mut g = Graph::default();
        // 150-unit hops keep every edge walkable on foot (no longjump), so
        // the reachability flood marks the terminals. Intermediates are
        // stamped fresh so each bot has exactly one stale candidate: its
        // far terminal (node 9 for A, node 18 for B).
        let lane = |g: &mut Graph, slot: i32, axis: usize| {
            let points: Vec<Vec3> = (0..=10)
                .map(|i| {
                    let mut p = Vec3::ZERO;
                    p[axis] = 150.0 * i as f32;
                    p
                })
                .collect();
            walk(g, slot, 0.0, &points, &Flat);
        };
        lane(&mut g, 1, 0);
        lane(&mut g, 2, 1);
        for i in (1..9).chain(10..18) {
            g.nodes[i].last_visit = 100.0;
        }
        g.nodes[9].last_visit = 0.0;
        g.nodes[18].last_visit = 0.0;
        let xp = crate::experience::Experience::default();
        let mut a = Route::default();
        let mut b = Route::default();
        let ta = a.roam_node(&g, 0, Vec3::ZERO, 100.0, &xp, false);
        let tb = b.roam_node(&g, 0, Vec3::ZERO, 100.0, &xp, false);
        assert_eq!(ta, Some(9), "equal scores: the first candidate wins");
        assert_eq!(
            tb,
            Some(18),
            "bot B's pick is spread away from bot A's reserved district"
        );
        // Reservations expire: a later picker can take the first district.
        let mut c = Route::default();
        let tc = c.roam_node(&g, 0, Vec3::ZERO, 100.0 + RESERVE_TTL + 1.0, &xp, false);
        assert_eq!(tc, Some(9), "expired reservation stops biasing");
    }

    #[test]
    fn explore_avoids_personally_recent_area() {
        let mut r = Route::default();
        let now = 50.0;
        // The bot paced toward +X in the last seconds; free exploration
        // must not commit straight back into that footprint.
        for i in 0..4u32 {
            r.recent[i as usize] = (Vec3::new(120.0 + 60.0 * i as f32, 0.0, 0.0), now - 1.0);
        }
        r.recent_len = 4;
        r.heading = Vec3::X;
        let wp = r.explore(Vec3::ZERO, None, false, now, &Flat);
        let dir = (wp - Vec3::ZERO).normalize();
        assert!(
            dir.dot(Vec3::X) < 0.5,
            "explore turned away from its own recent region, dir {dir}"
        );
    }

    /// Junction J at the origin (3-way: corridor, d-branch, e-ring); a real
    /// two-way corridor C1..C5 along +X that dead-ends; a through ring
    /// J -> D1 -> D2 -> F -> E2 -> E1 -> J plus a stub Fa re-walked late so
    /// only the corridor is stale when patrol picks.
    fn junction_map() -> Graph {
        let mut g = Graph::default();
        let j = Vec3::ZERO;
        let c: Vec<Vec3> = (1..=5)
            .map(|i| Vec3::new(100.0 * i as f32, 0.0, 0.0))
            .collect();
        let d1 = Vec3::new(0.0, 100.0, 0.0);
        let d2 = Vec3::new(-100.0, 100.0, 0.0);
        let f = Vec3::new(-200.0, 100.0, 0.0);
        let e2 = Vec3::new(-200.0, 0.0, 0.0);
        let e1 = Vec3::new(-100.0, 0.0, 0.0);
        let fa = Vec3::new(-300.0, 100.0, 0.0);
        // Two-way corridor: walk in, then walk back out.
        let mut there = vec![j];
        there.extend(c.iter().copied());
        walk(&mut g, 1, 0.0, &there, &Flat);
        let mut back = there.clone();
        back.reverse();
        walk(&mut g, 2, 20.0, &back, &Flat);
        // Through ring, walked both ways so every edge is two-way.
        walk(&mut g, 1, 40.0, &[j, d1, d2, f], &Flat);
        walk(&mut g, 2, 60.0, &[f, e2, e1, j], &Flat);
        walk(&mut g, 2, 80.0, &[j, e1, e2, f], &Flat);
        walk(&mut g, 1, 100.0, &[f, d2, d1, j], &Flat);
        // Fresh activity on the stub late: the corridor stays the stalest
        // branch, so plain staleness alone cannot explain avoidance.
        walk(&mut g, 1, 195.0, &[f, fa], &Flat);
        walk(&mut g, 2, 197.0, &[f, fa], &Flat);
        g
    }

    /// Node ids in `junction_map`: 0 = junction, 1..=5 = dead corridor.
    #[test]
    fn patrol_prefers_through_route_over_dead_chain() {
        let g = junction_map();
        let xp = crate::experience::Experience::default();
        let mut r = Route::default();
        r.roam_node(&g, 0, Vec3::ZERO, 200.0, &xp, false);
        let t = r.roam_target.expect("picked a roam target");
        assert!(
            !(1..=5).contains(&t),
            "patrol committed to dead corridor node {t}"
        );
    }

    #[test]
    fn loop_chain_is_not_dismissed_as_dead_end() {
        let mut g = Graph::default();
        let j = Vec3::ZERO;
        let ring: Vec<Vec3> = (1..=3)
            .map(|i| Vec3::new(100.0 * i as f32, 0.0, 0.0))
            .collect();
        let mut fwd = vec![j];
        fwd.extend(ring.iter().copied());
        walk(&mut g, 1, 0.0, &fwd, &Flat);
        // Walk the ring both ways around so every edge is two-way.
        walk(&mut g, 2, 20.0, &[j, ring[2], ring[1], ring[0], j], &Flat);
        walk(&mut g, 1, 40.0, &[ring[2], j], &Flat);
        // Nodes 1..=3 form J -> 1 -> 2 -> 3 -> J: every node has a loop way
        // around, so none may read as a terminal chain.
        for id in 1..=3 {
            assert!(!dead_end_target(&g, id), "loop node {id} flagged dead");
        }
        let xp = crate::experience::Experience::default();
        let mut r = Route::default();
        r.roam_node(&g, 0, Vec3::ZERO, 200.0, &xp, false);
        let t = r.roam_target.expect("picked a roam target");
        assert!((1..=3).contains(&t), "loop node {t} avoided anyway");
    }

    #[test]
    fn explicit_goal_routes_through_dead_corridor() {
        let g = junction_map();
        let mut r = Route::default();
        let wp = r.steer(
            &g,
            Vec3::ZERO,
            Some(Vec3::new(500.0, 0.0, 0.0)),
            false,
            200.0,
            &Flat,
        );
        assert_eq!(
            wp,
            Vec3::new(100.0, 0.0, 0.0),
            "a real goal routes into the corridor regardless"
        );
    }

    #[test]
    fn committed_patrol_turns_back_out_of_visible_dead_end() {
        let g = junction_map();
        let mut r = Route::default();
        // Force the commitment the no-alternative fallback allows: the bot
        // is already patrolling into the corridor.
        r.roam_target = Some(5);
        r.roam_since = 200.0;
        r.roam_dead = true;
        let wp1 = r.steer(&g, Vec3::ZERO, None, false, 200.0, &Flat);
        assert_eq!(
            wp1,
            Vec3::new(100.0, 0.0, 0.0),
            "first leg walks the corridor"
        );
        // Halfway in, the terminal end is clearly visible and empty: reverse
        // toward the junction now instead of walking to the wall and back.
        let wp2 = r.steer(&g, wp1, None, false, 200.5, &Flat);
        assert_eq!(wp2, Vec3::ZERO, "turned back toward the junction");
        // And it does not reacquire the same dead branch afterwards.
        r.steer(&g, wp2, None, false, 201.0, &Flat);
        let t = r.roam_target;
        assert!(
            !matches!(t, Some(n) if (1..=5).contains(&n)),
            "reacquired the dead corridor: {t:?}"
        );
    }

    /// Straight corridor: nodes on the x axis, mutual walk edges.
    fn line_graph(xs: &[f32]) -> Graph {
        let mut g = Graph::default();
        let mut ids = Vec::new();
        for &x in xs {
            ids.push(g.node_or_create(Vec3::new(x, 0.0, 0.0), 0.0));
        }
        for w in ids.windows(2) {
            g.add_edge(w[0], w[1], 0);
            g.add_edge(w[1], w[0], 0);
        }
        g
    }

    #[test]
    fn goal_change_replans_immediately_despite_throttle() {
        let g = line_graph(&[0.0, 200.0, 400.0, 600.0, 800.0]);
        let mut r = Route::default();
        let wp1 = r.steer(
            &g,
            Vec3::ZERO,
            Some(Vec3::new(600.0, 0.0, 0.0)),
            false,
            10.0,
            &Flat,
        );
        assert_eq!(r.astar_calls, 1);
        assert_eq!(wp1, Vec3::new(200.0, 0.0, 0.0));
        // Goal moved beyond the change threshold inside the A* throttle
        // window: the replan must not be deferred to the fallback heading.
        let wp2 = r.steer(
            &g,
            Vec3::new(200.0, 0.0, 0.0),
            Some(Vec3::new(800.0, 0.0, 0.0)),
            false,
            10.05,
            &Flat,
        );
        assert_eq!(r.astar_calls, 2, "changed goal replans past the throttle");
        assert_eq!(wp2, Vec3::new(400.0, 0.0, 0.0), "the new course is routed");
    }

    #[test]
    fn roam_target_with_fight_activity_survives_fresh_visit() {
        let g = line_graph(&[0.0, 300.0, 600.0]);
        let mut g = g;
        g.nodes[2].last_visit = 100.0;
        let mut xp = crate::experience::Experience::default();
        xp.sight(Vec3::new(300.0, 0.0, 0.0), g.nodes[2].pos, 99.5);
        let mut r = Route::default();
        r.roam_target = Some(2);
        r.roam_since = 100.0;
        assert_eq!(
            r.roam_node(&g, 0, Vec3::new(40.0, 0.0, 0.0), 100.0, &xp, false),
            Some(2),
            "a fight-active target survives the fresh-visit flag"
        );
        let mut r2 = Route::default();
        r2.roam_target = Some(2);
        r2.roam_since = 100.0;
        assert_ne!(
            r2.roam_node(
                &g,
                0,
                Vec3::new(40.0, 0.0, 0.0),
                100.0,
                &xp_default(),
                false
            ),
            Some(2),
            "without activity the fresh target is re-picked"
        );
    }

    fn xp_default() -> crate::experience::Experience {
        crate::experience::Experience::default()
    }

    #[test]
    fn dead_end_turnback_respects_activity_ahead() {
        let g = line_graph(&[0.0, 150.0, 300.0]);
        assert!(dead_end_target(&g, 2), "premise: node 2 dead-ends");
        let route = || Route {
            path: vec![0, 1, 2],
            idx: 2,
            roam_dead: true,
            dead_gate: 0.0,
            last_goal: None,
            ..Route::default()
        };
        let mut r = route();
        assert_eq!(
            r.steer_with_experience(
                &g,
                Vec3::new(150.0, 0.0, 0.0),
                None,
                false,
                50.0,
                &Flat,
                &xp_default()
            ),
            Vec3::ZERO,
            "empty dead end still turns back early"
        );
        let mut r2 = route();
        let mut xp = crate::experience::Experience::default();
        xp.sight(Vec3::new(150.0, 0.0, 0.0), g.nodes[2].pos, 49.5);
        assert_eq!(
            r2.steer_with_experience(
                &g,
                Vec3::new(150.0, 0.0, 0.0),
                None,
                false,
                50.0,
                &Flat,
                &xp
            ),
            Vec3::new(300.0, 0.0, 0.0),
            "activity ahead keeps the course"
        );
    }

    #[test]
    fn orbit_escape_keeps_a_freshly_committed_destination() {
        let g = line_graph(&[0.0, 300.0]);
        let mut r = Route {
            has_pos: true,
            last_pos: Vec3::new(160.0, 0.0, 0.0),
            anchor: Vec3::new(150.0, 0.0, 0.0),
            anchor_since: 50.0 - ORBIT_TIME,
            path: vec![1],
            idx: 0,
            progress_wp: 1,
            progress_best: 100.0,
            progress_since: 40.0,
            roam_target: Some(1),
            roam_since: 49.0,
            last_goal: None,
            ..Route::default()
        };
        let _ = r.steer(&g, Vec3::new(150.0, 0.0, 0.0), None, false, 50.0, &Flat);
        assert_eq!(
            r.roam_target,
            Some(1),
            "fresh destination survives the escape"
        );
        assert_eq!(
            r.ignore_goal_until,
            50.0 + ORBIT_ESCAPE_TIME,
            "the escape itself still fired"
        );
    }

    #[test]
    fn progressing_pursuit_is_not_orbit_suppressed() {
        let g = line_graph(&[0.0, 300.0, 600.0, 900.0, 1200.0]);
        let goal = Vec3::new(1200.0, 0.0, 0.0);
        let mut r = Route {
            has_pos: true,
            last_pos: Vec3::new(160.0, 0.0, 0.0),
            anchor: Vec3::new(150.0, 0.0, 0.0),
            anchor_since: 50.0 - ORBIT_TIME,
            path: vec![1, 2, 3],
            idx: 1,
            progress_wp: 2,
            progress_best: -1.0,
            progress_since: 50.0,
            last_goal: Some(goal),
            ..Route::default()
        };
        let wp = r.steer(
            &g,
            Vec3::new(150.0, 0.0, 0.0),
            Some(goal),
            false,
            50.0,
            &Flat,
        );
        assert_eq!(wp, Vec3::new(600.0, 0.0, 0.0), "pursuit keeps its waypoint");
        assert_eq!(
            r.ignore_goal_until, 0.0,
            "no orbit escape while progressing"
        );
        assert_eq!(r.path.len(), 3, "the route stays intact");
    }
}
