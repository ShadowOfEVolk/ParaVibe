//! Persistent combat experience: per-profile spatial memory of kills,
//! danger, vantage points and travel corridors. Learn from own events only
//! (own kills, own damage, genuinely observed sightings); no omniscience.

use std::collections::HashMap;
use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;

use glam::Vec3;

use crate::world::{Geometry, Item, Player, Profile};

/// Spatial cell size (Quake units).
const CELL: f32 = 128.0;
/// Enemy moves faster than this (gauss boost / longjump): corridor traffic.
const FAST_SPEED: f32 = 400.0;
/// Ordinary run speed (270): repeated passes still build traffic.
const RUN_SPEED: f32 = 200.0;
/// A previous enemy mark older than this no longer measures real speed.
const PREV_KEEP_S: f32 = 5.0;
/// Same encounter while the enemy stays put or we re-observe within this gap.
const ENCOUNTER_GAP: f32 = 2.0;
const ENCOUNTER_MOVE: f32 = 160.0;
/// Continuous empty seconds at a spot after which it is skipped until a
/// fresh contact (sighting, kill or visible visit) resets the counter.
const EMPTY_LIMIT_S: f32 = 10.0;
/// Max seconds credited to a single visit call (guards against time jumps).
const EMPTY_GAP_CAP_S: f32 = 1.0;
/// Brain holds within this radius of the goal; visits inside it count for
/// the cell even if the coordinates land in a neighbouring cell.
const VISIT_RADIUS: f32 = 48.0;
/// Hotspot grid: static spots (Gauss/LJ pads, crossings) enemies revisit.
const HOT_CELL: f32 = 64.0;
const HOTSPOT_MATURE: u32 = 3;
const MAX_HOTSPOTS: usize = 64;
/// Hard cap on persisted/tracked cells; save keeps the highest-scoring.
const MAX_CELLS: usize = 2048;
/// Score below this is not a worthwhile experience goal.
const MIN_SCORE: f32 = 20.0;
/// Serialization: 10 f32 + 2 u32 per cell.
const CELL_BYTES: usize = 48;
/// File format version.
const VERSION: u32 = 2;
/// Kills from one perch while continuously holding it before rotating away
/// (an exposed successful perch draws revenge).
const ROTATE_KILLS: u32 = 4;
/// Seconds a rotated perch stays excluded from goal selection.
const ROTATE_COOLDOWN_S: f32 = 15.0;
/// Gap between perch kills within which the streak continues.
const KILL_STREAK_GAP: f32 = 30.0;
/// Real held presence (from visit deltas) before kills count as a streak.
const MIN_HOLD_S: f32 = 1.0;
/// Learned item respawn intervals outside this band are not observations.
const RESPAWN_MIN_S: f32 = 4.0;
const RESPAWN_MAX_S: f32 = 120.0;
/// Consistent interval observations needed before a learned value is used.
const RESPAWN_SAMPLES: u32 = 2;
/// Only tightly cadenced observations (0.4s drive loop) extend the watch
/// window: a blind gap breaks available -> absent -> available continuity.
const OBS_GAP_S: f32 = 1.5;
/// Known pickup spots / respawn observations retained.
const MAX_ITEM_SPOTS: usize = 256;
/// Pickup knowledge is keyed by quantized position + classname, not id.
const ITEM_CELL: f32 = 16.0;
/// Gauss weapon bit / ammo slot (keep in sync with strategy.rs).
const GAUSS_WBIT: u32 = 9;
const GAUSS_AMMO_SLOT: usize = 9;
/// Half-life of learned personal danger (seconds); persisted magnitudes are
/// decayed to the current clock on save, transiently folded on touch.
const DANGER_HALF_LIFE: f32 = 42.0;
/// Witnessed-fight ring capacity: bounded, overwritten oldest-first.
const WITNESS_CAP: usize = 24;
/// Seconds a witnessed fight keeps pulling patrol goals before it fades.
const WITNESS_FADE_S: f32 = 90.0;
/// Radius around a witnessed fight where activity is felt.
const WITNESS_RADIUS: f32 = 320.0;

fn cell_key(p: Vec3, size: f32) -> (i32, i32, i32) {
    (
        (p.x / size).floor() as i32,
        (p.y / size).floor() as i32,
        (p.z / size).floor() as i32,
    )
}

fn finite(v: Vec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

/// HLDM weapon bits: real guns are 1<<2..=1<<11 (crowbar 1<<1 and the suit
/// bit 31 never fire; the Gauss gun is GAUSS_WBIT).
const GUN_BITS: u32 = 0b1111_1111_1100;

/// Shared ranged+loaded gate for camping (goal selection and overlook
/// aiming): melee-only bots or a Gauss with no cells must rotate and fetch.
pub(crate) fn camp_ready(me: &Player) -> bool {
    let guns = me.weapons & GUN_BITS;
    guns != 0 && !(guns == 1 << GAUSS_WBIT && me.ammo[GAUSS_AMMO_SLOT] <= 0)
}

#[derive(Clone, Debug, Default)]
struct Cell {
    /// Representative grounded bot position for this cell.
    pos: Vec3,
    /// Where movement was observed from here; intercept/watch anchor.
    traffic_pos: Vec3,
    /// EMA reward for firing/killing from here (grounded firing position).
    kills: f32,
    /// EMA of distinct enemy encounters observed from here (vantage).
    vantage: f32,
    /// Observed throughput: repeated passes, fast movers, runs at hotspots.
    traffic: f32,
    /// 0..100, from damage taken here.
    danger: f32,
    /// Transient decay anchor, never persisted: NaN until the first fold,
    /// which anchors loaded magnitudes to the first real simulation time.
    danger_at: f32,
    visits: u32,
    seen: u32,
    /// Continuous seconds of no contact while we are at/holding this spot;
    /// transient, never persisted (fresh contact resets it).
    empty_seconds: f32,
    /// Time anchor for visit deltas; transient, never persisted.
    last_touch: f32,
    // Transient below: never persisted.
    /// Accumulated real seconds actually present at this spot.
    hold: f32,
    /// Time of the last streak-counted kill from this spot.
    last_kill: f32,
    /// Consecutive real kills from this perch while holding it.
    streak: u32,
    /// Until this clock time the perch is rotated away from (exposed).
    cooldown_until: f32,
}

/// One observed pickup spot: location knowledge + learned respawn timing.
#[derive(Clone, Debug, Default)]
struct SpotObs {
    /// Ever seen in line of sight at this spot.
    known: bool,
    /// Classname (kept for the serialized name-based v2 format).
    name: String,
    /// EMA of observed taken -> respawned intervals.
    interval: f32,
    /// Consistent observations folded into `interval`.
    samples: u32,
    /// Last clock time the item was seen unavailable (LOS).
    taken_at: Option<f32>,
    /// Last clock time the item was seen available (LOS).
    last_available: Option<f32>,
    /// Last observation of any kind.
    last_seen: Option<f32>,
}

/// Stable 64-bit FNV-1a class hash: allocation-free hot-path keying; the
/// name itself is only stored for the name-based save format.
fn class_hash(name: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in name.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

impl Cell {
    /// Learned magnitude. No decay for time away from the spot: erosion
    /// happened in past sessions and is already baked into the EMAs, so
    /// experience stays attractive right after a restart.
    fn value(&self) -> f32 {
        self.kills * 0.5 + self.vantage * 0.35 + self.traffic * 0.4
    }

    /// Fold elapsed time into the stored danger magnitude (lazy decay, no
    /// exp at lookup). Anchored at the cell's own anchor, or — for loaded
    /// magnitudes never touched — at the global first-simulation anchor.
    /// Ordinary touches never reset the anchor, they only continue decay
    /// from it.
    fn fold_danger(&mut self, now: f32, base: f32) {
        // Events stamped before the first clock advance (load/start) must
        // not accrue phantom decay from time zero: never decay from earlier
        // than the global first-simulation anchor.
        let base = if self.danger_at.is_finite() {
            self.danger_at.max(base)
        } else {
            base
        };
        if now.is_finite() && now > base && self.danger > 0.0 {
            self.danger *= 0.5f32.powf((now - base) / DANGER_HALF_LIFE);
        }
        self.danger_at = now;
    }
}

/// Spatial experience memory for one bot profile on one map.
#[derive(Debug)]
pub(crate) struct Experience {
    cells: HashMap<(i32, i32, i32), Cell>,
    /// Revisited movement spots (Gauss/LJ pads, crossings): pos + pass count.
    hotspots: HashMap<(i32, i32, i32), (Vec3, u32)>,
    clock: f32,
    // Current tracked encounter (dedup frame spam, measure sustained speed).
    enc_from: Vec3,
    enc_last: f32,
    /// Real previous enemy mark for speed, or None before first contact /
    /// after the trail went cold.
    prev: Option<(Vec3, f32)>,
    /// Pickup spots observed in line of sight: quantized pos + stable class
    /// hash (never the entity id).
    items: HashMap<((i32, i32, i32), u64), SpotObs>,
    /// Fixed ring of recently witnessed personal fights (own fresh
    /// sightings, damage taken): overwritten oldest-first, never grown.
    witnesses: [(Vec3, f32); WITNESS_CAP],
    witness_i: usize,
    /// Transient, never persisted: the first real simulation time after
    /// load/start. Loaded danger magnitudes decay from this instant even
    /// if their cells are never touched again.
    load_anchor: f32,
}

impl Default for Experience {
    fn default() -> Self {
        Experience {
            cells: HashMap::default(),
            hotspots: HashMap::default(),
            clock: 0.0,
            enc_from: Vec3::default(),
            enc_last: f32::NAN,
            prev: None,
            items: HashMap::default(),
            witnesses: [(Vec3::ZERO, f32::NEG_INFINITY); WITNESS_CAP],
            witness_i: 0,
            load_anchor: f32::NAN,
        }
    }
}

impl Experience {
    fn touch(&mut self, key: (i32, i32, i32), pos: Vec3, now: f32) -> &mut Cell {
        let anchor = self.load_anchor;
        let cell = self.cells.entry(key).or_insert_with(|| Cell {
            pos,
            ..Cell::default()
        });
        cell.fold_danger(now, anchor);
        cell.last_touch = now;
        cell
    }

    /// Advance the simulation clock; the first advance after load/start
    /// anchors decay of all loaded magnitudes to real simulation time.
    fn advance_clock(&mut self, now: f32) {
        self.clock = self.clock.max(now);
        if !self.load_anchor.is_finite() {
            self.load_anchor = self.clock;
        }
    }

    /// Decay-corrected danger magnitude as of the current clock, whether or
    /// not the cell has been touched recently. One view shared by lookups
    /// and persistence, so a saved magnitude matches what was observed.
    fn danger_now(&self, c: &Cell) -> f32 {
        let base = if c.danger_at.is_finite() {
            c.danger_at.max(self.load_anchor)
        } else {
            self.load_anchor
        };
        if c.danger > 0.0 && base.is_finite() && self.clock > base {
            c.danger * 0.5f32.powf((self.clock - base) / DANGER_HALF_LIFE)
        } else {
            c.danger
        }
    }

    /// Record a personally witnessed fight location in the bounded ring.
    fn witness(&mut self, pos: Vec3, now: f32) {
        if !finite(pos) || !now.is_finite() {
            return;
        }
        self.witnesses[self.witness_i % WITNESS_CAP] = (pos, now);
        self.witness_i = self.witness_i.wrapping_add(1);
    }

    pub(crate) fn sight(&mut self, origin: Vec3, enemy: Vec3, now: f32) {
        if !finite(origin) || !finite(enemy) || !now.is_finite() || now < 0.0 {
            return;
        }
        self.advance_clock(now);
        // Frame spam / same standing enemy: only a fresh encounter counts.
        // Movement is measured from the encounter start, so a mover crossing
        // the threshold opens a new encounter even between frames.
        let gap = if self.enc_last.is_finite() {
            now - self.enc_last
        } else {
            f32::INFINITY
        };
        let moved = enemy.distance(self.enc_from);
        let fresh = !self.enc_last.is_finite() || gap >= ENCOUNTER_GAP || moved >= ENCOUNTER_MOVE;
        if !fresh {
            self.enc_last = now;
            return; // re-observation of a known encounter: no reward spam
        }
        // Speed only from a real, recent previous mark — never from zero.
        let speed = match self.prev {
            Some((p, t)) if now > t && now - t <= PREV_KEEP_S => enemy.distance(p) / (now - t),
            _ => 0.0,
        };
        self.prev = Some((enemy, now));
        let fast = speed > FAST_SPEED;
        let running = speed >= RUN_SPEED; // plain 270 run counts
        let dir = (enemy - self.enc_from).normalize_or_zero();
        // Movement heading into a known hotspot (approach to Gauss/LJ pad).
        let approaching = dir != Vec3::ZERO
            && self.hotspots.values().any(|(p, n)| {
                *n >= HOTSPOT_MATURE
                    && p.distance(enemy) < 384.0
                    && (p - enemy).normalize_or_zero().dot(dir) > 0.5
            });
        self.enc_from = enemy;
        self.enc_last = now;

        // Revisited static spot: enemies come back here (Gauss/LJ, crossings).
        let hot = cell_key(enemy, HOT_CELL);
        if let Some((p, n)) = self.hotspots.get_mut(&hot) {
            *p = enemy;
            *n = n.saturating_add(1);
        } else if self.hotspots.len() < MAX_HOTSPOTS {
            self.hotspots.insert(hot, (enemy, 1));
        }

        let key = cell_key(origin, CELL);
        let cell = self.touch(key, origin, now);
        cell.seen += 1;
        cell.vantage = (cell.vantage * 0.9 + 1.0).min(20.0);
        cell.empty_seconds = 0.0; // fresh contact at this exact spot
        cell.traffic_pos = enemy; // observe point kept apart from bot position
        // Traffic: frequent passes count even at plain run speed; fast
        // movers and runs into known hotspots weigh more.
        let mut t = 0.0f32;
        if running {
            t += 0.5;
        }
        if fast {
            t += 2.0;
        }
        if approaching {
            t += 1.5;
        }
        cell.traffic = (cell.traffic * 0.85 + t).min(20.0);
        // A fresh sighting is a personally witnessed fight marker; frame
        // spam re-observations above never reach this point.
        self.witness(enemy, now);
    }

    pub(crate) fn kill(&mut self, pos: Vec3) {
        if !finite(pos) {
            return;
        }
        let now = self.clock;
        let cell = self.touch(cell_key(pos, CELL), pos, now);
        cell.kills = (cell.kills * 0.9 + 10.0).min(30.0);
        cell.empty_seconds = 0.0; // enemy was right here moments ago
        // Perch streak: only real kills while continuously holding the spot
        // (real held time + spread in time) count; frame-spam training at
        // one clock instant never triggers the rotation.
        let continued = cell.hold >= MIN_HOLD_S
            && now > cell.last_kill
            && now - cell.last_kill <= KILL_STREAK_GAP;
        cell.streak = if continued { cell.streak + 1 } else { 1 };
        cell.last_kill = now;
        if cell.streak >= ROTATE_KILLS {
            cell.cooldown_until = now + ROTATE_COOLDOWN_S;
            cell.streak = 0;
        }
    }

    pub(crate) fn hurt(&mut self, pos: Vec3, amount: f32) {
        if !finite(pos) || !amount.is_finite() || amount <= 0.0 {
            return;
        }
        let cell = self.touch(cell_key(pos, CELL), pos, self.clock);
        cell.danger = (cell.danger + amount.clamp(0.0, 100.0) * 0.5).min(100.0);
        // Getting shot here means this spot is exposed, not a good vantage.
        cell.vantage *= 0.9;
        self.witness(pos, self.clock); // we personally got hurt here
    }

    pub(crate) fn visit(&mut self, pos: Vec3, visible: bool, now: f32) {
        if !finite(pos) || !now.is_finite() || now < 0.0 {
            return;
        }
        self.advance_clock(now);
        // Only refresh statistics for cells we already know; passing by an
        // unknown spot must not fabricate experience data.
        let (cx, cy, cz) = cell_key(pos, CELL);
        let anchor = self.load_anchor;
        // Brain holds within 48u of the goal, which can fall into a
        // neighbouring cell: credit every known cell we actually stand at.
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let cell = match self.cells.get_mut(&(cx + dx, cy + dy, cz + dz)) {
                        Some(c) => c,
                        None => continue,
                    };
                    if cell.pos.distance(pos) > VISIT_RADIUS {
                        continue;
                    }
                    let delta = if cell.last_touch.is_finite() {
                        (now - cell.last_touch).max(0.0)
                    } else {
                        0.0
                    };
                    // Continue decay from the stored anchor; an ordinary
                    // visit never resets it.
                    cell.fold_danger(now, anchor);
                    cell.last_touch = now;
                    cell.visits += 1;
                    cell.hold += delta.min(EMPTY_GAP_CAP_S);
                    if visible {
                        cell.empty_seconds = 0.0; // we are here and can see
                    } else {
                        // Accumulate emptiness only while actually holding
                        // this known spot, never for time spent elsewhere.
                        cell.empty_seconds += delta.min(EMPTY_GAP_CAP_S);
                    }
                }
            }
        }
    }

    /// Danger at a point: own damage history in the local 3x3x3 cells, 0..100.
    pub(crate) fn danger(&self, pos: Vec3) -> f32 {
        if !finite(pos) {
            return 100.0;
        }
        let (cx, cy, cz) = cell_key(pos, CELL);
        let mut d = 0.0;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(cell) = self.cells.get(&(cx + dx, cy + dy, cz + dz)) {
                        let dist = cell.pos.distance_squared(pos);
                        d += self.danger_now(cell) * (-dist / (2.0 * CELL * CELL)).exp();
                    }
                }
            }
        }
        d.min(100.0)
    }

    /// Personal recent-combat activity 0..1 around `pos`: witnessed fights
    /// only (own fresh sightings, own damage), spread over the surrounding
    /// area so a nearby alternative approach also scores, fading linearly
    /// to zero over WITNESS_FADE_S. Fixed-ring lookup: no exp, no allocs.
    pub(crate) fn activity(&self, pos: Vec3, now: f32) -> f32 {
        if !finite(pos) || !now.is_finite() {
            return 0.0;
        }
        let mut a = 0.0f32;
        for &(p, at) in &self.witnesses {
            let age = now - at;
            if !(0.0..WITNESS_FADE_S).contains(&age) {
                continue;
            }
            let dist = p.distance(pos);
            if dist >= WITNESS_RADIUS {
                continue;
            }
            a += (1.0 - age / WITNESS_FADE_S) * (1.0 - dist / WITNESS_RADIUS);
            if a >= 1.0 {
                return 1.0;
            }
        }
        a
    }

    /// Best experience goal: world position and competitive score 0..120.
    /// Costly geometry checks run only after the value filter.
    pub(crate) fn best(
        &self,
        me: &Player,
        profile: &Profile,
        _items: &[Item],
        geo: &impl Geometry,
    ) -> Option<(Vec3, f32)> {
        let aggression = f32::from(profile.aggression).clamp(1.0, 10.0);
        // Hold (low aggression): quiet vantages worth watching. Intercept:
        // overlook cells over travel corridors, danger tolerated.
        let hold = (10.0 - aggression) / 9.0;
        let w_danger = 0.3 + hold * 0.6;
        let w_vantage = 1.0 + hold * 2.0;
        let mut w_traffic = 1.0 + (1.0 - hold) * 2.0;
        // Character tuning on top of the aggression stance.
        if profile.name.contains("Claude") {
            w_traffic *= 0.5; // really distinguishes: much less intercept pull
        }
        if profile.name.contains("DeepSeek") {
            w_traffic += 2.0; // hunts intercepts
        }
        let explore = hold * 0.6;

        // Rank by the raw score; the clamp applies only to what we return,
        // so ties at 120 stay deterministic.
        // Camping needs a ranged weapon with ammo: melee-only or dry bots
        // must rotate and fetch, never hold a perch.
        if !camp_ready(me) {
            return None;
        }
        let mut best: Option<(Vec3, f32, f32)> = None;
        for cell in self.cells.values() {
            // Held the spot with zero contact: bonuses shrink towards the
            // 10s cliff, where the cell is skipped entirely until contact.
            if cell.empty_seconds >= EMPTY_LIMIT_S {
                continue;
            }
            // Exposed successful perch on rotation cooldown: leave it be.
            if cell.cooldown_until > self.clock {
                continue;
            }
            let raw = cell.value();
            if raw <= 0.1 {
                continue;
            }
            let hold_mult = 1.0 - (cell.empty_seconds / EMPTY_LIMIT_S).clamp(0.0, 1.0) * 0.7;
            let dist = me.pos.distance(cell.pos);
            // Staleness discounts every bonus alike; penalties stay absolute.
            let mut score = 30.0
                + raw * 6.0
                + hold_mult
                    * (cell.vantage * w_vantage * 2.0
                        + cell.traffic * w_traffic * 3.0 // intercept corridor
                        + explore * 8.0 / (1.0 + cell.visits as f32));
            // Relative elevation: a spot above its immediate neighbourhood
            // overlooks the approaches around it.
            let mut elev = 0.0f32;
            let (kx, ky, kz) = cell_key(cell.pos, CELL);
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(n) = self.cells.get(&(kx + dx, ky + dy, kz + dz)) {
                            elev = elev.max(cell.pos.z - n.pos.z);
                        }
                    }
                }
            }
            let elev01 = (elev / 64.0).clamp(0.0, 4.0);
            // Don't count traffic-heavy corridors twice.
            let mut sightline = 0.0f32;
            let lean = ((cell.vantage - cell.traffic) / 20.0).clamp(0.0, 1.0);
            if lean > 0.0 && cell.traffic_pos != Vec3::ZERO {
                let len = cell.pos.distance(cell.traffic_pos);
                if len > 256.0
                    && geo
                        .trace(cell.pos + Vec3::new(0.0, 0.0, 28.0), cell.traffic_pos)
                        .fraction
                        >= 1.0
                {
                    sightline = (len / 512.0).min(4.0) * lean;
                }
            }
            score -= self.danger(cell.pos) * w_danger;
            score -= dist * 0.04;
            score += hold_mult * (elev01 * w_vantage * 3.0 + sightline * w_vantage * 2.0);
            if !score.is_finite() || score < MIN_SCORE {
                continue;
            }
            if let Some((_, _, top)) = best {
                if score <= top {
                    continue; // value filter first; traces only for leaders
                }
            }
            // Legs check in standing pose, no extra offset; skip cells we
            // would be stuck inside, and outright hazards.
            let hull = geo.hull(cell.pos, cell.pos, false);
            if hull.start_solid || hull.all_solid || geo.hazardous(cell.pos) {
                continue;
            }
            best = Some((cell.pos, score.clamp(0.0, 120.0), score));
        }
        best.map(|(pos, clamped, _)| (pos, clamped))
    }

    /// Point Brain should keep in view from `pos`: a previously observed
    /// traffic anchor near this spot. Observation memory only — never used
    /// for aiming or firing.
    pub(crate) fn watch_target(&self, pos: Vec3) -> Option<Vec3> {
        if !finite(pos) {
            return None;
        }
        let (cx, cy, cz) = cell_key(pos, CELL);
        let mut best: Option<(f32, Vec3)> = None;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(cell) = self.cells.get(&(cx + dx, cy + dy, cz + dz)) {
                        if cell.traffic >= 1.0 && cell.traffic_pos != Vec3::ZERO {
                            if best.map_or(true, |(t, _)| cell.traffic > t) {
                                best = Some((cell.traffic, cell.traffic_pos));
                            }
                        }
                    }
                }
            }
        }
        best.map(|(_, p)| p)
    }

    /// Watch points for the current perch: two visible chest-height world
    /// targets on the lower walkable approaches around it (duplicate for a
    /// single sector). Learned sighting sectors rank first (same height
    /// allowed, it is known traffic); the rest comes from a bounded fan of
    /// shallow downward sight rays, so nothing is ever aimed at hidden or
    /// unwalkable ground.
    pub(crate) fn overlook(&self, me: &Player, geo: &impl Geometry) -> Option<[Vec3; 2]> {
        if !camp_ready(me) || !finite(me.eye) {
            return None;
        }
        // Chest height: aim points are bodies on the ground, not the floor.
        const CHEST: f32 = 40.0;
        // Historically observed traffic sector: the human-like first guess,
        // watching where enemies actually pass. Same height is fine here.
        let learned = self
            .watch_target(me.pos)
            .filter(|p| finite(*p) && geo.trace(me.eye, *p + Vec3::Z * CHEST).fraction >= 1.0);
        // Bounded fan: 8 headings around facing, one fixed shallow (~18°)
        // depression so rays clear balcony edges, aimed at approach ground
        // well below the perch at medium/long range.
        const RAYS: usize = 8;
        const LEN: f32 = 1408.0;
        const PITCH_DOWN: f32 = 0.32;
        let (sin, cos) = (me.yaw + 90.0).to_radians().sin_cos();
        let fwd = Vec3::new(cos, sin, 0.0);
        let right = Vec3::new(-sin, cos, 0.0);
        let aim = |dir: Vec3| -> Option<(Vec3, f32)> {
            if dir == Vec3::ZERO || !finite(dir) {
                return None;
            }
            let t = geo.trace(me.eye, me.eye + dir * LEN);
            // Real hit on walkable ground well below the perch (GoldSrc
            // floor sits a full hull height under me.pos), at medium+ range.
            if t.start_solid
                || t.all_solid
                || t.fraction >= 1.0
                || t.end.z > me.pos.z - 72.0
                || t.normal.z < 0.7
                || !finite(t.end)
                || (t.end - me.pos).truncate().length() < 160.0
                || geo.hazardous(t.end)
            {
                return None;
            }
            // Hull at chest height: the ground point itself is always solid.
            let hull = geo.hull(t.end + Vec3::Z * 37.0, t.end + Vec3::Z * 37.0, false);
            if hull.start_solid || hull.all_solid {
                return None;
            }
            let aim_point = t.end + Vec3::Z * CHEST;
            if !finite(aim_point) || geo.trace(me.eye, aim_point).fraction < 1.0 {
                return None; // hidden behind a lip: never aimed at
            }
            // Prefer medium/long range over the ledge right below us.
            let dist = me.pos.distance(t.end);
            Some((aim_point, 1.0 - (dist - 768.0).abs() / 1024.0))
        };
        let mut hits = [(Vec3::ZERO, f32::MIN); RAYS];
        let mut count = 0usize;
        for k in 0..RAYS {
            let ang = (k as f32) * std::f32::consts::TAU / RAYS as f32;
            let (s, c) = ang.sin_cos();
            if let Some(hit) = aim(fwd * c + right * s - Vec3::Z * PITCH_DOWN) {
                hits[count] = hit;
                count += 1;
            }
        }
        if count == 0 {
            return learned.map(|p| [p, p]);
        }
        // Best ray in a sector >45° away from `ref_dir` (dot of headings).
        let hits = &hits[..count];
        let primary =
            learned.unwrap_or_else(|| hits.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0);
        let dir = (primary - me.pos).truncate().normalize_or_zero();
        let second = hits
            .iter()
            .filter(|(p, _)| dir.dot((*p - me.pos).truncate().normalize_or_zero()) < 0.70)
            .max_by(|a, b| a.1.total_cmp(&b.1));
        Some([primary, second.map_or(primary, |hit| hit.0)])
    }

    pub(crate) fn len(&self) -> usize {
        self.cells.len() + self.items.len()
    }

    /// Record a line-of-sight item observation: location knowledge and, on
    /// repeated taken -> respawned transitions, the actual respawn interval
    /// (per position/class, never per entity id).
    pub(crate) fn observe_item(&mut self, pos: Vec3, classname: &str, available: bool, now: f32) {
        if !finite(pos) || classname.is_empty() || !now.is_finite() || now < 0.0 {
            return;
        }
        self.advance_clock(now);
        let key = (cell_key(pos, ITEM_CELL), class_hash(classname));
        if self.items.len() >= MAX_ITEM_SPOTS && !self.items.contains_key(&key) {
            return;
        }
        let e = self.items.entry(key).or_insert_with(|| SpotObs {
            known: true,
            name: classname.to_string(),
            ..SpotObs::default()
        });
        e.known = true;
        // A blind gap longer than one watch cadence breaks the continuous
        // available -> absent -> available window: start it over.
        if let Some(ls) = e.last_seen {
            if now - ls > OBS_GAP_S {
                e.taken_at = None;
                e.last_available = None;
            }
        }
        e.last_seen = Some(now);
        if available {
            if let Some(gone) = e.taken_at {
                let iv = now - gone;
                if (RESPAWN_MIN_S..=RESPAWN_MAX_S).contains(&iv) {
                    match e.samples {
                        0 => {
                            e.interval = iv;
                            e.samples = 1;
                        }
                        _ if (iv - e.interval).abs() <= e.interval * 0.6 => {
                            e.interval = e.interval * 0.6 + iv * 0.4;
                            e.samples = e.samples.saturating_add(1);
                        }
                        // A single prior observation adopts the new value; a
                        // trusted estimate ignores outliers instead.
                        1 => e.interval = iv,
                        _ => {}
                    }
                }
                e.taken_at = None;
            }
            e.last_available = Some(now);
        } else if e.taken_at.is_none() {
            // Absence only starts a window we actually saw stocked before.
            if e.last_available.is_some() {
                e.taken_at = Some(now);
            }
        }
    }

    /// Have we ever seen this pickup spot in line of sight? Location
    /// knowledge only; says nothing about current availability.
    pub(crate) fn knows_item(&self, pos: Vec3, classname: &str) -> bool {
        if !finite(pos) {
            return false;
        }
        self.items
            .get(&(cell_key(pos, ITEM_CELL), class_hash(classname)))
            .map_or(false, |s| s.known)
    }

    /// Learned respawn interval for this spot, once observations agree.
    pub(crate) fn respawn_interval(&self, pos: Vec3, classname: &str) -> Option<f32> {
        if !finite(pos) {
            return None;
        }
        let e = self
            .items
            .get(&(cell_key(pos, ITEM_CELL), class_hash(classname)))?;
        (e.samples >= RESPAWN_SAMPLES).then(|| e.interval.clamp(RESPAWN_MIN_S, RESPAWN_MAX_S))
    }

    /// Bounded, versioned, atomic persistence. Transient timers are skipped;
    /// only finite, clamped data is written. No PII: geometry numbers only.
    pub(crate) fn save(&self, path: &Path) -> std::io::Result<()> {
        // Decay stored danger magnitudes to the read view of the current
        // clock before they are written; the transient anchors are not
        // persisted, so reloading starts from the decayed value (no double
        // decay) and re-anchors on the first real simulation time.
        let persisted = |c: &Cell| -> f32 { self.danger_now(c) };
        // Storage budget: rank by value minus danger cost, keep the strongest.
        let mut kept: Vec<(&(i32, i32, i32), &Cell)> = self.cells.iter().collect();
        if kept.len() > MAX_CELLS {
            kept.sort_by(|a, b| {
                let w = |c: &Cell| c.value() - c.danger * 0.5;
                w(b.1)
                    .partial_cmp(&w(a.1))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            kept.truncate(MAX_CELLS);
        }
        let mut buf = Vec::with_capacity(12 + kept.len() * CELL_BYTES);
        buf.extend_from_slice(b"PVXP");
        buf.extend_from_slice(&VERSION.to_le_bytes());
        buf.extend_from_slice(&(kept.len() as u32).to_le_bytes());
        for (_, c) in kept {
            for v in [
                c.pos.x,
                c.pos.y,
                c.pos.z,
                c.kills,
                c.vantage,
                c.traffic,
                persisted(c),
                c.traffic_pos.x,
                c.traffic_pos.y,
                c.traffic_pos.z,
            ] {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            buf.extend_from_slice(&c.visits.to_le_bytes());
            buf.extend_from_slice(&c.seen.to_le_bytes());
        }
        // Trailing v2 section: pickup knowledge. Older loaders ignore it;
        // files without it load with empty knowledge.
        let known: Vec<((i32, i32, i32), &SpotObs)> = self
            .items
            .iter()
            .filter(|(_, s)| s.known)
            .map(|(k, s)| (k.0, s))
            .collect();
        buf.extend_from_slice(&(known.len() as u32).to_le_bytes());
        for (k, s) in &known {
            buf.extend_from_slice(&k.0.to_le_bytes());
            buf.extend_from_slice(&k.1.to_le_bytes());
            buf.extend_from_slice(&k.2.to_le_bytes());
            buf.push(s.name.len().min(255) as u8);
            buf.extend_from_slice(&s.name.as_bytes()[..s.name.len().min(255)]);
        }
        let learned: Vec<((i32, i32, i32), &SpotObs)> = self
            .items
            .iter()
            .filter(|(_, s)| s.samples > 0)
            .map(|(k, s)| (k.0, s))
            .collect();
        buf.extend_from_slice(&(learned.len() as u32).to_le_bytes());
        for (k, s) in &learned {
            buf.extend_from_slice(&k.0.to_le_bytes());
            buf.extend_from_slice(&k.1.to_le_bytes());
            buf.extend_from_slice(&k.2.to_le_bytes());
            buf.push(s.name.len().min(255) as u8);
            buf.extend_from_slice(&s.name.as_bytes()[..s.name.len().min(255)]);
            buf.extend_from_slice(&s.interval.clamp(RESPAWN_MIN_S, RESPAWN_MAX_S).to_le_bytes());
            buf.extend_from_slice(&s.samples.to_le_bytes());
        }
        // Atomic replace: write sibling temp file, fsync, rename over target.
        let tmp = path.with_extension("xp.tmp");
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        {
            let mut f = fs::File::create(&tmp)?;
            f.write_all(&buf)?;
            f.sync_all()?;
        }
        fs::rename(&tmp, path)
    }

    pub(crate) fn load(path: &Path) -> io::Result<Self> {
        let mut buf = Vec::new();
        fs::File::open(path)?.read_to_end(&mut buf)?;
        if buf.len() < 12 || &buf[0..4] != b"PVXP" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad magic"));
        }
        let version = u32::from_le_bytes(buf[4..8].try_into().unwrap());
        if version != VERSION {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "version"));
        }
        let count = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
        if count > MAX_CELLS || buf.len() < 12 + count * CELL_BYTES {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "count"));
        }
        let mut me = Experience::default();
        for i in 0..count {
            let o = 12 + i * CELL_BYTES;
            let f = |s: usize| f32::from_le_bytes(buf[o + s..o + s + 4].try_into().unwrap());
            let pos = Vec3::new(f(0), f(4), f(8));
            let cell = Cell {
                pos,
                traffic_pos: Vec3::new(f(28), f(32), f(36)),
                kills: f(12).clamp(0.0, 30.0),
                vantage: f(16).clamp(0.0, 20.0),
                traffic: f(20).clamp(0.0, 20.0),
                danger: f(24).clamp(0.0, 100.0),
                visits: u32::from_le_bytes(buf[o + 40..o + 44].try_into().unwrap()),
                seen: u32::from_le_bytes(buf[o + 44..o + 48].try_into().unwrap()),
                ..Cell::default()
            };
            // Invalid/nonfinite data: drop the cell rather than trust it.
            if !finite(cell.pos)
                || !finite(cell.traffic_pos)
                || !cell.kills.is_finite()
                || !cell.vantage.is_finite()
                || !cell.traffic.is_finite()
                || !cell.danger.is_finite()
            {
                continue;
            }
            me.cells.insert(cell_key(pos, CELL), cell);
        }
        // Optional trailing section (absent in early v2 files).
        let mut o = 12 + count * CELL_BYTES;
        if buf.len() >= o + 4 {
            let known = u32::from_le_bytes(buf[o..o + 4].try_into().unwrap()) as usize;
            o += 4;
            if known > MAX_ITEM_SPOTS {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "known count"));
            }
            for _ in 0..known {
                if buf.len() < o + 13 {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "known trunc"));
                }
                let k = (
                    i32::from_le_bytes(buf[o..o + 4].try_into().unwrap()),
                    i32::from_le_bytes(buf[o + 4..o + 8].try_into().unwrap()),
                    i32::from_le_bytes(buf[o + 8..o + 12].try_into().unwrap()),
                );
                let nlen = buf[o + 12] as usize;
                o += 13;
                if buf.len() < o + nlen {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "known name"));
                }
                let name = String::from_utf8_lossy(&buf[o..o + nlen]).into_owned();
                o += nlen;
                me.items
                    .entry((k, class_hash(&name)))
                    .or_insert_with(|| SpotObs {
                        known: true,
                        name,
                        ..SpotObs::default()
                    })
                    .known = true;
            }
            if buf.len() >= o + 4 {
                let obs = u32::from_le_bytes(buf[o..o + 4].try_into().unwrap()) as usize;
                o += 4;
                if obs > MAX_ITEM_SPOTS {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "respawn count"));
                }
                for _ in 0..obs {
                    if buf.len() < o + 13 {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "obs trunc"));
                    }
                    let k = (
                        i32::from_le_bytes(buf[o..o + 4].try_into().unwrap()),
                        i32::from_le_bytes(buf[o + 4..o + 8].try_into().unwrap()),
                        i32::from_le_bytes(buf[o + 8..o + 12].try_into().unwrap()),
                    );
                    let nlen = buf[o + 12] as usize;
                    o += 13;
                    if buf.len() < o + nlen + 8 {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "obs entry"));
                    }
                    let name = String::from_utf8_lossy(&buf[o..o + nlen]).into_owned();
                    o += nlen;
                    let interval = f32::from_le_bytes(buf[o..o + 4].try_into().unwrap())
                        .clamp(RESPAWN_MIN_S, RESPAWN_MAX_S);
                    let samples =
                        u32::from_le_bytes(buf[o + 4..o + 8].try_into().unwrap()).min(1_000_000);
                    o += 8;
                    if !interval.is_finite() {
                        continue;
                    }
                    let e = me
                        .items
                        .entry((k, class_hash(&name)))
                        .or_insert_with(|| SpotObs {
                            known: true,
                            name,
                            ..SpotObs::default()
                        });
                    e.interval = interval;
                    e.samples = samples;
                }
            }
        }
        Ok(me)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct OpenGeo;
    impl Geometry for OpenGeo {
        fn trace(&self, _from: Vec3, to: Vec3) -> crate::world::Trace {
            crate::world::Trace {
                end: to,
                fraction: 1.0,
                ..Default::default()
            }
        }
        fn hull(&self, _from: Vec3, to: Vec3, _duck: bool) -> crate::world::Trace {
            crate::world::Trace {
                end: to,
                fraction: 1.0,
                ..Default::default()
            }
        }
        fn hazardous(&self, _p: Vec3) -> bool {
            false
        }
    }

    fn me(pos: Vec3) -> Player {
        Player {
            pos,
            eye: pos + Vec3::Y * 64.0,
            health: 100.0,
            armor: 0.0,
            alive: true,
            // Crowbar + Gauss + suit: realistic HLDM loadout bits.
            weapons: (1 << 1) | (1 << GAUSS_WBIT) | (1 << 31),
            ammo: {
                let mut a = [0; 32];
                a[GAUSS_AMMO_SLOT] = 50;
                a
            },
            ..Default::default()
        }
    }

    fn profile(aggression: u8) -> Profile {
        Profile {
            name: "t".into(),
            model: String::new(),
            aim: 5,
            aggression,
            senses: 5,
            chat: 1,
        }
    }

    #[test]
    fn learning_kill_reward_surfaces() {
        let mut x = Experience::default();
        let spot = Vec3::new(64.0, 64.0, 0.0);
        x.kill(spot);
        x.kill(spot);
        let (pos, score) = x
            .best(&me(Vec3::ZERO), &profile(5), &[], &OpenGeo)
            .expect("kill site should be a goal");
        assert_eq!(pos, spot);
        assert!(score > MIN_SCORE && score <= 120.0);
    }

    #[test]
    fn hurt_penalty_raises_danger_and_discounts() {
        let mut x = Experience::default();
        let spot = Vec3::new(0.0, 0.0, 0.0);
        x.kill(spot);
        let clean = x
            .best(&me(Vec3::ZERO), &profile(5), &[], &OpenGeo)
            .unwrap()
            .1;
        x.hurt(spot, 25.0);
        x.hurt(spot, 25.0);
        assert!(x.danger(spot) > 20.0);
        let hurt = x
            .best(&me(Vec3::ZERO), &profile(5), &[], &OpenGeo)
            .unwrap()
            .1;
        assert!(hurt < clean, "danger must discount the goal");
        assert_eq!(x.danger(Vec3::new(5000.0, 0.0, 0.0)), 0.0);
    }

    #[test]
    fn run_speed_traffic_counts_and_fast_movers_bonus() {
        let mut x = Experience::default();
        let perch = Vec3::new(128.0, 0.0, 256.0);
        // 270 u/s runner observed every 100ms.
        let mut t = 1.0f32;
        while t < 4.0 {
            x.sight(perch, Vec3::new(270.0 * (t - 1.0), 0.0, 0.0), t);
            t += 0.1;
        }
        let cell = x.cells.values().next().unwrap();
        assert!(cell.traffic > 0.0, "plain 270 runs must build traffic");
        let run_traffic = cell.traffic;
        // Fast mover (gauss/LJ ~800 u/s): two real observations 0.5s apart.
        let mut y = Experience::default();
        y.sight(perch, Vec3::new(800.0, 0.0, 0.0), 1.0);
        y.sight(perch, Vec3::new(1200.0, 0.0, 0.0), 1.5);
        let fast_cell = y.cells.values().next().unwrap();
        assert!(
            fast_cell.traffic > run_traffic,
            "fast mover outweighs a run: {} vs {}",
            fast_cell.traffic,
            run_traffic
        );
    }

    #[test]
    fn vantage_from_sightings_not_at_enemy_location() {
        let mut x = Experience::default();
        let perch = Vec3::new(128.0, 0.0, 256.0);
        for t in 0..5 {
            x.sight(
                perch,
                Vec3::new(600.0 + 200.0 * t as f32, 0.0, 0.0),
                1.0 + t as f32,
            );
        }
        let cell = x.cells.values().next().unwrap();
        assert!(cell.vantage > 0.0 && cell.traffic > 0.0);
        let (pos, _) = x.best(&me(perch), &profile(9), &[], &OpenGeo).unwrap();
        assert_eq!(pos, perch, "goal is the overlook, never the enemy spot");
        // Watch target is the latest observed traffic point, kept from bot
        // position.
        assert_eq!(x.watch_target(perch), Some(Vec3::new(1400.0, 0.0, 0.0)));
    }

    #[test]
    fn repeat_sightings_do_not_spam() {
        let mut x = Experience::default();
        let perch = Vec3::new(0.0, 0.0, 0.0);
        let enemy = Vec3::new(300.0, 0.0, 0.0);
        for i in 0..100 {
            x.sight(perch, enemy, i as f32 * 0.05); // 5s of frame spam
        }
        let cell = x.cells.values().next().unwrap();
        assert_eq!(cell.seen, 1, "same encounter must count once");
    }

    #[test]
    fn empty_spot_excluded_until_fresh_contact() {
        let mut x = Experience::default();
        let spot = Vec3::new(0.0, 0.0, 0.0);
        x.kill(spot);
        // Pile up traffic well past any threshold, including repeated
        // re-observations of the same pass.
        for i in 0..30 {
            x.sight(spot, Vec3::new(900.0 * i as f32, 0.0, 0.0), 1.0 + i as f32);
        }
        let cell = x.cells.values().next().unwrap();
        assert!(cell.traffic > 5.0, "traffic must be substantial");
        // Hold ~6s empty first: bonuses already sag before the cliff.
        for i in 0..6 {
            x.visit(spot, false, 40.0 + i as f32);
        }
        let cell = x.cells.values().next().unwrap();
        assert!(cell.empty_seconds > 1.0 && cell.empty_seconds < 10.0);
        // Keep holding empty: at 10s the cliff excludes the spot entirely.
        for i in 6..14 {
            x.visit(spot, false, 40.0 + i as f32);
        }
        let cell = x.cells.values().next().unwrap();
        assert!(cell.empty_seconds >= 10.0);
        assert!(
            x.best(&me(spot), &profile(9), &[], &OpenGeo).is_none(),
            "empty spot is skipped even with heavy traffic"
        );
        // Fresh contact restores it immediately.
        x.kill(spot);
        assert!(x.best(&me(spot), &profile(9), &[], &OpenGeo).is_some());
        // Sag is observable below the clamp on a modest cell: 6s held
        // empty scores visibly lower than the same spot right after contact.
        let mut y = Experience::default();
        let spot2 = Vec3::new(1024.0, 0.0, 0.0);
        y.kill(spot2);
        let f2 = y.best(&me(spot2), &profile(9), &[], &OpenGeo).unwrap().1;
        assert!(f2 < 120.0);
        for i in 0..6 {
            y.visit(spot2, false, 20.0 + i as f32);
        }
        let m2 = y.best(&me(spot2), &profile(9), &[], &OpenGeo).unwrap().1;
        assert!(m2 < f2, "gradual empty falloff before the 10s cliff");
    }

    #[test]
    fn attracts_after_restart_without_any_contact() {
        let dir = std::env::temp_dir().join("paravibe_xp_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("attract.xp");
        let _ = std::fs::remove_file(&path);
        let mut x = Experience::default();
        let spot = Vec3::new(256.0, -128.0, 0.0);
        x.kill(spot);
        x.sight(spot, Vec3::new(900.0, 0.0, 0.0), 1.0);
        x.save(&path).unwrap();
        let mut y = Experience::load(&path).unwrap();
        // Only a blind visit somewhere else, no sight/kill at all.
        y.visit(Vec3::new(2000.0, 2000.0, 0.0), false, 500.0);
        let (pos, score) = y.best(&me(Vec3::ZERO), &profile(5), &[], &OpenGeo).unwrap();
        assert_eq!(pos, spot, "learned spot must attract after restart");
        assert!(score > MIN_SCORE);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn holding_near_goal_resets_emptiness_across_cell_boundary() {
        let mut x = Experience::default();
        // Goal near a cell border; Brain stands 48u away in the next cell.
        let spot = Vec3::new(126.0, 126.0, 0.0);
        let stand = spot + Vec3::new(48.0, 0.0, 0.0); // x=174 -> other cell
        assert_ne!(cell_key(spot, CELL), cell_key(stand, CELL));
        x.kill(spot);
        for i in 0..12 {
            x.visit(spot, false, 1.0 + i as f32); // build emptiness
        }
        assert!(x.cells.values().next().unwrap().empty_seconds > 5.0);
        // Holding within 48u of the goal in the neighbouring cell counts.
        x.visit(stand, true, 20.0);
        let cell = x.cells.values().next().unwrap();
        assert_eq!(cell.empty_seconds, 0.0, "visit near goal must reset");
    }

    #[test]
    fn character_names_tune_weights() {
        let mut x = Experience::default();
        let vantage_spot = Vec3::new(0.0, 0.0, 0.0);
        let traffic_spot = Vec3::new(1024.0, 0.0, 0.0);
        // Vantage-only spot: quiet sightings.
        for i in 0..40 {
            x.sight(
                vantage_spot,
                Vec3::new(30.0 * i as f32, 0.0, 300.0),
                1.0 + i as f32 * 2.0,
            );
        }
        // Traffic-heavy spot: fast corridor passes.
        for i in 0..8 {
            x.sight(
                traffic_spot,
                Vec3::new(1000.0 + 900.0 * i as f32, 0.0, 0.0),
                100.0 + i as f32,
            );
        }
        let named = |name: &str, aggression: u8| Profile {
            name: name.into(),
            model: String::new(),
            aim: 5,
            aggression,
            senses: 5,
            chat: 1,
        };
        let claude = x
            .best(&me(vantage_spot), &named("Claude", 5), &[], &OpenGeo)
            .unwrap()
            .0;
        let deepseek = x
            .best(&me(vantage_spot), &named("DeepSeek", 5), &[], &OpenGeo)
            .unwrap()
            .0;
        assert_eq!(claude, vantage_spot, "Claude prefers the vantage");
        assert_eq!(deepseek, traffic_spot, "DeepSeek prefers the intercept");
    }

    #[test]
    fn dry_or_melee_bot_never_camps() {
        let mut x = Experience::default();
        let spot = Vec3::new(0.0, 0.0, 0.0);
        x.kill(spot);
        // Gauss + crowbar + suit, no gauss ammo: rotate and fetch, do not
        // hold the perch.
        let mut dry = me(spot);
        dry.ammo[GAUSS_AMMO_SLOT] = 0;
        assert!(x.best(&dry, &profile(5), &[], &OpenGeo).is_none());
        // Crowbar (+ suit) only: no ranged weapon, no camping.
        let mut melee = me(spot);
        melee.weapons = (1 << 1) | (1 << 31);
        assert!(x.best(&melee, &profile(5), &[], &OpenGeo).is_none());
        // Backup pistol (1<<2) alongside a dry gauss still allows camping.
        let mut backup = me(spot);
        backup.weapons = (1 << 1) | (1 << 2) | (1 << GAUSS_WBIT) | (1 << 31);
        backup.ammo[GAUSS_AMMO_SLOT] = 0;
        assert!(x.best(&backup, &profile(5), &[], &OpenGeo).is_some());
    }

    #[test]
    fn exposed_perch_rotates_after_real_kill_streak() {
        let mut x = Experience::default();
        let perch = Vec3::new(0.0, 0.0, 0.0);
        let other = Vec3::new(1024.0, 0.0, 0.0);
        x.kill(perch);
        x.kill(other);
        // Real continuous hold: presence over time, kills spread in time.
        let mut t = 1.0f32;
        for _ in 0..4 {
            for _ in 0..3 {
                x.visit(perch, true, t);
                t += 0.5;
            }
            x.kill(perch);
            t += 2.0;
        }
        // The perch sits out its rotation cooldown; the other site remains.
        let (pos, _) = x
            .best(&me(other), &profile(5), &[], &OpenGeo)
            .expect("other site must remain");
        assert_eq!(pos, other);
        // Fresh training kills at the same clock never trigger a rotation:
        // four kills without real held presence leave the perch selectable.
        let mut y = Experience::default();
        for _ in 0..4 {
            y.kill(perch);
        }
        assert_eq!(
            y.best(&me(perch), &profile(5), &[], &OpenGeo).unwrap().0,
            perch
        );
        // Cooldown expires and the perch returns.
        x.visit(other, true, 100.0);
        assert_eq!(
            x.best(&me(other), &profile(5), &[], &OpenGeo).unwrap().0,
            perch
        );
    }

    #[test]
    fn elevated_overlook_outranks_equal_flat_site() {
        let mut x = Experience::default();
        let perch = Vec3::new(0.0, 0.0, 140.0); // one cell above the ground cell
        let flat = Vec3::new(512.0, 0.0, 0.0);
        x.kill(perch);
        x.kill(flat);
        // Ground cell directly below the perch: the perch overlooks it.
        x.sight(Vec3::new(0.0, 0.0, 10.0), Vec3::new(900.0, 0.0, 10.0), 1.0);
        // Equidistant, same kill value: elevation breaks the tie upward.
        let mid = Vec3::new(256.0, 0.0, 70.0);
        let (pos, _) = x.best(&me(mid), &profile(5), &[], &OpenGeo).unwrap();
        assert_eq!(pos, perch);
    }

    #[test]
    fn long_visible_sightline_outranks_equal_occluded_site() {
        // Wall plane at x=1700: site A sees its far anchor, site B does not.
        struct HalfWall;
        impl Geometry for HalfWall {
            fn trace(&self, from: Vec3, to: Vec3) -> crate::world::Trace {
                self.hull(from, to, false)
            }
            fn hull(&self, from: Vec3, to: Vec3, _d: bool) -> crate::world::Trace {
                let (x0, x1) = if from.x <= to.x {
                    (from.x, to.x)
                } else {
                    (to.x, from.x)
                };
                let blocked = 1700.0 > x0 && 1700.0 < x1;
                crate::world::Trace {
                    end: to,
                    fraction: if blocked { 0.5 } else { 1.0 },
                    hit: i32::from(blocked),
                    ..Default::default()
                }
            }
            fn hazardous(&self, _p: Vec3) -> bool {
                false
            }
        }
        let mut x = Experience::default();
        let seen = Vec3::new(0.0, 0.0, 0.0);
        let blind = Vec3::new(512.0, 0.0, 0.0);
        x.kill(seen);
        x.kill(blind);
        // Separate encounters, not one rival sprinting between sectors.
        let gap = PREV_KEEP_S + ENCOUNTER_GAP;
        for i in 0..3 {
            let t = 1.0 + i as f32 * 2.0 * gap;
            x.sight(seen, Vec3::new(1500.0, 300.0 * i as f32, 0.0), t);
            x.sight(blind, Vec3::new(3000.0, 300.0 * i as f32, 0.0), t + gap);
        }
        // Equidistant, same value: only the visible long sightline differs.
        let mid = Vec3::new(256.0, 0.0, 0.0);
        let (pos, _) = x.best(&me(mid), &profile(5), &[], &HalfWall).unwrap();
        assert_eq!(pos, seen);
    }

    /// Watch one respawn cycle at the 0.4s drive cadence: available until
    /// `gone`, absent through the window, available again at `back`.
    fn watch(x: &mut Experience, spot: Vec3, classname: &str, gone: f32, back: f32) {
        let mut t = gone - 1.0;
        while t < back {
            x.observe_item(spot, classname, t < gone, t);
            t += 0.4;
        }
        x.observe_item(spot, classname, true, back);
    }

    #[test]
    fn learned_item_respawn_intervals_beat_defaults() {
        let mut x = Experience::default();
        let spot = Vec3::new(100.0, 0.0, 0.0);
        // Two consistent taken -> respawned cycles of ~30s: trusted.
        watch(&mut x, spot, "item_healthkit", 11.0, 41.0);
        watch(&mut x, spot, "item_healthkit", 71.0, 101.0);
        let iv = x
            .respawn_interval(spot, "item_healthkit")
            .expect("consistent cycles must be learned");
        assert!((iv - 30.0).abs() < 3.0, "learned {iv}");
        // A different spot / class has no knowledge (per position+class).
        assert_eq!(
            x.respawn_interval(spot + Vec3::X * 32.0, "item_healthkit"),
            None
        );
        assert_eq!(x.respawn_interval(spot, "item_battery"), None);
        // One cycle only: never trusted, defaults stay in charge.
        let mut y = Experience::default();
        watch(&mut y, spot, "item_healthkit", 11.0, 41.0);
        assert_eq!(y.respawn_interval(spot, "item_healthkit"), None);
        // A trusted estimate ignores inconsistent outliers.
        watch(&mut y, spot, "item_healthkit", 51.0, 81.0); // agrees
        watch(&mut y, spot, "item_healthkit", 91.0, 201.0); // ~110s outlier
        let robust = y.respawn_interval(spot, "item_healthkit").unwrap();
        assert!(
            (robust - 30.0).abs() < 3.0,
            "outlier must not replace a trusted estimate: {robust}"
        );
        // A blind gap (absent sighting, then minutes of no observation)
        // breaks continuity: the interval is never learned from it.
        let mut z = Experience::default();
        z.observe_item(spot, "item_healthkit", true, 5.0);
        z.observe_item(spot, "item_healthkit", false, 6.0);
        z.observe_item(spot, "item_healthkit", true, 90.0);
        assert_eq!(z.respawn_interval(spot, "item_healthkit"), None);
        // Location knowledge and learned intervals survive a save/reload.
        let dir = std::env::temp_dir().join("paravibe_xp_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("items.xp");
        let _ = std::fs::remove_file(&path);
        x.save(&path).unwrap();
        let w = Experience::load(&path).unwrap();
        assert!(w.knows_item(spot, "item_healthkit"));
        assert!((w.respawn_interval(spot, "item_healthkit").unwrap() - iv).abs() < 0.01);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn invalid_item_observations_ignored() {
        let mut x = Experience::default();
        x.observe_item(Vec3::NAN, "item_healthkit", true, 1.0);
        x.observe_item(Vec3::ZERO, "", true, 1.0);
        x.observe_item(Vec3::ZERO, "item_healthkit", true, -1.0);
        assert!(!x.knows_item(Vec3::ZERO, "item_healthkit"));
        assert_eq!(x.respawn_interval(Vec3::NAN, "item_healthkit"), None);
    }
    #[test]
    fn witnessed_fights_create_temporary_attraction() {
        let mut x = Experience::default();
        let fight = Vec3::new(500.0, 0.0, 0.0);
        x.sight(Vec3::ZERO, fight, 1.0); // fresh sighting records the fight
        let now = 2.0;
        assert!(
            x.activity(fight, now) > 0.0,
            "witnessed fight creates attraction"
        );
        // Area effect: a nearby approach route scores too, and the exact
        // point is not privileged over a slightly offset approach.
        let approach = fight + Vec3::new(120.0, 0.0, 0.0);
        assert!(x.activity(approach, now) > 0.0);
        assert!(x.activity(fight + Vec3::new(2000.0, 0.0, 0.0), now) == 0.0);
        // Damage taken also marks a hotspot.
        let mut y = Experience::default();
        y.hurt(Vec3::new(0.0, 0.0, 0.0), 30.0);
        assert!(y.activity(Vec3::new(64.0, 0.0, 0.0), 1.0) > 0.0);
        // Activity fades completely over the fade window.
        assert_eq!(x.activity(fight, 1.0 + WITNESS_FADE_S + 1.0), 0.0);
        assert!(x.activity(fight, 1.0 + WITNESS_FADE_S / 2.0) > 0.0);
        // Re-observation frame spam does not multiply attraction.
        for i in 1..50 {
            x.sight(Vec3::ZERO, fight, 1.0 + i as f32 * 0.05);
        }
        let spammed = x.activity(fight, 6.0);
        let mut once = Experience::default();
        once.sight(Vec3::ZERO, fight, 1.0);
        assert!((spammed - once.activity(fight, 6.0)).abs() < 1e-4);
        assert_eq!(x.activity(Vec3::NAN, 1.0), 0.0);
    }

    #[test]
    fn witness_ring_stays_bounded_and_overwrites_oldest() {
        let mut x = Experience::default();
        let first = Vec3::new(0.0, 0.0, 0.0);
        x.sight(Vec3::new(9000.0, 0.0, 0.0), first, 1.0);
        // More fresh encounters than ring slots, each far from the others.
        for i in 0..(WITNESS_CAP + 8) as i32 {
            let p = Vec3::new(2000.0 * (i + 1) as f32, 0.0, 0.0);
            x.sight(p, p, 1.0 + (i + 1) as f32 * 2.0);
        }
        // The oldest marker was overwritten: no attraction left at it (all
        // markers are still inside the fade window, so only the ring did it).
        assert_eq!(x.activity(first, 2.0 + (WITNESS_CAP + 8) as f32 * 2.0), 0.0);
        // The newest one still pulls.
        let last = Vec3::new(2000.0 * (WITNESS_CAP + 8) as f32, 0.0, 0.0);
        assert!(x.activity(last, 2.0 + (WITNESS_CAP + 8) as f32 * 2.0) > 0.0);
    }

    #[test]
    fn loaded_danger_decays_from_first_simulation_anchor() {
        let dir = std::env::temp_dir().join("paravibe_xp_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("decay.xp");
        let _ = std::fs::remove_file(&path);
        let mut x = Experience::default();
        let spot = Vec3::new(0.0, 0.0, 0.0);
        x.hurt(spot, 40.0); // danger = 20
        let before = x.danger(spot);
        x.save(&path).unwrap();
        let mut y = Experience::load(&path).unwrap();
        assert!((y.danger(spot) - before).abs() < 1e-4);
        // First visit anywhere anchors loaded values to real sim time; the
        // danger site itself is never touched and still decays while we
        // stay 84s (two half-lives) 2000u away: <= 1/4 of the original.
        let away = Vec3::new(2000.0, 0.0, 0.0);
        y.visit(away, false, 100.0);
        y.visit(away, false, 100.4);
        assert!(
            // Anchor itself + 0.4 s of clock: only sub-percent decay.
            y.danger(spot) > before - 0.5,
            "anchor visit must not decay yet"
        );
        y.visit(away, false, 184.0);
        let decayed = y.danger(spot);
        assert!(
            decayed <= before * 0.26 && decayed > before * 0.1,
            "away decay from global anchor: {decayed} vs {before}"
        );
        // An ordinary touch continues decay from the anchor, never resets
        // the magnitude back up to the loaded value.
        y.visit(spot, true, 184.4);
        assert!(y.danger(spot) < decayed, "touch must not resurrect danger");
        // Save folds the decay into the persisted magnitude: reload keeps
        // the decayed value (no resurrection), still binary-compatible v2.
        y.save(&path).unwrap();
        let z = Experience::load(&path).unwrap();
        assert!((z.danger(spot) - y.danger(spot)).abs() < 1e-4);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn invalid_inputs_ignored() {
        let mut x = Experience::default();
        x.sight(Vec3::NAN, Vec3::ZERO, 1.0);
        x.sight(Vec3::ZERO, Vec3::ONE * f32::INFINITY, 1.0);
        x.sight(Vec3::ZERO, Vec3::ONE, -1.0);
        x.kill(Vec3::NAN);
        x.hurt(Vec3::ZERO, -1.0);
        x.hurt(Vec3::ZERO, f32::NAN);
        x.visit(Vec3::ONE * f32::INFINITY, true, 0.0);
        assert_eq!(x.len(), 0);
        assert_eq!(x.danger(Vec3::NAN), 100.0);
        assert_eq!(x.watch_target(Vec3::NAN), None);
        assert_eq!(x.activity(Vec3::NAN, 1.0), 0.0);
        assert_eq!(x.activity(Vec3::ZERO, f32::NAN), 0.0);
    }

    #[test]
    fn cross_restart_roundtrip_and_corruption() {
        let dir = std::env::temp_dir().join("paravibe_xp_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("spot.xp");
        let _ = std::fs::remove_file(&path);
        let mut x = Experience::default();
        let spot = Vec3::new(256.0, -128.0, 0.0);
        x.kill(spot);
        x.hurt(spot, 40.0);
        // Two genuine corridor observations feed traffic before saving.
        x.sight(spot, Vec3::new(900.0, 0.0, 0.0), 1.0);
        x.sight(spot, Vec3::new(1300.0, 0.0, 0.0), 1.5);
        x.visit(spot, true, 2.0);
        x.save(&path).unwrap();
        let mut y = Experience::load(&path).unwrap();
        assert_eq!(y.len(), x.len());
        assert!((y.danger(spot) - x.danger(spot)).abs() < 1e-4);
        // Late map time after restart: experience must still be usable.
        y.sight(spot, Vec3::new(1600.0, 0.0, 0.0), 500.0);
        y.sight(spot, Vec3::new(2000.0, 0.0, 0.0), 500.5);
        let (pos, score) = y.best(&me(Vec3::ZERO), &profile(5), &[], &OpenGeo).unwrap();
        assert_eq!(pos, spot);
        assert!(
            score > MIN_SCORE,
            "load must not strand experience at now=500"
        );
        // Watch anchor and learned traffic survive persistence, grounded in
        // several real observations (not a single point).
        assert_eq!(y.watch_target(spot), Some(Vec3::new(2000.0, 0.0, 0.0)));
        let loaded = y.cells.values().next().unwrap();
        assert!(loaded.traffic > 0.0 && loaded.seen >= 2);
        // Corrupt file is rejected, not silently accepted.
        std::fs::write(&path, b"NOPEgarbage").unwrap();
        assert!(Experience::load(&path).is_err());
    }

    #[test]
    fn hazards_and_stuck_cells_rejected() {
        struct Deadly;
        impl Geometry for Deadly {
            fn trace(&self, _f: Vec3, to: Vec3) -> crate::world::Trace {
                crate::world::Trace {
                    end: to,
                    fraction: 1.0,
                    ..Default::default()
                }
            }
            fn hull(&self, _f: Vec3, to: Vec3, _d: bool) -> crate::world::Trace {
                crate::world::Trace {
                    end: to,
                    fraction: 1.0,
                    ..Default::default()
                }
            }
            fn hazardous(&self, _p: Vec3) -> bool {
                true
            }
        }
        struct Solid {
            hits: std::cell::Cell<u32>,
        }
        impl Geometry for Solid {
            fn trace(&self, _f: Vec3, to: Vec3) -> crate::world::Trace {
                crate::world::Trace {
                    end: to,
                    fraction: 1.0,
                    ..Default::default()
                }
            }
            fn hull(&self, from: Vec3, to: Vec3, _d: bool) -> crate::world::Trace {
                let stuck = from.x < 256.0;
                self.hits.set(self.hits.get() + u32::from(stuck));
                crate::world::Trace {
                    end: to,
                    fraction: if stuck { 0.0 } else { 1.0 },
                    start_solid: stuck,
                    all_solid: stuck,
                    ..Default::default()
                }
            }
            fn hazardous(&self, _p: Vec3) -> bool {
                false
            }
        }
        let mut x = Experience::default();
        let spot = Vec3::new(0.0, 0.0, 0.0);
        x.kill(spot);
        assert!(x.best(&me(spot), &profile(5), &[], &Deadly).is_none());
        let solid = Solid {
            hits: std::cell::Cell::new(0),
        };
        // Stuck inside geometry: legs hull trace is solid at the cell itself.
        assert!(solid.hull(spot, spot, false).start_solid);
        // A separate cell far away stays selectable even when this one is solid.
        let open = spot + Vec3::new(512.0, 0.0, 0.0);
        x.kill(open);
        let (pos, _) = x.best(&me(spot), &profile(5), &[], &solid).unwrap();
        assert_eq!(pos, open);
    }

    /// Floor plane at z=-36 (GoldSrc floor under a hull-centered me.pos),
    /// plus an optional full wall at x=1700. Hull is solid when the origin
    /// sits less than a hull height (36) above the floor.
    struct Floor {
        wall: bool,
    }
    impl Geometry for Floor {
        fn trace(&self, from: Vec3, to: Vec3) -> crate::world::Trace {
            self.hull(from, to, false)
        }
        fn hull(&self, from: Vec3, to: Vec3, _d: bool) -> crate::world::Trace {
            if from.z < 0.0 {
                return crate::world::Trace {
                    fraction: 0.0,
                    end: from,
                    start_solid: true,
                    all_solid: true,
                    ..Default::default()
                };
            }
            let hit_z = from.z > -36.0 && to.z < -36.0;
            let f = if hit_z {
                (from.z + 36.0) / (from.z - to.z)
            } else {
                1.0
            };
            let hit_wall =
                self.wall && ((from.x < 1700.0) != (to.x < 1700.0)) && (to.x - from.x).abs() > 1e-4;
            let fw = if hit_wall {
                (1700.0 - from.x) / (to.x - from.x)
            } else {
                1.0
            };
            if fw < f {
                crate::world::Trace {
                    fraction: fw,
                    end: from + (to - from) * fw,
                    normal: Vec3::X * -1.0,
                    hit: 1,
                    ..Default::default()
                }
            } else if f < 1.0 {
                crate::world::Trace {
                    fraction: f,
                    end: from + (to - from) * f,
                    normal: Vec3::Z,
                    hit: 0,
                    ..Default::default()
                }
            } else {
                crate::world::Trace {
                    end: to,
                    fraction: 1.0,
                    ..Default::default()
                }
            }
        }
        fn hazardous(&self, _p: Vec3) -> bool {
            false
        }
    }

    /// Record a fast corridor sighting so `traffic >= 1` at the origin cell.
    fn corridor(x: &mut Experience, origin: Vec3, a: Vec3, b: Vec3) {
        x.sight(origin, a, 1.0);
        x.sight(origin, b, 4.0); // moved > ENCOUNTER_MOVE in < PREV_KEEP_S: fast
    }

    #[test]
    fn overlook_same_height_only_learned_sector_no_flat_floor() {
        let mut x = Experience::default();
        let here = Vec3::ZERO;
        let enemy = Vec3::new(2000.0, 0.0, -36.0);
        corridor(&mut x, here, Vec3::new(600.0, 0.0, -36.0), enemy);
        // Flat open floor at our own height: no ray target qualifies.
        let [a, b] = x.overlook(&me(here), &Floor { wall: false }).unwrap();
        assert_eq!(a, enemy, "learned sector, same height allowed");
        assert_eq!(b, enemy, "duplicate when nothing else qualifies");
    }

    #[test]
    fn overlook_from_balcony_returns_separated_lower_targets() {
        let x = Experience::default();
        let perch = Vec3::new(0.0, 0.0, 192.0);
        let [a, b] = x
            .overlook(&me(perch), &Floor { wall: false })
            .expect("balcony above open ground has approach targets");
        // Chest-height aim points over the floor at z=-36.
        assert_eq!(a.z, 4.0);
        assert_eq!(b.z, 4.0);
        let sep = (a - perch)
            .truncate()
            .normalize_or_zero()
            .dot((b - perch).truncate().normalize_or_zero());
        assert!(
            sep < std::f32::consts::FRAC_1_SQRT_2,
            "directions must be separated, got dot {sep}"
        );
    }

    #[test]
    fn overlook_hidden_learned_sector_falls_back_to_rays() {
        let mut x = Experience::default();
        let perch = Vec3::new(0.0, 0.0, 192.0);
        let enemy = Vec3::new(2000.0, 0.0, -36.0); // behind the wall
        corridor(&mut x, perch, Vec3::new(400.0, 0.0, -36.0), enemy);
        let [a, b] = x.overlook(&me(perch), &Floor { wall: true }).unwrap();
        assert_ne!(a, enemy, "hidden sector is never returned");
        assert_ne!(b, enemy);
        assert_eq!(a.z, 4.0);
    }

    #[test]
    fn overlook_requires_ranged_weapon_with_ammo() {
        let mut x = Experience::default();
        let here = Vec3::ZERO;
        corridor(
            &mut x,
            here,
            Vec3::new(600.0, 0.0, -36.0),
            Vec3::new(2000.0, 0.0, -36.0),
        );
        // Crowbar (+ suit) only: no ranged gun at all.
        let mut crowbar = me(here);
        crowbar.weapons = (1 << 1) | (1 << 31);
        assert!(x.overlook(&crowbar, &Floor { wall: false }).is_none());
        // Dry Gauss with crowbar+suit still counts as dry.
        let mut dry = me(here);
        dry.weapons = (1 << 1) | (1 << GAUSS_WBIT) | (1 << 31);
        dry.ammo[GAUSS_AMMO_SLOT] = 0;
        assert!(x.overlook(&dry, &Floor { wall: false }).is_none());
        // A backup pistol (bit 1<<2) keeps the bot camp-capable.
        let mut pistol = dry;
        pistol.weapons |= 1 << 2;
        assert!(x.overlook(&pistol, &Floor { wall: false }).is_some());
    }

    #[test]
    fn overlook_rejects_steep_slopes_and_misses() {
        struct Steep;
        impl Geometry for Steep {
            fn trace(&self, _f: Vec3, to: Vec3) -> crate::world::Trace {
                crate::world::Trace {
                    end: to,
                    fraction: 0.5,
                    normal: Vec3::new(0.7, 0.0, 0.5), // too steep to stand
                    ..Default::default()
                }
            }
            fn hull(&self, _f: Vec3, to: Vec3, _d: bool) -> crate::world::Trace {
                crate::world::Trace {
                    end: to,
                    fraction: 1.0,
                    ..Default::default()
                }
            }
            fn hazardous(&self, _p: Vec3) -> bool {
                false
            }
        }
        let x = Experience::default();
        assert!(
            x.overlook(&me(Vec3::new(0.0, 0.0, 192.0)), &Steep)
                .is_none()
        );
        // Skybox: rays never terminate on world geometry.
        assert!(
            x.overlook(&me(Vec3::new(0.0, 0.0, 192.0)), &OpenGeo)
                .is_none()
        );
    }
}
