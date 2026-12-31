//! Per-rival behavioral memory: what each opponent repeatedly does, learned
//! only from our own visible observations and confirmed hits. Keyed by a
//! stable engine identity (never a name); bounded aggregate is all that is
//! persisted, transient per-life state is not.

use std::collections::HashMap;

use glam::Vec3;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::world::Player;

/// Fresh samples closer than this in time and space are the same sighting.
const DEDUP_S: f32 = 0.5;
const DEDUP_CELL: f32 = 64.0;
/// Rival is "camping" a spot revisited this many distinct times.
const CAMP_VISITS: u32 = 3;
/// A retreat only counts if the enemy actually left the hit area.
const RETREAT_DIST: f32 = 300.0;
/// Window after a hit in which enemy movement counts as a retreat.
const RETREAT_WINDOW_S: f32 = 3.0;
/// Confirmed hit observed this long ago no longer anchors learning.
const HIT_FRESH_S: f32 = 2.0;
/// EMA rate for continuous-style observations (jumps, range).
const EMA: f32 = 0.08;
/// Distinct rivals tracked; oldest contact is dropped beyond this.
const MAX_RIVALS: usize = 16;
/// Weapon histogram entries kept per rival.
const MAX_WEAPONS: usize = 4;
/// Transient revisit-count cells kept per rival before low-count pruning.
const MAX_VISIT_CELLS: usize = 16;
/// Serialization format version marker; on mismatch the loaded file is
/// treated as empty (server keeps defaults).
const VERSION: u32 = 1;

fn cell(p: Vec3) -> (i32, i32, i32) {
    (
        (p.x / DEDUP_CELL).floor() as i32,
        (p.y / DEDUP_CELL).floor() as i32,
        (p.z / DEDUP_CELL).floor() as i32,
    )
}

/// Stable nonzero key for a player: engine identity, userid fallback for
/// tests. Zero means "no usable identity" and is never learned from.
fn key(p: &Player) -> u64 {
    if p.identity != 0 {
        p.identity
    } else {
        p.userid.max(0) as u64
    }
}

fn finite(v: Vec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

/// What the bot knows about one opponent right now.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Read {
    /// 0..1: fraction of sightings where the rival was airborne.
    pub jumps: f32,
    /// Modal observed weapon (0 = unknown).
    pub weapon: u8,
    /// Preferred engagement distance; 0 = unknown.
    pub range: f32,
    /// A location the rival repeatedly revisits.
    pub camper: Option<Vec3>,
    /// Normalized direction the rival fled toward after a confirmed hit.
    pub retreat: Option<Vec3>,
}

/// Bounded aggregate about one rival. Learned fields persist; fields in the
/// `transient` block are rebuilt from live play and never serialized.
#[derive(Clone, Debug, Default)]
struct Rival {
    /// EMA 0..1 of airborne sightings.
    jumps: f32,
    /// Weapon observation counts, sorted by count, capped at MAX_WEAPONS.
    weapons: Vec<(u8, u32)>,
    /// EMA of engagement distance.
    range: f32,
    /// Representative camping spot once revisits mature.
    camper: Option<Vec3>,
    /// Normalized direction fled toward after our confirmed hit.
    retreat: Option<Vec3>,
    /// Last sighting time, for bounded eviction.
    last_seen: f32,
    // Transient (not persisted).
    last_cell: (i32, i32, i32),
    /// Cell -> distinct-visit count (incremented on cell entry only).
    visits: HashMap<(i32, i32, i32), u32>,
    /// Exact position where our last confirmed hit landed.
    hit_pos: Option<Vec3>,
    hit_time: f32,
}

impl Rival {
    /// True if a retreat from the anchored hit is observable this frame.
    fn retreat_pending(&self, now: f32) -> bool {
        self.hit_pos
            .filter(|_| now - self.hit_time <= RETREAT_WINDOW_S)
            .is_some()
    }

    fn clear_transient(&mut self) {
        self.last_cell = (i32::MAX, i32::MAX, i32::MAX);
        self.visits.clear();
        self.hit_pos = None;
        self.hit_time = 0.0;
    }
}

/// One persisted opponent record: compact row, no runtime-only state.
#[derive(Serialize, Deserialize)]
struct Rec {
    /// Engine identity; stored as i64 because TOML rejects big u64 values
    /// and the cast is lossless in both directions (bit-preserving).
    id: i64,
    jumps: f32,
    weapons: Vec<(u8, u32)>,
    range: f32,
    camper: Option<[f32; 3]>,
    retreat: Option<[f32; 3]>,
    last_seen: f32,
}

impl Rec {
    fn encode(id: u64, r: &Rival) -> Self {
        Self {
            id: id as i64,
            jumps: r.jumps,
            weapons: r.weapons.clone(),
            range: r.range,
            camper: r.camper.map(|v| v.to_array()),
            retreat: r.retreat.map(|v| v.to_array()),
            last_seen: r.last_seen,
        }
    }

    fn decode(self) -> (u64, Rival) {
        (
            self.id as u64,
            Rival {
                jumps: self.jumps,
                weapons: self.weapons,
                range: self.range,
                camper: self.camper.map(Vec3::from_array),
                retreat: self.retreat.map(Vec3::from_array),
                last_seen: self.last_seen,
                ..Rival::default()
            },
        )
    }
}

/// Wire format: version marker plus a bounded Vec of opponent records
/// (TOML cannot take a u64-keyed map, and a Vec keeps the file compact).
#[derive(Serialize, Deserialize)]
struct Persisted {
    #[serde(default = "default_version")]
    version: u32,
    rivals: Vec<Rec>,
}

fn default_version() -> u32 {
    VERSION
}

/// Persistent per-rival knowledge owned by one bot's brain.
#[derive(Clone, Debug)]
pub(crate) struct Rivals {
    rivals: HashMap<u64, Rival>,
    /// Slot -> identity key binding, so hits and forgets find the rival.
    slots: HashMap<i32, u64>,
    /// Most recently observed visible rival: key, exact position, time.
    /// Hit attribution uses this, not an arbitrary map pick.
    last_obs: Option<(u64, Vec3, f32)>,
    /// Format marker; foreign or future files are dropped on load.
    version: u32,
}

impl Default for Rivals {
    fn default() -> Self {
        Self {
            rivals: HashMap::new(),
            slots: HashMap::new(),
            last_obs: None,
            version: VERSION,
        }
    }
}

impl Serialize for Rivals {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        Persisted {
            version: self.version,
            rivals: self
                .rivals
                .iter()
                .map(|(&id, r)| Rec::encode(id, r))
                .collect(),
        }
        .serialize(s)
    }
}

impl<'de> Deserialize<'de> for Rivals {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let p = Persisted::deserialize(d)?;
        Ok(Self {
            rivals: p.rivals.into_iter().map(Rec::decode).collect(),
            slots: HashMap::new(),
            last_obs: None,
            version: p.version,
        })
    }
}

impl Rivals {
    /// Learn from one visible snapshot of an enemy (only visible state:
    /// position, movement, active weapon — never health or hidden data).
    pub(crate) fn observe(&mut self, me: &Player, enemy: Option<&Player>, now: f32) {
        let Some(enemy) = enemy else { return };
        if !enemy.alive || enemy.spectator || enemy.proxy || !me.alive {
            return;
        }
        let key = key(enemy);
        if key == 0 {
            return;
        }
        // Rebind the slot; the old identity's learned data is kept, because
        // forget()/eviction decide when aggregate state is dropped.
        self.slots.insert(enemy.slot, key);
        // Exact identity + position, used to attribute the next confirmed hit.
        self.last_obs = Some((key, enemy.pos, now));
        let c = cell(enemy.pos);
        let r = self.rivals.entry(key).or_default();
        // Spatiotemporal dedup: same cell within DEDUP_S is one sighting.
        if now - r.last_seen < DEDUP_S && r.last_cell == c {
            return;
        }
        r.last_seen = now;
        // Visits count cell entries (arrival from a different cell), so
        // standing in one spot cannot stack counts frame after frame.
        if r.last_cell != c {
            let v = r.visits.entry(c).or_insert(0);
            *v += 1;
            if *v >= CAMP_VISITS && r.camper.is_none() {
                r.camper = Some(enemy.pos);
            }
            if r.visits.len() > MAX_VISIT_CELLS {
                r.visits.retain(|_, &mut n| n >= CAMP_VISITS);
            }
        }
        r.last_cell = c;
        // Jump behavior: grounded/water/ladder ticks are not jumps.
        let air = (!enemy.grounded && !enemy.ladder && enemy.water == 0) as u8 as f32;
        r.jumps = if r.jumps == 0.0 && r.weapons.is_empty() {
            air
        } else {
            r.jumps + (air - r.jumps) * EMA
        };
        // Weapon histogram (0 = no weapon drawn, skip).
        if enemy.active != 0 {
            match r.weapons.iter().position(|(w, _)| *w == enemy.active) {
                Some(i) => r.weapons[i].1 += 1,
                None if r.weapons.len() < MAX_WEAPONS => r.weapons.push((enemy.active, 1)),
                None => {
                    // Histogram full: replace the weakest entry.
                    let i = r
                        .weapons
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, (_, n))| *n)
                        .map(|(i, _)| i)
                        .unwrap_or(0);
                    r.weapons[i] = (enemy.active, 1);
                }
            }
            r.weapons.sort_by_key(|w| std::cmp::Reverse(w.1));
        }
        // Preferred range: distance at which we keep meeting them.
        let dist = me.pos.distance(enemy.pos);
        r.range = if r.range == 0.0 {
            dist
        } else {
            r.range + (dist - r.range) * EMA
        };
        // Retreat: confirmed hit followed by sustained flight; store the
        // flight direction, not the (stale) position it led to.
        if r.retreat_pending(now) {
            let from = r.hit_pos.unwrap();
            let d = enemy.pos - from;
            if d.length() >= RETREAT_DIST {
                r.retreat = Some(d.normalize_or_zero());
                r.hit_pos = None;
            }
        }
        self.evict();
    }

    /// Our shot on the currently observed rival just connected.
    pub(crate) fn hit(&mut self, now: f32) {
        let Some((key, pos, t)) = self.last_obs else {
            return;
        };
        if now - t > HIT_FRESH_S {
            return;
        }
        if let Some(r) = self.rivals.get_mut(&key) {
            r.hit_pos = Some(pos);
            r.hit_time = now;
        }
    }

    /// The rival bound to this slot left, died or was replaced: clear its
    /// transient state. Learned aggregates survive (deaths are routine).
    pub(crate) fn forget(&mut self, slot: i32) {
        let Some(key) = self.slots.remove(&slot) else {
            return;
        };
        if let Some(r) = self.rivals.get_mut(&key) {
            r.clear_transient();
        }
        if matches!(self.last_obs, Some((k, _, _)) if k == key) {
            self.last_obs = None;
        }
    }

    /// New life: clear transient per-life state, keep learned aggregates.
    pub(crate) fn reset_life(&mut self) {
        for r in self.rivals.values_mut() {
            r.hit_pos = None;
            r.hit_time = 0.0;
        }
        self.last_obs = None;
    }

    /// Loaded data sanity check: reject corrupt or foreign files.
    pub(crate) fn valid(&self) -> bool {
        if self.version != VERSION || self.rivals.len() > MAX_RIVALS {
            return false;
        }
        self.rivals.iter().all(|(&id, r)| {
            id != 0
                && (0.0..=1.0).contains(&r.jumps)
                && (r.range == 0.0 || (r.range.is_finite() && r.range > 0.0))
                && r.weapons.len() <= MAX_WEAPONS
                && r.weapons
                    .iter()
                    .all(|(w, n)| *n > 0 && r.weapons.iter().filter(|o| o.0 == *w).count() == 1)
                && r.camper.map(finite).unwrap_or(true)
                && r.retreat.map(finite).unwrap_or(true)
                && r.last_seen.is_finite()
        })
    }

    /// Query what we know about one opponent.
    pub(crate) fn read(&self, enemy: &Player) -> Read {
        let Some(r) = self.rivals.get(&key(enemy)) else {
            return Read::default();
        };
        Read {
            jumps: r.jumps.clamp(0.0, 1.0),
            weapon: r.weapons.first().map(|w| w.0).unwrap_or(0),
            range: r.range,
            camper: r.camper,
            retreat: r.retreat,
        }
    }

    /// Bound the map: drop the least recently seen identity (never the newest).
    fn evict(&mut self) {
        if self.rivals.len() <= MAX_RIVALS {
            return;
        }
        let oldest = self
            .rivals
            .iter()
            .min_by(|a, b| a.1.last_seen.total_cmp(&b.1.last_seen))
            .map(|(&k, _)| k);
        if let Some(k) = oldest {
            self.rivals.remove(&k);
            self.slots.retain(|_, v| *v != k);
            if matches!(self.last_obs, Some((kk, _, _)) if kk == k) {
                self.last_obs = None;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bot(slot: i32) -> Player {
        Player {
            slot,
            alive: true,
            ..Default::default()
        }
    }

    fn enemy(slot: i32, userid: i32, pos: Vec3) -> Player {
        Player {
            slot,
            userid,
            pos,
            alive: true,
            grounded: true,
            active: 9,
            ..Default::default()
        }
    }

    #[test]
    fn observe_builds_jump_and_weapon_stats() {
        let mut rv = Rivals::default();
        let me = bot(0);
        let mut e = enemy(1, 42, Vec3::new(500.0, 0.0, 0.0));
        for i in 0..50 {
            e.grounded = i % 2 == 1; // half the sightings airborne
            rv.observe(&me, Some(&e), i as f32 * 2.0);
            e.pos.x += 200.0; // move out of the dedup cell each time
        }
        let read = rv.read(&e);
        assert!((read.jumps - 0.5).abs() < 0.2, "jumps {}", read.jumps);
        assert_eq!(read.weapon, 9);
        assert!(read.range > 0.0);
    }

    #[test]
    fn dedup_collapses_same_spot_rapid_snapshots() {
        let mut rv = Rivals::default();
        let me = bot(0);
        let e = enemy(1, 7, Vec3::splat(100.0));
        for t in 0..20 {
            rv.observe(&me, Some(&e), t as f32 * 0.05);
        }
        // All snapshots were one sighting: jumps is a single sample, not ~1.
        let read = rv.read(&e);
        assert!(
            read.jumps < 0.5,
            "deduped sightings must not stack, got {}",
            read.jumps
        );
    }

    #[test]
    fn camper_requires_repeated_revisits() {
        let mut rv = Rivals::default();
        let me = bot(0);
        let mut e = enemy(1, 5, Vec3::ZERO);
        // Two distinct entries into the ZERO cell: not a camper yet.
        for k in 0..2 {
            e.pos = Vec3::new(k as f32 * 400.0 + 100.0, 0.0, 0.0);
            rv.observe(&me, Some(&e), k as f32 * 5.0);
            e.pos = Vec3::ZERO;
            rv.observe(&me, Some(&e), k as f32 * 5.0 + 1.0);
        }
        assert!(rv.read(&e).camper.is_none());
        // Third distinct entry crosses the threshold.
        e.pos = Vec3::new(900.0, 0.0, 0.0);
        rv.observe(&me, Some(&e), 14.0);
        e.pos = Vec3::ZERO;
        rv.observe(&me, Some(&e), 15.0);
        assert!(rv.read(&e).camper.is_some());
    }

    #[test]
    fn camper_counts_do_not_stack_from_staying_put() {
        let mut rv = Rivals::default();
        let me = bot(0);
        let e = enemy(1, 6, Vec3::ZERO);
        // Long stay in one cell: many sightings, one visit.
        for t in 0..40 {
            rv.observe(&me, Some(&e), t as f32 * 1.0);
        }
        assert!(rv.read(&e).camper.is_none());
    }

    #[test]
    fn retreat_direction_tracked_after_confirmed_hit_flight() {
        let mut rv = Rivals::default();
        let me = bot(0);
        let mut e = enemy(1, 9, Vec3::ZERO);
        rv.observe(&me, Some(&e), 0.0);
        rv.hit(0.1);
        // Enemy still near the hit anchor: no retreat yet.
        e.pos = Vec3::new(100.0, 0.0, 0.0);
        rv.observe(&me, Some(&e), 1.0);
        assert!(rv.read(&e).retreat.is_none());
        // Fled far from the anchor: normalized flight direction learned.
        e.pos = Vec3::new(600.0, 0.0, 0.0);
        rv.observe(&me, Some(&e), 2.0);
        let retreat = rv.read(&e).retreat.unwrap();
        assert!((retreat - Vec3::X).length() < 1e-3, "retreat {retreat:?}");
    }

    #[test]
    fn hit_without_recent_sighting_is_ignored() {
        let mut rv = Rivals::default();
        let me = bot(0);
        let mut e = enemy(1, 3, Vec3::ZERO);
        rv.observe(&me, Some(&e), 0.0);
        rv.hit(10.0); // sighting went stale
        e.pos = Vec3::new(1000.0, 0.0, 0.0);
        rv.observe(&me, Some(&e), 10.5);
        assert!(rv.read(&e).retreat.is_none());
    }

    #[test]
    fn forget_keeps_aggregates_and_slot_reuse_does_not_delete() {
        let mut rv = Rivals::default();
        let me = bot(0);
        let e = enemy(1, 11, Vec3::new(300.0, 0.0, 0.0));
        rv.observe(&me, Some(&e), 0.0);
        rv.hit(0.1);
        rv.forget(1); // death: learned data survives, pending hit cleared
        assert_eq!(rv.read(&e).weapon, 9);
        let e2 = enemy(1, 11, Vec3::new(2000.0, 0.0, 0.0));
        rv.observe(&me, Some(&e2), 0.5);
        assert!(
            rv.read(&e2).retreat.is_none(),
            "forgotten hit anchor must not fire"
        );
        // Same slot, different player: old identity's aggregate is kept and
        // nothing leaks between the two identities.
        let mut e3 = enemy(1, 12, Vec3::new(300.0, 0.0, 0.0));
        e3.active = 4;
        rv.observe(&me, Some(&e3), 1.0);
        assert_eq!(rv.read(&e).weapon, 9);
        assert_eq!(rv.read(&e3).weapon, 4);
    }

    #[test]
    fn reset_life_keeps_aggregates_clears_pending_hit() {
        let mut rv = Rivals::default();
        let me = bot(0);
        let e = enemy(1, 21, Vec3::ZERO);
        rv.observe(&me, Some(&e), 0.0);
        rv.hit(0.1);
        rv.reset_life();
        // Pending hit gone: flight afterwards is not a retreat.
        let mut e2 = enemy(1, 21, Vec3::new(900.0, 0.0, 0.0));
        rv.observe(&me, Some(&e2), 0.5);
        assert!(rv.read(&e2).retreat.is_none());
        // But the learned weapon survived.
        e2.pos = Vec3::new(1900.0, 0.0, 0.0);
        rv.observe(&me, Some(&e2), 1.0);
        assert_eq!(rv.read(&e2).weapon, 9);
    }

    #[test]
    fn restart_roundtrip_keeps_aggregates_drops_transient() {
        let mut rv = Rivals::default();
        let me = bot(0);
        let mut e = enemy(1, 33, Vec3::new(400.0, 0.0, 0.0));
        e.grounded = false;
        rv.observe(&me, Some(&e), 0.0);
        rv.hit(0.1);
        let mut back: Rivals = toml::from_str(&toml::to_string(&rv).unwrap()).unwrap();
        assert!(back.valid());
        e.grounded = true;
        assert!(back.read(&e).weapon == 9 || back.read(&e).jumps > 0.0);
        assert!(back.read(&e).jumps > 0.9);
        // Persisted aggregate only: transient hit anchor must not have survived.
        e.pos = Vec3::new(2000.0, 0.0, 0.0);
        back.observe(&me, Some(&e), 0.2);
        assert!(back.read(&e).retreat.is_none());
    }

    #[test]
    fn toml_roundtrip_high_bit_key_and_mixed_weapons_survive_forget() {
        let mut rv = Rivals::default();
        let me = bot(0);
        let mut e = Player {
            slot: 2,
            userid: -1,
            identity: u64::MAX, // TOML cannot hold this as u64
            pos: Vec3::new(100.0, 0.0, 0.0),
            alive: true,
            grounded: true,
            active: 4,
            ..Default::default()
        };
        rv.observe(&me, Some(&e), 0.0);
        e.active = 7;
        e.pos.x += 200.0;
        rv.observe(&me, Some(&e), 1.0);
        e.active = 4;
        e.pos.x += 200.0;
        rv.observe(&me, Some(&e), 2.0);
        rv.hit(2.1);
        rv.forget(2); // death before save: aggregates must survive
        let mut back: Rivals = toml::from_str(&toml::to_string(&rv).unwrap()).unwrap();
        assert!(back.valid());
        assert_eq!(back.rivals.keys().copied().collect::<Vec<_>>(), [u64::MAX]);
        // Mixed-weapons histogram survived: 4 seen twice, 7 once.
        assert_eq!(back.rivals[&u64::MAX].weapons, vec![(4, 2), (7, 1)]);
        assert_eq!(back.read(&e).weapon, 4);
        // Transient hit anchor did not survive the roundtrip.
        e.pos = Vec3::new(1000.0, 0.0, 0.0);
        back.observe(&me, Some(&e), 2.5);
        assert!(back.read(&e).retreat.is_none());
    }

    #[test]
    fn valid_rejects_foreign_version() {
        let mut rv = Rivals::default();
        rv.version = VERSION + 1;
        assert!(!rv.valid());
    }

    #[test]
    fn default_is_valid() {
        assert!(Rivals::default().valid());
    }

    #[test]
    fn evict_drops_oldest_contact() {
        let mut rv = Rivals::default();
        let me = bot(0);
        let first = enemy(1, 1, Vec3::new(100.0, 0.0, 0.0));
        rv.observe(&me, Some(&first), 0.0);
        for i in 0..MAX_RIVALS {
            let e = enemy(
                (i + 2) as i32,
                (i + 2) as i32,
                Vec3::new(100.0 + 300.0 * i as f32, 0.0, 0.0),
            );
            rv.observe(&me, Some(&e), (i + 1) as f32 * 10.0);
        }
        // One more distinct identity: the oldest (first) must be dropped.
        let extra = enemy(30, 30, Vec3::new(9000.0, 0.0, 0.0));
        rv.observe(&me, Some(&extra), 1000.0);
        assert!(rv.rivals.len() <= MAX_RIVALS);
        assert_eq!(rv.read(&first), Read::default());
        assert_ne!(rv.read(&extra), Read::default());
    }

    #[test]
    fn dead_or_spectator_snapshots_are_ignored() {
        let mut rv = Rivals::default();
        let me = bot(0);
        let mut e = enemy(1, 77, Vec3::ONE);
        e.alive = false;
        rv.observe(&me, Some(&e), 0.0);
        assert_eq!(rv.read(&e), Read::default());
        e.alive = true;
        e.spectator = true;
        rv.observe(&me, Some(&e), 0.1);
        assert_eq!(rv.read(&e), Read::default());
    }
}
