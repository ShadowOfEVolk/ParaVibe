//! Mechanics: learned audible-signal danger (sirens/traps), shelters from
//! surviving those episodes, and useful door-activator buttons. Persists
//! bounded evidence only (counts + positions); everything decays with a
//! half-life so stale or coincidental patterns expire. Serialization is
//! serde-based (transient fields skipped); the brain owner does file IO.
//! Only sounds audible from the bot's actual position open episodes, and
//! ordinary player frags are never trap evidence.

use crate::world::{Geometry, Item, Player};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Deaths inside a tight cue-follow or button press window are direct.
const PRESS_WINDOW: f32 = 8.0;
/// Long alarms repeat; their consequence may lag 15-45s after the first sound.
const ALARM_WINDOW: f32 = 45.0;
/// How recent our own position snapshot must be to hear/locate from.
const FRESH: f32 = 1.0;
/// Distinct victims needed before a cue counts as dangerous (coincidence guard).
const MIN_VICTIMS: usize = 2;
/// Distinct dangerous episodes needed before a shelter is trusted.
const MIN_EPISODES: f32 = 2.0;
const PRUNE_TICK: f32 = 30.0;
/// Evidence half-life in seconds; untouched evidence fades to nothing.
const HALF_LIFE: f32 = 600.0;
/// Max range a sound of volume 1.0 is considered audible from the observer.
// shortcut: flat radius instead of HL attenuation curve, fine for a bot
const AUDIBLE_BASE: f32 = 1024.0;
/// HL button use reach.
const USE_DIST: f32 = 64.0;
/// Buttons/doors are only registered when seen this close.
const SEE_DIST: f32 = 2048.0;
/// Cooldown between button presses so we never mash use every frame.
const BTN_COOLDOWN: f32 = 2.0;
/// Positions closer than this are the same button/shelter.
const SAME_SPOT: f32 = 96.0;
const MIN_DOOR_MOVE: f32 = 8.0;
/// A shelter must be at least this far from any observed death of its episode.
const SAFE_MARGIN: f32 = 512.0;
/// Unproven buttons get at most this many tries before being treated as noise.
const MAX_UNPROVEN_USES: f32 = 4.0;
/// Kills must dominate plays for a cue to stay dangerous.
const DANGER_RATIO: f32 = 0.5;
const MAX_ACTIVE_EPISODES: usize = 4;
const MAX_CUES: usize = 64;
const MAX_SHELTERS: usize = 64;
const MAX_BUTTONS: usize = 64;
const POS_LIMIT: f32 = 65536.0;
const CELL: f32 = 192.0;

fn enough(count: f32, at: f32, now: f32, threshold: f32) -> bool {
    decay(count, at, now).round() >= threshold
}

fn decay(v: f32, at: f32, now: f32) -> f32 {
    v * f32::exp2(-(now - at).max(0.0) / HALF_LIFE)
}

fn audible(obs: Vec3, pos: Vec3, volume: f32) -> bool {
    obs.distance(pos) <= volume.max(0.0) * AUDIBLE_BASE
}

fn cell(p: Vec3) -> [i32; 3] {
    [
        (p.x / CELL).floor() as i32,
        (p.y / CELL).floor() as i32,
        (p.z / CELL).floor() as i32,
    ]
}

fn a3(p: Vec3) -> [f32; 3] {
    [p.x, p.y, p.z]
}

fn v3(a: [f32; 3]) -> Vec3 {
    Vec3::from(a)
}

fn finite(a: [f32; 3]) -> bool {
    a[0].is_finite() && a[1].is_finite() && a[2].is_finite()
}

fn sane(v: f32) -> bool {
    v.is_finite() && v >= 0.0 && v < 1e6
}

/// Timestamps outlive counts: servers can run for weeks.
fn sane_time(v: f32) -> bool {
    v.is_finite() && v >= 0.0 && v < 1e9
}

/// u64 sound keys as hex strings: TOML integers are i64 and cannot hold keys
/// above i64::MAX, while keys are arbitrary non-zero hashes.
mod key_hex {
    use serde::{Deserialize, Deserializer, Serializer};
    pub fn serialize<S: Serializer>(k: &u64, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(&format_args!("{k:#x}"))
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
        let s = String::deserialize(d)?;
        u64::from_str_radix(s.trim_start_matches("0x").trim_start_matches("0X"), 16)
            .map_err(serde::de::Error::custom)
    }
}

/// Persisted evidence only: counts and positions, no timers or hidden state.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Learned {
    cues: Vec<Cue>,
    shelters: Vec<Shelter>,
    buttons: Vec<Btn>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Cue {
    #[serde(with = "key_hex")]
    key: u64,
    pos: [f32; 3],
    plays: f32,
    /// Distinct victims across dangerous episodes of this key.
    kills: f32,
    at: f32,
}

impl Cue {
    /// 0 unless corroborated by enough distinct victims relative to plays.
    fn danger(&self, now: f32) -> f32 {
        if !enough(self.kills, self.at, now, MIN_VICTIMS as f32) {
            return 0.0;
        }
        if decay(self.kills, self.at, now) <= DANGER_RATIO * (decay(self.plays, self.at, now) + 1.0)
        {
            return 0.0;
        }
        decay(self.kills, self.at, now)
    }
}

/// A real grounded position where the bot survived dangerous episodes of one
/// key. Trusted only after separate episodes corroborate it.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Shelter {
    #[serde(with = "key_hex")]
    key: u64,
    pos: [f32; 3],
    survived: f32,
    at: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Btn {
    /// Entity id, so LOS may end on the brush itself (trace.hit == id).
    id: i32,
    pos: [f32; 3],
    uses: f32,
    /// Door motions credited to this button (LOS-visible after a press).
    moved: f32,
    /// Trap deaths from episodes this button's cue preceded: a dangerous trigger.
    penalty: f32,
    at: f32,
}

/// One active alarm episode: a cue (possibly repeating) plus its fallout.
struct Episode {
    pos: Vec3,
    vol: f32,
    last: f32,
    /// (slot, observed position if any) per distinct trap victim.
    deaths: Vec<(i32, Option<Vec3>)>,
    /// Cells with observed deaths this episode; shelters avoid them.
    death_cells: Vec<[i32; 3]>,
    /// Our grounded position when the deaths happened, not minutes later.
    my_pos: Option<Vec3>,
    /// Button we pressed shortly before this cue started, if any.
    trigger: Option<Vec3>,
}

/// Learned behavior for one character on one map. Persisted evidence is
/// `mem`; everything else is transient and skipped on serialization.
#[derive(Default, Serialize, Deserialize)]
pub(crate) struct Mechanics {
    mem: Learned,
    /// Bounded set of overlapping audible episodes, keyed by sound key.
    #[serde(skip)]
    active: HashMap<u64, Episode>,
    /// Other players' last observed positions.
    #[serde(skip)]
    seen: HashMap<i32, (Vec3, f32)>,
    /// Our own last state: (pos, grounded, alive, time).
    #[serde(skip)]
    me: Option<(Vec3, bool, bool, f32)>,
    /// Watched (visible) door entities: id -> last pos.
    #[serde(skip)]
    doors: HashMap<i32, Vec3>,
    /// Our last suggested button press: (pos, time).
    #[serde(skip)]
    pending: Option<(Vec3, f32)>,
    #[serde(skip)]
    last_press: f32,
    #[serde(skip)]
    my_slot: i32,
    #[serde(skip)]
    last_prune: f32,
}

impl Mechanics {
    fn cue_by_key(&mut self, key: u64) -> Option<&mut Cue> {
        self.mem.cues.iter_mut().find(|c| c.key == key)
    }

    fn btn_near(&mut self, pos: Vec3) -> Option<&mut Btn> {
        self.mem
            .buttons
            .iter_mut()
            .find(|b| v3(b.pos).distance(pos) <= SAME_SPOT)
    }

    /// Only world/suicide deaths are trap evidence; ordinary player frags
    /// never turn sounds into alarms.
    pub fn death(&mut self, victim: i32, killer: i32, now: f32) {
        if killer > 0 && killer != victim {
            return;
        }
        let vpos = self
            .seen
            .get(&victim)
            .filter(|&&(_, t)| now - t <= FRESH)
            .map(|&(p, _)| p);
        // Public kill feed counts even without an observed position; only the
        // death location handling uses observed positions.
        for ep in self.active.values_mut() {
            let relevant = vpos.map_or(now - ep.last <= ALARM_WINDOW, |vp| {
                (now - ep.last <= ALARM_WINDOW && audible(vp, ep.pos, ep.vol))
                    || ep.death_cells.contains(&cell(vp))
            });
            if relevant && !ep.deaths.iter().any(|&(s, _)| s == victim) {
                // Cluster occurs now: snapshot where we stand, not at expiry.
                if let Some((mp, grounded, alive, mt)) = self.me {
                    if ep.my_pos.is_none()
                        && now - mt <= FRESH
                        && alive
                        && grounded
                        && audible(mp, ep.pos, ep.vol)
                    {
                        ep.my_pos = Some(mp);
                    }
                }
                ep.deaths.push((victim, vpos));
                if let Some(vp) = vpos {
                    ep.death_cells.push(cell(vp));
                }
            }
        }
    }

    pub fn cue(&mut self, key: u64, pos: Vec3, volume: f32, now: f32) {
        if key == 0 || volume <= 0.0 {
            return;
        }
        // Only sounds actually audible from our last real position open (or
        // extend) an episode; never join an alarm we never heard.
        let Some((mp, _, alive, mt)) = self.me else {
            return;
        };
        if !alive || now - mt > FRESH || !audible(mp, pos, volume) {
            return;
        }
        let fresh = self
            .active
            .get(&key)
            .is_some_and(|ep| now - ep.last <= ALARM_WINDOW);
        if fresh {
            if let Some(ep) = self.active.get_mut(&key) {
                ep.last = now;
                ep.vol = ep.vol.max(volume);
            }
        } else {
            if self.active.contains_key(&key) {
                // The old episode is long over: this repeat starts a new one.
                self.finalize(key, now);
            } else if self.active.len() >= MAX_ACTIVE_EPISODES {
                // Evict (and finalize) the stalest overlapping episode.
                let oldest = self
                    .active
                    .iter()
                    .min_by(|a, b| a.1.last.total_cmp(&b.1.last))
                    .map(|(k, _)| *k);
                if let Some(k) = oldest {
                    self.finalize(k, now);
                }
            }
            // A cue right after our own press names that button as trigger.
            let trigger = self
                .pending
                .filter(|&(_, t)| now - t <= PRESS_WINDOW)
                .map(|(p, _)| p);
            self.active.insert(
                key,
                Episode {
                    pos,
                    vol: volume,
                    last: now,
                    deaths: Vec::new(),
                    death_cells: Vec::new(),
                    my_pos: None,
                    trigger,
                },
            );
        }
        // One play per episode: repeat emits of a long alarm must not
        // inflate plays (danger compares kills against plays).
        if let Some(c) = self.cue_by_key(key) {
            c.plays = decay(c.plays, c.at, now) + 1.0;
            // Drift the remembered position toward recent play locations.
            let old = v3(c.pos);
            c.pos = a3(old.lerp(pos, 0.2));
            c.at = now;
        } else {
            self.mem.cues.push(Cue {
                key,
                pos: a3(pos),
                plays: 1.0,
                kills: 0.0,
                at: now,
            });
            if self.mem.cues.len() > MAX_CUES {
                self.mem.cues.remove(0);
            }
        }
    }

    /// Close an episode: credit its kills (public feed, distinct victims),
    /// penalize a trigger button whose cue repeatedly precedes mass deaths,
    /// and — once corroborated — learn the spot we held through it.
    fn finalize(&mut self, key: u64, now: f32) {
        let Some(ep) = self.active.remove(&key) else {
            return;
        };
        let distinct = ep.deaths.len();
        if distinct < MIN_VICTIMS {
            return; // mere machine noise or lone coincidences: no evidence
        }
        if let Some(c) = self.cue_by_key(key) {
            c.kills = decay(c.kills, c.at, now) + distinct as f32;
            c.at = now;
        }
        if let Some(tpos) = ep.trigger {
            if let Some(b) = self.btn_near(tpos) {
                b.penalty = decay(b.penalty, b.at, now) + distinct as f32;
                b.at = now;
            }
        }
        let Some(my) = ep.my_pos else {
            return;
        };
        // We died in it, or stood where someone died: not a shelter.
        if ep.deaths.iter().any(|&(s, _)| s == self.my_slot) || ep.death_cells.contains(&cell(my)) {
            return;
        }
        if ep
            .deaths
            .iter()
            .any(|&(_, p)| p.is_some_and(|p| p.distance(my) < SAFE_MARGIN))
        {
            return;
        }
        match self
            .mem
            .shelters
            .iter_mut()
            .find(|s| s.key == key && v3(s.pos).distance(my) <= SAME_SPOT)
        {
            Some(s) => {
                s.survived = decay(s.survived, s.at, now) + 1.0;
                s.pos = a3(v3(s.pos).lerp(my, 0.2));
                s.at = now;
            }
            None => {
                self.mem.shelters.push(Shelter {
                    key,
                    pos: a3(my),
                    survived: 1.0,
                    at: now,
                });
                if self.mem.shelters.len() > MAX_SHELTERS {
                    self.mem.shelters.remove(0);
                }
            }
        }
    }

    pub fn forget(&mut self, slot: i32) {
        self.seen.remove(&slot);
    }

    pub fn reset_life(&mut self) {
        self.active.clear();
        self.pending = None;
        self.last_press = 0.0;
    }

    pub fn observe(
        &mut self,
        me: &Player,
        enemy: Option<&Player>,
        items: &[Item],
        now: f32,
        geo: &impl Geometry,
    ) {
        self.my_slot = me.slot;
        self.me = Some((me.pos, me.grounded, me.alive, now));
        self.seen.insert(me.slot, (me.pos, now));
        if let Some(e) = enemy.filter(|e| e.alive) {
            self.seen.insert(e.slot, (e.pos, now));
        }
        if now - self.last_prune >= PRUNE_TICK {
            self.last_prune = now;
            self.mem.cues.retain(|c| {
                sane(c.plays) && sane(c.kills) && decay(c.plays.max(c.kills), c.at, now) >= 0.05
            });
            self.mem
                .shelters
                .retain(|s| sane(s.survived) && decay(s.survived, s.at, now) >= 0.05);
            self.mem.buttons.retain(|b| {
                sane(b.uses)
                    && sane(b.moved)
                    && sane(b.penalty)
                    && decay(b.uses.max(b.moved).max(b.penalty), b.at, now) >= 0.05
            });
        }
        // Finalize episodes whose last sound faded out: exactly when the
        // alarm window closes, not on a prune-tick schedule.
        let expired: Vec<u64> = self
            .active
            .iter()
            .filter(|(_, ep)| now - ep.last > ALARM_WINDOW)
            .map(|(k, _)| *k)
            .collect();
        for k in expired {
            self.finalize(k, now);
        }
        if self.pending.is_some_and(|(_, t)| now - t > PRESS_WINDOW) {
            self.pending = None;
        }
        for it in items {
            // Brush buttons/rotating buttons: available = at-rest and usable.
            let is_btn = it.available
                && (it.classname.contains("func_button")
                    || it.classname.contains("func_rot_button"));
            let is_door = !is_btn && it.classname.contains("func_door");
            if !is_btn && !is_door {
                continue;
            }
            // Register/watch only what we actually see: proximity plus a real
            // trace (reaching it, or stopping on its own brush).
            if me.pos.distance(it.pos) > SEE_DIST {
                continue;
            }
            let tr = geo.trace(me.eye, it.pos);
            if tr.fraction < 0.95 && tr.hit != it.id {
                continue;
            }
            if is_btn {
                if let Some(b) = self.btn_near(it.pos) {
                    b.pos = a3(v3(b.pos).lerp(it.pos, 0.2));
                    b.id = it.id;
                } else if self.mem.buttons.len() < MAX_BUTTONS {
                    self.mem.buttons.push(Btn {
                        id: it.id,
                        pos: a3(it.pos),
                        uses: 0.0,
                        moved: 0.0,
                        penalty: 0.0,
                        at: now,
                    });
                }
            } else {
                self.watch_door(it, now, geo);
            }
        }
    }

    /// Credit the pending button press when a watched door visibly moves.
    fn watch_door(&mut self, it: &Item, now: f32, geo: &impl Geometry) {
        let Some(old) = self.doors.insert(it.id, it.pos) else {
            return;
        };
        if old.distance(it.pos) < MIN_DOOR_MOVE {
            return;
        }
        let Some((bpos, t)) = self.pending.take() else {
            return;
        };
        if now - t > PRESS_WINDOW {
            return;
        }
        // The press caused the motion only if the trace reaches the door or
        // stops on the door brush itself.
        let tr = geo.trace(bpos, it.pos);
        if tr.fraction < 0.95 && tr.hit != it.id {
            return;
        }
        if let Some(b) = self.btn_near(bpos) {
            b.moved = decay(b.moved, b.at, now) + 1.0;
            b.at = now;
        }
    }

    pub fn goal(
        &self,
        me: &Player,
        _enemy: Option<&Player>,
        now: f32,
        _geo: &impl Geometry,
    ) -> Option<(Vec3, &'static str)> {
        // Any corroborated dangerous episode audible from where we stand,
        // including ones our own trigger button started.
        let (key, ep_pos) = self
            .active
            .iter()
            .filter(|(_, ep)| now - ep.last <= ALARM_WINDOW && audible(me.pos, ep.pos, ep.vol))
            .find(|(k, _)| {
                self.mem
                    .cues
                    .iter()
                    .find(|c| c.key == **k)
                    .is_some_and(|c| c.danger(now) > 0.0)
            })
            .map(|(k, ep)| (*k, ep.pos))?;
        // Flee to a proven shelter for this key.
        let mut best: Option<(f32, Vec3)> = None;
        for s in &self.mem.shelters {
            if s.key != key || !enough(s.survived, s.at, now, MIN_EPISODES) {
                continue;
            }
            let p = v3(s.pos);
            let dm = me.pos.distance(p);
            // Already standing on it is fine: only a *closer*-to-danger spot is wrong.
            if dm > 4096.0 || p.distance(ep_pos) < me.pos.distance(ep_pos) - 1.0 {
                continue;
            }
            let score = decay(s.survived, s.at, now);
            if best.map_or(true, |(b, _)| score > b) {
                best = Some((score, p));
            }
        }
        best.map(|(_, p)| (p, "shelter"))
    }

    pub fn use_button(&mut self, me: &Player, now: f32, geo: &impl Geometry) -> Option<Vec3> {
        if now - self.last_press < BTN_COOLDOWN {
            return None;
        }
        let mut best: Option<(f32, Vec3)> = None;
        for b in &self.mem.buttons {
            let p = v3(b.pos);
            if me.pos.distance(p) > USE_DIST {
                continue;
            }
            let tr = geo.trace(me.eye, p);
            if tr.fraction < 0.95 && tr.hit != b.id {
                continue;
            }
            let moved = decay(b.moved, b.at, now);
            let uses = decay(b.uses, b.at, now);
            // Never re-press a trigger whose cue repeatedly killed people.
            if decay(b.penalty, b.at, now) >= 1.0 {
                continue;
            }
            // Proven activators first; unproven ones get a bounded number of tries.
            let score = if moved >= 1.0 {
                moved / (uses + 1.0) + 10.0
            } else if uses < MAX_UNPROVEN_USES {
                1.0 / (uses + 1.0)
            } else {
                0.0
            };
            if score <= 0.0 {
                continue;
            }
            if best.map_or(true, |(s, _)| score > s) {
                best = Some((score, p));
            }
        }
        let (_, p) = best?;
        if let Some(b) = self.btn_near(p) {
            b.uses = decay(b.uses, b.at, now) + 1.0;
            b.at = now;
        }
        self.pending = Some((p, now));
        self.last_press = now;
        Some(p)
    }

    /// Structural sanity of persisted evidence: finite, non-negative, bounded.
    pub fn valid(&self) -> bool {
        self.mem.cues.len() <= MAX_CUES
            && self.mem.shelters.len() <= MAX_SHELTERS
            && self.mem.buttons.len() <= MAX_BUTTONS
            && self.mem.cues.iter().all(|c| {
                c.key != 0 && finite(c.pos) && sane(c.plays) && sane(c.kills) && sane_time(c.at)
            })
            && self.mem.shelters.iter().all(|s| {
                s.key != 0
                    && finite(s.pos)
                    && sane(s.survived)
                    && sane_time(s.at)
                    && s.pos.iter().all(|v| v.abs() <= POS_LIMIT)
            })
            && self.mem.buttons.iter().all(|b| {
                finite(b.pos)
                    && sane(b.uses)
                    && sane(b.moved)
                    && sane(b.penalty)
                    && sane_time(b.at)
                    && b.pos.iter().all(|v| v.abs() <= POS_LIMIT)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FlatGeo;
    impl Geometry for FlatGeo {
        fn trace(&self, _from: Vec3, _to: Vec3) -> crate::world::Trace {
            crate::world::Trace {
                fraction: 1.0,
                ..Default::default()
            }
        }
        fn hull(&self, _from: Vec3, _to: Vec3, _duck: bool) -> crate::world::Trace {
            crate::world::Trace {
                fraction: 1.0,
                ..Default::default()
            }
        }
        fn hazardous(&self, _p: Vec3) -> bool {
            false
        }
    }

    /// Wall along x=300 blocks traces that cross it; hits stop on the wall.
    struct WallGeo;
    impl Geometry for WallGeo {
        fn trace(&self, from: Vec3, to: Vec3) -> crate::world::Trace {
            let blocked = from.x.min(to.x) < 300.0 && from.x.max(to.x) > 300.0;
            crate::world::Trace {
                fraction: if blocked { 0.5 } else { 1.0 },
                hit: 0,
                ..Default::default()
            }
        }
        fn hull(&self, from: Vec3, to: Vec3, _duck: bool) -> crate::world::Trace {
            self.trace(from, to)
        }
        fn hazardous(&self, _p: Vec3) -> bool {
            false
        }
    }

    fn bot(slot: i32, p: Vec3) -> Player {
        Player {
            pos: p,
            eye: p + Vec3::new(0.0, 0.0, 28.0),
            alive: true,
            health: 100.0,
            slot,
            grounded: true,
            ..Default::default()
        }
    }

    fn btn_item(id: i32, p: Vec3) -> Item {
        Item {
            id,
            pos: p,
            classname: "func_button".into(),
            available: true,
        }
    }

    fn door_item(id: i32, p: Vec3) -> Item {
        Item {
            id,
            pos: p,
            classname: "func_door".into(),
            available: false,
        }
    }

    /// Regression: a cue inaudible from our actual position must open no
    /// episode and leave no evidence, even if people die somewhere.
    #[test]
    fn inaudible_cue_opens_nothing() {
        let mut m = Mechanics::default();
        let me = bot(1, Vec3::new(0.0, 0.0, 0.0));
        m.observe(&me, None, &[], 0.0, &FlatGeo);
        m.cue(0xA11, Vec3::new(20000.0, 0.0, 0.0), 1.0, 0.1);
        assert!(
            m.active.is_empty(),
            "inaudible cue must not open an episode"
        );
        assert!(
            m.mem.cues.is_empty(),
            "inaudible cue must not be remembered"
        );
        m.death(2, 0, 1.0);
        m.death(3, 0, 2.0);
        assert_eq!(m.goal(&me, None, 3.0, &FlatGeo), None);
    }

    /// Ordinary frags (killer > 0, killer != victim) are never trap evidence;
    /// world kills (killer == 0) are.
    #[test]
    fn player_frags_are_ignored() {
        let mut m = Mechanics::default();
        let alarm = Vec3::new(1000.0, 0.0, 0.0);
        let me = bot(1, Vec3::new(1500.0, 0.0, 0.0));
        for t in [0.0f32, 60.0] {
            m.observe(&me, None, &[], t + 0.05, &FlatGeo);
            m.cue(7, alarm, 1.0, t + 0.1);
            m.death(2, 3, t + 1.0); // ordinary frag: ignored
            m.death(3, 0, t + 2.0); // world kill: counts
            m.death(4, 0, t + 3.0); // world kill: counts
        }
        m.observe(&me, None, &[], 120.0, &FlatGeo); // finalize both episodes
        let k = m.mem.cues.iter().find(|c| c.key == 7).unwrap().kills;
        // Two world kills per episode (decayed); frags would add ~4 more.
        assert!(
            k > 3.5 && k < 4.5,
            "only world kills count, frags ignored (kills: {k})"
        );
    }

    /// One victim after a cue is a coincidence: no danger, no goal.
    #[test]
    fn lone_death_after_cue_proves_nothing() {
        let mut m = Mechanics::default();
        let alarm = Vec3::new(1000.0, 0.0, 0.0);
        let me = bot(1, Vec3::new(1500.0, 0.0, 0.0));
        m.observe(&me, None, &[], 0.05, &FlatGeo);
        m.cue(9, alarm, 1.0, 0.1);
        m.death(2, 0, 1.0);
        m.observe(&me, None, &[], 60.0, &FlatGeo); // finalize
        assert!(m.mem.cues.iter().find(|c| c.key == 9).unwrap().kills < MIN_VICTIMS as f32);
        assert_eq!(m.goal(&me, None, 61.0, &FlatGeo), None);
    }

    /// Two separate episodes train the shelter; a third live episode triggers
    /// the goal. Deaths lagging 30s (long repeating alarm) still count.
    #[test]
    fn shelter_needs_separate_episodes() {
        let mut m = Mechanics::default();
        let alarm = Vec3::new(1000.0, 0.0, 0.0);
        let hide = Vec3::new(1900.0, 0.0, 0.0); // still audible from the alarm
        let me = bot(1, hide);
        let mut t = 0.0;
        for _ in 0..2 {
            m.observe(&me, None, &[], t + 0.05, &FlatGeo);
            m.cue(0xA11, alarm, 1.0, t + 0.1);
            m.death(2, 0, t + 1.0);
            m.death(3, 0, t + 2.0);
            t += 60.0;
        }
        assert_eq!(m.goal(&me, None, t, &FlatGeo), None, "no live episode yet");
        // Third episode: now the learned shelter applies.
        m.observe(&me, None, &[], t + 0.05, &FlatGeo);
        m.cue(0xA11, alarm, 1.0, t + 0.1);
        m.observe(&me, None, &[], t + 1.0, &FlatGeo);
        let g = m
            .goal(&me, None, t + 2.0, &FlatGeo)
            .expect("two trained episodes must prove the shelter");
        assert_eq!(g.1, "shelter");
        assert!(g.0.distance(hide) < 1.0, "shelter is where we survived");
        assert!(m.valid());
    }

    /// Deaths lagging 30s after the cue (long repeating alarm) still count,
    /// and the shelter snapshot is taken when the deaths happen.
    #[test]
    fn long_alarm_tail_counts() {
        let mut m = Mechanics::default();
        let alarm = Vec3::new(1000.0, 0.0, 0.0);
        let hide = Vec3::new(1500.0, 0.0, 0.0);
        let me = bot(1, hide);
        for t in [0.0f32, 60.0] {
            m.observe(&me, None, &[], t + 0.05, &FlatGeo);
            m.cue(0xBEE, alarm, 1.0, t + 0.1);
            m.observe(&me, None, &[], t + 29.9, &FlatGeo); // still holding position
            m.death(2, 0, t + 30.0); // well past PRESS_WINDOW, inside the tail
            m.death(3, 0, t + 31.0);
        }
        // Expire, then start a third episode and check the shelter applies.
        m.observe(&me, None, &[], 130.0, &FlatGeo);
        m.observe(&me, None, &[], 160.05, &FlatGeo);
        m.cue(0xBEE, alarm, 1.0, 160.1);
        m.observe(&me, None, &[], 161.0, &FlatGeo);
        let g = m
            .goal(&me, None, 162.0, &FlatGeo)
            .expect("lagged alarm deaths must corroborate");
        assert_eq!(g.1, "shelter");
        assert!(g.0.distance(hide) < 1.0);
    }

    /// Our position is snapshotted when the deaths occur, not at episode end:
    /// moving away afterwards must not move the shelter.
    #[test]
    fn shelter_snapshot_taken_at_cluster_time() {
        let mut m = Mechanics::default();
        let alarm = Vec3::new(1000.0, 0.0, 0.0);
        let hold = Vec3::new(1500.0, 0.0, 0.0);
        let me = bot(1, hold);
        let mut t = 0.0;
        for _ in 0..2 {
            m.observe(&me, None, &[], t + 0.05, &FlatGeo);
            m.cue(0xC0D, alarm, 1.0, t + 0.1);
            m.death(2, 0, t + 1.0); // cluster: snapshot at `hold`
            m.death(3, 0, t + 2.0);
            // Run away right after the deaths; expiry must not re-sample.
            let mut fled = me;
            fled.pos = Vec3::new(5000.0, 0.0, 0.0);
            m.observe(&fled, None, &[], t + 5.0, &FlatGeo);
            t += 60.0;
        }
        m.observe(&me, None, &[], t + 0.05, &FlatGeo);
        m.cue(0xC0D, alarm, 1.0, t + 0.1);
        let g = m
            .goal(&me, None, t + 1.0, &FlatGeo)
            .expect("shelter trained");
        assert!(
            g.0.distance(hold) < 1.0,
            "shelter must be the position at cluster time, not later positions"
        );
    }

    /// One press whose cue precedes mass deaths: the button is penalized
    /// (never pressed again), but the key still learns danger and shelters —
    /// it is a real alarm, not machine noise. A second, independent
    /// untriggered episode completes the training; a third triggers the goal.
    #[test]
    fn dangerous_trigger_penalized_but_alarm_learned() {
        let mut m = Mechanics::default();
        let alarm = Vec3::new(1000.0, 0.0, 0.0);
        let bp = Vec3::new(40.0, 0.0, 0.0);
        let me = bot(1, bp);
        let hearer = bot(2, Vec3::new(1500.0, 0.0, 0.0));
        // Episode 1: our press, then the siren, then mass deaths.
        m.observe(&me, None, &[btn_item(10, bp)], 0.05, &FlatGeo);
        m.observe(&hearer, None, &[], 0.06, &FlatGeo);
        m.use_button(&me, 2.0, &FlatGeo); // past the initial press cooldown
        m.observe(&hearer, None, &[], 2.3, &FlatGeo);
        m.cue(0x7E1, alarm, 1.0, 2.4); // siren right after the press
        m.observe(&hearer, None, &[], 2.5, &FlatGeo);
        m.death(3, 0, 3.0);
        m.death(4, 0, 4.0);
        // Episode 2 (independent, someone else triggers it): trains shelter.
        m.observe(&me, None, &[], 60.05, &FlatGeo); // finalize episode 1
        m.observe(&hearer, None, &[], 60.06, &FlatGeo);
        m.cue(0x7E1, alarm, 1.0, 60.1);
        m.observe(&hearer, None, &[], 60.6, &FlatGeo);
        m.death(3, 0, 61.0);
        m.death(4, 0, 62.0);
        m.observe(&me, None, &[], 120.05, &FlatGeo); // finalize episode 2
        let b = m.mem.buttons.iter().find(|b| b.id == 10).unwrap();
        assert!(
            b.penalty > 1.5,
            "mass deaths after this trigger must penalize it (penalty: {})",
            b.penalty
        );
        let k = m.mem.cues.iter().find(|c| c.key == 0x7E1).unwrap().kills;
        assert!(k > 3.5, "triggered alarm still learns kills (kills: {k})");
        // Episode 3 (live): alarm is real, shelter applies.
        m.observe(&hearer, None, &[], 120.15, &FlatGeo);
        m.cue(0x7E1, alarm, 1.0, 120.2);
        m.observe(&hearer, None, &[], 121.0, &FlatGeo);
        let g = m
            .goal(&hearer, None, 122.0, &FlatGeo)
            .expect("triggered alarm is still a real alarm");
        assert_eq!(g.1, "shelter");
        // The presser stands on the button: penalized, so never pressed again.
        m.observe(&me, None, &[], 122.1, &FlatGeo);
        assert_eq!(
            m.use_button(&me, 122.2, &FlatGeo),
            None,
            "dangerous trigger must not be re-pressed"
        );
    }

    /// Machine noise (cue after press, nobody dies) leaves no evidence.
    #[test]
    fn trigger_noise_earns_nothing() {
        let mut m = Mechanics::default();
        let bp = Vec3::new(40.0, 0.0, 0.0);
        let me = bot(1, bp);
        m.observe(&me, None, &[btn_item(10, bp)], 0.05, &FlatGeo);
        m.use_button(&me, 2.0, &FlatGeo); // past the initial press cooldown
        m.observe(&me, None, &[], 2.3, &FlatGeo);
        m.cue(0x7E1, bp, 1.0, 2.4);
        m.observe(&me, None, &[], 60.0, &FlatGeo); // episode expires: nobody died
        let c = m.mem.cues.iter().find(|c| c.key == 0x7E1).unwrap();
        assert_eq!(c.kills, 0.0, "noise must not learn kills");
        assert_eq!(
            m.mem.buttons.iter().find(|b| b.id == 10).unwrap().penalty,
            0.0
        );
        assert!(m.mem.shelters.is_empty(), "noise must not create shelters");
    }

    /// Door-motion credit needs LOS (fraction or hit-on-door); buttons and
    /// doors are only registered when actually visible.
    #[test]
    fn button_learning_and_visibility() {
        let mut m = Mechanics::default();
        let bp = Vec3::new(50.0, 0.0, 0.0); // within HL use reach (64)
        let me = bot(1, bp);
        m.observe(
            &me,
            None,
            &[btn_item(10, bp), door_item(6, Vec3::new(400.0, 0.0, 0.0))],
            0.0,
            &FlatGeo,
        );
        assert_eq!(
            m.use_button(&me, 2.0, &FlatGeo),
            Some(bp),
            "unproven nearby visible button is tried"
        );
        // Cooldown: no repeat presses every frame.
        assert_eq!(m.use_button(&me, 2.5, &FlatGeo), None);
        // Door moves with LOS to the button: credit it.
        m.observe(
            &me,
            None,
            &[door_item(6, Vec3::new(400.0, 0.0, 60.0))],
            3.0,
            &FlatGeo,
        );
        let b = m.mem.buttons.iter().find(|b| b.id == 10).unwrap();
        assert_eq!(
            b.moved, 1.0,
            "LOS door motion after our press must credit the button"
        );
        assert_eq!(
            m.use_button(&me, 4.1, &FlatGeo),
            Some(bp),
            "proven button is reused"
        );
        // Registration through a wall must fail for both buttons and doors.
        let mut m2 = Mechanics::default();
        m2.observe(
            &me,
            None,
            &[
                btn_item(10, Vec3::new(400.0, 0.0, 0.0)),
                door_item(6, Vec3::new(400.0, 0.0, 0.0)),
            ],
            0.0,
            &WallGeo,
        );
        assert!(
            m2.mem.buttons.is_empty(),
            "occluded button must not register"
        );
        assert!(m2.doors.is_empty(), "occluded door must not be watched");
        assert_eq!(
            m2.use_button(&me, 2.0, &WallGeo),
            None,
            "no registered button, nothing to press"
        );
        assert!(m2.valid());
    }

    #[test]
    fn death_position_counts_only_when_fresh() {
        let mut m = Mechanics::default();
        let alarm = Vec3::new(1000.0, 0.0, 0.0);
        let me = bot(1, Vec3::new(1500.0, 0.0, 0.0));
        m.observe(&me, None, &[], 0.0, &FlatGeo);
        m.cue(9, alarm, 1.0, 0.1);
        // Victim seen long ago (stale position) still counts via the feed but
        // contributes no death position: the shelter margin check stays honest.
        m.seen.insert(2, (alarm, -100.0));
        m.death(2, 0, 1.0);
        m.death(3, 0, 2.0);
        m.observe(&me, None, &[], 60.0, &FlatGeo);
        assert_eq!(
            m.mem.cues.iter().find(|c| c.key == 9).unwrap().kills,
            2.0,
            "feed counts without positions"
        );
    }

    /// Restart (serde roundtrip; Tactics owns file IO): danger, shelter and
    /// button knowledge survive, including a u64::MAX sound key via TOML.
    #[test]
    fn restart_roundtrip_preserves_evidence() {
        let mut m = Mechanics::default();
        let alarm = Vec3::new(1000.0, 0.0, 0.0);
        let hide = Vec3::new(1900.0, 0.0, 0.0);
        let me = bot(1, hide);
        let mut t = 0.0;
        for _ in 0..2 {
            m.observe(
                &me,
                None,
                &[btn_item(10, Vec3::new(40.0, 0.0, 0.0))],
                t + 0.05,
                &FlatGeo,
            );
            m.cue(u64::MAX, alarm, 1.0, t + 0.1);
            m.death(2, 0, t + 1.0);
            m.death(3, 0, t + 2.0);
            t += 60.0;
        }
        m.observe(&me, None, &[], t + 1.0, &FlatGeo); // finalize both episodes
        let text = toml::to_string(&m).unwrap();
        let mut m2: Mechanics = toml::from_str(&text).unwrap();
        assert!(m2.valid());
        let kills = m2
            .mem
            .cues
            .iter()
            .find(|c| c.key == u64::MAX)
            .map(|c| c.kills)
            .unwrap();
        assert!(
            kills > 3.0,
            "u64::MAX key survives with its kill evidence (decayed sum: {kills})"
        );
        assert_eq!(m2.mem.shelters.len(), 1);
        // A new audible episode of the same key (episodes are per-life).
        m2.observe(
            &me,
            None,
            &[btn_item(10, Vec3::new(40.0, 0.0, 0.0))],
            t + 60.05,
            &FlatGeo,
        );
        m2.cue(u64::MAX, alarm, 1.0, t + 60.1);
        m2.observe(&me, None, &[], t + 61.0, &FlatGeo);
        let g = m2
            .goal(&me, None, t + 62.0, &FlatGeo)
            .expect("danger + shelter survive restart");
        assert_eq!(g.1, "shelter");
        let presser = bot(1, Vec3::new(40.0, 0.0, 0.0));
        assert_eq!(
            m2.use_button(&presser, t + 62.1, &FlatGeo),
            Some(Vec3::new(40.0, 0.0, 0.0)),
            "unpenalized button survives restart"
        );
    }

    #[test]
    fn reset_life_clears_transient_only() {
        let mut m = Mechanics::default();
        let alarm = Vec3::new(1000.0, 0.0, 0.0);
        let me = bot(1, Vec3::new(1500.0, 0.0, 0.0)); // audible, and our shelter
        let mut t = 0.0;
        for _ in 0..3 {
            m.observe(&me, None, &[], t + 0.05, &FlatGeo);
            m.cue(3, alarm, 1.0, t + 0.1);
            m.death(2, 0, t + 1.0);
            m.death(3, 0, t + 2.0);
            t += 60.0;
        }
        m.reset_life();
        assert_eq!(
            m.goal(&me, None, t, &FlatGeo),
            None,
            "active episodes are per-life"
        );
        // Persisted evidence survives: a new episode of the same key is scary
        // again, and the proven shelter is offered.
        m.observe(&me, None, &[], t + 0.05, &FlatGeo);
        m.cue(3, alarm, 1.0, t + 0.1);
        m.observe(&me, None, &[], t + 1.0, &FlatGeo);
        let g = m
            .goal(&me, None, t + 2.0, &FlatGeo)
            .expect("learned danger persists across lives");
        assert_eq!(g.1, "shelter");
    }
}
