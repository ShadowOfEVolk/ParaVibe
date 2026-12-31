//! Tactics: the brain's learned-behavior facade. Owns the per-map danger
//! knowledge (`Mechanics`) and the per-opponent habits (`Rivals`), plus the
//! bot's own non-stealth combat tactics derived from them: pursue after
//! confirmed hits (cutting off the learned retreat direction), flank
//! campers, adapt spacing to enemy habits and weapon, take real geometry
//! cover to reload, and feign retreat into a held ambush.
//!
//! Persistence is one versioned, bounded TOML file with an atomic temp-file
//! rename (same discipline as Experience). All transient state (pursuit
//! anchor, active hold, cooldowns) is skipped on serialization: only
//! learned evidence crosses lives. Enemy health is never read; only visible
//! state and our own numbers drive decisions — nothing is map-specific.

use std::fs;
use std::io;
use std::path::Path;

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::mechanics::Mechanics;
use crate::rivals::Rivals;
use crate::world::{Geometry, Item, Player};

/// Serialization format version marker; mismatched or missing files are
/// rejected on load.
const VERSION: u32 = 1;
/// Refuse to read absurdly large tactics files (bounded persistence).
const MAX_FILE: u64 = 1 << 20;

/// Our confirmed hit keeps us pressing the attack for this long.
const PURSUE_S: f32 = 4.0;
/// How far ahead of a retreating rival we aim when cutting them off.
const PURSUE_LEAD: f32 = 600.0;
/// A rival is treated as defending its camping spot while this close to it.
const AT_CAMP: f32 = 300.0;
/// Lateral offset used to move around a camping spot instead of frontally.
const FLANK_DIST: f32 = 256.0;
/// Spacing: retreat step when inside this fraction of the rival's preferred
/// engagement range.
const TOO_CLOSE: f32 = 0.6;
/// High fraction of airborne sightings: the rival is jumpy, give it more room.
const JUMPY: f32 = 0.5;
/// A differently-armed rival gets even more room (its gun beats ours close).
const WEAPON_ROOM: f32 = 1.2;
/// We seek cover when our own health is below this...
const COVER_HEALTH: f32 = 50.0;
/// ...or the active weapon is dry-ish with rounds left in reserve.
const LOW_CLIP: i32 = 5;
/// Radius searched for real geometry cover around our position.
const COVER_RADIUS: f32 = 512.0;
/// Fixed sample count around us when hunting cover (deterministic).
const COVER_SAMPLES: usize = 8;
/// A cover point is real only if the enemy ray is mostly blocked from it.
const COVER_BLOCKED: f32 = 0.5;
/// Feign-retreat trigger below this health, bounded hold, then cooldown.
const FEIGN_HEALTH: f32 = 35.0;
const AMBUSH_HOLD_S: f32 = 8.0;
const FEIGN_COOLDOWN_S: f32 = 20.0;
/// Keep a reload cover point briefly even after the enemy leaves sight, so
/// the reload actually finishes behind the wall.
const RELOAD_HOLD_S: f32 = 4.0;
/// Movement paths must be open hull space along their whole length.
const MIN_CLEAR: f32 = 0.9;
/// Eye height above feet (Z up), for sight-line checks.
const EYE_UP: Vec3 = Vec3::new(0.0, 0.0, 28.0);

fn finite(v: Vec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

/// Learned map + opponent tactics owned by one bot's brain. Persisted
/// evidence lives in `mechanics`/`rivals`; everything else is transient.
#[derive(Serialize, Deserialize)]
pub(crate) struct Tactics {
    mechanics: Mechanics,
    rivals: Rivals,
    /// Format marker; foreign, future or missing versions are rejected.
    version: u32,
    /// Transient: time of our last confirmed hit. Zero = no pursuit (so a
    /// hit recorded at map time 0 never implies pursuit).
    #[serde(skip)]
    last_hit: f32,
    /// Transient: slot of the rival we anchored pursuit to, latched from the
    /// last observed slot at hit time. 0 = unanchored.
    #[serde(skip)]
    pursue_slot: i32,
    /// Transient: the last enemy slot we observed (hit-time anchor source).
    #[serde(skip)]
    last_observed_slot: i32,
    /// Transient: active hold as (point, expiry, tag). Survives the enemy
    /// briefly leaving sight until its timer runs out.
    #[serde(skip)]
    hold: Option<(Vec3, f32, &'static str)>,
    /// Transient: feign retreats are rate-limited (infinite right after a
    /// life reset, armed on the first observe tick).
    #[serde(skip)]
    feign_ready: f32,
}

impl Default for Tactics {
    fn default() -> Self {
        Tactics {
            mechanics: Mechanics::default(),
            rivals: Rivals::default(),
            version: VERSION,
            last_hit: 0.0,
            pursue_slot: 0,
            last_observed_slot: 0,
            hold: None,
            feign_ready: 0.0,
        }
    }
}

impl Tactics {
    // ---- persistence ----------------------------------------------------

    /// Versioned, bounded, atomic save: sibling temp file, fsync, rename.
    pub(crate) fn save(&self, path: &Path) -> io::Result<()> {
        if !self.valid() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "refusing to save invalid tactics",
            ));
        }
        let text = toml::to_string(self)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
        let tmp = path.with_extension("tac.tmp");
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        {
            use std::io::Write;
            let mut f = fs::File::create(&tmp)?;
            f.write_all(text.as_bytes())?;
            f.sync_all()?;
        }
        fs::rename(&tmp, path)
    }

    /// Load from TOML. Missing file is the caller's fresh start; corrupt,
    /// foreign-versioned, missing-version, oversized or invalid data is
    /// `InvalidData`.
    pub(crate) fn load(path: &Path) -> io::Result<Self> {
        if fs::metadata(path)?.len() > MAX_FILE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "tactics file too large",
            ));
        }
        let text = fs::read_to_string(path)?;
        let t: Tactics = toml::from_str(&text)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
        if t.version != VERSION || !t.valid() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid tactics data",
            ));
        }
        Ok(t)
    }

    /// Structural sanity of everything we would persist or act on.
    pub(crate) fn valid(&self) -> bool {
        self.version == VERSION && self.mechanics.valid() && self.rivals.valid()
    }

    // ---- learning (forwarded to owners) ---------------------------------

    /// A death happened; attribute it to recently heard cues / death clusters.
    pub(crate) fn death(&mut self, victim: i32, killer: i32, now: f32) {
        self.mechanics.death(victim, killer, now);
    }

    /// An audible signal was heard at `pos` with `volume`.
    pub(crate) fn cue(&mut self, key: u64, pos: Vec3, volume: f32, now: f32) {
        self.mechanics.cue(key, pos, volume, now);
    }

    /// A rival left, died or its slot was reused: drop its per-opponent
    /// transient state and any pursuit anchored to it; learned aggregates
    /// survive so reused duels still train against old habits.
    pub(crate) fn forget(&mut self, slot: i32) {
        self.rivals.forget(slot);
        self.mechanics.forget(slot);
        if self.pursue_slot == slot {
            self.pursue_slot = 0;
            self.last_hit = 0.0;
        }
    }

    /// New life: clear per-life state, keep learned aggregates. The feign
    /// cooldown starts disarmed and is armed by the first observe tick.
    pub(crate) fn reset_life(&mut self) {
        self.mechanics.reset_life();
        self.rivals.reset_life();
        self.last_hit = 0.0;
        self.pursue_slot = 0;
        self.hold = None;
        self.feign_ready = f32::INFINITY;
    }

    /// One observation tick: sample safe spots / watch buttons in Mechanics,
    /// learn visible enemy habits in Rivals, expire stale holds.
    pub(crate) fn observe(
        &mut self,
        me: &Player,
        enemy: Option<&Player>,
        items: &[Item],
        now: f32,
        geo: &impl Geometry,
    ) {
        self.mechanics.observe(me, enemy, items, now, geo);
        self.rivals.observe(me, enemy, now);
        // Fake bots duel for real: bots must train against each other, and
        // spectating players watch those duels, so no filtering here.
        if let Some(e) = enemy {
            self.last_observed_slot = e.slot;
        }
        if self.feign_ready == f32::INFINITY {
            self.feign_ready = now + FEIGN_COOLDOWN_S;
        }
        self.expire_hold(now);
    }

    /// Our shot on the observed rival just connected: anchor pursuit to the
    /// last observed slot immediately and let Rivals watch for a retreat.
    /// Time 0 never arms pursuit.
    pub(crate) fn hit(&mut self, now: f32) {
        self.rivals.hit(now);
        if now > 0.0 {
            self.last_hit = now;
            self.pursue_slot = self.last_observed_slot;
        }
    }

    // ---- acting ----------------------------------------------------------

    /// Where to press a button next (forwarded to Mechanics).
    pub(crate) fn use_button(
        &mut self,
        me: &Player,
        now: f32,
        geo: &impl Geometry,
    ) -> Option<Vec3> {
        self.mechanics.use_button(me, now, geo)
    }

    /// Highest-priority tactical goal this tick: `pos` to move toward and a
    /// stable `tag` naming the tactic.
    pub(crate) fn goal(
        &mut self,
        me: &Player,
        enemy: Option<&Player>,
        now: f32,
        geo: &impl Geometry,
    ) -> Option<(Vec3, &'static str)> {
        // Learned signal danger outranks everything: do not die to a trap
        // while executing a combat tactic.
        if let Some(g) = self.mechanics.goal(me, enemy, now, geo) {
            return Some(g);
        }
        self.expire_hold(now);
        // A bounded hold (ambush / reload cover) survives the enemy leaving
        // sight until its timer runs out.
        if let Some((p, _, tag)) = self.hold {
            return Some((p, tag));
        }
        let enemy = enemy?;
        if !enemy.alive || enemy.spectator || enemy.proxy || !me.alive {
            return None;
        }
        let r = self.rivals.read(enemy);
        let dist = me.pos.distance(enemy.pos);

        // Feigned retreat: hurt, cooldown ready -> fall back to a cover
        // point and hold it as an ambush for a bounded time.
        if me.health < FEIGN_HEALTH && now >= self.feign_ready {
            if let Some(p) = self.cover_point(me, enemy, geo) {
                self.hold = Some((p, now + AMBUSH_HOLD_S, "ambush"));
                return Some((p, "feign_retreat"));
            }
            self.feign_ready = now + FEIGN_COOLDOWN_S;
        }
        // After a confirmed hit on this rival, press the attack; if the
        // rival has a learned retreat direction, cut it off ahead of them.
        if self.last_hit > 0.0 && now - self.last_hit <= PURSUE_S && self.pursue_slot == enemy.slot
        {
            let ahead = r
                .retreat
                .filter(|&d| finite(d) && d.length() > 0.5)
                .map(|d| enemy.pos + d * PURSUE_LEAD)
                .filter(|&p| finite(p) && geo.hull(me.pos, p, me.ducked).fraction >= MIN_CLEAR);
            if let Some(p) = ahead {
                return Some((p, "pursue_retreat"));
            }
            return Some((enemy.pos, "pursue_hit"));
        }
        // Flank a camping rival: move around its spot along our approach
        // axis, trying both sides for one with open hull space.
        if let Some(camp) = r
            .camper
            .filter(|&p| finite(p) && enemy.pos.distance(p) <= AT_CAMP)
        {
            let axis = camp - me.pos;
            if axis.length_squared() > 1.0 {
                let side = Vec3::new(-axis.y, axis.x, 0.0).normalize_or_zero();
                for s in [side, -side] {
                    let p = camp + s * FLANK_DIST;
                    if finite(p) && geo.hull(me.pos, p, me.ducked).fraction >= MIN_CLEAR {
                        return Some((p, "flank_camper"));
                    }
                }
            }
        }
        // Take real geometry cover to reload: when hurt, or the active
        // weapon is low with reserves left — even at full health.
        let reserve = me.ammo.get(me.active as usize).copied().unwrap_or(0);
        // GoldSrc reports -1 for weapons without a magazine, including Gauss.
        if me.health < COVER_HEALTH || ((0..=LOW_CLIP).contains(&me.clip) && reserve > 0) {
            if let Some(p) = self.cover_point(me, enemy, geo) {
                self.hold = Some((p, now + RELOAD_HOLD_S, "cover_reload"));
                return Some((p, "cover_reload"));
            }
        }
        // Respect the rival's preferred engagement distance; jumpy rivals
        // and differently-armed rivals get extra room.
        let room = if r.jumps >= JUMPY { 1.3 } else { 1.0 }
            * if r.weapon != 0 && r.weapon != me.active {
                WEAPON_ROOM
            } else {
                1.0
            };
        let range = r.range * room;
        if range > 0.0 && dist < range * TOO_CLOSE {
            let axis = (me.pos - enemy.pos).normalize_or_zero();
            let p = me.pos + axis * (range - dist);
            if finite(p) && geo.hull(me.pos, p, me.ducked).fraction >= MIN_CLEAR {
                return Some((p, "keep_range"));
            }
        }
        None
    }

    /// Drop an expired hold; an expiring ambush starts the feign cooldown.
    fn expire_hold(&mut self, now: f32) {
        if let Some((_, until, tag)) = self.hold {
            if now >= until {
                self.hold = None;
                if tag == "ambush" {
                    self.feign_ready = now + FEIGN_COOLDOWN_S;
                }
            }
        }
    }

    /// Deterministic cover search: `COVER_SAMPLES` fixed directions around
    /// us; a point counts only if it is open hull space from our feet, safe
    /// ground, and the enemy sight-line from it is mostly blocked by real
    /// geometry. Best = farthest from the enemy.
    fn cover_point(&self, me: &Player, enemy: &Player, geo: &impl Geometry) -> Option<Vec3> {
        let mut best: Option<(f32, Vec3)> = None;
        for i in 0..COVER_SAMPLES {
            let a = (i as f32) * std::f32::consts::TAU / COVER_SAMPLES as f32;
            let p = me.pos + Vec3::new(a.cos(), a.sin(), 0.0) * COVER_RADIUS;
            if !finite(p) || geo.hazardous(p) {
                continue;
            }
            if geo.hull(me.pos, p, me.ducked).fraction < MIN_CLEAR {
                continue;
            }
            // The whole point: the enemy must not see us from there.
            let blocked = geo.trace(p + EYE_UP, enemy.eye).fraction <= COVER_BLOCKED;
            let score = enemy.pos.distance(p);
            if blocked && best.map_or(true, |(b, _)| score > b) {
                best = Some((score, p));
            }
        }
        best.map(|(_, p)| p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::Trace;

    /// A wall crossing the plane x=0 (any y), blocking rays that cross it.
    struct WallGeo;
    impl Geometry for WallGeo {
        fn trace(&self, from: Vec3, to: Vec3) -> Trace {
            let crosses = (from.x < 0.0) != (to.x < 0.0);
            Trace {
                fraction: if crosses { 0.3 } else { 1.0 },
                ..Default::default()
            }
        }
        fn hull(&self, from: Vec3, to: Vec3, _duck: bool) -> Trace {
            self.trace(from, to)
        }
        fn hazardous(&self, _p: Vec3) -> bool {
            false
        }
    }

    fn bot(p: Vec3, slot: i32, alive: bool, health: f32) -> Player {
        Player {
            pos: p,
            eye: p + Vec3::new(0.0, 0.0, 28.0),
            alive,
            health,
            slot,
            identity: 9000 + slot as u64,
            grounded: true,
            ..Default::default()
        }
    }

    /// Two full alarm episodes (world kills, killer=0) plus a third cue
    /// make the signal dangerous with a proven shelter; the facade surfaces
    /// the mechanics shelter goal first.
    fn learn_shelter(t: &mut Tactics, me: &Player, key: u64, t0: f32) {
        let danger = Vec3::new(400.0, 0.0, 0.0);
        // Victims near the signal but outside SAFE_MARGIN of any caller's
        // observer spot, so that spot survives as the shelter candidate.
        let victims = [Vec3::new(-560.0, 0.0, 0.0), Vec3::new(-600.0, 0.0, 0.0)];
        for ep in 0..2 {
            let base = t0 + ep as f32 * 50.0;
            // The bot itself must hear the cue: observe within 1 s before it.
            t.observe(me, None, &[], base, &WallGeo);
            t.cue(key, danger, 1.0, base + 0.1);
            // Two distinct world kills right by the signal; the observer is
            // refreshed just before each death so the cluster is fresh.
            for (v, victim_pos) in victims.iter().enumerate() {
                t.observe(
                    me,
                    Some(&bot(*victim_pos, 7 + v as i32, true, 100.0)),
                    &[],
                    base + 0.5 + v as f32 * 0.5,
                    &WallGeo,
                );
                t.death(7 + v as i32, 0, base + 1.0 + v as f32 * 0.5);
            }
        }
        t.observe(me, None, &[], t0 + 99.9, &WallGeo);
        t.cue(key, danger, 1.0, t0 + 100.0);
    }

    /// Persistence: learned evidence survives a save/load roundtrip, the
    /// loaded copy passes `valid`, and corrupt files are rejected.
    #[test]
    fn save_load_roundtrip_and_reject() {
        let dir = std::env::temp_dir().join("paravibe_tactics_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("round.tac");
        let mut t = Tactics::default();
        let me = bot(Vec3::new(1200.0, 0.0, 0.0), 3, true, 100.0);
        learn_shelter(&mut t, &me, 0xBEEF, 0.0);
        let g = t.goal(&me, None, 101.0, &WallGeo);
        assert_eq!(
            g.map(|(_, tag)| tag),
            Some("shelter"),
            "two corroborated episodes must scare"
        );

        // Learn a retreat direction: hit, then the enemy flees far away.
        t.observe(
            &bot(Vec3::new(0.0, 0.0, 0.0), 3, true, 100.0),
            Some(&bot(Vec3::new(1000.0, 0.0, 0.0), 5, true, 100.0)),
            &[],
            200.0,
            &WallGeo,
        );
        t.hit(201.0);
        t.observe(
            &bot(Vec3::new(0.0, 0.0, 0.0), 3, true, 100.0),
            Some(&bot(Vec3::new(1400.0, 0.0, 0.0), 5, true, 100.0)),
            &[],
            202.0,
            &WallGeo,
        );
        let foe = bot(Vec3::new(0.0, 0.0, 0.0), 5, true, 100.0);
        assert_eq!(t.rivals.read(&foe).retreat, Some(Vec3::new(1.0, 0.0, 0.0)));
        t.save(&path).unwrap();
        let mut t2 = Tactics::load(&path).unwrap();
        assert!(t2.valid());
        assert_eq!(
            t2.rivals.read(&foe).retreat,
            Some(Vec3::new(1.0, 0.0, 0.0)),
            "learned retreat direction must persist"
        );
        // Danger persists: a fresh audible cue of the same key scares again
        // (the corroborating kills crossed the save). The observer must be
        // refreshed first: transient state (who/where we are) never crosses
        // the save, so the cue is inaudible without a fresh observe.
        t2.observe(&me, None, &[], 249.5, &WallGeo);
        t2.cue(0xBEEF, Vec3::new(400.0, 0.0, 0.0), 1.0, 250.0);
        let g2 = t2.goal(&me, None, 251.0, &WallGeo);
        assert_eq!(
            g2.map(|(_, tag)| tag),
            Some("shelter"),
            "persisted kills must re-arm the alarm"
        );

        // Corrupt (bad version), versionless and oversized files rejected.
        let bad = dir.join("bad.tac");
        std::fs::write(&bad, "version = 99\n").unwrap();
        assert_eq!(
            Tactics::load(&bad).err().unwrap().kind(),
            io::ErrorKind::InvalidData
        );
        let nover = dir.join("nover.tac");
        std::fs::write(&nover, "[mechanics]\n").unwrap();
        assert_eq!(
            Tactics::load(&nover).err().unwrap().kind(),
            io::ErrorKind::InvalidData
        );
        let big = dir.join("big.tac");
        std::fs::write(&big, vec![b'x'; (MAX_FILE as usize) + 1]).unwrap();
        assert_eq!(
            Tactics::load(&big).err().unwrap().kind(),
            io::ErrorKind::InvalidData
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Hit at map time 0 never implies pursuit; pursuit anchors to the last
    /// observed slot at hit time (never chases a different opponent), cuts
    /// off the learned retreat direction, expires, and is dropped when the
    /// slot is forgotten.
    #[test]
    fn pursue_after_hit_anchors_and_expires() {
        let mut t = Tactics::default();
        let me = bot(Vec3::new(0.0, 0.0, 0.0), 1, true, 100.0);
        let foe = bot(Vec3::new(600.0, 0.0, 0.0), 2, true, 100.0);
        let other = bot(Vec3::new(600.0, 0.0, 0.0), 3, true, 100.0);
        t.observe(&me, Some(&foe), &[], 0.0, &WallGeo);
        t.hit(0.0);
        assert_eq!(
            t.goal(&me, Some(&foe), 0.1, &WallGeo),
            None,
            "hit at time 0 must not pursue"
        );
        t.observe(&me, Some(&foe), &[], 1.9, &WallGeo);
        t.hit(2.0);
        let g = t.goal(&me, Some(&foe), 2.5, &WallGeo).unwrap();
        assert_eq!(g.1, "pursue_hit");
        // A different rival in view during the pursuit is not chased.
        assert_eq!(
            t.goal(&me, Some(&other), 3.0, &WallGeo),
            None,
            "pursuit must stay on the anchored slot"
        );
        // Rivals learns the retreat direction (enemy flees far, along +x).
        t.observe(
            &me,
            Some(&bot(Vec3::new(1150.0, 0.0, 0.0), 2, true, 100.0)),
            &[],
            3.5,
            &WallGeo,
        );
        let g = t
            .goal(
                &me,
                Some(&bot(Vec3::new(1250.0, 0.0, 0.0), 2, true, 100.0)),
                3.9,
                &WallGeo,
            )
            .unwrap();
        assert_eq!(g.1, "pursue_retreat");
        assert_eq!(
            g.0,
            Vec3::new(1850.0, 0.0, 0.0),
            "cut-off point leads along the learned direction"
        );
        // Past PURSUE_S: no combat goal.
        assert_eq!(
            t.goal(&me, Some(&foe), 20.0, &WallGeo),
            None,
            "pursuit must expire"
        );
        // forget(slot) drops the anchor entirely.
        t.observe(&me, Some(&foe), &[], 21.0, &WallGeo);
        t.hit(22.0);
        t.forget(2);
        assert_eq!(
            t.goal(&me, Some(&foe), 22.5, &WallGeo),
            None,
            "forgotten slot must not be pursued"
        );
    }

    /// A camping rival is flanked sideways from its spot along our approach
    /// axis; a rival whose learned range we violate forces a spacing step
    /// back, widened against a differently-armed rival.
    #[test]
    fn flank_camper_and_keep_range() {
        let mut t = Tactics::default();
        let me = bot(Vec3::new(0.0, 0.0, 0.0), 1, true, 100.0);
        // Mature a camper: leave and re-enter the camp cell CAMP_VISITS
        // times (visits count distinct cell entries, not idle sightings).
        let camp = Vec3::new(800.0, 0.0, 0.0);
        let mut now = 1.0;
        for x in [1400.0, 1800.0, 2200.0] {
            let away = Vec3::new(x, 0.0, 0.0);
            t.observe(&me, Some(&bot(away, 2, true, 100.0)), &[], now, &WallGeo);
            now += 1.0;
            t.observe(&me, Some(&bot(camp, 2, true, 100.0)), &[], now, &WallGeo);
            now += 1.0;
        }
        let foe = bot(camp + Vec3::new(50.0, 0.0, 0.0), 2, true, 100.0);
        let g = t.goal(&me, Some(&foe), now, &WallGeo).unwrap();
        assert_eq!(g.1, "flank_camper");
        assert!(
            (g.0.distance(camp) - FLANK_DIST).abs() < 1.0,
            "flank point sits beside the camp"
        );

        // Spacing: meet a rival repeatedly at ~700 range, then stand closer.
        let mut t2 = Tactics::default();
        let me2 = bot(Vec3::new(-400.0, 0.0, 0.0), 1, true, 100.0);
        let near = bot(Vec3::new(-200.0, 0.0, 0.0), 2, true, 100.0);
        for i in 0..6i32 {
            let far = bot(Vec3::new(300.0, 0.0, 0.0), 2, true, 100.0);
            t2.observe(&me2, Some(&far), &[], i as f32 + 1.0, &WallGeo);
        }
        let base = t2.goal(&me2, Some(&near), 20.0, &WallGeo).unwrap();
        assert_eq!(base.1, "keep_range");
        assert!(
            base.0.x < near.pos.x,
            "spacing point must be away from the enemy"
        );
        // Same habit but the rival is now seen carrying a different weapon:
        // the keep-distance ring widens.
        let mut armed = near;
        armed.active = 7;
        t2.observe(&me2, Some(&armed), &[], 21.0, &WallGeo);
        let wide = t2.goal(&me2, Some(&near), 22.0, &WallGeo).unwrap();
        assert_eq!(wide.1, "keep_range");
        assert!(
            wide.0.x < base.0.x,
            "weapon mismatch must widen the spacing ring"
        );
    }

    /// Low health feigns retreat into a bounded ambush hold that survives
    /// the enemy leaving sight, expires, then respects its cooldown; low
    /// clip + reserves demands reload cover even at full health.
    #[test]
    fn cover_feign_ambush_hold_is_bounded() {
        let mut t = Tactics::default();
        // Me behind x=0 (negative side), enemy on the far side: samples on
        // my side are blocked from the enemy, samples across are not.
        let me = bot(Vec3::new(-300.0, 0.0, 0.0), 1, true, 20.0);
        let foe = bot(Vec3::new(600.0, 0.0, 0.0), 2, true, 100.0);
        t.observe(&me, Some(&foe), &[], 0.5, &WallGeo);
        let g = t.goal(&me, Some(&foe), 1.0, &WallGeo).unwrap();
        assert_eq!(g.1, "feign_retreat");
        assert!(g.0.x < 0.0, "cover must be on the blocked side of the wall");
        // The hold keeps the point as an ambush, even with the enemy gone.
        let g2 = t.goal(&me, None, 2.0, &WallGeo).unwrap();
        assert_eq!(g2.1, "ambush");
        assert_eq!(g2.0, g.0, "hold keeps the armed point");
        // Observe past the hold expiry drops it and starts the cooldown.
        t.observe(&me, None, &[], 20.0, &WallGeo);
        // Cooldown blocks the feign; low health still demands reload cover.
        let g3 = t.goal(&me, Some(&foe), 21.0, &WallGeo).unwrap();
        assert_eq!(g3.1, "cover_reload");
        // After the cooldown a hurt bot feigns again.
        let g4 = t.goal(&me, Some(&foe), 45.0, &WallGeo).unwrap();
        assert_eq!(g4.1, "feign_retreat");

        let mut gauss = bot(Vec3::new(-300.0, 0.0, 0.0), 1, true, 100.0);
        gauss.active = 9;
        gauss.clip = -1;
        gauss.ammo[9] = 80;
        let mut armed = Tactics::default();
        armed.observe(&gauss, Some(&foe), &[], 0.5, &WallGeo);
        assert_ne!(
            armed.goal(&gauss, Some(&foe), 1.0, &WallGeo).map(|g| g.1),
            Some("cover_reload")
        );

        // Reload cover even when healthy: dry clip, rounds in reserve.
        let mut t2 = Tactics::default();
        let mut dry = bot(Vec3::new(-300.0, 0.0, 0.0), 1, true, 100.0);
        dry.clip = 0;
        dry.ammo[3] = 30;
        dry.active = 3;
        let foe2 = bot(Vec3::new(600.0, 0.0, 0.0), 2, true, 100.0);
        t2.observe(&dry, Some(&foe2), &[], 0.5, &WallGeo);
        let g = t2.goal(&dry, Some(&foe2), 1.0, &WallGeo).unwrap();
        assert_eq!(g.1, "cover_reload");
        assert!(g.0.x < 0.0);
        // And the hold survives one enemy-less tick so the reload lands.
        assert_eq!(
            t2.goal(&dry, None, 1.5, &WallGeo).unwrap().1,
            "cover_reload"
        );
    }

    /// Forwarding: forget drops pursuit but learned aggregates survive;
    /// fake bots are learned like anyone else (bots train against bots,
    /// spectating players watch); dead/spectating/proxy enemies and a dead
    /// bot produce no goal; the mechanics shelter goal comes first.
    #[test]
    fn forwarding_and_guards() {
        let mut t = Tactics::default();
        let me = bot(Vec3::new(0.0, 0.0, 0.0), 1, true, 100.0);
        let dead = bot(Vec3::new(500.0, 0.0, 0.0), 2, false, 0.0);
        let spec = Player {
            spectator: true,
            ..bot(Vec3::new(500.0, 0.0, 0.0), 2, true, 100.0)
        };
        let prox = Player {
            proxy: true,
            ..bot(Vec3::new(500.0, 0.0, 0.0), 2, true, 100.0)
        };
        let gone = bot(Vec3::new(500.0, 0.0, 0.0), 2, true, 100.0);
        for e in [&dead, &spec, &prox] {
            t.observe(&me, Some(e), &[], 1.0, &WallGeo);
        }
        assert_eq!(
            t.rivals.read(&gone).range,
            0.0,
            "dead/spectator/proxy rivals are never learned from"
        );
        for e in [&dead, &spec, &prox] {
            assert_eq!(t.goal(&me, Some(e), 2.0, &WallGeo), None);
        }
        let dead_me = Player { alive: false, ..me };
        assert_eq!(t.goal(&dead_me, Some(&gone), 2.0, &WallGeo), None);

        // Fake bots are real opponents for learning purposes.
        let mut t3 = Tactics::default();
        let fake = Player {
            fake: true,
            ..bot(Vec3::new(500.0, 0.0, 0.0), 4, true, 100.0)
        };
        t3.observe(&me, Some(&fake), &[], 1.0, &WallGeo);
        assert!(
            t3.rivals.read(&fake).range > 0.0,
            "fake opponents must be learned from"
        );
        // Aggregates survive forget; pursuit anchored to the slot does not.
        t3.observe(&me, Some(&fake), &[], 2.0, &WallGeo);
        t3.hit(3.0);
        t3.forget(4);
        assert!(
            t3.rivals.read(&fake).range > 0.0,
            "learned aggregate must survive forget"
        );
        assert_eq!(
            t3.goal(&me, Some(&fake), 3.5, &WallGeo),
            None,
            "forgotten slot must not be pursued"
        );

        // reset_life clears pursuit and disarms feign until the first
        // observe tick of the new life.
        let mut t2 = Tactics::default();
        t2.observe(&me, Some(&gone), &[], 3.0, &WallGeo);
        t2.hit(3.5);
        t2.reset_life();
        assert_eq!(
            t2.goal(&me, Some(&gone), 4.0, &WallGeo),
            None,
            "pursuit must not cross a life reset"
        );

        // Mechanics still answers through the facade: cue/death learning
        // surfaces its shelter goal before any combat tactic.
        learn_shelter(&mut t, &me, 0xCAFE, 0.0);
        let g = t.goal(&me, None, 101.0, &WallGeo);
        assert_eq!(
            g.map(|(_, tag)| tag),
            Some("shelter"),
            "mechanics shelter must come first"
        );
    }
}
