//! Sound hearing: classify GoldSrc samples, attenuate by geometry, and keep
//! a bounded per-slot history of recent sounds to produce contacts.

use crate::world::Geometry;
use glam::Vec3;

/// A sound emitted somewhere in the world.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Noise {
    pub slot: i32,
    pub pos: Vec3,
    pub kind: Kind,
    pub volume: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Kind {
    Step,
    Jump,
    Reload,
    /// HLDM weapon id per supplies.rs (crowbar=1, glock=2, python=3, mp5=4,
    /// crossbow=6, shotgun=7, rpg=8, gauss=9, egon=10, hornet=11), 0 unknown.
    Shot(u8),
    Other,
    /// Pain from being hit; victim-side, urgent.
    Damage,
}

/// A heard sound resolved into a positional contact.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Contact {
    /// Slot the contact came from; never a mix of slots.
    pub slot: i32,
    /// Last heard body center (not eyes), not extrapolated.
    pub pos: Vec3,
    /// Estimated from this slot's sound history only; zero when unknown.
    pub velocity: Vec3,
    pub kind: Kind,
    /// Delivery time of the primary noise.
    pub at: f32,
    /// True only for repeated, distinct, plausible motion (never Damage).
    pub confident: bool,
}

/// HLDM slots 0 (bearing damage) through 32 inclusive.
const MAX_SLOTS: usize = 33;
const MAX_PER_SLOT: usize = 16;
/// Max probe distance used to estimate wall thickness, in units.
const THICK_PROBE: f32 = 48.0;
/// Walls at least this thick block sound outright.
const THICK_BLOCK: f32 = 96.0;
/// Beyond this many units nothing is heard even at full volume.
const MAX_RANGE: f32 = 1500.0;
const MAX_SPEED: f32 = 500.0;
/// Window over which sound history implies motion; must cover three steps
/// spaced ~0.27s at 270 u/s running pace.
const MOTION_WINDOW: f32 = 0.75;
/// Implied speed above this is a teleport, not motion.
const TELEPORT_SPEED: f32 = 600.0;
/// Volume below this is treated as silence (avoids near-zero ranges).
const MIN_VOLUME: f32 = 0.05;

#[derive(Clone, Copy, Debug)]
struct Rec {
    kind: Kind,
    pos: Vec3,
    at: f32,
}

#[derive(Default)]
pub struct Hearing {
    slots: Vec<Vec<Rec>>,
}

fn ttl(kind: Kind) -> f32 {
    match kind {
        Kind::Damage => 0.5,
        Kind::Shot(_) => 3.0,
        Kind::Reload => 1.5,
        Kind::Step => 1.2,
        Kind::Jump => 1.0,
        Kind::Other => 1.0,
    }
}

/// Useful hearing range by sound type at full volume.
fn base_range(kind: Kind) -> f32 {
    match kind {
        Kind::Shot(_) => 1400.0,
        Kind::Damage => 900.0,
        Kind::Step => 700.0,
        Kind::Jump => 600.0,
        Kind::Reload => 500.0,
        Kind::Other => 450.0,
    }
}

impl Kind {
    /// Classify a GoldSrc sample path (bytes, e.g. `player/pl_step1.wav`).
    pub fn classify(sample: &[u8]) -> Kind {
        let path = String::from_utf8_lossy(sample);
        let p = if sample.iter().any(|b| b.is_ascii_uppercase()) {
            path.to_ascii_lowercase()
        } else {
            path.into_owned()
        };
        if p.contains("pl_jump") || p.contains("pl_land") || p.contains("jump") {
            return Kind::Jump;
        }
        if p.contains("reload") {
            return Kind::Reload;
        }
        if p.contains("pl_step") || p.contains("pl_ladder") || p.contains("step") {
            return Kind::Step;
        }
        const SHOTS: &[(&str, u8)] = &[
            ("357_shot", 3),
            ("357", 3),
            ("python", 3),
            ("pl_gun", 2),
            ("9mm", 2),
            ("glock", 2),
            ("silencer", 2),
            ("hks", 4),
            ("mp5", 4),
            ("sbarrel", 7),
            ("shotgun", 7),
            ("xbow_fire", 6),
            ("crossbow", 6),
            ("egon_fire", 10),
            ("egon_run", 10),
            ("egon", 10),
            ("gauss", 9),
            ("rocketfire", 8),
            ("rpg", 8),
            ("hornet", 11),
        ];
        for (needle, id) in SHOTS {
            if p.contains(needle) {
                return Kind::Shot(*id);
            }
        }
        Kind::Other
    }
}

impl Noise {
    /// Whether this noise reaches `eye` under geometry attenuation.
    pub fn audible(&self, eye: Vec3, geo: &impl Geometry) -> bool {
        if self.volume < MIN_VOLUME || self.volume.is_nan() || self.pos == eye {
            return self.pos == eye && self.volume > 0.0;
        }
        let vol = self.volume.clamp(0.1, 1.0);
        let range = (base_range(self.kind) * vol).min(MAX_RANGE);
        let dist = self.pos.distance(eye);
        if !dist.is_finite() || dist > range {
            return false;
        }
        let frac = occlusion(geo, self.pos, eye);
        if frac <= 0.0 {
            return false;
        }
        dist <= range * frac
    }
}

/// Portion of sound (0..1) surviving the path. After the reverse trace from
/// source to eye hits a wall, a probe placed past the surface traces BACK to
/// the hit: if it starts inside solid the wall is deeper than the probe, else
/// the miss fraction yields the wall thickness. Engine-side start-in-solid
/// sources (e.g. tracing from within a player hull) are adjusted by the
/// provided `Geometry` (engine::Acoustics), not here.
fn occlusion(geo: &impl Geometry, from: Vec3, to: Vec3) -> f32 {
    let t = geo.sound_trace(from, to);
    if t.fraction >= 1.0 || t.all_solid || !t.fraction.is_finite() {
        return if t.all_solid { 0.0 } else { 1.0 };
    }
    let dir = (to - from).normalize_or_zero();
    let back = geo.sound_trace(t.end + dir * THICK_PROBE, t.end);
    let thickness = if back.start_solid {
        THICK_BLOCK
    } else {
        (1.0 - back.fraction) * THICK_PROBE
    };
    if thickness >= THICK_BLOCK {
        0.0
    } else {
        1.0 / (1.0 + thickness / 32.0)
    }
}

impl Hearing {
    fn slot_recs(&mut self, slot: i32) -> Option<&mut Vec<Rec>> {
        if !(0..MAX_SLOTS as i32).contains(&slot) {
            return None;
        }
        let i = slot as usize;
        if self.slots.len() <= i {
            self.slots.resize(i + 1, Vec::new());
        }
        self.slots.get_mut(i)
    }

    /// Record a heard noise; prunes expired entries and keeps history bounded.
    pub fn push(&mut self, noise: Noise, now: f32) {
        let Some(recs) = self.slot_recs(noise.slot) else {
            return;
        };
        recs.retain(|r| now - r.at <= ttl(r.kind));
        recs.push(Rec {
            kind: noise.kind,
            pos: noise.pos,
            at: now,
        });
        let excess = recs.len().saturating_sub(MAX_PER_SLOT);
        recs.drain(0..excess);
    }

    /// Best current contact: prefers recent danger (shots/damage) over noise,
    /// rejects stale entries, slot mixing, teleport-implied motion.
    pub fn contact(&self, now: f32) -> Option<Contact> {
        let mut primary: Option<(usize, Rec)> = None;
        for (i, slot) in self.slots.iter().enumerate() {
            for r in slot.iter() {
                if now - r.at > ttl(r.kind) {
                    continue;
                }
                // Recent danger only: a shot older than 1s (or damage past its
                // short ttl) must not suppress newer, quieter noise.
                let danger = match r.kind {
                    Kind::Damage => true,
                    Kind::Shot(_) => now - r.at <= 1.0,
                    _ => false,
                } as u8;
                let better = match primary {
                    None => true,
                    Some((_, p)) => {
                        let pd = match p.kind {
                            Kind::Damage => true,
                            Kind::Shot(_) => now - p.at <= 1.0,
                            _ => false,
                        } as u8;
                        (danger, r.at) > (pd, p.at)
                    }
                };
                if better {
                    primary = Some((i, *r));
                }
            }
        }
        let (slot_idx, p) = primary?;
        let urgent = matches!(p.kind, Kind::Damage);
        let recs = &self.slots[slot_idx];
        let velocity = if urgent {
            Vec3::ZERO
        } else {
            history_velocity(recs, now).unwrap_or(Vec3::ZERO)
        };
        // Confident only on three distinct, spaced, plausible steps inside the
        // motion window of this slot; Damage is an urgent turn, never confident.
        // Chronological queue: last entry is the most recent noise, so a fresh
        // step after a shot updates pos and confidence on the next tick.
        let newest = recs.last();
        let fresh = newest.map_or(false, |n| now - n.at <= ttl(n.kind));
        let confident = !urgent
            && fresh
            && velocity != Vec3::ZERO
            && window_motion(recs, newest.unwrap()).is_some_and(|w| {
                w.len() >= 3 && w.windows(2).all(|p| p[0].pos.distance(p[1].pos) >= 8.0)
            });
        // Position is the most recent noise of the winning slot, never
        // extrapolated.
        let pos = newest.map_or(p.pos, |n| n.pos);
        Some(Contact {
            slot: slot_idx as i32,
            pos,
            velocity,
            kind: p.kind,
            at: p.at,
            confident,
        })
    }

    /// Drop everything known about one slot.
    pub fn forget(&mut self, slot: i32) {
        if let Some(recs) = self.slot_recs(slot) {
            recs.clear();
        }
    }
}

/// Motion-window suffix of the chronological queue: a slice, no allocation.
fn window_motion<'a>(recs: &'a [Rec], newest: &Rec) -> Option<&'a [Rec]> {
    let start = recs.partition_point(|r| newest.at - r.at > MOTION_WINDOW);
    recs.get(start..).filter(|w| !w.is_empty())
}

/// Velocity from sound history of one slot: newest vs oldest rec in the
/// motion window (chronological queue, partition_point, no allocation),
/// rejecting teleports; magnitude capped at [`MAX_SPEED`].
fn history_velocity(recs: &[Rec], now: f32) -> Option<Vec3> {
    let newest = recs.last()?;
    if now - newest.at > ttl(newest.kind) {
        return None;
    }
    let oldest = window_motion(recs, newest)?.first()?;
    let dt = newest.at - oldest.at;
    if dt <= 0.05 {
        return None;
    }
    let delta = newest.pos - oldest.pos;
    // Distinct, spaced positions required for a plausible motion estimate.
    if delta.length() < 8.0 {
        return None;
    }
    let v = delta / dt;
    if !v.is_finite() || v.length() > TELEPORT_SPEED {
        return None;
    }
    Some(if v.length() > MAX_SPEED {
        v.normalize_or_zero() * MAX_SPEED
    } else {
        v
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Open world.
    struct Clear;
    impl Geometry for Clear {
        fn trace(&self, _from: Vec3, to: Vec3) -> crate::world::Trace {
            crate::world::Trace {
                fraction: 1.0,
                end: to,
                normal: Vec3::ONE,
                ..Default::default()
            }
        }
        fn hull(&self, _from: Vec3, to: Vec3, _duck: bool) -> crate::world::Trace {
            crate::world::Trace {
                fraction: 1.0,
                end: to,
                normal: Vec3::ONE,
                ..Default::default()
            }
        }
        fn hazardous(&self, _p: Vec3) -> bool {
            false
        }
    }

    /// A wall of given thickness between x=100 and x=100+thickness.
    struct Wall(f32);
    impl Geometry for Wall {
        fn trace(&self, from: Vec3, to: Vec3) -> crate::world::Trace {
            let far = 100.0 + self.0;
            let hit = |x: f32, n: Vec3, f: f32| crate::world::Trace {
                fraction: f,
                end: Vec3::new(x, from.y, from.z),
                normal: n,
                ..Default::default()
            };
            let lerp = |a: f32, b: f32, x: f32| (x - a) / (b - a);
            if from.x >= 100.0 && from.x <= far {
                // Starting inside the solid.
                crate::world::Trace {
                    fraction: 0.0,
                    end: from,
                    normal: Vec3::ZERO,
                    start_solid: true,
                    ..Default::default()
                }
            } else if from.x < 100.0 && to.x > 100.0 {
                hit(100.0, Vec3::NEG_X, lerp(from.x, to.x, 100.0))
            } else if from.x > far && to.x < far {
                // Back trace crossing the far face toward the ear.
                hit(far, Vec3::X, lerp(from.x, to.x, far))
            } else {
                crate::world::Trace {
                    fraction: 1.0,
                    end: to,
                    normal: Vec3::ONE,
                    ..Default::default()
                }
            }
        }
        fn hull(&self, from: Vec3, to: Vec3, _duck: bool) -> crate::world::Trace {
            self.trace(from, to)
        }
        fn hazardous(&self, _p: Vec3) -> bool {
            false
        }
    }

    fn step_noise(pos: Vec3, volume: f32) -> Noise {
        Noise {
            slot: 1,
            pos,
            kind: Kind::Step,
            volume,
        }
    }

    #[test]
    fn classify_paths() {
        assert_eq!(Kind::classify(b"player/pl_step1.wav"), Kind::Step);
        assert_eq!(Kind::classify(b"player/pl_jump1.wav"), Kind::Jump);
        assert_eq!(Kind::classify(b"player/pl_land2.wav"), Kind::Jump);
        assert_eq!(Kind::classify(b"weapons/reload1.wav"), Kind::Reload);
        assert_eq!(Kind::classify(b"weapons/357_shot1.wav"), Kind::Shot(3));
        assert_eq!(Kind::classify(b"weapons/hks1.wav"), Kind::Shot(4));
        assert_eq!(Kind::classify(b"weapons/sbarrel1.wav"), Kind::Shot(7));
        assert_eq!(Kind::classify(b"weapons/egon_fire1.wav"), Kind::Shot(10));
        assert_eq!(Kind::classify(b"misc/talk.wav"), Kind::Other);
    }

    #[test]
    fn rear_runner_contact() {
        let mut h = Hearing::default();
        let now = 10.0;
        // Runner moving away in -x behind the bot facing +x; oldest first.
        for (i, t) in [0.6f32, 0.3, 0.0].iter().enumerate() {
            h.push(
                step_noise(Vec3::new(-200.0 - 12.0 * i as f32, 0.0, 0.0), 1.0),
                now - t,
            );
        }
        let c = h.contact(now).expect("contact");
        assert!((c.pos.x + 224.0).abs() < 0.1, "pos is the most recent step");
        assert_eq!(c.kind, Kind::Step);
        assert!(c.confident, "repeated distinct spaced motion is confident");
        let v = c.velocity;
        assert!(
            v.x < 0.0 && v.x.abs() <= MAX_SPEED,
            "velocity from sound history"
        );
    }

    #[test]
    fn running_steps_confident_at_pace() {
        let mut h = Hearing::default();
        let now = 4.0;
        // Three steps spaced 0.27s at 270 u/s; chronological push order.
        for t in &[0.54f32, 0.27, 0.0] {
            h.push(step_noise(Vec3::new(0.0, -270.0 * *t, 0.0), 1.0), now - t);
        }
        let c = h.contact(now).expect("contact");
        assert!(c.confident, "3 steps at running pace are confident");
        assert!(
            (c.velocity.length() - 270.0).abs() < 5.0,
            "pace from history"
        );
    }

    #[test]
    fn steps_audible_behind_thin_wall_for_wallbang() {
        let ear = Vec3::new(500.0, 0.0, 0.0);
        let n = step_noise(Vec3::new(0.0, 0.0, 0.0), 1.0); // 500u, 20u wall at x=100
        // Step range 700, thin-wall factor 1/(1+20/32) ≈ 0.615 → ~431u.
        assert!(
            n.audible(Vec3::new(400.0, 0.0, 0.0), &Wall(20.0)),
            "audible at 350-400 behind 20u wall"
        );
        assert!(
            !n.audible(ear, &Wall(20.0)),
            "beyond attenuated range at 500"
        );
    }

    #[test]
    fn thin_wall_attenuates_thick_wall_blocks() {
        let ear = Vec3::new(300.0, 0.0, 0.0);
        let src = Vec3::new(0.0, 0.0, 0.0);
        // Thin 16u wall: range 700 * 1/(1+0.5) ≈ 466 > 300 → audible.
        let n = step_noise(src, 1.0);
        assert!(n.audible(ear, &Wall(16.0)));
        // Thick wall: blocked outright.
        assert!(!n.audible(ear, &Wall(THICK_BLOCK)));
        // Clear line always fine at this distance.
        assert!(n.audible(ear, &Clear));
        // Near-zero volume is silence even with a clear line.
        assert!(!step_noise(src, 0.01).audible(ear, &Clear));
    }

    #[test]
    fn stale_entries_are_ignored() {
        let mut h = Hearing::default();
        h.push(step_noise(Vec3::new(-100.0, 0.0, 0.0), 1.0), 0.0);
        assert!(h.contact(10.0).is_none(), "step older than its ttl");
        assert!(h.contact(0.5).is_some(), "fresh step still heard");
        h.forget(1);
        assert!(h.contact(0.5).is_none());
    }

    #[test]
    fn teleport_rejected_and_damage_never_confident() {
        let mut h = Hearing::default();
        let now = 5.0;
        // Implied speed far beyond teleport threshold → no velocity.
        h.push(
            Noise {
                slot: 2,
                pos: Vec3::new(0.0, 0.0, 0.0),
                kind: Kind::Step,
                volume: 1.0,
            },
            now - 0.3,
        );
        h.push(
            Noise {
                slot: 2,
                pos: Vec3::new(400.0, 0.0, 0.0),
                kind: Kind::Step,
                volume: 1.0,
            },
            now,
        );
        let c = h.contact(now).expect("contact");
        assert_eq!(c.velocity, Vec3::ZERO, "teleport implied by step history");
        assert!(!c.confident);

        let mut h2 = Hearing::default();
        h2.push(
            Noise {
                slot: 3,
                pos: Vec3::new(50.0, 0.0, 0.0),
                kind: Kind::Damage,
                volume: 1.0,
            },
            now,
        );
        let c = h2.contact(now).expect("damage contact");
        assert!(!c.confident, "damage is an urgent turn, never confident");
        assert_eq!(c.velocity, Vec3::ZERO);
    }

    #[test]
    fn danger_preferred_and_slots_not_mixed() {
        let mut h = Hearing::default();
        let now = 8.0;
        h.push(step_noise(Vec3::new(10.0, 0.0, 0.0), 1.0), now - 0.1);
        h.push(
            Noise {
                slot: 4,
                pos: Vec3::new(500.0, 0.0, 0.0),
                kind: Kind::Shot(3),
                volume: 1.0,
            },
            now - 1.0,
        );
        let c = h.contact(now).expect("contact");
        assert_eq!(c.kind, Kind::Shot(3), "recent danger beats newer noise");
        // Velocity never mixes slot 1 steps into slot 4's history.
        assert_eq!(c.velocity, Vec3::ZERO);
    }
}
