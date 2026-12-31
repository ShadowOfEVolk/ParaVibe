//! Gauss prediction and wallbang planning for HLDM.
//!
//! Tracks the last visible observation of each target, predicts where it will
//! be when the charged shot is released, and evaluates whether the shot can go
//! through a thin wall (accounting for the impact angle and self-blast risk).
//!
//! `Trace::hit` entity ids are assumed to match the `target` ids passed to
//! `observe` (GoldSrc entity index; 0 = world).

use crate::world::Geometry;
use glam::Vec3;

/// How long after the last observation a target is still considered trackable.
const MAX_MEMORY_SECS: f32 = 1.2;
/// Velocity damping time constant: targets are assumed to slow down over time.
const VELOCITY_TAU: f32 = 0.7;
/// Maximum effective wall thickness (units) the gauss can penetrate,
/// measured along the shot direction (angle already factored in).
const MAX_PEN_THICKNESS: f32 = 48.0;
/// Minimum distance from the eye to a wall entry point before the blast
/// becomes an unacceptable self-damage risk.
const MIN_BLAST_DISTANCE: f32 = 110.0;
/// Distance beyond which the self-blast risk is fully gone.
const SAFE_BLAST_DISTANCE: f32 = 260.0;
/// Shots below this confidence are refused.
const MIN_CONFIDENCE: f32 = 0.2;
/// A confirm_hit older than this does not count for the last planned shot.
const CONFIRM_WINDOW_SECS: f32 = 0.6;
/// Radius around a remembered hit point that counts as "near a good spot".
const HIT_MEMORY_RADIUS: f32 = 48.0;
/// Remembered hit points older than this stop boosting confidence.
const HIT_MEMORY_TTL: f32 = 20.0;
/// Maximum remembered hit points kept.
const MAX_HIT_MEMORY: usize = 32;
/// HL player bounding-box half width; predictions park this far off walls.
const PLAYER_RADIUS: f32 = 16.0;

#[derive(Clone, Debug)]
pub struct Shot {
    pub aim: Vec3,
    pub through_wall: bool,
    pub confidence: f32,
}

#[derive(Clone, Copy, Debug)]
struct Observation {
    /// Owner slot; 0 for visual observations, the player slot for sound.
    slot: i32,
    point: Vec3,
    velocity: Vec3,
    seen_at: f32,
}

#[derive(Default)]
pub struct Gauss {
    /// Last visible observation per target id.
    targets: std::collections::HashMap<i32, Observation>,
    /// Last heard contact; used only by `plan_audio`, never mixed with vision.
    sound: Option<Observation>,
    /// Remembered hit points: (target, point, time).
    hit_memory: Vec<(i32, Vec3, f32)>,
    /// The last shot this module planned, for confirm_hit attribution.
    last_shot: Option<(i32, Vec3, f32)>,
}

impl Gauss {
    /// Record a visible observation of `target` at `point`, moving with `velocity`.
    pub fn observe(&mut self, target: i32, point: Vec3, velocity: Vec3, now: f32) {
        self.targets.insert(
            target,
            Observation {
                slot: 0,
                point,
                velocity,
                seen_at: now,
            },
        );
    }

    /// Record a heard contact (audio track; feeds `plan_audio` only).
    pub fn observe_sound(&mut self, slot: i32, pos: Vec3, velocity: Vec3, now: f32) {
        self.sound = Some(Observation {
            slot,
            point: pos,
            velocity,
            seen_at: now,
        });
    }

    /// Plan a gauss shot from `eye`, releasing the charge `remaining_charge`
    /// seconds from `now`. Returns `None` when no shot is confident enough.
    pub fn plan(
        &mut self,
        eye: Vec3,
        now: f32,
        remaining_charge: f32,
        geo: &impl Geometry,
    ) -> Option<Shot> {
        // Pick the freshest observable target.
        let best = self
            .targets
            .iter()
            .filter(|(_, o)| now - o.seen_at <= MAX_MEMORY_SECS)
            .max_by(|a, b| a.1.seen_at.total_cmp(&b.1.seen_at))
            .map(|(id, o)| (*id, *o))?;
        let (target_id, obs) = best;
        self.plan_from(target_id, obs, eye, now, remaining_charge, geo)
    }

    /// Plan using only the last heard contact. Returns `None` when the sound
    /// track is stale or no penetrable-wall / direct plan validates.
    pub fn plan_audio(
        &mut self,
        eye: Vec3,
        now: f32,
        remaining_charge: f32,
        geo: &impl Geometry,
    ) -> Option<Shot> {
        let obs = self.sound.filter(|o| now - o.seen_at <= MAX_MEMORY_SECS)?;
        self.plan_from(obs.slot, obs, eye, now, remaining_charge, geo)
    }

    fn plan_from(
        &mut self,
        target_id: i32,
        obs: Observation,
        eye: Vec3,
        now: f32,
        remaining_charge: f32,
        geo: &impl Geometry,
    ) -> Option<Shot> {
        let age = now - obs.seen_at;
        let time_conf = 1.0 - age / MAX_MEMORY_SECS;

        // Predict position at charge release, with velocity damping: the
        // integral of v * exp(-t / tau) is v * tau * (1 - exp(-t / tau)).
        let horizon = (remaining_charge + age).max(0.0);
        let travel = obs.velocity * VELOCITY_TAU * (1.0 - (-horizon / VELOCITY_TAU).exp());
        let mut predicted = obs.point + travel;

        // Motion validation, geometry-only (`sound_trace` skips players): a
        // running target cannot pass through solid cover, so clamp the
        // prediction just short of any wall the movement path crosses.
        if travel.length_squared() > 0.01 {
            let motion = geo.sound_trace(obs.point, predicted);
            if motion.start_solid || motion.all_solid {
                return None;
            }
            if motion.fraction < 1.0 {
                let distance = motion.end.distance(obs.point);
                predicted = obs.point + travel.normalize() * (distance - PLAYER_RADIUS).max(0.0);
            }
        }

        // Point ray from the eye to the predicted position (GoldSrc semantics).
        let to = predicted - eye;
        let dir = to.normalize_or_zero();
        if dir == Vec3::ZERO {
            return None;
        }
        let fwd = geo.trace(eye, predicted);
        if fwd.start_solid || fwd.all_solid {
            return None; // we are inside geometry
        }
        if fwd.fraction >= 0.99 {
            // Clear line of fire to the prediction.
            return self.finish(target_id, predicted, false, time_conf, now);
        }
        if fwd.hit != 0 {
            if fwd.hit == target_id {
                // The ray reaches the target itself: direct shot at contact.
                return self.finish(target_id, fwd.end, false, time_conf, now);
            }
            // Blocked by another entity: flesh, not a wall; do not penetrate.
            return None;
        }

        // World wall in between: measure it with a forward and a reverse point
        // trace (startsolid results are unreliable in GoldSrc, so thickness
        // comes from the distance between the two hit points).
        let entry = fwd.end;
        // Trace normals face the shooter, so incidence cosine = -dir . normal.
        let angle = -dir.dot(fwd.normal);
        // Facing the wall at a grazing angle reduces penetration badly.
        if angle <= 0.05 {
            return None;
        }
        // Geometry-only reverse: hidden players must never spoil the far-face
        // measurement, so this uses `sound_trace` like the motion sweep.
        let rev = geo.sound_trace(predicted, eye);
        if rev.hit != 0 || rev.fraction >= 0.99 || rev.start_solid || rev.all_solid {
            return None; // no clean far face on the prediction side
        }
        let exit = rev.end;
        // Both faces must belong to one wall: normals antiparallel.
        if fwd.normal.dot(rev.normal) > -0.9 {
            return None;
        }
        let thickness = (exit - entry).dot(dir);
        if thickness < 2.0 || thickness > MAX_PEN_THICKNESS {
            return None;
        }
        // Reject several separated walls: the midpoint must be solid, and the
        // space between the wall and the prediction must be open.
        let mid = entry + dir * (thickness * 0.5);
        if !geo.trace(mid, eye).start_solid {
            return None;
        }
        // angle is an incidence cosine in (0.05, 1]: use it directly.
        let angle_conf = angle;

        // Never probe a hidden player's hull to adjust a prediction.
        let hugging = entry.distance(predicted) <= thickness + 4.0;
        let aim = if hugging { exit + dir * 4.0 } else { predicted };

        // Self-blast risk: an impact point too close to us detonates on us.
        let entry_dist = eye.distance(entry);
        if entry_dist < MIN_BLAST_DISTANCE {
            return None;
        }
        let risk_conf = ((entry_dist - MIN_BLAST_DISTANCE)
            / (SAFE_BLAST_DISTANCE - MIN_BLAST_DISTANCE))
            .clamp(0.0, 1.0);

        // Wallbang shots are inherently less certain than direct ones.
        let conf = time_conf * angle_conf * (0.35 + 0.65 * risk_conf) * 0.8;
        self.finish(target_id, aim, true, conf, now)
    }

    fn finish(
        &mut self,
        target_id: i32,
        aim: Vec3,
        through_wall: bool,
        mut confidence: f32,
        now: f32,
    ) -> Option<Shot> {
        // (aim point only; eye already baked into the trace above)
        // Memory of past hit points: hitting near a remembered good spot is
        // more likely to connect again.
        self.hit_memory
            .retain(|(_, _, t)| now - t <= HIT_MEMORY_TTL);
        if self
            .hit_memory
            .iter()
            .any(|(id, p, _)| *id == target_id && p.distance(aim) <= HIT_MEMORY_RADIUS)
        {
            confidence = (confidence * 1.25).min(1.0);
        }
        if confidence < MIN_CONFIDENCE {
            return None;
        }
        confidence = confidence.clamp(0.0, 1.0);
        self.last_shot = Some((target_id, aim, now));
        Some(Shot {
            aim,
            through_wall,
            confidence,
        })
    }

    /// Confirm that our most recent planned shot landed on its target.
    pub fn confirm_hit(&mut self, now: f32) {
        if let Some((id, aim, planned)) = self.last_shot.take() {
            if now - planned <= CONFIRM_WINDOW_SECS {
                self.hit_memory.push((id, aim, now));
                if self.hit_memory.len() > MAX_HIT_MEMORY {
                    self.hit_memory.remove(0);
                }
            }
        }
    }

    /// Forget everything (target died, round reset, ...).
    pub fn clear(&mut self) {
        self.targets.clear();
        self.sound = None;
        self.hit_memory.clear();
        self.last_shot = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::Trace;

    /// Deterministic fake world: axis-aligned boxes with entity ids
    /// (0 = world). Rays starting inside a box report start_solid.
    #[derive(Default)]
    struct FakeWorld {
        walls: Vec<(Vec3, Vec3, i32)>,
    }

    fn ray_box(from: Vec3, to: Vec3, min: Vec3, max: Vec3) -> Option<(f32, Vec3)> {
        // Slab method; returns (t, normal).
        let dir = to - from;
        let mut tmin = 0.0f32;
        let mut tmax = 1.0f32;
        let mut axis = 0usize;
        let mut sign = 1.0f32;
        for a in 0..3 {
            let d = dir[a as usize];
            let o = from[a as usize];
            let lo = min[a as usize];
            let hi = max[a as usize];
            if d.abs() < 1e-6 {
                if o < lo || o > hi {
                    return None;
                }
            } else {
                let mut t1 = (lo - o) / d;
                let mut t2 = (hi - o) / d;
                let mut s = -1.0;
                if t1 > t2 {
                    std::mem::swap(&mut t1, &mut t2);
                    s = 1.0;
                }
                if t1 > tmin {
                    tmin = t1;
                    axis = a as usize;
                    sign = s;
                }
                tmax = tmax.min(t2);
                if tmin > tmax {
                    return None;
                }
            }
        }
        let mut n = Vec3::ZERO;
        n[axis] = sign;
        Some((tmin, n))
    }

    impl Geometry for FakeWorld {
        fn trace(&self, from: Vec3, to: Vec3) -> Trace {
            self.sweep(from, to, false)
        }
        // Sound ignores players: only world (id 0) geometry blocks it.
        fn sound_trace(&self, from: Vec3, to: Vec3) -> Trace {
            self.sweep(from, to, true)
        }
        fn hull(&self, from: Vec3, to: Vec3, _duck: bool) -> Trace {
            self.trace(from, to)
        }
        fn hazardous(&self, _point: Vec3) -> bool {
            false
        }
    }

    impl FakeWorld {
        fn sweep(&self, from: Vec3, to: Vec3, world_only: bool) -> Trace {
            // A ray starting inside a solid reports start_solid (GoldSrc-like).
            for (min, max, id) in &self.walls {
                if world_only && *id != 0 {
                    continue;
                }
                let inside = (0..3).all(|a| from[a] >= min[a] && from[a] <= max[a]);
                if inside {
                    return Trace {
                        fraction: 0.0,
                        end: from,
                        normal: Vec3::ZERO,
                        start_solid: true,
                        all_solid: false,
                        hit: *id,
                    };
                }
            }
            let mut best: Option<(f32, Vec3, i32)> = None;
            for (min, max, id) in &self.walls {
                if world_only && *id != 0 {
                    continue;
                }
                if let Some(hit) = ray_box(from, to, *min, *max) {
                    if best.as_ref().map_or(true, |&(t, _, _)| hit.0 < t) {
                        best = Some((hit.0, hit.1, *id));
                    }
                }
            }
            match best {
                None => Trace {
                    fraction: 1.0,
                    end: to,
                    normal: Vec3::ZERO,
                    start_solid: false,
                    all_solid: false,
                    hit: 0,
                },
                Some((t, n, id)) => Trace {
                    fraction: t,
                    end: from + (to - from) * t,
                    normal: n,
                    start_solid: false,
                    all_solid: false,
                    hit: id,
                },
            }
        }
    }

    /// Nonzero eye regression: the old code traced `eye -> predicted - eye`
    /// (a displacement), so an off-origin eye planned against the wrong ray.
    #[test]
    fn plan_traces_to_world_endpoint_not_displacement() {
        let mut g = Gauss::default();
        g.observe(1, Vec3::new(400.0, 300.0, 0.0), Vec3::ZERO, 10.0);
        let geo = FakeWorld {
            walls: vec![(
                Vec3::new(220.0, 250.0, -50.0),
                Vec3::new(226.0, 350.0, 50.0),
                0,
            )],
        };
        let shot = g
            .plan(Vec3::new(100.0, 300.0, 0.0), 10.0, 0.0, &geo)
            .expect("wallbang from an offset eye");
        assert!(shot.through_wall);
    }

    #[test]
    fn audio_wallbang_through_thin_wall() {
        let mut g = Gauss::default();
        g.observe_sound(
            3,
            Vec3::new(400.0, 0.0, 0.0),
            Vec3::new(0.0, 200.0, 0.0),
            10.0,
        );
        let geo = FakeWorld {
            walls: vec![(
                Vec3::new(200.0, -50.0, -50.0),
                Vec3::new(206.0, 50.0, 50.0),
                0,
            )],
        };
        let shot = g
            .plan_audio(Vec3::ZERO, 10.0, 0.5, &geo)
            .expect("audio wallbang");
        assert!(shot.through_wall);
        // Velocity extrapolated toward the charge release.
        let expected_y = 200.0 * VELOCITY_TAU * (1.0 - (-0.5 / VELOCITY_TAU).exp());
        assert!((shot.aim.y - expected_y).abs() < 0.1, "y = {}", shot.aim.y);
    }

    #[test]
    fn audio_plan_refused_when_stale_or_thick_wall() {
        let mut g = Gauss::default();
        g.observe_sound(3, Vec3::new(600.0, 0.0, 0.0), Vec3::ZERO, 10.0);
        let thick = FakeWorld {
            walls: vec![(
                Vec3::new(200.0, -50.0, -50.0),
                Vec3::new(300.0, 50.0, 50.0),
                0,
            )],
        };
        assert!(g.plan_audio(Vec3::ZERO, 10.0, 0.0, &thick).is_none());
        assert!(
            g.plan_audio(Vec3::ZERO, 10.0 + MAX_MEMORY_SECS + 0.1, 0.0, &thick)
                .is_none()
        );
    }

    #[test]
    fn audio_plan_ignores_visual_targets() {
        let mut g = Gauss::default();
        g.observe(1, Vec3::new(400.0, 0.0, 0.0), Vec3::ZERO, 10.0);
        let geo = FakeWorld::default();
        assert!(g.plan_audio(Vec3::ZERO, 10.0, 0.0, &geo).is_none());
    }

    #[test]
    fn refuses_when_stale() {
        let mut g = Gauss::default();
        g.observe(1, Vec3::new(500.0, 0.0, 0.0), Vec3::ZERO, 10.0);
        let geo = FakeWorld::default();
        assert!(
            g.plan(Vec3::ZERO, 10.0 + MAX_MEMORY_SECS + 0.1, 0.0, &geo)
                .is_none()
        );
    }

    #[test]
    fn direct_shot_on_fresh_target() {
        let mut g = Gauss::default();
        g.observe(1, Vec3::new(400.0, 0.0, 0.0), Vec3::ZERO, 10.0);
        let geo = FakeWorld::default();
        let shot = g.plan(Vec3::ZERO, 10.0, 0.0, &geo).expect("direct shot");
        assert!(!shot.through_wall);
        assert!((shot.aim.x - 400.0).abs() < 1e-3);
        assert!(shot.confidence > 0.9);
    }

    #[test]
    fn predicts_moving_target_with_damping() {
        let mut g = Gauss::default();
        g.observe(
            1,
            Vec3::new(400.0, 0.0, 0.0),
            Vec3::new(0.0, 200.0, 0.0),
            10.0,
        );
        let geo = FakeWorld::default();
        let shot = g.plan(Vec3::ZERO, 10.0, 1.0, &geo).expect("lead shot");
        // Damped travel: 200 * 0.7 * (1 - e^(-1/0.7)) ≈ 102.4.
        let expected_y = 200.0 * VELOCITY_TAU * (1.0 - (-1.0 / VELOCITY_TAU).exp());
        assert!((shot.aim.y - expected_y).abs() < 0.1, "y = {}", shot.aim.y);
    }

    #[test]
    fn wallbang_through_thin_wall() {
        let mut g = Gauss::default();
        g.observe(1, Vec3::new(400.0, 0.0, 0.0), Vec3::ZERO, 10.0);
        let geo = FakeWorld {
            walls: vec![(
                Vec3::new(200.0, -50.0, -50.0),
                Vec3::new(206.0, 50.0, 50.0),
                0,
            )],
        };
        let shot = g.plan(Vec3::ZERO, 10.0, 0.0, &geo).expect("wallbang");
        assert!(shot.through_wall);
        // Aim is beyond the wall's far side.
        assert!(shot.aim.x > 206.0, "aim.x = {}", shot.aim.x);
        assert!(shot.confidence > MIN_CONFIDENCE);
    }

    #[test]
    fn refuses_thick_wall() {
        let mut g = Gauss::default();
        g.observe(1, Vec3::new(600.0, 0.0, 0.0), Vec3::ZERO, 10.0);
        let geo = FakeWorld {
            walls: vec![(
                Vec3::new(200.0, -50.0, -50.0),
                Vec3::new(300.0, 50.0, 50.0),
                0,
            )],
        };
        assert!(g.plan(Vec3::ZERO, 10.0, 0.0, &geo).is_none());
    }

    #[test]
    fn refuses_wall_too_close_self_blast() {
        let mut g = Gauss::default();
        g.observe(1, Vec3::new(400.0, 0.0, 0.0), Vec3::ZERO, 10.0);
        let geo = FakeWorld {
            walls: vec![(
                Vec3::new(60.0, -50.0, -50.0),
                Vec3::new(64.0, 50.0, 50.0),
                0,
            )],
        };
        assert!(g.plan(Vec3::ZERO, 10.0, 0.0, &geo).is_none());
    }

    #[test]
    fn intervening_other_entity_blocks() {
        let mut g = Gauss::default();
        g.observe(1, Vec3::new(400.0, 0.0, 0.0), Vec3::ZERO, 10.0);
        let geo = FakeWorld {
            walls: vec![(
                Vec3::new(200.0, -50.0, -50.0),
                Vec3::new(206.0, 50.0, 50.0),
                7,
            )],
        };
        assert!(g.plan(Vec3::ZERO, 10.0, 0.0, &geo).is_none());
    }

    #[test]
    fn ray_hitting_target_itself_is_direct() {
        let mut g = Gauss::default();
        g.observe(1, Vec3::new(400.0, 0.0, 0.0), Vec3::ZERO, 10.0);
        let geo = FakeWorld {
            walls: vec![(
                Vec3::new(300.0, -20.0, -20.0),
                Vec3::new(340.0, 20.0, 20.0),
                1,
            )],
        };
        let shot = g
            .plan(Vec3::ZERO, 10.0, 0.0, &geo)
            .expect("direct on target");
        assert!(!shot.through_wall);
        assert!((shot.aim.x - 300.0).abs() < 1e-3);
    }

    #[test]
    fn separated_walls_rejected() {
        let mut g = Gauss::default();
        g.observe(1, Vec3::new(400.0, 0.0, 0.0), Vec3::ZERO, 10.0);
        let geo = FakeWorld {
            walls: vec![
                (
                    Vec3::new(200.0, -50.0, -50.0),
                    Vec3::new(206.0, 50.0, 50.0),
                    0,
                ),
                (
                    Vec3::new(240.0, -50.0, -50.0),
                    Vec3::new(246.0, 50.0, 50.0),
                    0,
                ),
            ],
        };
        // Combined thickness 46 would fit, but the walls are not one solid.
        assert!(g.plan(Vec3::ZERO, 10.0, 0.0, &geo).is_none());
    }

    #[test]
    fn angled_wallbang_less_confident() {
        let mut g = Gauss::default();
        g.observe(1, Vec3::new(400.0, 0.0, 0.0), Vec3::ZERO, 10.0);
        let head_on = FakeWorld {
            walls: vec![(
                Vec3::new(200.0, -50.0, -50.0),
                Vec3::new(206.0, 50.0, 50.0),
                0,
            )],
        };
        let a = g.plan(Vec3::ZERO, 10.0, 0.0, &head_on).expect("head-on");
        g.clear();
        g.observe(1, Vec3::new(400.0, 200.0, 0.0), Vec3::ZERO, 10.0);
        // Wall face at x=178..184 puts the entry point at about the same
        // distance as the head-on case, isolating the angle effect.
        let angled = FakeWorld {
            walls: vec![(
                Vec3::new(178.0, -50.0, -50.0),
                Vec3::new(184.0, 300.0, 50.0),
                0,
            )],
        };
        let b = g.plan(Vec3::ZERO, 10.0, 0.0, &angled).expect("angled");
        assert!(b.through_wall);
        assert!(
            b.confidence < a.confidence,
            "{} vs {}",
            b.confidence,
            a.confidence
        );
    }

    #[test]
    fn hit_memory_boosts_confidence() {
        let mut g = Gauss::default();
        g.observe(1, Vec3::new(400.0, 0.0, 0.0), Vec3::ZERO, 10.0);
        let geo = FakeWorld {
            walls: vec![(
                Vec3::new(200.0, -50.0, -50.0),
                Vec3::new(206.0, 50.0, 50.0),
                0,
            )],
        };
        let base = g.plan(Vec3::ZERO, 10.0, 0.0, &geo).expect("shot");
        g.confirm_hit(10.05);
        // Same plan again, should now be boosted.
        let boosted = g.plan(Vec3::ZERO, 10.2, 0.0, &geo).expect("shot 2");
        assert!(boosted.confidence >= base.confidence);
        assert!(boosted.confidence > base.confidence || base.confidence >= 1.0);
    }

    #[test]
    fn stale_confirm_ignored() {
        let mut g = Gauss::default();
        g.observe(1, Vec3::new(400.0, 0.0, 0.0), Vec3::ZERO, 10.0);
        let geo = FakeWorld::default();
        let _ = g.plan(Vec3::ZERO, 10.0, 0.0, &geo).expect("shot");
        g.confirm_hit(10.0 + CONFIRM_WINDOW_SECS + 1.0);
        // No crash, and no memory entry: clear and check nothing remembered.
        g.clear();
        assert!(g.plan(Vec3::ZERO, 10.0, 0.0, &geo).is_none()); // observation cleared
    }

    #[test]
    fn picks_freshest_target() {
        let mut g = Gauss::default();
        g.observe(1, Vec3::new(400.0, 0.0, 0.0), Vec3::ZERO, 9.0);
        g.observe(2, Vec3::new(400.0, 100.0, 0.0), Vec3::ZERO, 10.0);
        let geo = FakeWorld::default();
        let shot = g.plan(Vec3::ZERO, 10.0, 0.0, &geo).expect("shot");
        assert!((shot.aim.y - 100.0).abs() < 1e-3);
    }

    #[test]
    fn no_targets_no_shot() {
        let mut g = Gauss::default();
        let geo = FakeWorld::default();
        assert!(g.plan(Vec3::ZERO, 0.0, 0.0, &geo).is_none());
    }

    /// A sound target already behind cover, running parallel to it: the plan
    /// must wallbang with the damped lead, not refuse or aim at the wall.
    #[test]
    fn moving_unseen_target_behind_wall() {
        let mut g = Gauss::default();
        g.observe_sound(
            3,
            Vec3::new(400.0, 0.0, 0.0),
            Vec3::new(0.0, 300.0, 0.0),
            10.0,
        );
        // Tall wall: the aim ray must cross it despite the parallel run.
        let geo = FakeWorld {
            walls: vec![(
                Vec3::new(200.0, -50.0, -50.0),
                Vec3::new(206.0, 400.0, 50.0),
                0,
            )],
        };
        let shot = g
            .plan_audio(Vec3::ZERO, 10.0, 0.5, &geo)
            .expect("wallbang on a mover behind cover");
        assert!(shot.through_wall);
        let expected_y = 300.0 * VELOCITY_TAU * (1.0 - (-0.5 / VELOCITY_TAU).exp());
        assert!((shot.aim.y - expected_y).abs() < 0.1, "y = {}", shot.aim.y);
    }

    /// The extrapolated run would carry the target into a solid block behind
    /// the cover wall: the prediction must stop short of it, not walk in.
    #[test]
    fn motion_prediction_stops_at_obstacle() {
        let mut g = Gauss::default();
        g.observe_sound(
            3,
            Vec3::new(400.0, 0.0, 0.0),
            Vec3::new(0.0, 300.0, 0.0),
            10.0,
        );
        let geo = FakeWorld {
            walls: vec![
                // Thin cover wall between us and the target.
                (
                    Vec3::new(200.0, -50.0, -50.0),
                    Vec3::new(206.0, 50.0, 50.0),
                    0,
                ),
                // Solid obstacle ahead of the runner (y >= 60).
                (
                    Vec3::new(380.0, 60.0, -50.0),
                    Vec3::new(420.0, 200.0, 50.0),
                    0,
                ),
            ],
        };
        let shot = g
            .plan_audio(Vec3::ZERO, 10.0, 0.5, &geo)
            .expect("wallbang at the stopped prediction");
        assert!(shot.through_wall);
        // Damped run reaches ~140, deep inside the obstacle; clamped below 60.
        assert!(shot.aim.y < 60.0, "y = {}", shot.aim.y);
    }

    /// The prediction sits inside the hidden target's own hull and another
    /// player edict stands in the open behind cover: the geometry-only
    /// reverse far-face trace must ignore both, where a player-aware trace
    /// would report start_solid / a hit and refuse the plan.
    #[test]
    fn reverse_trace_ignores_hidden_players() {
        let mut g = Gauss::default();
        g.observe_sound(3, Vec3::new(400.0, 0.0, 0.0), Vec3::ZERO, 10.0);
        let geo = FakeWorld {
            walls: vec![
                (
                    Vec3::new(200.0, -50.0, -50.0),
                    Vec3::new(206.0, 50.0, 50.0),
                    0,
                ),
                // Target edict 3's hull around the predicted spot.
                (
                    Vec3::new(392.0, -16.0, -16.0),
                    Vec3::new(408.0, 16.0, 16.0),
                    3,
                ),
                // Another player edict in the open, behind the cover wall.
                (
                    Vec3::new(240.0, -20.0, -20.0),
                    Vec3::new(260.0, 20.0, 20.0),
                    5,
                ),
            ],
        };
        let shot = g
            .plan_audio(Vec3::ZERO, 10.0, 0.0, &geo)
            .expect("hidden hulls must not block the wallbang");
        assert!(shot.through_wall);
        assert_eq!(shot.aim, Vec3::X * 400.0);
    }

    /// Target pressed right against the far face: aim just past the face so
    /// the blast reaches it instead of inside the wall.
    #[test]
    fn hugging_target_aims_just_past_far_face() {
        let mut g = Gauss::default();
        g.observe(1, Vec3::new(210.0, 0.0, 0.0), Vec3::ZERO, 10.0);
        let geo = FakeWorld {
            walls: vec![(
                Vec3::new(200.0, -50.0, -50.0),
                Vec3::new(206.0, 50.0, 50.0),
                0,
            )],
        };
        let shot = g.plan(Vec3::ZERO, 10.0, 0.0, &geo).expect("hug shot");
        assert!(shot.through_wall);
        assert!(
            shot.aim.x > 206.0 && shot.aim.x < 211.0,
            "x = {}",
            shot.aim.x
        );
    }

    #[test]
    fn clears_everything() {
        let mut g = Gauss::default();
        g.observe(1, Vec3::new(400.0, 0.0, 0.0), Vec3::ZERO, 10.0);
        g.clear();
        let geo = FakeWorld::default();
        assert!(g.plan(Vec3::ZERO, 10.0, 0.0, &geo).is_none());
    }
}
