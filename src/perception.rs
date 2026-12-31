//! Sight and sound memory: which enemies the bot knows about and where.
//! Only observable data is used: no hidden health, no hidden positions.
#![forbid(unsafe_code)]

use std::collections::HashMap;

use crate::world::{Geometry, Player, Profile};
use glam::Vec3;

/// How long a remembered enemy stays worth searching for.
const MEMORY_TIME: f32 = 8.0;
/// How long a heard sound stays worth investigating.
const SOUND_TIME: f32 = 6.0;
/// Sounds older than this are dropped from the queue.
const SOUND_QUEUE_TIME: f32 = 10.0;
/// Hotspot grid cell size.
const HOTSPOT_CELL: f32 = 128.0;
/// Sightings needed before a cell counts as a habit hotspot.
const HOTSPOT_MIN: u32 = 3;
/// Once pursued, a hotspot stays the search answer at most this long —
/// unreachable cell centers must not be chased forever.
const HOTSPOT_PURSUIT: f32 = 8.0;

/// forward direction from a yaw (GoldSrc: yaw 0 faces +x).
fn forward(yaw: f32) -> Vec3 {
    let r = yaw.to_radians();
    Vec3::new(r.cos(), r.sin(), 0.0)
}

fn hostile(me: &Player, other: &Player) -> bool {
    me.team <= 0 || other.team <= 0 || me.team != other.team
}

fn cell(pos: Vec3) -> (i32, i32, i32) {
    (
        (pos.x / HOTSPOT_CELL).floor() as i32,
        (pos.y / HOTSPOT_CELL).floor() as i32,
        (pos.z / HOTSPOT_CELL).floor() as i32,
    )
}

fn cell_center(c: (i32, i32, i32)) -> Vec3 {
    Vec3::new(
        (c.0 as f32 + 0.5) * HOTSPOT_CELL,
        (c.1 as f32 + 0.5) * HOTSPOT_CELL,
        (c.2 as f32 + 0.5) * HOTSPOT_CELL,
    )
}

#[derive(Clone, Copy, Debug)]
struct EnemyMem {
    pos: Vec3,
    last_seen: f32,
}

#[derive(Clone, Copy, Default)]
struct Hotspot {
    count: u32,
    /// Time until which this cell is the pursued search target; unset until
    /// search() first selects it.
    pursued_until: Option<f32>,
}

#[derive(Default)]
pub struct Perception {
    enemies: HashMap<i32, EnemyMem>,
    sounds: Vec<(Vec3, f32)>,
    /// Sightings per grid cell: enemies keep revisiting some spots.
    hotspots: HashMap<(i32, i32, i32), Hotspot>,
}

impl Perception {
    /// Look for an enemy. Returns the best *currently visible* enemy and
    /// updates memory. Sensory profile widens the field of view.
    #[cfg(test)]
    pub fn see(
        &mut self,
        me: &Player,
        players: &[Player],
        profile: &Profile,
        now: f32,
        geo: &impl Geometry,
    ) -> Option<Player> {
        let best = self.scan(me, players, profile, now, geo);
        if let Some(e) = &best {
            self.commit(e, now);
        }
        best
    }

    /// Pure sight check: best *currently visible* enemy, memory untouched.
    /// The caller commits sightings via `commit` once they are actually
    /// delivered (perceptual latency), so search() never sees the future.
    pub fn scan(
        &mut self,
        me: &Player,
        players: &[Player],
        profile: &Profile,
        now: f32,
        geo: &impl Geometry,
    ) -> Option<Player> {
        let dir = forward(me.yaw);
        // senses 1..10 -> FOV half-angle from 22.5deg to 85deg (near 360 awareness).
        let half_fov = ((45.0 + (profile.senses as f32 - 1.0) * 125.0 / 9.0) / 2.0).to_radians();
        let cos_fov = half_fov.cos();
        let mut best: Option<(f32, Player)> = None;
        for p in players {
            if p.slot == me.slot || !p.alive || !hostile(me, p) {
                continue;
            }
            let to = p.eye - me.eye;
            let dist = to.length();
            if dist < 1.0 {
                continue;
            }
            let dot = to / dist;
            // Point-blank targets are seen regardless of facing.
            if dist > 80.0 && dir.dot(dot) < cos_fov {
                continue;
            }
            let t = geo.trace(me.eye, p.eye);
            // Clear line, or the ray ended on the target itself.
            if t.start_solid || (t.fraction < 1.0 && t.hit != p.slot) {
                continue;
            }
            // Priority: aiming at us first, then closeness. Health is hidden.
            let aimed_at_me = forward(p.yaw).dot(-dot) > 0.7;
            let score = if aimed_at_me { 1000.0 } else { 0.0 } - dist;
            let better = match &best {
                Some((s, _)) => score > *s,
                None => true,
            };
            if better {
                best = Some((score, *p));
            }
        }
        // Drop stale memories.
        self.enemies.retain(|_, m| now - m.last_seen <= MEMORY_TIME);
        best.map(|(_, p)| p)
    }

    /// Commit a sighted enemy to memory (search hotspots, last-seen).
    pub fn commit(&mut self, e: &Player, now: f32) {
        self.enemies.insert(
            e.slot,
            EnemyMem {
                pos: e.pos,
                last_seen: now,
            },
        );
        self.hotspots.entry(cell(e.pos)).or_default().count += 1;
    }

    /// Record a sound source position (footsteps, gunfire, etc.).
    pub fn hear(&mut self, pos: Vec3, now: f32) {
        self.sounds.push((pos, now));
        self.sounds.retain(|(_, t)| now - *t <= SOUND_QUEUE_TIME);
        if self.sounds.len() > 16 {
            self.sounds.drain(0..self.sounds.len() - 16);
        }
    }

    /// Where to investigate: freshest remembered enemy, else freshest sound,
    /// else the most revisited habit hotspot.
    pub fn search(&mut self, now: f32) -> Option<Vec3> {
        if let Some(pos) = self
            .enemies
            .values()
            .filter(|m| now - m.last_seen <= MEMORY_TIME)
            .max_by(|a, b| a.last_seen.total_cmp(&b.last_seen))
            .map(|m| m.pos)
        {
            return Some(pos);
        }
        if let Some(pos) = self
            .sounds
            .iter()
            .filter(|(_, t)| now - t <= SOUND_TIME)
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(p, _)| *p)
        {
            return Some(pos);
        }
        // Habit hotspot, but only while its finite pursuit window is open:
        // picking an unreachable cell center must end, not loop forever.
        // Closed windows are dropped so fresh sightings (HOTSPOT_MIN again)
        // can re-open the cell later.
        self.hotspots
            .retain(|_, h| !h.pursued_until.map_or(false, |t| t <= now));
        let pick = self
            .hotspots
            .iter()
            .filter(|(_, h)| h.count >= HOTSPOT_MIN && h.pursued_until.map_or(true, |t| t > now))
            .max_by_key(|(_, h)| h.count)
            .map(|(c, _)| *c);
        pick.map(|c| {
            // One search budget for the entire trail, not another chase per cell.
            if self.hotspots[&c].pursued_until.is_none() {
                for h in self.hotspots.values_mut() {
                    h.pursued_until.get_or_insert(now + HOTSPOT_PURSUIT);
                }
            }
            cell_center(c)
        })
    }

    /// Forget everything about one player slot (e.g. after its death).
    pub fn forget(&mut self, slot: i32) {
        self.enemies.remove(&slot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::Trace;

    /// Geometry stub: open world except an optional wall plane at x=W.
    struct StubGeo {
        wall_x: Option<f32>,
    }
    impl Default for StubGeo {
        fn default() -> Self {
            StubGeo { wall_x: None }
        }
    }
    impl Geometry for StubGeo {
        fn trace(&self, from: Vec3, to: Vec3) -> Trace {
            self.hull(from, to, false)
        }
        fn hull(&self, from: Vec3, to: Vec3, _duck: bool) -> Trace {
            let mut t = Trace::default();
            t.end = to;
            t.fraction = 1.0;
            if let Some(wx) = self.wall_x {
                let (x0, x1) = if from.x <= to.x {
                    (from.x, to.x)
                } else {
                    (to.x, from.x)
                };
                if wx > x0 && wx < x1 {
                    let f = (wx - from.x) / (to.x - from.x);
                    let y = from.y + (to.y - from.y) * f;
                    let z = from.z + (to.z - from.z) * f;
                    t.fraction = 0.5;
                    t.end = Vec3::new(wx, y, z);
                    t.hit = 1;
                }
            }
            t
        }
        fn hazardous(&self, _point: Vec3) -> bool {
            false
        }
    }

    fn me() -> Player {
        Player {
            slot: 1,
            pos: Vec3::ZERO,
            eye: Vec3::new(0.0, 0.0, 32.0),
            velocity: Vec3::ZERO,
            yaw: 0.0,
            health: 100.0,
            armor: 0.0,
            weapons: 0,
            active: 0,
            ammo: [0; 32],
            longjump: false,
            alive: true,
            grounded: true,
            water: 0,
            ladder: false,
            team: 0,
            ..Default::default()
        }
    }

    fn enemy(pos: Vec3, yaw: f32, team: i32) -> Player {
        Player {
            slot: 2,
            pos,
            eye: pos + Vec3::new(0.0, 0.0, 28.0),
            yaw,
            team,
            ..me()
        }
    }

    fn profile(senses: u8) -> Profile {
        Profile {
            name: "t".into(),
            model: "gordon".into(),
            aim: 5,
            aggression: 5,
            senses,
            chat: 5,
        }
    }

    #[test]
    fn sees_enemy_in_fov_with_clear_line() {
        let mut p = Perception::default();
        let e = enemy(Vec3::new(400.0, 0.0, 0.0), 0.0, 0);
        let seen = p.see(&me(), &[e], &profile(5), 1.0, &StubGeo::default());
        assert!(seen.is_some());
        assert_eq!(p.search(1.5), Some(Vec3::new(400.0, 0.0, 0.0)));
    }

    #[test]
    fn ignores_enemy_behind_for_low_senses() {
        let mut p = Perception::default();
        let e = enemy(Vec3::new(-400.0, 0.0, 0.0), 0.0, 0); // directly behind
        let seen = p.see(&me(), &[e], &profile(5), 1.0, &StubGeo::default());
        assert!(seen.is_none());
        assert_eq!(p.search(1.0), None);
    }

    #[test]
    fn high_senses_wider_fov() {
        // Even max senses must not see directly behind; the bonus is a wider FOV.
        let mut p = Perception::default();
        let behind = enemy(Vec3::new(-400.0, 0.0, 0.0), 0.0, 0);
        assert!(
            p.see(&me(), &[behind], &profile(10), 1.0, &StubGeo::default())
                .is_none()
        );
        // 60deg off-axis: inside the senses-10 half-FOV (~85deg), outside
        // the senses-5 one (~50deg) - high senses actually see more.
        let side = enemy(Vec3::new(200.0, 346.41, 0.0), 0.0, 0);
        assert!(
            p.see(&me(), &[side], &profile(10), 1.0, &StubGeo::default())
                .is_some()
        );
        let mut p5 = Perception::default();
        assert!(
            p5.see(&me(), &[side], &profile(5), 1.0, &StubGeo::default())
                .is_none()
        );
    }

    #[test]
    fn wall_blocks_vision() {
        let mut p = Perception::default();
        let e = enemy(Vec3::new(400.0, 0.0, 0.0), 0.0, 0);
        let geo = StubGeo {
            wall_x: Some(200.0),
        };
        assert!(p.see(&me(), &[e], &profile(5), 1.0, &geo).is_none());
    }

    #[test]
    fn ray_hitting_target_counts_as_visible() {
        let mut p = Perception::default();
        // Wall would block, but the trace ends on the enemy's own slot.
        let mut e = enemy(Vec3::new(400.0, 0.0, 0.0), 0.0, 0);
        e.slot = 1; // trace stub reports hit=1 on any block; slot match = visible
        let mut m = me();
        m.slot = 5;
        let geo = StubGeo {
            wall_x: Some(200.0),
        };
        assert!(p.see(&m, &[e], &profile(5), 1.0, &geo).is_some());
    }

    #[test]
    fn memory_decays_over_time() {
        let mut p = Perception::default();
        let e = enemy(Vec3::new(300.0, 0.0, 0.0), 0.0, 0);
        p.see(&me(), &[e], &profile(5), 0.0, &StubGeo::default());
        assert!(p.search(7.0).is_some());
        assert_eq!(p.search(9.0), None);
    }

    #[test]
    fn hear_then_search_sound() {
        let mut p = Perception::default();
        p.hear(Vec3::new(100.0, 50.0, 0.0), 2.0);
        assert_eq!(p.search(3.0), Some(Vec3::new(100.0, 50.0, 0.0)));
        assert_eq!(p.search(9.0), None); // expired
    }

    #[test]
    fn enemy_memory_beats_sound() {
        let mut p = Perception::default();
        let e = enemy(Vec3::new(300.0, 0.0, 0.0), 0.0, 0);
        p.see(&me(), &[e], &profile(5), 1.0, &StubGeo::default());
        p.hear(Vec3::new(50.0, 50.0, 0.0), 1.0);
        assert_eq!(p.search(1.5), Some(Vec3::new(300.0, 0.0, 0.0)));
    }

    #[test]
    fn hotspot_fallback_after_memory_and_sound_expire() {
        let mut p = Perception::default();
        let e = enemy(Vec3::new(300.0, 0.0, 0.0), 0.0, 0);
        // Three sightings in the same grid cell build a habit hotspot.
        for t in [0.0, 1.0, 2.0] {
            p.see(&me(), &[e], &profile(5), t, &StubGeo::default());
        }
        // After 8s the memory is stale: fall back to the habit hotspot.
        assert_eq!(
            p.search(11.0),
            Some(cell_center(cell(Vec3::new(300.0, 0.0, 0.0))))
        );
    }

    #[test]
    fn hotspot_pursuit_expires_and_never_returns_forever() {
        let mut p = Perception::default();
        let e = enemy(Vec3::new(300.0, 0.0, 0.0), 0.0, 0);
        for t in [0.0, 1.0, 2.0] {
            p.see(&me(), &[e], &profile(5), t, &StubGeo::default());
        }
        // Selected now: the pursuit window opens on first pick.
        assert!(p.search(11.0).is_some());
        // Still pursued inside the window.
        assert!(p.search(11.0 + HOTSPOT_PURSUIT / 2.0).is_some());
        // Past the deadline the cell center is dropped for good: it must not
        // come back without fresh sightings, even though the count is intact.
        assert_eq!(p.search(11.0 + HOTSPOT_PURSUIT + 0.1), None);
        assert_eq!(p.search(11.0 + HOTSPOT_PURSUIT + 2.0), None);
    }

    #[test]
    fn forget_clears_memory() {
        let mut p = Perception::default();
        let e = enemy(Vec3::new(300.0, 0.0, 0.0), 0.0, 0);
        p.see(&me(), &[e], &profile(5), 1.0, &StubGeo::default());
        p.forget(2);
        assert_eq!(p.search(1.5), None);
    }

    #[test]
    fn teammates_are_not_enemies_in_teamplay() {
        let mut p = Perception::default();
        let mate = enemy(Vec3::new(300.0, 0.0, 0.0), 0.0, 3);
        let mut m = me();
        m.team = 3;
        assert!(
            p.see(&m, &[mate], &profile(5), 1.0, &StubGeo::default())
                .is_none()
        );
        // Deathmatch (team 0): everyone is hostile.
        let mut m = me();
        m.team = 0;
        assert!(
            p.see(&m, &[mate], &profile(5), 1.0, &StubGeo::default())
                .is_some()
        );
    }
}
