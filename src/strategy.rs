//! Utility-driven goal selection with commitment (inertia), item knowledge,
//! respawn timers and hazard avoidance. Item positions are static map
//! knowledge; dynamic availability is only trusted when the item is in sight.
#![forbid(unsafe_code)]

use std::collections::HashMap;

use crate::world::{Geometry, Item, Player, Profile};
use glam::Vec3;

/// Commit to a chosen destination for at least this long (anti flip-flop).
const COMMIT_TIME: f32 = 4.0;
/// Health below this triggers a medkit run regardless of aggression.
const PANIC_HEALTH: f32 = 40.0;
/// Desired gauss engagement range.
const GAUSS_RANGE: f32 = 650.0;
/// Desired close-combat engagement range.
const CLOSE_RANGE: f32 = 220.0;
/// Range band around the desired distance where we hold ground.
const RANGE_TOLERANCE: f32 = 80.0;
/// Vertical offset for the "is this spot deadly overhead" check (crossfire).
const HAZARD_HEADROOM: f32 = 48.0;
/// Sidestep distance when a combat position is deadly.
const SIDESTEP: f32 = 120.0;
/// A health item this close, reachable and safe is worth topping up to 100 HP.
const QUICK_HEAL_RANGE: f32 = 350.0;
/// Bonus applied to a quick, safe heal.
const QUICK_HEAL_BONUS: f32 = 150.0;

/// GoldSrc weapon id / bit index for the gauss (bit index == weapon id) and
/// the per-weapon `ammo` slot index. Keep in sync with the ffi mapping.
const GAUSS_BIT: u32 = 9;
const GAUSS_AMMO_SLOT: usize = 9;
const GAUSS_LOW_AMMO: i32 = 10;

/// Seconds an item type stays gone after being picked up by someone.
fn respawn_time(classname: &str) -> f32 {
    match classname {
        "item_healthkit" => 20.0,
        "item_battery" => 30.0,
        "item_longjump" => f32::MAX, // once per round
        "weapon_gauss" => 30.0,
        _ => 15.0,
    }
}

fn gauss_owned(me: &Player) -> bool {
    me.weapons & (1 << GAUSS_BIT) != 0
}

fn is_health_item(classname: &str) -> bool {
    classname.starts_with("item_health") || classname.contains("healthcharger")
}

fn is_charger(classname: &str) -> bool {
    classname.contains("charger") || classname == "func_recharge"
}

/// Aggressive bots only start fetching when quite hurt.
fn health_seek_threshold(profile: &Profile) -> f32 {
    70.0 - profile.aggression as f32 * 2.5
}

fn profile_brave(profile: &Profile) -> bool {
    profile.aggression >= 7
}

/// A destination plus why we picked it (kept for inertia).
#[derive(Clone, Copy, PartialEq, Debug)]
enum Purpose {
    Item(i32),
    Combat,
    Investigate,
}

#[derive(Default)]
pub struct Strategy {
    goal: Option<Vec3>,
    purpose: Option<Purpose>,
    commit_until: f32,
    /// item id -> earliest time it may have respawned after being seen taken
    /// in line of sight. The only source of item-taken knowledge.
    next_ready: HashMap<i32, f32>,
}

/// A spot is deadly if the floor or standing headroom is hazardous.
fn spot_deadly(geo: &impl Geometry, pos: Vec3) -> bool {
    geo.hazardous(pos) || geo.hazardous(pos + Vec3::new(0.0, 0.0, HAZARD_HEADROOM))
}

impl Strategy {
    /// Pick a destination: fight, fetch (health/armor/ammo/longjump/gauss) or
    /// investigate. `None` means "nothing worth doing — rotate on your own".
    #[allow(clippy::too_many_arguments)]
    pub fn choose(
        &mut self,
        me: &Player,
        enemy: Option<&Player>,
        search: Option<Vec3>,
        items: &[Item],
        profile: &Profile,
        now: f32,
        geo: &impl Geometry,
    ) -> Option<Vec3> {
        // Observe item availability, but only for items in line of sight;
        // positions are static map knowledge, availability is not.
        for it in items {
            let los = geo.trace(me.eye, it.pos);
            if los.start_solid || los.fraction < 1.0 {
                continue;
            }
            if it.available {
                self.next_ready.remove(&it.id);
            } else if !self.next_ready.contains_key(&it.id) {
                self.next_ready
                    .insert(it.id, now + respawn_time(&it.classname));
            }
        }

        // 1. Combat movement outranks fetching unless we are badly hurt and
        //    not brave.
        if let Some(e) = enemy {
            let hurt = me.health + me.armor < PANIC_HEALTH;
            if !hurt || profile_brave(profile) {
                return Some(self.combat_goal(me, e, profile, now, geo));
            }
        }

        // 2. Fetch: urgent health first, then armor, then longjump/gauss/ammo.
        if let Some(dest) = self.fetch_goal(me, items, profile, now, geo) {
            return Some(dest);
        }

        // 3. Investigate last known enemy / sound position.
        if let Some(dest) = search {
            return Some(self.set_goal(dest, Purpose::Investigate, now));
        }

        // 4. Nothing: rotate.
        None
    }

    /// Apply commitment: keep an unchanged goal while the commit window lasts.
    fn set_goal(&mut self, dest: Vec3, purpose: Purpose, now: f32) -> Vec3 {
        if self.purpose != Some(purpose) || self.goal != Some(dest) || now >= self.commit_until {
            self.goal = Some(dest);
            self.purpose = Some(purpose);
            self.commit_until = now + COMMIT_TIME;
        }
        self.goal.unwrap()
    }

    /// Hold the preferred firing distance; sidestep if the spot is deadly.
    fn combat_goal(
        &mut self,
        me: &Player,
        e: &Player,
        profile: &Profile,
        now: f32,
        geo: &impl Geometry,
    ) -> Vec3 {
        let to = e.pos - me.pos;
        let dist = to.length().max(1.0);
        let dir = to / dist;
        let wants_gauss = gauss_owned(me) && profile.aim >= 5;
        let desired = if wants_gauss {
            GAUSS_RANGE
        } else {
            CLOSE_RANGE
        };
        let mut dest = if (dist - desired).abs() < RANGE_TOLERANCE {
            me.pos
        } else {
            me.pos + dir * (dist - desired)
        };
        if spot_deadly(geo, dest) {
            dest += Vec3::new(dir.y, -dir.x, 0.0) * SIDESTEP;
        }
        self.set_goal(dest, Purpose::Combat, now)
    }

    /// Best reachable fetch target, or None.
    fn fetch_goal(
        &mut self,
        me: &Player,
        items: &[Item],
        profile: &Profile,
        now: f32,
        geo: &impl Geometry,
    ) -> Option<Vec3> {
        // Health below 100 is always worth a look for a nearby safe kit;
        // below the aggression threshold any distance qualifies.
        let want_health = me.health < 100.0;
        let urgent_health = me.health < health_seek_threshold(profile);
        let want_armor = me.armor < 100.0;
        let want_gear =
            !me.longjump || !gauss_owned(me) || me.ammo[GAUSS_AMMO_SLOT] < GAUSS_LOW_AMMO;
        if !(want_health || want_armor || want_gear) {
            return None;
        }

        let mut best: Option<(f32, &Item)> = None;
        for it in items {
            let path = geo.hull(me.pos, it.pos, false);
            if path.start_solid {
                continue;
            }
            let dist = me.pos.distance(it.pos);
            let clear = path.fraction >= 1.0;
            let mut value = item_value(it, me, profile);
            if value <= 0.0 {
                continue;
            }
            // Quick heal: top up to 100 HP when the kit is close and safe.
            if is_health_item(&it.classname) && me.health < 100.0 {
                if !urgent_health
                    && !(dist < QUICK_HEAL_RANGE && clear && !spot_deadly(geo, it.pos))
                {
                    continue;
                }
                if dist < QUICK_HEAL_RANGE && clear && !spot_deadly(geo, it.pos) {
                    value += QUICK_HEAL_BONUS;
                }
            } else if is_health_item(&it.classname) {
                continue; // already at 100 HP
            }
            // Skip chargers whose wall is currently deadly (crossfire / lava).
            if is_charger(&it.classname) && spot_deadly(geo, it.pos) {
                continue;
            }
            // Taken knowledge comes only from our own LOS observations.
            if now < self.next_ready.get(&it.id).copied().unwrap_or(0.0) {
                continue;
            }
            // A blocked or hazardous approach makes it a bad deal.
            let score = value / (1.0 + dist * 0.01) - if clear { 0.0 } else { 20.0 };
            if best.map_or(true, |(s, _)| s < score) {
                best = Some((score, it));
            }
        }
        let (_, it) = best?;
        if spot_deadly(geo, it.pos) {
            return None;
        }
        Some(self.set_goal(it.pos, Purpose::Item(it.id), now))
    }
}

/// How much we want this item right now (0 = not at all).
fn item_value(it: &Item, me: &Player, profile: &Profile) -> f32 {
    let hp_missing = (100.0 - me.health).max(0.0);
    let armor_missing = (100.0 - me.armor).max(0.0);
    let gauss_owned = gauss_owned(me);
    match it.classname.as_str() {
        "item_healthkit" | "item_healthcharger" | "func_healthcharger" => {
            if me.health >= 100.0 {
                0.0
            } else {
                hp_missing * 1.5
            }
        }
        "item_battery" | "func_recharge" | "item_wallbattery" => {
            if me.armor >= 100.0 {
                0.0
            } else {
                armor_missing
            }
        }
        "item_longjump" => {
            if me.longjump {
                0.0
            } else {
                120.0
            }
        }
        "weapon_gauss" => {
            if gauss_owned {
                0.0
            } else {
                // Strong preference for the gauss, louder for accurate players.
                100.0 + profile.aim as f32 * 5.0
            }
        }
        "ammo_gaussclip" if gauss_owned => {
            let missing = (GAUSS_LOW_AMMO - me.ammo[GAUSS_AMMO_SLOT]).max(0);
            missing as f32 * 8.0
        }
        _ => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::Trace;

    /// Geometry stub: open world, optional wall plane at x=W, optional hazard.
    struct StubGeo {
        wall_x: Option<f32>,
        hazard: Option<Vec3>,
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
                    t.fraction = 0.5;
                    t.end = Vec3::new(wx, 0.0, 0.0);
                    t.hit = 1;
                }
            }
            t
        }
        fn hazardous(&self, point: Vec3) -> bool {
            self.hazard.map_or(false, |h| (h - point).length() < 32.0)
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

    fn profile() -> Profile {
        Profile {
            name: "t".into(),
            model: "gordon".into(),
            aim: 5,
            aggression: 5,
            senses: 5,
            chat: 5,
        }
    }

    fn item(id: i32, classname: &str, pos: Vec3, available: bool) -> Item {
        Item {
            id,
            pos,
            classname: classname.into(),
            available,
        }
    }

    fn open() -> StubGeo {
        StubGeo {
            wall_x: None,
            hazard: None,
        }
    }

    fn enemy_at(pos: Vec3) -> Player {
        Player {
            slot: 9,
            pos,
            eye: pos + Vec3::new(0.0, 0.0, 28.0),
            ..me()
        }
    }

    #[test]
    fn fetches_medkit_when_hurt() {
        let mut s = Strategy::default();
        let mut m = me();
        m.health = 50.0;
        let items = [item(1, "item_healthkit", Vec3::new(200.0, 0.0, 0.0), true)];
        let dest = s
            .choose(&m, None, None, &items, &profile(), 1.0, &open())
            .unwrap();
        assert_eq!(dest, Vec3::new(200.0, 0.0, 0.0));
    }

    #[test]
    fn tops_up_to_100_hp_when_medkit_close_and_safe() {
        let mut s = Strategy::default();
        let mut m = me();
        m.health = 80.0; // above the aggression threshold
        let items = [item(1, "item_healthkit", Vec3::new(200.0, 0.0, 0.0), true)];
        assert!(
            s.choose(&m, None, None, &items, &profile(), 1.0, &open())
                .is_some()
        );
        // Far and blocked: no quick heal, no urgency -> ignore.
        let geo = StubGeo {
            wall_x: Some(100.0),
            hazard: None,
        };
        assert!(
            s.choose(&m, None, None, &items, &profile(), 1.0, &geo)
                .is_none()
        );
        // At full HP nothing is wanted.
        m.health = 100.0;
        assert!(
            s.choose(&m, None, None, &items, &profile(), 1.0, &open())
                .is_none()
        );
    }

    #[test]
    fn ignores_medkit_when_healthy_and_no_gear_wanted() {
        let mut s = Strategy::default();
        let mut m = me();
        m.health = 100.0;
        m.armor = 100.0;
        m.longjump = true;
        m.weapons = 1 << GAUSS_BIT;
        m.ammo[GAUSS_AMMO_SLOT] = 50;
        let items = [item(1, "item_healthkit", Vec3::new(200.0, 0.0, 0.0), true)];
        assert!(
            s.choose(&m, None, None, &items, &profile(), 1.0, &open())
                .is_none()
        );
    }

    #[test]
    fn tops_up_armor_to_100() {
        let mut s = Strategy::default();
        let mut m = me();
        m.health = 100.0;
        m.armor = 60.0;
        let items = [item(2, "item_battery", Vec3::new(-300.0, 100.0, 0.0), true)];
        assert!(
            s.choose(&m, None, None, &items, &profile(), 1.0, &open())
                .is_some()
        );
        // Full: nothing wanted.
        m.armor = 100.0;
        assert!(
            s.choose(&m, None, None, &items, &profile(), 1.0, &open())
                .is_none()
        );
    }

    #[test]
    fn prefers_longjump_and_gauss() {
        let mut s = Strategy::default();
        // Equal distances: the gauss's higher base utility wins.
        let items = [
            item(3, "item_longjump", Vec3::new(-200.0, 0.0, 0.0), true),
            item(4, "weapon_gauss", Vec3::new(200.0, 0.0, 0.0), true),
        ];
        let dest = s
            .choose(&me(), None, None, &items, &profile(), 1.0, &open())
            .unwrap();
        assert_eq!(
            dest,
            Vec3::new(200.0, 0.0, 0.0),
            "gauss beats longjump on utility"
        );
        // Without a gauss item around, the longjump is still worth a trip.
        let items = [item(3, "item_longjump", Vec3::new(-200.0, 0.0, 0.0), true)];
        let dest = s
            .choose(&me(), None, None, &items, &profile(), 1.0, &open())
            .unwrap();
        assert_eq!(dest, Vec3::new(-200.0, 0.0, 0.0));
    }

    #[test]
    fn seeks_gauss_ammo_when_low() {
        let mut s = Strategy::default();
        let mut m = me();
        m.weapons = 1 << GAUSS_BIT;
        m.ammo[GAUSS_AMMO_SLOT] = 4;
        let items = [item(8, "ammo_gaussclip", Vec3::new(300.0, 0.0, 0.0), true)];
        assert!(
            s.choose(&m, None, None, &items, &profile(), 1.0, &open())
                .is_some()
        );
        // Plenty of ammo: not interesting.
        m.ammo[GAUSS_AMMO_SLOT] = 50;
        assert!(
            s.choose(&m, None, None, &items, &profile(), 1.0, &open())
                .is_none()
        );
    }

    #[test]
    fn skips_taken_item_until_respawn_timer() {
        let mut s = Strategy::default();
        let mut m = me();
        m.health = 50.0;
        let taken = [item(5, "item_healthkit", Vec3::new(200.0, 0.0, 0.0), false)];
        // Seen taken in LOS at t=1: not ready before 21s.
        assert!(
            s.choose(&m, None, None, &taken, &profile(), 1.0, &open())
                .is_none()
        );
        let available = [item(5, "item_healthkit", Vec3::new(200.0, 0.0, 0.0), true)];
        assert!(
            s.choose(&m, None, None, &available, &profile(), 22.0, &open())
                .is_some()
        );
    }

    #[test]
    fn hidden_taken_item_still_attracts() {
        let mut s = Strategy::default();
        let mut m = me();
        m.health = 50.0;
        // Taken item behind a wall: availability not observable, assume there.
        let geo = StubGeo {
            wall_x: Some(100.0),
            hazard: None,
        };
        let items = [item(5, "item_healthkit", Vec3::new(200.0, 0.0, 0.0), false)];
        assert!(
            s.choose(&m, None, None, &items, &profile(), 1.0, &geo)
                .is_some()
        );
    }

    #[test]
    fn refuses_medkit_in_hazard() {
        let mut s = Strategy::default();
        let mut m = me();
        m.health = 50.0;
        let items = [item(6, "item_healthkit", Vec3::new(200.0, 0.0, 0.0), true)];
        let geo = StubGeo {
            wall_x: None,
            hazard: Some(Vec3::new(200.0, 0.0, 0.0)),
        };
        assert!(
            s.choose(&m, None, None, &items, &profile(), 1.0, &geo)
                .is_none()
        );
    }

    #[test]
    fn fights_at_range_with_gauss() {
        let mut s = Strategy::default();
        let mut m = me();
        m.weapons = 1 << GAUSS_BIT;
        let e = enemy_at(Vec3::new(900.0, 0.0, 0.0));
        let dest = s
            .choose(&m, Some(&e), None, &[], &profile(), 1.0, &open())
            .unwrap();
        // Hold back around the desired gauss range instead of closing in:
        // from x=0 toward an enemy at 900 the gap is 650 at x=250.
        assert!(dest.distance(Vec3::new(250.0, 0.0, 0.0)) < 1.0);
    }

    #[test]
    fn closes_distance_without_gauss() {
        let mut s = Strategy::default();
        let e = enemy_at(Vec3::new(900.0, 0.0, 0.0));
        let dest = s
            .choose(&me(), Some(&e), None, &[], &profile(), 1.0, &open())
            .unwrap();
        // Close range 220: gap of 220 to the enemy at 900 means x=680.
        assert!(dest.distance(Vec3::new(680.0, 0.0, 0.0)) < 1.0);
    }

    #[test]
    fn wounded_cautious_bot_retreats_to_medkit_instead_of_fighting() {
        let mut s = Strategy::default();
        let mut m = me();
        m.health = 30.0;
        m.armor = 0.0;
        let mut prof = profile();
        prof.aggression = 2;
        let items = [item(7, "item_healthkit", Vec3::new(-500.0, 0.0, 0.0), true)];
        let dest = s
            .choose(
                &m,
                Some(&enemy_at(Vec3::new(500.0, 0.0, 0.0))),
                None,
                &items,
                &prof,
                1.0,
                &open(),
            )
            .unwrap();
        assert_eq!(dest, Vec3::new(-500.0, 0.0, 0.0));
    }
}
