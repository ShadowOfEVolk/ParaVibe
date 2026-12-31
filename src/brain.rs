//! Bot brain: the per-bot integrator tying perception, strategy, navigation,
//! combat and movement into one `Action` per frame.
//!
//! Owns the frame cadence: vision/strategy run on coarse timers, steering and
//! combat run every frame. Hidden enemies never leak into aiming — combat only
//! receives coordinates captured on frames where the enemy was actually visible.

#![forbid(unsafe_code)]

use crate::combat::{self, Ammo, Combat, Target};
use crate::movement::{Input as MoveInput, Motion, Movement};
use crate::navigation::{Graph, Route};
use crate::perception::Perception;
use crate::strategy::Strategy;
use crate::world::{Action, Geometry, Item, Player, Profile};

/// GoldSrc IN_USE bit (client.h); chargers are activated with it.
const IN_USE: u16 = 1 << 5;
/// HLSDK weapon id and bit convention (bit = 1 << id); ammo slot == id.
const WID_GAUSS: u8 = 9;
const GAUSS_AMMO_SLOT: usize = 9;
/// MP5 grenades live in this ammo slot (feeds Ammo.secondary).
const AR_GRENADE_SLOT: usize = 0;
/// Vision + node observation cadence (seconds).
const PERCEPTION_DT: f32 = 0.1;
/// Goal re-selection cadence (seconds).
const STRATEGY_DT: f32 = 0.4;
/// Combat keeps last-seen tracking this long after vision ran.
const COMBAT_MEMORY: f32 = 2.0;
/// Stand this close to a charger to start recharging.
const CHARGER_REACH: f32 = 72.0;

/// All fourteen HLDM weapons: (weapon id, classname, magazine size; -1 = none).
/// Id 5 (chaingun) is reserved and never spawned.
const STOCK_GUNS: [(u8, &'static str, i32); 14] = [
    (1, "weapon_crowbar", -1),
    (2, "weapon_9mmhandgun", 17),
    (3, "weapon_357", 6),
    (4, "weapon_9mmAR", 50),
    (6, "weapon_crossbow", 5),
    (7, "weapon_shotgun", 8),
    (8, "weapon_rpg", 1),
    (9, "weapon_gauss", -1),
    (10, "weapon_egon", -1),
    (11, "weapon_hornetgun", -1),
    (12, "weapon_handgrenade", -1),
    (13, "weapon_tripmine", -1),
    (14, "weapon_satchel", -1),
    (15, "weapon_snark", -1),
];

fn weapon_name(active: u8) -> &'static str {
    STOCK_GUNS
        .iter()
        .find(|(id, _, _)| *id == active)
        .map_or("weapon_crowbar", |(_, n, _)| n)
}

fn is_charger(classname: &str) -> bool {
    classname.contains("charger") || classname == "func_recharge"
}
/// Ammo snapshot of every carried stock gun for combat (reused buffer, no per-frame alloc).
fn fill_ammo(me: &Player, out: &mut Vec<Ammo>) {
    for &(id, name, mag) in &STOCK_GUNS {
        if me.weapons & (1 << id) != 0 {
            let clip = if mag > 0 { me.clip } else { -1 };
            let secondary = if id == 4 { me.ammo[AR_GRENADE_SLOT] } else { 0 };
            out.push(Ammo {
                classname: name,
                clip,
                reserve: me.ammo[id as usize],
                secondary,
            });
        }
    }
}

/// Direction -> GoldSrc view angles (pitch, yaw), pitch negative looking up.
fn angles_from_dir(dir: Vec3) -> Vec2 {
    let len = dir.length();
    if len < 1e-6 {
        return Vec2::ZERO;
    }
    let d = dir / len;
    Vec2::new((-d.z).asin().to_degrees(), d.y.atan2(d.x).to_degrees())
}

use glam::{Vec2, Vec3};

/// Everything one bot decides, per frame.
pub struct Brain {
    perception: Perception,
    strategy: Strategy,
    route: Route,
    combat: Combat,
    movement: Movement,
    last_percept: f32,
    last_strategy: f32,
    /// Most recently *visible* enemy; consumed by the next combat step.
    visible: Option<Player>,
    /// Last known enemy (kept across the strategy interval for goal choice).
    enemy: Option<Player>,
    /// Sight state at the previous strategy tick, to force re-planning.
    had_sight: bool,
    /// Last time any enemy was visible (for combat engagement window).
    last_seen_at: f32,
    goal: Option<Vec3>,
    /// Charger we are heading to / recharging at: item id + position.
    charger: Option<(i32, Vec3)>,
    /// Reused per-frame ammo buffer: capacity persists, zero allocs steady-state.
    ammo_buf: Vec<Ammo>,
}

impl Default for Brain {
    fn default() -> Self {
        Self {
            perception: Perception::default(),
            strategy: Strategy::default(),
            route: Route::default(),
            combat: Combat::default(),
            movement: Movement::default(),
            last_percept: f32::NEG_INFINITY,
            last_strategy: f32::NEG_INFINITY,
            visible: None,
            enemy: None,
            had_sight: false,
            last_seen_at: f32::NEG_INFINITY,
            goal: None,
            charger: None,
            ammo_buf: Vec::with_capacity(9),
        }
    }
}

impl Brain {
    /// Sound stimulus (footsteps, gunfire) — forwarded to perception.
    pub fn hear(&mut self, pos: Vec3, now: f32) {
        self.perception.hear(pos, now);
    }

    /// A player slot died / disconnected / respawned elsewhere. The caller
    /// also calls `graph.forget(slot)` — the brain does not own the graph.
    pub fn forget(&mut self, slot: i32) {
        self.perception.forget(slot);
        if self.enemy.map_or(false, |e| e.slot == slot) {
            self.enemy = None;
            self.visible = None;
        }
    }

    /// Feedback that our last shot connected (gauss hit memory).
    pub fn confirm_hit(&mut self, now: f32) {
        self.combat.confirm_hit(now);
    }

    /// One bot frame.
    #[allow(clippy::too_many_arguments)]
    pub fn tick(
        &mut self,
        me: &Player,
        players: &[Player],
        items: &[Item],
        profile: &Profile,
        graph: &mut Graph,
        now: f32,
        dt: f32,
        geo: &impl Geometry,
    ) -> Action {
        // Dead: emit a neutral frame and reset per-life state for respawn.
        if !me.alive {
            self.visible = None;
            self.enemy = None;
            self.had_sight = false;
            self.last_seen_at = f32::NEG_INFINITY;
            self.goal = None;
            self.charger = None;
            self.last_percept = f32::NEG_INFINITY;
            self.last_strategy = f32::NEG_INFINITY;
            return Action::default();
        }

        // ---- vision + graph observation, on the perception cadence ----
        let perceived = now - self.last_percept >= PERCEPTION_DT;
        if perceived {
            self.last_percept = now;
            // graph.observe(self) is ServerRuntime's job; the brain only reads.
            self.visible = self.perception.see(me, players, profile, now, geo);
            if self.visible.is_some() {
                self.last_seen_at = now;
                self.enemy = self.visible;
            }
        }

        // ---- goal selection, on the strategy cadence (or when sight changes) ----
        let engaged = now - self.last_seen_at <= COMBAT_MEMORY;
        let sight_changed = self.visible.is_some() != self.had_sight;
        if now - self.last_strategy >= STRATEGY_DT || sight_changed {
            self.last_strategy = now;
            self.had_sight = self.visible.is_some();
            let search = self.perception.search(now);
            self.goal =
                self.strategy
                    .choose(me, self.enemy.as_ref(), search, items, profile, now, geo);
            // Remember a charger goal so we can face it and press IN_USE.
            self.charger = self
                .goal
                .and_then(|g| {
                    items.iter().find(|it| {
                        it.available && is_charger(&it.classname) && it.pos.distance(g) < 24.0
                    })
                })
                .map(|it| (it.id, it.pos));
        }

        // ---- charger: stand still, face it, hold IN_USE until topped up ----
        // Never while an enemy is visible: fighting outranks recharging.
        if let Some((id, cpos)) = self.charger.filter(|_| self.visible.is_none()) {
            let still_there = items
                .iter()
                .any(|it| it.id == id && it.available && is_charger(&it.classname));
            let wants_charge = me.health < 100.0 || me.armor < 100.0;
            if still_there && wants_charge && me.pos.distance(cpos) <= CHARGER_REACH {
                let mut a = Action::default();
                let ang = angles_from_dir(cpos + Vec3::Z * 16.0 - me.eye);
                a.angles = Vec3::new(ang.x, ang.y, 0.0);
                a.buttons = IN_USE;
                return a;
            }
        }

        // ---- steering every frame ----
        let dest = self
            .route
            .steer(graph, me.pos, self.goal, me.longjump, now, geo);

        // ---- movement (before combat: combat needs this tick's jump verdict) ----
        // RunPlayerMove applies forwardmove/sidemove along the angles sent
        // with this command, so decompose in that frame, not the stale one:
        // decomposing in me.yaw while emitting a new yaw would rotate the
        // input by the yaw error (perpendicular travel mid-turn).
        let face_yaw = if engaged {
            me.yaw
        } else {
            let d = dest - me.pos;
            if Vec3::new(d.x, d.y, 0.0).length() > 16.0 {
                angles_from_dir(d).y
            } else {
                me.yaw
            }
        };
        let motion = if me.water > 0 {
            self.swim(me, dest)
        } else {
            let input = MoveInput {
                pos: me.pos,
                velocity: me.velocity,
                yaw: face_yaw,
                destination: dest,
                max_speed: if me.max_speed > 1.0 {
                    me.max_speed
                } else {
                    320.0
                },
                dt,
                on_ground: me.grounded,
                ducked: me.ducked,
                on_ladder: me.ladder,
                threat: engaged.then(|| self.enemy.map_or(me.pos, |e| e.pos)),
                gauss_ready: self.gauss_ready(me),
                longjump: me.longjump,
            };
            self.movement.step(&input, geo)
        };
        // Gauss jump, gauss in hand (active==9): every aim frame faces the
        // floor point, fire bits are exclusively the brain's, IN_ATTACK is
        // never sent, IN_ATTACK2 is held through the charge and dropped on
        // the IN_JUMP release frame (the engine fires the released shot).
        let fire_bits = crate::combat::IN_ATTACK | crate::combat::IN_ATTACK2;
        let gauss_jump = me.active == WID_GAUSS && motion.aim.is_some();

        // Hold the target between perception ticks only while a beam from our
        // eye to the enemy's LAST SEEN point is clear; the stored coordinates
        // are never refreshed, so a moved-away or hidden enemy drops out
        // BEFORE combat can consume the stale snapshot.
        if self.visible.is_some() {
            if self.los_holds(me, geo) {
                self.last_seen_at = now;
            } else {
                self.visible = None;
            }
        }

        // ---- combat every frame; target persists while the LOS holds ----
        let target = self.visible.map(|e| Target {
            entity: e.slot,
            origin: e.eye,
            velocity: e.velocity,
        });
        self.ammo_buf.clear();
        fill_ammo(me, &mut self.ammo_buf);
        let atk = self.combat.step(
            combat::Input {
                now,
                eye: me.eye,
                angles: Vec2::new(me.pitch, me.yaw),
                velocity: me.velocity,
                weapon: weapon_name(me.active),
                cells: me.ammo[GAUSS_AMMO_SLOT] as f32,
                has_gauss: me.weapons & (1 << WID_GAUSS) != 0,
                ammo: &self.ammo_buf,
                target,
            },
            profile,
            geo,
        );

        // ---- assemble the action ----
        let mut a = Action::default();
        a.angles = if engaged {
            Vec3::new(atk.angles.x, atk.angles.y, 0.0)
        } else {
            // Nobody in sight: face where we actually walk; a standing bot
            // keeps a neutral view instead of staring at roam waypoints.
            let v = Vec3::new(me.velocity.x, me.velocity.y, 0.0);
            if v.length_squared() > 100.0 || face_yaw != me.yaw {
                let ang = angles_from_dir(dest - me.eye);
                Vec3::new(ang.x, ang.y, 0.0)
            } else {
                Vec3::ZERO
            }
        };
        a.forward = motion.forward;
        a.side = motion.side;
        a.up = motion.up;
        a.buttons = motion.buttons | atk.buttons;
        a.selection = atk.selection;
        if gauss_jump {
            let point = motion.aim.unwrap();
            let ang = angles_from_dir(point - me.eye);
            a.angles = Vec3::new(ang.x, ang.y, 0.0);
            a.buttons &= !fire_bits;
            a.buttons |= if motion.buttons & crate::movement::IN_JUMP != 0 {
                0 // release frame: both fire bits clear
            } else {
                crate::combat::IN_ATTACK2 // charge frames
            };
            a.selection = None;
        }
        a
    }

    fn gauss_ready(&self, me: &Player) -> bool {
        me.weapons & (1 << WID_GAUSS) != 0 && me.ammo[GAUSS_AMMO_SLOT] >= 10
    }

    /// True while a beam from our eye to the enemy's LAST SEEN point is clear.
    /// Never refreshes the stored position: a moved-away enemy drops out.
    fn los_holds(&self, me: &Player, geo: &impl Geometry) -> bool {
        let Some(v) = &self.visible else { return false };
        let t = geo.trace(me.eye, v.eye);
        t.fraction >= 1.0 || t.hit == v.slot
    }

    /// Swimming: steer in 3D with up-move; jump when surfacing toward a ledge.
    fn swim(&mut self, me: &Player, dest: Vec3) -> Motion {
        let mut m = Motion::default();
        let to = dest - me.pos;
        let flat = Vec3::new(to.x, to.y, 0.0);
        let dist = flat.length();
        let dir = if dist > 1e-3 { flat / dist } else { Vec3::ZERO };
        let (sin, cos) = me.yaw.to_radians().sin_cos();
        let fw = Vec3::new(cos, sin, 0.0);
        let rt = Vec3::new(sin, -cos, 0.0);
        let speed = if me.max_speed > 1.0 {
            me.max_speed
        } else {
            320.0
        };
        m.forward = dir.dot(fw) * speed;
        m.side = dir.dot(rt) * speed;
        m.up = if to.z > 8.0 {
            speed
        } else if to.z < -8.0 {
            -speed
        } else {
            0.0
        };
        // At the surface heading up: jump to climb out onto the ledge.
        if me.water < 3 && to.z > 24.0 && dist < 96.0 {
            m.buttons |= crate::movement::IN_JUMP;
        }
        m
    }
}

#[cfg(test)]
#[path = "simulation.rs"]
mod simulation;
