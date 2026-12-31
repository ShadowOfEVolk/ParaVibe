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
/// Max view turn rate outside combat (deg/s): a bit of aim inertia so the
/// bot doesn't snap 180° when a goal flips behind it.
const TURN_RATE: f32 = 540.0;
/// Forward speed is throttled to zero while our view is this far off the
/// travel direction (cos threshold); we turn first, then run.
const FACE_ALIGN: f32 = 0.2;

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
    /// Sight state at the previous strategy tick, to force re-planning.
    had_sight: bool,
    /// Last time any enemy was visible (for combat engagement window).
    last_seen_at: f32,
    goal: Option<Vec3>,
    /// Charger we are heading to / recharging at: item id + position.
    charger: Option<(i32, Vec3)>,
    /// Reused per-frame ammo buffer: capacity persists, zero allocs steady-state.
    ammo_buf: Vec<Ammo>,
    /// View center while holding a learned firing position (NaN = not holding).
    scan_center: f32,
    /// Death latch: per-life reset runs once per death, not every dead frame.
    life_dead: bool,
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
            had_sight: false,
            last_seen_at: f32::NEG_INFINITY,
            goal: None,
            charger: None,
            ammo_buf: Vec::with_capacity(9),
            scan_center: f32::NAN,
            life_dead: false,
        }
    }
}

impl Brain {
    /// Sound stimulus (footsteps, gunfire) — forwarded to perception.
    pub fn hear(&mut self, pos: Vec3, now: f32) {
        self.perception.hear(pos, now);
    }

    /// Learned experience (read-only): firing positions, danger, visits.
    pub(crate) fn experience(&self) -> &crate::experience::Experience {
        &self.strategy.experience
    }

    /// Learned experience (mutable): the server feeds kills/hurts/visits.
    pub(crate) fn experience_mut(&mut self) -> &mut crate::experience::Experience {
        &mut self.strategy.experience
    }

    /// Current strategy intent (e.g. "position", "explore", "fetch").
    pub(crate) fn intent(&self) -> &'static str {
        self.strategy.intent()
    }

    /// Per-life reset on death: everything transient goes — perception,
    /// combat memory, movement/route state, strategy goals and commitments —
    /// while the learned Experience is carried over. Swaps in fresh
    /// subsystems instead of clearing field by field; `ammo_buf` (the only
    /// heap allocation) is kept, so a dead frame costs no allocation.
    pub(crate) fn reset_life(&mut self) {
        let mut fresh = Strategy::default();
        std::mem::swap(&mut fresh.experience, &mut self.strategy.experience);
        self.strategy = fresh;
        self.perception = Perception::default();
        self.route = Route::default();
        self.combat = Combat::default();
        self.movement = Movement::default();
        self.visible = None;
        self.had_sight = false;
        self.last_seen_at = f32::NEG_INFINITY;
        self.goal = None;
        self.charger = None;
        self.last_percept = f32::NEG_INFINITY;
        self.last_strategy = f32::NEG_INFINITY;
        self.scan_center = f32::NAN;
        self.life_dead = false;
    }

    /// A player slot died / disconnected / respawned elsewhere. The caller
    /// also calls `graph.forget(slot)` — the brain does not own the graph.
    pub fn forget(&mut self, slot: i32) {
        self.perception.forget(slot);
        if self.visible.map_or(false, |e| e.slot == slot) {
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
        // Dead: emit a neutral frame; the per-life reset runs once per death.
        if !me.alive {
            if !self.life_dead {
                self.reset_life();
                self.life_dead = true;
            }
            return Action::default();
        }

        // ---- vision + graph observation, on the perception cadence ----
        let perceived = now - self.last_percept >= PERCEPTION_DT;
        if perceived {
            self.last_percept = now;
            // graph.observe(self) is ServerRuntime's job; the brain only reads.
            self.visible = self.perception.see(me, players, profile, now, geo);
            // Grounded feet points only: experience never sees eyes or
            // interpolated positions, and a feet point only exists on the
            // ground — skip mid-air/interp frames entirely.
            if me.grounded {
                self.strategy
                    .experience
                    .visit(me.pos, self.visible.is_some(), now);
                if let Some(e) = &self.visible {
                    self.strategy.experience.sight(me.pos, e.pos, now);
                }
            }
            if self.visible.is_some() {
                self.last_seen_at = now;
            }
        }

        // ---- goal selection, on the strategy cadence (or when sight changes) ----
        let engaged = now - self.last_seen_at <= COMBAT_MEMORY;
        let sight_changed = self.visible.is_some() != self.had_sight;
        if now - self.last_strategy >= STRATEGY_DT || sight_changed {
            self.last_strategy = now;
            self.had_sight = self.visible.is_some();
            let search = self.perception.search(now);
            // Only a currently visible enemy drives the combat goal; the
            // stale last-seen position lives on as investigation, never as
            // combat-dodge circling or a movement threat.
            self.goal =
                self.strategy
                    .choose(me, self.visible.as_ref(), search, items, profile, now, geo);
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

        // ---- steering every frame (personal danger lowers bad edges) ----
        let dest = self.route.steer_with_experience(
            graph,
            me.pos,
            self.goal,
            me.longjump,
            now,
            geo,
            &self.strategy.experience,
        );

        // ---- combat: only the visible target feeds it ----
        // RunPlayerMove applies forwardmove/sidemove along the angles sent
        // with this command. While engaged that is atk.angles.y, not me.yaw:
        // decomposing in me.yaw while emitting the combat yaw would rotate
        // the input by the yaw error (perpendicular travel = orbiting).
        if self.visible.is_some() {
            if self.los_holds(me, geo) {
                self.last_seen_at = now;
            } else {
                self.visible = None;
            }
        }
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

        // ---- movement ----
        // Holding a learned firing position: stand and scan the view around
        // the arrival heading until the strategy drops the goal. No jumping,
        // no re-pathing — just a slow natural look-around.
        let holding = !engaged
            && self.intent() == "position"
            && self.goal.map_or(false, |g| me.pos.distance(g) < 48.0);
        if holding {
            if self.scan_center.is_nan() {
                self.scan_center = me.yaw;
            }
        } else {
            self.scan_center = f32::NAN;
        }
        let desired_yaw = if engaged {
            atk.angles.y
        } else if holding {
            // Prefer the direction of the last observed traffic sector:
            // look toward it (view only — never aim or fire through cover;
            // combat still overrides when someone is actually visible).
            // No known sector: scan around the entry heading.
            // The watch direction is the sector's *center*, not a fixed
            // azimuth: keep the sine sweep so the view keeps moving.
            let center = match self.strategy.experience.watch_target(me.pos) {
                Some(p) => angles_from_dir(Vec3::new(p.x - me.pos.x, p.y - me.pos.y, 0.0)).y,
                None => self.scan_center,
            };
            center + 70.0 * (now * 0.45).sin()
        } else {
            let d = dest - me.pos;
            if Vec3::new(d.x, d.y, 0.0).length() > 16.0 {
                angles_from_dir(d).y
            } else {
                me.yaw
            }
        };
        // Smooth dt-limited turn outside combat (wrap-aware ±180°). Combat
        // and ladders keep the exact yaw: aim and ladder grabs can't wait.
        let face_yaw = if engaged || me.ladder {
            desired_yaw
        } else {
            let err = (desired_yaw - me.yaw + 180.0).rem_euclid(360.0) - 180.0;
            let max = TURN_RATE * dt;
            me.yaw + err.clamp(-max, max)
        };
        let motion = if holding {
            // Holding the spot: neutral movement, no step commands, no jumps.
            Motion::default()
        } else if me.water > 0 {
            self.swim(me, dest, face_yaw)
        } else {
            let input = MoveInput {
                pos: me.pos,
                velocity: me.velocity,
                // Smoothed view yaw: movement decomposes along it, so a
                // half-turned bot walks where it looks, not straight at a
                // goal behind its back.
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
                threat: self.visible.as_ref().map(|e| e.pos),
                gauss_ready: self.gauss_ready(me),
                longjump: me.longjump,
            };
            let mut m = self.movement.step(&input, geo);
            // Facing away from the travel direction: throttle forward speed
            // so the turn happens before the run (no sprinting backwards).
            if !engaged && !me.ladder {
                let to = dest - me.pos;
                if Vec3::new(to.x, to.y, 0.0).length() > 16.0 {
                    let to_yaw = angles_from_dir(to).y;
                    let err = (to_yaw - face_yaw + 180.0).rem_euclid(360.0) - 180.0;
                    let align = err.to_radians().cos();
                    // Past 90° the strafe points backwards through the rotation
                    // too: scale it by the same factor. Leave jump/aim frames
                    // (gauss jump, ledge hops) untouched.
                    if align < FACE_ALIGN
                        && m.aim.is_none()
                        && m.buttons & crate::movement::IN_JUMP == 0
                    {
                        let scale = (align.max(0.0) / FACE_ALIGN).min(1.0);
                        m.forward *= scale;
                        m.side *= scale;
                    }
                    // Past ~55° off the view the strafe would bend the walk
                    // more than 60° away from where we look: cap it so the
                    // path never drifts beyond the view.
                    if align < 0.55 && m.forward > 0.0 {
                        let cap = m.forward * 1.4;
                        m.side = m.side.clamp(-cap, cap);
                    }
                }
            }
            m
        };
        // Gauss jump, gauss in hand (active==9): every aim frame faces the
        // floor point, fire bits are exclusively the brain's, IN_ATTACK is
        // never sent, IN_ATTACK2 is held through the charge and dropped on
        // the IN_JUMP release frame (the engine fires the released shot).
        let fire_bits = crate::combat::IN_ATTACK | crate::combat::IN_ATTACK2;
        let gauss_jump = me.active == WID_GAUSS && motion.aim.is_some();

        // ---- assemble the action ----
        let mut a = Action::default();
        a.angles = if engaged {
            Vec3::new(atk.angles.x, atk.angles.y, 0.0)
        } else if holding {
            // Holding: level view at the smoothed scan yaw.
            Vec3::new(0.0, face_yaw, 0.0)
        } else {
            // Nobody in sight: face where we actually walk; a standing bot
            // keeps a neutral view instead of staring at roam waypoints.
            let v = Vec3::new(me.velocity.x, me.velocity.y, 0.0);
            if v.length_squared() > 100.0 || face_yaw != me.yaw {
                let ang = angles_from_dir(dest - me.eye);
                Vec3::new(ang.x, face_yaw, 0.0)
            } else {
                Vec3::new(0.0, face_yaw, 0.0)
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
    fn swim(&mut self, me: &Player, dest: Vec3, face_yaw: f32) -> Motion {
        let mut m = Motion::default();
        let to = dest - me.pos;
        let flat = Vec3::new(to.x, to.y, 0.0);
        let dist = flat.length();
        let dir = if dist > 1e-3 { flat / dist } else { Vec3::ZERO };
        let (sin, cos) = face_yaw.to_radians().sin_cos();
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
