//! Bot brain: the per-bot integrator tying perception, strategy, navigation,
//! combat and movement into one `Action` per frame.
//!
//! Owns the frame cadence: vision/strategy run on coarse timers, steering and
//! combat run every frame. Hidden enemies never leak into aiming — combat only
//! receives coordinates captured on frames where the enemy was actually visible.

#![forbid(unsafe_code)]

use crate::combat::{self, Ammo, Combat, Target};
use crate::hearing::{Contact, Hearing, Kind, Noise};
use crate::movement::{Input as MoveInput, Motion, Movement};
use crate::navigation::{Graph, Route};
use crate::perception::Perception;
use crate::strategy::Strategy;
use crate::tactics::Tactics;
use crate::world::{Action, Geometry, Item, Player, Profile};

use std::collections::VecDeque;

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
/// Yaw braking time constant (s) outside combat: the turn rate shrinks with
/// the remaining error, so turns ease out instead of hitting a hard stop.
const TURN_BRAKE: f32 = 0.085;
/// Yaw angular acceleration (deg/s^2) toward the braked target rate: turns
/// ease in as well, no instant 540°/s snap.
const YAW_ACCEL: f32 = 4800.0;
/// Pitch ease rate outside combat (deg/s).
const PITCH_RATE: f32 = 180.0;
/// A destination within this z of our feet is a flat path: ease the pitch
/// to eye level instead of staring down at the waypoint.
const FLAT_STEP: f32 = 24.0;
/// Forward speed is throttled to zero while our view is this far off the
/// travel direction (cos threshold); we turn first, then run.
const FACE_ALIGN: f32 = 0.2;
/// Perceptual latency cap (seconds): delayed sight/sound samples older than
/// this are useless — server RTT jitter above it clamps, never grows memory.
const LATENCY_MAX: f32 = 1.5;
/// Bounded timed-sample pool for delayed sight snapshots.
const SIGHT_CAP: usize = 64;
/// Reach at which a tactical `use_button` target is actually pressed.
const USE_REACH: f32 = 96.0;
/// This close we stop and face the button instead of walking past it.
const USE_CLOSE: f32 = 40.0;
/// A victim's hurt feedback counts as *our* hit only this long after we fired.
const HIT_WINDOW: f32 = 1.0;
/// Corner-view probe distance and max peek angle (degrees).
const CORNER_AHEAD: f32 = 256.0;
const CORNER_OFF: f32 = 38.0;
/// Learned route jumps fire only within this yaw error of the takeoff.
const JUMP_ALIGN_DEG: f32 = 30.0;
/// Longjump edges need a real run-up before the crouch-jump start.
const LJ_MIN_SPEED: f32 = 240.0;
/// Sound reaction window after delivery (seconds): turn and check, then resume.
const REACT_TIME: f32 = 1.0;
/// Incoming-hit bearing check window (seconds): a brief glance, not a chase.
const REACT_DAMAGE_TIME: f32 = 0.5;
/// Prediction lead for aiming at a heard contact (seconds).
const HEARD_LEAD: f32 = 0.3;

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

/// Re-decompose a wish move computed for `yaw` onto command angles
/// `yaw + off`: the view turns into the corner, the travel direction stays.
fn recompose(yaw: f32, off: f32, forward: f32, side: f32) -> (f32, f32) {
    let (sy, cy) = yaw.to_radians().sin_cos();
    let wish = Vec3::new(cy, sy, 0.0) * forward + Vec3::new(sy, -cy, 0.0) * side;
    let (s2, c2) = (yaw + off).to_radians().sin_cos();
    let fw = Vec3::new(c2, s2, 0.0);
    let rt = Vec3::new(s2, -c2, 0.0);
    (wish.dot(fw), wish.dot(rt))
}

/// Predicted check position of a heard contact: last body center extrapolated
/// along the sound-derived velocity.
fn heard_aim(c: Contact) -> Vec3 {
    c.pos + c.velocity * HEARD_LEAD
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
    gauss_draw_until: f32,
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
    /// Learned map + opponent tactics (crosses lives; server loads/saves it
    /// and feeds death/cue events straight into this field).
    pub(crate) tactics: Tactics,
    /// Perceptual latency (ms, server RTT): sight/sound/search reactions are
    /// delayed by it; own movement is never delayed.
    pub(crate) latency_ms: f32,
    /// Bounded timed sight samples: (sample time, seen enemy or None).
    sight_buf: VecDeque<(f32, Option<Player>)>,
    /// Sounds waiting out their latency: (deliver at, noise).
    sound_buf: VecDeque<(f32, Noise)>,
    /// Per-slot sound memory fed on delivery (contact history, bearings).
    hearing: Hearing,
    /// Tactical goal tag currently overriding strategy ("shelter", "ambush",
    /// "cover", ...), None while plain strategy goals drive us.
    tactical_tag: Option<&'static str>,
    /// Our last shot at a visible enemy: (slot, time) — for hurt feedback.
    shot: Option<(i32, f32)>,
    /// Rising-edge latch for the victim hurt feedback flag.
    hurt_latch: bool,
    /// Current smoothed yaw turn rate outside combat (deg/s; signed).
    yaw_vel: f32,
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
            gauss_draw_until: f32::NEG_INFINITY,
            visible: None,
            had_sight: false,
            last_seen_at: f32::NEG_INFINITY,
            goal: None,
            charger: None,
            ammo_buf: Vec::with_capacity(9),
            scan_center: f32::NAN,
            life_dead: false,
            tactics: Tactics::default(),
            latency_ms: 0.0,
            sight_buf: VecDeque::new(),
            sound_buf: VecDeque::new(),
            hearing: Hearing::default(),
            tactical_tag: None,
            shot: None,
            hurt_latch: false,
            yaw_vel: 0.0,
        }
    }
}

impl Brain {
    /// Sound stimulus (footsteps, gunfire). Held until its latency elapses,
    /// then delivered to perception by `tick` — the bot reacts to sounds as
    /// late as it sees.
    #[cfg(test)]
    pub fn hear(&mut self, pos: Vec3, now: f32) {
        self.noise(
            Noise {
                slot: -1,
                pos,
                kind: Kind::Other,
                volume: 1.0,
            },
            now,
        );
    }

    /// Sound stimulus with full classification. Held until its latency
    /// elapses, then delivered to `Hearing` (and perception) by `tick` —
    /// the bot reacts to sounds as late as it sees. Loudness filtering is
    /// the caller's job (server queues only audible noises).
    pub fn noise(&mut self, n: Noise, now: f32) {
        let at = now + (self.latency_ms / 1000.0).min(LATENCY_MAX);
        self.sound_buf.push_back((at, n));
        if self.sound_buf.len() > 64 {
            self.sound_buf.pop_front();
        }
    }

    /// Deliver every sound whose latency has elapsed.
    fn flush_sounds(&mut self, now: f32, holding: bool) {
        while self.sound_buf.front().map_or(false, |(at, _)| *at <= now) {
            let (_, n) = self.sound_buf.pop_front().unwrap();
            self.hearing.push(n, now);
            if matches!(n.kind, Kind::Shot(_)) {
                self.strategy.experience.witness(n.pos, now);
            }
            // Holding a perch: never abandon it for a sound. Hearing keeps
            // the contact (we watch the last-heard spot), but the search
            // layer stays quiet so the goal is not overwritten.
            // A damage bearing is a view cue only: it must never become a
            // perception hunt target (its position is not a real distance).
            if !holding && n.kind != Kind::Damage {
                self.perception.hear(n.pos, now);
            }
        }
    }

    /// True while holding a firing perch in place (goal reached, no live target).
    fn holding_perch(&self, me: &Player, now: f32) -> bool {
        let engaged = now - self.last_seen_at <= COMBAT_MEMORY;
        (matches!(self.intent(), "shelter" | "cover_reload")
            || (!engaged && matches!(self.intent(), "position" | "ambush")))
            && self.goal.map_or(false, |g| me.pos.distance(g) < 48.0)
    }

    /// Learned experience (read-only): firing positions, danger, visits.
    pub(crate) fn experience(&self) -> &crate::experience::Experience {
        &self.strategy.experience
    }

    /// Learned experience (mutable): the server feeds kills/hurts/visits.
    pub(crate) fn experience_mut(&mut self) -> &mut crate::experience::Experience {
        &mut self.strategy.experience
    }

    /// Current strategy intent (e.g. "position", "explore", "fetch"); a
    /// tactical goal override reports its tag instead (debug).
    pub(crate) fn intent(&self) -> &'static str {
        self.tactical_tag.unwrap_or_else(|| self.strategy.intent())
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
        self.gauss_draw_until = f32::NEG_INFINITY;
        self.scan_center = f32::NAN;
        self.life_dead = false;
        // Learned tactics cross lives exactly like Experience does.
        self.tactics.reset_life();
        self.sight_buf.clear();
        self.sound_buf.clear();
        self.hearing = Hearing::default();
        self.tactical_tag = None;
        self.shot = None;
        self.hurt_latch = false;
        self.yaw_vel = 0.0;
    }

    /// A player slot died / disconnected / respawned elsewhere. The caller
    /// also calls `graph.forget(slot)` — the brain does not own the graph.
    pub fn forget(&mut self, slot: i32) {
        self.perception.forget(slot);
        self.tactics.forget(slot);
        self.hearing.forget(slot);
        self.combat.forget_sound(slot);
        // A freed slot's noises still waiting out their latency are dropped too.
        self.sound_buf.retain(|(_, n)| n.slot != slot);
        self.sight_buf
            .retain(|(_, e)| e.map_or(true, |e| e.slot != slot));
        self.shot = self.shot.filter(|(s, _)| *s != slot);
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

        // ---- vision: scan on the perception cadence, deliver on latency ----
        let holding = self.holding_perch(me, now);
        self.flush_sounds(now, holding);
        // The one Hearing.contact call per tick: freshest delivered contact,
        // aged by its own delivery stamp (`at`).
        let contact = self.hearing.contact(now);
        // Fresh-enough contact we turn to check (rear steps, jump, reload,
        // shots, damage bearing) — a live visible fight outranks every sound.
        let react = contact.filter(|c| {
            now - c.at
                <= if c.kind == Kind::Damage {
                    REACT_DAMAGE_TIME
                } else {
                    REACT_TIME
                }
        });
        let delay = (self.latency_ms / 1000.0).min(LATENCY_MAX);
        if now - self.last_percept >= PERCEPTION_DT {
            self.last_percept = now;
            // Pure scan: memory is written only when a sighting is delivered,
            // so search()/strategy never learn about the future.
            let seen = self.perception.scan(me, players, profile, now, geo);
            self.sight_buf.push_back((now, seen));
            while self.sight_buf.len() > SIGHT_CAP {
                self.sight_buf.pop_front();
            }
        }
        // graph.observe(self) is ServerRuntime's job; the brain only reads.
        while self
            .sight_buf
            .front()
            .map_or(false, |(t, _)| t + delay <= now)
        {
            let (_, seen) = self.sight_buf.pop_front().unwrap();
            if let Some(e) = &seen {
                self.perception.commit(e, now);
            }
            self.visible = seen;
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
            // Tactics learning rides the same delayed pipeline.
            self.tactics
                .observe(me, self.visible.as_ref(), items, now, geo);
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
            // Tactical goals: 'shelter' overrides everything except an urgent
            // heal; other tags override non-urgent goals, combat included,
            // but never steal the urgent heal trip.
            let heal_urgent = self.strategy.intent() == "heal";
            self.tactical_tag = None;
            if let Some((pos, tag)) = self.tactics.goal(me, self.visible.as_ref(), now, geo) {
                if tag == "shelter" || !heal_urgent {
                    self.goal = Some(pos);
                    self.tactical_tag = Some(tag);
                }
            }
            // Remember a charger goal so we can face it and press IN_USE
            // (plain strategy goals only: tactical spots are not chargers).
            self.charger = if self.tactical_tag.is_none() {
                self.goal
                    .and_then(|g| {
                        items.iter().find(|it| {
                            it.available && is_charger(&it.classname) && it.pos.distance(g) < 24.0
                        })
                    })
                    .map(|it| (it.id, it.pos))
            } else {
                None
            };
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

        // ---- tactical button: press IN_USE near usable targets. Urgent
        // combat (a visible enemy) always outranks it. ----
        let use_spot = if self.visible.is_none()
            && !matches!(self.intent(), "heal" | "ambush" | "shelter" | "position")
        {
            self.tactics
                .use_button(me, now, geo)
                .filter(|p| me.pos.distance(*p) <= USE_REACH)
        } else {
            None
        };

        // ---- steering every frame ----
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
        let mut atk = self.combat.step(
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
                zoomed: me.zoomed,
                heard: contact,
            },
            profile,
            geo,
        );
        let fire_bits = crate::combat::IN_ATTACK | crate::combat::IN_ATTACK2;
        // Nonlethal hit feedback: the server confirms kills only, so a
        // visible victim's hurt animation right after our own shot counts as
        // a hit (rising edge only; hidden health is never read).
        if let Some(e) = &self.visible {
            if e.hurt_feedback {
                if !self.hurt_latch
                    && self
                        .shot
                        .map_or(false, |(s, t)| s == e.slot && now - t <= HIT_WINDOW)
                {
                    self.tactics.hit(now);
                }
                self.hurt_latch = true;
            } else {
                self.hurt_latch = false;
            }
            if atk.buttons & combat::IN_ATTACK != 0 {
                self.shot = Some((e.slot, now));
            }
        } else {
            self.hurt_latch = false;
        }

        // ---- movement ----
        // Holding a learned firing position: stand and scan the view around
        // the arrival heading until the strategy drops the goal. No jumping,
        // no re-pathing — just a slow natural look-around.
        let holding = self.holding_perch(me, now);
        if holding {
            if self.scan_center.is_nan() {
                self.scan_center = me.yaw;
            }
        } else {
            self.scan_center = f32::NAN;
        }
        // Holding a perch: instead of the alternating overlook targets, watch
        // the likely exit — the last heard spot — while a contact is fresh.
        let watch = if let Some(c) = react.filter(|_| holding) {
            Some(angles_from_dir(heard_aim(c) - me.eye))
        } else if holding && self.intent() == "position" {
            self.strategy
                .watch(now)
                .map(|p| angles_from_dir(p - me.eye))
        } else {
            None
        };
        // Combat owns the view when the enemy is actually visible, when it
        // tracks a heard enemy (Attack::tracking_sound), while old combat
        // memory is engaged and nothing fresher demands a check, and while
        // the gauss is actually charging/firing.
        let gauss_firing = me.active == WID_GAUSS && atk.buttons & fire_bits != 0;
        let combat_view = self.visible.is_some()
            || atk.tracking_sound
            || (engaged && react.is_none())
            || gauss_firing;
        // Fresh damage bearing: real yaw from our current position toward the
        // hit — bypasses stale combat memory, but turns at the same smooth
        // clamp as every other sound reaction. Only while blind.
        let dmg = react.filter(|c| c.kind == Kind::Damage && !engaged);
        let desired_yaw = if combat_view {
            atk.angles.y
        } else if let Some(c) = dmg {
            angles_from_dir(Vec3::new(c.pos.x - me.pos.x, c.pos.y - me.pos.y, 0.0)).y
        } else if let Some(c) = react {
            // Turn and check the predicted position; facing there throttles
            // any retreat in progress (no running away from sounds).
            let aim = heard_aim(c);
            angles_from_dir(Vec3::new(aim.x - me.pos.x, aim.y - me.pos.y, 0.0)).y
        } else if let Some(view) = watch {
            view.y + 6.0 * (now * 1.5).sin()
        } else if holding {
            self.scan_center + 70.0 * (now * 0.45).sin()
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
        let face_yaw = if combat_view || me.ladder {
            self.yaw_vel = 0.0;
            desired_yaw
        } else {
            let err = (desired_yaw - me.yaw + 180.0).rem_euclid(360.0) - 180.0;
            let cap = if watch.is_some() && react.is_none() {
                120.0
            } else {
                TURN_RATE
            };
            // Ease in and out: the target rate shrinks with the remaining
            // error (braking) and the rate itself ramps (acceleration).
            let want = (err / TURN_BRAKE).clamp(-cap, cap);
            self.yaw_vel += (want - self.yaw_vel).clamp(-YAW_ACCEL * dt, YAW_ACCEL * dt);
            let step = self.yaw_vel * dt;
            if step * err >= 0.0 && step.abs() >= err.abs() {
                // Land exactly on the target, never overshoot past it.
                self.yaw_vel = 0.0;
                desired_yaw
            } else {
                me.yaw + step
            }
        };
        let motion = if holding {
            // Holding the spot: neutral movement, no step commands, no jumps.
            Motion::default()
        } else if me.water > 0 {
            self.swim(me, dest, face_yaw)
        } else {
            let can_boost = !combat_view
                && react.is_none()
                && !me.ladder
                && use_spot.is_none()
                && atk.selection.is_none()
                && atk.buttons == 0
                && me.weapons & (1 << WID_GAUSS) != 0
                && me.ammo[GAUSS_AMMO_SLOT] >= 10;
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
                // Tactical steering (cover/retreat/shelter) and the heal trip
                // own the evasion: suppress the movement threat strafe; aim
                // and shooting go on.
                threat: if self.tactical_tag.is_some() || self.intent() == "heal" {
                    None
                } else {
                    self.visible.as_ref().map(|e| e.pos)
                },
                // Never charge a movement gauss jump mid-fight or while
                // checking a heard contact: gate it before the step so the
                // movement aborts any charge already in progress.
                gauss_ready: can_boost && me.active == WID_GAUSS && now >= self.gauss_draw_until,
                runway: if can_boost && me.grounded && !self.route.jump_request() {
                    self.route.straight_runway(graph, me.pos, dest)
                } else {
                    0.0
                },
                longjump: me.longjump,
            };
            if can_boost && me.active != WID_GAUSS && self.movement.wants_gauss(&input, geo) {
                atk.selection = Some("weapon_gauss");
                self.gauss_draw_until = now + 0.5;
            }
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
                // Learned route jumps, gated hard by alignment so a learned
                // ordinary jump never fires mid-turn: ordinary edges jump
                // while running toward the takeoff; longjump edges add the
                // duck (crouch-jump start) and demand a real run-up speed.
                if !me.ladder
                    && me.water == 0
                    && me.grounded
                    && m.aim.is_none()
                    && m.buttons & crate::movement::IN_JUMP == 0
                {
                    let lj = self.route.jump_is_longjump();
                    if lj || self.route.jump_request() {
                        let to = dest - me.pos;
                        let to_yaw = angles_from_dir(Vec3::new(to.x, to.y, 0.0)).y;
                        let err = (to_yaw - face_yaw + 180.0).rem_euclid(360.0) - 180.0;
                        let speed = Vec3::new(me.velocity.x, me.velocity.y, 0.0).length();
                        if err.abs() <= JUMP_ALIGN_DEG
                            && (!lj || me.longjump && speed >= LJ_MIN_SPEED)
                        {
                            if lj {
                                // Two-frame LJ, same as the flat-ground one:
                                // this frame ducks, the next jumps.
                                if self.movement.arm_learned_lj() {
                                    m.buttons |= crate::movement::IN_DUCK;
                                }
                            } else {
                                m.buttons |= crate::movement::IN_JUMP;
                            }
                        }
                    }
                }
            }
            m
        };
        // Gauss jump, gauss in hand (active==9): every aim frame faces the
        // floor point, fire bits are exclusively the brain's, IN_ATTACK is
        // never sent, IN_ATTACK2 is held through the charge and dropped on
        // the IN_JUMP release frame (the engine fires the released shot).
        let gauss_jump = me.active == WID_GAUSS && motion.aim.is_some();
        let gauss_ang = if gauss_jump {
            Some(angles_from_dir(motion.aim.unwrap() - me.eye))
        } else {
            None
        };
        // Active corner view while moving: peek toward the side with more
        // clearance ahead of the path. View only — the wish move is
        // re-decomposed onto the path below, motion never rotates away.
        let corner = if !combat_view
            && !holding
            && !me.ladder
            && me.water == 0
            && motion.aim.is_none()
            && react.is_none()
        {
            self.corner_offset(me, dest, geo, now)
        } else {
            0.0
        };

        // Corner peek may never snap the view: the total emitted yaw change
        // is bounded by the same turn-rate budget as the body turn, so a
        // fast turn toward the path simply yields the peek's share.
        let view_yaw = {
            let budget = TURN_RATE * dt;
            let err = (face_yaw + corner - me.yaw + 180.0).rem_euclid(360.0) - 180.0;
            me.yaw + err.clamp(-budget, budget)
        };
        // ---- assemble the action ----
        let mut a = Action::default();
        a.angles = if combat_view {
            Vec3::new(atk.angles.x, atk.angles.y, 0.0)
        } else if holding {
            let pitch = watch.map_or(0.0, |view| view.x);
            let step = 90.0 * dt;
            Vec3::new(
                me.pitch + (pitch - me.pitch).clamp(-step, step),
                face_yaw,
                0.0,
            )
        } else {
            // Nobody visible: face where we actually walk (a moving bot adds
            // the corner peek); a standing bot keeps a neutral view instead of
            // staring at roam waypoints. A fresh sound (incl. damage) is
            // checked at its actual height; on a flat path the pitch eases
            // back to eye level. Swimming and ladders keep the exact 3D angle.
            let v = Vec3::new(me.velocity.x, me.velocity.y, 0.0);
            let moving = v.length_squared() > 100.0 || face_yaw != me.yaw;
            let pitch = if me.water > 0 || me.ladder {
                angles_from_dir(dest - me.eye).x
            } else {
                let target = if let Some(c) = react {
                    angles_from_dir(heard_aim(c) - me.eye).x
                } else if !moving || (dest.z - me.pos.z).abs() <= FLAT_STEP {
                    0.0
                } else {
                    angles_from_dir(dest - me.eye).x
                };
                let step = PITCH_RATE * dt;
                me.pitch + (target - me.pitch).clamp(-step, step)
            };
            Vec3::new(pitch, view_yaw, 0.0)
        };
        // Corner view (or a gauss-jump aim yaw) changes only the command
        // angles: re-decompose the wish move so the body still travels along
        // the intended path instead of rotating with the view.
        let (walk_f, walk_s) = if let Some(ga) = gauss_ang {
            recompose(face_yaw, ga.y - face_yaw, motion.forward, motion.side)
        } else if view_yaw != face_yaw {
            recompose(face_yaw, view_yaw - face_yaw, motion.forward, motion.side)
        } else {
            (motion.forward, motion.side)
        };
        a.forward = walk_f;
        a.side = walk_s;
        a.up = motion.up;
        a.buttons = motion.buttons | atk.buttons;
        a.selection = atk.selection;
        if gauss_jump {
            let ang = gauss_ang.unwrap();
            a.angles = Vec3::new(ang.x, ang.y, 0.0);
            a.buttons &= !fire_bits;
            a.buttons |= if motion.buttons & crate::movement::IN_JUMP != 0 {
                0 // release frame: both fire bits clear
            } else {
                crate::combat::IN_ATTACK2 // charge frames
            };
            a.selection = None;
        }
        // Tactical button: face it and press IN_USE; close enough, stop and
        // press instead of walking past it.
        if let Some(bp) = use_spot.filter(|_| !gauss_jump && !combat_view) {
            let ang = angles_from_dir(bp + Vec3::Z * 16.0 - me.eye);
            a.angles = Vec3::new(ang.x, ang.y, 0.0);
            a.buttons |= IN_USE;
            if me.pos.distance(bp) <= USE_CLOSE {
                a.forward = 0.0;
                a.side = 0.0;
                a.up = 0.0;
            }
        }
        // Keep combat's idle view in step with what we actually emit, so an
        // engagement starts from the current aim instead of a stale angle.
        if !combat_view || gauss_jump {
            self.combat.sync_view(a.angles.truncate());
        }
        a
    }

    /// Peek angle (degrees, +right/-left) toward the side with more clearance
    /// ahead of the travel direction; zero on open ground and dead ends.
    fn corner_offset(&self, me: &Player, dest: Vec3, geo: &impl Geometry, now: f32) -> f32 {
        let d = dest - me.pos;
        let flat = Vec3::new(d.x, d.y, 0.0);
        if flat.length() < 96.0 {
            return 0.0;
        }
        let dir = flat / flat.length();
        let ahead = geo.trace(me.eye, me.eye + dir * CORNER_AHEAD);
        if ahead.fraction >= 0.95 {
            return 0.0;
        }
        let right = Vec3::new(dir.y, -dir.x, 0.0);
        let probe = |side: f32| {
            let v = (dir + right * side * 0.9).normalize();
            geo.trace(me.eye, me.eye + v * CORNER_AHEAD).fraction
        };
        let l = probe(-1.0);
        let r = probe(1.0);
        let clear = l.max(r);
        if clear <= ahead.fraction {
            return 0.0;
        }
        let sign = if l >= r { -1.0 } else { 1.0 };
        let block = 1.0 - ahead.fraction;
        sign * CORNER_OFF * block + 8.0 * block * (now * 0.9).sin()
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
