#![forbid(unsafe_code)]
//! Combat AI: weapon selection, trigger discipline, human-like aim,
//! projectile lead prediction and gauss charge management.
//!
//! HLDM gauss semantics: IN_ATTACK is the instant 2-cell shot, IN_ATTACK2 is
//! held to spin up the charge and releasing it fires the charged beam. The
//! spin-up charge is simulated over time and never exceeds the self-safe
//! level. Any weapon except the gauss refuses to fire through walls.
//!
//! The module never reads invisible coordinates: enemies are engaged only
//! while `Input::target` is `Some` (the vision layer fills it only when the
//! enemy is actually visible); wallbang planning is delegated to
//! `crate::gauss::Gauss`. A fresh, repeated, moving heard track
//! (`Input::heard`) can additionally drive a charged gauss wallbang through
//! a validated penetrable wall; it never injects a target for other weapons.
//!
//! Aim is a substepped spring-damper over view angles: skill sets the top
//! speed, acceleration limit and damping. Low skill can overshoot and
//! correct without an artificial sideways kick. Integration runs in
//! fixed 1/120 s substeps so the trajectory is frame-rate independent.

use glam::Vec2;
use glam::Vec3;

use crate::gauss::Gauss;
use crate::hearing::Kind;
use crate::world::{Geometry, Profile};

// GoldSrc client button flags.
pub const IN_ATTACK: u16 = 1 << 0;
pub const IN_ATTACK2: u16 = 1 << 11;
pub const IN_RELOAD: u16 = 1 << 13;

/// Seconds after losing sight before we stop tracking an enemy.
const MEMORY_TIME: f32 = 2.0;
/// Weapon switch animation before the first shot is allowed.
const SWITCH_TIME: f32 = 0.9;
/// Rough reload duration used to gate firing after a reload request.
const RELOAD_TIME: f32 = 1.5;
/// Gauss spin-up rate (charge points per second); self-safe charge in ~1s.
const GAUSS_SPIN_RATE: f32 = 85.0;
/// Internal power estimate saturates independently of the overload timer.
const GAUSS_SAFE_CHARGE: f32 = 85.0;
/// Wallbang shots want a solid charge behind them.
const GAUSS_WALL_CHARGE: f32 = 50.0;
/// Charged direct shots release early for snappy damage.
const GAUSS_SHOT_CHARGE: f32 = 25.0;
/// Minimum cells needed to bother bringing the gauss out.
const GAUSS_MIN_CELLS: f32 = 10.0;
/// Charge the beam planner is told to expect if we spin up from zero.
const GAUSS_PLAN_HORIZON: f32 = GAUSS_SHOT_CHARGE / GAUSS_SPIN_RATE;
/// Interval between instant 2-cell gauss shots.
const GAUSS_TAP_INTERVAL: f32 = 0.25;
/// Minimum confidence for firing a planned through-wall shot.
const WALLBANG_CONFIDENCE: f32 = 0.5;
/// Long direct gauss ranges are worth spinning up for.
const GAUSS_SNIP_RANGE: f32 = 600.0;
/// A heard track older than this is stale: never fire on it.
const SOUND_TTL: f32 = 1.0;
/// Maximum gap between audible events still linked into one track.
const SOUND_LINK_SECS: f32 = 1.5;
/// Implied speed below this is not usable motion for a sound track.
const SOUND_MIN_SPEED: f32 = 40.0;
/// Cells required before an anticipatory (no wallbang plan) charge may start.
const GAUSS_PRECHARGE_CELLS: f32 = 14.0;
/// Hard real-time cap on ANY held charge (sound or visible), wall-clock:
/// past this the charge is cancelled by selecting a non-gauss weapon.
/// HLDM overloads a beam held past ~10s: cap at 9.5s with margin.
const GAUSS_CHARGE_MAX_HOLD: f32 = 9.5;
/// After a sound-driven charge dies unshot, this slot may not trigger a new
/// anticipatory charge for this long (no repeated charge on the same noise).
const SOUND_CHARGE_COOLDOWN: f32 = 3.0;
/// Crossbow: zoom in at least this far out.
const CROSSBOW_SCOPE_RANGE: f32 = 400.0;
/// After the zoomed FOV is applied, wait this long before the shot.
const SCOPE_SETTLE: f32 = 0.35;
/// Minimum spacing between scope toggle pulses (no toggle spam).
const SCOPE_PULSE_COOLDOWN: f32 = 1.0;

/// Fused audible contacts of a single slot: repeated, confident, moving
/// events only. Never a visual memory substitute.
#[derive(Clone, Copy, Debug)]
struct SoundTrack {
    slot: i32,
    pos: Vec3,
    velocity: Vec3,
    at: f32,
    events: u32,
}

/// Enemy snapshot; only produced by the vision layer when actually visible.
#[derive(Clone, Copy, Debug)]
pub struct Target {
    pub entity: i32,
    pub origin: Vec3,
    pub velocity: Vec3,
}

/// Ammo state of one carried weapon. `clip` -1 means no magazine: the weapon
/// runs on its reserve (grenades, satchels, tripmine, snarks, cells) —
/// -1 does NOT mean infinite ammo.
#[derive(Clone, Copy, Debug)]
pub struct Ammo {
    pub classname: &'static str,
    pub clip: i32,
    pub reserve: i32,
    /// Special ammo for the weapon's secondary mode (MP5 grenades); 0 = none.
    pub secondary: i32,
}

impl Default for Ammo {
    fn default() -> Self {
        Self {
            classname: "",
            clip: -1,
            reserve: 0,
            secondary: 0,
        }
    }
}

/// Everything combat needs for one tick. Coordinates are only ever provided
/// for things that are currently visible. `ammo` is borrowed: the caller
/// keeps its buffer, combat allocates nothing per frame.
#[derive(Clone, Debug)]
pub struct Input<'a> {
    pub now: f32,
    pub eye: Vec3,
    /// Current view angles in degrees (pitch, yaw).
    pub angles: Vec2,
    pub velocity: Vec3,
    /// Weapon currently in hand.
    pub weapon: &'static str,
    /// Gauss/egon energy cells (ammunition, not charge level).
    pub cells: f32,
    pub has_gauss: bool,
    /// Ammo of every carried weapon.
    pub ammo: &'a [Ammo],
    /// Some enemy only while it is visible.
    pub target: Option<Target>,
    /// Last heard sound contact, if any. Drives only the gauss audio
    /// wallbang; it never injects a target for any other weapon.
    pub heard: Option<crate::hearing::Contact>,
    /// True while the crossbow scope zoom is actually applied (zoomed FOV).
    pub zoomed: bool,
}

/// Combat output for one tick.
#[derive(Clone, Copy, Debug)]
pub struct Attack {
    pub buttons: u16,
    /// Weapon to switch to, or None to keep the current one.
    pub selection: Option<&'static str>,
    /// Desired view angles in degrees (pitch, yaw) for RunPlayerMove.
    pub angles: Vec2,
    /// True while combat is actively aiming from an audio plan.
    pub tracking_sound: bool,
}

impl Default for Attack {
    fn default() -> Self {
        Self {
            buttons: 0,
            selection: None,
            angles: Vec2::ZERO,
            tracking_sound: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Wpn {
    name: &'static str,
    /// Closest firing distance (RPG splash guard); firing below is refused.
    min_range: f32,
    /// Seconds between shots (gauss has its own timing).
    interval: f32,
    /// Projectile speed for lead prediction; 0 = hitscan.
    lead_speed: f32,
    /// Base aim error (degrees) at which the trigger may be pulled.
    aim_tolerance: f32,
    /// Aim is lifted by this fraction of the distance (lobbed throws).
    arc: f32,
}

const WEAPONS: [Wpn; 14] = [
    Wpn {
        name: "weapon_crowbar",
        min_range: 0.0,
        interval: 0.5,
        lead_speed: 0.0,
        aim_tolerance: 12.0,
        arc: 0.0,
    },
    Wpn {
        name: "weapon_9mmhandgun",
        min_range: 0.0,
        interval: 0.25,
        lead_speed: 0.0,
        aim_tolerance: 4.0,
        arc: 0.0,
    },
    Wpn {
        name: "weapon_357",
        min_range: 0.0,
        interval: 0.75,
        lead_speed: 0.0,
        aim_tolerance: 2.5,
        arc: 0.0,
    },
    Wpn {
        name: "weapon_9mmAR",
        min_range: 0.0,
        interval: 0.11,
        lead_speed: 0.0,
        aim_tolerance: 3.5,
        arc: 0.0,
    },
    Wpn {
        name: "weapon_shotgun",
        min_range: 0.0,
        interval: 0.8,
        lead_speed: 0.0,
        aim_tolerance: 5.0,
        arc: 0.0,
    },
    Wpn {
        name: "weapon_crossbow",
        min_range: 0.0,
        interval: 1.0,
        lead_speed: 2500.0,
        aim_tolerance: 2.0,
        arc: 0.0,
    },
    Wpn {
        name: "weapon_rpg",
        min_range: 250.0,
        interval: 1.5,
        lead_speed: 650.0,
        aim_tolerance: 1.5,
        arc: 0.0,
    },
    Wpn {
        name: "weapon_gauss",
        min_range: 0.0,
        interval: 0.0,
        lead_speed: 0.0,
        aim_tolerance: 2.0,
        arc: 0.0,
    },
    Wpn {
        name: "weapon_egon",
        min_range: 0.0,
        interval: 0.15,
        lead_speed: 0.0,
        aim_tolerance: 3.0,
        arc: 0.0,
    },
    Wpn {
        name: "weapon_hornetgun",
        min_range: 0.0,
        interval: 0.3,
        lead_speed: 300.0,
        aim_tolerance: 4.0,
        arc: 0.0,
    },
    Wpn {
        name: "weapon_handgrenade",
        min_range: 0.0,
        interval: 8.0,
        lead_speed: 0.0,
        aim_tolerance: 10.0,
        arc: 0.2,
    },
    Wpn {
        name: "weapon_satchel",
        min_range: 0.0,
        interval: 0.5,
        lead_speed: 0.0,
        aim_tolerance: 10.0,
        arc: 0.25,
    },
    Wpn {
        name: "weapon_tripmine",
        min_range: 0.0,
        interval: 0.5,
        lead_speed: 0.0,
        aim_tolerance: 20.0,
        arc: 0.0,
    },
    Wpn {
        name: "weapon_snark",
        min_range: 0.0,
        interval: 1.0,
        lead_speed: 0.0,
        aim_tolerance: 8.0,
        arc: 0.15,
    },
];

fn wpn(classname: &str) -> Option<&'static Wpn> {
    WEAPONS.iter().find(|w| w.name == classname)
}

/// Magazine size of the stock HLDM weapons (0 = no magazine).
fn default_clip(classname: &str) -> i32 {
    match classname {
        "weapon_9mmhandgun" => 17,
        "weapon_357" => 6,
        "weapon_9mmAR" => 50,
        "weapon_shotgun" => 8,
        "weapon_crossbow" => 1,
        "weapon_rpg" => 1,
        _ => 0,
    }
}

/// Convert a direction into GoldSrc view angles (pitch, yaw) in degrees.
/// GoldSrc pitch is positive looking down, hence the negated z component.
fn angles_from_dir(dir: Vec3) -> Vec2 {
    let len = dir.length();
    if len < 1e-6 {
        return Vec2::ZERO;
    }
    let d = dir / len;
    Vec2::new((-d.z).asin().to_degrees(), d.y.atan2(d.x).to_degrees())
}

/// Shortest signed difference between two angles in degrees.
fn angle_delta(from: f32, to: f32) -> f32 {
    let mut d = (to - from) % 360.0;
    if d > 180.0 {
        d -= 360.0;
    }
    if d < -180.0 {
        d += 360.0;
    }
    d
}

/// Predict where a projectile must be aimed so it meets a moving target.
/// Motion is relative: the shooter's own velocity shifts the intercept.
fn lead(from: Vec3, to: Vec3, target_vel: Vec3, speed: f32) -> Vec3 {
    let mut t = (to - from).length() / speed;
    for _ in 0..2 {
        t = (to + target_vel * t - from).length() / speed;
    }
    to + target_vel * t
}

/// Combat state machine: aiming, weapon choice and trigger control.
pub struct Combat {
    gauss: Gauss,
    aim: Vec2,
    aim_valid: bool,
    last_step: Option<f32>,
    /// Enemy memory, refreshed only from visible frames.
    seen_entity: Option<i32>,
    seen_at: f32,
    seen_origin: Vec3,
    seen_velocity: Vec3,
    acquired_at: f32,
    last_shot_at: f32,
    fire_ok_at: f32,
    /// Simulated gauss spin-up charge while holding secondary fire.
    charge: f32,
    next_nade_at: f32,
    next_snark_at: f32,
    next_satchel_at: f32,
    next_trap_at: f32,
    /// Angular velocity of the aim swing (deg/s), integrated by `track`.
    aim_vel: Vec2,
    /// A thrown, undetonated satchel: (point, thrown_at).
    satchel: Option<(Vec3, f32)>,
    /// Placing a tripmine: wall point to face while placing.
    trapping: Option<Vec3>,
    /// Fused audible contacts of one slot (repeated moving events only).
    sound: Option<SoundTrack>,
    /// Crossbow zoom actually applied (zoomed FOV) and since when.
    zoomed: bool,
    zoomed_at: f32,
    /// Last scope toggle pulse; keeps the zoom a single pulse.
    scope_pulse_at: f32,
    /// Real time the current `charge` began (0-spin-up), for the hold cap.
    charge_started_at: f32,
    /// (slot, until): no anticipatory charge for this sound slot before.
    sound_charge_block: Option<(i32, f32)>,
}

impl Default for Combat {
    fn default() -> Self {
        Self {
            gauss: Gauss::default(),
            aim: Vec2::ZERO,
            aim_valid: false,
            last_step: None,
            seen_entity: None,
            seen_at: f32::NEG_INFINITY,
            seen_origin: Vec3::ZERO,
            seen_velocity: Vec3::ZERO,
            acquired_at: f32::NEG_INFINITY,
            last_shot_at: f32::NEG_INFINITY,
            fire_ok_at: f32::NEG_INFINITY,
            aim_vel: Vec2::ZERO,
            charge: 0.0,
            next_nade_at: f32::NEG_INFINITY,
            next_snark_at: f32::NEG_INFINITY,
            next_satchel_at: f32::NEG_INFINITY,
            next_trap_at: f32::NEG_INFINITY,
            satchel: None,
            trapping: None,
            sound: None,
            zoomed: false,
            zoomed_at: f32::NEG_INFINITY,
            scope_pulse_at: f32::NEG_INFINITY,
            charge_started_at: f32::NEG_INFINITY,
            sound_charge_block: None,
        }
    }
}

impl Combat {
    /// Forward gauss hit confirmation (recoil/trace feedback).
    pub fn confirm_hit(&mut self, now: f32) {
        self.gauss.confirm_hit(now);
    }

    fn ammo_for(&self, input: &Input, classname: &str) -> Option<Ammo> {
        input
            .ammo
            .iter()
            .copied()
            .find(|a| a.classname == classname)
    }

    /// clip = -1 means "runs on reserve": only actual reserve counts.
    /// The hornetgun regenerates its own ammo and the crowbar needs none.
    fn has_ammo(&self, input: &Input, classname: &str) -> bool {
        match self.ammo_for(input, classname) {
            Some(a) => a.reserve > 0 || a.clip > 0,
            None => matches!(classname, "weapon_hornetgun" | "weapon_crowbar"),
        }
    }

    fn has_secondary(&self, input: &Input, classname: &str) -> bool {
        self.ammo_for(input, classname)
            .is_some_and(|a| a.secondary > 0)
    }

    /// First usable non-gauss weapon for the range; used when a charged gauss
    /// shot must be aborted by switching away (switching cancels the charge).
    fn fallback(&self, input: &Input, dist: f32) -> &'static str {
        let order: &[&'static str] = if dist < 400.0 {
            &[
                "weapon_shotgun",
                "weapon_crossbow",
                "weapon_9mmAR",
                "weapon_9mmhandgun",
                "weapon_crowbar",
            ]
        } else if dist < 800.0 {
            &[
                "weapon_357",
                "weapon_crossbow",
                "weapon_9mmAR",
                "weapon_egon",
                "weapon_9mmhandgun",
                "weapon_crowbar",
            ]
        } else {
            &[
                "weapon_crossbow",
                "weapon_357",
                "weapon_rpg",
                "weapon_9mmAR",
                "weapon_egon",
                "weapon_9mmhandgun",
                "weapon_crowbar",
            ]
        };
        // Only a weapon actually carried is a real cancel route: the egon
        // counts only when it is in the loadout, not merely powered by cells.
        let egon_ok = input.cells >= GAUSS_MIN_CELLS
            && input.ammo.iter().any(|a| a.classname == "weapon_egon");
        // (hornetgun regenerates ammo, but is only worth holding when it is
        // already in hand; the fallback lists end at the crowbar)
        order
            .iter()
            .find(|n| match n.as_ref() {
                "weapon_egon" => egon_ok,
                n => self.has_ammo(input, n),
            })
            .copied()
            .unwrap_or("weapon_crowbar")
    }

    /// Choose the best weapon for the situation. Gauss is preferred whenever
    /// it is carried and has cells; crowbar is the last-resort fallback.
    fn select(&self, input: &Input, dist: f32) -> &'static str {
        if dist < 64.0 {
            return "weapon_crowbar";
        }
        if input.has_gauss && (input.cells >= GAUSS_MIN_CELLS || self.charge > 0.0) {
            return "weapon_gauss";
        }
        self.fallback(input, dist)
    }

    /// Navigation owned the view on the last frame. Start the next swing
    /// from the command the player actually saw, not the previous fight.
    pub(crate) fn sync_view(&mut self, angles: Vec2) {
        self.aim = angles;
        self.aim_vel = Vec2::ZERO;
        self.aim_valid = true;
    }

    /// One combat tick.
    pub fn step(&mut self, input: Input<'_>, profile: &Profile, geo: &impl Geometry) -> Attack {
        let mut atk = Attack::default();
        let dt = match self.last_step {
            Some(prev) if input.now > prev => (input.now - prev).min(0.5),
            _ => 0.0,
        };
        self.last_step = Some(input.now);

        if !self.aim_valid {
            self.aim = input.angles;
            self.aim_valid = true;
        }

        // ---- audible events: separate sound track, never visual memory ----
        if let Some(ct) = input.heard {
            if ct.confident && !matches!(ct.kind, Kind::Damage) {
                let linked = self
                    .sound
                    .as_ref()
                    .is_some_and(|s| s.slot == ct.slot && ct.at - s.at <= SOUND_LINK_SECS);
                if linked {
                    let s = self.sound.as_mut().unwrap();
                    if ct.at > s.at {
                        s.pos = ct.pos;
                        s.velocity = ct.velocity;
                        s.at = ct.at;
                        s.events = s.events.saturating_add(1);
                    }
                } else {
                    self.sound = Some(SoundTrack {
                        slot: ct.slot,
                        pos: ct.pos,
                        velocity: ct.velocity,
                        at: ct.at,
                        events: 1,
                    });
                }
            }
        }
        if self.sound.is_some_and(|s| input.now - s.at > SOUND_TTL) {
            self.sound = None;
        }
        // Crossbow zoom state: when the engine actually applied the zoom.
        if input.zoomed && !self.zoomed {
            self.zoomed_at = input.now;
        }
        self.zoomed = input.zoomed;

        // ---- target memory (visible frames only) ----
        if let Some(t) = input.target {
            if self.seen_entity != Some(t.entity) {
                // New enemy: reset the trigger but TRANSFER any spun-up
                // charge (anticipatory precharge carries onto acquisition).
                self.acquired_at = input.now;
            }
            self.seen_entity = Some(t.entity);
            self.seen_at = input.now;
            self.seen_origin = t.origin;
            self.seen_velocity = t.velocity;
            self.gauss
                .observe(t.entity, t.origin, t.velocity, input.now);
        } else if self.seen_entity.is_some() && input.now - self.seen_at > MEMORY_TIME {
            self.seen_entity = None;
            self.gauss.clear();
        }
        // Trigger/selection discipline needs the enemy visible right now;
        // the memory snapshot only extends aim tracking for MEMORY_TIME.
        let visible = input.target.is_some();
        let engaged = self.seen_entity.is_some() && input.now - self.seen_at <= MEMORY_TIME;
        let dist = if engaged {
            (self.seen_origin - input.eye).length()
        } else {
            0.0
        };

        // Holster before GoldSrc can overload or force a shot on empty cells,
        // even when the target changes on this frame.
        if self.charge > 0.0
            && (input.cells <= 2.0 || input.now - self.charge_started_at >= GAUSS_CHARGE_MAX_HOLD)
        {
            if let Some(s) = self.sound {
                self.sound_charge_block = Some((s.slot, input.now + SOUND_CHARGE_COOLDOWN));
            }
            self.cancel_charge(&input, dist, &mut atk);
            atk.angles = self.aim;
            return atk;
        }

        // ---- weapon selection ----
        let desired = self.choose(&input, dist, visible, geo);
        if desired != input.weapon {
            atk.selection = Some(desired);
            self.fire_ok_at = self.fire_ok_at.max(input.now + SWITCH_TIME);
            if desired != "weapon_gauss" {
                self.charge = 0.0;
            }
        }
        let w = wpn(desired).copied().unwrap_or(WEAPONS[1]);
        let active = desired == input.weapon;

        // ---- reload: empty clip first, top-up when nobody is watching ----
        let mag = self.ammo_for(&input, desired);
        let needs_reload = match mag {
            Some(a) if a.clip >= 0 => {
                a.clip == 0 && a.reserve > 0
                    || (!engaged && a.reserve > 0 && a.clip * 4 < default_clip(desired))
            }
            _ => false,
        };
        if needs_reload {
            atk.buttons |= IN_RELOAD;
            self.fire_ok_at = self.fire_ok_at.max(input.now + RELOAD_TIME);
        }

        // ---- crossbow scope discipline ----
        // Medium/long range: zoom in with a single IN_ATTACK2 pulse, wait
        // for the actual zoomed FOV plus a settle delay, then fire the
        // hitscan without lead. Close defense stays unscoped with bolt lead.
        let scoped = desired == "weapon_crossbow"
            && input.weapon == "weapon_crossbow"
            && input.zoomed
            && input.now >= self.zoomed_at + SCOPE_SETTLE;
        if desired == "weapon_crossbow" && input.weapon == "weapon_crossbow" {
            let want_zoom = visible && dist >= CROSSBOW_SCOPE_RANGE && !input.zoomed;
            let want_unzoom = input.zoomed && !visible;
            if (want_zoom || want_unzoom) && input.now >= self.scope_pulse_at + SCOPE_PULSE_COOLDOWN
            {
                atk.buttons |= IN_ATTACK2;
                self.scope_pulse_at = input.now;
            }
        }

        // Sound-only engagement: a fresh repeated moving heard track with the
        // gauss in hand earns a charged wallbang; visible targets always
        // outrank it and it never touches the visual memory above.
        let sound_strong = self.sound_strong(input.now);
        // After losing sight, a fresh strong heard contact for the same
        // slot, newer than the last sight, re-engages the gauss for a
        // wallbang immediately (even inside MEMORY_TIME). A visible target
        // always outranks the heard track.
        let same_slot_fresh = self.seen_entity.is_none()
            || self
                .sound
                .as_ref()
                .is_some_and(|s| Some(s.slot) == self.seen_entity && s.at > self.seen_at);
        // Hold only on continuing evidence; once spun up, cells burning
        // below GAUSS_MIN_CELLS must not drop the charge — only depletion
        // (a release needs two cells) does.
        let cells_ok = input.cells >= GAUSS_MIN_CELLS || (self.charge > 0.0 && input.cells > 2.0);
        let sound_engaged = input.target.is_none()
            && sound_strong
            && same_slot_fresh
            && desired == "weapon_gauss"
            && cells_ok;

        if self.charge > 0.0 && !engaged && !sound_engaged {
            // Memory expired with the charge still spun up: the only safe
            // cancel is a weapon switch (a switch cancels it in game).
            if sound_strong {
                // Sound-driven charge died with the track: cooldown the slot.
                if let Some(s) = self.sound {
                    self.sound_charge_block = Some((s.slot, input.now + SOUND_CHARGE_COOLDOWN));
                }
            }
            self.cancel_charge(&input, dist, &mut atk);
        }
        if !engaged && !sound_engaged {
            atk.angles = self.aim;
            return atk;
        }
        if sound_engaged {
            let s = self.sound.unwrap();
            self.gauss.observe_sound(s.slot, s.pos, s.velocity, s.at);
            // Extrapolate the heard velocity to the charge release.
            let horizon = ((GAUSS_WALL_CHARGE - self.charge) / GAUSS_SPIN_RATE).max(0.0);
            let aplan = self.gauss.plan_audio(input.eye, input.now, horizon, geo);
            let aim_point = aplan.as_ref().map_or(s.pos, |sh| sh.aim);
            let desired_angles = angles_from_dir(aim_point - input.eye);
            let err = self.track(desired_angles, profile, dt);
            atk.angles = self.aim;
            let tolerance = ((4.0 - profile.aim as f32 * 0.25).max(1.0) * 2.0 / 3.0).max(0.5);
            if active && !needs_reload && input.now >= self.fire_ok_at {
                self.sound_step(&input, dt, err, tolerance, aplan, &mut atk);
            }
            return atk;
        }

        // ---- aim point (face the wall while placing a tripmine) ----
        // Gauss uses the beam planner's Shot.aim: it accounts for the target's
        // predicted position and, for wallbangs, the far wall face.
        let plan = if desired == "weapon_gauss"
            && (input.cells >= GAUSS_MIN_CELLS || (self.charge > 0.0 && input.cells > 2.0))
        {
            // Remaining spin-up time, not elapsed: shrinks as the charge
            // grows. A hidden (memory) target is re-engaged through the
            // wall, so the release lands at GAUSS_WALL_CHARGE; the planner's
            // own memory filter expires the track and drops the plan.
            let horizon = if self.charge > 0.0 {
                let release = if visible {
                    GAUSS_SHOT_CHARGE
                } else {
                    GAUSS_WALL_CHARGE
                };
                ((release - self.charge) / GAUSS_SPIN_RATE).max(0.1)
            } else if visible {
                GAUSS_PLAN_HORIZON
            } else {
                GAUSS_WALL_CHARGE / GAUSS_SPIN_RATE
            };
            self.gauss.plan(input.eye, input.now, horizon, geo)
        } else {
            None
        };
        let aim_point = match self.trapping {
            Some(point) if desired == "weapon_tripmine" => point,
            _ => match plan.as_ref() {
                Some(shot) if desired == "weapon_gauss" => shot.aim,
                // Track the hitscan point while the scope settles; only
                // the trigger waits for the full settle interval.
                _ => self.aim_point(
                    desired,
                    dist,
                    input.eye,
                    input.velocity,
                    desired == "weapon_crossbow" && input.zoomed,
                ),
            },
        };
        let desired_angles = angles_from_dir(aim_point - input.eye);

        let err = self.track(desired_angles, profile, dt);
        atk.angles = self.aim;

        if !active || needs_reload {
            return atk;
        }

        let reaction = (0.45 - profile.senses as f32 * 0.035).max(0.1);
        let tolerance =
            ((4.0 - profile.aim as f32 * 0.25).max(1.0) * w.aim_tolerance / 3.0).max(0.5);
        let can_fire = visible
            && err <= tolerance
            && input.now >= self.acquired_at + reaction
            && input.now >= self.fire_ok_at
            && !needs_reload
            && mag.map_or(true, |a| a.clip != 0 || a.clip < 0);

        // Scoped crossbow: only release after the zoom applied and settled;
        // waiting (or the zoom pulse itself) never fires the bolt.
        if desired == "weapon_crossbow" && dist >= CROSSBOW_SCOPE_RANGE && !scoped {
            return atk;
        }
        if desired == "weapon_gauss" {
            self.gauss_step(
                &input, dt, dist, err, tolerance, can_fire, visible, plan, &mut atk,
            );
            return atk;
        }

        // ---- conventional weapons: never fire through walls ----
        // Real HLDS reports the enemy itself as the trace hit (fraction < 1);
        // only a world/entity hit that is NOT the target blocks the shot.
        let tr = geo.trace(input.eye, aim_point);
        let clear_line = tr.fraction >= 0.999 || self.seen_entity.is_some_and(|e| tr.hit == e);
        if !can_fire || !clear_line {
            return atk;
        }
        if input.now < self.last_shot_at + w.interval {
            return atk;
        }
        // RPG suicide guard: never fire the rocket too close.
        if dist < w.min_range {
            return atk;
        }
        atk.buttons |= self.fire_buttons(&input, desired, dist, input.eye);
        self.last_shot_at = input.now;
        atk
    }

    /// Spring-damper aim tracking: acceleration is limited for smooth swings,
    /// velocity at the skill-scaled max speed, damping grows with skill
    /// (critically damped at aim 10, so the top skill never overshoots).
    /// Substepped at fixed 1/120 s: the trajectory does not depend on tick rate.
    fn track(&mut self, desired: Vec2, profile: &Profile, dt: f32) -> f32 {
        let s = profile.aim as f32;
        let max_speed = 180.0 + s * 60.0;
        let max_accel = 3000.0 + s * 400.0;
        let wn = 9.0 + s * 0.8;
        let zeta = (0.6 + s * 0.04).min(1.0);
        let mut left = dt;
        while left > 1e-6 {
            let step = left.min(1.0 / 120.0);
            left -= step;
            let delta = Vec2::new(desired.x - self.aim.x, angle_delta(self.aim.y, desired.y));
            let accel = delta * (wn * wn) - self.aim_vel * (2.0 * zeta * wn);
            self.aim_vel = (self.aim_vel + accel.clamp_length_max(max_accel) * step)
                .clamp_length_max(max_speed);
            self.aim += self.aim_vel * step;
            self.aim.x = self.aim.x.clamp(-89.0, 89.0);
        }
        // Trigger discipline must use the angles sent with this command.
        Vec2::new(desired.x - self.aim.x, angle_delta(self.aim.y, desired.y)).length()
    }

    /// Weapon to hold this tick: satchel detonation first, then utilities,
    /// then the range-band selection. Tripmine placement happens when idle.
    fn choose(
        &mut self,
        input: &Input,
        dist: f32,
        engaged: bool,
        geo: &impl Geometry,
    ) -> &'static str {
        // Detonate a thrown satchel as soon as the enemy wanders near it.
        if let Some((point, thrown_at)) = self.satchel {
            let near = engaged && self.seen_origin.distance(point) < 150.0;
            // Detonate when the enemy wanders near, or stale after 6 s.
            if near || input.now >= thrown_at + 6.0 {
                if input.weapon == "weapon_satchel" {
                    // Detonation happens on the trigger step; keep holding.
                    if input.now >= thrown_at + 0.5 {
                        return "weapon_satchel";
                    }
                } else {
                    return "weapon_satchel";
                }
            }
        }

        // Idle: plant a tripmine on a nearby wall, then return to the fight.
        if !engaged
            && input.now >= self.next_trap_at
            && self.trapping.is_none()
            && self.has_ammo(input, "weapon_tripmine")
        {
            let back = Vec3::new(-self.aim.y.cos(), -self.aim.y.sin(), 0.0);
            let probe = geo.trace(input.eye, input.eye + back * 64.0);
            if probe.fraction < 0.999 {
                self.trapping = Some(probe.end);
            }
        }
        if let Some(point) = self.trapping {
            if input.weapon != "weapon_tripmine" {
                return "weapon_tripmine";
            }
            if input.now >= self.fire_ok_at {
                // Placed: aim handled in step(); back to normal.
                self.trapping = None;
                self.next_trap_at = input.now + 15.0;
                self.last_shot_at = input.now;
            } else {
                self.trapping = Some(point);
                return "weapon_tripmine";
            }
        }

        if input.target.is_none() {
            // A strong sound track with the gauss available: pull the gauss
            // for a possible charged wallbang. Mid-hold the charge burns
            // cells below GAUSS_MIN_CELLS: keep
            // the gauss out while it can still release (two cells per shot).
            let cells_ok =
                input.cells >= GAUSS_MIN_CELLS || (self.charge > 0.0 && input.cells > 2.0);
            if self.sound_strong(input.now) && input.has_gauss && cells_ok {
                return "weapon_gauss";
            }
            // Keep the gun that is already in hand while nothing is visible;
            // only swap when it can no longer fire at all.
            let keep = match input.weapon {
                "weapon_gauss" => cells_ok,
                w => self.has_ammo(input, w),
            };
            return if keep {
                input.weapon
            } else {
                self.select(input, dist)
            };
        }

        let now = input.now;
        // MP5 grenade launcher at mid range.
        if desired_grenade(self, input, dist, now) {
            return "weapon_9mmAR";
        }
        if (300.0..=1200.0).contains(&dist)
            && now >= self.next_nade_at
            && self.has_ammo(input, "weapon_handgrenade")
        {
            self.next_nade_at = now + 8.0;
            return "weapon_handgrenade";
        }
        if (150.0..=800.0).contains(&dist)
            && now >= self.next_snark_at
            && self.has_ammo(input, "weapon_snark")
        {
            self.next_snark_at = now + 10.0;
            return "weapon_snark";
        }
        if now >= self.next_satchel_at
            && self.has_ammo(input, "weapon_satchel")
            && self.satchel.is_none()
        {
            self.next_satchel_at = now + 12.0;
            return "weapon_satchel";
        }
        self.select(input, dist)
    }

    /// Drop the current charge by selecting a real, carried non-gauss
    /// weapon (a switch cancels the in-game spin-up before any release).
    fn cancel_charge(&mut self, input: &Input, dist: f32, atk: &mut Attack) {
        self.charge = 0.0;
        atk.selection = Some(self.fallback(input, dist));
        self.fire_ok_at = self.fire_ok_at.max(input.now + SWITCH_TIME);
    }

    /// Brain-side forget: drop the sound track for `slot` (e.g. the enemy
    /// died or the slot despawned). Any active charge is left for the next
    /// tick's normal cancellation path.
    pub(crate) fn forget_sound(&mut self, slot: i32) {
        if self.sound.is_some_and(|s| s.slot == slot) {
            self.sound = None;
        }
        if self.sound_charge_block.is_some_and(|(s, _)| s == slot) {
            self.sound_charge_block = None;
        }
    }

    /// True while the fused sound track is fresh, repeated and moving.
    fn sound_strong(&self, now: f32) -> bool {
        self.sound.as_ref().is_some_and(|s| {
            s.events >= 2 && now - s.at <= SOUND_TTL && s.velocity.length() >= SOUND_MIN_SPEED
        })
    }

    /// Aim point for the weapon about to fire.
    fn aim_point(&self, desired: &str, dist: f32, eye: Vec3, own_vel: Vec3, scoped: bool) -> Vec3 {
        let w = wpn(desired).copied().unwrap_or(WEAPONS[1]);
        let mut point = if w.lead_speed > 0.0 && !scoped {
            // Lead moving targets for projectiles (crossbow, RPG, hornets),
            // relative to the shooter's own motion. The scoped crossbow is
            // hitscan: no lead.
            lead(
                eye,
                self.seen_origin,
                self.seen_velocity - own_vel,
                w.lead_speed,
            )
        } else {
            self.seen_origin
        };
        if w.arc > 0.0 {
            // Lobbed throws: aim above the target.
            point.z += dist * w.arc;
        }
        point
    }

    /// Trigger logic for the sound-only gauss engagement. Fires only on a
    /// confident through-wall plan; single, stale, or unpenetrable tracks
    /// are aimed at but never shot.
    fn sound_step(
        &mut self,
        input: &Input,
        dt: f32,
        err: f32,
        tolerance: f32,
        aplan: Option<crate::gauss::Shot>,
        atk: &mut Attack,
    ) {
        atk.tracking_sound = true;
        let good = aplan
            .as_ref()
            .is_some_and(|s| s.through_wall && s.confidence >= WALLBANG_CONFIDENCE);
        if self.charge > 0.0 {
            if !good {
                // Anticipatory hold: credible approach but no wallbang plan
                // yet. Keep spinning aimed at the track; release still
                // requires a valid plan, the cap above bounds the hold.
                self.charge = (self.charge + GAUSS_SPIN_RATE * dt).min(GAUSS_SAFE_CHARGE);
                atk.buttons |= IN_ATTACK2;
                return;
            }
            let need = GAUSS_WALL_CHARGE
                .min((input.cells - 2.0).max(0.0))
                .max(2.0)
                .min(GAUSS_SAFE_CHARGE);
            if self.charge < need {
                // Hold through the whole spin-up: aim error must not cancel it.
                self.charge = (self.charge + GAUSS_SPIN_RATE * dt).min(GAUSS_SAFE_CHARGE);
                atk.buttons |= IN_ATTACK2;
            } else if err <= tolerance {
                // Release: fully charged and aimed; the beam goes through.
                self.charge = 0.0;
                self.last_shot_at = input.now;
            } else {
                // Fully charged, still swinging onto the track: keep holding.
                atk.buttons |= IN_ATTACK2;
            }
            return;
        }
        let can_precharge = err <= tolerance
            && input.cells >= GAUSS_PRECHARGE_CELLS
            // A real cancel route must exist before we spin up at all.
            && self.ammo_for(input, self.fallback(input, 0.0)).is_some()
            && !self.sound_charge_block.is_some_and(|(slot, until)| {
                input.now < until && self.sound.is_some_and(|s| s.slot == slot)
            });
        if good && err <= tolerance {
            // Valid wallbang plan: the original charged shot.
            self.charge = GAUSS_SPIN_RATE * 0.016;
            self.charge_started_at = input.now;
            atk.buttons |= IN_ATTACK2;
            self.last_shot_at = input.now;
            return;
        }
        if can_precharge {
            // Anticipatory precharge on a fresh repeated moving audible
            // approach, even without a wallbang plan; never fired blind.
            self.charge = GAUSS_SPIN_RATE * 0.016;
            self.charge_started_at = input.now;
            atk.buttons |= IN_ATTACK2;
            self.last_shot_at = input.now;
        }
    }

    /// Button pattern for one conventional shot, honoring secondary modes.
    fn fire_buttons(&mut self, input: &Input, desired: &'static str, dist: f32, eye: Vec3) -> u16 {
        match desired {
            // Double-barrel blast point blank.
            "weapon_shotgun" if dist < 200.0 => IN_ATTACK2,
            // MP5 grenade launcher at mid range, bullets otherwise.
            "weapon_9mmAR"
                if dist >= 600.0 && dist < 1500.0 && self.has_secondary(input, "weapon_9mmAR") =>
            {
                self.last_shot_at += 0.5; // grenades reload slower
                IN_ATTACK2
            }
            "weapon_satchel" => {
                if self.satchel.is_none() {
                    // Throw toward the enemy; detonation comes later.
                    let throw = lead(eye, self.seen_origin, self.seen_velocity, 500.0);
                    self.satchel = Some((throw, input.now));
                    IN_ATTACK
                } else {
                    // Detonate.
                    self.satchel = None;
                    IN_ATTACK2
                }
            }
            "weapon_tripmine" => IN_ATTACK,
            _ => IN_ATTACK,
        }
    }

    /// Gauss trigger logic. HLDM: IN_ATTACK = instant 2-cell shot,
    /// IN_ATTACK2 = hold to charge, release fires the charged beam.
    fn gauss_step(
        &mut self,
        input: &Input,
        dt: f32,
        dist: f32,
        err: f32,
        tolerance: f32,
        can_fire: bool,
        visible: bool,
        plan: Option<crate::gauss::Shot>,
        atk: &mut Attack,
    ) {
        // A confident through-wall plan survives the target hiding behind the
        // wall: the beam is aimed at the last-seen prediction, not at a
        // stale open-space guess. Direct sniping needs the target visible.
        let wallbang = plan
            .as_ref()
            .is_some_and(|s| s.through_wall && s.confidence >= WALLBANG_CONFIDENCE);
        // Once committed, a shot through this wall stays valid until the wall
        // itself stops being penetrable or the target goes fully stale.
        let through_wall = plan.as_ref().is_some_and(|s| s.through_wall);
        let snipe = visible
            && dist >= GAUSS_SNIP_RANGE
            && plan
                .as_ref()
                .is_some_and(|s| !s.through_wall && s.confidence >= 0.6);

        if self.charge > 0.0 {
            // Charge in progress: the beam must stay safe, or abort by
            // switching weapons (a switch cancels the spin in game). A
            // transferred anticipatory charge releases on a direct visible
            // LOS shot as well.
            let direct_visible = visible && plan.as_ref().is_some_and(|s| !s.through_wall);
            let safe = through_wall || snipe || direct_visible;
            if !safe || err > tolerance * 2.0 {
                self.cancel_charge(input, dist, atk);
                return;
            }
            let need = if through_wall {
                GAUSS_WALL_CHARGE
            } else {
                GAUSS_SHOT_CHARGE
            };
            let need = need.min((input.cells - 2.0).max(0.0)).max(2.0);
            if self.charge < need.min(GAUSS_SAFE_CHARGE) {
                self.charge = (self.charge + GAUSS_SPIN_RATE * dt).min(GAUSS_SAFE_CHARGE);
                atk.buttons |= IN_ATTACK2; // hold to keep charging
            } else if (through_wall && err <= tolerance) || can_fire {
                // Release: charged, aimed, reaction window passed.
                self.charge = 0.0;
                self.last_shot_at = input.now;
            } else {
                // Charged but the trigger gate (reaction/aim) is pending.
                atk.buttons |= IN_ATTACK2;
            }
            return;
        }

        if !can_fire && !wallbang {
            return;
        }
        if wallbang || snipe {
            // Start spinning up.
            self.charge = GAUSS_SPIN_RATE * 0.016;
            self.charge_started_at = input.now;
            atk.buttons |= IN_ATTACK2;
            self.last_shot_at = input.now;
            return;
        }
        // No plan worth charging: instant 2-cell shots.
        if input.cells >= 4.0 && input.now >= self.last_shot_at + GAUSS_TAP_INTERVAL {
            atk.buttons |= IN_ATTACK;
            self.last_shot_at = input.now;
        }
    }
}

fn desired_grenade(c: &Combat, input: &Input, dist: f32, now: f32) -> bool {
    (600.0..1500.0).contains(&dist)
        && c.has_secondary(input, "weapon_9mmAR")
        && now >= c.last_shot_at + 1.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::Trace;

    /// Open space.
    struct Clear;
    impl Geometry for Clear {
        fn trace(&self, _from: Vec3, to: Vec3) -> Trace {
            Trace {
                fraction: 1.0,
                end: to,
                normal: Vec3::ZERO,
                start_solid: false,
                all_solid: false,
                hit: -1,
            }
        }
        fn hull(&self, from: Vec3, to: Vec3, _duck: bool) -> Trace {
            self.trace(from, to)
        }
        fn hazardous(&self, _point: Vec3) -> bool {
            false
        }
    }

    /// A thin solid slab crossing the x axis between x=300 and x=320
    /// (entry plane at 300, exit at 320), enough for gauss penetration.
    struct Wall;
    /// A thick slab the gauss cannot penetrate.
    struct Thick;
    fn wall_trace(from: Vec3, to: Vec3, enter: f32, exit: f32) -> Trace {
        let solid = |x: f32| (enter..=exit).contains(&x);
        if solid(from.x) {
            return Trace {
                fraction: 0.0,
                end: from,
                normal: Vec3::NEG_X,
                start_solid: true,
                all_solid: true,
                hit: 0,
            };
        }
        let (lo, _hi, dir) = if to.x > from.x {
            (enter, exit, 1.0)
        } else {
            (exit, enter, -1.0)
        };
        let crossing = (from.x - lo) * dir < 0.0 && (to.x - lo) * dir >= 0.0;
        if !crossing {
            return Trace {
                fraction: 1.0,
                end: to,
                normal: Vec3::ZERO,
                start_solid: false,
                all_solid: false,
                hit: -1,
            };
        }
        let t = (lo - from.x) / (to.x - from.x);
        let normal = if dir > 0.0 { Vec3::NEG_X } else { Vec3::X };
        Trace {
            fraction: t,
            end: from + (to - from) * t,
            normal,
            start_solid: false,
            all_solid: false,
            hit: 0,
        }
    }
    impl Geometry for Wall {
        fn trace(&self, from: Vec3, to: Vec3) -> Trace {
            wall_trace(from, to, 300.0, 320.0)
        }
        fn hull(&self, from: Vec3, to: Vec3, _duck: bool) -> Trace {
            self.trace(from, to)
        }
        fn hazardous(&self, _point: Vec3) -> bool {
            false
        }
    }
    impl Geometry for Thick {
        fn trace(&self, from: Vec3, to: Vec3) -> Trace {
            wall_trace(from, to, 280.0, 420.0)
        }
        fn hull(&self, from: Vec3, to: Vec3, _duck: bool) -> Trace {
            self.trace(from, to)
        }
        fn hazardous(&self, _point: Vec3) -> bool {
            false
        }
    }

    fn profile(aim: u8, senses: u8) -> Profile {
        Profile {
            name: "t".into(),
            model: "gordon".into(),
            aim,
            aggression: 5,
            senses,
            chat: 1,
        }
    }

    const TEST_AMMO: [Ammo; 5] = [
        Ammo {
            classname: "weapon_9mmAR",
            clip: 40,
            reserve: 90,
            secondary: 0,
        },
        Ammo {
            classname: "weapon_357",
            clip: 6,
            reserve: 30,
            secondary: 0,
        },
        Ammo {
            classname: "weapon_shotgun",
            clip: 8,
            reserve: 20,
            secondary: 0,
        },
        Ammo {
            classname: "weapon_gauss",
            clip: -1,
            reserve: 0,
            secondary: 0,
        },
        Ammo {
            classname: "weapon_crossbow",
            clip: 1,
            reserve: 10,
            secondary: 0,
        },
    ];

    fn input<'a>(now: f32, yaw: f32, target: Option<Target>, ammo: &'a [Ammo]) -> Input<'a> {
        Input {
            now,
            eye: Vec3::ZERO,
            angles: Vec2::new(0.0, yaw),
            velocity: Vec3::ZERO,
            weapon: "weapon_gauss",
            cells: 100.0,
            has_gauss: true,
            ammo,
            target,
            heard: None,
            zoomed: false,
        }
    }

    fn heard_contact(
        slot: i32,
        pos: Vec3,
        vel: Vec3,
        at: f32,
        kind: Kind,
    ) -> crate::hearing::Contact {
        crate::hearing::Contact {
            slot,
            pos,
            velocity: vel,
            kind,
            at,
            confident: true,
        }
    }

    #[test]
    fn heard_enemy_gets_charged_wallbang_with_tracking_sound() {
        let mut c = Combat::default();
        let p = profile(9, 9);
        let mut now = 10.0;
        let mut held = 0usize;
        let mut released = false;
        let mut tracked = false;
        for i in 0..300 {
            now += 0.016;
            // A running enemy heard through the wall every ~0.3 s.
            let ct = (i % 19 == 0).then(|| {
                heard_contact(
                    3,
                    Vec3::new(1000.0, (now - 10.0) * 250.0, 0.0),
                    Vec3::new(0.0, 250.0, 0.0),
                    now,
                    Kind::Step,
                )
            });
            let mut inp = input(now, 0.0, None, &TEST_AMMO);
            inp.heard = ct;
            let atk = c.step(inp, &p, &Wall);
            if atk.tracking_sound {
                tracked = true;
            }
            if atk.buttons & IN_ATTACK2 != 0 {
                held += 1;
            } else if held > 0 {
                released = true;
                assert_eq!(atk.buttons & IN_ATTACK, 0, "release carries no buttons");
                break;
            }
        }
        assert!(
            tracked,
            "must signal tracking_sound while aiming audio plan"
        );
        assert!(held >= 2, "charge must hold secondary fire, held={held}");
        assert!(released, "charged beam must release");
    }

    #[test]
    fn single_heard_event_never_fires() {
        let mut c = Combat::default();
        let p = profile(9, 9);
        let mut inp = input(10.0, 0.0, None, &TEST_AMMO);
        inp.heard = Some(heard_contact(
            3,
            Vec3::new(1000.0, 0.0, 0.0),
            Vec3::new(0.0, 250.0, 0.0),
            10.0,
            Kind::Step,
        ));
        let atk = c.step(inp, &p, &Wall);
        assert_eq!(atk.buttons & (IN_ATTACK | IN_ATTACK2), 0);
        // No follow-up contact: still a single event, never a shot.
        for tick in 1..30 {
            let mut same = input(10.0 + tick as f32 * 0.01, 0.0, None, &TEST_AMMO);
            same.heard = Some(heard_contact(
                3,
                Vec3::X * 1000.0,
                Vec3::Y * 250.0,
                10.0,
                Kind::Step,
            ));
            assert_eq!(
                c.step(same, &p, &Wall).buttons & (IN_ATTACK | IN_ATTACK2),
                0
            );
        }
        let atk = c.step(input(10.3, 0.0, None, &TEST_AMMO), &p, &Wall);
        assert_eq!(atk.buttons & (IN_ATTACK | IN_ATTACK2), 0);
    }

    #[test]
    fn damage_only_and_stale_tracks_never_fire() {
        let mut c = Combat::default();
        let p = profile(9, 9);
        // Repeated confident Damage contacts: pain is not a firing track.
        for i in 0..3 {
            let now = 10.0 + i as f32 * 0.3;
            let mut inp = input(now, 0.0, None, &TEST_AMMO);
            inp.heard = Some(heard_contact(
                4,
                Vec3::new(1000.0, 0.0, 0.0),
                Vec3::new(0.0, 250.0, 0.0),
                now,
                Kind::Damage,
            ));
            let atk = c.step(inp, &p, &Wall);
            assert_eq!(atk.buttons & (IN_ATTACK | IN_ATTACK2), 0);
        }
        // Stale track: no new sounds after 10.6, nothing fires at 12.0.
        let atk = c.step(input(12.0, 0.0, None, &TEST_AMMO), &p, &Wall);
        assert_eq!(atk.buttons & (IN_ATTACK | IN_ATTACK2), 0);
    }

    #[test]
    fn thick_wall_precharge_holds_but_never_fires_and_times_out() {
        let mut c = Combat::default();
        let p = profile(9, 9);
        let mut now = 10.0;
        let mut aimed = false;
        let mut held = 0usize;
        let mut hold_started = 0.0f32;
        let mut cancelled = false;
        for i in 0..720 {
            now += 0.016;
            let ct = (i % 19 == 0).then(|| {
                heard_contact(
                    3,
                    Vec3::new(1000.0, (now - 10.0) * 250.0, 0.0),
                    Vec3::new(0.0, 250.0, 0.0),
                    now,
                    Kind::Step,
                )
            });
            let mut inp = input(now, 0.0, None, &TEST_AMMO);
            inp.heard = ct;
            let atk = c.step(inp, &p, &Thick);
            aimed |= atk.tracking_sound;
            assert_eq!(
                atk.buttons & IN_ATTACK,
                0,
                "a thick wall is never penetrated blind"
            );
            if atk.buttons & IN_ATTACK2 != 0 {
                held += 1;
            } else if held > 0 {
                // Intentional hold ended: bounded by the real-time cap and
                // cancelled via a real non-gauss weapon selection.
                assert!(
                    atk.selection.is_some_and(|s| s != "weapon_gauss"),
                    "timeout cancels via non-gauss weapon"
                );
                assert!(
                    now - hold_started >= GAUSS_CHARGE_MAX_HOLD - 0.5,
                    "hold actually runs to the real-time cap"
                );
                assert!(
                    now - hold_started < GAUSS_CHARGE_MAX_HOLD + 0.3,
                    "hold respects the ~9.5s real-time cap (10s overload)"
                );
                cancelled = true;
                break;
            }
            if held == 1 {
                hold_started = now;
            }
        }
        assert!(aimed, "audio track still steers the aim");
        assert!(
            held >= 2,
            "anticipatory hold behind thick cover, held={held}"
        );
        assert!(cancelled, "no permanent hold: cap must cancel the charge");
    }

    #[test]
    fn renewed_heard_track_inside_memory_reengages_then_stale_cancels() {
        let mut c = Combat::default();
        let p = profile(9, 9);
        let mut now = 10.0;
        // See the enemy once so a visual memory exists.
        c.step(
            input(now, 0.0, Some(enemy(1000.0, 3)), &TEST_AMMO),
            &p,
            &Wall,
        );
        // Lose sight; inside MEMORY_TIME a fresh strong same-slot heard
        // track, newer than the last sight, re-engages the gauss at once.
        let seen_at = now;
        let mut reengaged = false;
        let mut held = 0usize;
        for i in 0..30 {
            now += 0.016;
            let ct = (i % 5 == 0).then(|| {
                heard_contact(
                    3,
                    Vec3::new(1000.0, (now - 10.0) * 250.0, 0.0),
                    Vec3::new(0.0, 250.0, 0.0),
                    now,
                    Kind::Step,
                )
            });
            let mut inp = input(now, 0.0, None, &TEST_AMMO);
            inp.heard = ct;
            let atk = c.step(inp, &p, &Wall);
            assert_eq!(atk.buttons & IN_ATTACK, 0, "never a blind primary shot");
            if atk.tracking_sound && now - seen_at < MEMORY_TIME {
                reengaged = true;
            }
            if atk.buttons & IN_ATTACK2 != 0 {
                held += 1;
            }
        }
        assert!(
            reengaged,
            "fresh same-slot heard contact re-engages inside MEMORY_TIME"
        );
        assert!(
            held >= 2,
            "charge spins up on the renewed track, held={held}"
        );
        // Evidence dies (no more hearing from ~10.5, memory expires at
        // seen_at+2.0): re-arms while evidence is still fresh are fine,
        // but past the memory horizon nothing may hold or fire again.
        let mut held_any = false;
        let mut last_attack2 = 0.0f32;
        for _ in 0..260 {
            now += 0.016;
            let atk = c.step(input(now, 0.0, None, &TEST_AMMO), &p, &Wall);
            assert_eq!(
                atk.buttons & IN_ATTACK,
                0,
                "stale renewed track: never released blind"
            );
            if atk.buttons & IN_ATTACK2 != 0 {
                held_any = true;
                last_attack2 = now;
            }
            if now > seen_at + MEMORY_TIME + 0.5 {
                assert_eq!(
                    atk.buttons & (IN_ATTACK | IN_ATTACK2),
                    0,
                    "past the evidence horizon nothing holds or fires"
                );
            }
        }
        assert!(held_any, "hold was live when the track died");
        assert!(
            last_attack2 <= seen_at + MEMORY_TIME + 0.5,
            "no charge held past the memory horizon, last={last_attack2}"
        );
    }

    #[test]
    fn sound_charge_cooldown_blocks_same_sound() {
        let mut c = Combat::default();
        let p = profile(9, 9);
        let mut now = 10.0;
        // Spin an anticipatory charge until the cap cancels it.
        let mut timed_out = false;
        let mut held = 0usize;
        for i in 0..720 {
            now += 0.016;
            let ct = (i % 19 == 0).then(|| {
                heard_contact(
                    3,
                    Vec3::new(1000.0, 0.0, 0.0),
                    Vec3::new(0.0, 250.0, 0.0),
                    now,
                    Kind::Step,
                )
            });
            let mut inp = input(now, 0.0, None, &TEST_AMMO);
            inp.heard = ct;
            let atk = c.step(inp, &p, &Thick);
            assert_eq!(atk.buttons & IN_ATTACK, 0, "never a blind primary shot");
            if atk.buttons & IN_ATTACK2 != 0 {
                held += 1;
                continue;
            }
            if held > 0 && atk.selection.is_some_and(|s| s != "weapon_gauss") {
                timed_out = true;
                break;
            }
        }
        assert!(held >= 2, "anticipatory charge must have spun up");
        assert!(timed_out, "charge must time out before the cooldown test");
        // Same sound continues: no new anticipatory charge inside the cooldown.
        let mut rechaged = false;
        for i in 0..60 {
            now += 0.016;
            let ct = (i % 19 == 0).then(|| {
                heard_contact(
                    3,
                    Vec3::new(1000.0, 0.0, 0.0),
                    Vec3::new(0.0, 250.0, 0.0),
                    now,
                    Kind::Step,
                )
            });
            let mut inp = input(now, 0.0, None, &TEST_AMMO);
            inp.heard = ct;
            let atk = c.step(inp, &p, &Thick);
            assert_eq!(
                atk.buttons & IN_ATTACK2,
                0,
                "cooldown prevents a repeated charge on the same sound"
            );
            rechaged |= atk.buttons & IN_ATTACK2 != 0;
        }
        assert!(!rechaged);
    }

    #[test]
    fn charging_survives_ammo_burn_but_holsters_before_depletion() {
        let mut c = Combat::default();
        for i in 0..=120 {
            let now = 10.0 + i as f32 * 0.01;
            let mut inp = input(now, 0.0, None, &TEST_AMMO);
            inp.heard = Some(heard_contact(
                3,
                Vec3::X * (800.0 - i as f32),
                -Vec3::X * 100.0,
                now,
                Kind::Step,
            ));
            inp.cells = if i < 60 {
                14.0
            } else if i < 120 {
                8.0
            } else {
                2.0
            };
            let a = c.step(inp, &profile(9, 9), &Thick);
            if i == 120 {
                assert_eq!(a.buttons & (IN_ATTACK | IN_ATTACK2), 0);
                assert!(a.selection.is_some_and(|w| w != "weapon_gauss"));
            } else if i >= 60 {
                assert_ne!(a.buttons & IN_ATTACK2, 0);
            }
        }
    }

    #[test]
    fn precharge_requires_spare_cells_and_a_carried_cancel_weapon() {
        for (cells, ammo) in [(13.0, &TEST_AMMO[..]), (50.0, &[][..])] {
            let mut c = Combat::default();
            for i in 0..100 {
                let now = 10.0 + i as f32 * 0.01;
                let mut inp = input(now, 0.0, None, ammo);
                inp.cells = cells;
                inp.heard = Some(heard_contact(
                    3,
                    Vec3::X * (800.0 - i as f32),
                    -Vec3::X * 100.0,
                    now,
                    Kind::Step,
                ));
                assert_eq!(
                    c.step(inp, &profile(9, 9), &Thick).buttons & (IN_ATTACK | IN_ATTACK2),
                    0
                );
            }
        }
    }

    #[test]
    fn stale_track_cancels_precharge_without_firing() {
        let mut c = Combat::default();
        let p = profile(9, 9);
        let mut now = 10.0;
        let mut held = 0usize;
        // Precharge behind thick cover on a repeated moving track.
        for i in 0..40 {
            now += 0.016;
            let ct = (i % 19 == 0).then(|| {
                heard_contact(
                    3,
                    Vec3::new(1000.0, 0.0, 0.0),
                    Vec3::new(0.0, 250.0, 0.0),
                    now,
                    Kind::Step,
                )
            });
            let mut inp = input(now, 0.0, None, &TEST_AMMO);
            inp.heard = ct;
            let atk = c.step(inp, &p, &Thick);
            assert_eq!(atk.buttons & IN_ATTACK, 0);
            if atk.buttons & IN_ATTACK2 != 0 {
                held += 1;
            }
        }
        assert!(held >= 2, "precharge must start, held={held}");
        // Track goes stale: the held charge is dropped via a weapon switch,
        // never released, and no further charge fires on the dead track.
        let mut now = now + 2.0;
        for _ in 0..20 {
            now += 0.016;
            let atk = c.step(input(now, 0.0, None, &TEST_AMMO), &p, &Thick);
            assert_eq!(
                atk.buttons & (IN_ATTACK | IN_ATTACK2),
                0,
                "stale track: no charge or shot"
            );
        }
    }

    #[test]
    fn heard_track_does_not_fire_conventional_weapons() {
        let mut c = Combat::default();
        let p = profile(9, 9);
        let mut now = 10.0;
        for i in 0..40 {
            now += 0.016;
            let ct = (i % 19 == 0).then(|| {
                heard_contact(
                    3,
                    Vec3::new(1000.0, 0.0, 0.0),
                    Vec3::new(0.0, 250.0, 0.0),
                    now,
                    Kind::Step,
                )
            });
            let mut inp = input(now, 0.0, None, &TEST_AMMO);
            inp.has_gauss = false;
            inp.cells = 0.0;
            inp.weapon = "weapon_357";
            inp.heard = ct;
            let atk = c.step(inp, &p, &Wall);
            assert_eq!(
                atk.buttons & (IN_ATTACK | IN_ATTACK2),
                0,
                "no weapon but the gauss reacts to sound"
            );
            assert!(!atk.tracking_sound);
        }
    }

    #[test]
    fn crossbow_zooms_once_then_fires_scoped_without_lead() {
        let mut c = Combat::default();
        let p = profile(9, 9);
        let ammo = [Ammo {
            classname: "weapon_crossbow",
            clip: 1,
            reserve: 10,
            secondary: 0,
        }];
        let mk = |now: f32, zoomed: bool, c: &mut Combat| {
            let mut inp = input(now, 0.0, Some(enemy(600.0, 1)), &ammo);
            inp.weapon = "weapon_crossbow";
            inp.has_gauss = false;
            inp.cells = 0.0;
            inp.zoomed = zoomed;
            inp.target.as_mut().unwrap().velocity = Vec3::new(0.0, 300.0, 0.0);
            c.step(inp, &p, &Clear)
        };
        let a = mk(10.0, false, &mut c);
        assert_eq!(a.buttons, IN_ATTACK2, "single zoom pulse at mid range");
        // Pulse eaten: no toggle spam inside the cooldown.
        let b = mk(10.05, false, &mut c);
        assert_eq!(b.buttons & IN_ATTACK2, 0);
        assert_eq!(b.buttons & IN_ATTACK, 0, "no bolt before the zoom applies");
        // Zoom applied: settle delay before the hitscan.
        let s = mk(10.1, true, &mut c);
        assert_eq!(s.buttons & (IN_ATTACK | IN_ATTACK2), 0);
        let d = (1..=100)
            .find_map(|tick| {
                let now = 10.1 + tick as f32 * 0.01;
                let atk = mk(now, true, &mut c);
                if now < 10.45 {
                    assert_eq!(atk.buttons & IN_ATTACK, 0);
                }
                (atk.buttons & IN_ATTACK != 0).then_some(atk)
            })
            .expect("scoped shot after settling");
        assert_eq!(d.buttons & IN_ATTACK, IN_ATTACK, "scoped hitscan fires");
        assert!(
            d.angles.y.abs() < 1.0,
            "scoped crossbow needs no lead, yaw={}",
            d.angles.y
        );
    }

    #[test]
    fn crossbow_close_defense_leads_unscoped() {
        let mut c = Combat::default();
        let p = profile(9, 9);
        let ammo = [Ammo {
            classname: "weapon_crossbow",
            clip: 1,
            reserve: 10,
            secondary: 0,
        }];
        let mut fired = false;
        let mut pulsed = false;
        let mut last_yaw = 0.0f32;
        let mut now = 10.0;
        for _ in 0..40 {
            now += 0.05;
            let mut inp = input(now, 0.0, Some(enemy(200.0, 1)), &ammo);
            inp.weapon = "weapon_crossbow";
            inp.has_gauss = false;
            inp.cells = 0.0;
            inp.target.as_mut().unwrap().velocity = Vec3::new(0.0, 300.0, 0.0);
            let atk = c.step(inp, &p, &Clear);
            if atk.buttons & IN_ATTACK2 != 0 {
                pulsed = true;
            }
            if atk.buttons & IN_ATTACK != 0 {
                fired = true;
                last_yaw = atk.angles.y;
                break;
            }
        }
        assert!(fired, "close range fires the bolt unscoped");
        assert!(!pulsed, "no scope pulse in close defense");
        assert!(
            last_yaw > 0.5,
            "unscoped bolt leads the mover, yaw={last_yaw}"
        );
    }

    #[test]
    fn crossbow_unzooms_after_combat() {
        let mut c = Combat::default();
        let p = profile(9, 9);
        let ammo = [Ammo {
            classname: "weapon_crossbow",
            clip: 1,
            reserve: 10,
            secondary: 0,
        }];
        let mut inp = input(10.0, 0.0, None, &ammo);
        inp.weapon = "weapon_crossbow";
        inp.has_gauss = false;
        inp.cells = 0.0;
        inp.zoomed = true;
        let atk = c.step(inp, &p, &Clear);
        assert_eq!(atk.buttons, IN_ATTACK2, "zoom back out after combat");
        // Single pulse: no toggle spam.
        let mut inp = input(10.05, 0.0, None, &ammo);
        inp.weapon = "weapon_crossbow";
        inp.has_gauss = false;
        inp.cells = 0.0;
        inp.zoomed = true;
        let atk = c.step(inp, &p, &Clear);
        assert_eq!(atk.buttons & IN_ATTACK2, 0);
    }

    #[test]
    fn visible_target_outranks_heard_track() {
        let mut c = Combat::default();
        let p = profile(9, 9);
        let mut now = 10.0;
        for i in 0..40 {
            now += 0.016;
            let ct = (i % 19 == 0).then(|| {
                heard_contact(
                    3,
                    Vec3::new(1000.0, 0.0, 0.0),
                    Vec3::new(0.0, 250.0, 0.0),
                    now,
                    Kind::Step,
                )
            });
            let mut inp = input(now, 0.0, Some(enemy(500.0, 1)), &TEST_AMMO);
            inp.heard = ct;
            let atk = c.step(inp, &p, &Clear);
            // The visible enemy gets the ordinary instant gauss treatment;
            // the heard slot must not spawn a wallbang charge.
            assert!(
                atk.buttons & IN_ATTACK2 == 0,
                "visible priority: no audio charge while the enemy is visible"
            );
            assert!(!atk.tracking_sound);
        }
    }

    fn enemy(dist: f32, entity: i32) -> Target {
        Target {
            entity,
            origin: Vec3::new(dist, 0.0, 0.0),
            velocity: Vec3::ZERO,
        }
    }

    #[test]
    fn reaction_delay_blocks_instant_fire() {
        let mut c = Combat::default();
        let p = profile(5, 5);
        // Aim already on target, but the trigger waits out the reaction window.
        let atk = c.step(
            input(10.0, 0.0, Some(enemy(500.0, 1)), &TEST_AMMO),
            &p,
            &Clear,
        );
        assert_eq!(
            atk.buttons & (IN_ATTACK | IN_ATTACK2),
            0,
            "no fire within reaction window"
        );
        // After the reaction time: single instant IN_ATTACK gauss shot (2 cells).
        let atk = c.step(
            input(10.5, 0.0, Some(enemy(500.0, 1)), &TEST_AMMO),
            &p,
            &Clear,
        );
        assert_eq!(atk.buttons, IN_ATTACK, "gauss quick shot uses primary fire");
        // Interval gate: no immediate second shot.
        let atk = c.step(
            input(10.6, 0.0, Some(enemy(500.0, 1)), &TEST_AMMO),
            &p,
            &Clear,
        );
        assert_eq!(
            atk.buttons & (IN_ATTACK | IN_ATTACK2),
            0,
            "respects shot interval"
        );
    }

    #[test]
    fn aim_converges_without_overshoot() {
        let mut c = Combat::default();
        let p = profile(10, 5);
        let mut now = 0.0;
        let mut last = f32::MIN;
        for _ in 0..40 {
            now += 0.05;
            let atk = c.step(
                input(now, 0.0, Some(enemy(800.0, 1)), &TEST_AMMO),
                &p,
                &Clear,
            );
            assert!(
                atk.angles.y <= 0.0001,
                "no overshoot past target: {}",
                atk.angles.y
            );
            assert!(atk.angles.y >= last - 0.0001, "no jitter");
            last = atk.angles.y;
        }
        assert!(last.abs() < 0.5, "aim must converge, yaw={last}");
    }

    #[test]
    fn prefers_gauss_over_other_weapons() {
        let mut c = Combat::default();
        let mut inp = input(0.0, 0.0, Some(enemy(1500.0, 1)), &TEST_AMMO);
        inp.weapon = "weapon_9mmAR";
        let atk = c.step(inp, &profile(5, 5), &Clear);
        assert_eq!(atk.selection, Some("weapon_gauss"));
    }

    #[test]
    fn no_gauss_selects_ranged_gun_and_reloads_empty_clip() {
        let mut c = Combat::default();
        let mut inp = input(0.0, 0.0, Some(enemy(1500.0, 1)), &TEST_AMMO);
        inp.has_gauss = false;
        inp.cells = 0.0;
        inp.weapon = "weapon_357";
        let atk = c.step(inp, &profile(5, 5), &Clear);
        // Crossbow outranks the 357 at this range band.
        assert_eq!(atk.selection, Some("weapon_crossbow"));
    }

    #[test]
    fn empty_clip_reloads_instead_of_firing() {
        let mut c = Combat::default();
        let ammo = [Ammo {
            classname: "weapon_357",
            clip: 0,
            reserve: 30,
            secondary: 0,
        }];
        let mut inp = input(0.0, 0.0, Some(enemy(600.0, 1)), &ammo);
        inp.has_gauss = false;
        inp.cells = 0.0;
        inp.weapon = "weapon_357";
        let atk = c.step(inp, &profile(5, 5), &Clear);
        assert_eq!(atk.selection, None, "reserve ammo remains: no switch");
        assert_ne!(atk.buttons & IN_RELOAD, 0, "empty clip must reload");
        assert_eq!(atk.buttons & IN_ATTACK, 0, "never fire an empty clip");
    }

    #[test]
    fn clip_minus_one_without_reserve_is_not_infinite() {
        let mut c = Combat::default();
        let ammo = [
            Ammo {
                classname: "weapon_egon",
                clip: -1,
                reserve: 0,
                secondary: 0,
            },
            Ammo {
                classname: "weapon_357",
                clip: 6,
                reserve: 24,
                secondary: 0,
            },
        ];
        let mut inp = input(0.0, 0.0, Some(enemy(600.0, 1)), &ammo);
        inp.has_gauss = false;
        inp.cells = 0.0; // egon has no cells to run on either
        inp.weapon = "weapon_357";
        let atk = c.step(inp, &profile(5, 5), &Clear);
        assert_eq!(atk.selection, None, "357 with ammo outranks a dry egon");
    }

    #[test]
    fn egon_runs_on_cells_when_no_bullets() {
        let mut c = Combat::default();
        let ammo = [Ammo {
            classname: "weapon_egon",
            clip: -1,
            reserve: 0,
            secondary: 0,
        }];
        let mut inp = input(0.0, 0.0, Some(enemy(600.0, 1)), &ammo);
        inp.has_gauss = false;
        inp.cells = 60.0;
        inp.weapon = "weapon_crowbar";
        let atk = c.step(inp, &profile(5, 5), &Clear);
        assert_eq!(atk.selection, Some("weapon_egon"));
    }

    #[test]
    fn switches_to_shotgun_point_blank_without_gauss() {
        let mut c = Combat::default();
        let mut inp = input(0.0, 0.0, Some(enemy(120.0, 1)), &TEST_AMMO);
        inp.has_gauss = false;
        inp.cells = 0.0;
        inp.weapon = "weapon_357";
        let atk = c.step(inp, &profile(5, 5), &Clear);
        assert_eq!(atk.selection, Some("weapon_shotgun"));
    }

    #[test]
    fn no_ammo_at_all_falls_back_to_crowbar_and_never_fires() {
        let mut c = Combat::default();
        let mut inp = input(10.0, 0.0, Some(enemy(500.0, 1)), &[]);
        inp.has_gauss = false;
        inp.cells = 0.0;
        inp.weapon = "weapon_9mmhandgun";
        let atk = c.step(inp, &profile(9, 9), &Clear);
        assert_eq!(atk.selection, Some("weapon_crowbar"));
        assert_eq!(
            atk.buttons & (IN_ATTACK | IN_ATTACK2),
            0,
            "dry guns never fire"
        );
    }

    #[test]
    fn projectile_lead_changes_aim() {
        let mut c = Combat::default();
        let p = profile(5, 5);
        // Aim needs time to converge; advance in small ticks.
        let mut now = 0.0;
        let mut last = 0.0f32;
        for _ in 0..40 {
            now += 0.05;
            let mut inp = input(now, 0.0, Some(enemy(2000.0, 1)), &TEST_AMMO);
            inp.has_gauss = false;
            inp.cells = 0.0;
            inp.weapon = "weapon_crossbow";
            inp.target.as_mut().unwrap().velocity = Vec3::new(0.0, 300.0, 0.0);
            let atk = c.step(inp, &p, &Clear);
            last = atk.angles.y;
        }
        assert!(last > 2.0, "must lead the mover toward +yaw, got {last}");
    }

    #[test]
    fn lost_target_clears_fire_and_selection() {
        let mut c = Combat::default();
        let p = profile(5, 5);
        c.step(
            input(0.0, 30.0, Some(enemy(500.0, 1)), &TEST_AMMO),
            &p,
            &Clear,
        );
        let atk = c.step(input(5.0, 30.0, None, &TEST_AMMO), &p, &Clear);
        assert_eq!(atk.buttons & (IN_ATTACK | IN_ATTACK2), 0);
        assert_eq!(atk.selection, None);
    }

    #[test]
    fn charged_wallbang_holds_secondary_then_releases() {
        let mut c = Combat::default();
        let p = profile(9, 9);
        let mut now = 10.0;
        // Target 1000 units away behind the thin slab of Wall.
        let mut held_steps = 0;
        let mut released = false;
        for _ in 0..200 {
            now += 0.016;
            let atk = c.step(
                input(now, 0.0, Some(enemy(1000.0, 1)), &TEST_AMMO),
                &p,
                &Wall,
            );
            if atk.buttons & IN_ATTACK2 != 0 {
                held_steps += 1;
            } else if held_steps > 0 {
                released = true;
                // The release step must carry no attack buttons at all.
                assert_eq!(atk.buttons & IN_ATTACK, 0);
                break;
            }
        }
        assert!(
            held_steps >= 2,
            "charge must hold secondary fire, held={held_steps}"
        );
        assert!(released, "charge must end with a release step");
    }

    #[test]
    fn charge_never_exceeds_safe_level() {
        let mut c = Combat::default();
        let p = profile(9, 9);
        let mut now = 10.0;
        let mut charge = 0.0;
        for _ in 0..400 {
            now += 0.016;
            let atk = c.step(
                input(now, 0.0, Some(enemy(1000.0, 1)), &TEST_AMMO),
                &p,
                &Wall,
            );
            if atk.buttons & IN_ATTACK2 != 0 {
                charge = (charge + GAUSS_SPIN_RATE * 0.016).min(GAUSS_SAFE_CHARGE);
            } else if charge > 0.0 {
                break; // released
            }
        }
        assert!(
            charge <= GAUSS_SAFE_CHARGE + 1e-3,
            "overheat guard violated: {charge}"
        );
    }

    #[test]
    fn lost_target_mid_charge_cancels_by_switching() {
        let mut c = Combat::default();
        let p = profile(9, 9);
        let mut now = 10.0;
        let mut started = false;
        for _ in 0..20 {
            now += 0.016;
            let atk = c.step(
                input(now, 0.0, Some(enemy(1000.0, 1)), &TEST_AMMO),
                &p,
                &Wall,
            );
            if atk.buttons & IN_ATTACK2 != 0 {
                started = true;
                break;
            }
        }
        assert!(started, "charging should start behind a wall");
        // Enemy disappears: the only way to cancel the spin is to switch guns.
        let atk = c.step(input(now + 0.016, 0.0, None, &TEST_AMMO), &p, &Clear);
        assert!(
            atk.selection.is_some_and(|s| s != "weapon_gauss"),
            "lost target must cancel the charge via weapon switch"
        );
        assert_eq!(atk.buttons & IN_ATTACK2, 0, "no charge held after cancel");
    }

    #[test]
    fn wallbang_charge_survives_target_hiding_behind_wall() {
        let mut c = Combat::default();
        let p = profile(9, 9);
        let mut now = 10.0;
        // Enemy at 1000 units behind the thin slab: spin up while visible.
        let mut started = false;
        for _ in 0..30 {
            now += 0.016;
            let atk = c.step(
                input(now, 0.0, Some(enemy(1000.0, 1)), &TEST_AMMO),
                &p,
                &Wall,
            );
            if atk.buttons & IN_ATTACK2 != 0 {
                started = true;
                break;
            }
        }
        assert!(started, "charging should start behind a wall");
        // The enemy ducks behind the wall: no more target updates, but the
        // geometry is unchanged, so the wallbang plan stays valid and the
        // charge must keep building on the last-seen prediction...
        let mut held_while_hidden = 0;
        let mut released = false;
        for _ in 0..80 {
            now += 0.016;
            let atk = c.step(input(now, 0.0, None, &TEST_AMMO), &p, &Wall);
            if atk.buttons & IN_ATTACK2 != 0 {
                held_while_hidden += 1;
                assert_eq!(
                    atk.selection, None,
                    "a valid wallbang plan must not cancel the charge"
                );
            } else if held_while_hidden > 0 {
                released = true;
                break;
            }
        }
        assert!(
            held_while_hidden >= 2,
            "charge must hold while the target hides behind the wall, held={held_while_hidden}"
        );
        assert!(released, "charged beam must release on the prediction");
        // ...and once the observation goes stale, the open-space beam dies.
        let mut now = now + 3.0;
        for _ in 0..5 {
            now += 0.016;
            let atk = c.step(input(now, 0.0, None, &TEST_AMMO), &p, &Wall);
            assert_eq!(
                atk.buttons & (IN_ATTACK | IN_ATTACK2),
                0,
                "stale target: no beam without a valid plan"
            );
        }
    }

    #[test]
    fn unsafe_beam_mid_charge_cancels_by_switching() {
        let mut c = Combat::default();
        let p = profile(9, 9);
        let mut now = 10.0;
        let mut started = false;
        for _ in 0..20 {
            now += 0.016;
            let atk = c.step(
                input(now, 0.0, Some(enemy(500.0, 1)), &TEST_AMMO),
                &p,
                &Wall,
            );
            if atk.buttons & IN_ATTACK2 != 0 {
                started = true;
                break;
            }
        }
        assert!(started, "charging should start behind a wall");
        // The wall closes up and the enemy is no longer visible: no plan and
        // no LOS release path, so the held charge must abort.
        let atk = c.step(input(now + 0.016, 0.0, None, &TEST_AMMO), &p, &Clear);
        assert_eq!(
            atk.buttons & IN_ATTACK2,
            0,
            "charge must be dropped when the plan dies"
        );
        assert!(
            atk.selection.is_some_and(|s| s != "weapon_gauss"),
            "abort via weapon switch"
        );
    }

    #[test]
    fn precharge_transfers_to_visible_target_and_releases() {
        let mut c = Combat::default();
        let p = profile(9, 9);
        let mut now = 10.0;
        let mut held = 0usize;
        // Anticipatory precharge behind thick cover (no wallbang plan).
        for i in 0..40 {
            now += 0.016;
            let ct = (i % 19 == 0).then(|| {
                heard_contact(
                    3,
                    Vec3::new(1000.0, 0.0, 0.0),
                    Vec3::new(0.0, 250.0, 0.0),
                    now,
                    Kind::Step,
                )
            });
            let mut inp = input(now, 0.0, None, &TEST_AMMO);
            inp.heard = ct;
            let atk = c.step(inp, &p, &Thick);
            assert_eq!(atk.buttons & IN_ATTACK, 0, "never a blind primary shot");
            if atk.buttons & IN_ATTACK2 != 0 {
                held += 1;
                assert_eq!(atk.selection, None, "precharge must not switch weapons");
            }
        }
        assert!(held >= 2, "precharge must start, held={held}");
        // The enemy steps into the open: the charge TRANSFERS (no reset, no
        // switch) and releases as a direct LOS shot once aimed.
        let mut released = false;
        let mut transferred = false;
        for _ in 0..80 {
            now += 0.016;
            let atk = c.step(
                input(now, 0.0, Some(enemy(500.0, 1)), &TEST_AMMO),
                &p,
                &Clear,
            );
            if atk.buttons & IN_ATTACK2 != 0 {
                transferred = true;
                assert_eq!(atk.selection, None, "charge transfer keeps the gauss");
            } else if transferred {
                assert_eq!(atk.selection, None, "a switch would cancel the shot");
                assert_eq!(atk.buttons & IN_ATTACK, 0);
                released = true;
                break;
            }
        }
        assert!(transferred, "held charge must carry onto acquisition");
        assert!(released, "transferred charge releases on safe LOS");
    }

    #[test]
    fn conventional_guns_never_fire_through_walls() {
        let mut c = Combat::default();
        let ammo = [Ammo {
            classname: "weapon_9mmAR",
            clip: 50,
            reserve: 90,
            secondary: 0,
        }];
        let mut inp = input(10.0, 0.0, Some(enemy(1000.0, 1)), &ammo);
        inp.has_gauss = false;
        inp.cells = 0.0;
        inp.weapon = "weapon_9mmAR";
        let atk = c.step(inp, &profile(9, 9), &Wall);
        assert_eq!(
            atk.buttons & (IN_ATTACK | IN_ATTACK2),
            0,
            "mp5 must not shoot through the wall"
        );
    }

    #[test]
    fn shotgun_double_barrel_point_blank() {
        let mut c = Combat::default();
        let ammo = [Ammo {
            classname: "weapon_shotgun",
            clip: 8,
            reserve: 20,
            secondary: 0,
        }];
        let mut inp = input(10.0, 0.0, Some(enemy(150.0, 1)), &ammo);
        inp.has_gauss = false;
        inp.cells = 0.0;
        inp.weapon = "weapon_shotgun";
        let p = profile(9, 9);
        // Reaction window: the first tick only acquires the target.
        let atk = c.step(inp, &p, &Clear);
        assert_eq!(atk.buttons & (IN_ATTACK | IN_ATTACK2), 0);
        let mut second = input(10.2, 0.0, Some(enemy(150.0, 1)), &ammo);
        second.has_gauss = false;
        second.cells = 0.0;
        second.weapon = "weapon_shotgun";
        let atk = c.step(second, &p, &Clear);
        assert_eq!(atk.buttons, IN_ATTACK2, "close range uses both barrels");
    }

    #[test]
    fn mp5_grenade_secondary_needs_grenades() {
        let p = profile(9, 9);
        let with = [Ammo {
            classname: "weapon_9mmAR",
            clip: 50,
            reserve: 90,
            secondary: 10,
        }];
        let mut c = Combat::default();
        let mut inp = input(10.0, 0.0, Some(enemy(900.0, 1)), &with);
        inp.has_gauss = false;
        inp.cells = 0.0;
        inp.weapon = "weapon_9mmAR";
        // Reaction window: the first tick only acquires the target.
        let atk = c.step(inp, &p, &Clear);
        assert_eq!(atk.buttons & (IN_ATTACK | IN_ATTACK2), 0);
        let mut second = input(10.2, 0.0, Some(enemy(900.0, 1)), &with);
        second.has_gauss = false;
        second.cells = 0.0;
        second.weapon = "weapon_9mmAR";
        let atk = c.step(second, &p, &Clear);
        assert_eq!(atk.buttons, IN_ATTACK2, "grenade launcher at mid range");

        let without = [Ammo {
            classname: "weapon_9mmAR",
            clip: 50,
            reserve: 90,
            secondary: 0,
        }];
        let mut c = Combat::default();
        let mut inp = input(10.0, 0.0, Some(enemy(900.0, 1)), &without);
        inp.has_gauss = false;
        inp.cells = 0.0;
        inp.weapon = "weapon_9mmAR";
        c.step(inp, &p, &Clear); // reaction window tick
        let mut second = input(10.2, 0.0, Some(enemy(900.0, 1)), &without);
        second.has_gauss = false;
        second.cells = 0.0;
        second.weapon = "weapon_9mmAR";
        let atk = c.step(second, &p, &Clear);
        assert_eq!(atk.buttons, IN_ATTACK, "no grenades: plain bullets");
    }

    #[test]
    fn rpg_never_selected_or_fired_point_blank() {
        let p = profile(9, 9);
        let rpg = [Ammo {
            classname: "weapon_rpg",
            clip: 1,
            reserve: 5,
            secondary: 0,
        }];
        let mut c = Combat::default();
        let mut inp = input(10.0, 0.0, Some(enemy(200.0, 1)), &rpg);
        inp.has_gauss = false;
        inp.cells = 0.0;
        inp.weapon = "weapon_rpg";
        let atk = c.step(inp, &p, &Clear);
        assert_eq!(
            atk.selection,
            Some("weapon_crowbar"),
            "no rocket at 200 units"
        );
        assert_eq!(atk.buttons & IN_ATTACK, 0);
    }

    #[test]
    fn rpg_selected_at_long_range_when_only_option() {
        let p = profile(9, 9);
        let rpg = [Ammo {
            classname: "weapon_rpg",
            clip: 1,
            reserve: 5,
            secondary: 0,
        }];
        let mut c = Combat::default();
        let mut inp = input(10.0, 0.0, Some(enemy(1200.0, 1)), &rpg);
        inp.has_gauss = false;
        inp.cells = 0.0;
        inp.weapon = "weapon_rpg";
        let atk = c.step(inp, &p, &Clear);
        assert_eq!(atk.selection, None, "rpg is the right gun at 1200 units");
        // Reaction window: fire lands on the next tick past it.
        let mut second = input(10.2, 0.0, Some(enemy(1200.0, 1)), &rpg);
        second.has_gauss = false;
        second.cells = 0.0;
        second.weapon = "weapon_rpg";
        let atk = c.step(second, &p, &Clear);
        assert_eq!(atk.buttons & IN_ATTACK, IN_ATTACK, "fires the rocket");
    }

    /// A geometry whose trace reports the target entity itself as the hit
    /// with fraction < 1, as real HLDS does when the ray reaches the enemy.
    struct HitTarget;
    impl Geometry for HitTarget {
        fn trace(&self, _from: Vec3, to: Vec3) -> Trace {
            Trace {
                fraction: 0.5,
                end: to * 0.5,
                normal: Vec3::ZERO,
                start_solid: false,
                all_solid: false,
                hit: 1,
            }
        }
        fn hull(&self, from: Vec3, to: Vec3, _duck: bool) -> Trace {
            self.trace(from, to)
        }
        fn hazardous(&self, _point: Vec3) -> bool {
            false
        }
    }

    #[test]
    fn trace_hitting_the_target_itself_is_a_clear_line() {
        let mut c = Combat::default();
        let ammo = [Ammo {
            classname: "weapon_357",
            clip: 6,
            reserve: 30,
            secondary: 0,
        }];
        let mut inp = input(10.0, 0.0, Some(enemy(600.0, 1)), &ammo);
        inp.has_gauss = false;
        inp.cells = 0.0;
        inp.weapon = "weapon_357";
        let p = profile(9, 9);
        c.step(inp, &p, &HitTarget); // reaction window tick
        let mut second = input(10.2, 0.0, Some(enemy(600.0, 1)), &ammo);
        second.has_gauss = false;
        second.cells = 0.0;
        second.weapon = "weapon_357";
        let atk = c.step(second, &p, &HitTarget);
        assert_eq!(
            atk.buttons & IN_ATTACK,
            IN_ATTACK,
            "hit==target.entity with fraction<1 is not a wall"
        );
    }

    #[test]
    fn throws_lead_the_target_with_arc() {
        let p = profile(9, 9);
        let nade = [Ammo {
            classname: "weapon_handgrenade",
            clip: -1,
            reserve: 3,
            secondary: 0,
        }];
        let mut c = Combat::default();
        let mut inp = input(10.0, 0.0, Some(enemy(800.0, 1)), &nade);
        inp.has_gauss = false;
        inp.cells = 0.0;
        inp.weapon = "weapon_crowbar";
        let atk = c.step(inp, &p, &Clear);
        assert_eq!(atk.selection, Some("weapon_handgrenade"));
    }

    /// Aim-only scenario: a 357 at a stationary enemy sitting `yaw` degrees
    /// off the current view. Returns the yaw of every tick.
    fn aim_sim(skill: u8, yaw: f32, entity: i32, hz: u32, dur: f32) -> Vec<f32> {
        let mut c = Combat::default();
        let p = profile(skill, 5);
        let ammo = [Ammo {
            classname: "weapon_357",
            clip: 6,
            reserve: 30,
            secondary: 0,
        }];
        let mut out = Vec::new();
        let dt = 1.0 / hz as f32;
        let mut now = 10.0;
        let rad = yaw.to_radians();
        let target = Target {
            entity,
            origin: Vec3::new(600.0 * rad.cos(), 600.0 * rad.sin(), 0.0),
            velocity: Vec3::ZERO,
        };
        for _ in 0..(dur * hz as f32) as usize {
            let mut inp = input(now, 0.0, Some(target), &ammo);
            inp.has_gauss = false;
            inp.cells = 0.0;
            inp.weapon = "weapon_357";
            let atk = c.step(inp, &p, &Clear);
            out.push(atk.angles.y);
            now += dt;
        }
        out
    }

    #[test]
    fn aim_trajectory_is_frame_rate_independent() {
        let fast = aim_sim(5, 60.0, 1, 100, 3.0);
        let slow = aim_sim(5, 60.0, 1, 50, 3.0);
        assert!((fast[fast.len() - 1] - slow[slow.len() - 1]).abs() < 0.2);
        assert!((fast[fast.len() - 1] - 60.0).abs() < 0.2);
    }

    #[test]
    fn low_skill_overshoots_high_skill_does_not() {
        let low = aim_sim(2, 60.0, 1, 100, 1.5);
        let high = aim_sim(10, 60.0, 1, 100, 1.5);
        assert!(
            low.iter().cloned().fold(0.0f32, f32::max) > 60.5,
            "low skill must swing past the mark"
        );
        assert!(
            high.iter().all(|y| *y <= 60.05),
            "aim 10 must be critically damped, max={}",
            high.iter().cloned().fold(0.0f32, f32::max)
        );
        assert!((high[high.len() - 1] - 60.0).abs() < 0.2);
    }

    #[test]
    fn acquisition_starts_at_patrol_heading_without_sideways_kick() {
        let mut c = Combat::default();
        let p = profile(8, 8);
        c.step(input(10.0, 0.0, None, &TEST_AMMO), &p, &Clear);
        c.sync_view(Vec2::new(0.0, 120.0));
        let mut yaw = 120.0;
        for i in 1..=100 {
            let a = c.step(
                input(
                    10.0 + i as f32 * 0.01,
                    yaw,
                    Some(enemy(500.0, 1)),
                    &TEST_AMMO,
                ),
                &p,
                &Clear,
            );
            assert!(a.angles.x.abs() < 0.001, "horizontal turn changed pitch");
            assert!((a.angles.y - yaw).abs() < 6.7);
            yaw = a.angles.y;
        }
        assert!(yaw.abs() < 0.5);
    }

    #[test]
    fn partial_clip_reloads_only_when_safe() {
        let p = profile(9, 9);
        let partial = [Ammo {
            classname: "weapon_357",
            clip: 1,
            reserve: 30,
            secondary: 0,
        }];
        // Engaged with a partial clip: keep fighting.
        let mut c = Combat::default();
        let mut inp = input(10.0, 0.0, Some(enemy(600.0, 1)), &partial);
        inp.has_gauss = false;
        inp.cells = 0.0;
        inp.weapon = "weapon_357";
        let atk = c.step(inp, &p, &Clear);
        assert_eq!(atk.buttons & IN_RELOAD, 0, "never reload while engaged");
        // Safe after the engagement (enemy memory expired): top up.
        // The 357 is still the gun in hand (gauss out of cells).
        let mut safe = input(13.0, 0.0, None, &partial);
        safe.has_gauss = false;
        safe.cells = 0.0;
        safe.weapon = "weapon_357";
        let atk = c.step(safe, &p, &Clear);
        assert_eq!(
            atk.buttons & IN_RELOAD,
            IN_RELOAD,
            "partial clip must reload while safe"
        );
        // A half-full clip is not worth the reload window.
        let half = [Ammo {
            classname: "weapon_357",
            clip: 3,
            reserve: 30,
            secondary: 0,
        }];
        let mut c = Combat::default();
        let mut engaged = input(10.0, 0.0, Some(enemy(600.0, 1)), &half);
        engaged.has_gauss = false;
        engaged.cells = 0.0;
        engaged.weapon = "weapon_357";
        c.step(engaged, &p, &Clear);
        let mut safe = input(13.0, 0.0, None, &half);
        safe.has_gauss = false;
        safe.cells = 0.0;
        safe.weapon = "weapon_357";
        let atk = c.step(safe, &p, &Clear);
        assert_eq!(atk.buttons & IN_RELOAD, 0, "half clip stays loaded");
    }
}
