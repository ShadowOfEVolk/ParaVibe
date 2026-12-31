//! HLDM-style bot movement decisions: steering, jumping, bhop, longjump,
//! air strafing, combat dodging, ladders, unstuck and Gauss jumps.
//!
//! Pure decision layer: no FFI, no input reading. One call per bot frame,
//! the result is fed straight into `RunPlayerMove`.

#![forbid(unsafe_code)]

use glam::Vec3;

use crate::world::Geometry;

// HLSDK inbutton.h bits. Movement never emits fire bits (the brain owns them
// and fires when Motion.aim is Some); IN_LEFT/IN_RIGHT are never used either.
pub const IN_JUMP: u16 = 1 << 1;
pub const IN_DUCK: u16 = 1 << 2;
pub const IN_FORWARD: u16 = 1 << 3;
pub const IN_BACK: u16 = 1 << 4;
pub const IN_MOVELEFT: u16 = 1 << 9;
pub const IN_MOVERIGHT: u16 = 1 << 10;

// HL movement constants (sv_ defaults, metric units, seconds).
const GRAVITY: f32 = 800.0;
const PIT_DEPTH: f32 = 60.0; // drop deeper than this counts as a pit
const PROBE_EXTRA: f32 = 24.0; // look this far beyond the next frame's travel
const HOT_LOOKAHEAD: f32 = 56.0; // stop this far before hazardous floors
const STEP_MARGIN: f32 = 0.1; // hazard check covers 100 ms beyond the next frame's step
const GAP_STEP: f32 = 8.0; // resolution of the gap width scan
const GAP_SCAN: f32 = 640.0; // furthest gap width we measure
const EDGE_HOLD: f32 = 1.5; // seconds at a gap edge before picking a side route
const LONGJUMP_MIN_SPEED: f32 = 300.0; // run-up speed needed for a longjump
const LONGJUMP_MAX_GAP: f32 = 320.0; // widest gap a longjump crosses
const FLAT_LJ_MIN_DIST: f32 = 350.0; // longjump on flat ground at least this far from the goal
const FLAT_RUNWAY: f32 = 320.0; // clear, flat runway a flat-ground longjump needs
const LJ_COOLDOWN: f32 = 1.5; // pause between longjumps
const GAUSS_CHARGE_TIME: f32 = 0.5; // seconds holding secondary before the impulse
const GAUSS_MAX_GAP: f32 = 620.0; // widest gap worth a Gauss jump
const GAUSS_HBOOST: f32 = 720.0; // simulated recoil velocity, horizontal
const GAUSS_VBOOST: f32 = 420.0; // simulated recoil velocity, vertical
const GAUSS_COOLDOWN: f32 = 2.0;
const GAUSS_MIN_DIST: f32 = 550.0; // route boost only on long legs, not strolls
const GAUSS_ROUTE_PERIOD: f32 = 9.0; // minimum seconds between route boosts
const GAUSS_BOOST_SPEED: f32 = 240.0; // comfortably below the 270 run ceiling
const GAUSS_CEIL: f32 = 90.0; // headroom needed above the launch spot
const DODGE_RANGE: f32 = 500.0;
const DODGE_PERIOD: f32 = 0.7; // seconds per strafe direction in combat
// Optional bhop (never for gaps/LJ, those have their own paths).
const BHOP_MIN_DIST: f32 = 350.0; // only when the goal is at least this far
const BHOP_MIN_SPEED: f32 = 220.0; // and we already run at least this fast
const BHOP_MAX_CHAIN: usize = 2; // at most this many hops before a breather
const BHOP_REST: f32 = 4.0; // seconds of plain running after a hop chain
const COMBAT_HOP_PERIOD: f32 = 3.0; // minimum seconds between combat hops
const BHOP_MIN_COURSE_GAIN: f32 = 0.85; // velocity must carry us mostly forward
const STUCK_TIME: f32 = 1.0; // seconds of no progress before unstuck kicks in
const STUCK_SPEED: f32 = 5.0; // slower than this (u/s) counts as no progress

/// One tick of bot perception. `pos` is entity origin (not feet), yaw in degrees.
#[derive(Clone, Debug)]
pub struct Input {
    pub pos: Vec3,
    pub velocity: Vec3,
    pub yaw: f32,          // current facing, degrees
    pub destination: Vec3, // world point to reach
    pub max_speed: f32,    // sv_maxspeed for this client
    pub dt: f32,           // frame time, seconds
    pub on_ground: bool,
    pub ducked: bool, // currently holding duck
    pub on_ladder: bool,
    pub longjump: bool,       // bot has the longjump module
    pub gauss_ready: bool,    // bot may fire a Gauss jump
    pub threat: Option<Vec3>, // enemy origin for combat dodging
    pub runway: f32,          // known straight run length ahead along the route (0 = unknown)
}

impl Default for Input {
    fn default() -> Self {
        Self {
            pos: Vec3::ZERO,
            velocity: Vec3::ZERO,
            yaw: 0.0,
            destination: Vec3::ZERO,
            max_speed: 320.0,
            dt: 0.015,
            on_ground: true,
            ducked: false,
            on_ladder: false,
            longjump: false,
            gauss_ready: false,
            threat: None,
            runway: 0.0,
        }
    }
}

/// Client command for one frame, consumed by `RunPlayerMove`.
#[derive(Clone, Debug, Default)]
pub struct Motion {
    pub forward: f32, // +forward / -back
    pub side: f32,    // +right / -left
    pub up: f32,      // +up (ladders, swimming)
    pub buttons: u16,
    pub aim: Option<Vec3>, // Some(world point) => fire attack toward it (Gauss jump)
}

/// Longjump state machine: run-up done -> duck for one frame -> duck+jump the next.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum Lj {
    #[default]
    Idle,
    Armed,
}

/// Movement decision maker. Holds only per-bot timers/states; `Default` starts idle.
#[derive(Debug, Default)]
pub struct Movement {
    lj: Lj,
    lj_cd: f32,     // longjump cooldown
    edge_t: f32,    // seconds held at a gap edge
    edge_dir: f32,  // sidestep direction picked at the edge: 0 none, else ±1
    dodge_dir: f32, // +1 right, -1 left
    dodge_t: f32,
    stuck_t: f32,
    last_pos: Vec3,
    hop_cd: f32,      // >0: plain-run-only window after a bhop chain
    hop_chain: usize, // consecutive optional hops so far
    hopped: bool,     // emitted a hop on the previous frame(s), no lift-off yet
    dodge_cd: f32,    // shared combat-dodge cooldown, gates hops in combat too
    gauss_cd: f32,
    gauss_route_cd: f32, // shared with GAUSS_COOLDOWN at release, gates route boosts
    gauss_charge: f32,   // >0 while charging the gauss secondary
    gauss_route: bool,   // charging for a route boost (keep running) vs a gap edge (hold)
    gauss_aim: Vec3,
}

impl Movement {
    /// Arm the longjump state machine for a learned route LJ edge. The brain
    /// calls this right after `step` and adds IN_DUCK itself (frame 1); the
    /// machine emits IN_DUCK|IN_JUMP on the next grounded frame (frame 2) —
    /// the same two-frame sequence the flat-ground LJ uses. Returns false
    /// when the machine is busy or still on cooldown.
    pub(crate) fn arm_learned_lj(&mut self) -> bool {
        if self.lj == Lj::Armed || self.lj_cd > 0.0 {
            return false;
        }
        self.lj = Lj::Armed;
        self.lj_cd = LJ_COOLDOWN;
        true
    }
    /// True when the current route is Gauss-boost eligible: a long, straight,
    /// clear run (next waypoint chains count via `input.runway`) with spare
    /// cooldowns and no cheaper longjump. Shared by the boost branch and
    /// `wants_gauss`; the caller supplies `gauss_ready` where it applies.
    fn route_boost_ready(&self, input: &Input, geo: &impl Geometry) -> bool {
        let to_dest = input.destination - input.pos;
        let flat = Vec3::new(to_dest.x, to_dest.y, 0.0);
        let dist = flat.length();
        let dir = if dist > 1e-3 {
            flat / dist
        } else {
            return false;
        };
        let vel_flat = Vec3::new(input.velocity.x, input.velocity.y, 0.0);
        let speed = vel_flat.length();
        let lj_useful = input.longjump && dist > FLAT_LJ_MIN_DIST;
        // Waypoint chains: the graph's straight run counts, not just this hop.
        let leg = dist.max(input.runway);
        input.on_ground
            && !input.on_ladder
            && input.threat.is_none()
            && self.gauss_charge <= 0.0
            && self.lj_cd <= 0.0
            && !lj_useful
            && self.gauss_route_cd <= 0.0
            && leg > GAUSS_MIN_DIST
            && speed >= GAUSS_BOOST_SPEED
            && vel_flat.dot(dir) / speed.max(1.0) >= BHOP_MIN_COURSE_GAIN
            && flat_runway(geo, input.pos, dir, input.ducked)
            && ceiling_clear(geo, input.pos, input.ducked)
            && safe_gauss_landing(geo, input.pos, dir, input.ducked)
    }

    /// Route is boost-eligible this frame: the brain should equip the Gauss
    /// if it is carried but not active. Same eligibility as `step`'s boost
    /// branch, minus `input.gauss_ready` (the equip must happen first).
    pub(crate) fn wants_gauss(&self, input: &Input, geo: &impl Geometry) -> bool {
        self.route_boost_ready(input, geo)
    }

    /// Decide this frame's client command from perception and world geometry.
    pub fn step(&mut self, input: &Input, geo: &impl Geometry) -> Motion {
        let dt = input.dt.max(1e-4);
        self.gauss_cd = (self.gauss_cd - dt).max(0.0);
        self.gauss_route_cd = (self.gauss_route_cd - dt).max(0.0);
        self.lj_cd = (self.lj_cd - dt).max(0.0);
        if input.on_ground {
            self.hop_cd = (self.hop_cd - dt).max(0.0);
        }
        self.dodge_cd = (self.dodge_cd - dt).max(0.0);
        if !input.on_ground {
            self.hopped = false; // lift-off happened: a new hop may be queued
        }

        let mut m = Motion::default();
        let to_dest = input.destination - input.pos;
        let flat = Vec3::new(to_dest.x, to_dest.y, 0.0);
        let dist = flat.length();
        let dir = if dist > 1e-3 { flat / dist } else { Vec3::ZERO };
        let vel_flat = Vec3::new(input.velocity.x, input.velocity.y, 0.0);
        let speed = vel_flat.length();

        // Track ground progress for unstuck.
        let moved = (Vec3::new(input.pos.x, input.pos.y, 0.0)
            - Vec3::new(self.last_pos.x, self.last_pos.y, 0.0))
        .length();
        self.last_pos = input.pos;
        if input.on_ground
            && input.threat.is_none()
            && self.gauss_charge <= 0.0
            && dist > 24.0
            && moved < STUCK_SPEED * dt
        {
            self.stuck_t += dt;
        } else {
            self.stuck_t = 0.0;
        }

        if dist < 16.0 && input.threat.is_none() {
            return m; // arrival ends travel, not combat dodging
        }

        if input.on_ladder {
            return self.ladder(input, dir, dist);
        }

        // Unstuck: reverse and wiggle sideways, jump after a while.
        if self.stuck_t > STUCK_TIME {
            let phase = (self.stuck_t / 0.35) as i32;
            m.forward = -input.max_speed * 0.5;
            m.side = if phase % 2 == 0 {
                input.max_speed
            } else {
                -input.max_speed
            };
            m.buttons |= if m.side > 0.0 {
                IN_MOVERIGHT
            } else {
                IN_MOVELEFT
            };
            m.buttons |= IN_BACK;
            if self.stuck_t > 1.5 && !self.hopped {
                m.buttons |= IN_JUMP;
            }
            return m;
        }

        // Longjump machine runs to completion once armed.
        if input.on_ground && self.lj == Lj::Armed {
            // Frame 2 of the longjump: duck+jump while still running forward.
            m.forward = input.max_speed;
            m.buttons |= IN_FORWARD | IN_DUCK | IN_JUMP;
            self.lj = Lj::Idle;
            return m;
        }

        // Gauss secondary: hold the aim (the brain fires) until charged, then the
        // release frame jumps into the recoil impulse. Re-check the reason for
        // the charge every frame: abort without firing if it went away.
        if self.gauss_charge > 0.0 {
            if self.gauss_route {
                // Route boost: keep running toward the destination the whole
                // charge (and on the release frame below) — never brake.
                let (f, s) = body_move(dir, input.yaw, input.max_speed);
                m.forward = f;
                m.side = s;
                m.buttons |= if f > 0.0 {
                    IN_FORWARD
                } else if f < 0.0 {
                    IN_BACK
                } else {
                    0
                };
                m.buttons |= if s > 0.0 {
                    IN_MOVERIGHT
                } else if s < 0.0 {
                    IN_MOVELEFT
                } else {
                    0
                };
            }
            // Per-frame: only the cheap checks. The expensive full-arc
            // ceiling/landing traces run at launch and once on the release
            // frame from the final position.
            let abort = !input.gauss_ready
                || input.threat.is_some()
                || !input.on_ground
                || !path_clear(geo, input.pos, input.pos + dir * 48.0, input.ducked)
                || (self.gauss_route
                    && geo.hazardous(input.pos + dir * (speed * input.dt + HOT_LOOKAHEAD)));
            if abort {
                self.gauss_charge = 0.0;
                if self.gauss_route {
                    // Cooldown the route boost too: no instant retry spam.
                    self.gauss_route_cd = GAUSS_ROUTE_PERIOD;
                    self.gauss_route = false;
                }
                return m; // brain sees aim drop and stops firing
            }
            self.gauss_charge += dt;
            // Keep the recoil aim behind/below the *moving* player so the thrust
            // stays aligned with the current course, not the spot we stood at.
            self.gauss_aim = input.pos - dir * 80.0 - Vec3::Z * 56.0;
            m.aim = Some(self.gauss_aim);
            if self.gauss_charge >= GAUSS_CHARGE_TIME {
                let route = self.gauss_route;
                if route
                    && (!ceiling_clear(geo, input.pos, input.ducked)
                        || !safe_gauss_landing(geo, input.pos, dir, input.ducked))
                {
                    // Release spot went unsafe while running: abort with the
                    // route cooldown, keep the run motion, drop the aim.
                    self.gauss_charge = 0.0;
                    self.gauss_route = false;
                    self.gauss_route_cd = GAUSS_ROUTE_PERIOD;
                    return m;
                }
                self.gauss_charge = 0.0;
                self.gauss_cd = GAUSS_COOLDOWN;
                self.gauss_route_cd = GAUSS_ROUTE_PERIOD;
                self.gauss_route = false;
                if !route {
                    // Gap charge leaps from a standstill into the impulse;
                    // a route boost already runs (set above) and keeps it.
                    m.forward = input.max_speed;
                }
                m.buttons |= IN_FORWARD | IN_JUMP;
            }
            // else: keep charging, hold position at the edge, aim stays Some
            return m;
        }

        // Combat: circle-strafe around the threat, close in or back off by range.
        if let Some(threat) = input.threat {
            if self.dodge_dir == 0.0 {
                self.dodge_dir = 1.0; // first combat frame: strafe right
            }
            let to_t = threat - input.pos;
            let tdist = Vec3::new(to_t.x, to_t.y, 0.0).length();
            // At the preferred firing range, strafe instead of standing
            // still. Don't close the gap that strategy chose to preserve.
            let hold_range = dist < 16.0;
            if (tdist < DODGE_RANGE || hold_range) && tdist > 1.0 {
                self.dodge_t += dt;
                if self.dodge_t >= DODGE_PERIOD {
                    self.dodge_t -= DODGE_PERIOD;
                    self.dodge_dir = -self.dodge_dir;
                }
                let mut side = self.dodge_dir * input.max_speed;
                let mut fwd = if tdist < 150.0 {
                    -input.max_speed * 0.5
                } else if tdist > 350.0 && tdist < DODGE_RANGE {
                    input.max_speed * 0.5
                } else {
                    0.0
                };
                // Ground combat movement must not steer into lava/hot floors.
                // Already standing in one? Keep the plan: any step is escape.
                if input.on_ground && !geo.hazardous(input.pos) {
                    let (sin, cos) = input.yaw.to_radians().sin_cos();
                    let fw = Vec3::new(cos, sin, 0.0);
                    let rt = Vec3::new(sin, -cos, 0.0);
                    let len = dt + STEP_MARGIN;
                    if side != 0.0 && geo.unsafe_path(input.pos, input.pos + rt * (side * len)) {
                        self.dodge_dir = -self.dodge_dir;
                        side = self.dodge_dir * input.max_speed;
                        if geo.unsafe_path(input.pos, input.pos + rt * (side * len)) {
                            side = 0.0; // pitted in on both sides: stop strafing
                        }
                    }
                    if fwd != 0.0
                        && (geo.unsafe_path(input.pos, input.pos + fw * (fwd * len))
                            || (side != 0.0
                                && geo.unsafe_path(
                                    input.pos,
                                    input.pos + (fw * fwd + rt * side) * len,
                                )))
                    {
                        fwd = 0.0; // closing in/backing off runs into a hazard: hold range
                    }
                }
                m.side = side;
                m.buttons |= if side > 0.0 {
                    IN_MOVERIGHT
                } else if side < 0.0 {
                    IN_MOVELEFT
                } else {
                    0
                };
                m.forward = fwd;
                m.buttons |= if fwd > 0.0 {
                    IN_FORWARD
                } else if fwd < 0.0 {
                    IN_BACK
                } else {
                    0
                };
                if input.on_ground
                    && speed > BHOP_MIN_SPEED
                    && !self.hopped
                    && self.dodge_cd <= 0.0
                    && self.hop_cd <= 0.0
                {
                    // keep momentum while dodging: an occasional hop, not every
                    // ground touch. One combat hop per COMBAT_HOP_PERIOD.
                    m.buttons |= IN_JUMP;
                    self.hopped = true;
                    self.dodge_cd = COMBAT_HOP_PERIOD;
                }
                return m;
            }
        }

        if input.on_ground {
            self.ground(input, geo, dir, dist, speed, &mut m);
        } else {
            self.air(input, dir, speed, &mut m);
        }
        m
    }

    /// Ground steering with pit/hazard gating, longjump, Gauss jump and duck jump.
    fn ground(
        &mut self,
        input: &Input,
        geo: &impl Geometry,
        dir: Vec3,
        dist: f32,
        speed: f32,
        m: &mut Motion,
    ) {
        // Standing in lava/slime or a hot trigger: nothing left to protect.
        // Head straight for the destination so the bot can walk out.
        if geo.hazardous(input.pos) {
            let (f, s) = body_move(dir, input.yaw, input.max_speed);
            m.forward = f;
            m.side = s;
            m.buttons |= if f > 0.0 {
                IN_FORWARD
            } else if f < 0.0 {
                IN_BACK
            } else {
                0
            };
            m.buttons |= if s > 0.0 {
                IN_MOVERIGHT
            } else if s < 0.0 {
                IN_MOVELEFT
            } else {
                0
            };
            return;
        }
        let probe = input.pos + dir * (speed * input.dt + PROBE_EXTRA);
        // Hot floor ahead (within reaction distance): hold here, never walk into it.
        // unsafe_path samples the whole short step, thin strips included.
        if geo.hazardous(input.pos + dir * (speed * input.dt + HOT_LOOKAHEAD))
            || geo.unsafe_path(input.pos, probe)
        {
            return;
        }

        // Near-field pit check only: within braking/approach distance and not
        // behind a wall. Distant pits must not stop the bot while it walks up.
        let near = near_gap(geo, input.pos, dir, speed, input.dt, input.ducked);
        if let Some((near_t, _edge)) = near {
            // Far scan runs only once a real, close pit is confirmed.
            if let Some((width, far)) = gap_info(geo, input.pos + dir * near_t, dir, input.ducked) {
                // There is a pit (or hazard floor) directly on the way.
                let can_lj =
                    input.longjump && speed >= LONGJUMP_MIN_SPEED && width <= LONGJUMP_MAX_GAP;
                let can_gauss = input.gauss_ready
                    && self.gauss_cd <= 0.0
                    && width <= GAUSS_MAX_GAP
                    && width > LONGJUMP_MAX_GAP.min(speed * 1.1)
                    && ceiling_clear(geo, input.pos, input.ducked)
                    && safe_gauss_landing(geo, input.pos, dir, input.ducked);

                let far = far + dir * near_t;
                if can_lj && far.z >= input.pos.z - PIT_DEPTH && !hazard_at(geo, far) {
                    // Frame 1: duck only, keep running. Frame 2 (machine below): duck+jump.
                    self.lj = Lj::Armed;
                    m.forward = input.max_speed;
                    m.buttons |= IN_FORWARD | IN_DUCK;
                    return;
                }
                if can_gauss && !hazard_at(geo, far) && far.z > input.pos.z - 400.0 {
                    // Charge the secondary aimed at the floor behind/below; the recoil
                    // release pushes us forward+up across the gap. The brain sees
                    // Motion.aim and owns the fire bits.
                    self.gauss_cd = GAUSS_COOLDOWN;
                    self.gauss_charge = input.dt.max(1e-4);
                    self.gauss_aim = input.pos - dir * 80.0 - Vec3::Z * 56.0;
                    m.aim = Some(self.gauss_aim);
                    return;
                }
            }
            // Unsafe gap: hold position at the edge (not "stuck": we chose to).
            // If we hold too long, sidestep along the edge toward whichever
            // side is safe instead of standing there forever.
            self.stuck_t = 0.0;
            self.edge_t += input.dt.max(1e-4);
            if self.edge_t >= EDGE_HOLD {
                if self.edge_dir == 0.0 {
                    self.edge_dir = if edge_side_clear(geo, input.pos, dir, input.ducked) {
                        1.0
                    } else {
                        -1.0
                    };
                }
                let (f, s) = body_move(
                    Vec3::new(-dir.z, dir.x, 0.0) * self.edge_dir,
                    input.yaw,
                    input.max_speed * 0.5,
                );
                m.forward = f;
                m.side = s;
                m.buttons |= if s > 0.0 {
                    IN_MOVERIGHT
                } else if s < 0.0 {
                    IN_MOVELEFT
                } else {
                    0
                };
                if f > 0.0 {
                    m.buttons |= IN_FORWARD;
                }
            }
            return;
        }
        self.edge_t = 0.0;
        self.edge_dir = 0.0;

        // Occasional route boost: a long, flat, clear leg (or a straight
        // waypoint chain, via `input.runway`) with spare cooldown turns a
        // plain run into a Gauss recoil leap. Never on short legs (no spam)
        // and only when a longjump is unusable or just spent, so the cheaper
        // LJ keeps priority.
        if input.gauss_ready && self.route_boost_ready(input, geo) {
            self.gauss_charge = input.dt.max(1e-4);
            self.gauss_route = true;
            self.gauss_aim = input.pos - dir * 80.0 - Vec3::Z * 56.0;
            m.aim = Some(self.gauss_aim);
            (m.forward, m.side) = body_move(dir, input.yaw, input.max_speed);
            return;
        }

        // Frequent longjump on long, flat, safe ground at high speed.
        if input.longjump
            && self.lj_cd <= 0.0
            && speed >= LONGJUMP_MIN_SPEED
            && dist > FLAT_LJ_MIN_DIST
            && flat_runway(geo, input.pos, dir, input.ducked)
        {
            self.lj = Lj::Armed;
            self.lj_cd = LJ_COOLDOWN;
            m.forward = input.max_speed;
            m.buttons |= IN_FORWARD | IN_DUCK;
            return;
        }

        // Ledge climb: blocked ahead and the destination sits just above us.
        let head = geo.hull(input.pos, input.pos + dir * 32.0, input.ducked);
        let rise = input.destination.z - input.pos.z;
        if head.fraction < 0.4 && rise > 40.0 && rise < 100.0 && dist < 120.0 {
            m.forward = input.max_speed;
            m.buttons |= IN_FORWARD | IN_JUMP | IN_DUCK;
            return;
        }

        // Plain steering toward the destination.
        let (f, s) = body_move(dir, input.yaw, input.max_speed);
        m.forward = f;
        m.side = s;
        m.buttons |= if f > 0.0 {
            IN_FORWARD
        } else if f < 0.0 {
            IN_BACK
        } else {
            0
        };
        m.buttons |= if s > 0.0 {
            IN_MOVERIGHT
        } else if s < 0.0 {
            IN_MOVELEFT
        } else {
            0
        };
        self.optional_hop(input, dir, dist, speed, m);
    }

    /// Optional bhop for long, straight, already-fast runs. Strictly a
    /// convenience: mandatory jumps (gaps, LJ, ledges, unstuck, ladders) never
    /// go through here.
    fn optional_hop(&mut self, input: &Input, dir: Vec3, dist: f32, speed: f32, m: &mut Motion) {
        // One hop until we actually leave the ground; no hops during the rest
        // window; the budget caps the chain.
        if self.hopped || self.hop_cd > 0.0 || speed < BHOP_MIN_SPEED || dist < BHOP_MIN_DIST {
            return;
        }
        // Skip the hop when heading badly off-course: the jump would carry us
        // away and gain nothing.
        let vel_flat = Vec3::new(input.velocity.x, input.velocity.y, 0.0);
        if speed >= 1.0 && vel_flat.dot(dir) / speed < BHOP_MIN_COURSE_GAIN {
            return;
        }
        m.buttons |= IN_JUMP;
        self.hopped = true;
        self.hop_chain += 1;
        self.dodge_cd = self.dodge_cd.max(DODGE_PERIOD); // share the combat budget
        if self.hop_chain >= BHOP_MAX_CHAIN {
            // Second consecutive hop: rest starts right now.
            self.hop_cd = BHOP_REST;
            self.hop_chain = 0;
        }
    }

    /// Air control: correct toward the target using the actual velocity.
    /// Keeps the classic sidestep strafe for speed, brakes when flying past.
    fn air(&self, input: &Input, dir: Vec3, speed: f32, m: &mut Motion) {
        let (f, s) = body_move(dir, input.yaw, input.max_speed);
        let to_dest = input.destination - input.pos;
        let dist = Vec3::new(to_dest.x, to_dest.y, 0.0).length();
        let vel = Vec3::new(input.velocity.x, input.velocity.y, 0.0);
        let along = vel.dot(dir); // horizontal speed toward the target
        if speed > 50.0 && along > dist {
            // Overshoot: velocity already carries us past the target.
            // Brake against the velocity, ramped so float jitter near the
            // threshold cannot jerk the wishdir between frames.
            let brake = ((along - dist) / (input.max_speed * 0.5)).min(1.0);
            let (bf, bs) = body_move(-vel / speed, input.yaw, input.max_speed);
            m.forward = bf * brake;
            m.side = bs * brake;
        } else if speed > 150.0 {
            // Air strafe: full sidestep toward the target's side. A deadband
            // instead of signum() so a target nearly dead ahead (s ~ +/-0)
            // yields no sidestep instead of a full one.
            m.side = if s.abs() > input.max_speed * 0.05 {
                s.signum() * input.max_speed
            } else {
                0.0
            };
            m.forward = 0.0;
        } else {
            m.side = s;
            m.forward = f;
        }
        m.buttons |= if m.side > 0.0 {
            IN_MOVERIGHT
        } else if m.side < 0.0 {
            IN_MOVELEFT
        } else {
            0
        };
        m.buttons |= if m.forward > 0.0 {
            IN_FORWARD
        } else if m.forward < 0.0 {
            IN_BACK
        } else {
            0
        };
    }

    /// Ladder climbing: push toward the wall, upmove by target height, jump off at the top.
    fn ladder(&self, input: &Input, dir: Vec3, dist: f32) -> Motion {
        let mut m = Motion::default();
        let (f, s) = body_move(dir, input.yaw, input.max_speed);
        m.forward = f;
        m.side = s;
        m.buttons |= IN_FORWARD;
        m.up = if input.destination.z > input.pos.z + 8.0 {
            input.max_speed
        } else if input.destination.z < input.pos.z - 8.0 {
            -input.max_speed
        } else {
            0.0
        };
        if dist < 40.0 && input.destination.z - input.pos.z <= 16.0 {
            m.buttons |= IN_JUMP; // reached the ladder top: mount the ledge
        }
        m
    }
}

/// World direction -> body-frame moves for the given yaw (degrees).
fn body_move(dir: Vec3, yaw_deg: f32, max_speed: f32) -> (f32, f32) {
    let (sin, cos) = yaw_deg.to_radians().sin_cos();
    let fw = Vec3::new(cos, sin, 0.0);
    let rt = Vec3::new(sin, -cos, 0.0); // +side is right
    (dir.dot(fw) * max_speed, dir.dot(rt) * max_speed)
}

/// Nearby pit detection, within the braking/approach distance for the current
/// speed. Returns `(distance to the pit edge, edge sample point)`.
/// Never looks through walls: the head-hull path to each sample must be clear.
fn near_gap(
    geo: &impl Geometry,
    from: Vec3,
    dir: Vec3,
    speed: f32,
    dt: f32,
    duck: bool,
) -> Option<(f32, Vec3)> {
    // Distance we can actually brake/react over: this frame's travel plus the
    // stop distance (~56 at a walk, up to 80 at max speed).
    let reach = (speed * dt + PROBE_EXTRA + HOT_LOOKAHEAD).min(80.0);
    let mut t = 16.0;
    while t <= reach {
        let p = from + dir * t;
        if !path_clear(geo, from, p, duck) {
            return None; // a wall cuts the path before this sample: not a pit
        }
        if pit_at(geo, p, duck) {
            return Some((t, p));
        }
        t += GAP_STEP;
    }
    None
}

/// Hull trace along the body path; a blocked or start-solid path is not clear.
fn path_clear(geo: &impl Geometry, from: Vec3, to: Vec3, duck: bool) -> bool {
    let t = geo.hull(from + Vec3::Z * 36.0, to + Vec3::Z * 36.0, duck);
    t.fraction >= 1.0 && !t.start_solid
}

/// One hull step sideways along the gap edge; picks the safe side to slide to.
/// shortcut: if both edge sides are pitted (a bridge top) it falls back to
/// the unchecked -x side, rare in HLDM maps
fn edge_side_clear(geo: &impl Geometry, pos: Vec3, dir: Vec3, duck: bool) -> bool {
    let right = Vec3::new(-dir.z, dir.x, 0.0);
    let step = pos + right * 48.0;
    path_clear(geo, pos, step, duck) && !pit_at(geo, step, duck)
}

/// Scan forward from `from` along `dir`; returns `(gap width, far landing)` if a pit starts ahead.
fn gap_info(geo: &impl Geometry, from: Vec3, dir: Vec3, duck: bool) -> Option<(f32, Vec3)> {
    let mut pit_start = None;
    let mut t = 16.0;
    while t <= GAP_SCAN {
        let p = from + dir * t;
        if pit_at(geo, p, duck) {
            if pit_start.is_none() {
                pit_start = Some(t);
            }
        } else if let Some(s) = pit_start {
            let far = landing(geo, from + dir * (t + 2.0), duck);
            return Some((t - s, far));
        }
        t += GAP_STEP;
    }
    if pit_start.is_some() {
        // Pit runs past the horizon of the scan: uncrossable, hold position.
        return Some((f32::INFINITY, from));
    }
    None
}

/// True when the floor under `p` is missing or far below: a pit edge.
fn pit_at(geo: &impl Geometry, p: Vec3, duck: bool) -> bool {
    // Standable ground slightly above (a step or low ledge) is not a pit.
    // shortcut: ignores pits under very low ceilings, rare in HLDM maps
    let up = geo.hull(p + Vec3::Z * 18.0, p + Vec3::Z * 82.0, duck);
    if up.fraction < 1.0 {
        return false;
    }
    let t = geo.hull(
        p + Vec3::Z * 18.0,
        p + Vec3::Z * 18.0 - Vec3::Z * 128.0,
        duck,
    );
    if t.fraction >= 1.0 {
        return true; // no floor within 128 units below
    }
    (p.z - t.end.z) > PIT_DEPTH
}

/// Floor point under `p` (or `p` itself if no floor found nearby).
fn landing(geo: &impl Geometry, p: Vec3, duck: bool) -> Vec3 {
    let t = geo.hull(
        p + Vec3::Z * 18.0,
        p + Vec3::Z * 18.0 - Vec3::Z * 128.0,
        duck,
    );
    if t.fraction < 1.0 { t.end } else { p }
}

/// Long, straight, pit-free and hazard-free runway: safe place for a flat longjump.
fn flat_runway(geo: &impl Geometry, from: Vec3, dir: Vec3, duck: bool) -> bool {
    let head = geo.hull(
        from + Vec3::Z * 36.0,
        from + Vec3::Z * 36.0 + dir * FLAT_RUNWAY,
        duck,
    );
    if head.fraction < 0.95 {
        return false; // a wall cuts the run-up short
    }
    let mut t = 24.0;
    while t <= FLAT_RUNWAY {
        let p = from + dir * t;
        if pit_at(geo, p, duck) || geo.hazardous(p) {
            return false;
        }
        t += 16.0;
    }
    true
}

/// A floor worth standing on but too hot to land on.
fn hazard_at(geo: &impl Geometry, p: Vec3) -> bool {
    geo.hazardous(p - Vec3::Z * 4.0) || geo.hazardous(p + Vec3::Z * 4.0)
}

/// Headroom above `p` for a Gauss leap: no low ceiling right overhead.
fn ceiling_clear(geo: &impl Geometry, p: Vec3, duck: bool) -> bool {
    let t = geo.hull(
        p + Vec3::Z * 36.0,
        p + Vec3::Z * 36.0 + Vec3::Z * GAUSS_CEIL,
        duck,
    );
    t.fraction >= 1.0 && !t.start_solid
}

/// Simulate a Gauss-jump arc and check it ends on safe, reachable floor.
fn safe_gauss_landing(geo: &impl Geometry, from: Vec3, dir: Vec3, duck: bool) -> bool {
    let mut p = from + Vec3::Z * 8.0;
    let mut v = dir * GAUSS_HBOOST + Vec3::Z * GAUSS_VBOOST;
    let dt = 0.05;
    for _ in 0..32 {
        let next = p + v * dt;
        let t = geo.hull(p, next, duck);
        if t.fraction < 1.0 && t.start_solid {
            return false; // launched into a wall
        }
        p = if t.fraction < 1.0 { t.end } else { next };
        v.z -= GRAVITY * dt;
        if v.z < 0.0 {
            let down = geo.hull(p, p - Vec3::Z * 160.0, duck);
            if down.fraction < 1.0 {
                let land = down.end;
                return !geo.hazardous(land - Vec3::Z * 4.0)
                    && !geo.hazardous(land + Vec3::Z * 4.0)
                    && land.z > from.z - 400.0;
            }
        }
    }
    false // never found floor: an abyss
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Learned LJ: frame 1 ducks (the brain adds the bit after arming),
    /// frame 2 ducks+jumps, then the machine is consumed.
    #[test]
    fn learned_lj_is_duck_then_duck_jump() {
        let mut mv = Movement::default();
        let input = Input {
            destination: Vec3::new(600.0, 0.0, 0.0),
            max_speed: 320.0,
            ..Input::default()
        };
        let geo = Mock::flat();
        let m1 = mv.step(&input, &geo);
        assert_eq!(m1.buttons & IN_JUMP, 0);
        assert!(mv.arm_learned_lj(), "machine must arm when idle");
        let f1 = m1.buttons | IN_DUCK;
        assert_eq!(f1 & IN_JUMP, 0, "frame 1 ducks without jumping");
        let m2 = mv.step(&input, &geo);
        assert_ne!(m2.buttons & IN_DUCK, 0, "frame 2 keeps the duck");
        assert_ne!(m2.buttons & IN_JUMP, 0, "frame 2 jumps");
        assert_eq!(
            mv.step(&input, &geo).buttons & IN_JUMP,
            0,
            "machine consumed after frame 2"
        );
        assert!(!mv.arm_learned_lj(), "cooldown blocks an immediate re-arm");
    }
    use crate::combat::{IN_ATTACK, IN_ATTACK2};
    use crate::world::Trace;

    /// 1D (x/z) test world: floor strips, optional wall, hazard strips.
    struct Mock {
        floors: Vec<(f32, f32, f32)>, // x0, x1, z
        walls: Vec<(f32, f32, f32)>,  // x, z0, z1
        hazards: Vec<(f32, f32)>,     // x0, x1 (on floor)
    }

    impl Mock {
        fn flat() -> Self {
            Self {
                floors: vec![(-2000.0, 2000.0, 0.0)],
                walls: vec![],
                hazards: vec![],
            }
        }
        fn gap(lo: f32, hi: f32) -> Self {
            Self {
                floors: vec![(-2000.0, lo, 0.0), (hi, 3000.0, 0.0)],
                walls: vec![],
                hazards: vec![],
            }
        }
        fn solid(&self, p: Vec3) -> bool {
            self.floors
                .iter()
                .any(|&(x0, x1, z)| p.x >= x0 && p.x <= x1 && p.z <= z + 0.5 && p.z > z - 8.0)
                || self
                    .walls
                    .iter()
                    .any(|&(x, z0, z1)| (p.x - x).abs() < 4.0 && p.z >= z0 && p.z <= z1)
        }
    }

    impl Geometry for Mock {
        fn trace(&self, from: Vec3, to: Vec3) -> Trace {
            self.hull(from, to, false)
        }
        fn hull(&self, from: Vec3, to: Vec3, _duck: bool) -> Trace {
            let steps = 256;
            for i in 1..=steps {
                let t = i as f32 / steps as f32;
                let p = from.lerp(to, t);
                if self.solid(p) {
                    let z = self
                        .floors
                        .iter()
                        .find(|&&(x0, x1, z)| p.x >= x0 && p.x <= x1 && p.z <= z + 0.5)
                        .map(|&(_, _, z)| z)
                        .unwrap_or(p.z);
                    return Trace {
                        fraction: t,
                        end: Vec3::new(p.x, p.y, z),
                        normal: Vec3::Z,
                        start_solid: false,
                        all_solid: false,
                        hit: 0,
                    };
                }
            }
            Trace {
                fraction: 1.0,
                end: to,
                normal: Vec3::Z,
                start_solid: false,
                all_solid: false,
                hit: -1,
            }
        }
        fn hazardous(&self, p: Vec3) -> bool {
            self.hazards.iter().any(|&(x0, x1)| p.x >= x0 && p.x <= x1)
        }
        fn unsafe_path(&self, from: Vec3, to: Vec3) -> bool {
            // The test world's trigger volumes are infinite strips along Y.
            self.hazards
                .iter()
                .any(|&(lo, hi)| from.x.min(to.x) <= hi && from.x.max(to.x) >= lo)
        }
    }

    #[test]
    fn thin_hazard_strip_between_samples_stops_the_bot() {
        // A strip narrower than the 16-unit unsafe_path step, missed by both
        // endpoint checks (probe and hot lookahead), still stops the walk.
        let geo = Mock {
            hazards: vec![(154.0, 158.0)],
            ..Mock::flat()
        };
        let mut mv = Movement::default();
        let inp = input(
            Vec3::new(150.0, 0.0, 0.0),
            Vec3::new(250.0, 0.0, 0.0),
            Vec3::new(600.0, 0.0, 0.0),
            0.0,
        );
        let m = mv.step(&inp, &geo);
        assert_eq!(m.forward, 0.0, "thin strip on the step: hold");
    }

    #[test]
    fn standing_in_hazard_walks_out() {
        // Inside the lava the gates lift: head for the destination (escape).
        let geo = Mock {
            hazards: vec![(200.0, 300.0)],
            ..Mock::flat()
        };
        let mut mv = Movement::default();
        let inp = input(
            Vec3::new(250.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(600.0, 0.0, 0.0),
            0.0,
        );
        let m = mv.step(&inp, &geo);
        assert!(
            m.forward > 0.0 && has(&m, IN_FORWARD),
            "escape beats caution"
        );
    }

    #[test]
    fn combat_strafe_flips_away_from_lava() {
        // Yaw 90 faces +y; +side then strafes +x, into the strip. The strafe
        // must flip to the safe side instead of steering in.
        let geo = Mock {
            hazards: vec![(20.0, 200.0)],
            ..Mock::flat()
        };
        let mut mv = Movement::default();
        let mut inp = input(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(600.0, 0.0, 0.0),
            90.0,
        );
        inp.threat = Some(Vec3::new(0.0, 250.0, 0.0));
        let m = mv.step(&inp, &geo);
        assert!(m.side < 0.0, "strafe flips to the safe side");
        assert!(!has(&m, IN_MOVERIGHT));
    }

    #[test]
    fn combat_close_in_never_runs_into_lava() {
        // Far threat: the range control closes in (+forward, +x at yaw 0).
        // The strip on the way zeroes the forward drive, strafe survives.
        let geo = Mock {
            hazards: vec![(10.0, 200.0)],
            ..Mock::flat()
        };
        let mut mv = Movement::default();
        let mut inp = input(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(600.0, 0.0, 0.0),
            0.0,
        );
        inp.threat = Some(Vec3::new(450.0, 0.0, 0.0));
        let m = mv.step(&inp, &geo);
        assert_eq!(m.forward, 0.0, "closing in is blocked by the hazard");
        assert!(m.side != 0.0, "strafe still dodges");
    }

    fn input(pos: Vec3, vel: Vec3, dest: Vec3, yaw: f32) -> Input {
        Input {
            pos,
            velocity: vel,
            yaw,
            destination: dest,
            ..Input::default()
        }
    }

    fn has(m: &Motion, bit: u16) -> bool {
        m.buttons & bit != 0
    }

    #[test]
    fn longjump_duck_then_jump_two_frames() {
        let geo = Mock::gap(100.0, 400.0);
        let mut mv = Movement::default();
        let mut inp = input(
            Vec3::new(60.0, 0.0, 0.0),
            Vec3::new(300.0, 0.0, 0.0),
            Vec3::new(800.0, 0.0, 0.0),
            0.0,
        );
        inp.longjump = true;
        let m1 = mv.step(&inp, &geo);
        assert!(
            has(&m1, IN_DUCK) && !has(&m1, IN_JUMP),
            "frame 1 must duck only"
        );
        inp.pos += Vec3::new(300.0 * inp.dt, 0.0, 0.0);
        let m2 = mv.step(&inp, &geo);
        assert!(
            has(&m2, IN_DUCK) && has(&m2, IN_JUMP),
            "frame 2 must duck+jump"
        );
        assert!(has(&m2, IN_FORWARD));
    }

    #[test]
    fn no_longjump_module_holds_at_edge() {
        let geo = Mock::gap(100.0, 400.0);
        let mut mv = Movement::default();
        let inp = input(
            Vec3::new(60.0, 0.0, 0.0),
            Vec3::new(300.0, 0.0, 0.0),
            Vec3::new(800.0, 0.0, 0.0),
            0.0,
        );
        let m = mv.step(&inp, &geo);
        assert!(!has(&m, IN_JUMP) && !has(&m, IN_DUCK));
        assert_eq!(m.forward, 0.0, "unsafe gap without the module: hold");
    }

    #[test]
    fn slow_bot_without_module_does_not_cross() {
        let geo = Mock::gap(100.0, 400.0);
        let mut mv = Movement::default();
        let mut inp = input(
            Vec3::new(60.0, 0.0, 0.0),
            Vec3::new(300.0, 0.0, 0.0),
            Vec3::new(800.0, 0.0, 0.0),
            0.0,
        );
        inp.longjump = true;
        inp.velocity = Vec3::new(100.0, 0.0, 0.0); // too slow for a longjump
        let m = mv.step(&inp, &geo);
        assert!(!has(&m, IN_JUMP), "insufficient run-up: no jump");
    }

    #[test]
    fn bhop_hops_while_running_far() {
        let geo = Mock::flat();
        let mut mv = Movement::default();
        let inp = input(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(280.0, 0.0, 0.0),
            Vec3::new(600.0, 0.0, 0.0),
            0.0,
        );
        let m = mv.step(&inp, &geo);
        assert!(has(&m, IN_JUMP), "bhop on ground frame");
        assert!(has(&m, IN_FORWARD));
    }

    #[test]
    fn short_stroll_does_not_hop() {
        let geo = Mock::flat();
        let mut mv = Movement::default();
        let inp = input(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(280.0, 0.0, 0.0),
            Vec3::new(120.0, 0.0, 0.0),
            0.0,
        );
        let m = mv.step(&inp, &geo);
        assert!(!has(&m, IN_JUMP));
    }

    #[test]
    fn air_strafe_steers_toward_target() {
        let geo = Mock::flat();
        let mut mv = Movement::default();
        // Moving +x, target to the +y side: strafe left (negative side).
        let inp = Input {
            on_ground: false,
            ..input(
                Vec3::new(0.0, 0.0, 40.0),
                Vec3::new(300.0, 0.0, 0.0),
                Vec3::new(500.0, 200.0, 0.0),
                0.0,
            )
        };
        let m = mv.step(&inp, &geo);
        assert!(
            m.side < 0.0,
            "side {:.0} must pull velocity toward +y target",
            m.side
        );
        assert_eq!(m.forward, 0.0, "pure sidestep gains speed in air");
        assert!(has(&m, IN_MOVELEFT));
    }

    #[test]
    fn straight_ahead_jump_does_not_sidestep() {
        let geo = Mock::flat();
        let mut mv = Movement::default();
        // Flying straight at the target: s is exactly 0, no strafe either way
        // (the old signum(+/-0.0) produced a full sidestep here).
        let inp = Input {
            on_ground: false,
            ..input(
                Vec3::new(0.0, 0.0, 40.0),
                Vec3::new(300.0, 0.0, 0.0),
                Vec3::new(500.0, 0.0, 0.0),
                0.0,
            )
        };
        let m = mv.step(&inp, &geo);
        assert_eq!(m.side, 0.0, "dead-ahead target needs no sidestep");
        assert_eq!(m.forward, 0.0);
        assert!(!has(&m, IN_MOVELEFT) && !has(&m, IN_MOVERIGHT));
    }

    #[test]
    fn overshoot_brakes_against_velocity() {
        let geo = Mock::flat();
        let mut mv = Movement::default();
        // Target is 100 u ahead but we fly at 300 u/s straight at it:
        // correction must push against the velocity, not strafe.
        let inp = Input {
            on_ground: false,
            ..input(
                Vec3::new(0.0, 0.0, 40.0),
                Vec3::new(300.0, 0.0, 0.0),
                Vec3::new(100.0, 0.0, 0.0),
                0.0,
            )
        };
        let m = mv.step(&inp, &geo);
        assert!(m.forward < 0.0, "must brake forward, got {}", m.forward);
        assert!(has(&m, IN_BACK));
        assert_eq!(m.side, 0.0);
    }

    #[test]
    fn bhop_skips_when_off_course() {
        let geo = Mock::flat();
        let mut mv = Movement::default();
        // Long run, plenty of speed, but velocity points mostly across the
        // course: no bhop, it would carry us off-course.
        let inp = input(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(100.0, 400.0, 0.0),
            Vec3::new(600.0, 0.0, 0.0),
            0.0,
        );
        let m = mv.step(&inp, &geo);
        assert!(!has(&m, IN_JUMP), "off-course ground speed must not bhop");
    }

    #[test]
    fn dodge_strafes_and_flips() {
        let geo = Mock::flat();
        let mut mv = Movement::default();
        let mut inp = input(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(600.0, 0.0, 0.0),
            0.0,
        );
        inp.threat = Some(Vec3::new(250.0, 0.0, 0.0));
        let m1 = mv.step(&inp, &geo);
        assert!(m1.side != 0.0, "combat means circle strafe");
        inp.dt = DODGE_PERIOD + 0.01; // one full dodge period later
        let m2 = mv.step(&inp, &geo);
        assert_eq!(
            m1.side.signum(),
            -m2.side.signum(),
            "strafe direction flips"
        );
    }

    #[test]
    fn lava_on_path_stops_the_bot() {
        let geo = Mock {
            hazards: vec![(200.0, 300.0)],
            ..Mock::flat()
        };
        let mut mv = Movement::default();
        let inp = input(
            Vec3::new(150.0, 0.0, 0.0),
            Vec3::new(250.0, 0.0, 0.0),
            Vec3::new(600.0, 0.0, 0.0),
            0.0,
        );
        let m = mv.step(&inp, &geo);
        assert_eq!(m.forward, 0.0, "hazard ahead: hold, never walk in");
        assert!(!has(&m, IN_JUMP));
    }

    #[test]
    fn ladder_climbs_up_and_jumps_off_top() {
        let geo = Mock::flat();
        let mut mv = Movement::default();
        let mut inp = input(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(30.0, 0.0, 100.0),
            0.0,
        );
        inp.on_ladder = true;
        let m = mv.step(&inp, &geo);
        assert!(m.up > 0.0 && m.forward > 0.0, "climb up, push into ladder");
        assert!(!has(&m, IN_JUMP));
        let mut top = input(
            Vec3::new(0.0, 0.0, 96.0),
            Vec3::ZERO,
            Vec3::new(30.0, 0.0, 100.0),
            0.0,
        );
        top.on_ladder = true;
        let m = mv.step(&top, &geo);
        assert!(has(&m, IN_JUMP), "jump off at the ladder top");
    }

    #[test]
    fn duck_jump_mounts_a_ledge() {
        let geo = Mock {
            floors: vec![(-2000.0, 500.0, 0.0), (500.0, 2000.0, 60.0)],
            walls: vec![(500.0, 0.0, 60.0)],
            hazards: vec![],
        };
        let mut mv = Movement::default();
        let inp = input(
            Vec3::new(470.0, 0.0, 0.0),
            Vec3::new(50.0, 0.0, 0.0),
            Vec3::new(520.0, 0.0, 60.0),
            0.0,
        );
        let m = mv.step(&inp, &geo);
        assert!(
            has(&m, IN_JUMP) && has(&m, IN_DUCK),
            "duck jump for a low ledge"
        );
    }

    #[test]
    fn gauss_jump_charges_secondary_then_releases() {
        let geo = Mock::gap(100.0, 700.0); // too wide for a longjump
        let mut mv = Movement::default();
        let mut inp = input(
            Vec3::new(60.0, 0.0, 0.0),
            Vec3::new(300.0, 0.0, 0.0),
            Vec3::new(1000.0, 0.0, 0.0),
            0.0,
        );
        inp.gauss_ready = true;
        let m1 = mv.step(&inp, &geo);
        assert!(!has(&m1, IN_JUMP), "charge frame: no jump yet");
        let aim = m1.aim.expect("gauss jump needs an aim point");
        assert!(
            aim.x < inp.pos.x - 40.0 && aim.z < inp.pos.z,
            "aim behind and below for recoil thrust"
        );
        assert!(
            !has(&m1, IN_ATTACK) && !has(&m1, IN_ATTACK2),
            "movement never emits fire bits"
        );
        let mut released = false;
        for _ in 0..48 {
            let m = mv.step(&inp, &geo);
            if has(&m, IN_JUMP) {
                released = true;
                assert!(m.aim.is_some(), "release frame keeps the aim point");
                assert!(
                    !has(&m, IN_ATTACK) && !has(&m, IN_ATTACK2),
                    "no fire bits from movement"
                );
                break;
            }
            assert!(m.aim.is_some(), "still charging: aim held");
        }
        assert!(released, "jump must come only on the release frame");
        // Cooldown: no immediate refire.
        let m2 = mv.step(&inp, &geo);
        assert!(m2.aim.is_none() && !has(&m2, IN_JUMP), "gauss on cooldown");
    }

    #[test]
    fn flat_longjump_on_open_ground() {
        let geo = Mock::flat();
        let mut mv = Movement::default();
        let mut inp = input(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(320.0, 0.0, 0.0),
            Vec3::new(700.0, 0.0, 0.0),
            0.0,
        );
        inp.longjump = true;
        let m1 = mv.step(&inp, &geo);
        assert!(
            has(&m1, IN_DUCK) && !has(&m1, IN_JUMP),
            "long flat run: frame 1 ducks"
        );
        inp.pos.x += 320.0 * inp.dt;
        let m2 = mv.step(&inp, &geo);
        assert!(has(&m2, IN_DUCK) && has(&m2, IN_JUMP), "frame 2: duck+jump");
    }

    #[test]
    fn flat_longjump_needs_module_and_300_speed() {
        let geo = Mock::flat();
        let mut mv = Movement::default();
        let mut inp = input(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(320.0, 0.0, 0.0),
            Vec3::new(700.0, 0.0, 0.0),
            0.0,
        );
        let no_module = mv.step(&inp, &geo);
        assert!(
            !has(&no_module, IN_DUCK),
            "no longjump module: plain run/bhop"
        );
        inp.longjump = true;
        inp.velocity = Vec3::new(290.0, 0.0, 0.0);
        let slow = mv.step(&inp, &geo);
        assert!(!has(&slow, IN_DUCK), "below 300 u/s: no longjump");
    }

    #[test]
    fn flat_longjump_has_a_cooldown() {
        let geo = Mock::flat();
        let mut mv = Movement::default();
        let mut inp = input(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(320.0, 0.0, 0.0),
            Vec3::new(700.0, 0.0, 0.0),
            0.0,
        );
        inp.longjump = true;
        let _ = mv.step(&inp, &geo); // arm
        inp.pos.x += 320.0 * inp.dt;
        let _ = mv.step(&inp, &geo); // duck+jump
        inp.on_ground = false;
        for _ in 0..10 {
            let _ = mv.step(&inp, &geo); // airborne
        }
        inp.on_ground = true;
        let m = mv.step(&inp, &geo);
        assert!(!has(&m, IN_DUCK), "longjump just used: cooldown holds");
    }

    #[test]
    fn flat_longjump_needs_a_clear_runway() {
        let geo = Mock {
            floors: vec![(-2000.0, 2000.0, 0.0)],
            walls: vec![(300.0, 0.0, 72.0)], // wall cuts the run-up short
            hazards: vec![],
        };
        let mut mv = Movement::default();
        let mut inp = input(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(320.0, 0.0, 0.0),
            Vec3::new(700.0, 0.0, 0.0),
            0.0,
        );
        inp.longjump = true;
        let m = mv.step(&inp, &geo);
        assert!(!has(&m, IN_DUCK), "no room for the run-up: no longjump");
    }

    #[test]
    fn no_gauss_into_an_abyss() {
        let geo = Mock {
            floors: vec![(-2000.0, 100.0, 0.0)],
            walls: vec![],
            hazards: vec![],
        }; // nothing beyond
        let mut mv = Movement::default();
        let mut inp = input(
            Vec3::new(60.0, 0.0, 0.0),
            Vec3::new(300.0, 0.0, 0.0),
            Vec3::new(1000.0, 0.0, 0.0),
            0.0,
        );
        inp.gauss_ready = true;
        let m = mv.step(&inp, &geo);
        assert!(!has(&m, IN_ATTACK), "no safe landing: no gauss");
        assert_eq!(m.forward, 0.0);
    }

    #[test]
    fn longjump_preferred_over_gauss_when_possible() {
        let geo = Mock::gap(100.0, 400.0);
        let mut mv = Movement::default();
        let mut inp = input(
            Vec3::new(60.0, 0.0, 0.0),
            Vec3::new(300.0, 0.0, 0.0),
            Vec3::new(800.0, 0.0, 0.0),
            0.0,
        );
        inp.longjump = true;
        inp.gauss_ready = true;
        let m = mv.step(&inp, &geo);
        assert!(!has(&m, IN_ATTACK), "longjump is cheaper than gauss");
        assert!(has(&m, IN_DUCK));
    }

    #[test]
    fn unstuck_wiggles_then_jumps() {
        let geo = Mock::flat();
        let mut mv = Movement::default();
        let inp = input(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(400.0, 0.0, 0.0),
            0.0,
        );
        for _ in 0..120 {
            mv.step(&inp, &geo); // bot never moves: stuck timer accrues past 1.5 s
        }
        let m = mv.step(&inp, &geo);
        assert!(
            has(&m, IN_BACK) && m.side != 0.0,
            "reverse and wiggle when stuck"
        );
        assert!(has(&m, IN_JUMP), "jump after prolonged stuck");
    }

    #[test]
    fn distant_pit_does_not_stop_walking() {
        let geo = Mock::gap(400.0, 500.0);
        let mut mv = Movement::default();
        let inp = input(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(280.0, 0.0, 0.0),
            Vec3::new(800.0, 0.0, 0.0),
            0.0,
        );
        let m = mv.step(&inp, &geo);
        assert!(m.forward > 0.0, "pit 400 u away must not gate walking");
        assert!(has(&m, IN_FORWARD));
    }

    #[test]
    fn wall_ahead_is_not_a_pit() {
        let geo = Mock {
            floors: vec![(-2000.0, 2000.0, 0.0)],
            walls: vec![(100.0, 0.0, 72.0)],
            hazards: vec![],
        };
        let mut mv = Movement::default();
        let inp = input(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(50.0, 0.0, 0.0),
            Vec3::new(800.0, 0.0, 0.0),
            0.0,
        );
        let m = mv.step(&inp, &geo);
        assert!(
            !has(&m, IN_DUCK) && !has(&m, IN_JUMP),
            "wall must not be mistaken for a gap to jump"
        );
    }

    #[test]
    fn holding_at_edge_long_picks_a_side_route() {
        let geo = Mock::gap(100.0, 400.0);
        let mut mv = Movement::default();
        let inp = input(
            Vec3::new(60.0, 0.0, 0.0),
            Vec3::new(300.0, 0.0, 0.0),
            Vec3::new(800.0, 0.0, 0.0),
            0.0,
        );
        let m1 = mv.step(&inp, &geo);
        assert_eq!(m1.forward, 0.0, "unsafe gap: hold at the edge first");
        for _ in 0..100 {
            let m = mv.step(&inp, &geo);
            if m.side != 0.0 {
                assert!(has(&m, IN_MOVELEFT) || has(&m, IN_MOVERIGHT));
                return;
            }
        }
        panic!("holding at the edge too long must slide sideways");
    }

    /// dt .01, speed 270 ground/air cycles: at most BHOP_MAX_CHAIN hops, then
    /// at least BHOP_REST seconds of grounded frames with no hop.
    #[test]
    fn bhop_limited_to_two_hops_then_rest() {
        let geo = Mock::flat();
        let mut mv = Movement::default();
        let mut inp = input(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(270.0, 0.0, 0.0),
            Vec3::new(4000.0, 0.0, 0.0),
            0.0,
        );
        inp.dt = 0.01;
        let frame_rest = (BHOP_REST / inp.dt) as usize;
        let mut chain = 0usize; // consecutive hops since the last full rest
        let mut rest_run = 0usize; // consecutive grounded no-hop frames
        for _ in 0..2000 {
            let m = mv.step(&inp, &geo);
            let jump = has(&m, IN_JUMP);
            if jump {
                if rest_run >= frame_rest {
                    chain = 0; // the rest window earned a fresh budget
                }
                assert!(
                    chain < BHOP_MAX_CHAIN,
                    "hop #{} in a row after only {} grounded rest frames (need {})",
                    chain + 1,
                    rest_run,
                    frame_rest
                );
                chain += 1;
                rest_run = 0;
                inp.on_ground = false; // the game leaves the ground
            } else if inp.on_ground {
                rest_run += 1;
            } else {
                inp.on_ground = true; // land after some air time
            }
            inp.pos.x += 270.0 * inp.dt;
        }
        assert!(
            chain >= BHOP_MAX_CHAIN,
            "expected bhop cycles, got {}",
            chain
        );
        assert!(
            rest_run > 0,
            "long run must end in a rest window, not more hops"
        );
    }

    #[test]
    fn bhop_needs_a_far_goal_256_does_not_hop() {
        let geo = Mock::flat();
        let mut mv = Movement::default();
        let inp = input(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(270.0, 0.0, 0.0),
            Vec3::new(256.0, 0.0, 0.0),
            0.0,
        );
        let m = mv.step(&inp, &geo);
        assert!(!has(&m, IN_JUMP), "256-unit roam: plain run, no hop");
    }

    #[test]
    fn bhop_requires_on_course_velocity() {
        let geo = Mock::flat();
        let mut mv = Movement::default();
        let inp = input(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(60.0, 264.0, 0.0),
            Vec3::new(800.0, 0.0, 0.0),
            0.0,
        );
        let m = mv.step(&inp, &geo);
        assert!(!has(&m, IN_JUMP), "crossways speed must not trigger a hop");
    }

    #[test]
    fn combat_hops_are_spaced_not_every_landing() {
        let geo = Mock::flat();
        let mut mv = Movement::default();
        let mut inp = input(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(270.0, 0.0, 0.0),
            Vec3::new(600.0, 0.0, 0.0),
            0.0,
        );
        inp.threat = Some(Vec3::new(250.0, 0.0, 0.0));
        inp.dt = 0.01;
        let mut jumps = 0;
        let mut min_gap = usize::MAX;
        let mut since_jump = usize::MAX;
        for _ in 0..1000 {
            let m = mv.step(&inp, &geo);
            if has(&m, IN_JUMP) {
                jumps += 1;
                min_gap = min_gap.min(since_jump);
                since_jump = 0;
                inp.on_ground = false; // the game leaves the ground
            } else {
                since_jump = since_jump.saturating_add(1);
                inp.on_ground = true;
            }
        }
        assert!(jumps > 0, "combat keeps some momentum hops");
        assert!(
            min_gap >= (COMBAT_HOP_PERIOD / inp.dt) as usize,
            "combat hops must respect the {} s cooldown, got every {} frames",
            COMBAT_HOP_PERIOD,
            min_gap
        );
    }

    #[test]
    fn slow_combat_never_hops() {
        let geo = Mock::flat();
        let mut mv = Movement::default();
        let mut inp = input(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(100.0, 0.0, 0.0),
            Vec3::new(600.0, 0.0, 0.0),
            0.0,
        );
        inp.threat = Some(Vec3::new(250.0, 0.0, 0.0));
        inp.dt = 0.01;
        for _ in 0..300 {
            assert!(
                !has(&mv.step(&inp, &geo), IN_JUMP),
                "slow combat strafe must not jump"
            );
        }
    }

    #[test]
    fn grounded_bot_never_repeats_a_hop() {
        let geo = Mock::flat();
        let mut mv = Movement::default();
        let mut inp = input(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(270.0, 0.0, 0.0),
            Vec3::new(4000.0, 0.0, 0.0),
            0.0,
        );
        inp.dt = 0.01;
        let mut jumps = 0;
        for _ in 0..500 {
            if has(&mv.step(&inp, &geo), IN_JUMP) {
                jumps += 1;
            }
        }
        assert_eq!(jumps, 1, "stuck on the ground: one hop, then no spam");
    }

    #[test]
    fn mandatory_gap_jump_works_while_bhop_is_resting() {
        let geo = Mock::gap(100.0, 400.0);
        let mut mv = Movement::default();
        let mut inp = input(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(270.0, 0.0, 0.0),
            Vec3::new(800.0, 0.0, 0.0),
            0.0,
        );
        inp.dt = 0.01;
        inp.longjump = true;
        // Burn the bhop budget on flat ground first.
        inp.pos = Vec3::new(-800.0, 0.0, 0.0);
        for _ in 0..4 {
            let m = mv.step(&inp, &geo);
            if has(&m, IN_JUMP) {
                inp.on_ground = false;
                break;
            }
            inp.pos.x += 270.0 * inp.dt;
        }
        inp.on_ground = true;
        inp.pos = Vec3::new(60.0, 0.0, 0.0);
        inp.velocity = Vec3::new(300.0, 0.0, 0.0);
        let m = mv.step(&inp, &geo);
        assert!(
            has(&m, IN_DUCK),
            "mandatory longjump over a gap ignores the bhop rest window"
        );
    }

    #[test]
    fn route_boost_only_on_long_clear_legs() {
        let geo = Mock::flat();
        let mut mv = Movement::default();
        let mut inp = input(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(280.0, 0.0, 0.0),
            Vec3::new(1500.0, 0.0, 0.0),
            0.0,
        );
        // No longjump module -> LJ unusable -> route boost fires.
        inp.gauss_ready = true;
        let m = mv.step(&inp, &geo);
        assert!(
            m.aim.is_some(),
            "long flat leg without LJ: gauss route boost"
        );
        assert!(!has(&m, IN_JUMP), "charge frame does not jump yet");
        // Same leg, but the destination is close: no spam boost.
        let mut mv2 = Movement::default();
        inp.destination = Vec3::new(300.0, 0.0, 0.0);
        let m2 = mv2.step(&inp, &geo);
        assert!(
            m2.aim.is_none() && !has(&m2, IN_JUMP),
            "short stroll: no boost"
        );
    }

    #[test]
    fn route_boost_prefers_longjump_and_respects_cooldown() {
        let geo = Mock::flat();
        let mut mv = Movement::default();
        let mut inp = input(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(320.0, 0.0, 0.0),
            Vec3::new(1500.0, 0.0, 0.0),
            0.0,
        );
        inp.longjump = true;
        inp.gauss_ready = true;
        let m = mv.step(&inp, &geo);
        assert!(
            has(&m, IN_DUCK) && m.aim.is_none(),
            "usable LJ beats a route boost"
        );
        // LJ spent -> its cooldown blocks; gauss route cooldown still fresh too.
        inp.on_ground = false;
        for _ in 0..5 {
            let _ = mv.step(&inp, &geo);
        }
        inp.on_ground = true;
        let m2 = mv.step(&inp, &geo);
        assert!(m2.aim.is_none(), "no route boost right after the LJ");
    }

    #[test]
    fn route_boost_aim_tracks_motion_and_releases_with_jump() {
        let geo = Mock::flat();
        let mut mv = Movement::default();
        let mut inp = input(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(280.0, 0.0, 0.0),
            Vec3::new(1500.0, 0.0, 0.0),
            0.0,
        );
        inp.gauss_ready = true;
        let _ = mv.step(&inp, &geo); // start charging
        let mut release_aim = None;
        let mut released = false;
        let mut ran = true;
        for _ in 0..64 {
            inp.pos.x += 280.0 * inp.dt; // keep moving while charging
            let m = mv.step(&inp, &geo);
            if !has(&m, IN_JUMP) {
                ran &= m.forward > 0.0 && has(&m, IN_FORWARD);
            }
            if has(&m, IN_JUMP) {
                released = true;
                release_aim = m.aim;
                break;
            }
            assert!(m.aim.is_some(), "aim held every charge frame");
        }
        assert!(released, "boost releases within charge time");
        assert!(ran, "route charge runs toward the goal every frame");
        let aim = release_aim.expect("release keeps the aim");
        assert!(
            aim.x > inp.pos.x - 200.0 && aim.x < inp.pos.x && aim.z < inp.pos.z,
            "aim recomputed behind/below the moved player, got {:?} vs {:?}",
            aim,
            inp.pos
        );
    }

    #[test]
    fn charge_aborts_when_gauss_lost_or_threat_appears() {
        let mut geo = Mock::flat();
        geo.floors[0].1 = 5500.0;
        let mut mv = Movement::default();
        let mut inp = input(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(280.0, 0.0, 0.0),
            Vec3::new(1500.0, 0.0, 0.0),
            0.0,
        );
        inp.gauss_ready = true;
        assert!(mv.step(&inp, &geo).aim.is_some(), "charging started");
        // Weapon lost mid-charge: no aim, no release jump...
        inp.gauss_ready = false;
        let m = mv.step(&inp, &geo);
        assert!(m.aim.is_none() && !has(&m, IN_JUMP), "abort on lost gauss");
        // ...and the abort starts the route cooldown: no instant retry spam.
        inp.gauss_ready = true;
        inp.destination.x = 5000.0;
        for _ in 0..590 {
            inp.pos += inp.velocity * inp.dt;
            let m = mv.step(&inp, &geo);
            assert!(m.aim.is_none(), "must stay cooled down after an abort");
        }
        for _ in 0..15 {
            inp.pos += inp.velocity * inp.dt;
            if mv.step(&inp, &geo).aim.is_some() {
                inp.threat = Some(inp.pos + Vec3::X * 200.0);
                assert!(mv.step(&inp, &geo).aim.is_none());
                return;
            }
        }
        panic!("boost unavailable after cooldown");
    }

    #[test]
    fn route_boost_needs_240_speed() {
        let geo = Mock::flat();
        let mut mv = Movement::default();
        let mut inp = input(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(239.0, 0.0, 0.0),
            Vec3::new(1500.0, 0.0, 0.0),
            0.0,
        );
        inp.gauss_ready = true;
        let m = mv.step(&inp, &geo);
        assert!(m.aim.is_none(), "below 240 u/s: no boost");
        inp.velocity = Vec3::new(269.9, 0.0, 0.0);
        let m2 = mv.step(&inp, &geo);
        assert!(m2.aim.is_some(), "269.9 u/s run speed: boost available");
    }

    #[test]
    fn route_boost_blocked_by_wall_or_low_ceiling() {
        let mut geo = Mock {
            floors: vec![(-2000.0, 2000.0, 0.0)],
            walls: vec![(300.0, 0.0, 72.0)], // wall cuts the route
            hazards: vec![],
        };
        let mut mv = Movement::default();
        let mut inp = input(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(280.0, 0.0, 0.0),
            Vec3::new(1500.0, 0.0, 0.0),
            0.0,
        );
        inp.gauss_ready = true;
        assert!(mv.step(&inp, &geo).aim.is_none(), "walled route: no boost");
        // Same leg under a low ceiling: still no boost.
        geo.walls.clear();
        let ceil = Mock {
            floors: vec![(-2000.0, 2000.0, 0.0), (-2000.0, 2000.0, 40.0)],
            walls: vec![],
            hazards: vec![],
        };
        let m = mv.step(&inp, &ceil);
        assert!(m.aim.is_none(), "low ceiling: no boost");
    }

    #[test]
    fn runway_chain_counts_toward_boost_eligibility() {
        let geo = Mock::flat();
        // Short hop to the next waypoint (<170), but the straight chain ahead
        // is long: the parent's known runway makes the leg boost-worthy.
        let mut mv = Movement::default();
        let mut inp = input(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(280.0, 0.0, 0.0),
            Vec3::new(150.0, 0.0, 0.0),
            0.0,
        );
        inp.gauss_ready = true;
        inp.runway = 900.0;
        assert!(
            mv.step(&inp, &geo).aim.is_some(),
            "straight chain runway: boost despite the short hop"
        );
        // No known runway -> the short hop alone stays a stroll.
        let mut mv2 = Movement::default();
        inp.runway = 0.0;
        assert!(
            mv2.step(&inp, &geo).aim.is_none(),
            "short hop without runway: no boost"
        );
        // Runway never overrides the wall check.
        let mut mv3 = Movement::default();
        let walled = Mock {
            floors: vec![(-2000.0, 2000.0, 0.0)],
            walls: vec![(300.0, 0.0, 72.0)],
            hazards: vec![],
        };
        inp.runway = 900.0;
        assert!(
            mv3.step(&inp, &walled).aim.is_none(),
            "runway must not boost into a wall"
        );
    }

    #[test]
    fn wants_gauss_matches_route_eligibility_ignoring_gauss_ready() {
        let geo = Mock::flat();
        let mut mv = Movement::default();
        let mut inp = input(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(280.0, 0.0, 0.0),
            Vec3::new(1500.0, 0.0, 0.0),
            0.0,
        );
        // Not marked gauss-ready: step would not boost, wants_gauss still asks.
        assert!(
            mv.wants_gauss(&inp, &geo),
            "eligible route requests the equip"
        );
        assert!(
            mv.step(&inp, &geo).aim.is_none(),
            "step without gauss_ready never boosts"
        );
        // Equip now: the same state boosts immediately.
        inp.gauss_ready = true;
        assert!(mv.step(&inp, &geo).aim.is_some());
        // Right after a boost the route cooldown blocks both paths.
        assert!(!mv.wants_gauss(&inp, &geo), "route cooldown blocks re-ask");
        // Short stroll: never eligible.
        let mv2 = Movement::default();
        inp.destination = Vec3::new(300.0, 0.0, 0.0);
        assert!(!mv2.wants_gauss(&inp, &geo), "stroll: no equip request");
    }

    #[test]
    fn arrived_bot_is_idle() {
        let geo = Mock::flat();
        let mut mv = Movement::default();
        let inp = input(
            Vec3::new(100.0, 0.0, 0.0),
            Vec3::ZERO,
            Vec3::new(104.0, 0.0, 0.0),
            0.0,
        );
        let m = mv.step(&inp, &geo);
        assert_eq!(m.buttons, 0);
        assert_eq!(m.forward, 0.0);
    }
}
