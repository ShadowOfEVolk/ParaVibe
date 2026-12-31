//! Brain-level simulation tests: cadence, visibility discipline, chargers,
//! swimming and respawn. Run with `cargo test`.

use super::*;
use crate::world::Trace;

/// Open map with one optional wall: the x=0 plane (all y/z).
struct Geo {
    wall: bool,
}

impl Geometry for Geo {
    fn trace(&self, from: Vec3, to: Vec3) -> Trace {
        self.hull(from, to, false)
    }
    fn hull(&self, from: Vec3, to: Vec3, _duck: bool) -> Trace {
        // Wall plane x=0 (all y/z), plus a flat floor at z=0 so downward
        // hull probes see ground: fall 0 means solid earth, not a pit.
        let wall = self.wall && (from.x < 0.0) != (to.x < 0.0);
        let floor = from.z > 0.0
            && to.z < 0.0
            && (!wall || {
                let f = (0.0 - from.x) / (to.x - from.x);
                let z = from.z + (to.z - from.z) * f;
                z > 0.0
            });
        if wall || floor {
            let f = if wall {
                (0.0 - from.x) / (to.x - from.x)
            } else {
                from.z / (from.z - to.z)
            };
            Trace {
                fraction: f,
                end: from + (to - from) * f,
                normal: if wall { Vec3::X } else { Vec3::Z },
                start_solid: false,
                all_solid: false,
                hit: 0,
            }
        } else {
            Trace {
                fraction: 1.0,
                end: to,
                normal: Vec3::ZERO,
                start_solid: false,
                all_solid: false,
                hit: -1,
            }
        }
    }
    fn hazardous(&self, _point: Vec3) -> bool {
        false
    }
}

fn profile() -> Profile {
    Profile {
        name: "bot".into(),
        model: "gordon".into(),
        aim: 8,
        aggression: 5,
        senses: 6,
        chat: 1,
    }
}

fn me(slot: i32, pos: Vec3) -> Player {
    Player {
        slot,
        pos,
        eye: pos + Vec3::Z * 32.0,
        alive: true,
        grounded: true,
        max_speed: 320.0,
        weapons: 1 << 2, // 9mmhandgun (HLSDK id 2, bit = 1 << id)
        active: 2,
        clip: 17,
        ..Player::default()
    }
}

fn enemy(slot: i32, pos: Vec3) -> Player {
    Player {
        slot,
        pos,
        eye: pos + Vec3::Z * 32.0,
        alive: true,
        health: 100.0,
        ..Player::default()
    }
}

const STEP: f32 = 0.015;

/// Advance `frames` ticks, returning the last action.
fn run(
    brain: &mut Brain,
    me: &Player,
    players: &[Player],
    items: &[Item],
    now: &mut f32,
    frames: usize,
) -> Action {
    let mut a = Action::default();
    for _ in 0..frames {
        a = brain.tick(
            me,
            players,
            items,
            &profile(),
            &mut Graph::default(),
            *now,
            STEP,
            &Geo { wall: true },
        );
        *now += STEP;
    }
    a
}

#[test]
fn dead_bot_emits_neutral_action() {
    let mut brain = Brain::default();
    let mut dead = me(0, Vec3::ZERO);
    dead.alive = false;
    let a = brain.tick(
        &dead,
        &[],
        &[],
        &profile(),
        &mut Graph::default(),
        0.0,
        STEP,
        &Geo { wall: true },
    );
    assert_eq!(a.buttons, 0);
    assert_eq!(a.forward, 0.0);
    assert!(a.selection.is_none());
}

#[test]
fn aims_only_while_enemy_is_visible() {
    let mut brain = Brain::default();
    let mut now = 0.0;
    let bot = me(0, Vec3::new(100.0, 0.0, 0.0));
    let foe = enemy(1, Vec3::new(1100.0, 0.0, 0.0));
    // 9mm fires on a ~0.25s cadence, so scan every frame instead of the last.
    let mut fired = false;
    let mut a = Action::default();
    for _ in 0..100 {
        // 1.5s engaged
        a = run(&mut brain, &bot, &[foe], &[], &mut now, 1);
        fired |= a.buttons & crate::combat::IN_ATTACK != 0;
    }
    // Engaged: aim converged on the enemy straight ahead (+x => yaw ~0).
    assert!(a.angles.y.abs() < 5.0, "yaw {}", a.angles.y);
    assert!(fired, "fires a converged 9mm shot");

    // Same enemy now behind the wall: no vision frames any more.
    let hidden = enemy(1, Vec3::new(-900.0, 0.0, 0.0));
    // The teleport happens between perception ticks (0.1s), and the stored
    // last-seen point is still in the open: up to one PERCEPTION_DT of
    // engagement on the stale snapshot is unavoidable. After the next
    // perception tick, silence forever.
    let warm = 8; // > PERCEPTION_DT / STEP
    let mut moved = run(&mut brain, &bot, &[hidden], &[], &mut now, warm);
    for _ in warm..200 {
        // 3s, past combat memory
        moved = run(&mut brain, &bot, &[hidden], &[], &mut now, 1);
        assert_eq!(
            moved.buttons & crate::combat::IN_ATTACK,
            0,
            "no trigger without vision"
        );
    }

    // Aim holds steady afterwards instead of tracking the hidden enemy.
    let later = run(&mut brain, &bot, &[hidden], &[], &mut now, 60);
    assert!(
        (later.angles.y - moved.angles.y).abs() < 10.0,
        "aim drifted {} -> {} while blind",
        moved.angles.y,
        later.angles.y
    );
}

#[test]
fn recharges_at_charger_with_in_use() {
    let mut brain = Brain::default();
    let mut now = 0.0;
    let mut bot = me(0, Vec3::new(40.0, 0.0, 0.0));
    bot.armor = 0.0;
    let charger = Item {
        id: 7,
        pos: Vec3::new(80.0, 0.0, 0.0),
        classname: "func_recharge".into(),
        available: true,
    };
    let a = run(&mut brain, &bot, &[], &[charger], &mut now, 10);
    assert!(a.buttons & IN_USE != 0, "presses IN_USE at the charger");
    assert_eq!(a.forward, 0.0, "stands still while recharging");
    assert!(
        a.angles.y.abs() < 10.0,
        "faces the charger, yaw {}",
        a.angles.y
    );
}

#[test]
fn forget_drops_enemy_memory() {
    let mut brain = Brain::default();
    let mut now = 0.0;
    let bot = me(0, Vec3::ZERO);
    let foe = enemy(1, Vec3::new(600.0, 0.0, 0.0));
    run(&mut brain, &bot, &[foe], &[], &mut now, 30);
    brain.forget(1);
    let a = run(&mut brain, &bot, &[], &[], &mut now, 5);
    assert_eq!(
        a.buttons & crate::combat::IN_ATTACK,
        0,
        "forgotten enemy is not engaged"
    );
}

#[test]
fn swims_in_three_dimensions() {
    let mut brain = Brain::default();
    let mut bot = me(0, Vec3::ZERO);
    bot.water = 2;
    bot.grounded = false;
    // Destination above: swim up.
    let m = brain.swim(&bot, bot.pos + Vec3::new(0.0, 0.0, 200.0));
    assert!(m.up > 0.0);
    // Destination below: swim down.
    let m = brain.swim(&bot, bot.pos - Vec3::Z * 200.0);
    assert!(m.up < 0.0);
    // Near the surface heading up to a close ledge: jump out.
    bot.pos = Vec3::new(0.0, 0.0, 0.0);
    let m = brain.swim(&bot, bot.pos + Vec3::new(40.0, 0.0, 60.0));
    assert!(
        m.buttons & crate::movement::IN_JUMP != 0,
        "climbs out at the surface"
    );
}

#[test]
fn hear_triggers_investigation_toward_sound() {
    let mut brain = Brain::default();
    let mut now = 0.0;
    let bot = me(0, Vec3::ZERO);
    brain.hear(Vec3::new(800.0, 0.0, 0.0), now);
    let a = run(&mut brain, &bot, &[], &[], &mut now, 30);
    // Facing +x (default yaw 0), a sound at +x should produce forward motion.
    assert!(
        a.forward > 0.0 || a.buttons & crate::movement::IN_FORWARD != 0,
        "investigates the sound, forward={}",
        a.forward
    );
}

#[test]
fn per_life_state_resets_on_death() {
    let mut brain = Brain::default();
    let mut now = 0.0;
    let bot = me(0, Vec3::ZERO);
    let foe = enemy(1, Vec3::new(600.0, 0.0, 0.0));
    run(&mut brain, &bot, &[foe], &[], &mut now, 30);
    let mut dead = bot;
    dead.alive = false;
    let a = brain.tick(
        &dead,
        &[foe],
        &[],
        &profile(),
        &mut Graph::default(),
        now,
        STEP,
        &Geo { wall: true },
    );
    assert_eq!(a.buttons, 0, "dead frame is neutral");
    // After respawn the brain resumes ticking with clean timers.
    let a = run(&mut brain, &bot, &[], &[], &mut now, 20);
    assert_eq!(
        a.angles,
        Vec3::ZERO,
        "fresh respawn starts with neutral aim"
    );
}

// ---------------------------------------------------------------------------
// Headless scenario runner: seeded fixtures, stepped movement and full
// replays (reproducibility). Physics: flat ground, no pits, jump buttons are
// ignored — the fixtures contain no vertical gameplay.
// ---------------------------------------------------------------------------

const SIM_DT: f32 = 0.05;
const SIM_START: f32 = 10.0;
const MAX_SPEED: f32 = 320.0;
/// Crate weapon convention (bit = 1 << id, ammo slot == id).
const W_GAUSS: u32 = 9;
const W_9MM: u32 = 2;
const FIRE_BITS: u16 = crate::combat::IN_ATTACK | crate::combat::IN_ATTACK2;

/// Tiny deterministic RNG so seeds actually shape the fixtures.
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Lcg(seed | 1)
    }
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / ((1u64 << 24) as f32)
    }
    fn jitter(&mut self, amp: f32) -> f32 {
        (self.next_f32() * 2.0 - 1.0) * amp
    }
}

fn yaw_to(from: Vec3, to: Vec3) -> f32 {
    (to.y - from.y).atan2(to.x - from.x).to_degrees()
}

fn angle_diff(a: f32, b: f32) -> f32 {
    let mut d = (b - a) % 360.0;
    if d > 180.0 {
        d -= 360.0;
    }
    if d < -180.0 {
        d += 360.0;
    }
    d
}

/// One simulated player plus its brain and nav graph (one of each per bot).
struct Bot {
    slot: i32,
    pos: Vec3,
    yaw: f32,
    pitch: f32,
    vel: Vec3,
    health: f32,
    armor: f32,
    weapons: u32,
    ammo: [i32; 32],
    clip: i32,
    longjump: bool,
    alive: bool,
    brain: Brain,
    graph: Graph,
    /// Fire bits the brain emitted on the last tick (for replay frames).
    buttons: u16,
}

impl Bot {
    fn gauss(slot: i32, pos: Vec3, yaw: f32) -> Self {
        let mut ammo = [0; 32];
        ammo[W_GAUSS as usize] = 50;
        Bot {
            slot,
            pos,
            yaw,
            pitch: 0.0,
            vel: Vec3::ZERO,
            health: 100.0,
            armor: 100.0,
            weapons: 1 << W_GAUSS,
            ammo,
            clip: -1, // gauss has no magazine
            longjump: true,
            alive: true,
            brain: Brain::default(),
            graph: Graph::default(),
            buttons: 0,
        }
    }

    fn nine_mm(slot: i32, pos: Vec3) -> Self {
        let mut ammo = [0; 32];
        ammo[W_9MM as usize] = 68;
        Bot {
            slot,
            pos,
            yaw: 0.0,
            pitch: 0.0,
            vel: Vec3::ZERO,
            health: 100.0,
            armor: 0.0,
            weapons: 1 << W_9MM,
            ammo,
            clip: 17,
            longjump: false,
            alive: true,
            brain: Brain::default(),
            graph: Graph::default(),
            buttons: 0,
        }
    }

    fn player(&self) -> Player {
        Player {
            slot: self.slot,
            pos: self.pos,
            eye: self.pos + Vec3::Z * 32.0,
            velocity: self.vel,
            yaw: self.yaw,
            pitch: self.pitch,
            health: self.health,
            armor: self.armor,
            weapons: self.weapons,
            ammo: self.ammo,
            clip: self.clip,
            longjump: self.longjump,
            alive: self.alive,
            grounded: true,
            max_speed: MAX_SPEED,
            ..Player::default()
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
struct BotFrame {
    pos: Vec3,
    yaw: f32,
    buttons: u16,
}

#[derive(Clone, PartialEq, Debug)]
struct Frame {
    now: f32,
    bots: Vec<BotFrame>,
}

/// A world of bots on an open (or once-walled) map, advanced in fixed ticks.
struct Sim {
    now: f32,
    dt: f32,
    wall: bool,
    bots: Vec<Bot>,
    items: Vec<Item>,
}

impl Sim {
    fn now_at() -> f32 {
        SIM_START
    }

    /// Two gauss carriers 500 apart on x, facing each other; the seed jitters
    /// the spawns. Works with `wall: false` (open duel) and `wall: true`
    /// (the existing Geo blocks the x=0 plane between them).
    fn duel(seed: u64) -> Self {
        let mut rng = Lcg::new(seed);
        let a = Vec3::new(-250.0 + rng.jitter(24.0), rng.jitter(24.0), 0.0);
        let b = Vec3::new(250.0 + rng.jitter(24.0), rng.jitter(24.0), 0.0);
        Sim {
            now: Sim::now_at(),
            dt: SIM_DT,
            wall: false,
            bots: vec![Bot::gauss(1, a, 0.0), Bot::gauss(2, b, 180.0)],
            items: Vec::new(),
        }
    }

    /// One 9mm bot with zero armor plus one pickup.
    fn fetch(seed: u64, classname: &str, item_pos: Vec3) -> Self {
        let mut rng = Lcg::new(seed);
        let pos = Vec3::new(rng.jitter(24.0), rng.jitter(24.0), 0.0);
        Sim {
            now: Sim::now_at(),
            dt: SIM_DT,
            wall: false,
            bots: vec![Bot::nine_mm(1, pos)],
            items: vec![Item {
                id: 7,
                pos: item_pos,
                classname: classname.into(),
                available: true,
            }],
        }
    }

    /// One fully geared gauss carrier, nothing else around.
    fn alone(seed: u64, pos: Vec3) -> Self {
        let _ = Lcg::new(seed);
        Sim {
            now: Sim::now_at(),
            dt: SIM_DT,
            wall: false,
            bots: vec![Bot::gauss(1, pos, 0.0)],
            items: Vec::new(),
        }
    }

    fn bot(&self, i: usize) -> &Bot {
        &self.bots[i]
    }

    fn frame(&self) -> Frame {
        Frame {
            now: self.now,
            bots: self
                .bots
                .iter()
                .map(|b| BotFrame {
                    pos: b.pos,
                    yaw: b.yaw,
                    buttons: b.buttons,
                })
                .collect(),
        }
    }

    /// Advance one tick: tick every brain, then integrate the client commands
    /// along the *new* view angles (GoldSrc executes RunPlayerMove moves in
    /// the frame of the angles sent with the command).
    fn step(&mut self) {
        let players: Vec<Player> = self.bots.iter().map(|b| b.player()).collect();
        let items = self.items.clone();
        let now = self.now;
        let dt = self.dt;
        for i in 0..self.bots.len() {
            let me = self.bots[i].player();
            let geo = Geo { wall: self.wall };
            let bot = &mut self.bots[i];
            let a = bot.brain.tick(
                &me,
                &players,
                &items,
                &profile(),
                &mut bot.graph,
                now,
                dt,
                &geo,
            );
            let y = a.angles.y.to_radians();
            let fwd = Vec3::new(y.cos(), y.sin(), 0.0);
            let right = Vec3::new(y.sin(), -y.cos(), 0.0); // GoldSrc +side = right
            let wish = (fwd * a.forward + right * a.side).clamp_length_max(MAX_SPEED);
            let b = &mut self.bots[i];
            b.vel = wish;
            b.pos += wish * dt;
            b.yaw = a.angles.y;
            b.pitch = a.angles.x;
            b.buttons = a.buttons;
        }
        self.now += dt;
    }

    fn run(&mut self, steps: usize) -> Vec<Frame> {
        let mut frames = Vec::with_capacity(steps);
        for _ in 0..steps {
            self.step();
            frames.push(self.frame());
        }
        frames
    }
}

#[test]
fn same_seed_same_replay() {
    let mut a = Sim::duel(0xC0FFEE);
    let mut b = Sim::duel(0xC0FFEE);
    let ra = a.run(120);
    let rb = b.run(120);
    assert_eq!(ra, rb, "identical seeds must replay identically");
}

#[test]
fn seed_changes_fixture() {
    let pa = Sim::duel(1).bots[0].pos;
    let pb = Sim::duel(2).bots[0].pos;
    assert!(pa.distance(pb) > 1.0, "different seeds must scatter spawns");
}

#[test]
fn hurt_bot_walks_to_battery() {
    let mut s = Sim::fetch(7, "item_battery", Vec3::new(400.0, 0.0, 0.0));
    let start = s.bot(0).pos;
    let item = Vec3::new(400.0, 0.0, 0.0);
    s.run(240);
    let end = s.bot(0).pos;
    assert!(
        end.distance(item) < 120.0,
        "arrives at the battery, at {}",
        end
    );
    assert!(
        start.distance(item) - end.distance(item) > 200.0,
        "actually closed the gap"
    );
}

#[test]
fn geared_bot_skips_useless_battery() {
    let mut s = Sim::alone(3, Vec3::new(0.0, 0.0, 0.0));
    // Battery behind and to the side; a geared bot has no use for it.
    let item = Vec3::new(-400.0, -200.0, 0.0);
    s.items.push(Item {
        id: 7,
        pos: item,
        classname: "item_battery".into(),
        available: true,
    });
    let frames = s.run(120);
    assert!(
        frames.iter().all(|f| f.bots[0].pos.distance(item) > 60.0),
        "never walks into the useless pickup"
    );
    assert!(
        s.bot(0).pos.distance(item) > 200.0,
        "does not end at the battery"
    );
}

#[test]
fn visible_enemy_switches_to_gauss_and_aims() {
    let mut s = Sim::duel(5);
    let frames = s.run(120);
    let want = yaw_to(s.bots[0].pos, s.bots[1].pos);
    assert!(
        angle_diff(frames.last().unwrap().bots[0].yaw, want).abs() < 25.0,
        "aim converged on the visible enemy"
    );
}

#[test]
fn gauss_carrier_selects_gauss_when_enemy_visible() {
    let mut s = Sim::duel(6);
    let players = vec![s.bots[0].player(), s.bots[1].player()];
    let items: Vec<Item> = Vec::new();
    let me = s.bots[0].player();
    let geo = Geo { wall: false };
    let bot = &mut s.bots[0];
    let a = bot.brain.tick(
        &me,
        &players,
        &items,
        &profile(),
        &mut bot.graph,
        s.now,
        SIM_DT,
        &geo,
    );
    assert_eq!(a.selection, Some("weapon_gauss"), "exact weapon choice");
    assert_eq!(
        a.buttons & FIRE_BITS,
        0,
        "never fires on the acquisition frame"
    );
}

#[test]
fn hidden_enemy_is_never_engaged() {
    let mut s = Sim::duel(8);
    s.wall = true; // the x=0 plane blocks every sight line
    let frames = s.run(120);
    assert!(
        frames
            .iter()
            .all(|f| f.bots.iter().all(|b| b.buttons & FIRE_BITS == 0)),
        "no trigger without vision"
    );
}

#[test]
fn goalless_bot_roams_facing_travel() {
    let mut s = Sim::alone(9, Vec3::new(0.0, 0.0, 0.0));
    let start = s.bot(0).pos;
    let frames = s.run(90); // 4.5 s
    let end = s.bot(0).pos;
    let moved = (end - start).length();
    assert!(
        moved > 100.0,
        "roams when there is no goal, moved {}",
        moved
    );
    let travel_yaw = yaw_to(start, end);
    assert!(
        angle_diff(frames.last().unwrap().bots[0].yaw, travel_yaw).abs() < 45.0,
        "faces where it walks"
    );
}

#[test]
#[ignore = "perf"]
fn bench_duel_2000_ticks() {
    use std::time::Instant;
    let mut s = Sim::duel(11);
    let start = Instant::now();
    for _ in 0..2000 {
        s.step();
    }
    std::hint::black_box((s.bot(0).pos, s.bot(1).pos, s.now));
    let elapsed = start.elapsed();
    println!(
        "duel: 2000 ticks in {:?} ({:.1} ns/tick)",
        elapsed,
        elapsed.as_nanos() as f64 / 2000.0
    );
}
