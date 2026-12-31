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

/// Advance `frames` ticks, returning the last action. The body applies every
/// command: the view angles and the wish move (flat, jump bits ignored) —
/// otherwise the navigator would rightly call a never-moving bot stuck.
fn run(
    brain: &mut Brain,
    me: &mut Player,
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
        let y = a.angles.y.to_radians();
        let fwd = Vec3::new(y.cos(), y.sin(), 0.0);
        let right = Vec3::new(y.sin(), -y.cos(), 0.0); // GoldSrc +side = right
        let wish = (fwd * a.forward + right * a.side).clamp_length_max(MAX_SPEED);
        me.pos += wish * STEP;
        me.eye = me.pos + Vec3::Z * 32.0;
        me.yaw = a.angles.y;
        me.pitch = a.angles.x;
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
    let mut bot = me(0, Vec3::new(100.0, 0.0, 0.0));
    let foe = enemy(1, Vec3::new(1100.0, 0.0, 0.0));
    // 9mm fires on a ~0.25s cadence, so scan every frame instead of the last.
    let mut fired = false;
    let mut a = Action::default();
    for _ in 0..100 {
        // 1.5s engaged
        a = run(&mut brain, &mut bot, &[foe], &[], &mut now, 1);
        fired |= a.buttons & crate::combat::IN_ATTACK != 0;
    }
    // Engaged: aim converged on the enemy. The bot moves while fighting, so
    // the bearing must be measured against the enemy's current position.
    let mut bearing = (foe.pos.y - bot.pos.y)
        .atan2(foe.pos.x - bot.pos.x)
        .to_degrees()
        - a.angles.y;
    bearing %= 360.0;
    if bearing > 180.0 {
        bearing -= 360.0;
    }
    if bearing < -180.0 {
        bearing += 360.0;
    }
    assert!(
        bearing.abs() < 5.0,
        "yaw {} vs bearing {}",
        a.angles.y,
        bearing
    );
    assert!(fired, "fires a converged 9mm shot");

    // Same enemy now behind the wall: no vision frames any more.
    let hidden = enemy(1, Vec3::new(-900.0, 0.0, 0.0));
    // The teleport happens between perception ticks (0.1s), and the stored
    // last-seen point is still in the open: up to one PERCEPTION_DT of
    // engagement on the stale snapshot is unavoidable. After the next
    // perception tick, silence forever.
    let warm = 8; // > PERCEPTION_DT / STEP
    run(&mut brain, &mut bot, &[hidden], &[], &mut now, warm);
    for _ in warm..200 {
        // 3s, past combat memory
        let moved = run(&mut brain, &mut bot, &[hidden], &[], &mut now, 1);
        assert_eq!(
            moved.buttons & crate::combat::IN_ATTACK,
            0,
            "no trigger without vision"
        );
    }

    // The view may swing while blind (the navigator scans toward the last
    // contact), but it must never track the hidden enemy's true position.
    let later = run(&mut brain, &mut bot, &[hidden], &[], &mut now, 60);
    let mut true_bearing = (hidden.pos.y - bot.pos.y)
        .atan2(hidden.pos.x - bot.pos.x)
        .to_degrees()
        - later.angles.y;
    true_bearing = (true_bearing % 360.0 + 360.0) % 360.0;
    assert!(
        true_bearing.min(360.0 - true_bearing) > 45.0,
        "yaw {} tracks hidden enemy at bearing offset {}",
        later.angles.y,
        true_bearing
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
    let a = run(&mut brain, &mut bot, &[], &[charger], &mut now, 10);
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
    let mut bot = me(0, Vec3::ZERO);
    let foe = enemy(1, Vec3::new(600.0, 0.0, 0.0));
    run(&mut brain, &mut bot, &[foe], &[], &mut now, 30);
    brain.forget(1);
    let a = run(&mut brain, &mut bot, &[], &[], &mut now, 5);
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
    let m = brain.swim(&bot, bot.pos + Vec3::new(0.0, 0.0, 200.0), 0.0);
    assert!(m.up > 0.0);
    // Destination below: swim down.
    let m = brain.swim(&bot, bot.pos - Vec3::Z * 200.0, 0.0);
    assert!(m.up < 0.0);
    // Near the surface heading up to a close ledge: jump out.
    bot.pos = Vec3::new(0.0, 0.0, 0.0);
    let m = brain.swim(&bot, bot.pos + Vec3::new(40.0, 0.0, 60.0), 0.0);
    assert!(
        m.buttons & crate::movement::IN_JUMP != 0,
        "climbs out at the surface"
    );
}

#[test]
fn hear_triggers_investigation_toward_sound() {
    let mut brain = Brain::default();
    let mut now = 0.0;
    let mut bot = me(0, Vec3::ZERO);
    brain.hear(Vec3::new(800.0, 0.0, 0.0), now);
    let a = run(&mut brain, &mut bot, &[], &[], &mut now, 30);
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
    let mut bot = me(0, Vec3::ZERO);
    let foe = enemy(1, Vec3::new(600.0, 0.0, 0.0));
    run(&mut brain, &mut bot, &[foe], &[], &mut now, 30);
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
    assert_eq!(a.forward, 0.0, "dead frame moves nothing");
    assert_eq!(a.side, 0.0, "dead frame moves nothing");
    assert_eq!(a.angles, Vec3::ZERO, "dead frame is aim neutral");
    assert!(a.selection.is_none(), "dead frame picks no weapon");

    // After respawn the brain resumes ticking with clean timers: its action
    // stream must match a fresh Brain that saw the same life, death and
    // respawn state — nothing stale leaks across the death boundary.
    let mut fresh = Brain::default();
    let mut now2 = 0.0;
    let mut twin = me(0, Vec3::ZERO);
    run(&mut fresh, &mut twin, &[foe], &[], &mut now2, 30);
    let mut dead_twin = twin;
    dead_twin.alive = false;
    let b = fresh.tick(
        &dead_twin,
        &[foe],
        &[],
        &profile(),
        &mut Graph::default(),
        now2,
        STEP,
        &Geo { wall: true },
    );
    assert_eq!(b.buttons, 0, "fresh brain's dead frame is neutral too");
    let a = run(&mut brain, &mut bot, &[], &[], &mut now, 20);
    let b = run(&mut fresh, &mut twin, &[], &[], &mut now2, 20);
    assert_eq!(
        (a.angles, a.forward, a.side, a.buttons, a.selection),
        (b.angles, b.forward, b.side, b.buttons, b.selection),
        "respawn matches a fresh Brain on the same state"
    );
    assert_eq!(
        a.buttons & crate::combat::IN_ATTACK,
        0,
        "no stale contact after respawn"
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
    active: u8,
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
            active: 0,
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
            active: W_9MM as u8,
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
            active: self.active,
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
            if a.selection == Some("weapon_gauss") {
                b.active = W_GAUSS as u8;
            }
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
fn boost_equips_then_charges_across_short_waypoints() {
    let geo = Geo { wall: false };
    let mut graph = Graph::default();
    for i in 0..=12 {
        graph.observe(2, Vec3::X * (100.0 * i as f32), true, false, i as f32, &geo);
    }
    let mut brain = Brain::default();
    brain.goal = Some(Vec3::X * 1200.0);
    let mut bot = me(1, Vec3::ZERO);
    bot.health = 100.0;
    bot.weapons |= 1 << WID_GAUSS;
    bot.ammo[GAUSS_AMMO_SLOT] = 50;
    bot.velocity = Vec3::X * 265.0;
    let mut held = 0;
    for tick in 0..130 {
        let now = 20.0 + tick as f32 * 0.01;
        brain.last_strategy = now;
        let a = brain.tick(&bot, &[], &[], &profile(), &mut graph, now, 0.01, &geo);
        if tick == 0 {
            assert_eq!(a.selection, Some("weapon_gauss"));
            bot.active = WID_GAUSS;
            bot.clip = -1;
        }
        if tick < 50 {
            assert_eq!(a.buttons & FIRE_BITS, 0);
        }
        if a.buttons & combat::IN_ATTACK2 != 0 {
            held += 1;
        } else if held > 0 {
            assert!(held >= 48);
            assert_ne!(a.buttons & crate::movement::IN_JUMP, 0);
            assert!(a.angles.y.abs() > 150.0 && a.angles.x > 0.0);
            return;
        }
        bot.pos += bot.velocity * 0.01;
        bot.eye = bot.pos + Vec3::Z * 28.0;
        bot.yaw = a.angles.y;
    }
    panic!("no recoil jump on a clear straight route");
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
fn advancing_on_gunfire_does_not_reverse_for_ordinary_loot() {
    let mut brain = Brain::default();
    let mut bot = me(1, Vec3::ZERO);
    bot.health = 100.0;
    let mut graph = Graph::default();
    let geo = Geo { wall: false };
    let fight = Vec3::X * 1100.0;
    let loot = [Item {
        id: 42,
        pos: -Vec3::X * 100.0,
        classname: "item_battery".into(),
        available: true,
    }];
    brain.noise(
        Noise {
            slot: 2,
            kind: Kind::Shot(7),
            pos: fight,
            volume: 1.0,
        },
        30.0,
    );
    for tick in 0..500 {
        let now = 30.0 + tick as f32 * 0.01;
        bot.pos = Vec3::X * (tick as f32 * 1.6);
        bot.eye = bot.pos + Vec3::Z * 28.0;
        bot.velocity = Vec3::X * 160.0;
        let a = brain.tick(&bot, &[], &loot, &profile(), &mut graph, now, 0.01, &geo);
        bot.yaw = a.angles.y;
        bot.pitch = a.angles.x;
        assert_eq!(brain.intent(), "hunt", "lost the pursuit at {now}");
        assert!(
            angle_diff(bot.yaw, 0.0).abs() < 60.0,
            "turned away at {now}"
        );
    }
    assert!(brain.strategy.experience.activity(fight, 35.0) > 0.5);
}

#[test]
fn investigates_contact_before_loot_and_leaves_after_checking() {
    let mut brain = Brain::default();
    let mut now = 0.0;
    let mut bot = me(0, Vec3::new(-600.0, 0.0, 0.0));
    bot.health = 100.0;
    // Ordinary loot off to the side; the fresh contact must outrank it.
    let battery_pos = Vec3::new(-300.0, -500.0, 0.0);
    let battery = Item {
        id: 2,
        pos: battery_pos,
        classname: "item_battery".into(),
        available: true,
    };
    let items = [battery];
    let contact = Vec3::new(-200.0, 0.0, 0.0);

    // 1. Enemy visible: engage.
    let foe = enemy(1, contact);
    let stationary =
        |brain: &mut Brain, bot: &mut Player, players: &[Player], now: &mut f32, frames| {
            let mut a = Action::default();
            for _ in 0..frames {
                a = brain.tick(
                    bot,
                    players,
                    &items,
                    &profile(),
                    &mut Graph::default(),
                    *now,
                    STEP,
                    &Geo { wall: true },
                );
                bot.yaw = a.angles.y;
                bot.pitch = a.angles.x;
                *now += STEP;
            }
            a
        };
    stationary(&mut brain, &mut bot, &[foe], &mut now, 30);

    // 2. Enemy gone, sounds keep firing near the last-seen spot: walk to the
    //    contact (yaw ~ 0) instead of peeling off to the battery, and keep
    //    heading there while the sound source jitters.
    let during = |brain: &mut Brain, bot: &mut Player, _: &[Item], now: &mut f32| {
        stationary(brain, bot, &[], now, 40)
    };
    let mut a = during(&mut brain, &mut bot, &items, &mut now);
    assert_eq!(
        a.buttons & crate::combat::IN_ATTACK,
        0,
        "no trigger without vision"
    );
    assert!(
        a.angles.y.abs() < 30.0,
        "walks to the contact, yaw {}",
        a.angles.y
    );
    for dy in [-80.0f32, 60.0, -40.0, 90.0] {
        brain.hear(Vec3::new(contact.x, dy, 0.0), now);
        a = during(&mut brain, &mut bot, &items, &mut now);
        assert!(
            a.angles.y.abs() < 30.0,
            "sound churn must not turn the bot around, yaw {}",
            a.angles.y
        );
    }

    // 3. Arrive at the contact: the spot counts as checked, and the bot
    //    leaves for the battery instead of orbiting the empty spot.
    bot.pos = Vec3::new(-260.0, 0.0, 0.0);
    bot.eye = bot.pos + Vec3::Z * 32.0;
    a = during(&mut brain, &mut bot, &items, &mut now);
    let to_battery = yaw_to(bot.pos, battery_pos);
    assert!(
        angle_diff(a.angles.y, to_battery).abs() < 30.0,
        "leaves toward the battery after the check, yaw {} vs {}",
        a.angles.y,
        to_battery
    );
    // No new contact near the checked spot: no walk-back.
    for _ in 0..4 {
        brain.hear(Vec3::new(contact.x + 60.0, 40.0, 0.0), now);
        a = during(&mut brain, &mut bot, &items, &mut now);
        assert!(
            angle_diff(a.angles.y, to_battery).abs() < 30.0,
            "never returns to the inspected point, yaw {}",
            a.angles.y
        );
    }
}

/// Long regression: an enemy engages, then vanishes behind a wall. The bot
/// must stop firing past COMBAT_MEMORY, keep walking forward along its
/// route, and NOT orbit the stale last-seen spot (net travel, yaw ~ travel).
#[test]
fn vanished_enemy_ends_pursuit_and_bot_walks_forward() {
    let mut s = Sim::duel(21);
    // A pistol cannot deliberately shoot through the wall like a gauss can.
    s.bots[0] = Bot::nine_mm(1, s.bots[0].pos);
    let engagement = s.run(40);
    assert!(
        engagement
            .iter()
            .any(|f| f.bots[0].buttons & FIRE_BITS != 0),
        "sanity: fired while visible"
    );
    // The enemy disappears: dead (perception skips it) and walled off.
    s.bots[1].alive = false;
    s.wall = true;
    let vanished_at = s.now;
    let frames = s.run(360); // 18 s: well past COMBAT_MEMORY and search memory

    // No trigger at any point after vision was lost.
    assert!(
        frames.iter().all(|f| f.bots[0].buttons & FIRE_BITS == 0),
        "never fires at a vanished enemy"
    );

    // Combat memory expiry actually releases the brain: past COMBAT_MEMORY
    // no frame may still chase the old enemy position.
    let memory_frames = frames
        .iter()
        .filter(|f| f.now - vanished_at > super::COMBAT_MEMORY)
        .count();
    assert!(memory_frames > 200, "runs long past combat memory");

    // Not an orbit: net displacement over the blind stretch is real travel.
    let start = frames.first().unwrap().bots[0].pos;
    let end = frames.last().unwrap().bots[0].pos;
    let net = (end - start).length();
    assert!(net > 200.0, "travels onward, net {}", net);

    // Compare each command with its own displacement, including turns.
    for w in frames
        .windows(2)
        .filter(|w| w[1].now - vanished_at > super::COMBAT_MEMORY)
    {
        let from = w[0].bots[0].pos;
        let to = w[1].bots[0].pos;
        if from == to {
            continue;
        }
        let travel = yaw_to(from, to);
        assert!(
            angle_diff(w.last().unwrap().bots[0].yaw, travel).abs() < 60.0,
            "walks where it faces, yaw {} vs travel {}",
            w.last().unwrap().bots[0].yaw,
            travel
        );
    }
}

// ---------------------------------------------------------------------------
// Perceptual latency (server RTT), tactical corner view, reset invariants.
// ---------------------------------------------------------------------------

fn fight_brain(latency_ms: f32) -> Brain {
    let mut b = Brain::default();
    b.latency_ms = latency_ms;
    b
}

/// Tick both brains on a shared clock without a moving body.
fn duel(
    fast: &mut Brain,
    slow: &mut Brain,
    fast_bot: &Player,
    slow_bot: &Player,
    players: &[Player],
    items: &[Item],
    now: &mut f32,
    frames: usize,
) -> Action {
    let mut last = Action::default();
    let geo = Geo { wall: true };
    for _ in 0..frames {
        fast.tick(
            fast_bot,
            players,
            items,
            &profile(),
            &mut Graph::default(),
            *now,
            STEP,
            &geo,
        );
        last = slow.tick(
            slow_bot,
            players,
            items,
            &profile(),
            &mut Graph::default(),
            *now,
            STEP,
            &geo,
        );
        *now += STEP;
    }
    last
}

#[test]
fn latency_delays_enemy_reaction() {
    let mut fast = fight_brain(0.0);
    let mut slow = fight_brain(300.0);
    let fb = me(0, Vec3::new(200.0, 0.0, 0.0));
    let e = [enemy(1, Vec3::new(700.0, 0.0, 0.0))];
    let mut now = 10.0;
    duel(&mut fast, &mut slow, &fb, &fb, &e, &[], &mut now, 14);
    assert_eq!(fast.intent(), "fight", "0 ms reacts immediately");
    assert_ne!(slow.intent(), "fight", "300 ms must not react at 210 ms");
    duel(&mut fast, &mut slow, &fb, &fb, &e, &[], &mut now, 30);
    assert_eq!(slow.intent(), "fight", "300 ms reacts by 660 ms");
}

#[test]
fn latency_delays_sound_response() {
    let mut fast = fight_brain(0.0);
    let mut slow = fight_brain(300.0);
    let fb = me(0, Vec3::new(200.0, 0.0, 0.0));
    fast.hear(Vec3::new(900.0, 0.0, 0.0), 10.0);
    slow.hear(Vec3::new(900.0, 0.0, 0.0), 10.0);
    let mut now = 10.0;
    duel(&mut fast, &mut slow, &fb, &fb, &[], &[], &mut now, 8);
    assert_eq!(fast.intent(), "hunt", "0 ms investigates at once");
    assert_ne!(slow.intent(), "hunt", "300 ms must not react at 120 ms");
    duel(&mut fast, &mut slow, &fb, &fb, &[], &[], &mut now, 30);
    assert_eq!(slow.intent(), "hunt", "300 ms investigates by 570 ms");
}

#[test]
fn delayed_sight_clears_behind_wall_and_stops_firing() {
    let mut fast = fight_brain(0.0);
    let mut slow = fight_brain(300.0);
    let fb = me(0, Vec3::new(200.0, 0.0, 0.0));
    let mut e = [enemy(1, Vec3::new(400.0, 0.0, 0.0))];
    let mut now = 10.0;
    duel(&mut fast, &mut slow, &fb, &fb, &e, &[], &mut now, 40);
    assert_eq!(slow.intent(), "fight");
    // Enemy slips behind the wall (x=0): the bot must never shoot at a
    // position it cannot see *now*, delayed snapshot or not.
    e[0].pos = Vec3::new(-100.0, 0.0, 0.0);
    e[0].eye = e[0].pos + Vec3::Z * 32.0;
    duel(&mut fast, &mut slow, &fb, &fb, &e, &[], &mut now, 10);
    assert_ne!(
        fast.intent(),
        "fight",
        "0 ms drops the hidden enemy at once"
    );
    assert_eq!(
        slow.intent(),
        "fight",
        "300 ms still trusts its stale sight"
    );
    let last = duel(&mut fast, &mut slow, &fb, &fb, &e, &[], &mut now, 40);
    assert_ne!(slow.intent(), "fight", "stale sight expires");
    assert_eq!(
        last.buttons & FIRE_BITS,
        0,
        "no shots once the LOS check fails"
    );
}

#[test]
fn corner_offset_peeks_toward_clearance() {
    let brain = Brain::default();
    let bot = me(0, Vec3::new(100.0, 0.0, 0.0));
    let geo = Geo { wall: true };
    // Wall (x=0) ahead on the way to -x: peek around it.
    let off = brain.corner_offset(&bot, Vec3::new(-900.0, 0.0, 0.0), &geo, 10.0);
    assert!(off.abs() > 15.0, "no peek toward the corner: {off}");
    // Open ground: view stays on the path.
    let off = brain.corner_offset(&bot, Vec3::new(900.0, 0.0, 0.0), &geo, 10.0);
    assert_eq!(off, 0.0);
}

#[test]
fn corner_recompose_keeps_wish_on_path() {
    // The view yaw rotates by `off` but the emitted wish move must stay the
    // vector movement planned along the path heading.
    let (yaw, off, f, s) = (30.0_f32, 25.0_f32, 200.0_f32, -80.0_f32);
    let (f2, s2) = recompose(yaw, off, f, s);
    let (sy, cy) = yaw.to_radians().sin_cos();
    let wish = Vec3::new(cy, sy, 0.0) * f + Vec3::new(sy, -cy, 0.0) * s;
    let (s2c, c2c) = (yaw + off).to_radians().sin_cos();
    let out = Vec3::new(c2c, s2c, 0.0) * f2 + Vec3::new(s2c, -c2c, 0.0) * s2;
    assert!((wish - out).length() < 1e-3, "wish rotated off the path");
    assert!((f2 - (f * off.to_radians().cos() - s * off.to_radians().sin())).abs() < 1e-3);
    assert!((s2 - (f * off.to_radians().sin() + s * off.to_radians().cos())).abs() < 1e-3);
}

#[test]
fn reset_life_keeps_latency_and_tactics() {
    let mut brain = fight_brain(300.0);
    brain.hear(Vec3::new(50.0, 0.0, 0.0), 10.0);
    let mut dead = me(0, Vec3::ZERO);
    dead.alive = false;
    brain.tick(
        &dead,
        &[],
        &[],
        &profile(),
        &mut Graph::default(),
        10.0,
        STEP,
        &Geo { wall: true },
    );
    // Server-set latency and the learned Tactics object survive the death;
    // transient buffers do not.
    assert_eq!(brain.latency_ms, 300.0);
    assert!(brain.sound_buf.is_empty());
    assert!(brain.sight_buf.is_empty());
    assert_eq!(brain.tactical_tag, None);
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

// ---------------------------------------------------------------------------
// Experience-driven goals: learned firing positions, personal damage
// memory (recorded, no longer a goal veto), per-life reset, smooth turning.
// ---------------------------------------------------------------------------

/// 100 Hz drive loop with a static body, measuring emitted commands. The
/// body never moves, but its view is fed back: the client applies the
/// angles of every command it sends.
fn run_hz100(brain: &mut Brain, bot: &mut Player, now: &mut f32, frames: usize) -> Vec<Action> {
    (0..frames)
        .map(|_| {
            let a = brain.tick(
                bot,
                &[],
                &[],
                &profile(),
                &mut Graph::default(),
                *now,
                0.01,
                &Geo { wall: false },
            );
            bot.yaw = a.angles.y;
            bot.pitch = a.angles.x;
            *now += 0.01;
            a
        })
        .collect()
}

#[test]
fn rear_running_and_incoming_damage_turn_the_view_without_blind_fire() {
    use crate::hearing::{Kind, Noise};
    for kind in [Kind::Step, Kind::Damage, Kind::Shot(6)] {
        let mut brain = Brain::default();
        let mut bot = me(1, Vec3::ZERO);
        bot.health = 100.0;
        let mut now = SIM_START;
        brain.noise(
            Noise {
                slot: if kind == Kind::Damage { 0 } else { 2 },
                kind,
                pos: -Vec3::X * 350.0,
                volume: 1.0,
            },
            now,
        );
        let frames = run_hz100(&mut brain, &mut bot, &mut now, 60);
        assert!(
            frames
                .iter()
                .any(|a| angle_diff(a.angles.y, 180.0).abs() < 25.0),
            "{kind:?} behind the bot must draw its attention"
        );
        assert!(frames.iter().all(|a| a.buttons & combat::IN_ATTACK == 0));
    }
}

#[test]
fn footsteps_redirect_the_watch_without_abandoning_the_perch() {
    use crate::hearing::{Kind, Noise};
    let mut brain = Brain::default();
    let mut bot = perch_bot();
    let mut now = SIM_START;
    run_balcony(&mut brain, &mut bot, &[], &mut now, 80);
    assert_eq!(brain.intent(), "position");
    let start = bot.pos;
    let yaw = bot.yaw.to_radians();
    let behind = -Vec3::new(yaw.cos(), yaw.sin(), 0.0);
    brain.noise(
        Noise {
            slot: 2,
            kind: Kind::Step,
            pos: start + behind * 240.0,
            volume: 1.0,
        },
        now,
    );
    let mut checked = false;
    for _ in 0..50 {
        let a = run_balcony(&mut brain, &mut bot, &[], &mut now, 1);
        checked |= angle_diff(a.angles.y, yaw.to_degrees() + 180.0).abs() < 25.0;
        assert_eq!(a.buttons & (combat::IN_ATTACK | combat::IN_ATTACK2), 0);
    }
    assert!(checked && bot.pos.distance(start) < 10.0);
}

#[test]
fn level_patrol_does_not_aim_at_waypoint_feet() {
    let mut brain = Brain::default();
    let mut bot = me(1, Vec3::ZERO);
    bot.velocity = Vec3::X * 250.0;
    bot.health = 100.0;
    let mut now = SIM_START;
    brain.last_strategy = now;
    brain.goal = Some(Vec3::X * 80.0);
    let frames = run_hz100(&mut brain, &mut bot, &mut now, 25);
    assert!(frames.iter().all(|a| a.angles.x.abs() < 5.0));
    assert!(frames.iter().any(|a| a.forward > 200.0));
}

#[test]
fn reverse_goal_turns_smoothly_at_100hz() {
    let mut brain = Brain::default();
    let mut now = 50.0;
    // Facing +x (yaw 0); a sound (investigation goal) lands behind at -x.
    brain.hear(Vec3::new(-600.0, 0.0, 0.0), now);
    let mut still = me(0, Vec3::ZERO);
    let frames = run_hz100(&mut brain, &mut still, &mut now, 60);
    // No instant flip: every frame turns at most the rate limit (540°/s
    // at 100 Hz = 5.4°/frame, + slack).
    let mut prev = 0.0f32;
    for (i, a) in frames.iter().enumerate() {
        if i == 0 {
            prev = a.angles.y;
            continue;
        }
        let step = angle_diff(prev, a.angles.y);
        assert!(
            step.abs() <= 5.5,
            "frame {i} yaw jumped {}° in one 10 ms tick",
            step
        );
        prev = a.angles.y;
    }
    let first = angle_diff(frames[1].angles.y, frames[0].angles.y).abs();
    let peak = frames
        .windows(2)
        .map(|p| angle_diff(p[1].angles.y, p[0].angles.y).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        first < peak * 0.8,
        "turn must accelerate, not rotate at constant speed"
    );
    // Facing away for the first stretch: forward drive is throttled to a
    // crawl until the view has swung around (no sprinting backwards).
    assert!(
        frames[5].forward.abs() < 40.0,
        "forward while facing away: {}",
        frames[5].forward
    );
    // ...but the turn completes well inside the half second: no dead end.
    let final_err = angle_diff(frames[59].angles.y, 180.0);
    assert!(
        final_err.abs() < 15.0,
        "yaw {} never reached ~180",
        frames[59].angles.y
    );
}

#[test]
fn hot_spot_keeps_attracting_despite_repeated_hurts() {
    let mut brain = Brain::default();
    let mut now = 50.0;
    let spot = Vec3::new(500.0, 0.0, 0.0);
    let mut bot = me(0, spot);
    // A hot spot: we scored kills here and opponents repeatedly hurt us here.
    for _ in 0..4 {
        brain.experience_mut().kill(spot);
        brain
            .experience_mut()
            .sight(spot, Vec3::new(900.0, 0.0, 0.0), now);
        brain.experience_mut().hurt(spot, 60.0);
    }
    run(&mut brain, &mut bot, &[], &[], &mut now, 100); // ~1.5 s of visiting it
    let danger = brain.experience().danger(spot);
    assert!(danger > 50.0, "danger at hurt spot: {danger}");
    // Damage taken no longer vetoes the goal: the hot spot stays attractive.
    let goal = brain.goal;
    assert!(
        goal.is_some_and(|g| g.distance(spot) <= 128.0),
        "goal {goal:?} fled the hot spot after repeated hurts"
    );
}

#[test]
fn learned_position_holds_scans_then_leaves_when_empty() {
    let hold = Vec3::new(300.0, 200.0, 0.0);
    let seen_at = Vec3::new(900.0, 400.0, 0.0);
    let mut s = Sim::alone(7, Vec3::new(-200.0, -100.0, 0.0));
    let t0 = Sim::now_at();
    // A firing position where we repeatedly scored kills with sight of foes.
    {
        let b = &mut s.bots[0].brain;
        for i in 0..4 {
            b.experience_mut().sight(hold, seen_at, t0 + i as f32);
            b.experience_mut().kill(hold);
        }
    }
    let mut last_goal = None;
    let mut arrived_at = None;
    let mut jumped = false;
    let mut yaw_samples = Vec::new();
    for _ in 0..400 {
        s.step();
        let goal = s.bots[0].brain.goal;
        last_goal = goal;
        if s.bots[0].pos.distance(hold) < 48.0 && arrived_at.is_none() {
            arrived_at = Some(s.now);
        }
        if let Some(t_arr) = arrived_at {
            if s.now - t_arr < 3.0 {
                yaw_samples.push(s.bots[0].yaw);
                if s.bots[0].buttons & crate::movement::IN_JUMP != 0 {
                    jumped = true;
                }
            }
        }
    }
    // Drove to the learned firing position...
    assert!(
        arrived_at.is_some(),
        "never targeted the learned position, goal {last_goal:?}"
    );
    // ...held it with a natural look-around scan (yaw swings) and no hopping.
    if !yaw_samples.is_empty() {
        let lo = yaw_samples.iter().cloned().fold(f32::INFINITY, f32::min);
        let hi = yaw_samples
            .iter()
            .cloned()
            .fold(f32::NEG_INFINITY, f32::max);
        let scanned = hi - lo;
        assert!(scanned > 15.0, "no scan while holding: {scanned}°");
        assert!(!jumped, "hopped while holding position");
    }
    // Empty position (no rewards for the whole hold) is dropped by ~10 s.
    let goal = last_goal;
    assert!(
        goal.map_or(true, |g| g.distance(hold) > 64.0),
        "still parked on the empty position after 20 s: {goal:?}"
    );
}

#[test]
fn respawn_adapts_goals_and_keeps_experience() {
    let punished = Vec3::new(-400.0, 0.0, 0.0);
    let mut brain = Brain::default();
    let mut now = 50.0;
    let mut bot = me(0, Vec3::new(400.0, 0.0, 0.0));
    let foe = enemy(1, Vec3::new(500.0, 0.0, 0.0));
    for _ in 0..4 {
        brain.experience_mut().hurt(punished, 70.0);
    }
    run(&mut brain, &mut bot, &[foe], &[], &mut now, 60); // engaged life
    let danger_before = brain.experience().danger(punished);
    // Die: transient target, combat memory and stale goal must clear.
    let mut dead = bot;
    dead.alive = false;
    brain.tick(
        &dead,
        &[foe],
        &[],
        &profile(),
        &mut Graph::default(),
        now,
        STEP,
        &Geo { wall: true },
    );
    assert!(brain.visible.is_none(), "transient target survived death");
    assert!(brain.goal.is_none(), "stale route goal survived death");
    assert!(!brain.had_sight, "sight latch survived death");
    // ...while everything learned persists.
    assert!(
        brain.experience().danger(punished) > 50.0,
        "danger memory lost on death"
    );
    assert_eq!(danger_before, brain.experience().danger(punished));
    // Respawned far from the punished spot: goals adapt, no drift back.
    let mut spawned = me(0, Vec3::new(600.0, 600.0, 0.0));
    run(&mut brain, &mut spawned, &[], &[], &mut now, 40);
    let goal = brain.goal;
    assert!(
        goal.map_or(true, |g| g.distance(punished) > 256.0),
        "respawned goal {goal:?} walks straight into the punished spot"
    );
}
/// Black-box regional-patrol regression: a graph with linked nearby
/// waypoints (fresh home cluster) and a further reachable branch (stale).
/// The bot must travel beyond its local area while patrolling, and still
/// take nearby urgent health inside the recently-visited region.
#[test]
fn patrols_beyond_local_region_but_grabs_nearby_urgent_health() {
    let geo = Geo { wall: false };
    // Fixture built through the public Graph::observe API: a linked line
    // of waypoints every 100 u (well under the 170 u longjump threshold)
    // from x=0 out to x=1200 and back, then home spurs walked last so the
    // home cluster ends up the most recently visited region. Hop times
    // match ~270 u/s; the test clock starts after the walk ends.
    fn walk(graph: &mut Graph, pts: &[Vec3], t: &mut f32, geo: &Geo) {
        for &p in pts {
            graph.observe(0, p, true, false, *t, geo);
            *t += 100.0 / 270.0;
        }
    }
    let mut graph = Graph::default();
    let mut t = 0.0;
    let line: Vec<Vec3> = (0..=12)
        .map(|i| Vec3::new(i as f32 * 100.0, 0.0, 0.0))
        .collect();
    let mut out_and_back = line.clone();
    // Through route at the far end: a visible empty stub should be skipped.
    let far = *line.last().unwrap();
    out_and_back.extend([far + Vec3::Y * 100.0, far, far - Vec3::Y * 100.0, far]);
    out_and_back.extend(line.iter().rev().skip(1).copied());
    walk(&mut graph, &out_and_back, &mut t, &geo);
    // Fresh home spurs off the origin node.
    walk(
        &mut graph,
        &[
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 100.0, 0.0),
            Vec3::new(0.0, 200.0, 0.0),
            Vec3::new(0.0, 100.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, -100.0, 0.0),
            Vec3::new(0.0, -200.0, 0.0),
            Vec3::new(0.0, -100.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
        ],
        &mut t,
        &geo,
    );
    // Start well after the fixture walk: no node is inside the fresh
    // window, but home is far fresher than the far branch.
    let mut now = t + 10.0;

    // Drive the bot like `run` but with one persistent graph, the way the
    // server runtime keeps a map's navigation data across ticks.
    fn drive(
        brain: &mut Brain,
        graph: &mut Graph,
        bot: &mut Player,
        items: &[Item],
        now: &mut f32,
        frames: usize,
        mut track: impl FnMut(&Player),
    ) {
        for _ in 0..frames {
            track(bot);
            let a = brain.tick(
                bot,
                &[],
                items,
                &profile(),
                graph,
                *now,
                STEP,
                &Geo { wall: false },
            );
            let y = a.angles.y.to_radians();
            let fwd = Vec3::new(y.cos(), y.sin(), 0.0);
            let right = Vec3::new(y.sin(), -y.cos(), 0.0);
            let wish = (fwd * a.forward + right * a.side).clamp_length_max(MAX_SPEED);
            bot.pos += wish * STEP;
            bot.eye = bot.pos + Vec3::Z * 32.0;
            bot.yaw = a.angles.y;
            *now += STEP;
            track(bot);
        }
    }

    let mut brain = Brain::default();
    let mut bot = me(0, Vec3::new(0.0, 0.0, 0.0));

    // 1. Patrolling: home cluster is fresh, the far branch is stale — the
    //    bot must reach beyond the local ~200 u cluster instead of pacing
    //    between nearby waypoints. Furthest progress counts: returning
    //    home afterwards is fine.
    let mut farthest_x = 0.0_f32;
    drive(&mut brain, &mut graph, &mut bot, &[], &mut now, 600, |b| {
        farthest_x = farthest_x.max(b.pos.x);
    }); // 9 s
    assert!(
        farthest_x > 700.0,
        "never left the local region for the far branch, farthest x {farthest_x}"
    );

    // 2. Back at the recently-visited home region, badly hurt, with a
    //    healthkit sitting right there: urgent health outranks the
    //    recency penalty, so the bot goes and takes it.
    let kit_pos = Vec3::new(0.0, -180.0, 0.0);
    let kit = Item {
        id: 1,
        pos: kit_pos,
        classname: "item_healthkit".into(),
        available: true,
    };
    bot.pos = Vec3::new(20.0, 20.0, 0.0);
    bot.eye = bot.pos + Vec3::Z * 32.0;
    bot.health = 15.0;
    let mut nearest_kit = f32::INFINITY;
    drive(
        &mut brain,
        &mut graph,
        &mut bot,
        &[kit],
        &mut now,
        300,
        |b| {
            nearest_kit = nearest_kit.min(b.pos.distance(kit_pos));
        },
    ); // 4.5 s
    assert!(
        nearest_kit < 64.0,
        "ignored nearby urgent health in the recent region, closest {nearest_kit}"
    );

    // 3. Healed again and no loot left: the bot resumes roaming outward
    //    rather than pacing the same home area it just frequented.
    bot.health = 100.0;
    let mut widest_from_kit = 0.0_f32;
    drive(&mut brain, &mut graph, &mut bot, &[], &mut now, 600, |b| {
        widest_from_kit = widest_from_kit.max(b.pos.distance(kit_pos));
    }); // 9 s
    assert!(
        widest_from_kit > 400.0,
        "paces the home region instead of roaming outward, widest {widest_from_kit}"
    );
}
// ---------------------------------------------------------------------------
// Synthetic balcony: geometric overlook discovery with empty history. GoldSrc
// hull conventions: pos is hull center, ground sits 36 below pos, eye +28.
// The deck is the strip x∈[0,400], |y|≤400 (pos level z=0, deck floor -36);
// a lower floor (pos level -192) lies beyond the front edge and is only
// reachable by downward traces.
// ---------------------------------------------------------------------------

const DECK_FLOOR: f32 = -36.0;
const LOWER_FLOOR: f32 = -192.0;
const EYE_UP: f32 = 28.0;

fn on_deck(x: f32, y: f32) -> bool {
    (0.0..=400.0).contains(&x) && y.abs() <= 400.0
}

struct Balcony;

impl Geometry for Balcony {
    fn trace(&self, from: Vec3, to: Vec3) -> Trace {
        self.hull(from, to, false)
    }
    fn hull(&self, from: Vec3, to: Vec3, _duck: bool) -> Trace {
        let mut best: Option<(f32, Vec3)> = None;
        // Deck front face: the x=400 plane up to the deck walk surface.
        if (from.x < 400.0) != (to.x < 400.0) {
            let f = (400.0 - from.x) / (to.x - from.x);
            let z = from.z + (to.z - from.z) * f;
            if z < DECK_FLOOR {
                best = Some((f, Vec3::X));
            }
        }
        // Floors: deck slab under the platform strip, lower ground elsewhere.
        for floor_z in [DECK_FLOOR, LOWER_FLOOR] {
            if from.z > floor_z && to.z < floor_z {
                let f = (from.z - floor_z) / (from.z - to.z);
                let p = from.lerp(to, f);
                if on_deck(p.x, p.y) == (floor_z == DECK_FLOOR) && best.is_none_or(|(bf, _)| f < bf)
                {
                    best = Some((f, Vec3::Z));
                }
            }
        }
        match best {
            Some((f, normal)) => Trace {
                fraction: f,
                end: from + (to - from) * f,
                normal,
                start_solid: false,
                all_solid: false,
                hit: 0,
            },
            None => Trace {
                fraction: 1.0,
                end: to,
                normal: Vec3::ZERO,
                start_solid: false,
                all_solid: false,
                hit: -1,
            },
        }
    }
    fn hazardous(&self, _point: Vec3) -> bool {
        false
    }
}

/// Like `run`, but on the balcony world.
fn run_balcony(
    brain: &mut Brain,
    me: &mut Player,
    players: &[Player],
    now: &mut f32,
    frames: usize,
) -> Action {
    let mut a = Action::default();
    for _ in 0..frames {
        a = brain.tick(
            me,
            players,
            &[],
            &profile(),
            &mut Graph::default(),
            *now,
            STEP,
            &Balcony,
        );
        let y = a.angles.y.to_radians();
        let fwd = Vec3::new(y.cos(), y.sin(), 0.0);
        let right = Vec3::new(y.sin(), -y.cos(), 0.0);
        let wish = (fwd * a.forward + right * a.side).clamp_length_max(MAX_SPEED);
        me.pos += wish * STEP;
        me.eye = me.pos + Vec3::Z * EYE_UP;
        me.yaw = a.angles.y;
        me.pitch = a.angles.x;
        *now += STEP;
    }
    a
}

/// Healthy, armored gauss carrier on the balcony overlooking the lower floor.
fn perch_bot() -> Player {
    let mut bot = me(0, Vec3::new(360.0, 0.0, 0.0));
    bot.eye = bot.pos + Vec3::Z * EYE_UP;
    bot.health = 100.0;
    bot.armor = 100.0;
    bot.weapons = (1 << 2) | (1 << W_GAUSS);
    bot.active = W_GAUSS as u8;
    bot.clip = -1; // gauss has no magazine
    bot.ammo[W_GAUSS as usize] = 50;
    bot
}

fn span(vals: impl Iterator<Item = f32>) -> f32 {
    let (lo, hi) = vals.fold((f32::MAX, f32::MIN), |(lo, hi), v| (lo.min(v), hi.max(v)));
    hi - lo
}

#[test]
fn balcony_holds_watching_below_then_leaves_when_empty() {
    let mut brain = Brain::default();
    let mut now = SIM_START;
    let mut bot = perch_bot();
    let perch = bot.pos;

    // 18 s ceiling: hold and departure must both happen inside it, but the
    // exact moments are the brain's business.
    let mut frames: Vec<(Vec3, f32, f32)> = Vec::with_capacity(1200);
    for _ in 0..1200 {
        let a = run_balcony(&mut brain, &mut bot, &[], &mut now, 1);
        frames.push((bot.pos, a.angles.x, a.angles.y));
    }

    let still: Vec<bool> = frames.iter().map(|f| f.0.distance(perch) < 40.0).collect();
    let hold_frames = (2.0 / STEP) as usize;
    let mut hold: Option<(usize, usize)> = None;
    let mut i = 0;
    while i < still.len() {
        if !still[i] {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < still.len() && still[j] {
            j += 1;
        }
        if j - i >= hold_frames {
            hold = Some((i, j));
            break;
        }
        i = j;
    }
    let (hs, he) = hold.expect("never stood still on the balcony overlooking the lower floor");

    // While holding: looks down at the lower floor, the view keeps moving,
    // and the yaw sweeps into the open sector beyond the deck edge (+x).
    let win = &frames[hs..he];
    assert!(
        win.iter().any(|f| f.1 > 8.0),
        "held without ever looking down, max pitch {:?}",
        win.iter().map(|f| f.1).fold(f32::MIN, f32::max)
    );
    assert!(
        span(win.iter().map(|f| f.1)) + span(win.iter().map(|f| f.2)) > 10.0,
        "view frozen during the hold"
    );
    assert!(
        win.iter().any(|f| angle_diff(f.2, 0.0).abs() < 90.0),
        "never faced the open lower floor while holding"
    );

    // Empty watch: the bot must eventually depart the perch.
    assert!(
        frames[he..].iter().any(|f| f.0.distance(perch) > 150.0),
        "never departed the empty perch"
    );
}

#[test]
fn visible_foe_breaks_balcony_hold() {
    let mut brain = Brain::default();
    let mut now = SIM_START;
    let mut bot = perch_bot();
    let perch = bot.pos;
    // On the lower floor; its chest (pos+40) clears the deck edge on the
    // eye→chest sight line.
    let mut foe = enemy(1, Vec3::new(1000.0, 0.0, LOWER_FLOOR + 36.0));
    foe.eye = foe.pos + Vec3::Z * EYE_UP;

    let mut players: Vec<Player> = Vec::new();
    let mut still = 0usize;
    let mut aimed_or_fired = false;
    let mut moved_off = false;
    for _ in 0..1600 {
        let a = run_balcony(&mut brain, &mut bot, &players, &mut now, 1);
        if players.is_empty() {
            still = if bot.pos.distance(perch) < 40.0 {
                still + 1
            } else {
                0
            };
            if still >= (1.5 / STEP) as usize {
                let yaw = bot.yaw.to_radians();
                foe.pos =
                    perch + Vec3::new(640.0 * yaw.cos(), 640.0 * yaw.sin(), LOWER_FLOOR + 36.0);
                foe.eye = foe.pos + Vec3::Z * EYE_UP;
                assert_eq!(Balcony.trace(bot.eye, foe.eye).fraction, 1.0);
                players = vec![foe];
            }
        } else {
            let bearing = yaw_to(bot.pos, foe.pos);
            aimed_or_fired |=
                brain.visible.is_some() && angle_diff(a.angles.y, bearing).abs() < 30.0;
            moved_off |= bot.pos.distance(perch) > 60.0;
            if aimed_or_fired && moved_off {
                break;
            }
        }
    }
    assert!(aimed_or_fired, "visible foe never drew aim or fire");
    assert!(moved_off, "hold persisted despite a visible foe");
}
