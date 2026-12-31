//! Game lifecycle and population management for ParaVibe bots.
//!
//! Entry points are the safe module-level functions the plugin calls. All
//! state lives in a `thread_local!` `RefCell`; callbacks that reenter while
//! the state is borrowed (the engine calls back into the plugin during
//! `drive`/`say`/`kick`) push events onto a pending queue that the next
//! `frame()` drains, so no death/inventory event is lost.

use crate::brain::Brain;
use crate::config::Config;
use crate::dialogue::{Chat, Event, Speaker};
use crate::engine;
use crate::experience::Experience;
use crate::hearing::{Kind, Noise};
use crate::movement::IN_JUMP;
use crate::navigation::Graph;
use crate::tactics::Tactics;
use crate::world::{Action, Item, Player, Profile};
use glam::Vec3;
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Seconds after death before the bot starts pressing fire to respawn.
const RESPAWN_DELAY: f32 = 2.0;
/// The respawn attack tap alternates attack/release on this period.
const RESPAWN_TAP: f32 = 0.25;
/// Seconds between bot joins when the population needs to grow.
const JOIN_INTERVAL: f32 = 1.0;
/// Seconds between debug dumps while debug mode is on.
const DEBUG_INTERVAL: f32 = 1.0;
/// Footfall stride distance in units; running covers this per footfall.
const STEP_DIST: f32 = 62.0;
/// Lower bound between synthesized footfalls, whatever the speed.
const STEP_MIN_GAP: f32 = 0.25;
/// Horizontal speed at or above which a client counts as running.
const RUN_SPEED: f32 = 150.0;
/// One-frame displacement beyond any legal movement is a teleport/placement.
const TELEPORT_DIST: f32 = 256.0;
/// Damage origins this close (horizontal) to the listener are the bolt or
/// blast at the victim itself: no bearing to learn, so they are ignored.
const DAMAGE_NEAR: f32 = 48.0;
/// Consecutive engine hooks replaying one sound land within this window.
const HOOK_WINDOW: f32 = 0.1;
/// Hook replays of one sound originate within this distance of each other.
const HOOK_NEAR: f32 = 64.0;
/// Frame-time spikes (loading hitches) skip the brain tick entirely.
const MAX_DT: f32 = 0.5;
/// Bots join while at least this many real clients (watchers included).
const REAL_MIN: usize = 1;
/// HLDM `IN_ATTACK` button bit.
const IN_ATTACK: u16 = 1 << 0;
/// Seconds between experience dirty checkpoints (never per tick).
const EXP_SAVE_INTERVAL: f32 = 30.0;
/// Seconds between real-client ping scans for latency emulation.
const PING_SCAN_INTERVAL: f32 = 10.0;
/// Latency fallback when no real client reports a ping.
const PING_FALLBACK: f32 = 50.0;
/// How fast the emulated latency chases its per-frame target.
const PING_SMOOTH: f32 = 3.0;

/// Horizontal (X/Y) distance; movement and damage bearings are planar in HL.
fn horiz_dist(a: Vec3, b: Vec3) -> f32 {
    (Vec3::new(a.x, a.y, 0.0) - Vec3::new(b.x, b.y, 0.0)).length()
}

/// Pure footfall machine over one snapshot. Returns the kind to emit, if
/// any, and the updated tracker: running strides emit Step at discrete
/// footfalls, groundings emit Jump; stationary, crouch-walking, ladder,
/// water, dead and spectator/proxy clients stay silent, and a displacement
/// beyond any legal frame movement (teleport, respawn placement) resets
/// without emitting. Nothing is remembered beyond the tracker.
fn step_update(trk: Option<StepTrk>, p: &Player, now: f32) -> (Option<Kind>, StepTrk) {
    let Some(mut trk) = trk else {
        return (
            None,
            StepTrk {
                foot: p.pos,
                last: now,
                grounded: p.grounded,
            },
        );
    };
    let was_grounded = trk.grounded;
    trk.grounded = p.grounded;
    if !p.alive || p.spectator || p.proxy || p.ducked || p.water > 0 || p.ladder {
        return (None, trk);
    }
    if horiz_dist(trk.foot, p.pos) > TELEPORT_DIST {
        trk.foot = p.pos;
        trk.last = now;
        return (None, trk);
    }
    if !was_grounded && p.grounded {
        // Landing thump; strides measure afresh from here.
        trk.foot = p.pos;
        trk.last = now;
        return (Some(Kind::Jump), trk);
    }
    let speed = horiz_dist(p.velocity, Vec3::ZERO);
    if p.grounded
        && speed >= RUN_SPEED
        && now - trk.last >= STEP_MIN_GAP
        && horiz_dist(trk.foot, p.pos) >= STEP_DIST
    {
        trk.foot = p.pos;
        trk.last = now;
        return (Some(Kind::Step), trk);
    }
    if !p.grounded || speed < RUN_SPEED {
        // Not running: strides never accumulate across the quiet stretch.
        trk.foot = p.pos;
    }
    (None, trk)
}

/// Damage origins at least DAMAGE_NEAR away (horizontal, from the
/// listener's eye) carry a learnable bearing.
fn damage_audible(eye: Vec3, pos: Vec3) -> bool {
    horiz_dist(eye, pos) >= DAMAGE_NEAR
}

/// Consecutive engine hooks (EmitSound + event dispatch) replay one sound:
/// same source within HOOK_WINDOW seconds and HOOK_NEAR units is a replay.
fn hook_duplicate(prev: Option<(i32, f32, Vec3)>, slot: i32, pos: Vec3, now: f32) -> bool {
    matches!(
        prev,
        Some((s, t, p)) if s == slot && now - t < HOOK_WINDOW && horiz_dist(p, pos) < HOOK_NEAR
    )
}

/// Jump command = rising edge of the jump button while grounded.
fn jump_rising(grounded: bool, prev: u16, next: u16) -> bool {
    grounded && (prev & IN_JUMP) == 0 && (next & IN_JUMP) != 0
}

const LOG_PREFIX: &str = "[paravibe] ";

struct Bot {
    slot: i32,
    userid: i32,
    /// Index into `Config::profiles`.
    profile: usize,
    brain: Brain,
    /// `Some(when)` while dead; respawn happens by tapping fire in-place.
    respawn_at: Option<f32>,
    /// Last drive output (forward, side, buttons) for the debug dump.
    last_action: (f32, f32, u16),
    /// Cumulative jump button rising edges while grounded, since joining.
    jumps: u32,
    /// Health at the previous tick, to detect damage taken.
    last_health: f32,
    kills: u32,
    deaths: u32,
    /// `false` after a failed experience read: the file is never written
    /// until a successful load proves we are not clobbering good data.
    exp_ok: bool,
    /// New experience was fed since the last checkpoint save.
    exp_dirty: bool,
    /// Experience length at the last save; a changed length marks dirty too.
    exp_saved_len: usize,
    /// Latest cached listener eye position, refreshed once per frame from
    /// the drive-loop snapshot: noise delivery never calls engine::players().
    eye: Vec3,
    /// `false` after a failed tactics read: the file is never written
    /// until a successful load proves we are not clobbering good data.
    tac_ok: bool,
    /// Tactics changed (death/cue/observe) since the last checkpoint save.
    tac_dirty: bool,
}

impl Bot {
    fn alive(&self) -> bool {
        self.respawn_at.is_none()
    }
}

/// What the population controller wants this frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pop {
    Add,
    Hold,
    Kick,
}

/// Events that arrived while the state was borrowed (reentrant callbacks).
enum Ev {
    Cue {
        key: u64,
        pos: Vec3,
        volume: f32,
    },
    Command {
        name: String,
    },
    Death {
        killer: i32,
        victim: i32,
        weapon: String,
    },
    Pickup {
        slot: i32,
        weapon: String,
    },
    Noise {
        n: Noise,
    },
    Damage {
        slot: i32,
        pos: Vec3,
    },
    Hear {
        slot: i32,
        text: String,
    },
    Disconnect {
        slot: i32,
    },
}

struct Server {
    /// Next `now` at which dirty experience files are checkpointed.
    next_exp_save: f32,
    config: Config,
    config_dir: PathBuf,
    /// `None` if personalities failed to load; chat is then disabled.
    chat: Option<Chat>,
    graph: Graph,
    bots: Vec<Bot>,
    map: String,
    /// Average real-client ping (bots and proxies excluded), rescanned every
    /// `PING_SCAN_INTERVAL`; fallback while nobody reports one.
    avg_ping: f32,
    next_ping_scan: f32,
    /// SplitMix64 state seeded from the config seed.
    rng: u64,
    /// Cached `engine::items()` scan (whole-map scan + allocation), at most
    /// 4x per second and only while bots exist; dropped on map change.
    items_cache: Option<(Vec<Item>, f32)>,
    next_join: f32,
    next_debug: f32,
    debug: bool,
    last_now: Option<f32>,
    /// Footfall trackers per live client slot, for synthesized Step/Jump.
    steps: HashMap<i32, StepTrk>,
    /// Last hook-routed noise (source, when, where), to drop replays of one
    /// sound arriving through both the EmitSound and the event hook.
    last_hook: Option<(i32, f32, Vec3)>,
}

/// Footfall tracker for one client slot, fed from per-frame snapshots.
#[derive(Clone, Copy, Debug, Default)]
struct StepTrk {
    /// Position of the last footfall (or the prospective first one).
    foot: Vec3,
    /// Time of the last emitted footfall (cadence lower bound).
    last: f32,
    grounded: bool,
}

impl Server {
    fn rand(&mut self) -> u64 {
        self.rng = self.rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Humans exclude fake clients, FL_PROXY spectators and ordinary
    /// spectators (`Player::spectator`; HLDM observers). They still occupy
    /// slots, which `bot_capacity` counts. A dead human awaiting respawn
    /// still counts as playing.
    fn humans(players: &[Player]) -> usize {
        players
            .iter()
            .filter(|p| !p.fake && !p.proxy && !p.spectator)
            .count()
    }

    /// Real clients: everything the engine connected that is not a fake
    /// client or a proxy — playing humans and watchers alike. Watchers-only
    /// sessions still run bots, so their duels persist like solo sessions.
    fn real(players: &[Player]) -> usize {
        players.iter().filter(|p| !p.fake && !p.proxy).count()
    }

    /// Real-client average ping, bots and proxies excluded, non-positive
    /// samples (clients that have not reported yet) filtered out. Individual
    /// bot latency derives from this in `latency_target`.
    fn ping_average(samples: impl IntoIterator<Item = i32>) -> f32 {
        let (sum, n) = samples
            .into_iter()
            .filter(|&ms| ms > 0)
            .fold((0i64, 0usize), |(s, n), ms| (s + i64::from(ms), n + 1));
        if n == 0 {
            PING_FALLBACK
        } else {
            sum as f32 / n as f32
        }
    }

    fn scan_ping(&mut self, now: f32, players: &[Player]) {
        if now < self.next_ping_scan {
            return;
        }
        self.next_ping_scan = now + PING_SCAN_INTERVAL;
        self.avg_ping = Self::ping_average(
            players
                .iter()
                .filter(|p| !p.fake && !p.proxy)
                .filter_map(|p| engine::ping_ms(p.slot)),
        );
    }

    /// Total bots still allowed: `max_clients` minus the reserve minus every
    /// client we do not own (humans, foreign fake/proxy). Our own bots are
    /// not subtracted: they were admitted through this budget already, and
    /// corpses awaiting respawn still occupy their slot for us. Humans are
    /// also subtracted here because the live slot budget must hold, e.g.
    /// 4 slots with reserve 1 and 1 human leaves room for exactly 2 bots.
    /// `max_clients` is passed in so this stays a pure, unit-testable rule.
    fn bot_capacity(&self, players: &[Player], max_clients: usize) -> usize {
        let foreign = players.iter().filter(|p| !self.owned(p.slot)).count();
        max_clients
            .saturating_sub(self.config.reserve_slots)
            .saturating_sub(foreign)
    }

    fn owned(&self, slot: i32) -> bool {
        self.bots.iter().any(|b| b.slot == slot)
    }

    /// Pure population rule: bots exist while at least one real client
    /// (watchers included) is online, never exceeding the effective target.
    fn population_decision(&self, players: &[Player]) -> Pop {
        Pop::decide(
            Self::real(&players),
            Self::humans(&players),
            self.bots.len(),
            self.config.bot_count,
            self.bot_capacity(players, engine::max_clients().max(0) as usize),
        )
    }

    fn chat_enabled(&self) -> bool {
        self.config.chat_enabled && self.chat.is_some()
    }

    fn speakers(&self) -> Vec<Speaker> {
        // Only slots still held by the same client (userid match): a stale
        // entry must never let chat speak through a foreign client.
        let players = engine::players();
        self.bots
            .iter()
            .filter(|b| {
                players
                    .iter()
                    .any(|p| p.slot == b.slot && p.userid == b.userid)
            })
            .map(|b| Speaker {
                slot: b.slot,
                profile: b.profile,
            })
            .collect()
    }

    fn log(&self, text: &str) {
        engine::print(&format!("{LOG_PREFIX}{text}"));
    }

    /// Random profile index not held by any bot entry (dead bots still hold
    /// theirs until they respawn in place); reuse randomly only when all are
    /// taken.
    fn pick_profile(&mut self) -> usize {
        let n = self.config.profiles.len();
        if n == 0 {
            return 0;
        }
        let free: Vec<usize> = (0..n)
            .filter(|i| !self.bots.iter().any(|b| b.profile == *i))
            .collect();
        let pool: Vec<usize> = if free.is_empty() {
            (0..n).collect()
        } else {
            free
        };
        pool[(self.rand() as usize) % pool.len()]
    }

    /// Spawn one bot now if a slot is available. Returns whether it joined.
    fn add_bot(&mut self, now: f32) -> bool {
        if (engine::players().len() as i32) >= engine::max_clients() {
            return false;
        }
        let profile_idx = self.pick_profile();
        // Clone because engine::spawn reenters the game DLL.
        let profile = self.config.profiles[profile_idx].clone();
        let Some((slot, userid)) = engine::spawn(&profile) else {
            return false;
        };
        self.bots.push(Bot {
            slot,
            userid,
            profile: profile_idx,
            brain: Brain::default(),
            respawn_at: None,
            last_action: (0.0, 0.0, 0),
            eye: Vec3::ZERO,
            jumps: 0,
            last_health: 100.0,
            kills: 0,
            deaths: 0,
            exp_ok: false,
            exp_dirty: false,
            exp_saved_len: 0,
            tac_ok: false,
            tac_dirty: false,
        });
        self.load_bot_experience(slot);
        self.load_bot_tactics(slot);
        let name = engine::name(slot);
        self.log(&format!("bot added: {name} (slot {slot})"));
        if self.chat_enabled() {
            let sp = Speaker {
                slot,
                profile: profile_idx,
            };
            self.chat.as_mut().expect("checked by chat_enabled").event(
                now,
                sp,
                Event::Join,
                "",
                "",
            );
        }
        true
    }

    /// Kick an owned bot immediately and drop all of its state. Used only
    /// for population changes and shutdown, never for respawn.
    fn kick_bot(&mut self, slot: i32) {
        let Some(pos) = self.bots.iter().position(|b| b.slot == slot) else {
            return;
        };
        self.steps.remove(&slot);
        // Removal persists what the bot learned before its state is dropped.
        self.save_bot_experience(slot, true);
        let mut bot = self.bots.remove(pos);
        engine::kick(bot.userid);
        bot.brain.forget(slot);
        self.graph.forget(slot);
        self.forget_in_all_brains(slot);
        if let Some(chat) = self.chat.as_mut() {
            chat.disconnect(slot);
        }
    }

    /// Every surviving brain and the nav graph stops tracking this slot.
    fn forget_in_all_brains(&mut self, slot: i32) {
        for b in &mut self.bots {
            b.brain.forget(slot);
        }
        self.graph.forget(slot);
    }

    fn clear_bots(&mut self) {
        let slots: Vec<i32> = self.bots.iter().map(|b| b.slot).collect();
        for slot in slots {
            self.kick_bot(slot);
        }
    }

    /// Grow toward the effective target at one bot per second while a real
    /// client is online; kick owned bots (never foreign clients) when no
    /// real client is left, and trim exactly the excess when the effective
    /// target shrank (a second playing human, or a foreign fake squeezing
    /// into the reserve). A shrink never kicks the whole roster to readd.
    fn manage_population(&mut self, now: f32, players: &[Player]) {
        if Self::real(players) < REAL_MIN {
            if !self.bots.is_empty() {
                self.log("population changed: kicking bots");
                self.clear_bots();
            }
            return;
        }
        let max_clients = engine::max_clients().max(0) as usize;
        let allowed = Pop::target_for(
            Self::humans(players),
            self.config.bot_count,
            self.bot_capacity(players, max_clients),
        );
        if self.bots.len() < allowed {
            if now >= self.next_join {
                // Whether the spawn succeeds or the server is full,
                // retry at most once per second.
                self.add_bot(now);
                self.next_join = now + JOIN_INTERVAL;
            }
        } else if self.bots.len() > allowed {
            let excess = Pop::trim_slots(&self.bots, allowed);
            if !excess.is_empty() {
                self.log(&format!("target shrank: trimming {} bot(s)", excess.len()));
                for slot in excess {
                    self.kick_bot(slot);
                }
            }
        }
    }

    /// Nav graph persists per map, under a sanitized file name.
    fn nav_file(&self, map: &str) -> PathBuf {
        nav_path(&self.config_dir, map)
    }

    /// Per-profile, per-map experience file next to the nav graphs.
    fn exp_file(&self, profile: &str, map: &str) -> PathBuf {
        exp_path(&self.config_dir, profile, map, "exp")
    }

    /// Read one bot's experience from disk into its brain. A missing file is
    /// a fresh start; an unreadable one keeps the default and marks the bot
    /// read-only, so a later save can never overwrite the good file we
    /// failed to parse.
    fn load_bot_experience(&mut self, slot: i32) {
        let Some(i) = self.bots.iter().position(|b| b.slot == slot) else {
            return;
        };
        let profile = self.config.profiles[self.bots[i].profile].name.clone();
        let path = self.exp_file(&profile, &self.map);
        match Experience::load(&path) {
            Ok(exp) => {
                let len = exp.len();
                let b = &mut self.bots[i];
                *b.brain.experience_mut() = exp;
                b.exp_ok = true;
                b.exp_dirty = false;
                b.exp_saved_len = len;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let b = &mut self.bots[i];
                b.exp_ok = true;
                b.exp_dirty = false;
                b.exp_saved_len = 0;
            }
            Err(e) => {
                self.bots[i].exp_ok = false;
                self.log(&format!(
                    "experience load failed ({}): {e}; keeping defaults",
                    path.display()
                ));
            }
        }
    }

    /// Per-profile/per-map tactics file: a `.tac` sibling of the `.exp` file.
    fn tac_file(&self, profile: &str, map: &str) -> PathBuf {
        exp_path(&self.config_dir, profile, map, "tac")
    }

    /// Read one bot's tactics from disk into its brain. Same protection as
    /// experience: a missing file is a fresh start; an unreadable one keeps
    /// the default and marks the bot read-only.
    fn load_bot_tactics(&mut self, slot: i32) {
        let Some(i) = self.bots.iter().position(|b| b.slot == slot) else {
            return;
        };
        let profile = self.config.profiles[self.bots[i].profile].name.clone();
        let path = self.tac_file(&profile, &self.map);
        match Tactics::load(&path) {
            Ok(t) => {
                let b = &mut self.bots[i];
                b.brain.tactics = t;
                b.tac_ok = true;
                b.tac_dirty = false;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let b = &mut self.bots[i];
                b.tac_ok = true;
                b.tac_dirty = false;
            }
            Err(e) => {
                self.bots[i].tac_ok = false;
                self.log(&format!(
                    "tactics load failed ({}): {e}; keeping defaults",
                    path.display()
                ));
            }
        }
    }

    /// Persist one bot's tactics next to its experience, on the same force/
    /// checkpoint rhythm. Bots whose file failed to load are never written;
    /// `Tactics::save` handles atomicity.
    fn save_bot_tactics(&mut self, slot: i32, force: bool) {
        let Some(i) = self.bots.iter().position(|b| b.slot == slot) else {
            return;
        };
        if !self.bots[i].tac_ok || (!force && !self.bots[i].tac_dirty) {
            return;
        }
        let b = &self.bots[i];
        let path = self.tac_file(&self.config.profiles[b.profile].name, &self.map);
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        match b.brain.tactics.save(&path) {
            Ok(()) => self.bots[i].tac_dirty = false,
            Err(e) => self.log(&format!("tactics save failed ({}): {e}", path.display())),
        }
    }

    /// Persist one bot's experience when it changed (or always, when the bot
    /// is about to be removed). Bots whose file failed to load are never
    /// written.
    fn save_bot_experience(&mut self, slot: i32, force: bool) {
        self.save_bot_tactics(slot, force);
        let Some(i) = self.bots.iter().position(|b| b.slot == slot) else {
            return;
        };
        if !self.bots[i].exp_ok {
            return;
        }
        let b = &self.bots[i];
        let len = b.brain.experience().len();
        // Checkpoint never writes an empty experience: there is no previous
        // data to update, and an empty file would just overwrite nothing
        // with nothing every 30 s. Tactics checkpointing is independent of
        // the experience length: tactics learn without experience entries.
        if !force && (len == 0 || (len == b.exp_saved_len && !b.exp_dirty)) {
            return;
        }
        let path = self.exp_file(&self.config.profiles[b.profile].name, &self.map);
        // Clean install: the exp directory may not exist yet.
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        match b.brain.experience().save(&path) {
            Ok(()) => {
                let b = &mut self.bots[i];
                b.exp_dirty = false;
                b.exp_saved_len = b.brain.experience().len();
            }
            Err(e) => self.log(&format!("experience save failed ({}): {e}", path.display())),
        }
    }

    /// Checkpoint every bot whose experience changed since the last one.
    fn checkpoint_experience(&mut self, now: f32) {
        if now < self.next_exp_save {
            return;
        }
        self.next_exp_save = now + EXP_SAVE_INTERVAL;
        let slots: Vec<i32> = self.bots.iter().map(|b| b.slot).collect();
        for slot in slots {
            self.save_bot_experience(slot, false);
        }
    }

    fn save_nav_to(&self, path: &Path) -> std::io::Result<()> {
        // First save on a fresh install: the nav directory may not exist yet.
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        self.graph.save(path)
    }

    fn save_graph(&mut self) {
        if self.graph.len() == 0 {
            return;
        }
        let path = self.nav_file(&self.map);
        if let Err(e) = self.save_nav_to(&path) {
            self.log(&format!("nav save failed: {e}"));
        }
    }

    fn player_pos(&self, slot: i32) -> Option<Vec3> {
        engine::players()
            .iter()
            .find(|p| p.slot == slot)
            .map(|p| p.pos)
    }

    fn bot_mut(&mut self, slot: i32) -> Option<&mut Bot> {
        self.bots.iter_mut().find(|b| b.slot == slot)
    }

    fn on_disconnect(&mut self, slot: i32) {
        self.steps.remove(&slot);
        if let Some(pos) = self.bots.iter().position(|b| b.slot == slot) {
            self.save_bot_experience(slot, true);
            let mut bot = self.bots.remove(pos);
            bot.brain.forget(slot);
            self.forget_in_all_brains(slot);
            if let Some(chat) = self.chat.as_mut() {
                chat.disconnect(slot);
            }
            let _ = bot;
        } else {
            // A human or foreign client left; stop tracking its slot.
            self.forget_in_all_brains(slot);
            if let Some(chat) = self.chat.as_mut() {
                chat.disconnect(slot);
            }
        }
    }

    fn on_hear(&mut self, slot: i32, text: &str, now: f32) {
        // Our own bots' say echoes back through here; never refeed it.
        if self.owned(slot) {
            return;
        }
        // Build the online list before taking the chat borrow.
        let online = self.speakers();
        let Some(chat) = self.chat.as_mut() else {
            return;
        };
        let name = engine::name(slot);
        chat.hear(now, &name, text, &online);
    }

    fn on_death(&mut self, killer: i32, victim: i32, weapon: &str, now: f32) {
        let suicide = killer == victim;
        // Every brain's tactics hears the death BEFORE the victim's per-life
        // reset runs (bot-on-bot duels, watcher-only sessions included).
        for b in &mut self.bots {
            b.brain.tactics.death(victim, killer, now);
            b.tac_dirty = true;
        }
        let victim_is_bot = self.bot_mut(victim).is_some();
        let killer_is_bot = self.owned(killer);
        // Feed positions before any mutable borrow: the kill credits the
        // SHOOTER's own vantage point (a suicide never counts), and the
        // bot's own death is a hurt like any damage taken.
        let kill_pos = if killer_is_bot && !suicide {
            self.player_pos(killer)
        } else {
            None
        };
        let victim_pos = if victim_is_bot {
            self.player_pos(victim)
        } else {
            None
        };
        if let Some(vb) = self.bot_mut(victim) {
            vb.respawn_at = Some(now + RESPAWN_DELAY);
            vb.deaths += 1;
            if let Some(pos) = victim_pos {
                vb.brain.experience_mut().hurt(pos, vb.last_health);
                vb.exp_dirty = true;
            }
            // Per-life decisions reset here; experience survives the death.
            vb.brain.reset_life();
        }
        if let Some(kb) = self.bot_mut(killer) {
            kb.brain.confirm_hit(now);
            if killer_is_bot && !suicide {
                kb.kills += 1;
                if let Some(pos) = kill_pos {
                    kb.brain.experience_mut().kill(pos);
                    kb.exp_dirty = true;
                }
            }
        }
        // The victim stops being a valid target everywhere, and the spot
        // where somebody died stays dangerous in the nav graph.
        self.forget_in_all_brains(victim);
        if let Some(pos) = self.player_pos(victim) {
            self.graph.danger(pos, 60.0, now);
        }
        let killer_name = engine::name(killer);
        let victim_name = engine::name(victim);
        // Killer bot always brags (never on suicide); victim bot mourns.
        if killer_is_bot && !suicide {
            let profile = self
                .bots
                .iter()
                .find(|b| b.slot == killer)
                .map(|b| b.profile);
            if let Some(profile) = profile {
                let sp = Speaker {
                    slot: killer,
                    profile,
                };
                self.say_chat_event(now, sp, Event::Kill, &victim_name, weapon);
            }
        }
        if victim_is_bot {
            let profile = self
                .bots
                .iter()
                .find(|b| b.slot == victim)
                .map(|b| b.profile);
            if let Some(profile) = profile {
                let sp = Speaker {
                    slot: victim,
                    profile,
                };
                self.say_chat_event(now, sp, Event::Death, &killer_name, weapon);
            }
        }
    }

    fn say_chat_event(&mut self, now: f32, bot: Speaker, event: Event, other: &str, weapon: &str) {
        if !self.chat_enabled() {
            return;
        }
        self.chat
            .as_mut()
            .expect("checked by chat_enabled")
            .event(now, bot, event, other, weapon);
    }

    fn on_pickup(&mut self, slot: i32, weapon: &str, now: f32) {
        let Some(bot) = self.bots.iter().find(|b| b.slot == slot) else {
            return;
        };
        let sp = Speaker {
            slot,
            profile: bot.profile,
        };
        self.say_chat_event(now, sp, Event::Weapon, "", weapon);
    }

    /// Non-player emitted sound from the plugin: fed to every brain's
    /// tactics learning (opponent keys are already hashed by the caller).
    fn on_cue(&mut self, key: u64, pos: Vec3, volume: f32, now: f32) {
        for b in &mut self.bots {
            b.brain.tactics.cue(key, pos, volume, now);
            b.tac_dirty = true;
        }
    }

    /// Fan one noise out to every alive own bot except its source. Each
    /// listener filters through its own cached eye and world geometry, so
    /// no player snapshot or allocation happens per sound.
    fn deliver(&mut self, n: Noise, now: f32) {
        for i in 0..self.bots.len() {
            if self.bots[i].slot == n.slot || !self.bots[i].alive() {
                continue;
            }
            let (eye, slot) = (self.bots[i].eye, self.bots[i].slot);
            if n.audible(eye, &engine::World(slot)) {
                self.bots[i].brain.noise(n, now);
            }
        }
    }

    /// Hook-routed player sound: drop replays of one sound arriving through
    /// both the EmitSound and the event hook, then deliver.
    fn on_noise(&mut self, n: Noise, now: f32) {
        let dup = hook_duplicate(self.last_hook, n.slot, n.pos, now);
        self.last_hook = Some((n.slot, now, n.pos));
        if !dup {
            self.deliver(n, now);
        }
    }

    /// Damage feedback is routed to the victim only: the packet carries no
    /// attacker identity (source slot 0), and origins within DAMAGE_NEAR of
    /// the victim's eye are the bolt or blast at the victim itself — no
    /// bearing to learn. Never delivered to anyone else.
    fn on_damage(&mut self, slot: i32, pos: Vec3, now: f32) {
        let Some(i) = self.bots.iter().position(|b| b.slot == slot) else {
            return;
        };
        if !self.bots[i].alive() || !damage_audible(self.bots[i].eye, pos) {
            return;
        }
        self.bots[i].brain.noise(
            Noise {
                slot: 0,
                pos,
                kind: Kind::Damage,
                volume: 1.0,
            },
            now,
        );
    }

    /// Synthesize footfall sounds for every live client from the frame
    /// snapshot (GoldSrc PM footsteps often never reach the plugin). All
    /// filtering stays in `step_update`; delivery uses cached eyes.
    fn synthesize_steps(&mut self, now: f32, players: &[Player]) {
        // Trackers are bounded by max_clients and dropped on death, kick and
        // disconnect; a stale entry for a departed slot is inert (never fed
        // again), so no per-frame cross-product pruning is needed.
        for p in players {
            if !p.alive || p.spectator || p.proxy {
                self.steps.remove(&p.slot);
                continue;
            }
            let (kind, trk) = step_update(self.steps.get(&p.slot).copied(), p, now);
            self.steps.insert(p.slot, trk);
            if let Some(kind) = kind {
                let volume = if kind == Kind::Jump { 1.0 } else { 0.8 };
                self.deliver(
                    Noise {
                        slot: p.slot,
                        pos: p.pos,
                        kind,
                        volume,
                    },
                    now,
                );
            }
        }
    }

    fn run_command(&mut self, name: &str, now: f32) {
        match name {
            "pb_status" => {
                let players = engine::players();
                self.log(&format!(
                    "status: map {} real {} playing {} clients {}/{} bots {} effective target {} reserve {} chat {}",
                    self.map,
                    Self::real(&players),
                    Self::humans(&players),
                    players.len(),
                    engine::max_clients(),
                    self.bots.len(),
                    Pop::target_for(
                        Self::humans(&players),
                        self.config.bot_count,
                        self.bot_capacity(&players, engine::max_clients().max(0) as usize)
                    ),
                    self.config.reserve_slots,
                    if self.chat_enabled() { "on" } else { "off" },
                ));
            }
            "pb_list" => {
                if self.bots.is_empty() {
                    self.log("no bots");
                }
                for b in &self.bots {
                    let state = if b.alive() { "alive" } else { "dead" };
                    let name = engine::name(b.slot);
                    self.log(&format!(
                        "slot {} {} profile {} {state} k:{} d:{}",
                        b.slot, name, self.config.profiles[b.profile].name, b.kills, b.deaths
                    ));
                }
            }
            "pb_add" => {
                let players = engine::players();
                match self.population_decision(&players) {
                    Pop::Add => {
                        let ok = self.add_bot(now);
                        self.log(if ok {
                            "bot added"
                        } else {
                            "add failed (server full?)"
                        });
                    }
                    Pop::Hold => self.log("bot count already at target"),
                    Pop::Kick => {
                        self.log("add refused: bots need a real client online");
                    }
                }
            }
            "pb_kick" => {
                let Some(bot) = self.bots.iter().max_by_key(|b| b.slot) else {
                    self.log("no bots to kick");
                    return;
                };
                let slot = bot.slot;
                self.kick_bot(slot);
                self.log("bot kicked");
            }
            "pb_reload" => {
                // Transactional: load the config and a chat matching its new
                // profile table first; swap only if both succeed, so profile
                // indices never go stale and chat never mixes with the old
                // roster.
                match Config::load(&self.config_dir) {
                    Ok(config) => {
                        match Chat::load(&self.config_dir.join("personalities"), &config.profiles) {
                            Ok(chat) => {
                                // Profile indices point into the old table:
                                // drop bots (and save their experience under
                                // the old profile names) BEFORE the new table
                                // lands, or saves would use stale indices.
                                self.clear_bots();
                                self.config = config;
                                self.chat = Some(chat);
                                self.rng = if self.config.seed == 0 {
                                    42
                                } else {
                                    self.config.seed
                                };
                                self.log("config reloaded, bots rejoining");
                            }
                            Err(e) => self.log(&format!("config reload failed, keeping old: {e}")),
                        }
                    }
                    Err(e) => self.log(&format!("config reload failed, keeping old: {e}")),
                }
            }
            "pb_reloadchat" => {
                match Chat::load(
                    &self.config_dir.join("personalities"),
                    &self.config.profiles,
                ) {
                    Ok(chat) => {
                        self.chat = Some(chat);
                        self.log("chat reloaded");
                    }
                    Err(e) => self.log(&format!("chat reload failed, keeping old: {e}")),
                }
            }
            "pb_debug" => {
                self.debug = !self.debug;
                self.log(&format!("debug {}", if self.debug { "on" } else { "off" }));
            }
            "pb_nav_save" => {
                let path = self.nav_file(&self.map);
                match self.save_nav_to(&path) {
                    Ok(()) => self.log(&format!("nav graph saved to {}", path.display())),
                    Err(e) => self.log(&format!("nav save failed: {e}")),
                }
                // Manual flush also persists every bot's experience,
                // regardless of whether the nav save succeeded.
                let slots: Vec<i32> = self.bots.iter().map(|b| b.slot).collect();
                for slot in slots {
                    self.save_bot_experience(slot, true);
                }
            }
            "pb_nav_stats" => {
                self.log(&format!(
                    "nav graph: {} nodes, {} edges",
                    self.graph.len(),
                    self.graph.edge_count()
                ));
                let (entries, loaded) = self.bots.iter().fold((0usize, 0usize), |(e, l), b| {
                    (e + b.brain.experience().len(), l + b.exp_ok as usize)
                });
                self.log(&format!(
                    "experience: {entries} entries, {loaded}/{} bots loaded",
                    self.bots.len()
                ));
            }
            "pb_stats" => {
                let (k, d) = self
                    .bots
                    .iter()
                    .fold((0, 0), |(k, d), b| (k + b.kills, d + b.deaths));
                self.log(&format!(
                    "stats: bots {} kills {k} deaths {d}",
                    self.bots.len()
                ));
                for b in &self.bots {
                    self.log(&format!("  slot {} k:{} d:{}", b.slot, b.kills, b.deaths));
                }
            }
            _ => {}
        }
    }

    fn dump_debug(&mut self, now: f32, dt: f32) {
        if !self.debug || now < self.next_debug {
            return;
        }
        self.next_debug = now + DEBUG_INTERVAL;
        self.log(&format!(
            "debug: map {} bots {} graph {} dt {dt:.3} rng {:016x}",
            self.map,
            self.bots.len(),
            self.graph.len(),
            self.rng
        ));
        let players = engine::players();
        for b in &self.bots {
            let respawn = b
                .respawn_at
                .map_or("alive".into(), |t| format!("respawn {t:.2}"));
            // Drive parameters plus live physics: shows why a bot is stuck
            // (buttons pressed, no speed, wrong ground/water/ladder state).
            let (vel, flags, max_speed, pos): (f32, std::borrow::Cow<'_, str>, f32, [f32; 3]) =
                players.iter().find(|p| p.slot == b.slot).map_or(
                    (0.0, "----".into(), 0.0, [0.0; 3]),
                    |p| {
                        (
                            p.velocity.length(),
                            format!(
                                "{}{}{}{}",
                                if p.grounded { 'g' } else { '-' },
                                if p.ducked { 'd' } else { '-' },
                                if p.ladder { 'l' } else { '-' },
                                if p.water > 0 { 'w' } else { '-' }
                            )
                            .into(),
                            p.max_speed,
                            [p.pos.x, p.pos.y, p.pos.z],
                        )
                    },
                );
            self.log(&format!(
                "  slot {} {} profile {} k:{} d:{} fwd {:.2} side {:.2} btn {:#06x} vel {vel:.0} flags {flags} max_speed {max_speed:.0} jumps {} pos ({:.0},{:.0},{:.0}) exp {} intent {:?} ping {:.0}ms",
                b.slot,
                respawn,
                self.config.profiles[b.profile].name,
                b.kills,
                b.deaths,
                b.last_action.0,
                b.last_action.1,
                b.last_action.2,
                b.jumps,
                pos[0],
                pos[1],
                pos[2],
                b.brain.experience().len(),
                b.brain.intent(),
                b.brain.latency_ms,
            ));
        }
    }

    fn handle_event(&mut self, ev: Ev) {
        let now = engine::time();
        match ev {
            Ev::Cue { key, pos, volume } => self.on_cue(key, pos, volume, now),
            Ev::Command { name } => self.run_command(&name, now),
            Ev::Death {
                killer,
                victim,
                weapon,
            } => self.on_death(killer, victim, &weapon, now),
            Ev::Pickup { slot, weapon } => self.on_pickup(slot, &weapon, now),
            Ev::Noise { n } => self.on_noise(n, now),
            Ev::Damage { slot, pos } => self.on_damage(slot, pos, now),
            Ev::Hear { slot, text } => self.on_hear(slot, &text, now),
            Ev::Disconnect { slot } => self.on_disconnect(slot),
        }
    }
}

// --- thread-local state and reentrancy ---

thread_local! {
    static STATE: RefCell<Option<Server>> = const { RefCell::new(None) };
    static PENDING: RefCell<Vec<Ev>> = const { RefCell::new(Vec::new()) };
}

fn config_dir() -> PathBuf {
    PathBuf::from("valve/addons/paravibe/config")
}

/// Per-map nav file: `<map>.graph` under `nav/`, with every character that
/// could escape the directory (separators, dots) folded to `_`.
fn nav_path(config_dir: &Path, map: &str) -> PathBuf {
    let name = sanitize_component(map, "map");
    config_dir
        .parent()
        .map(|p| p.join("nav").join(format!("{name}.graph")))
        .unwrap_or_else(|| PathBuf::from(format!("valve/addons/paravibe/nav/{name}.graph")))
}

/// Per-profile/per-map experience/tactics file next to the nav graphs,
/// extension chosen by the caller ("exp" / "tac"). Keyed by the profile
/// name (stable when the roster order changes) plus a hash of the raw
/// names, so distinct inputs never collide even after sanitizing and `../`
/// style keys cannot escape the directory.
fn exp_path(config_dir: &Path, profile: &str, map: &str, ext: &str) -> PathBuf {
    let key = format!(
        "{}_{}-{:016x}",
        sanitize_component(profile, "profile"),
        sanitize_component(map, "map"),
        fnv1a64(profile.as_bytes(), map.as_bytes())
    );
    config_dir
        .parent()
        .map(|p| p.join("exp").join(format!("{key}.{ext}")))
        .unwrap_or_else(|| PathBuf::from(format!("valve/addons/paravibe/exp/{key}.{ext}")))
}

/// Deterministic unit-interval fraction from a config seed and bot slot
/// (never from the personality): distinct salts give independent streams.
fn frac_of(seed: u64, slot: i32, salt: u64) -> f32 {
    let mut h = seed
        ^ (slot as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ salt.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 33;
    ((h & 0xFFFF) as f32) / 65535.0
}

/// Target emulated latency for one bot: the average real ping scaled by a
/// deterministic ±15% offset (per slot and config seed) plus a periodic
/// 3–7 ms jitter.
fn latency_target(avg: f32, seed: u64, slot: i32, now: f32) -> f32 {
    let base = (avg.max(0.0)) * (1.0 + 0.3 * (frac_of(seed, slot, 0x1) - 0.5));
    let amp = 3.0 + 4.0 * frac_of(seed, slot, 0x2);
    let w = 0.8 + 0.8 * frac_of(seed, slot, 0x3);
    (base + amp * (now * w + std::f32::consts::TAU * frac_of(seed, slot, 0x4)).sin()).max(0.0)
}

/// Frame-rate independent smoothing toward the target.
fn smooth_latency(cur: f32, target: f32, dt: f32) -> f32 {
    cur + (target - cur) * (dt * PING_SMOOTH).clamp(0.0, 1.0)
}

/// FNV-1a over both components separated by a zero byte.
fn fnv1a64(a: &[u8], b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in a.iter().chain(std::iter::once(&0u8)).chain(b.iter()) {
        h ^= u64::from(*byte);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Every character that could escape a directory (separators, dots) folds
/// to `_`. Folded names stay verbatim (no trimming): the underscore run
/// itself is the marker of a folded traversal attempt. A name made entirely
/// of foldable characters falls back to `fallback`.
fn sanitize_component(s: &str, fallback: &str) -> String {
    let safe: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if safe.chars().all(|c| c == '_') {
        fallback.to_string()
    } else {
        safe
    }
}

fn queue(ev: Ev) {
    PENDING.with(|q| q.borrow_mut().push(ev));
}

fn drain_pending() -> Vec<Ev> {
    PENDING.with(|q| std::mem::take(&mut *q.borrow_mut()))
}

/// Handle `ev` with the state if free; otherwise queue it for the next frame
/// instead of losing it. Used by every callback that can reenter: the engine
/// calls back into the plugin while we hold the borrow (during drive/say/
/// kick), so `try_borrow_mut` must never fail loudly and the event must be
/// built exactly once — owned strings move into the queue, never cloned.
fn with_state_or_queue(ev: impl FnOnce() -> Ev) {
    let queued = STATE.with(|cell| {
        let Ok(mut state) = cell.try_borrow_mut() else {
            return Some(ev());
        };
        match state.as_mut() {
            Some(st) => {
                st.handle_event(ev());
                None
            }
            None => Some(ev()),
        }
    });
    if let Some(ev) = queued {
        queue(ev);
    }
}

// --- plugin entry points ---

pub fn init() {
    let dir = config_dir();
    let config = match Config::load(&dir) {
        Ok(c) => c,
        Err(e) => {
            engine::print(&format!("{LOG_PREFIX}config load failed: {e}"));
            return;
        }
    };
    let chat = match Chat::load(&dir.join("personalities"), &config.profiles) {
        Ok(c) => Some(c),
        Err(e) => {
            engine::print(&format!("{LOG_PREFIX}chat load failed: {e}"));
            None
        }
    };
    let map = engine::map_name();
    let graph = Graph::load(&nav_path(&dir, &map)).unwrap_or_default();
    let mut rng = config.seed;
    if rng == 0 {
        rng = 42;
    }
    STATE.with(|cell| {
        *cell.borrow_mut() = Some(Server {
            config,
            config_dir: dir,
            chat,
            graph,
            bots: Vec::new(),
            rng,
            map: map.clone(),
            items_cache: None,
            next_join: 0.0,
            next_debug: 0.0,
            next_exp_save: 0.0,
            avg_ping: PING_FALLBACK,
            next_ping_scan: 0.0,
            debug: false,
            last_now: None,
            steps: HashMap::new(),
            last_hook: None,
        });
    });
    engine::print(&format!("{LOG_PREFIX}initialized on {map}"));
}

pub fn frame() {
    STATE.with(|cell| {
        // Reentered while we are driving bots: borrow fails, nothing to do.
        let Ok(mut state) = cell.try_borrow_mut() else {
            return;
        };
        let Some(st) = state.as_mut() else {
            return;
        };
        run_frame(st);
    });
}

fn run_frame(st: &mut Server) {
    // 1. Events queued by reentrant callbacks during earlier frames.
    for ev in drain_pending() {
        st.handle_event(ev);
    }

    let now = engine::time();
    // One players() snapshot per frame serves population, observation and
    // the drive loop; items() is only fetched when a bot can use it.
    let players = engine::players();
    st.scan_ping(now, &players);
    let any_alive = st.bots.iter().any(Bot::alive);

    // 2. Population control. Map changes arrive as plugin init/shutdown
    // (one server() lifetime per map), never polled here.
    st.manage_population(now, &players);

    // 3. Frame timing; spikes (loading hitches) skip brain work entirely.
    let dt = st.last_now.map_or(0.0, |t| now - t);
    st.last_now = Some(now);
    // Footfalls come straight from this frame's snapshot (no extra
    // engine::players call); skipped entirely on timing spikes like brains.
    if dt > 0.0 && dt <= MAX_DT && !st.bots.is_empty() {
        st.synthesize_steps(now, &players);
    }

    // 4. Observe every live client (bots learn from human traffic too).
    for p in &players {
        // Watchers are nonsolid ghosts: their traffic is never recorded.
        if p.alive && !p.spectator && !p.proxy {
            let geo = engine::World(p.slot);
            st.graph
                .observe(p.slot, p.pos, p.grounded, p.ladder, now, &geo);
        }
    }

    if dt <= 0.0 || dt > MAX_DT || st.bots.is_empty() {
        return;
    }

    // 5. Drive every owned bot; non-owned slots are never touched. Dead
    // bots are still driven (respawn taps), so items are only scanned when
    // some brain can actually use them, at most 4x per second.
    if any_alive {
        let stale = st
            .items_cache
            .as_ref()
            .is_none_or(|(_, at)| now - *at >= 0.25);
        if stale {
            st.items_cache = Some((engine::items(), now));
        }
    }
    let items: &[Item] = st.items_cache.as_ref().map_or(&[], |(v, _)| v.as_slice());
    let msec = ((dt * 1000.0).round() as i32).clamp(1, 100) as u8;
    for i in 0..st.bots.len() {
        // userid match: a stale slot reused by a foreign client must never
        // give us control over someone else's bot.
        let Some(me) = players
            .iter()
            .find(|p| p.slot == st.bots[i].slot && p.userid == st.bots[i].userid)
        else {
            continue;
        };
        // Fresh listener eye for noise delivery this frame.
        st.bots[i].eye = me.eye;
        if me.alive {
            let slot = st.bots[i].slot;
            // HLDM respawned the client on its own: clear the pending tap.
            if st.bots[i].respawn_at.take().is_some() {
                st.bots[i].last_health = me.health;
            }
            // Damage taken since the last tick marks the spot as dangerous.
            if me.health < st.bots[i].last_health {
                let damage = st.bots[i].last_health - me.health;
                st.graph.danger(me.pos, damage, now);
                st.bots[i].brain.experience_mut().hurt(me.pos, damage);
                st.bots[i].exp_dirty = true;
            }
            st.bots[i].last_health = me.health;
            // Observations (sight/visit) update existing cells without
            // changing the experience length; mark dirty so the periodic
            // checkpoint persists them too.
            st.bots[i].exp_dirty = true;
            st.bots[i].tac_dirty = true;
            let geo = engine::World(slot);
            // Emulated latency: chase the deterministic per-slot target
            // (avg real ping ±15% + periodic 3–7 ms jitter) with dt smoothing.
            let target = latency_target(st.avg_ping, st.config.seed, slot, now);
            let cur = st.bots[i].brain.latency_ms;
            st.bots[i].brain.latency_ms = smooth_latency(cur, target, dt);
            let profile: &Profile = &st.config.profiles[st.bots[i].profile];
            let action =
                st.bots[i]
                    .brain
                    .tick(me, &players, items, profile, &mut st.graph, now, dt, &geo);
            if jump_rising(me.grounded, st.bots[i].last_action.2, action.buttons) {
                st.bots[i].jumps += 1;
            }
            st.bots[i].last_action = (action.forward, action.side, action.buttons);
            engine::drive(slot, &action, msec);
        } else if st.bots[i].respawn_at.is_some_and(|t| now >= t) {
            // Respawn in place: tap fire (alternating attack/release) until
            // HLDM respawns the client. Never kick or reconnect for this.
            let attack = ((now / RESPAWN_TAP) as i64 & 1) == 0;
            let action = Action {
                angles: Vec3::new(me.pitch, me.yaw, 0.0),
                buttons: if attack { IN_ATTACK } else { 0 },
                ..Action::default()
            };
            st.bots[i].last_action = (0.0, 0.0, action.buttons);
            engine::drive(st.bots[i].slot, &action, msec);
        }
    }

    st.dump_debug(now, dt);

    // Periodic dirty checkpoint for learned experience (not per tick).
    st.checkpoint_experience(now);

    // 7. Chat: deliver queued bot lines through their own say.
    if st.chat_enabled() && !st.bots.is_empty() {
        let online = st.speakers();
        let chat = st.chat.as_mut().expect("checked by chat_enabled");
        while let Some((speaker, text)) = chat.tick(now, &online) {
            if st.bots.iter().any(|b| b.slot == speaker.slot && b.alive()) {
                engine::say(speaker.slot, &text);
            }
        }
    }
}

pub fn shutdown() {
    STATE.with(|cell| {
        // Map-change callback; if we are still borrowed (drive in progress),
        // skip instead of panicking — the engine tears the map down anyway.
        let Ok(mut state) = cell.try_borrow_mut() else {
            return;
        };
        if let Some(st) = state.as_mut() {
            st.clear_bots();
            st.save_graph();
        }
        *state = None;
    });
}

pub fn disconnect(slot: i32) {
    with_state_or_queue(|| Ev::Disconnect { slot });
}

pub fn hear(slot: i32, text: &str) {
    let text = text.to_string();
    with_state_or_queue(move || Ev::Hear { slot, text });
}

pub fn death(killer: i32, victim: i32, weapon: &str) {
    let weapon = weapon.to_string();
    with_state_or_queue(move || Ev::Death {
        killer,
        victim,
        weapon,
    });
}

pub fn pickup(slot: i32, weapon: &str) {
    let weapon = weapon.to_string();
    with_state_or_queue(move || Ev::Pickup { slot, weapon });
}

/// Non-player emitted sound routed from the plugin (button presses, moving
/// doors, rotating buttons). `key` is the stable hashed source identity.
pub fn cue(key: u64, position: Vec3, volume: f32) {
    with_state_or_queue(move || Ev::Cue {
        key,
        pos: position,
        volume,
    });
}

/// Player-emitted sound routed from the plugin hooks (EmitSound / events),
/// already classified by the caller.
pub fn noise(n: Noise) {
    with_state_or_queue(move || Ev::Noise { n });
}

/// Damage feedback for one victim; routed to nobody else. `pos` is the
/// damage origin (bearing source), filtered against the victim's eye.
pub fn damage(slot: i32, pos: Vec3) {
    with_state_or_queue(move || Ev::Damage { slot, pos });
}

pub fn command(name: &str) {
    let name = name.to_string();
    with_state_or_queue(move || Ev::Command { name });
}

// --- population controller (pure, unit-tested) ---

impl Pop {
    /// Effective bot count: the configured target, except that two or more
    /// playing humans retain exactly one ParaVibe; the live capacity (the
    /// reserve kept for foreign clients) always bounds it from above.
    pub fn target_for(playing: usize, target: usize, capacity: usize) -> usize {
        (if playing >= 2 { 1 } else { target }).min(capacity)
    }

    /// Pure rule shared by the frame loop and manual commands: bots exist
    /// while at least one real client (watchers included) is online, never
    /// exceeding the effective target.
    pub fn decide(real: usize, playing: usize, bots: usize, target: usize, capacity: usize) -> Pop {
        if real < REAL_MIN {
            return Pop::Kick;
        }
        if bots < Pop::target_for(playing, target, capacity) {
            Pop::Add
        } else {
            Pop::Hold
        }
    }

    /// Owned slots to remove when the roster must shrink to `allowed`:
    /// exactly the excess, highest slots first, never the whole roster.
    pub fn trim_slots(bots: &[Bot], allowed: usize) -> Vec<i32> {
        let excess = bots.len().saturating_sub(allowed);
        let mut slots: Vec<i32> = bots.iter().map(|b| b.slot).collect();
        slots.sort_unstable();
        slots.reverse();
        slots.truncate(excess);
        slots
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Bot, HashMap, Kind, Pop, RESPAWN_DELAY, STATE, Server, jump_rising, latency_target,
        smooth_latency,
    };
    use crate::brain::Brain;
    use crate::config::Config;
    use crate::navigation::Graph;
    #[test]
    fn jump_edge_held_vs_released() {
        // Released -> pressed while grounded: one jump.
        assert!(jump_rising(true, 0, super::IN_JUMP));
        // Held across ticks: no repeat.
        assert!(!jump_rising(true, super::IN_JUMP, super::IN_JUMP));
        // Airborne press: not counted.
        assert!(!jump_rising(false, 0, super::IN_JUMP));
        // Releasing the button never counts.
        assert!(!jump_rising(true, super::IN_JUMP, 0));
    }
    use crate::world::Profile;
    use glam::Vec3;
    use std::path::PathBuf;

    fn profile(i: usize) -> Profile {
        Profile {
            name: format!("p{i}"),
            model: format!("m{i}"),
            aim: 5,
            aggression: 5,
            senses: 5,
            chat: 5,
        }
    }

    fn bot(slot: i32, profile_idx: usize, dead: bool) -> Bot {
        Bot {
            slot,
            userid: slot,
            profile: profile_idx,
            brain: Brain::default(),
            respawn_at: if dead { Some(RESPAWN_DELAY) } else { None },
            last_action: (0.0, 0.0, 0),
            eye: Vec3::ZERO,
            jumps: 0,
            last_health: 100.0,
            kills: 0,
            deaths: 0,
            exp_ok: true,
            exp_dirty: false,
            exp_saved_len: 0,
            tac_ok: true,
            tac_dirty: false,
        }
    }

    fn server(profiles: usize, bot_count: usize, reserve: usize) -> Server {
        Server {
            config: Config {
                profiles: (0..profiles).map(profile).collect(),
                bot_count,
                reserve_slots: reserve,
                seed: 7,
                chat_enabled: true,
            },
            config_dir: PathBuf::new(),
            chat: None,
            graph: Graph::default(),
            bots: Vec::new(),
            map: "crossfire".into(),
            avg_ping: 50.0,
            next_ping_scan: 0.0,
            rng: 7,
            items_cache: None,
            next_join: 0.0,
            next_debug: 0.0,
            next_exp_save: 0.0,
            debug: false,
            last_now: None,
            steps: HashMap::new(),
            last_hook: None,
        }
    }

    fn runner(slot: i32) -> crate::world::Player {
        crate::world::Player {
            slot,
            pos: Vec3::ZERO,
            velocity: Vec3::new(250.0, 0.0, 0.0),
            alive: true,
            grounded: true,
            ..crate::world::Player::default()
        }
    }

    fn trk(foot: Vec3, last: f32, grounded: bool) -> Option<super::StepTrk> {
        Some(super::StepTrk {
            foot,
            last,
            grounded,
        })
    }

    #[test]
    fn steps_first_snapshot_and_ineligible_clients_are_silent() {
        let p = runner(1);
        // First sighting only sets the baseline.
        assert_eq!(super::step_update(None, &p, 1.0).0, None);
        // Crouch walk, water, ladder and death never stride.
        for ducked_water_ladder_or_dead in [
            |q: &mut crate::world::Player| q.ducked = true,
            |q: &mut crate::world::Player| q.water = 1,
            |q: &mut crate::world::Player| q.ladder = true,
            |q: &mut crate::world::Player| q.alive = false,
            |q: &mut crate::world::Player| q.spectator = true,
        ] {
            let mut q = p;
            ducked_water_ladder_or_dead(&mut q);
            let t = trk(p.pos, 0.0, true);
            assert_eq!(
                super::step_update(t, &q, 10.0).0,
                None,
                "ineligible client must stay silent"
            );
        }
    }

    #[test]
    fn steps_running_accumulates_to_discrete_footfalls() {
        let mut p = runner(1);
        let t = trk(Vec3::ZERO, 0.0, true);
        // 40 units into the stride: still silent, foot stays put.
        p.pos = Vec3::new(40.0, 0.0, 0.0);
        let (kind, t) = super::step_update(t, &p, 0.3);
        assert_eq!(kind, None);
        assert_eq!(t.foot, Vec3::ZERO);
        // Stride completed past STEP_DIST: one Step at the footfall.
        p.pos = Vec3::new(70.0, 0.0, 0.0);
        let (kind, t) = super::step_update(Some(t), &p, 0.35);
        assert_eq!(kind, Some(Kind::Step));
        assert_eq!(t.foot, p.pos);
        assert_eq!(t.last, 0.35);
    }

    #[test]
    fn steps_cadence_gap_bounds_repeat_rate() {
        let mut p = runner(1);
        // Even a full stride within the minimum gap stays silent, and the
        // stride keeps accumulating so the footfall lands when the gap opens.
        let t = trk(Vec3::ZERO, 0.0, true);
        p.pos = Vec3::new(100.0, 0.0, 0.0);
        let (kind, t) = super::step_update(t, &p, 0.1);
        assert_eq!(kind, None);
        assert_eq!(t.foot, Vec3::ZERO);
        let (kind, _) = super::step_update(Some(t), &p, 0.3);
        assert_eq!(kind, Some(Kind::Step));
    }

    #[test]
    fn steps_walking_and_stationary_never_emit() {
        let mut p = runner(1);
        p.velocity = Vec3::new(100.0, 0.0, 0.0); // walk speed
        let t = trk(Vec3::ZERO, 0.0, true);
        p.pos = Vec3::new(70.0, 0.0, 0.0);
        let (kind, t) = super::step_update(t, &p, 1.0);
        assert_eq!(kind, None);
        // Quiet stretch resets the stride origin: no burst on take-off.
        assert_eq!(t.foot, p.pos);
        // Airborne (jump ascent) is not a footfall either.
        let mut air = runner(1);
        air.grounded = false;
        air.velocity = Vec3::new(250.0, 0.0, 200.0);
        air.pos = Vec3::new(140.0, 0.0, 20.0);
        assert_eq!(super::step_update(Some(t), &air, 1.1).0, None);
    }

    #[test]
    fn steps_landing_emits_jump_once() {
        let mut p = runner(1);
        p.pos = Vec3::new(10.0, 0.0, 0.0);
        let t = trk(Vec3::ZERO, 0.0, false);
        let (kind, t) = super::step_update(t, &p, 2.0);
        assert_eq!(kind, Some(Kind::Jump));
        // Grounded now; the very next frame is silent again.
        assert!(t.grounded);
        assert_eq!(super::step_update(Some(t), &p, 2.02).0, None);
    }

    #[test]
    fn steps_teleport_resets_without_emitting() {
        let mut p = runner(1);
        p.pos = Vec3::new(400.0, 0.0, 0.0); // teleport hop
        let (kind, t) = super::step_update(trk(Vec3::ZERO, 0.0, true), &p, 1.0);
        assert_eq!(kind, None);
        assert_eq!(t.foot, p.pos, "tracker re-baselined at the new spot");
    }

    #[test]
    fn hook_replays_are_dropped_once() {
        let prev = Some((1, 10.0, Vec3::new(0.0, 0.0, 0.0)));
        // Same source, nearby origin, inside the window: replay.
        assert!(super::hook_duplicate(
            prev,
            1,
            Vec3::new(8.0, 0.0, 0.0),
            10.05
        ));
        // Different source, stale window or distant origin: a fresh sound.
        assert!(!super::hook_duplicate(prev, 2, Vec3::ZERO, 10.05));
        assert!(!super::hook_duplicate(prev, 1, Vec3::ZERO, 10.2));
        assert!(!super::hook_duplicate(
            prev,
            1,
            Vec3::new(200.0, 0.0, 0.0),
            10.05
        ));
        assert!(!super::hook_duplicate(None, 1, Vec3::ZERO, 10.05));
    }

    #[test]
    fn damage_filter_uses_listener_eye_horizontally() {
        let eye = Vec3::new(0.0, 0.0, 32.0);
        // The bolt at the victim (same X/Y, any Z): ignored regardless of
        // the eye height above it.
        assert!(!super::damage_audible(eye, Vec3::new(3.0, 0.0, 0.0)));
        assert!(!super::damage_audible(eye, Vec3::new(0.0, -10.0, 100.0)));
        // A bearing 60 units out is learnable.
        assert!(super::damage_audible(eye, Vec3::new(60.0, 0.0, 0.0)));
    }

    // (real, playing, bots, target, capacity); the classic solo case has
    // real == playing == the human count.
    #[test]
    fn population_zero_real_kicks() {
        assert_eq!(Pop::decide(0, 0, 2, 3, 16), Pop::Kick);
    }

    #[test]
    fn two_playing_humans_retain_exactly_one_bot() {
        // The duel becomes a trio of one: add when none, hold at one.
        assert_eq!(Pop::decide(2, 2, 0, 3, 16), Pop::Add);
        assert_eq!(Pop::decide(2, 2, 1, 3, 16), Pop::Hold);
        // Many playing humans keep exactly one, capacity permitting.
        assert_eq!(Pop::target_for(2, 3, 16), 1);
        assert_eq!(Pop::target_for(5, 3, 16), 1);
        // No reserve capacity: the retained bot may not exist either.
        assert_eq!(Pop::decide(2, 2, 0, 3, 0), Pop::Hold);
        assert_eq!(Pop::target_for(2, 3, 0), 0);
    }

    #[test]
    fn watchers_and_solo_human_keep_configured_target() {
        // Watchers-only sessions run the full roster.
        assert_eq!(Pop::decide(3, 0, 1, 3, 16), Pop::Add);
        assert_eq!(Pop::decide(3, 0, 3, 3, 16), Pop::Hold);
        // Exactly one playing human: configured target, capacity-bounded.
        assert_eq!(Pop::decide(1, 1, 0, 3, 16), Pop::Add);
        assert_eq!(Pop::decide(1, 1, 3, 3, 16), Pop::Hold);
        assert_eq!(Pop::target_for(1, 3, 2), 2);
        // Spectators are never playing humans, however many watch.
        assert_eq!(Pop::target_for(0, 3, 16), 3);
    }

    #[test]
    fn trim_slots_removes_excess_highest_first() {
        let slots = |v: &[i32]| -> Vec<i32> { v.iter().map(|&s| s).collect() };
        let bots: Vec<Bot> = slots(&[2, 5, 7])
            .iter()
            .map(|&s| bot(s, 0, false))
            .collect();
        // 3 -> 1: exactly two excess bots, never the whole roster.
        assert_eq!(Pop::trim_slots(&bots, 1), vec![7, 5]);
        // At or under target: nothing to remove.
        assert!(Pop::trim_slots(&bots, 3).is_empty());
        assert!(Pop::trim_slots(&bots, 8).is_empty());
        // Shrinking to zero trims everything.
        assert_eq!(Pop::trim_slots(&bots, 0), vec![7, 5, 2]);
    }

    #[test]
    fn population_respects_reserve_capacity() {
        // Capacity 0 (foreign clients filled everything): never add.
        assert_eq!(Pop::decide(1, 1, 0, 3, 0), Pop::Hold);
        // Target clamps to capacity.
        assert_eq!(Pop::decide(1, 1, 1, 3, 2), Pop::Add);
        assert_eq!(Pop::decide(1, 1, 2, 3, 2), Pop::Hold);
    }

    #[test]
    fn live_capacity_counts_every_foreign_client() {
        let mut st = server(4, 3, 1);
        st.bots = vec![bot(2, 0, false), bot(3, 1, true)];
        // 16 slots, 1 reserved: 15 for non-owned clients. Our own bots
        // (alive or corpse) occupy slots but do not count against us.
        assert_eq!(st.bot_capacity(&[], 16), 15);
        // A human, a foreign fake client and a foreign proxy spectator all
        // eat the live budget: 16 - 1 reserve - 3 clients = 12.
        assert_eq!(
            st.bot_capacity(
                &[
                    player(1, false, false),
                    player(9, true, false),
                    player(10, false, true)
                ],
                16
            ),
            12
        );
        // Tiny server: 4 slots, reserve 1, 1 human -> exactly 2 bots may
        // exist; 2 slots with 1 human -> no room for any bot.
        let one = [player(1, false, false)];
        assert_eq!(st.bot_capacity(&one, 4), 2);
        assert_eq!(Pop::decide(1, 1, 2, st.config.bot_count, 2), Pop::Hold);
        assert_eq!(Pop::decide(1, 1, 1, st.config.bot_count, 2), Pop::Add);
        assert_eq!(st.bot_capacity(&one, 2), 0);
        assert_eq!(Pop::decide(1, 1, 0, st.config.bot_count, 0), Pop::Hold);
    }

    #[test]
    fn observers_do_not_count_as_humans() {
        let st = server(4, 3, 1);
        let human = |slot: i32| player(slot, false, false);
        let observer = |slot: i32| crate::world::Player {
            spectator: true,
            ..player(slot, false, false)
        };
        // A dead human awaiting respawn still counts as playing; the
        // observer is not a human but occupies a slot in the live budget.
        let mut dead = human(1);
        dead.alive = false;
        let two = [dead, observer(2)];
        assert_eq!(Server::humans(&two), 1);
        // Watchers still count as real clients for the solo rule.
        assert_eq!(Server::real(&two), 2);
        // 4 slots, 1 reserve, 2 clients (human + observer) -> 1 bot allowed.
        assert_eq!(st.bot_capacity(&two, 4), 1);
        assert_eq!(
            Pop::decide(2, Server::humans(&two), 0, st.config.bot_count, 1),
            Pop::Add
        );
        // A second playing human makes it two -> exactly one bot retained.
        let full = [human(3), dead, observer(2)];
        assert_eq!(Server::humans(&full), 2);
        assert_eq!(Server::real(&full), 3);
        assert_eq!(
            Pop::decide(3, Server::humans(&full), 1, st.config.bot_count, 1),
            Pop::Hold
        );
        assert_eq!(
            Pop::target_for(
                Server::humans(&full),
                st.config.bot_count,
                st.bot_capacity(&full, 4)
            ),
            0, // three clients plus the reserved slot
        );
        // Observer alone: watchers-only session keeps bots running.
        let alone = [observer(1)];
        assert_eq!(Server::humans(&alone), 0);
        assert_eq!(
            Pop::decide(
                Server::real(&alone),
                Server::humans(&alone),
                1,
                st.config.bot_count,
                st.bot_capacity(&alone, 4)
            ),
            Pop::Add
        );
    }
    #[test]
    fn reentrant_callbacks_queue_instead_of_panicking() {
        let mut st = server(1, 1, 0);
        st.bots = vec![bot(2, 0, false)];
        STATE.with(|c| *c.borrow_mut() = Some(st));

        // Free path: handled immediately, nothing queued.
        super::death(1, 2, "glock");
        STATE.with(|c| {
            let s = c.borrow();
            assert!(s.as_ref().unwrap().bots[0].respawn_at.is_some());
        });
        assert_eq!(super::drain_pending().len(), 0);

        // FFI reentry: state borrowed (as during drive) -> the event is
        // queued for the next frame, never lost, never cloned twice.
        STATE.with(|c| {
            let _guard = c.borrow();
            super::death(3, 3, "glock");
            super::command("pb_status");
            super::hear(1, "hello");
            super::cue(0xA11CE, Vec3::new(1.0, 2.0, 3.0), 1.0);
            assert_eq!(super::PENDING.with(|q| q.borrow().len()), 4);
        });
        // Queued events survive until the next frame drains them.
        let drained = super::drain_pending();
        assert_eq!(drained.len(), 4);
        assert!(matches!(drained[3], super::Ev::Cue { key: 0xA11CE, .. }));
        STATE.with(|c| *c.borrow_mut() = None);
    }

    fn player(slot: i32, fake: bool, proxy: bool) -> crate::world::Player {
        crate::world::Player {
            slot,
            fake,
            proxy,
            ..crate::world::Player::default()
        }
    }

    #[test]
    fn pick_profile_never_duplicates_active_bots() {
        let mut st = server(4, 3, 1);
        st.bots = vec![bot(1, 0, false), bot(2, 2, false), bot(3, 3, true)];
        // Active entries (including the dead one awaiting respawn) hold
        // profiles 0, 2, 3; only profile 1 may be picked.
        for _ in 0..50 {
            assert_eq!(st.pick_profile(), 1);
        }
        // More entries than profiles: any index becomes legal again.
        st.bots = (0..4).map(|i| bot(i as i32 + 1, i, false)).collect();
        let pick = st.pick_profile();
        assert!(pick < 4);
    }

    #[test]
    fn respawn_delay_is_positive() {
        assert!(RESPAWN_DELAY > 0.0);
    }

    #[test]
    fn exp_paths_are_sanitized_stable_and_collision_free() {
        let dir = PathBuf::from("valve/addons/paravibe/config");
        // Traversal attempts stay inside the exp directory.
        let p = super::exp_path(&dir, "../../etc", "../maps", "exp");
        assert!(p.starts_with("valve/addons/paravibe/exp/"));
        assert!(!p.to_string_lossy().contains(".."));
        // Stable per (profile, map) regardless of call order or roster order.
        let a = super::exp_path(&dir, "sniper", "crossfire", "exp");
        assert_eq!(a, super::exp_path(&dir, "sniper", "crossfire", "exp"));
        // Distinct inputs never share a file, even after sanitizing.
        let b = super::exp_path(&dir, "sniper", "de_..map", "exp");
        let c = super::exp_path(&dir, "sniper", "de map", "exp");
        assert_ne!(a, b);
        assert_ne!(b, c);
        // Swapped names differ.
        assert_ne!(
            super::exp_path(&dir, "sniper", "crossfire", "exp"),
            super::exp_path(&dir, "crossfire", "sniper", "exp")
        );
    }

    #[test]
    fn tac_path_is_exp_sibling() {
        let dir = PathBuf::from("valve/addons/paravibe/config");
        let exp = super::exp_path(&dir, "sniper", "crossfire", "exp");
        let tac = super::exp_path(&dir, "sniper", "crossfire", "tac");
        assert!(tac.to_string_lossy().ends_with(".tac"));
        assert_eq!(
            exp.with_extension(""),
            tac.with_extension(""),
            "same stem: the .tac file sits next to its .exp file"
        );
    }

    #[test]
    fn latency_target_is_deterministic_within_bounds() {
        // Deterministic per (seed, slot, now); never derived from personality.
        assert_eq!(
            latency_target(80.0, 7, 3, 12.5),
            latency_target(80.0, 7, 3, 12.5)
        );
        // ±15% base offset with at most 7 ms jitter: the target never
        // strays further than that from the average ping.
        for slot in 1..8i32 {
            for now in [0.0, 3.3, 17.7, 42.0] {
                let t = latency_target(80.0, 7, slot, now);
                assert!(t > 80.0 * 0.85 - 7.0 && t < 80.0 * 1.15 + 7.0);
                let t0 = latency_target(0.0, 7, slot, now);
                assert!(t0 > -7.0 && t0 < 7.0, "jitter alone stays within ±7ms");
            }
        }
        // Jitter amplitude range (offset 0, zero ping): 3..=7 ms.
        let lo = (0..64)
            .map(|slot| super::frac_of(7, slot, 0x2))
            .fold(f32::INFINITY, f32::min);
        let hi = (0..64)
            .map(|slot| super::frac_of(7, slot, 0x2))
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(lo >= 0.0 && hi < 1.0);
        assert_eq!(smooth_latency(10.0, 30.0, 0.0), 10.0);
        assert_eq!(smooth_latency(10.0, 30.0, 100.0), 30.0);
        let mid = smooth_latency(10.0, 30.0, 0.016);
        assert!(mid > 10.0 && mid < 30.0);
    }

    #[test]
    fn ping_average_falls_back_to_fifty() {
        assert_eq!(Server::ping_average([]), 50.0);
        assert_eq!(Server::ping_average([40, 60]), 50.0);
        assert_eq!(Server::ping_average([100]), 100.0);
        // Clients that have not reported yet (0 or negative) are skipped;
        // when nothing else reports, the 50 ms fallback kicks in.
        assert_eq!(Server::ping_average([0, 0, -1]), 50.0);
        assert_eq!(Server::ping_average([0, 70, 30]), 50.0);
        // Clamped from below: the target is never a negative latency.
        assert!(latency_target(0.0, 7, 1, 0.0) >= 0.0);
    }

    #[test]
    fn scan_ping_averages_only_real_clients() {
        // Fake client (our bot), proxy spectator and a real watcher are in
        // the mix: only the human and the watcher count as real, and only
        // the human counts as playing. engine::ping_ms is FFI and cannot be
        // faked here, so the filter is asserted on the pure predicates; the
        // mixed-ping average feeds those two slots in scan_ping.
        let human = player(1, false, false);
        let watcher = crate::world::Player {
            spectator: true,
            ..player(2, false, false)
        };
        let fake = player(3, true, false);
        let proxy = player(4, false, true);
        let mix = [human, watcher, fake, proxy];
        assert_eq!(Server::real(&mix), 2);
        assert_eq!(Server::humans(&mix), 1);
        assert_eq!(Server::ping_average([33, 66]), 49.5);
        // A session with only bots and proxies online keeps the fallback.
        let only = [fake, proxy];
        assert_eq!(Server::real(&only), 0);
        assert_eq!(Server::ping_average([]), 50.0);
    }

    #[test]
    fn tactics_lifecycle_saves_loads_and_guards_unreadable_files() {
        let tmp = std::env::temp_dir().join(format!("paravibe_tac_test_{}", std::process::id()));
        let mut st = server(2, 2, 0);
        st.config_dir = tmp.join("config");
        st.bots = vec![bot(2, 0, false)];

        // Force-save a dirty tactics state, then reload it into the brain.
        st.bots[0].tac_dirty = true;
        st.save_bot_tactics(2, true);
        let path = st.tac_file("p0", "crossfire");
        assert!(path.exists());
        st.bots[0].brain.tactics = crate::tactics::Tactics::default();
        st.load_bot_tactics(2);
        assert!(st.bots[0].tac_ok);

        // Clean (undirty, unforced) checkpoints write nothing new while the
        // experience is empty — but a dirty tactics file is still written.
        std::fs::remove_file(&path).unwrap();
        st.bots[0].tac_dirty = false;
        st.save_bot_experience(2, false);
        assert!(!path.exists(), "clean tactics: no checkpoint write");
        st.bots[0].tac_dirty = true;
        st.save_bot_experience(2, false);
        assert!(path.exists(), "dirty tactics: written alongside empty exp");

        // Corrupt the file: load fails, the bot is read-only, saves skip it.
        std::fs::write(&path, b"garbage").unwrap();
        st.load_bot_tactics(2);
        assert!(!st.bots[0].tac_ok);
        st.save_bot_tactics(2, true);
        assert_eq!(std::fs::read(&path).unwrap(), b"garbage");

        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn experience_lifecycle_saves_loads_and_guards_unreadable_files() {
        let tmp = std::env::temp_dir().join(format!("paravibe_exp_test_{}", std::process::id()));
        let dir = tmp.join("config");
        let mut st = server(2, 2, 0);
        st.config_dir = dir.clone();
        st.bots = vec![bot(2, 0, false)];

        // Feed a kill at the shooter's own position and force-save.
        st.bots[0]
            .brain
            .experience_mut()
            .kill(Vec3::new(1.0, 2.0, 3.0));
        st.bots[0].exp_dirty = true;
        st.save_bot_experience(2, true);
        let path = st.exp_file("p0", "crossfire");
        assert!(path.exists());

        // A new bot for the same profile loads what was saved.
        st.bots[0].exp_saved_len = 0;
        st.load_bot_experience(2);
        assert!(st.bots[0].exp_ok);
        assert_eq!(st.bots[0].brain.experience().len(), 1);
        assert_eq!(st.bots[0].exp_saved_len, 1);

        // Corrupt the file: load fails, the bot is marked read-only and a
        // forced save does NOT overwrite the (broken but existing) file.
        std::fs::write(&path, b"garbage").unwrap();
        st.load_bot_experience(2);
        assert!(!st.bots[0].exp_ok);
        st.save_bot_experience(2, true);
        assert_eq!(std::fs::read(&path).unwrap(), b"garbage");

        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn checkpoint_only_saves_dirty_bots() {
        let tmp = std::env::temp_dir().join(format!("paravibe_exp_ck_{}", std::process::id()));
        let mut st = server(2, 2, 0);
        st.config_dir = tmp.join("config");
        st.bots = vec![bot(1, 0, false)];
        // Nothing fed, nothing forced: no file yet, checkpoint resets timer.
        st.checkpoint_experience(100.0);
        assert!(!st.exp_file("p0", "crossfire").exists());
        st.bots[0].brain.experience_mut().kill(Vec3::ZERO);
        st.bots[0].exp_dirty = true;
        st.checkpoint_experience(200.0);
        assert!(st.exp_file("p0", "crossfire").exists());
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn nav_file_names_are_sanitized_per_map() {
        let mut st = server(1, 1, 0);
        st.config_dir = PathBuf::from("valve/addons/paravibe/config");
        assert_eq!(
            st.nav_file("crossfire"),
            PathBuf::from("valve/addons/paravibe/nav/crossfire.graph")
        );
        // Slashes, dots and odd bytes cannot escape the nav directory
        // ("../../" folds to six underscores before "etc").
        assert_eq!(
            st.nav_file("../../etc/passwd"),
            PathBuf::from("valve/addons/paravibe/nav/______etc_passwd.graph")
        );
        assert_eq!(
            st.nav_file(".."),
            PathBuf::from("valve/addons/paravibe/nav/map.graph")
        );
    }
}
