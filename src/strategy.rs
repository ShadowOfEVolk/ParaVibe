//! Utility-driven goal selection with competing tactical priorities:
//! fight, panic heal, hunt (fresh contact), fetch (gear/armor/ammo/heal),
//! learned firing/ambush sites (experience) and an exploration fallback.
//! Commitment plus score hysteresis keep a near-tied goal stable, while
//! disappearance, arrival, emergency healing, a visible threat or a clearly
//! better opportunity interrupt it. Item positions are static map knowledge;
//! dynamic availability is only trusted when the item is in sight.
#![forbid(unsafe_code)]

use std::collections::HashMap;

use crate::experience::{Experience, camp_ready};
use crate::supplies;
use crate::world::{Geometry, Item, Player, Profile};
use glam::Vec3;

/// Commit to a chosen destination for at least this long (anti flip-flop).
const COMMIT_TIME: f32 = 4.0;
/// Keep the current goal over a rival that scores up to this much more while
/// the commit window lasts (real hysteresis between close rewards).
const HYSTERESIS: f32 = 15.0;
/// Below this best score nothing beats simply rotating (exploration fallback).
const EXPLORE_SCORE: f32 = 30.0;
/// Health below this triggers a medkit run regardless of aggression.
const PANIC_HEALTH: f32 = 40.0;
/// Desired gauss engagement range.
const GAUSS_RANGE: f32 = 650.0;
/// Desired close-combat engagement range.
const CLOSE_RANGE: f32 = 220.0;
/// Range band around the desired distance where we hold ground (vantage).
const RANGE_TOLERANCE: f32 = 80.0;
/// Vertical offset for the "is this spot deadly overhead" check (crossfire).
const HAZARD_HEADROOM: f32 = 48.0;
/// Sidestep distance when a combat position is deadly.
const SIDESTEP: f32 = 120.0;
/// A health item this close, reachable and safe is worth topping up to 100 HP.
const QUICK_HEAL_RANGE: f32 = 350.0;
/// Bonus applied to a quick, safe heal.
const QUICK_HEAL_BONUS: f32 = 150.0;
/// Extra pull of below-panic health onto any health item.
const PANIC_HEAL_BONUS: f32 = 150.0;
/// Extra pull of below-threshold (urgent) health; also bypasses hysteresis.
const URGENT_HEAL_BONUS: f32 = 180.0;
/// Investigation counts as done once we stand this close to the contact.
const SEARCH_REACH: f32 = 96.0;
/// Budget for walking up to a contact: past this the spot counts as checked.
const SEARCH_TIME: f32 = 12.0;
/// A new contact within this distance of a checked spot is the same contact.
const CHECK_SPACING: f32 = 160.0;

/// Base score of holding the current good overlook: always beats rotation.
const HOLD_SCORE: f32 = EXPLORE_SCORE + 15.0;
/// Extra pull while idle: a good perch outranks aimless wandering.
const HOLD_IDLE_BONUS: f32 = 25.0;
/// A perch hold is bounded: watch the entrances ~this long, then rotate.
const WATCH_COMMIT: f32 = 8.0;
/// After leaving a perch it cannot be re-camped for this long.
const RECAMPS_COOLDOWN: f32 = 20.0;
/// Expensive overlook geometry probing runs at most this often.
const OVERLOOK_PROBE: f32 = 1.0;
/// Watch targets alternate on this period during a perch hold.
const WATCH_SWING: f32 = 4.0;

/// Confinement detection samples the position at most this often.
const SAMPLE_EVERY: f32 = 0.5;
/// Observation gap that restarts the sample window: local time must be
/// continuously observed, not bridged across silence.
const SAMPLE_GAP: f32 = 2.0;
/// A local sample window must span at least this long before "stuck in one
/// room" may be judged (never a single short hold or one return).
const CONFINEMENT_TIME: f32 = 20.0;
/// All samples within this radius of the window centroid count as one room.
const ROOM_RADIUS: f32 = 700.0;
/// A detected room loop commits to rotating elsewhere for at least this long.
const ROTATE_COMMIT: f32 = 20.0;
/// After the committed rotate, being back near the loop room is still
/// blocked for this long (no bounce-back right after exit).
const ROTATE_REENTRY: f32 = 15.0;
/// A gauss this dry makes its ammo an urgent gear need that interrupts
/// holds and rotates.
const GAUSS_DRY: i32 = 4;

/// A committed item trip gets this long beyond the commit window to produce
/// any gain (health / armor / ammo / gear) before the item is banned.
const TRIP_GRACE: f32 = 8.0;
/// How long a banned (unproductive) item stays excluded from fetch goals.
const ITEM_BAN_TIME: f32 = 25.0;
/// Closing the gap to the goal by this much beyond the best-so-far counts as
/// progress: it refreshes the trip timer so an approaching bot is not banned.
const APPROACH_RESET: f32 = 48.0;
/// Assumed run speed for pickup-return ETA planning (HLDM nominal speed).
const RUN_SPEED: f32 = 270.0;
/// Slack added to the ETA gate: leave slightly early, never plan a wait
/// longer than this far ahead.
const PLAN_SLACK: f32 = 1.0;
const PLAN_CAP: f32 = 120.0;

/// GoldSrc bit for the hornet gun: it regenerates its own ammo and is never
/// worth fetching (classic circling loop).
#[cfg(test)]
const HORNET_BIT: u32 = 11;

/// GoldSrc weapon id / bit index for the gauss (bit index == weapon id) and
/// the per-weapon `ammo` slot index. Keep in sync with the ffi mapping.
const GAUSS_BIT: u32 = 9;
pub(crate) const GAUSS_AMMO_SLOT: usize = 9;

fn gauss_owned(me: &Player) -> bool {
    me.weapons & (1 << GAUSS_BIT) != 0
}

fn is_health_item(classname: &str) -> bool {
    classname.starts_with("item_health") || classname.contains("healthcharger")
}

fn is_armor_item(classname: &str) -> bool {
    classname.contains("battery") || classname.contains("recharge")
}

/// Aggressive bots only start fetching when quite hurt.
fn health_seek_threshold(profile: &Profile) -> f32 {
    70.0 - profile.aggression as f32 * 2.5
}

fn profile_brave(profile: &Profile) -> bool {
    profile.aggression >= 7 || profile.name.contains("Grok")
}

/// Grok hunts at low armor: only deep armor deficits get a battery trip.
fn profile_grok(profile: &Profile) -> bool {
    profile.name.contains("Grok")
}

/// Armor above this Grok still skimps; a deeper deficit overrides the hunt.
const GROK_SKIMP_FLOOR: f32 = 15.0;

/// Per-profile tactical weights. Named personas are explicit differentiators;
/// everyone else is differentiated by their stats.
struct Weights {
    fight: f32,
    hunt: f32,
    gear: f32,
    heal: f32,
    learned: f32,
}

fn weights(p: &Profile) -> Weights {
    let mut w = Weights {
        fight: 70.0 + p.aggression as f32 * 4.0,
        hunt: 85.0 + p.senses as f32 * 3.0,
        gear: 60.0 + p.aim as f32 * 2.0,
        heal: 55.0,
        learned: 40.0 + p.aim as f32 * 2.0,
    };
    match p.name.as_str() {
        n if n.contains("Grok") => {
            w.hunt *= 1.6;
            w.fight *= 1.3;
        }
        n if n.contains("Codex") => w.gear *= 1.5,
        n if n.contains("Claude") => {
            w.learned *= 1.3;
            w.fight *= 1.15;
        }
        n if n.contains("DeepSeek") => w.learned *= 1.7,
        _ => {}
    }
    w
}

/// A destination plus why we picked it (kept for inertia).
#[derive(Clone, Copy, PartialEq, Debug)]
enum Purpose {
    Item(i32),
    Combat,
    Investigate,
    Learned,
}

/// An in-progress item trip: which item, when it started, and the stats at
/// departure. Zero stat progress after the grace period means the item is
/// unreachable or empty (e.g. a spent charger) — ban it instead of circling.
#[derive(Clone, Copy)]
struct Trip {
    id: i32,
    start: f32,
    dest: Vec3,
    /// Distance at the last progress checkpoint.
    best_distance: f32,
    health: f32,
    armor: f32,
    gauss_ammo: i32,
    longjump: bool,
    gauss: bool,
}

/// One competing candidate: score, purpose, where to go, whether it is an
/// emergency (urgent heal / visible threat) that bypasses hysteresis.
#[derive(Clone, Copy)]
struct Cand {
    score: f32,
    purpose: Purpose,
    dest: Vec3,
    intent: &'static str,
    urgent: bool,
}

#[derive(Default)]
pub struct Strategy {
    goal: Option<Vec3>,
    purpose: Option<Purpose>,
    commit_until: f32,
    /// item id -> earliest time it may have respawned after being seen taken
    /// in line of sight. The only source of item-taken knowledge.
    next_ready: HashMap<i32, f32>,
    /// Item trip in progress, if any.
    trip: Option<Trip>,
    /// item id -> time until which fetching it is banned.
    banned: HashMap<i32, f32>,
    /// Last inspected contact point (kept until a new contact appears).
    checked: Option<Vec3>,
    /// Deadline of the running investigation trip.
    search_deadline: f32,
    /// What the last chosen goal was for (debug).
    intent: &'static str,
    /// Cached watch targets of the active perch hold.
    watch_spots: Option<[Vec3; 2]>,
    on_perch: bool,
    /// Earliest next (expensive) overlook probe.
    next_probe: f32,
    /// (perch, until): a just-left perch that must not be re-camped yet.
    recamp: Option<(Vec3, f32)>,
    /// Sliding window of position samples for loop / confinement detection.
    samples: Vec<(f32, Vec3)>,
    /// Earliest time the next position sample may be taken.
    next_sample: f32,
    /// Time of the last taken sample (for gap detection).
    last_sample: f32,
    /// Timed committed rotate out of a confined room:
    /// (room center, suppress until, re-entry block until).
    rotate: Option<(Vec3, f32, f32)>,
    /// Learning of firing/ambush sites from observed fights.
    pub(crate) experience: Experience,
}

impl Strategy {
    /// Goal currently pursued, for debug tooling.
    pub(crate) fn intent(&self) -> &'static str {
        self.intent
    }

    /// Look direction during an active perch hold: the two overlook targets
    /// alternate on a fixed period. None outside an active hold.
    pub(crate) fn watch(&self, now: f32) -> Option<Vec3> {
        if self.purpose != Some(Purpose::Learned) || now >= self.commit_until {
            return None;
        }
        let spots = self.watch_spots?;
        let elapsed = now - (self.commit_until - WATCH_COMMIT);
        Some(spots[((elapsed / WATCH_SWING) as usize) % spots.len()])
    }

    /// True while `pos` sits inside the no-recamp cooldown of a perch we
    /// just held and left.
    fn recamping(&self, pos: Vec3, now: f32) -> bool {
        self.recamp
            .is_some_and(|(p, until)| now < until && p.distance(pos) < SEARCH_REACH)
    }

    /// Pick a destination by utility competition, or None ("rotate on your
    /// own" — the exploration fallback at score 30 outranks everything left).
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
        let w = weights(profile);

        // Map controls are learned separately; never spend supply memory on them.
        for it in items {
            if matches!(
                it.classname.as_str(),
                "func_button" | "func_rot_button" | "func_door" | "func_door_rotating"
            ) {
                continue;
            }
            let los = geo.trace(me.eye, it.pos);
            if los.start_solid || (los.fraction < 1.0 && los.hit != it.id) {
                continue;
            }
            // Feed location knowledge and respawn-interval learning; only
            // genuinely seen items ever enter it (no omniscience).
            self.experience
                .observe_item(it.pos, &it.classname, it.available, now);
            if it.available {
                self.next_ready.remove(&it.id);
            } else if !self.next_ready.contains_key(&it.id) {
                let learned = self.experience.respawn_interval(it.pos, &it.classname);
                let interval = learned.unwrap_or_else(|| supplies::respawn_time(&it.classname));
                self.next_ready.insert(it.id, now + interval);
            }
        }

        // A trip that produced no gain while we walked/circled to it means
        // the item is unavailable (spent charger, blocked spot): exclude it
        // for a while so we don't re-commit to it every commit window.
        self.observe_trip(me, now);

        // Expire a finished rotate, then keep sampling for room loops.
        if self.rotate.is_some_and(|(_, _, reentry)| now >= reentry) {
            self.rotate = None;
        }
        self.observe_confinement(me.pos, now);

        // A perch hold is bounded: once its window runs out it ends — with
        // a recamp cooldown when we actually held the spot, so the bot
        // rotates away instead of immediately re-camping the same perch.
        if self.on_perch && now >= self.commit_until {
            self.recamp = self.goal.map(|p| (p, now + RECAMPS_COOLDOWN));
            self.explore();
        }

        // Investigation continuation: conclude at arrival or when the
        // approach budget runs out; otherwise it competes as a candidate.
        let mut invest_goal = None;
        if self.purpose == Some(Purpose::Investigate) {
            match self.goal {
                Some(g) if me.pos.distance(g) >= SEARCH_REACH && now < self.search_deadline => {
                    invest_goal = Some(g)
                }
                Some(g) => {
                    self.checked = Some(g);
                    self.goal = None;
                    self.purpose = None;
                }
                None => self.purpose = None,
            }
        }

        // Fixed-size candidate slots; at most one per priority.
        let mut cands = [None, None, None, None, None];

        // 1. Threat: a visible enemy is an interrupt; only a fully depleted
        //    bot (dry gauss, no other gun) skips the fight.
        if let Some(e) = enemy.filter(|_| !combat_depleted(me)) {
            let mut score = w.fight + me.health * 0.15 + me.armor * 0.05;
            let hurt_total = me.health + if profile_grok(profile) { 0.0 } else { me.armor };
            if hurt_total < PANIC_HEALTH && !profile_brave(profile) {
                score *= 0.35; // wounded and cautious: retreat wins
            }
            if me.weapons == 0 {
                score *= 0.3; // unarmed: flailing is barely worth anything
            }
            cands[0] = Some(Cand {
                score,
                purpose: Purpose::Combat,
                dest: combat_dest(me, e, profile, geo),
                intent: "fight",
                urgent: true,
            });
        }

        // 2. Hunt: an ongoing investigation or a fresh contact.
        let invest = invest_goal.or_else(|| {
            search.filter(|s| {
                !self
                    .checked
                    .map_or(false, |c| c.distance(*s) <= CHECK_SPACING)
            })
        });
        if let Some(dest) = invest {
            cands[1] = Some(Cand {
                score: w.hunt,
                purpose: Purpose::Investigate,
                dest,
                intent: "hunt",
                urgent: false,
            });
        }

        // An armed bot with a fresh or ongoing investigation heads into the
        // likely fight: ordinary loot and learned sites step aside so a
        // rescore never reverses it toward an idle goal. Urgent health,
        // urgent gear and a visible threat still win.
        let hunt_first = invest.is_some() && me.weapons != 0;

        // An active perch hold is kept for the whole hold window despite
        // rescoring; a threat, a heal need or a fresh contact bypass it at
        // once (combat never freezes).
        let heal_wants_out = me.health < 100.0
            && (me.health < health_seek_threshold(profile)
                || items.iter().any(|it| {
                    is_health_item(&it.classname)
                        && self.experience.knows_item(it.pos, &it.classname)
                }));
        if self.on_perch
            && camp_ready(me)
            && me.grounded
            && !me.ladder
            && me.water == 0
            && self.goal.is_some_and(|g| me.pos.distance(g) < 48.0)
            && enemy.is_none()
            && invest.is_none()
            && !heal_wants_out
        {
            self.intent = "position";
            return self.goal;
        }

        // 3. Fetch: heal / gear / armor / ammo by utility.
        if let Some(c) = self.best_item(me, items, profile, now, geo, &w) {
            if !hunt_first || c.urgent {
                cands[2] = Some(c);
            }
        }

        // 4. Learned firing/ambush site from our own observed fights.
        if !hunt_first {
            if let Some((pos, sc)) = self.experience.best(me, profile, items, geo) {
                if !self.recamping(pos, now) {
                    cands[3] = Some(Cand {
                        score: sc * w.learned / 100.0,
                        purpose: Purpose::Learned,
                        dest: pos,
                        intent: "position",
                        urgent: false,
                    });
                }
            }
        }

        // 5. Hold the current good overlook (balcony, vantage) even on a
        //    first visit: probed at a throttled cadence while exploring or
        //    during a non-urgent fetch; it outranks rotation and can preempt
        //    a weak fetch, never an emergency. Deliberately "sometimes":
        //    only some spots pull hard enough to stop for.
        let holding = self.purpose == Some(Purpose::Learned);
        let mut probe_spots = None;
        if !holding
            && camp_ready(me)
            && me.grounded
            && !me.ladder
            && me.water == 0
            && me.health >= PANIC_HEALTH
            && enemy.is_none()
            && invest.is_none()
            && !heal_wants_out
            && (self.purpose.is_none()
                || (matches!(self.purpose, Some(Purpose::Item(_)))
                    && me.health >= health_seek_threshold(profile)))
            && now >= self.next_probe
            && !self.recamping(me.pos, now)
        {
            self.next_probe = now + OVERLOOK_PROBE;
            probe_spots = self.experience.overlook(me, geo);
        }
        if probe_spots.is_some() && !self.recamping(me.pos, now) {
            let mut score = HOLD_SCORE;
            if self.purpose.is_none() {
                score += HOLD_IDLE_BONUS;
            }
            cands[4] = Some(Cand {
                score,
                purpose: Purpose::Learned,
                dest: me.pos,
                intent: "position",
                urgent: false,
            });
        }

        // A committed rotate beats every non-urgent local pull: ordinary
        // loot, held overlooks and stale searches in the loop room are
        // ignored so the bot actually leaves instead of being magnetized
        // back. Emergencies (visible combat, urgent heal, urgent gear) and
        // genuinely fresh contacts elsewhere still interrupt.
        if self.rotating(me.pos, now) {
            let center = self.rotate.map_or(Vec3::ZERO, |(c, _, _)| c);
            for slot in &mut cands {
                if let Some(c) = slot {
                    let pursuit = c.purpose == Purpose::Investigate
                        && hunt_first
                        && (invest_goal.is_some() || self.experience.activity(c.dest, now) > 0.15);
                    if !c.urgent && !pursuit && c.dest.distance(center) < ROOM_RADIUS {
                        *slot = None;
                    }
                }
            }
        }

        // Pick the best; apply hysteresis toward the current purpose while
        // the commit window lasts, unless the winner is an emergency.
        let best = cands
            .iter()
            .flatten()
            .max_by(|a, b| {
                (a.urgent, a.score)
                    .partial_cmp(&(b.urgent, b.score))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .copied();
        let Some(best) = best else {
            return self.explore();
        };
        let pick = if !best.urgent && now < self.commit_until {
            cands
                .iter()
                .flatten()
                .find(|c| Some(c.purpose) == self.purpose && c.score >= best.score - HYSTERESIS)
                .copied()
                .unwrap_or(best)
        } else {
            best
        };

        if pick.score <= EXPLORE_SCORE {
            return self.explore();
        }
        let Cand {
            purpose,
            dest,
            intent,
            ..
        } = pick;
        self.intent = intent;
        self.set_goal(me, dest, purpose, now);
        self.on_perch = purpose == Purpose::Learned && me.pos.distance(dest) < 48.0;
        self.watch_spots = if self.on_perch {
            self.commit_until = now + WATCH_COMMIT;
            probe_spots.or_else(|| self.experience.overlook(me, geo))
        } else {
            None
        };
        Some(dest)
    }

    /// Sliding-window position sampling: judge "circling the same room" only
    /// from a bounded window of history (a full `CONFINEMENT_TIME` of samples
    /// all clustered around one center), never from a single short hold or
    /// one return. On detection, commit to a timed rotate; lingering (or
    /// bouncing back) near the room afterwards keeps the block alive.
    fn observe_confinement(&mut self, pos: Vec3, now: f32) {
        if now >= self.next_sample {
            // A long gap in observations restarts the window.
            if now - self.last_sample > SAMPLE_GAP {
                self.samples.clear();
            }
            self.last_sample = now;
            self.next_sample = now + SAMPLE_EVERY;
            self.samples.push((now, pos));
        }
        // Keep one sample just past the cutoff so a full window stays
        // detectable at drive cadences that never land on the boundary.
        self.samples
            .retain(|(t, _)| now - t < CONFINEMENT_TIME + SAMPLE_EVERY);
        let n = self.samples.len() as f32;
        if n < 2.0 {
            return;
        }
        let (t0, _) = self.samples[0];
        if now - t0 < CONFINEMENT_TIME {
            return;
        }
        let center = self.samples.iter().fold(Vec3::ZERO, |acc, (_, p)| acc + *p) / n;
        let spread = self
            .samples
            .iter()
            .map(|(_, p)| p.distance(center))
            .fold(0.0_f32, f32::max);
        if spread < ROOM_RADIUS && self.rotate.is_none() {
            let until = now + ROTATE_COMMIT;
            self.rotate = Some((center, until, until + ROTATE_REENTRY));
        }
    }

    /// True while a committed rotate is in force for `pos`: through the
    /// rotate window, and afterwards while the bot is back near the loop
    /// room within the re-entry cooldown.
    fn rotating(&self, pos: Vec3, now: f32) -> bool {
        self.rotate.is_some_and(|(c, until, reentry)| {
            now < until || (now < reentry && pos.distance(c) < ROOM_RADIUS)
        })
    }

    /// Exploration fallback: nothing worth doing, release the goal.
    fn explore(&mut self) -> Option<Vec3> {
        self.on_perch = false;
        self.watch_spots = None;
        self.intent = "explore";
        self.goal = None;
        self.purpose = None;
        self.trip = None;
        None
    }

    /// Apply commitment: keep an unchanged goal while the commit window lasts.
    fn set_goal(&mut self, me: &Player, dest: Vec3, purpose: Purpose, now: f32) -> Vec3 {
        if self.purpose != Some(purpose) || self.goal != Some(dest) || now >= self.commit_until {
            // A fresh investigation gets a full approach budget; continuing
            // the same spot never extends it.
            if purpose == Purpose::Investigate && self.goal != Some(dest) {
                self.search_deadline = now + SEARCH_TIME;
            }
            self.goal = Some(dest);
            self.purpose = Some(purpose);
            self.commit_until = now + COMMIT_TIME;
        }
        if let Purpose::Item(id) = purpose {
            // Keep the original snapshot while the trip is the same item, so
            // circling counts from first departure, not from each re-pick.
            if self.trip.map_or(true, |t| t.id != id) {
                self.trip = Some(Trip {
                    id,
                    start: now,
                    dest,
                    best_distance: me.pos.distance(dest),
                    health: me.health,
                    armor: me.armor,
                    gauss_ammo: me.ammo[GAUSS_AMMO_SLOT],
                    longjump: me.longjump,
                    gauss: gauss_owned(me),
                });
            }
        } else {
            self.trip = None;
        }
        self.goal.unwrap()
    }

    /// End a trip as failed if it ran out of grace with zero stat progress.
    fn observe_trip(&mut self, me: &Player, now: f32) {
        let Some(t) = self.trip else { return };
        // Getting meaningfully closer than ever before also counts as
        // progress: refresh the timer. Moving away never raises the minimum.
        let dist = me.pos.distance(t.dest);
        if dist < t.best_distance - APPROACH_RESET {
            self.trip = Some(Trip {
                best_distance: dist,
                start: now,
                ..t
            });
            return;
        }
        let gained = me.health > t.health
            || me.armor > t.armor
            || me.ammo[GAUSS_AMMO_SLOT] > t.gauss_ammo
            || (me.longjump && !t.longjump)
            || (gauss_owned(me) && !t.gauss);
        if gained {
            // Real progress keeps the item eligible.
            self.trip = None;
            self.banned.remove(&t.id);
            return;
        }
        if now >= t.start + COMMIT_TIME + TRIP_GRACE {
            self.banned.insert(t.id, now + ITEM_BAN_TIME);
            self.trip = None;
            self.goal = None;
            self.purpose = None;
        }
    }

    /// Best reachable fetch target, or None. Urgent health bonuses are part
    /// of the per-item score, and the committed trip's item is kept while it
    /// stays within HYSTERESIS of the best (until the commit timeout).
    #[allow(clippy::too_many_arguments)]
    fn best_item(
        &self,
        me: &Player,
        items: &[Item],
        profile: &Profile,
        now: f32,
        geo: &impl Geometry,
        w: &Weights,
    ) -> Option<Cand> {
        let want_health = me.health < 100.0;
        let want_armor = me.armor < 100.0;
        let urgent_health = me.health < health_seek_threshold(profile);
        let grok_skimps_armor = profile_grok(profile) && me.armor >= GROK_SKIMP_FLOOR;

        // The committed item keeps its seat until the commit window expires.
        let incumbent = if now < self.commit_until {
            self.trip.map(|t| t.id)
        } else {
            None
        };

        let mut best: Option<(f32, &Item, bool, bool)> = None; // score, item, heals, incumbent
        for it in items {
            // Dead items cost nothing: filter before the expensive hull.
            let raw = supplies::value(it, me, profile);
            if raw <= 0.0 {
                continue;
            }
            // Learned map knowledge only: a never-seen pickup behind a wall
            // does not exist for us; remembered spots survive occlusion, and
            // availability is never inferred while hidden (cheap early out:
            // unknown spots cost no trace at all here).
            if !self.experience.knows_item(it.pos, &it.classname) {
                continue;
            }
            let heal = is_health_item(&it.classname);
            let armor = is_armor_item(&it.classname);
            if heal && !want_health {
                continue;
            }
            if armor && !want_armor {
                continue;
            }
            // Hazardous spots are never worth a trip (crossfire / lava).
            if spot_deadly(geo, it.pos) {
                continue;
            }
            let path = geo.hull(me.pos, it.pos, false);
            if path.start_solid {
                continue;
            }
            // Profile weighting of the raw supply score.
            let mult = if heal {
                w.heal / 60.0
            } else if armor {
                w.gear / 60.0 * if grok_skimps_armor { 0.35 } else { 1.0 }
            } else {
                w.gear / 60.0
            };
            let mut score = raw * mult;
            // Finish a nearby armor refill rather than exploring empty ground.
            if armor
                && !grok_skimps_armor
                && me.pos.distance(it.pos) < QUICK_HEAL_RANGE
                && path.fraction >= 0.95
            {
                score = score.max(EXPLORE_SCORE + 10.0);
            }
            // Urgent health pulls harder, before comparing against rivals.
            if heal && urgent_health {
                score += URGENT_HEAL_BONUS;
            }
            if heal && me.health < PANIC_HEALTH {
                score += PANIC_HEAL_BONUS;
            }
            // Quick heal: top up to 100 HP when the kit is close and safe.
            if heal && !urgent_health {
                let dist = me.pos.distance(it.pos);
                let clear = path.fraction >= 1.0;
                if !(dist < QUICK_HEAL_RANGE && clear) {
                    continue;
                }
                score += QUICK_HEAL_BONUS;
            }
            let dist = me.pos.distance(it.pos);
            // Taken knowledge comes only from our own LOS observations.
            // Plan the return: start walking so we arrive as it respawns,
            // but never plan a wait beyond PLAN_CAP.
            let ready = self.next_ready.get(&it.id).copied().unwrap_or(0.0);
            if now < ready {
                let lead = ready - now;
                if lead > PLAN_CAP || lead > dist / RUN_SPEED + PLAN_SLACK {
                    continue;
                }
            }
            // Recently failed trip: unavailable in practice, look elsewhere.
            if now < self.banned.get(&it.id).copied().unwrap_or(0.0) {
                continue;
            }
            // A blocked or hazardous approach makes it a bad deal.
            score -= dist * 0.02;
            if path.fraction < 1.0 {
                score -= 20.0;
            }
            // Item-level hysteresis: the incumbent only yields to a clearly
            // better rival (or an urgent one, handled via its higher score).
            let is_inc = Some(it.id) == incumbent;
            let take = match best {
                None => true,
                Some((bs, _, _, best_inc)) => {
                    if is_inc {
                        score >= bs - HYSTERESIS
                    } else {
                        score > bs + if best_inc { HYSTERESIS } else { 0.0 }
                    }
                }
            };
            if take {
                best = Some((score, it, heal, is_inc));
            }
        }
        let (score, it, heal, _) = best?;
        let intent = if heal { "heal" } else { "fetch" };
        // Urgent gear: a dry gauss needs its ammo now, like an urgent heal.
        let urgent = (heal && me.health < health_seek_threshold(profile))
            || (it.classname == "ammo_gaussclip"
                && gauss_owned(me)
                && me.ammo[GAUSS_AMMO_SLOT] <= GAUSS_DRY);
        Some(Cand {
            score,
            purpose: Purpose::Item(it.id),
            dest: it.pos,
            intent,
            urgent,
        })
    }
}

/// True only when the gauss is dry and no other gun is carried: an unarmed
/// bot still closes in (barely worth it), a dry gauss with any backup fights.
fn combat_depleted(me: &Player) -> bool {
    gauss_owned(me) && me.ammo[GAUSS_AMMO_SLOT] <= 0 && me.weapons & !(1 << GAUSS_BIT) == 0
}

/// A spot is deadly if the floor or standing headroom is hazardous.
fn spot_deadly(geo: &impl Geometry, pos: Vec3) -> bool {
    geo.hazardous(pos) || geo.hazardous(pos + Vec3::new(0.0, 0.0, HAZARD_HEADROOM))
}

/// Hold the preferred firing distance (a vantage once in the band); sidestep
/// if the spot is deadly.
fn combat_dest(me: &Player, e: &Player, profile: &Profile, geo: &impl Geometry) -> Vec3 {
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
    dest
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

    fn named(name: &str) -> Profile {
        Profile {
            name: name.into(),
            ..profile()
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
        assert_eq!(s.intent(), "heal");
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
    fn prefers_longjump_over_gauss_at_equal_distance() {
        let mut s = Strategy::default();
        // Equal distances: the longjump's higher base utility wins on the new
        // supplies scale (LJ 95 vs gauss 90).
        let items = [
            item(3, "item_longjump", Vec3::new(-200.0, 0.0, 0.0), true),
            item(4, "weapon_gauss", Vec3::new(200.0, 0.0, 0.0), true),
        ];
        let dest = s
            .choose(&me(), None, None, &items, &profile(), 1.0, &open())
            .unwrap();
        assert_eq!(
            dest,
            Vec3::new(-200.0, 0.0, 0.0),
            "longjump beats gauss on base utility"
        );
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
        // Seen taken in LOS at t=1: gated by the 30s healthkit window.
        // Back in the open and stocked again, it attracts immediately.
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
    fn plans_return_to_pickup_by_eta() {
        let mut s = Strategy::default();
        let mut m = me();
        m.health = 30.0; // urgent: any distance qualifies
        // Taken in LOS at t=11 (items respawn after 30s: ready at 41).
        // Standing 3000u away means ~11.1s of travel at the nominal 270u/s,
        // so the walk starts around t=30, not earlier.
        let taken = [item(
            5,
            "item_healthkit",
            Vec3::new(3000.0, 0.0, 0.0),
            false,
        )];
        assert!(
            s.choose(&m, None, None, &taken, &profile(), 11.0, &open())
                .is_none()
        );
        assert!(
            s.choose(&m, None, None, &taken, &profile(), 15.0, &open())
                .is_none(),
            "must not camp a pickup long before its respawn window"
        );
        assert!(
            s.choose(&m, None, None, &taken, &profile(), 30.0, &open())
                .is_some(),
            "once travel ETA reaches the respawn, head out"
        );
    }

    #[test]
    fn never_seen_items_are_ignored_and_remembered_after_occlusion() {
        let mut s = Strategy::default();
        let mut m = me();
        m.health = 50.0;
        let geo = StubGeo {
            wall_x: Some(100.0),
            hazard: None,
        };
        let open = StubGeo {
            wall_x: None,
            hazard: None,
        };
        // Taken item behind a wall, never seen: no map omniscience — it does
        // not exist for us.
        let items = [item(5, "item_healthkit", Vec3::new(200.0, 0.0, 0.0), false)];
        assert!(
            s.choose(&m, None, None, &items, &profile(), 1.0, &geo)
                .is_none()
        );
        // Seen once in the open, then occluded: the spot is remembered and
        // still attracts (no hidden availability check involved).
        let avail = [item(5, "item_healthkit", Vec3::new(200.0, 0.0, 0.0), true)];
        assert!(
            s.choose(&m, None, None, &avail, &profile(), 2.0, &open)
                .is_some()
        );
        assert!(
            s.choose(&m, None, None, &avail, &profile(), 3.0, &geo)
                .is_some(),
            "remembered spot attracts after occlusion"
        );
        // Seen taken in LOS, then hidden: availability is never inferred
        // while hidden; the timer from the sighting keeps gating it.
        let taken = [item(5, "item_healthkit", Vec3::new(200.0, 0.0, 0.0), false)];
        assert!(
            s.choose(&m, None, None, &taken, &profile(), 4.0, &open)
                .is_none(),
            "seen taken: not ready yet"
        );
        assert!(
            s.choose(&m, None, None, &taken, &profile(), 5.0, &geo)
                .is_none(),
            "hidden stays gated by the LOS respawn timer"
        );
        // Default healthkit window is 30s (ready at 34): still blocked at 25,
        // the remembered spot attracts once the window expires at 35. A close
        // enough approach (ETA within the remaining lead) may leave earlier.
        assert!(
            s.choose(&m, None, None, &taken, &profile(), 25.0, &geo)
                .is_none(),
            "still inside the LOS respawn window"
        );
        assert!(
            s.choose(&m, None, None, &taken, &profile(), 35.0, &geo)
                .is_some(),
            "past the learned window the remembered spot attracts again"
        );
    }

    #[test]
    fn learned_respawn_interval_replaces_the_default() {
        let mut s = Strategy::default();
        let mut m = me();
        m.health = 50.0;
        let open = StubGeo {
            wall_x: None,
            hazard: None,
        };
        let spot = Vec3::new(200.0, 0.0, 0.0);
        let it = |a| [item(5, "item_healthkit", spot, a)];
        // Learn a ~10s respawn cycle for this spot (default would be 20s):
        // two cycles watched continuously at the 0.4s drive cadence.
        for (gone, back) in [(11.0, 21.0), (31.0, 41.0)] {
            let mut t = gone - 1.0;
            while t < back {
                s.experience
                    .observe_item(spot, "item_healthkit", t < gone, t);
                t += 0.4;
            }
            s.experience
                .observe_item(spot, "item_healthkit", true, back);
        }
        assert!(
            s.experience
                .respawn_interval(spot, "item_healthkit")
                .is_some()
        );
        // Seen taken at t=50: learned ~10s window makes it ready ~60, not 70.
        m.health = (m.health + 3.0).min(100.0);
        let _ = s.choose(&m, None, None, &it(false), &profile(), 50.0, &open);
        let gone = [item(5, "item_healthkit", spot, false)];
        assert!(
            s.choose(&m, None, None, &gone, &profile(), 55.0, &open)
                .is_none(),
            "still gated just after taking"
        );
        assert!(
            s.choose(&m, None, None, &gone, &profile(), 61.0, &open)
                .is_some(),
            "learned interval opens the window earlier than the default"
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
        m.ammo[GAUSS_AMMO_SLOT] = 50;
        let e = enemy_at(Vec3::new(900.0, 0.0, 0.0));
        let dest = s
            .choose(&m, Some(&e), None, &[], &profile(), 1.0, &open())
            .unwrap();
        // Hold back around the desired gauss range instead of closing in:
        // from x=0 toward an enemy at 900 the gap is 650 at x=250.
        assert!(dest.distance(Vec3::new(250.0, 0.0, 0.0)) < 1.0);
        assert_eq!(s.intent(), "fight");
    }

    #[test]
    fn holds_vantage_while_inside_band() {
        let mut s = Strategy::default();
        let mut m = me();
        m.weapons = 1 << GAUSS_BIT;
        m.ammo[GAUSS_AMMO_SLOT] = 50;
        let e = enemy_at(Vec3::new(650.0, 0.0, 0.0));
        let dest = s
            .choose(&m, Some(&e), None, &[], &profile(), 1.0, &open())
            .unwrap();
        assert_eq!(dest, m.pos, "inside the range band the vantage is held");
    }

    #[test]
    fn dry_gauss_abandons_the_fight_for_ammo() {
        let mut s = Strategy::default();
        let mut m = me();
        m.weapons = 1 << GAUSS_BIT;
        m.ammo[GAUSS_AMMO_SLOT] = 0;
        let e = enemy_at(Vec3::new(600.0, 0.0, 0.0));
        let items = [item(9, "ammo_gaussclip", Vec3::new(-150.0, 0.0, 0.0), true)];
        let dest = s
            .choose(&m, Some(&e), None, &items, &profile(), 1.0, &open())
            .unwrap();
        assert_eq!(dest, Vec3::new(-150.0, 0.0, 0.0), "depleted: fetch instead");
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
    fn hornetgun_and_owned_weapons_never_attract() {
        let mut s = Strategy::default();
        let mut m = me();
        m.health = 50.0; // hurt so fetching would otherwise be plausible
        m.weapons = (1 << GAUSS_BIT) | (1 << HORNET_BIT);
        m.ammo[GAUSS_AMMO_SLOT] = 50;
        m.armor = 100.0;
        let hornet = [item(
            11,
            "weapon_hornetgun",
            Vec3::new(200.0, 0.0, 0.0),
            true,
        )];
        assert!(
            s.choose(&m, None, None, &hornet, &profile(), 1.0, &open())
                .is_none(),
            "hornetgun regenerates ammo; owned guns are useless pickups"
        );
        // A missing weaker weapon is still worth grabbing.
        let ar = [item(12, "weapon_9mmAR", Vec3::new(-200.0, 0.0, 0.0), true)];
        assert!(
            s.choose(&m, None, None, &ar, &profile(), 1.0, &open())
                .is_some(),
            "a missing weapon must attract even with the gauss owned"
        );
    }

    #[test]
    fn long_circling_without_gain_bans_the_item() {
        let mut s = Strategy::default();
        let mut m = me();
        m.health = 50.0;
        let items = [item(20, "item_healthkit", Vec3::new(200.0, 0.0, 0.0), true)];
        // Committed, then circles near it without any pickup for > window.
        let t0 = 1.0;
        assert!(
            s.choose(&m, None, None, &items, &profile(), t0, &open())
                .is_some()
        );
        let mut now = t0;
        while now < t0 + COMMIT_TIME + TRIP_GRACE + 1.0 {
            now += 0.5;
            // Bot is near the item (goal reached) but health never changes.
            m.pos = Vec3::new(180.0, 0.0, 0.0);
            let _ = s.choose(&m, None, None, &items, &profile(), now, &open());
        }
        assert!(
            s.choose(&m, None, None, &items, &profile(), now + 0.5, &open())
                .is_none(),
            "unproductive item must be excluded after the grace window"
        );
        // Still banned shortly after, i.e. no instant re-commit loop.
        assert!(
            s.choose(&m, None, None, &items, &profile(), now + 2.0, &open())
                .is_none()
        );
        // Same for an empty charger: armor wanted, charger gives nothing.
        let mut s2 = Strategy::default();
        let mut m2 = me();
        m2.armor = 30.0;
        m2.health = 100.0;
        let charger = [item(21, "func_recharge", Vec3::new(150.0, 0.0, 0.0), true)];
        let t1 = 5.0;
        assert!(
            s2.choose(&m2, None, None, &charger, &profile(), t1, &open())
                .is_some()
        );
        let mut now2 = t1;
        while now2 < t1 + COMMIT_TIME + TRIP_GRACE + 1.0 {
            now2 += 0.5;
            m2.pos = Vec3::new(140.0, 0.0, 0.0);
            let _ = s2.choose(&m2, None, None, &charger, &profile(), now2, &open());
        }
        assert!(
            s2.choose(&m2, None, None, &charger, &profile(), now2 + 0.5, &open())
                .is_none(),
            "charger without effect must be excluded too"
        );
    }

    #[test]
    fn real_progress_keeps_the_item_eligible() {
        let mut s = Strategy::default();
        let mut m = me();
        m.health = 50.0;
        let items = [item(22, "item_healthkit", Vec3::new(200.0, 0.0, 0.0), true)];
        let t0 = 1.0;
        assert!(
            s.choose(&m, None, None, &items, &profile(), t0, &open())
                .is_some()
        );
        // Health actually rises while the trip runs (trickle heal / pickup).
        let mut now = t0;
        while now < t0 + COMMIT_TIME + TRIP_GRACE + 5.0 {
            now += 0.5;
            m.health = (m.health + 2.0).min(100.0);
            m.pos = Vec3::new(180.0, 0.0, 0.0);
            assert!(
                s.choose(&m, None, None, &items, &profile(), now, &open())
                    .is_some()
                    || m.health >= 100.0,
                "real gains must never ban the item"
            );
        }
    }

    #[test]
    fn steady_approach_never_bans_the_item() {
        let mut s = Strategy::default();
        let mut m = me();
        m.health = 30.0; // urgent: any distance qualifies
        let items = [item(
            30,
            "item_healthkit",
            Vec3::new(4000.0, 0.0, 0.0),
            true,
        )];
        let t0 = 1.0;
        assert!(
            s.choose(&m, None, None, &items, &profile(), t0, &open())
                .is_some()
        );
        // Walk toward it at 60u per step: each 48u+ improvement resets the
        // timer, so the trip must survive well past the normal window.
        let mut now = t0;
        while now < t0 + 3.0 * (COMMIT_TIME + TRIP_GRACE) {
            now += 0.5;
            m.pos.x += 30.0;
            assert!(
                s.choose(&m, None, None, &items, &profile(), now, &open())
                    .is_some(),
                "a bot steadily closing in must not be banned"
            );
        }
        // Now stall at the same spot: after the grace window from the last
        // approach reset, the item is excluded.
        let stalled = now;
        while now < stalled + COMMIT_TIME + TRIP_GRACE + 1.0 {
            now += 0.5;
            let _ = s.choose(&m, None, None, &items, &profile(), now, &open());
        }
        assert!(
            s.choose(&m, None, None, &items, &profile(), now + 0.5, &open())
                .is_none(),
            "stalled trip must eventually be banned"
        );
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

    #[test]
    fn hunts_fresh_contact_and_reports_intent() {
        let mut s = Strategy::default();
        let m = me(); // fully healthy, nothing to fetch
        let dest = s
            .choose(
                &m,
                None,
                Some(Vec3::new(400.0, 300.0, 0.0)),
                &[],
                &profile(),
                1.0,
                &open(),
            )
            .unwrap();
        assert_eq!(dest, Vec3::new(400.0, 300.0, 0.0));
        assert_eq!(s.intent(), "hunt");
        // Arrived at the contact: the check concludes, exploration fallback.
        let arrived = Player {
            pos: Vec3::new(400.0, 300.0, 0.0),
            ..me()
        };
        assert!(
            s.choose(&arrived, None, None, &[], &profile(), 1.5, &open())
                .is_none()
        );
        assert_eq!(s.intent(), "explore");
    }

    #[test]
    fn weak_trivial_pickups_lose_to_exploration() {
        let mut s = Strategy::default();
        let mut m = me();
        m.health = 100.0;
        m.armor = 99.0; // nearly full: battery is worth almost nothing
        m.longjump = true;
        let items = [item(2, "item_battery", Vec3::new(3000.0, 0.0, 0.0), true)];
        assert!(
            s.choose(&m, None, None, &items, &profile(), 1.0, &open())
                .is_none(),
            "a far, near-useless pickup must not beat the exploration fallback"
        );
        assert_eq!(s.intent(), "explore");
    }

    #[test]
    fn hysteresis_keeps_close_reward_until_clearly_better_or_gone() {
        let mut s = Strategy::default();
        let mut m = me();
        let a = item(1, "weapon_gauss", Vec3::new(200.0, 0.0, 0.0), true);
        let b = item(2, "weapon_gauss", Vec3::new(300.0, 0.0, 0.0), true);
        // A is marginally better; it is picked first.
        s.choose(
            &m,
            None,
            None,
            &[a.clone(), b.clone()],
            &profile(),
            1.0,
            &open(),
        );
        assert_eq!(s.goal, Some(a.pos));
        // Stand near B: B's score rises only slightly within the hysteresis
        // margin and the commit window still holds -> keep A.
        m.pos = Vec3::new(290.0, 0.0, 0.0);
        s.choose(
            &m,
            None,
            None,
            &[a.clone(), b.clone()],
            &profile(),
            1.5,
            &open(),
        );
        assert_eq!(
            s.goal,
            Some(a.pos),
            "near-tied rival must not flip the goal"
        );
        // A disappears (seen taken in LOS): the goal is interrupted at once.
        let a_gone = item(1, "weapon_gauss", a.pos, false);
        let dest = s
            .choose(
                &m,
                None,
                None,
                &[a_gone, b.clone()],
                &profile(),
                2.0,
                &open(),
            )
            .unwrap();
        assert_eq!(dest, b.pos, "disappearance interrupts the commitment");
    }

    #[test]
    fn clearly_better_reward_interrupts_the_commitment() {
        let mut s = Strategy::default();
        let mut m = me();
        // A chosen from afar; B is much farther at first.
        let a = item(1, "weapon_gauss", Vec3::new(1200.0, 0.0, 0.0), true);
        let b = item(2, "weapon_gauss", Vec3::new(2000.0, 0.0, 0.0), true);
        s.choose(
            &m,
            None,
            None,
            &[a.clone(), b.clone()],
            &profile(),
            1.0,
            &open(),
        );
        assert_eq!(s.goal, Some(a.pos));
        // Walk right up to B: its score jumps far beyond the hysteresis
        // margin, so the much better opportunity interrupts immediately.
        m.pos = Vec3::new(1990.0, 0.0, 0.0);
        let dest = s
            .choose(
                &m,
                None,
                None,
                &[a.clone(), b.clone()],
                &profile(),
                1.5,
                &open(),
            )
            .unwrap();
        assert_eq!(dest, b.pos, "a clearly better reward must interrupt");
    }

    #[test]
    fn visible_threat_interrupts_even_a_committed_trip() {
        let mut s = Strategy::default();
        let mut m = me();
        m.weapons = 1 << GAUSS_BIT;
        m.ammo[GAUSS_AMMO_SLOT] = 50;
        m.health = 80.0; // hurt enough to want the nearby medkit
        m.armor = 100.0;
        m.longjump = true;
        let kit = item(3, "item_healthkit", Vec3::new(-300.0, 0.0, 0.0), true);
        s.choose(&m, None, None, &[kit.clone()], &profile(), 1.0, &open());
        assert_eq!(s.purpose, Some(Purpose::Item(3)));
        // Threat appears mid-trip: fight interrupts (urgent beats hysteresis).
        let e = enemy_at(Vec3::new(700.0, 0.0, 0.0));
        let dest = s
            .choose(&m, Some(&e), None, &[kit], &profile(), 1.5, &open())
            .unwrap();
        assert_eq!(s.purpose, Some(Purpose::Combat));
        assert!(dest.distance(m.pos) < 700.0, "repositioned for the fight");
    }

    #[test]
    fn profiles_differ_in_tactical_weights() {
        let base = weights(&profile());
        let grok = weights(&named("Grok 4.1"));
        let codex = weights(&named("GPT-5.2-Codex"));
        let claude = weights(&named("Claude Opus 4.5"));
        let deep = weights(&named("DeepSeek R1"));
        assert!(grok.hunt > base.hunt, "Grok hunts");
        assert!(grok.fight > base.fight);
        assert!(codex.gear > base.gear, "Codex gears up");
        assert!(claude.learned > base.learned, "Claude values position");
        assert!(claude.fight > base.fight);
        assert!(deep.learned > claude.learned, "DeepSeek over-indexes traps");
        assert!(profile_brave(&named("Grok 4.1")));
        assert!(!profile_brave(&profile()));
    }

    #[test]
    fn grok_risks_low_armor_while_codex_gears_up() {
        let items = [item(2, "item_battery", Vec3::new(300.0, 0.0, 0.0), true)];
        let mut m = me();
        m.health = 100.0;
        m.armor = 20.0;
        let mut codex_s = Strategy::default();
        assert!(
            codex_s
                .choose(
                    &m,
                    None,
                    None,
                    &items,
                    &named("GPT-5.2-Codex"),
                    1.0,
                    &open()
                )
                .is_some(),
            "Codex fetches armor early"
        );
        let mut grok_s = Strategy::default();
        assert!(
            grok_s
                .choose(&m, None, None, &items, &named("Grok 4.1"), 1.0, &open())
                .is_none(),
            "Grok hunts on with low armor instead"
        );
        // Deep armor deficit pulls even Grok back to a battery.
        m.armor = 10.0;
        assert!(
            grok_s
                .choose(&m, None, None, &items, &named("Grok 4.1"), 1.0, &open())
                .is_some()
        );
    }

    #[test]
    fn learned_vantage_competes_when_experience_knows_a_site() {
        let mut s = Strategy::default();
        let m = Player {
            health: 100.0,
            armor: 100.0,
            longjump: true,
            weapons: 1 << GAUSS_BIT,
            ammo: {
                let mut a = [0; 32];
                a[GAUSS_AMMO_SLOT] = 50;
                a
            },
            ..me()
        };
        // Watch fights from a spot: the experience model learns a site.
        let e = enemy_at(Vec3::new(500.0, 0.0, 0.0));
        for t in [1.0, 2.0, 3.0, 4.0] {
            let _ = s.choose(&m, Some(&e), None, &[], &profile(), t, &open());
        }
        // If the model has a confident site, the bot may take it over pure
        // exploration; otherwise exploration fallback applies.
        match s.choose(&m, None, None, &[], &profile(), 5.0, &open()) {
            Some(_) => assert_eq!(s.intent(), "position", "learned site competes"),
            None => assert_eq!(s.intent(), "explore"),
        }
    }

    /// Geometry whose every ray lands on walkable lower ground 800u out:
    /// a balcony-style perch with real overlook targets below.
    struct PerchGeo;
    impl Geometry for PerchGeo {
        fn trace(&self, from: Vec3, to: Vec3) -> Trace {
            let f = if to.z < -192.0 {
                (from.z + 192.0) / (from.z - to.z)
            } else {
                1.0
            };
            Trace {
                fraction: f,
                end: from.lerp(to, f),
                normal: Vec3::Z,
                ..Default::default()
            }
        }
        fn hull(&self, _from: Vec3, to: Vec3, _duck: bool) -> Trace {
            let mut t = Trace::default();
            t.end = to;
            t.fraction = 1.0;
            t
        }
        fn hazardous(&self, _point: Vec3) -> bool {
            false
        }
    }

    fn perch_bot() -> Player {
        Player {
            health: 100.0,
            armor: 100.0,
            weapons: 1 << GAUSS_BIT,
            ammo: {
                let mut a = [0; 32];
                a[GAUSS_AMMO_SLOT] = 50;
                a
            },
            ..me()
        }
    }

    #[test]
    fn watch_alternates_only_during_an_active_hold() {
        let mut s = Strategy::default();
        let a = Vec3::new(1.0, 0.0, 0.0);
        let b = Vec3::new(0.0, 1.0, 0.0);
        s.watch_spots = Some([a, b]);
        assert!(s.watch(0.0).is_none(), "no hold, no watch");
        s.purpose = Some(Purpose::Learned);
        s.commit_until = 8.0;
        assert_eq!(s.watch(1.0), Some(a), "first watch target");
        assert_eq!(s.watch(4.5), Some(b), "alternates to the second target");
        assert!(s.watch(8.5).is_none(), "hold expired: no watch");
        s.commit_until = 8.0;
        s.purpose = Some(Purpose::Combat);
        assert!(s.watch(1.0).is_none(), "watch only during a position hold");
    }

    #[test]
    fn holds_good_overlook_on_first_visit_bounded_then_rotates() {
        let mut s = Strategy::default();
        let m = perch_bot();
        let dest = s
            .choose(&m, None, None, &[], &profile(), 1.0, &PerchGeo)
            .unwrap();
        assert_eq!(dest, m.pos, "first visit: holds the current good overlook");
        assert_eq!(s.intent(), "position");
        assert_eq!(s.commit_until, 1.0 + WATCH_COMMIT, "hold is bounded 6-10s");
        // Rival rescored during the window: the hold keeps its seat.
        let rival = [item(2, "item_battery", Vec3::new(300.0, 100.0, 0.0), true)];
        assert_eq!(
            s.choose(&m, None, None, &rival, &profile(), 2.0, &PerchGeo)
                .unwrap(),
            m.pos,
            "committed hold survives rescoring"
        );
        // Wounded: a heal need bypasses the hold immediately.
        let mut hurt = perch_bot();
        hurt.health = 50.0;
        assert!(
            s.choose(&hurt, None, None, &[], &profile(), 3.0, &PerchGeo)
                .is_none(),
            "heal need releases the hold"
        );
        assert_ne!(s.purpose, Some(Purpose::Learned));

        // Fresh hold, then a threat: combat bypasses at once.
        let mut s2 = Strategy::default();
        let _ = s2.choose(&m, None, None, &[], &profile(), 10.0, &PerchGeo);
        assert_eq!(s2.purpose, Some(Purpose::Learned));
        let e = enemy_at(Vec3::new(700.0, 0.0, 0.0));
        let _ = s2.choose(&m, Some(&e), None, &[], &profile(), 11.0, &PerchGeo);
        assert_eq!(
            s2.purpose,
            Some(Purpose::Combat),
            "threat bypasses the hold"
        );
        assert_ne!(s2.intent(), "position", "combat never freezes");

        // Hold runs out its window at the perch: rotate away, cooldown set.
        let mut s3 = Strategy::default();
        let _ = s3.choose(&m, None, None, &[], &profile(), 20.0, &PerchGeo);
        assert_eq!(s3.goal, Some(m.pos));
        assert!(
            s3.choose(
                &m,
                None,
                None,
                &[],
                &profile(),
                20.0 + WATCH_COMMIT + 0.5,
                &PerchGeo
            )
            .is_none(),
            "after the bounded window the bot rotates instead of re-camping"
        );
        assert!(s3.recamp.is_some(), "vacated perch enters the cooldown");
        assert_eq!(s3.intent(), "explore", "normal exploration resumes");
        assert!(
            s3.choose(&m, None, None, &[], &profile(), 29.0, &PerchGeo)
                .is_none(),
            "same perch stays blocked during the cooldown"
        );
        // A different spot far from the vacated perch can be held again.
        let away = Player {
            pos: Vec3::new(0.0, 200.0, 0.0),
            eye: Vec3::new(0.0, 200.0, 32.0),
            ..perch_bot()
        };
        assert_eq!(
            s3.choose(&away, None, None, &[], &profile(), 30.0, &PerchGeo)
                .unwrap(),
            away.pos,
            "another good overlook may be held"
        );
    }

    /// Park the bot at one spot over `[from, to]` so the bounded sample
    /// window fills while every position stays local.
    fn run_local(s: &mut Strategy, m: &Player, from: f32, to: f32, geo: &impl Geometry) {
        let mut t = from;
        while t <= to {
            let _ = s.choose(m, None, None, &[], &profile(), t, geo);
            t += 0.41;
        }
    }

    #[test]
    fn room_loop_of_repeated_perch_holds_triggers_committed_rotate() {
        let mut s = Strategy::default();
        let m = perch_bot();
        // First visit holds the overlook (the normal bounded 8s perch).
        assert_eq!(
            s.choose(&m, None, None, &[], &profile(), 1.0, &PerchGeo)
                .unwrap(),
            m.pos
        );
        assert_eq!(s.intent(), "position");
        run_local(&mut s, &m, 1.5, 45.0, &PerchGeo);
        assert!(
            s.rotate.is_some(),
            "a room of repeated perch holds must be detected from sampled history"
        );
        // From detection on, every tick is a committed rotate: no new perch
        // in the loop room, exploration fallback only.
        let mut t = 25.0;
        while t <= 45.0 {
            assert!(
                s.choose(&m, None, None, &[], &profile(), t, &PerchGeo)
                    .is_none(),
                "t={t}: the loop room must not re-magnetize during the rotate"
            );
            assert_eq!(s.intent(), "explore");
            t += 0.41;
        }
    }

    #[test]
    fn committed_rotate_breaks_room_magnetism_until_reentry_cooldown_passes() {
        let mut s = Strategy::default();
        let mut m = perch_bot();
        run_local(&mut s, &m, 1.0, 22.0, &open());
        assert!(
            s.rotate.is_some(),
            "prolonged local confinement is detected"
        );
        let (_, until, reentry) = s.rotate.unwrap();
        assert!(until > 21.0 && reentry > until);

        // Far from the loop room the rotate does not strand the bot: a
        // wanted battery in another district is taken.
        m.pos = Vec3::new(2400.0, 0.0, 0.0);
        m.armor = 20.0;
        let far = [
            item(40, "item_battery", Vec3::ZERO, true),
            item(41, "item_battery", Vec3::new(3000.0, 0.0, 0.0), true),
        ];
        assert_eq!(
            s.choose(&m, None, None, &far, &profile(), 22.0, &open())
                .unwrap(),
            Vec3::new(3000.0, 0.0, 0.0),
            "the bot patrols to another district instead of the loop room"
        );

        // Back near the room within the re-entry block: its loot cannot pull.
        m.pos = Vec3::new(50.0, 0.0, 0.0);
        let home = [item(40, "item_battery", Vec3::ZERO, true)];
        assert!(
            s.choose(&m, None, None, &home, &profile(), 50.0, &open())
                .is_none(),
            "no bounce-back into the room right after the rotate"
        );

        // Cooldown over: the same spot is eligible again.
        assert!(
            s.choose(&m, None, None, &home, &profile(), reentry + 1.0, &open())
                .is_some()
        );
    }

    #[test]
    fn rotate_yields_to_real_threats_and_urgent_needs_only() {
        let mut s = Strategy::default();
        let mut m = perch_bot();
        run_local(&mut s, &m, 100.0, 122.0, &open());
        assert!(s.rotate.is_some());

        // Urgent heal interrupts even inside the loop room.
        m.health = 30.0;
        let kit = [item(50, "item_healthkit", Vec3::new(150.0, 0.0, 0.0), true)];
        assert_eq!(
            s.choose(&m, None, None, &kit, &profile(), 125.0, &open())
                .unwrap(),
            Vec3::new(150.0, 0.0, 0.0)
        );
        assert_eq!(s.intent(), "heal");

        // Visible combat interrupts.
        m.health = 100.0;
        let e = enemy_at(Vec3::new(700.0, 0.0, 0.0));
        let _ = s.choose(&m, Some(&e), None, &[], &profile(), 130.0, &open());
        assert_eq!(s.purpose, Some(Purpose::Combat));
        assert_ne!(s.intent(), "explore");

        // Urgent gear (a dry gauss) interrupts even inside the loop room.
        m.weapons = (1 << GAUSS_BIT) | (1 << 1);
        m.ammo[GAUSS_AMMO_SLOT] = 0;
        let clip = [item(51, "ammo_gaussclip", Vec3::new(200.0, 0.0, 0.0), true)];
        assert_eq!(
            s.choose(&m, None, None, &clip, &profile(), 135.0, &open())
                .unwrap(),
            Vec3::new(200.0, 0.0, 0.0)
        );

        // A fresh contact elsewhere is followed.
        m.ammo[GAUSS_AMMO_SLOT] = 50;
        assert_eq!(
            s.choose(
                &m,
                None,
                Some(Vec3::new(2000.0, 500.0, 0.0)),
                &[],
                &profile(),
                140.0,
                &open()
            )
            .unwrap(),
            Vec3::new(2000.0, 500.0, 0.0)
        );
        assert_eq!(s.intent(), "hunt");
        // The committed hunt keeps running while its approach budget lasts.
        assert_eq!(
            s.choose(&m, None, None, &[], &profile(), 145.0, &open())
                .unwrap(),
            Vec3::new(2000.0, 500.0, 0.0)
        );

        // The hunt budget expires and concludes; the room stays blocked.
        assert!(
            s.choose(&m, None, None, &[], &profile(), 153.0, &open())
                .is_none()
        );

        // Ordinary loot in the loop room (wanted but not urgent) is ignored.
        m.ammo[GAUSS_AMMO_SLOT] = 10;
        let clip2 = [item(52, "ammo_gaussclip", Vec3::new(200.0, 0.0, 0.0), true)];
        assert!(
            s.choose(&m, None, None, &clip2, &profile(), 154.0, &open())
                .is_none(),
            "non-urgent room loot must not beat the committed rotate"
        );

        // A contact inside the room does not re-magnetize during the rotate…
        assert!(
            s.choose(
                &m,
                None,
                Some(Vec3::new(100.0, 0.0, 0.0)),
                &[],
                &profile(),
                154.5,
                &open()
            )
            .is_none()
        );
        // …but is investigated once the rotate has expired.
        assert!(
            s.choose(
                &m,
                None,
                Some(Vec3::new(100.0, 0.0, 0.0)),
                &[],
                &profile(),
                157.0,
                &open()
            )
            .is_some(),
            "after the rotate the fresh contact is credible again"
        );
        assert_eq!(s.intent(), "hunt");
    }

    fn armed() -> Player {
        Player {
            health: 100.0,
            armor: 100.0,
            longjump: true,
            weapons: 1 << GAUSS_BIT,
            ammo: {
                let mut a = [0; 32];
                a[GAUSS_AMMO_SLOT] = 50;
                a
            },
            ..me()
        }
    }

    #[test]
    fn armed_hunt_keeps_advancing_through_rescoring_then_times_out() {
        let mut s = Strategy::default();
        let m = armed();
        let search = Vec3::new(400.0, 300.0, 0.0);
        assert_eq!(
            s.choose(&m, None, Some(search), &[], &profile(), 1.0, &open())
                .unwrap(),
            search
        );
        // Past the commit window: a worthwhile weapon behind the bot must
        // not reverse the march into the likely fight.
        let loot = [item(2, "weapon_9mmAR", Vec3::new(-300.0, 0.0, 0.0), true)];
        assert_eq!(
            s.choose(&m, None, Some(search), &loot, &profile(), 10.0, &open())
                .unwrap(),
            search,
            "ordinary loot must not pull an armed hunter back"
        );
        assert_eq!(s.intent(), "hunt");
        // Budget spent: the check concludes and the same contact is not
        // re-investigated (no blind reset of the checked memory).
        let arrived = Player {
            pos: search,
            ..armed()
        };
        assert!(
            s.choose(&arrived, None, Some(search), &[], &profile(), 14.0, &open())
                .is_none(),
            "a checked contact must not restart the investigation"
        );
        // Investigation over: the same loot attracts again.
        assert_eq!(
            s.choose(&m, None, None, &loot, &profile(), 14.5, &open())
                .unwrap(),
            loot[0].pos
        );
    }

    #[test]
    fn armed_hunt_yields_to_urgent_heal_and_visible_threat() {
        let mut s = Strategy::default();
        let search = Vec3::new(400.0, 0.0, 0.0);
        // Urgent health wins over the march.
        let mut hurt = armed();
        hurt.health = 30.0;
        let kit = [item(3, "item_healthkit", Vec3::new(-400.0, 0.0, 0.0), true)];
        assert_eq!(
            s.choose(&hurt, None, Some(search), &kit, &profile(), 1.0, &open())
                .unwrap(),
            Vec3::new(-400.0, 0.0, 0.0)
        );
        assert_eq!(s.intent(), "heal");
        // Urgent gear (a dry gauss) wins too.
        let mut dry = armed();
        dry.ammo[GAUSS_AMMO_SLOT] = 2;
        let clip = [item(4, "ammo_gaussclip", Vec3::new(-200.0, 0.0, 0.0), true)];
        assert_eq!(
            s.choose(&dry, None, Some(search), &clip, &profile(), 2.0, &open())
                .unwrap(),
            Vec3::new(-200.0, 0.0, 0.0)
        );
        // A visible threat interrupts the hunt at once.
        let e = enemy_at(Vec3::new(-500.0, 0.0, 0.0));
        let dest = s
            .choose(
                &dry,
                Some(&e),
                Some(search),
                &clip,
                &profile(),
                3.0,
                &open(),
            )
            .unwrap();
        assert_eq!(s.intent(), "fight");
        assert!(dest.distance(dry.pos) < 900.0);
    }

    #[test]
    fn unarmed_bot_still_may_loot_during_a_search() {
        let mut s = Strategy::default();
        // A hurt, unarmed bot grabs a medkit even while a contact is fresh.
        let mut m = me();
        m.health = 60.0;
        let kit = [item(5, "item_healthkit", Vec3::new(-300.0, 0.0, 0.0), true)];
        let dest = s
            .choose(
                &m,
                None,
                Some(Vec3::new(400.0, 0.0, 0.0)),
                &kit,
                &profile(),
                1.0,
                &open(),
            )
            .unwrap();
        assert_eq!(
            dest,
            Vec3::new(-300.0, 0.0, 0.0),
            "no weapons: loot competes"
        );
    }
}
