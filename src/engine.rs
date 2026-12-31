//! Engine bridge to the GoldSrc server (xash3d-compatible tables).
//!
//! All raw pointer work is confined to this file. The engine/game tables are
//! captured once in [`init_engine`] / [`init_game`] and read through thin
//! accessors; the server runs on a single thread, so thread-local `Cell`s are
//! sufficient. Every public function is safe: it copies engine state into
//! owned data (no pointers or aliases escape into the rest of the crate), and
//! calls that can reenter the game DLL run under the [`BUSY`] guard so a
//! nested callback cannot drive the engine bridge again.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::ptr;

use glam::Vec3;
use xash3d_ffi::common::{
    CONTENTS_LAVA, CONTENTS_SLIME, DEAD_NO, FL_CLIENT, FL_DUCKING, FL_FAKECLIENT, FL_ONGROUND,
    FL_PROXY, FL_SPECTATOR, MOVETYPE_FLY, MSG_ALL, SOLID_NOT,
};
use xash3d_ffi::server::{
    DLL_FUNCTIONS, TraceResult, edict_t, enginefuncs_s, entvars_t, globalvars_t,
};

use crate::plugin::{hash, hurt_feedback, inventory, with_weapon};
use crate::world::{Action, Geometry, Item, Player, Profile, Trace};

/// SayText on-the-wire budget: 1 sender byte + name/message/newline + NUL.
const SAYTEXT_BUDGET: usize = 192;

/// Layout assertions against real HLSDK headers (i686). Xash's enginefuncs
/// may grow past the GoldSrc 632 bytes, so only offsets and a lower bound
/// are pinned there.
#[cfg(all(target_arch = "x86", target_pointer_width = "32"))]
mod layout_asserts {
    use super::*;
    use std::mem::{offset_of, size_of};

    const _: () = assert!(size_of::<globalvars_t>() == 172);
    const _: () = assert!(offset_of!(globalvars_t, maxClients) == 144);
    const _: () = assert!(offset_of!(globalvars_t, pStringBase) == 152);

    const _: () = assert!(size_of::<edict_t>() == 804);
    const _: () = assert!(offset_of!(edict_t, v) == 128);

    const _: () = assert!(size_of::<entvars_t>() == 676);
    const _: () = assert!(offset_of!(entvars_t, health) == 352);

    const _: () = assert!(size_of::<TraceResult>() == 56);
    const _: () = assert!(offset_of!(TraceResult, pHit) == 48);

    const _: () = assert!(offset_of!(enginefuncs_s, pfnTraceLine) == 124);
    const _: () = assert!(offset_of!(enginefuncs_s, pfnIndexOfEdict) == 284);
    const _: () = assert!(offset_of!(enginefuncs_s, pfnRunPlayerMove) == 416);
    const _: () = assert!(offset_of!(enginefuncs_s, pfnAddServerCommand) == 560);
    const _: () = assert!(offset_of!(enginefuncs_s, pfnGetPlayerStats) == 556);
    const _: () = assert!(size_of::<enginefuncs_s>() >= 632);
    // Prefix copy through pfnAddServerCommand inclusive: 560 + 4.
    const _: () = assert!(EF_PREFIX == 564);

    const _: () = assert!(size_of::<DLL_FUNCTIONS>() == 200);
    const _: () = assert!(offset_of!(DLL_FUNCTIONS, pfnStartFrame) == 100);
}
/// Bytes of `enginefuncs_s` copied at init: the whole table through
/// `pfnAddServerCommand` inclusive. Every field is a function pointer, so
/// prefix length is `offset_of!(..pfnAddServerCommand) + pointer size`.
const EF_PREFIX: usize =
    std::mem::offset_of!(enginefuncs_s, pfnAddServerCommand) + std::mem::size_of::<*mut c_void>();
const EF_SIZE: usize = std::mem::size_of::<enginefuncs_s>();
// pfnGetPlayerStats (real ping) must stay inside the copied prefix: 556 < 564.
const _: () = assert!(std::mem::offset_of!(enginefuncs_s, pfnGetPlayerStats) < EF_PREFIX);

/// HLSDK spawnflag 256 shared by doors and buttons: `SF_DOOR_USE_ONLY`
/// ("door must be opened by player's use button") and, misnamed,
/// `SF_BUTTON_TOUCH_ONLY` (a touch button that *also* fires on use) — the
/// use-capable variant of the brush in either case.
const BRUSH_USE_ONLY: i32 = 256;

/// HLSDK trigger_hurt spawnflags that change hazard judgment for a bot.
const TRAP_NO_CLIENTS: i32 = 8; // hurts monsters only, never players

/// Standing GoldSrc player hull: 32×32×72, origin at the center.
/// Ducking is smaller, so testing standing is conservative.
const HULL_HALF: Vec3 = Vec3::new(16.0, 16.0, 36.0);

/// A cached trigger_hurt: entity index plus its BSP-model AABB, refreshed
/// once per map so queries never scan the world.
struct Trap {
    idx: i32,
    serial: i32,
    min: Vec3,
    max: Vec3,
}

thread_local! {
    static TRAPS: RefCell<Vec<Trap>> = const { RefCell::new(Vec::new()) };
}

/// Recaches trigger_hurt volumes. Called at server activation, before any bot query.
pub(crate) fn refresh_traps() {
    let mut out = Vec::new();
    if ready() {
        for idx in max_clients() + 1..gp().maxEntities {
            let e = pe(idx);
            if is_free(e) {
                continue;
            }
            // SAFETY: non-free edict from PEntityOfEntIndex; entvars read-only.
            let v: &entvars_t = unsafe { &(*e).v };
            let raw = eng!(pfnSzFromIndex(v.classname));
            if raw.is_null() {
                continue;
            }
            // SAFETY: engine string base entries are stable NUL-terminated.
            if unsafe { CStr::from_ptr(raw) }.to_bytes() == b"trigger_hurt" {
                out.push(Trap {
                    idx,
                    // SAFETY: the live edict was checked above.
                    serial: unsafe { (*e).serialnumber },
                    min: v.absmin,
                    max: v.absmax,
                });
            }
        }
    }
    TRAPS.with(|t| *t.borrow_mut() = out);
}

/// Live judgment from entvars: disabled (SOLID_NOT, incl. Start Off toggles),
/// healing (negative dmg) and monsters-only triggers never hurt a bot.
fn trap_hurts(solid: i32, dmg: f32, spawnflags: i32) -> bool {
    solid != SOLID_NOT && dmg > 0.0 && spawnflags & TRAP_NO_CLIENTS == 0
}

/// Standing-player AABB vs trigger AABB overlap.
fn hull_overlaps_aabb(min: Vec3, max: Vec3, center: Vec3) -> bool {
    let (lo, hi) = (center - HULL_HALF, center + HULL_HALF);
    lo.x <= max.x
        && hi.x >= min.x
        && lo.y <= max.y
        && hi.y >= min.y
        && lo.z <= max.z
        && hi.z >= min.z
}

/// Exact segment vs AABB (slab test). Tolerates degenerate directions
/// (point queries, near-parallel rays through 1-unit-thick slabs).
fn segment_hits_aabb(from: Vec3, to: Vec3, min: Vec3, max: Vec3) -> bool {
    let mut tmin = 0.0_f32;
    let mut tmax = 1.0_f32;
    for axis in 0..3 {
        let d = to[axis] - from[axis];
        let (lo, hi) = (min[axis] - from[axis], max[axis] - from[axis]);
        if d.abs() < f32::EPSILON {
            if lo > 0.0 || hi < 0.0 {
                return false;
            }
        } else {
            let (mut t1, mut t2) = (lo / d, hi / d);
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return false;
            }
        }
    }
    tmin <= tmax
}

/// Live entvars of a cached trap; dead entities drop out of queries.
fn trap_active(trap: &Trap) -> bool {
    let e = pe(trap.idx);
    if is_free(e) {
        return false;
    }
    // SAFETY: read-only entvars of a live edict.
    let v: &entvars_t = unsafe { &(*e).v };
    // SAFETY: the slot is live, but may have been reused since activation.
    unsafe { (*e).serialnumber == trap.serial && trap_hurts(v.solid, v.dmg, v.spawnflags) }
}

/// Any active cached trap overlapping a standing player hull at `center`.
fn trap_hazardous(center: Vec3) -> bool {
    TRAPS.with(|t| {
        t.borrow()
            .iter()
            .any(|trap| hull_overlaps_aabb(trap.min, trap.max, center) && trap_active(trap))
    })
}

/// Any active cached trap crossed by the segment.
fn segment_hits_traps(from: Vec3, to: Vec3) -> bool {
    TRAPS.with(|t| {
        t.borrow().iter().any(|trap| {
            segment_hits_aabb(from, to, trap.min - HULL_HALF, trap.max + HULL_HALF)
                && trap_active(trap)
        })
    })
}

/// Liquid (lava/slime) judgment along a sample point. HLDM player origins are
/// body centers: check the waist and the standing feet so shallow pools that
/// only reach below center still register.
fn liquid_at(p: Vec3) -> bool {
    for z in [0.0, -36.0] {
        let q = Vec3::new(p.x, p.y, p.z + z);
        let c = eng!(pfnPointContents(&q as *const Vec3 as *const f32));
        if c == CONTENTS_SLIME || c == CONTENTS_LAVA {
            return true;
        }
    }
    false
}

/// Our owned copy of the table prefix, viewed as the enginefuncs struct.
fn ef() -> &'static enginefuncs_s {
    EFBUF.with(|b| unsafe { &*(b.as_ptr() as *const enginefuncs_s) })
}

#[derive(Clone, Copy)]
struct Ptrs {
    ef: *mut enginefuncs_s,
    gp: *mut globalvars_t,
    dll: *mut DLL_FUNCTIONS,
    plid: *mut c_void,
    call: Option<unsafe extern "C" fn(*mut c_void, *const c_char, *mut entvars_t) -> c_int>,
}

const NULL_PTRS: Ptrs = Ptrs {
    ef: ptr::null_mut(),
    gp: ptr::null_mut(),
    dll: ptr::null_mut(),
    plid: ptr::null_mut(),
    call: None,
};

thread_local! {
    /// Private copy of the engine table prefix. Metamod's GiveFnptrsToDll can
    /// hand out a temporary enginefuncs table, so we copy everything through
    /// `pfnAddServerCommand` (inclusive) into storage we own; the tail stays
    /// zeroed and any use of a tail function aborts loudly.
    static EFBUF: Cell<[u8; EF_SIZE]> = const { Cell::new([0; EF_SIZE]) };
    static P: Cell<Ptrs> = const { Cell::new(NULL_PTRS) };
    /// True while we are inside a call that can reenter our own hooks
    /// (game DLL callbacks, `ServerExecute`). Reentrant entry fails loudly
    /// instead of corrupting state.
    static BUSY: Cell<bool> = const { Cell::new(false) };
    static USERMSG: RefCell<HashMap<String, c_int>> = RefCell::new(HashMap::new());
    /// Weapon selection last applied per slot with the active weapon the
    /// game reported at that time, so a steady selection does not spam
    /// client commands every frame, yet a new pickup re-triggers it.
    static SELECTED: RefCell<HashMap<i32, (&'static str, u8)>> = RefCell::new(HashMap::new());
    /// Exact `(edict index, userid)` identity of every fake client we created
    /// via [`spawn`], indexed by slot. HL can clear FL_FAKECLIENT behind our
    /// back (seen on respawn), so `players()` restores the flag strictly for
    /// slots bound here; anything unbound is never treated as ours.
    static OWNED: RefCell<[Option<i32>; 33]> = const { RefCell::new([None; 33]) };
}

/// Records the identity of a fake client we just created. `slot` is the
/// 1-based edict index HL handed us, `userid` the engine-assigned id.
fn bind_client(slot: i32, userid: i32) {
    if (1..33).contains(&slot) {
        OWNED.with(|o| o.borrow_mut()[slot as usize] = Some(userid));
    }
}

/// Forgets a slot's binding (disconnect, lost identity). Also drops the
/// cached weapon selection so a reused slot never inherits it.
pub fn forget_client(slot: i32) {
    if (1..33).contains(&slot) {
        OWNED.with(|o| o.borrow_mut()[slot as usize] = None);
    }
    SELECTED.with(|m| m.borrow_mut().remove(&slot));
}

/// Forgets every binding: level change / plugin init.
pub fn reset_clients() {
    OWNED.with(|o| o.borrow_mut().fill(None));
    SELECTED.with(|m| m.borrow_mut().clear());
}

/// True when `slot` holds the fake client we created with exactly this
/// userid (slot cannot be reused for another identity without mismatching).
fn owns(slot: i32, userid: i32) -> bool {
    slot > 0 && slot < 33 && OWNED.with(|o| o.borrow()[slot as usize]) == Some(userid)
}

#[inline]
fn p() -> Ptrs {
    P.with(|r| r.get())
}

#[inline]
fn ready() -> bool {
    let p = p();
    !p.ef.is_null() && !p.gp.is_null()
}

/// Guards a reentrancy-capable call; returns `false` if already entered.
#[inline]
fn enter() -> bool {
    BUSY.with(|b| {
        if b.get() {
            false
        } else {
            b.set(true);
            true
        }
    })
}

#[inline]
fn leave() {
    BUSY.with(|b| b.set(false));
}

// ---- table accessors -------------------------------------------------------
// SAFETY: the tables live for the whole server process and are single-threaded;
// callers only run after `ready()`.

fn gp() -> &'static globalvars_t {
    unsafe { &*p().gp }
}

fn dll() -> &'static DLL_FUNCTIONS {
    let d = p().dll;
    assert!(!d.is_null(), "paravibe: game DLL table not initialized");
    unsafe { &*d }
}

/// Null-checked engine function call on our copied table prefix; `$field`
/// is the full SDK name (`pfnTraceLine`, ...): `expect` gives a clear abort
/// if the server lacks a function GoldSrc always supplies (or if a
/// prefix-truncated tail function is touched).
macro_rules! eng {
    ($field:ident($($arg:expr),* $(,)?) ) => {{
        let f = ef().$field;
        let f = f.expect(concat!("paravibe: engine table missing ", stringify!($field)));
        unsafe { f($($arg),*) }
    }};
}

use eng;

fn cstr(s: &str) -> CString {
    CString::new(s.replace('\0', " ")).expect("paravibe: interior NUL in string")
}

/// Copies an engine string (`*const c_char`) into owned UTF-8.
fn owned(s: *const c_char) -> String {
    if s.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
}

/// Resolves an entvars string index through the engine's string base.
fn str_from_index(i: c_int) -> String {
    owned(eng!(pfnSzFromIndex(i)))
}

/// Edict for a 1-based entity index; `null` when out of range or not spawned.
fn pe(index: i32) -> *mut edict_t {
    if index < 1 || index >= gp().maxEntities {
        return ptr::null_mut();
    }
    eng!(pfnPEntityOfEntIndex(index))
}

/// Free edicts are skipped by every scan.
#[inline]
fn is_free(e: *mut edict_t) -> bool {
    e.is_null() || unsafe { (*e).free } != 0
}

// ---- public API ------------------------------------------------------------

/// Stores the engine tables. Called from the plugin's GetEngineAPI.
///
/// # Safety
/// `f` must be the engine-provided enginefuncs table (its prefix is copied
/// into plugin-owned storage because Metamod may pass a temporary);
/// `g` must be the persistent globalvars table, which stays referenced.
pub unsafe fn init_engine(f: *mut enginefuncs_s, g: *mut globalvars_t) {
    assert!(!f.is_null() && !g.is_null(), "paravibe: null engine tables");
    // SAFETY: `f` points at a full enginefuncs_s; we copy only the prefix
    // GoldSrc/metamod guarantee to fill, per the GiveFnptrsToDll contract.
    let mut buf = [0u8; EF_SIZE];
    unsafe { std::ptr::copy_nonoverlapping(f as *const u8, buf.as_mut_ptr(), EF_PREFIX) };
    EFBUF.with(|b| b.set(buf));
    let ef = ef() as *const enginefuncs_s as *mut enginefuncs_s;
    P.with(|r| {
        r.set(Ptrs {
            ef,
            gp: g,
            ..NULL_PTRS
        })
    });
}

/// Stores the game DLL table and the metamod `CallGameEntity` thunk.
/// Also resets per-map state (message ids, applied selections).
///
/// # Safety
/// `dll` must be the game DLL function table (referenced as-is: metamod keeps
/// it valid); `call` the metamod CALL_GAME_ENTITY entry point keyed by
/// `plid` (either may be null only for a non-metamod load, which disables
/// bot spawning).
pub unsafe fn init_game(
    dll: *mut DLL_FUNCTIONS,
    call: unsafe extern "C" fn(*mut c_void, *const c_char, *mut entvars_t) -> c_int,
    plid: *mut c_void,
) {
    P.with(|r| {
        r.set(Ptrs {
            dll,
            plid,
            call: Some(call),
            ..p()
        })
    });
    USERMSG.with(|m| m.borrow_mut().clear());
    reset_clients();
}

pub fn time() -> f32 {
    if ready() { gp().time } else { 0.0 }
}

pub fn max_clients() -> i32 {
    if ready() { gp().maxClients } else { 0 }
}

pub fn map_name() -> String {
    if ready() {
        str_from_index(gp().mapname)
    } else {
        String::new()
    }
}

/// Snapshot of every connected player slot, weapons resolved through the
/// plugin's inventory view. No engine pointers are retained.
pub fn players() -> Vec<Player> {
    if !ready() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(max_clients() as usize);
    for slot in 1..=max_clients() {
        let e = pe(slot);
        if is_free(e) {
            continue;
        }
        // SAFETY: non-free edict from PEntityOfEntIndex; entvars read-only.
        let v: &entvars_t = unsafe { &(*e).v };
        // Only real clients: excludes world/monster/misc edicts. A
        // flagged observer still carries FL_CLIENT, but keep FL_SPECTATOR
        // here so its slot stays visible to the bot budget either way.
        if v.flags & (FL_CLIENT | FL_FAKECLIENT | FL_PROXY | FL_SPECTATOR) == 0 {
            continue;
        }
        // Kicked/disconnected clients keep their slot edict and FL_ flags
        // until the slot is reused, but the engine no longer matches them to
        // a client (userid becomes -1), mirroring HLDS `status`.
        let userid = eng!(pfnGetPlayerUserId(e));
        if userid <= 0 {
            continue;
        }
        // HL sometimes clears FL_FAKECLIENT on a live bot; restore it, but
        // strictly for a slot we created whose userid still matches. The
        // flag write goes through (*e) directly: no &v alias is held across
        // the mutation.
        if unsafe { (*e).v.flags } & FL_FAKECLIENT == 0 && owns(slot, userid) {
            unsafe {
                (*e).v.flags |= FL_FAKECLIENT;
            }
        }
        // HLDM StartObserver does not set FL_SPECTATOR: an observer is
        // flagged, or in observer mode (iuser1 > 0) while nonsolid. Do not
        // infer from death or iuser1 alone — a dead player keeps iuser1 == 0.
        let observer = is_observer(v.flags, v.iuser1, v.solid);
        let (active, clip, ammo) = inventory(slot);
        out.push(Player {
            slot,
            pos: v.origin,
            eye: v.origin + v.view_ofs,
            velocity: v.velocity,
            yaw: v.v_angle.y,
            pitch: v.v_angle.x,
            zoomed: v.fov > 0.0 && v.fov < 90.0,
            health: v.health,
            armor: v.armorvalue,
            weapons: v.weapons as u32,
            active,
            ammo,
            clip,
            longjump: has_longjump(e),
            // Observers and proxy spectators hold a slot but are not alive
            // for perception/navigation; the slot stays occupied.
            alive: v.deadflag == DEAD_NO && v.health > 0.0 && !observer && v.flags & FL_PROXY == 0,
            grounded: v.flags & FL_ONGROUND != 0,
            water: v.waterlevel,
            ladder: v.movetype == MOVETYPE_FLY, // HL sets MOVETYPE_FLY on ladders
            team: v.team,
            ducked: v.bInDuck != 0 || v.flags & FL_DUCKING != 0,
            // HLDM never writes pev->maxspeed (it stays 0, parabot reads the
            // cvar), so fall back to sv_maxspeed; a set maxspeed (per-weapon
            // mods) wins.
            max_speed: if v.maxspeed > 1.0 {
                v.maxspeed
            } else {
                eng!(pfnCVarGetFloat(cstr("sv_maxspeed").as_ptr()))
            },
            userid,
            fake: v.flags & FL_FAKECLIENT != 0,
            proxy: v.flags & FL_PROXY != 0,
            spectator: observer,
            identity: identity_key(e),
            hurt_feedback: hurt_feedback(slot) || v.dmg_take > 0.0,
        });
    }
    out
}

/// HLDM observer detection: FL_SPECTATOR, or observer mode (iuser1 > 0)
/// with a nonsolid entity. Neither condition alone (dead + nonsolid, or
/// stale iuser1 on a solid entity) counts.
fn is_observer(flags: i32, iuser1: i32, solid: i32) -> bool {
    flags & FL_SPECTATOR != 0 || (iuser1 > 0 && solid == SOLID_NOT)
}
/// HL physics key `slj` == "1" (parabot hasLongJump). No allocations: the
/// key is a C literal and the value compared in place.
fn has_longjump(e: *mut edict_t) -> bool {
    // SAFETY: engine returns a stable NUL-terminated value for the key.
    let v = eng!(pfnGetPhysicsKeyValue(e as *const _, c"slj".as_ptr()));
    !v.is_null() && unsafe { CStr::from_ptr(v) }.to_bytes() == b"1"
}

/// Real client ping in ms, straight from `pfnGetPlayerStats` (GoldSrc ABI,
/// offset 556 — inside the copied engine-table prefix, see the layout
/// asserts). `None` when the slot has no connected client. Fake clients
/// report whatever the engine itself tracks (0): no invented data.
pub fn ping_ms(slot: i32) -> Option<i32> {
    if !ready() || !(1..=max_clients()).contains(&slot) {
        return None;
    }
    let e = pe(slot);
    if is_free(e) {
        return None;
    }
    let mut ping: c_int = 0;
    let mut loss: c_int = 0;
    eng!(pfnGetPlayerStats(e, &mut ping, &mut loss));
    (ping >= 0).then_some(ping)
}

/// Stable nonzero identity hash of a client's name (FNV-1a 64 over the raw
/// name bytes; the plaintext never leaves this file). 0 = no id (no such
/// client or empty name).
#[cfg(test)]
pub fn opponent_key(slot: i32) -> u64 {
    if !ready() || !(1..=max_clients()).contains(&slot) {
        return 0;
    }
    let e = pe(slot);
    if is_free(e) {
        return 0;
    }
    identity_key(e)
}

/// FNV-1a 64 over a client's name: info-key value first (what the scoreboard
/// shows), netname string index as the rare fallback. Allocation-free on the
/// info-key path; 0 when there is no name at all.
fn identity_key(e: *mut edict_t) -> u64 {
    let buf = eng!(pfnGetInfoKeyBuffer(e));
    let v = eng!(pfnInfoKeyValue(buf as *const c_char, c"name".as_ptr()));
    let bytes = if v.is_null() {
        &[][..]
    } else {
        // SAFETY: engine info buffer values are stable NUL-terminated.
        unsafe { CStr::from_ptr(v) }.to_bytes()
    };
    if bytes.is_empty() {
        // Fallback path only: one String, hashed straight away.
        let net = str_from_index(unsafe { (*e).v.netname });
        if net.is_empty() {
            return 0;
        }
        return nonzero(hash(net.as_bytes()));
    }
    nonzero(hash(bytes))
}

/// Guarantees the nonzero contract even for the (2^-64) all-zero FNV output.
fn nonzero(h: u64) -> u64 {
    if h == 0 { 1 } else { h }
}

/// USE-key capability of a brush entity: buttons always answer the use key,
/// doors only with HLSDK `SF_DOOR_USE_ONLY` (256) — touch doors open by
/// walking into them, not by pressing use.
fn brush_usable(class: &[u8], spawnflags: i32) -> bool {
    spawnflags & BRUSH_USE_ONLY != 0 || !(class == b"func_door" || class == b"func_door_rotating")
}

/// A brush entity at rest is idle (the engine zeroes velocity/avelocity
/// exactly); anything moving is mid open/close animation and busy.
fn at_rest(velocity: Vec3, avelocity: Vec3) -> bool {
    velocity == Vec3::ZERO && avelocity == Vec3::ZERO
}

/// What engine::items lists.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Pickup,
    Charger,
    Brush,
}

/// Classnames are compared as C bytes, never materialized for non-items.
fn classify(class: &[u8]) -> Option<Kind> {
    if class.starts_with(b"weapon_")
        || class.starts_with(b"ammo_")
        || class.starts_with(b"item_")
        || class == b"weaponbox"
    {
        Some(Kind::Pickup)
    } else if class == b"func_recharge" || class == b"func_healthcharger" {
        Some(Kind::Charger)
    } else if class == b"func_button"
        || class == b"func_rot_button"
        || class == b"func_door"
        || class == b"func_door_rotating"
    {
        Some(Kind::Brush)
    } else {
        None
    }
}

/// Pickups and usable brush stations. `id` is the entity index (1-based),
/// consistent with `Trace.hit`. Classnames are compared as C bytes and only
/// materialized into `String` for actual items, never per entity.
/// Player-carried entities (`owner` set) are never listed.
pub fn items() -> Vec<Item> {
    if !ready() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for idx in max_clients() + 1..gp().maxEntities {
        let e = pe(idx);
        if is_free(e) {
            continue;
        }
        // SAFETY: non-free edict from PEntityOfEntIndex; entvars read-only.
        let v: &entvars_t = unsafe { &(*e).v };
        if !v.owner.is_null() {
            continue; // carried by someone (player or container), not a pickup
        }
        let raw = eng!(pfnSzFromIndex(v.classname));
        if raw.is_null() {
            continue;
        }
        // SAFETY: engine string base entries are stable NUL-terminated.
        let class = unsafe { CStr::from_ptr(raw) }.to_bytes();
        let Some(kind) = classify(class) else {
            continue;
        };
        // HLSDK sets pev->frame = 1 when a charger is drained (m_iJuice <= 0)
        // and frame = 0 again on recharge — frame == 0 means usable.
        let available = match kind {
            Kind::Pickup => v.solid != SOLID_NOT,
            Kind::Charger => v.solid != SOLID_NOT && v.frame == 0.0,
            Kind::Brush => brush_usable(class, v.spawnflags) && at_rest(v.velocity, v.avelocity),
        };
        // Pickups sit at origin; chargers and brush entities are BSP models:
        // their usable spot is the real BSP center (bbox midpoint).
        let pos = match kind {
            Kind::Pickup => v.origin,
            Kind::Charger | Kind::Brush => (v.absmin + v.absmax) * 0.5,
        };
        out.push(Item {
            id: idx,
            pos,
            classname: String::from_utf8_lossy(class).into_owned(),
            available,
        });
    }
    out
}

pub fn name(slot: i32) -> String {
    if !ready() {
        return String::new();
    }
    let e = pe(slot);
    if is_free(e) {
        return String::new();
    }
    let buf = eng!(pfnGetInfoKeyBuffer(e));
    let k = cstr("name");
    let v = eng!(pfnInfoKeyValue(buf as *const c_char, k.as_ptr()));
    let name = owned(v);
    if name.is_empty() {
        // SAFETY: valid edict, read-only entvars access.
        str_from_index(unsafe { (*e).v.netname })
    } else {
        name
    }
}

/// Creates a GoldSrc fake client wired to the game DLL: CreateFakeClient,
/// CALL_GAME_ENTITY "player", model/team info keys, ClientConnect,
/// ClientPutInServer, then FL_FAKECLIENT. Returns `(slot, userid)` where
/// `slot` is the real 1-based edict index (0 is the world slot).
pub fn spawn(profile: &Profile) -> Option<(i32, i32)> {
    if !ready() {
        return None;
    }
    let prs = p();
    if prs.dll.is_null() || prs.call.is_none() {
        print("paravibe: cannot spawn bots without game DLL link");
        return None;
    }
    if !enter() {
        print("paravibe: reentrant spawn ignored");
        return None;
    }
    let result = spawn_inner(profile);
    leave();
    result
}

fn spawn_inner(profile: &Profile) -> Option<(i32, i32)> {
    let name_c = cstr(&profile.name);
    let e = eng!(pfnCreateFakeClient(name_c.as_ptr()));
    if e.is_null() {
        print("paravibe: server full, cannot create bot");
        return None;
    }
    // SAFETY: fresh edict from the engine; fields below are ours to touch
    // before the game DLL knows about it (mirrors parabot BotCreate).
    if unsafe { !(*e).pvPrivateData.is_null() } {
        eng!(pfnFreeEntPrivateData(e));
        unsafe {
            (*e).pvPrivateData = ptr::null_mut();
        }
    }
    unsafe {
        (*e).v.frags = 0.0;
    }

    // Create the player entity via the game DLL's "player" class.
    let call = p().call.unwrap();
    let ok = unsafe { call(p().plid, c"player".as_ptr(), &mut (*e).v) };
    if ok == 0 {
        print("paravibe: game DLL refused player entity");
        drop_fake(e); // no orphan fake client
        return None;
    }

    let index = eng!(pfnIndexOfEdict(e));
    let buf = eng!(pfnGetInfoKeyBuffer(e));
    let set_kv = |key: &str, value: &str| {
        // SetKeyValue copies both strings into the info buffer, so the
        // temporary CStrings may be freed right after the call.
        let k = cstr(key);
        let v = cstr(value);
        eng!(pfnSetClientKeyValue(
            index,
            buf,
            k.as_ptr() as *mut c_char,
            v.as_ptr() as *mut c_char,
        ));
    };
    set_kv("model", &profile.model);
    // Deterministic team colors derived from the personality name.
    let sum: u32 = profile.name.bytes().map(u32::from).sum();
    set_kv("topcolor", &((sum % 13 + 2).to_string()));
    set_kv("bottomcolor", &((sum * 7 % 13 + 2).to_string()));

    let mut reject = [0 as c_char; 128];
    let addr = cstr("127.0.0.1");
    // SAFETY: no aliases across the call; `reject`/`addr` are stack-owned.
    let ok = unsafe {
        dll()
            .pfnClientConnect
            .expect("game table missing ClientConnect")(
            e,
            name_c.as_ptr(),
            addr.as_ptr(),
            &mut reject,
        )
    };
    // Refusal is the qboolean return, not the (possibly empty) reason.
    if ok == 0 {
        let reason = owned(reject.as_ptr() as *const c_char);
        print(&format!(
            "paravibe: ClientConnect rejected {}: {}",
            profile.name,
            if reason.is_empty() {
                "<no reason>"
            } else {
                &reason
            }
        ));
        drop_fake(e); // no orphan fake client
        return None;
    }
    // SAFETY: no aliases across the call.
    unsafe {
        dll()
            .pfnClientPutInServer
            .expect("game table missing ClientPutInServer")(e);
        (*e).v.flags |= FL_FAKECLIENT;
    }
    let userid = eng!(pfnGetPlayerUserId(e));
    bind_client(index, userid);
    Some((index, userid))
}

/// Cleans up a half-created fake client. GoldSrc forbids RemoveEntity on a
/// client slot edict, so the only way out is a queued `kick`.
fn drop_fake(e: *mut edict_t) {
    let id = eng!(pfnGetPlayerUserId(e));
    if id > 0 {
        eng!(pfnServerCommand(cstr(&format!("kick # {}\n", id)).as_ptr()));
    } else {
        print("paravibe: failed bot has no userid, cannot kick it away");
    }
}

/// Disconnect by userid, parabot style: `kick # <userid>\n` queued via
/// SERVER_COMMAND (the engine executes it itself; no ServerExecute here).
/// Only targets our fake clients: the userid must map to an existing,
/// non-free edict carrying FL_FAKECLIENT.
pub fn kick(userid: i32) {
    if !ready() || userid <= 0 {
        return;
    }
    for slot in 1..=max_clients() {
        let e = pe(slot);
        if is_free(e) || eng!(pfnGetPlayerUserId(e)) != userid {
            continue;
        }
        // Same identity check as in `players()`: the flag may have been
        // cleared by the engine, so a binding match also qualifies; a slot
        // that is neither flagged nor bound is never ours.
        if unsafe { (*e).v.flags } & FL_FAKECLIENT == 0 && !owns(slot, userid) {
            print("paravibe: refusing to kick a real player");
            return;
        }
        eng!(pfnServerCommand(
            cstr(&format!("kick # {}\n", userid)).as_ptr()
        ));
        forget_client(slot);
        return;
    }
}

/// Drives one bot command frame: applies view angles, fires the weapon
/// selection when it changes, then `RunPlayerMove` (GoldSrc's fake-client
/// movement entry, which also corrects the client's view angles server-side).
pub fn drive(slot: i32, action: &Action, msec: u8) {
    if !ready() {
        return;
    }
    let e = pe(slot);
    if is_free(e) {
        return;
    }
    // Only our fake clients are driven.
    if unsafe { (*e).v.flags } & FL_FAKECLIENT == 0 {
        return;
    }
    // Selection logic first, outside the entvars-access unsafe block: the
    // game's ClientCommand can reenter plugin code, so no &mut alias of the
    // edict may live across these FFI calls.
    if let Some(sel) = action.selection {
        // Re-send when the selected weapon no longer matches what the game
        // reports as active (e.g. the bot picked something up).
        let (active, _, _) = inventory(slot);
        let changed = SELECTED.with(|m| m.borrow().get(&slot) != Some(&(sel, active)));
        if changed {
            SELECTED.with(|m| m.borrow_mut().insert(slot, (sel, active)));
            if enter() {
                // Game DLL weapon select: the selection string is the client
                // command itself (parabot UTIL_SelectItem style).
                with_weapon(sel, || {
                    // SAFETY: `e` is our fake client's edict.
                    unsafe {
                        dll()
                            .pfnClientCommand
                            .expect("game table missing ClientCommand")(e);
                    }
                });
                leave();
            }
        }
    }

    // SAFETY: field writes through (*e) only; no &mut alias is held across
    // any FFI call.
    unsafe {
        (*e).v.v_angle = action.angles;
        (*e).v.angles = Vec3::new(0.0, action.angles.y, 0.0); // model yaw
        (*e).v.ideal_yaw = action.angles.y;
        (*e).v.fixangle = 0;
    }
    // RunPlayerMove consumes the command frame before any game code runs.
    eng!(pfnRunPlayerMove(
        e,
        &action.angles as *const Vec3 as *const f32,
        action.forward,
        action.side,
        action.up,
        action.buttons,
        0, // impulse handled above via client command
        msec,
    ));
}

/// World geometry scoped to an owner: `slot` is the 1-based edict index of
/// the bot whose edict traces skip (0 = world, skip nothing).
pub struct World(pub i32);

impl Geometry for World {
    fn trace(&self, from: Vec3, to: Vec3) -> Trace {
        trace_impl(from, to, 0, skip_edict(self.0), false)
    }

    fn sound_trace(&self, from: Vec3, to: Vec3) -> Trace {
        trace_impl(from, to, 0, skip_edict(self.0), true)
    }

    fn hull(&self, from: Vec3, to: Vec3, duck: bool) -> Trace {
        // GoldSrc hulls: 1 = standing player, 3 = crouching player.
        trace_impl(
            from,
            to,
            if duck { 3 } else { 1 },
            skip_edict(self.0),
            false,
        )
    }

    fn hazardous(&self, point: Vec3) -> bool {
        if !ready() {
            return false;
        }
        liquid_at(point) || trap_hazardous(point)
    }

    fn unsafe_path(&self, from: Vec3, to: Vec3) -> bool {
        if !ready() {
            return false;
        }
        // Exact sweep against trigger volumes; point sampling is too coarse
        // for thin hurt slabs.
        if segment_hits_traps(from, to) {
            return true;
        }
        crate::world::liquid_path(from, to, liquid_at)
    }
}

fn skip_edict(slot: i32) -> *mut edict_t {
    if slot > 0 && ready() {
        pe(slot)
    } else {
        ptr::null_mut()
    }
}

/// Runs one GoldSrc trace and copies the result into an owned [`Trace`]
/// immediately, so the engine's trace globals are not aliased.
fn trace_impl(from: Vec3, to: Vec3, hull: i32, skip: *mut edict_t, ignore_players: bool) -> Trace {
    if !ready() {
        return Trace::default();
    }
    // TraceResult has no Default (plain bindgen struct): zero it; the engine
    // fills every field before we read.
    // SAFETY: both points outlive the call; TraceResult is stack-owned and
    // fully written by the engine before we read it.
    let mut r: TraceResult = unsafe { std::mem::zeroed() };
    if hull == 0 {
        eng!(pfnTraceLine(
            &from as *const Vec3 as *const f32,
            &to as *const Vec3 as *const f32,
            i32::from(ignore_players),
            skip,
            &mut r,
        ));
    } else {
        eng!(pfnTraceHull(
            &from as *const Vec3 as *const f32,
            &to as *const Vec3 as *const f32,
            0,
            hull,
            skip,
            &mut r,
        ));
    }
    Trace {
        fraction: r.flFraction,
        end: r.vecEndPos,
        normal: r.vecPlaneNormal,
        start_solid: r.fStartSolid != 0,
        all_solid: r.fAllSolid != 0,
        hit: if r.pHit.is_null() { 0 } else { index(r.pHit) },
    }
}

/// Pre-touch only: the game DLL can stop or delete the bolt on impact.
pub(crate) fn bolt_bearing(projectile: *mut edict_t) -> Option<Vec3> {
    if !ready() || is_free(projectile) {
        return None;
    }
    // SAFETY: the engine owns the live touch argument and classname string.
    let v = unsafe { &(*projectile).v };
    if v.velocity.length_squared() < 1.0 {
        return None;
    }
    let name = eng!(pfnSzFromIndex(v.classname));
    if name.is_null() || unsafe { CStr::from_ptr(name) }.to_bytes() != b"crossbow_bolt" {
        return None;
    }
    // Direction only: don't resolve the owner or infer the shooter's range.
    Some(v.origin - v.velocity.normalize() * 512.0)
}

/// Entity index (1-based) of an edict; 0 for null/world.
pub fn index(e: *const edict_t) -> i32 {
    if e.is_null() || !ready() {
        0
    } else {
        eng!(pfnIndexOfEdict(e))
    }
}

/// Registers (or returns the cached id of) a user message with size -1, for
/// SayText only. Never used to resolve arbitrary captured messages: that is
/// metamod's `get_user_msg_id` job (see plugin::user_msg_id).
fn message_id(name: &CStr) -> i32 {
    if !ready() {
        return 0;
    }
    let key = owned(name.as_ptr());
    if let Some(id) = USERMSG.with(|m| m.borrow().get(&key).copied()) {
        return id;
    }
    let id = eng!(pfnRegUserMsg(name.as_ptr(), -1));
    USERMSG.with(|m| m.borrow_mut().insert(key, id));
    id
}

/// Registers a server console command handled by the plugin.
pub fn register(name: &'static CStr, f: unsafe extern "C" fn()) {
    if !ready() {
        return;
    }
    eng!(pfnAddServerCommand(name.as_ptr(), Some(f)));
}

/// Console output on the dedicated server. ServerPrint does not append a
/// newline, so one is always added to keep log lines separated.
pub fn print(text: &str) {
    if !ready() {
        return;
    }
    let line = if text.ends_with('\n') {
        cstr(text)
    } else {
        cstr(&format!("{text}\n"))
    };
    eng!(pfnServerPrint(line.as_ptr()));
}

/// Bot chat over SayText to everyone:
/// payload = sender byte (entity index) + "name: text\n", <= 192 bytes total
/// including the NUL. `MSG_ALL` carries a null edict and null origin;
/// a non-null target with `MSG_ALL` makes the engine abort with
/// "Invalid message; cannot use broadcast message with a target entity".
pub fn say(slot: i32, text: &str) {
    if !ready() {
        return;
    }
    let e = pe(slot);
    if is_free(e) {
        return;
    }
    let sender = slot;
    let line = chat_line(&name(slot), text);
    let id = message_id(c"SayText");
    if id <= 0 {
        return; // SayText never registered: sending garbage would abort
    }
    // All payload writes happen between Begin and End on the engine's own
    // message buffer; `line` outlives every call; no pointers escape.
    eng!(pfnMessageBegin(MSG_ALL, id, ptr::null(), ptr::null_mut()));
    eng!(pfnWriteByte(sender as c_int));
    eng!(pfnWriteString(line.as_ptr() as *mut c_char));
    eng!(pfnMessageEnd());
}

/// Builds the SayText text portion and caps it so
/// 1 sender byte + line + NUL fits the 192-byte budget.
fn chat_line(name: &str, text: &str) -> CString {
    let full = format!("{}: {}\n", name, text);
    let max = SAYTEXT_BUDGET - 2; // room for sender byte and NUL
    if full.len() <= max {
        return cstr(&full);
    }
    // Compute the char-boundary cut point BEFORE truncating (truncate would
    // panic mid-codepoint), reserving one byte for the newline terminator.
    let mut cut = max - 1;
    while !full.is_char_boundary(cut) {
        cut -= 1;
    }
    let mut line = String::from(&full[..cut]);
    line.push('\n');
    // WriteString copies the string including the NUL, so budget holds.
    cstr(&line)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observer_detection_matches_hldm() {
        // Ordinary HLDM observer: iuser1 > 0, nonsolid, no FL_SPECTATOR.
        assert!(is_observer(FL_CLIENT, 1, SOLID_NOT));
        // Flag alone (solid observer edge, e.g. set before mode entry).
        assert!(is_observer(
            FL_CLIENT | FL_SPECTATOR,
            0,
            3 /* SOLID_SLIDEBOX */
        ));
        // Flag alone with iuser1 already in observer mode.
        assert!(is_observer(FL_SPECTATOR, 2, SOLID_NOT));
        // Dead player awaiting respawn: nonsolid but iuser1 == 0 — alive
        // player corpse handling, not an observer.
        assert!(!is_observer(FL_CLIENT, 0, SOLID_NOT));
        // Stale iuser1 on a live solid player: not an observer.
        assert!(!is_observer(FL_CLIENT, 1, 3));
        // Neither condition.
        assert!(!is_observer(FL_CLIENT, 0, 3));
    }

    #[test]
    fn saytext_payload_fits_budget() {
        let long = "x".repeat(500);
        let line = chat_line("bot_very_long_name", &long);
        // sender byte + string + NUL <= 192
        assert!(line.as_bytes().len() <= SAYTEXT_BUDGET - 1);
        assert!(line.to_bytes().ends_with(b"\n"));
    }

    #[test]
    fn saytext_cyrillic_cut_is_safe_utf8() {
        // Odd budget interplay with multi-byte codepoints: must not panic and
        // must stay valid UTF-8 ending in a newline.
        let text = "жлцщьбъюэч".repeat(60);
        let line = chat_line("бот", &text); // "бот: " is a 9-byte prefix
        assert!(line.as_bytes().len() <= SAYTEXT_BUDGET - 1);
        assert!(line.to_bytes().ends_with(b"\n"));
        std::str::from_utf8(line.to_bytes()).expect("cut keeps valid UTF-8");
    }

    #[test]
    fn client_binding_roundtrip() {
        bind_client(4, 42);
        assert!(owns(4, 42));
        // Mismatching userid (slot reused by another client): not ours.
        assert!(!owns(4, 43));
        // A client we never created: not ours, even with a live userid.
        assert!(!owns(5, 42));
        // Disconnect/forget clears exactly that slot; neighbours untouched.
        bind_client(3, 7);
        forget_client(4);
        assert!(!owns(4, 42));
        assert!(owns(3, 7));
        // Level reset clears everything.
        reset_clients();
        assert!(!owns(3, 7));
        // Out-of-range slots are inert, no panic.
        bind_client(0, 1);
        bind_client(33, 1);
        forget_client(33);
        assert!(!owns(0, 1) && !owns(33, 1));
    }

    #[test]
    fn item_classification() {
        assert_eq!(classify(b"weapon_crowbar"), Some(Kind::Pickup));
        assert_eq!(classify(b"ammo_9mm"), Some(Kind::Pickup));
        assert_eq!(classify(b"item_healthkit"), Some(Kind::Pickup));
        assert_eq!(classify(b"weaponbox"), Some(Kind::Pickup));
        assert_eq!(classify(b"func_healthcharger"), Some(Kind::Charger));
        assert_eq!(classify(b"func_recharge"), Some(Kind::Charger));
        assert_eq!(classify(b"func_button"), Some(Kind::Brush));
        assert_eq!(classify(b"func_rot_button"), Some(Kind::Brush));
        assert_eq!(classify(b"func_door"), Some(Kind::Brush));
        assert_eq!(classify(b"func_door_rotating"), Some(Kind::Brush));
        assert_eq!(classify(b"func_wall"), None);
        assert_eq!(classify(b"ambient_generic"), None);
        assert_eq!(classify(b""), None);
    }

    #[test]
    fn doors_need_use_only_flag_buttons_always() {
        // Touch door: opens by walking through, never by pressing use.
        assert!(!brush_usable(b"func_door", 0));
        assert!(brush_usable(b"func_door", BRUSH_USE_ONLY));
        assert!(brush_usable(b"func_door_rotating", BRUSH_USE_ONLY));
        assert!(brush_usable(b"func_door_rotating", 0) == false);
        // Buttons answer the use key regardless of their spawnflags.
        assert!(brush_usable(b"func_button", 0));
        assert!(brush_usable(b"func_button", BRUSH_USE_ONLY));
        assert!(brush_usable(b"func_rot_button", 0));
        // Idle detection: any nonzero velocity or avelocity means busy.
        assert!(!at_rest(Vec3::new(0.0, 1.0, 0.0), Vec3::ZERO));
        assert!(!at_rest(Vec3::ZERO, Vec3::new(0.5, 0.0, 0.0)));
        assert!(at_rest(Vec3::ZERO, Vec3::ZERO));
    }

    #[test]
    fn identity_hash_is_stable_fnv() {
        // Known FNV-1a 64 vectors through the shared plugin hash.
        assert_eq!(hash(b""), 0xcbf29ce484222325);
        assert_eq!(hash(b"a"), 0xaf63dc4c8601ec8c);
        assert_eq!(hash(b"name"), 0xc4bcadba8e631b86);
        // Nonzero contract survives even the degenerate all-zero digest.
        assert_eq!(nonzero(0), 1);
        assert_eq!(nonzero(42), 42);
    }

    #[test]
    fn ping_and_identity_are_inert_without_engine() {
        assert_eq!(ping_ms(1), None);
        assert_eq!(ping_ms(0), None);
        assert_eq!(ping_ms(33), None);
        assert_eq!(opponent_key(1), 0);
        assert_eq!(opponent_key(0), 0);
    }

    #[test]
    fn unready_calls_are_inert() {
        assert_eq!(time(), 0.0);
        assert_eq!(max_clients(), 0);
        assert!(players().is_empty());
        assert!(items().is_empty());
        assert!(!World(0).hazardous(Vec3::ZERO));
        // Trace is not PartialEq (f32 fields): compare field-wise.
        let t = World(0).trace(Vec3::ZERO, Vec3::ONE);
        let d = Trace::default();
        assert_eq!(t.fraction, d.fraction);
        assert_eq!(t.end, d.end);
        assert_eq!(t.normal, d.normal);
        assert_eq!((t.start_solid, t.all_solid, t.hit), (false, false, 0));
        // Player-derived views stay inert too.
        assert_eq!(ping_ms(1), None);
        assert_eq!(opponent_key(1), 0);
    }

    #[test]
    fn trap_gate_respects_solid_healing_and_no_clients() {
        // A normal active hurt trigger.
        assert!(trap_hurts(3 /* SOLID_TRIGGER */, 10.0, 0));
        // Start Off / removed: solid is disabled live.
        assert!(!trap_hurts(SOLID_NOT, 10.0, 0));
        // Zero or negative dmg heals instead of hurting.
        assert!(!trap_hurts(3, 0.0, 0));
        assert!(!trap_hurts(3, -25.0, 0));
        // No-clients flag: hurts monsters only.
        assert!(!trap_hurts(3, 10.0, TRAP_NO_CLIENTS));
        // Target-once and client-only-touch flags stay hazardous.
        assert!(trap_hurts(3, 10.0, 1 | 32));
    }

    #[test]
    fn hull_overlap_covers_player_extents() {
        // Trigger slab at floor level, origin centered inside.
        let min = Vec3::new(-64.0, -64.0, 36.0);
        let max = Vec3::new(0.0, 0.0, 108.0);
        assert!(hull_overlaps_aabb(min, max, Vec3::new(-32.0, -32.0, 36.0)));
        // A player's 16-unit radius reaches into the slab from outside.
        assert!(hull_overlaps_aabb(min, max, Vec3::new(14.0, -32.0, 36.0)));
        assert!(!hull_overlaps_aabb(min, max, Vec3::new(18.0, -32.0, 36.0)));
        // Head above the slab top misses despite overlapping in X/Y.
        assert!(!hull_overlaps_aabb(
            min,
            max,
            Vec3::new(-32.0, -32.0, 150.0)
        ));
    }

    #[test]
    fn segment_sweep_catches_thin_slabs() {
        // 1-unit-thick vertical slab a walk crosses head-on.
        let (min, max) = (Vec3::new(100.0, -32.0, 0.0), Vec3::new(101.0, 32.0, 128.0));
        assert!(segment_hits_aabb(
            Vec3::ZERO,
            Vec3::new(200.0, 0.0, 0.0),
            min,
            max
        ));
        // Endpoint inside an active trap counts even if the start is outside.
        assert!(segment_hits_aabb(
            Vec3::ZERO,
            Vec3::new(100.5, 0.0, 64.0),
            min,
            max
        ));
        // Path passing clear of the slab.
        assert!(!segment_hits_aabb(
            Vec3::new(0.0, 64.0, 0.0),
            Vec3::new(200.0, 64.0, 0.0),
            min,
            max
        ));
        // Horizontal beam grazing under a floor slab above walk height.
        let (lmin, lmax) = (
            Vec3::new(-100.0, -100.0, 200.0),
            Vec3::new(100.0, 100.0, 201.0),
        );
        assert!(!segment_hits_aabb(
            Vec3::ZERO,
            Vec3::new(100.0, 0.0, 0.0),
            lmin,
            lmax
        ));
        // Degenerate point query inside the box.
        assert!(segment_hits_aabb(
            Vec3::new(100.5, 0.0, 64.0),
            Vec3::new(100.5, 0.0, 64.0),
            min,
            max
        ));
    }

    #[test]
    fn trap_refresh_without_engine_stays_empty_and_inert() {
        refresh_traps();
        assert!(World(0).hazardous(Vec3::ZERO) == false);
        assert!(!World(0).unsafe_path(Vec3::ZERO, Vec3::ONE));
    }
}
