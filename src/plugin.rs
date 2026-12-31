//! ParaVibe Metamod (5:13) plugin ABI layer.
//!
//! Owns every FFI boundary: exported Meta_* / GetEntityAPI(2) / GetEngineFunctions /
//! GiveFnptrsToDll, the DLL-API pre-hooks and engine-func interception (user messages,
//! Cmd_* spoofing, sound capture). Everything above this layer is safe Rust.
//!
//! Slot convention (whole crate): slots / entity ids are the 1-based edict index,
//! 0 = world/none. Inventory cache is keyed 1..=32.
//!
//! All hook bodies run under `catch_unwind`, so no unwind ever crosses FFI, and
//! MRES flags are always set (IGNORED on panic). The HL server is single threaded;
//! all shared state is static + thread-local, no locks.

use std::cell::Cell;
use std::ffi::{CStr, CString, c_char, c_int, c_ushort, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::{addr_of, null, null_mut};

use glam::Vec3;
use xash3d_ffi::server::{
    DLL_FUNCTIONS, NEW_DLL_FUNCTIONS, edict_t, enginefuncs_t, entvars_s, globalvars_t,
};

use crate::engine;
use crate::hearing::{Kind, Noise};
use crate::server;

// ---------------------------------------------------------------------------
// ABI shapes mirrored locally (layout only, from the reference headers).
// ---------------------------------------------------------------------------

const MRES_IGNORED: c_int = 1;
const MRES_SUPERCEDE: c_int = 4;
const DLL_INTERFACE_VERSION: c_int = 140;
const ENGINE_INTERFACE_VERSION: c_int = 138;
/// PLUG_LOADTIME.PT_ANYTIME
const PT_ANYTIME: c_int = 3;
const MAX_SLOT: usize = 32;

#[repr(C)]
pub(crate) struct PluginInfo {
    ifvers: *const c_char,
    name: *const c_char,
    version: *const c_char,
    date: *const c_char,
    author: *const c_char,
    url: *const c_char,
    logtag: *const c_char,
    loadable: c_int,
    unloadable: c_int,
}

// SAFETY: all pointers are `'static` C literals of read-only plugin
// metadata; never mutated, never freed, so cross-thread sharing is sound.
unsafe impl Sync for PluginInfo {}

/// Our plid (plugin_info_t*) for mutil callbacks.
static INFO: PluginInfo = PluginInfo {
    ifvers: c"5:13".as_ptr(),
    name: c"ParaVibe".as_ptr(),
    version: concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast(),
    date: c"2026-12-31".as_ptr(),
    author: c"ParaVibe".as_ptr(),
    url: c"https://github.com/ShadowOfEVolk/ParaVibe".as_ptr(),
    logtag: c"PVB".as_ptr(),
    loadable: PT_ANYTIME,
    unloadable: PT_ANYTIME,
};

#[repr(C)]
pub(crate) struct MetaGlobals {
    mres: c_int,
    prev_mres: c_int,
    status: c_int,
    orig_ret: *mut c_void,
    override_ret: *mut c_void,
}

/// `mutil_funcs_t` (metamod 5:13); only members we call are typed, the rest are
/// opaque usize placeholders that keep the offsets correct.
#[repr(C)]
pub(crate) struct MutilFuncs {
    _log_and_say: [usize; 7], // pfnLogConsole .. pfnCenterSayVarargs
    call_game_entity: Option<
        unsafe extern "C" fn(
            plid: *mut c_void,
            ent_str: *const c_char,
            pev: *mut entvars_s,
        ) -> c_int,
    >,
    get_user_msg_id: Option<
        unsafe extern "C" fn(plid: *mut c_void, name: *const c_char, size: *mut c_int) -> c_int,
    >,
    _get_user_msg_name: usize,
    _paths_and_plugin_mgmt: [usize; 7], // GetPluginPath .. pfnMakeRequestID
    _get_hook_tables: usize,
}

#[repr(C)]
pub(crate) struct MetaFunctions {
    get_entity_api: Option<unsafe extern "C" fn(*mut DLL_FUNCTIONS, c_int) -> c_int>,
    get_entity_api_post: Option<unsafe extern "C" fn(*mut DLL_FUNCTIONS, c_int) -> c_int>,
    get_entity_api2: Option<unsafe extern "C" fn(*mut DLL_FUNCTIONS, *mut c_int) -> c_int>,
    get_entity_api2_post: Option<unsafe extern "C" fn(*mut DLL_FUNCTIONS, *mut c_int) -> c_int>,
    get_newdll_functions: Option<unsafe extern "C" fn(*mut NEW_DLL_FUNCTIONS, *mut c_int) -> c_int>,
    get_newdll_functions_post:
        Option<unsafe extern "C" fn(*mut NEW_DLL_FUNCTIONS, *mut c_int) -> c_int>,
    get_engine_functions: Option<unsafe extern "C" fn(*mut enginefuncs_t, *mut c_int) -> c_int>,
    get_engine_functions_post:
        Option<unsafe extern "C" fn(*mut enginefuncs_t, *mut c_int) -> c_int>,
}

#[repr(C)]
pub(crate) struct GamedllFuncs {
    dllapi_table: *mut DLL_FUNCTIONS,
    newapi_table: *mut NEW_DLL_FUNCTIONS,
}

// ---------------------------------------------------------------------------
// Shared attach state (single server thread; static-mut via addr_of).
// ---------------------------------------------------------------------------

// Cell fields instead of a `static mut` + `&'static mut` accessor: a mutable
// reference into static state would alias across reentrant hooks.
struct Shared {
    mg: Cell<*mut MetaGlobals>,
    mutil: Cell<*const MutilFuncs>,
    gamedll: Cell<*mut DLL_FUNCTIONS>,
    attached: Cell<bool>,
    down: Cell<bool>,
}

// SAFETY: all fields are Cells, mutated only on the single HL server thread;
// no `&mut` into the shared state is ever handed out, so reentrancy cannot
// create aliasing mutable references.
unsafe impl Sync for Shared {}

static SH: Shared = Shared {
    mg: Cell::new(null_mut()),
    mutil: Cell::new(null()),
    gamedll: Cell::new(null_mut()),
    attached: Cell::new(false),
    down: Cell::new(false),
};

fn sh() -> &'static Shared {
    &SH
}

fn set_mres(v: c_int) {
    let s = sh();
    if !s.mg.get().is_null() {
        // SAFETY: metamod-owned meta_globals_t, written on the server thread.
        unsafe {
            (*s.mg.get()).mres = v;
        }
    }
}

fn plid() -> *mut c_void {
    addr_of!(INFO) as *mut c_void
}

fn guard<T: Default>(f: impl FnOnce() -> T) -> T {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_default()
}

fn cstr(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    // SAFETY: engine-owned NUL-terminated string, read-only.
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

// ---------------------------------------------------------------------------
// Game state captured from user messages (the shared inventory contract).
// ---------------------------------------------------------------------------

const M_WEAPONLIST: u8 = 1;
const M_CURWEAPON: u8 = 2;
const M_AMMOX: u8 = 3;
const M_AMMOPICKUP: u8 = 4;
const M_WEAPPICKUP: u8 = 5;
const M_ITEMPICKUP: u8 = 6;
const M_DEATHMSG: u8 = 7;
const M_SAYTEXT: u8 = 8;
const M_DAMAGE: u8 = 9;

const KNOWN_MSGS: [(&str, u8); 9] = [
    ("WeaponList", M_WEAPONLIST),
    ("CurWeapon", M_CURWEAPON),
    ("AmmoX", M_AMMOX),
    ("AmmoPickup", M_AMMOPICKUP),
    ("WeapPickup", M_WEAPPICKUP),
    ("ItemPickup", M_ITEMPICKUP),
    ("DeathMsg", M_DEATHMSG),
    ("SayText", M_SAYTEXT),
    ("Damage", M_DAMAGE),
];

/// Seconds a slot's hurt latch stays live after its Damage user message
/// (roughly one flinch animation); pure boolean feedback, no amount.
const HURT_LATCH: f32 = 0.15;

/// HLDM weapon id 4 = MP5 (9mmAR); its secondary ammo type is the grenades.
const MP5_ID: usize = 4;

/// Sentinel ammo type index a weapon may report ("no ammo of this kind");
/// anything >= MAX_AMMO is invalid or sentinel and must not alias a real index.
const MAX_AMMO: usize = 32;

#[derive(Default, Clone)]
struct WeaponDef {
    name: String,
    // Raw ammo type indexes as reported by WeaponList (255 = none).
    ammo1: usize,
    ammo2: usize,
}

#[derive(Default, Clone, Copy)]
struct Inv {
    active: u8,
    clip: i32,
    ammo_type: [i32; 32], // by ammo type index
}

struct Table {
    kinds: [u8; 256], // user msg id -> M_* kind (0 = unknown)
    resolved: [bool; KNOWN_MSGS.len()],
    weapons: [Option<WeaponDef>; MAX_SLOT + 1], // by weapon id 1..=32
    invs: [Inv; MAX_SLOT + 1],                  // by slot 1..=32
    hurt: [f32; MAX_SLOT + 1],                  // by slot: latch expiry time
    last_hear: (u64, f32),                      // say dedup: (hash, time)
}

impl Table {
    const fn new() -> Self {
        Table {
            kinds: [0; 256],
            resolved: [false; KNOWN_MSGS.len()],
            weapons: [const { None }; MAX_SLOT + 1],
            invs: [Inv {
                active: 0,
                clip: 0,
                ammo_type: [0; 32],
            }; MAX_SLOT + 1],
            hurt: [0.0; MAX_SLOT + 1],
            last_hear: (0, 0.0),
        }
    }
}

thread_local! {
    static TABLE: std::cell::RefCell<Table> = const { std::cell::RefCell::new(Table::new()) };
}

/// Access the game-state table. Panic-safe: an unwinding closure still drops
/// the borrow, so the table never poisons.
fn tbl<R: Default>(f: impl FnOnce(&mut Table) -> R) -> R {
    TABLE.with(|t| {
        let mut b = t.borrow_mut();
        catch_unwind(AssertUnwindSafe(|| f(&mut b))).unwrap_or_default()
    })
}

fn user_msg_id(name: &str) -> i32 {
    let s = sh();
    if s.mutil.get().is_null() {
        return 0;
    }
    let cname = CString::new(name).unwrap_or_default();
    // Resolve-only: never register (RegUserMsg) from here — the capture hook
    // must not mutate the engine's message table on unknown names.
    // SAFETY: mutil table from Meta_Query, server thread.
    unsafe {
        match (*s.mutil.get()).get_user_msg_id {
            Some(f) => f(plid(), cname.as_ptr(), null_mut()),
            None => 0,
        }
    }
}

/// Resolve message ids we have not yet seen (lazily, once).
fn resolve_kinds(t: &mut Table) {
    for (i, (name, kind)) in KNOWN_MSGS.iter().enumerate() {
        if t.resolved[i] {
            continue;
        }
        let id = user_msg_id(name);
        if id > 0 && (id as usize) < t.kinds.len() {
            t.kinds[id as usize] = *kind;
            t.resolved[i] = true;
        }
    }
}

pub(crate) fn hash(s: &[u8]) -> u64 {
    s.iter().fold(0xcbf29ce484222325u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    })
}

// ---------------------------------------------------------------------------
// Per-call capture state (thread-local: the HL server is single threaded).
// ---------------------------------------------------------------------------

thread_local! {
    static BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    static MSG: std::cell::Cell<(i32, i32, i32)> = const { std::cell::Cell::new((0, 0, 0)) };
    /// Fake weapon-select command from `with_weapon`: argv[0] = classname, argc = 1.
    static FAKE: std::cell::RefCell<Vec<Vec<u8>>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Parked return buffers for the Cmd hooks. `Box<[u8]>` keeps every
    /// previously handed-out pointer stable even as the stack grows; the
    /// stack lives until the outermost `with_weapon` returns, so argv pointers
    /// handed to the game DLL stay valid for the whole ClientCommand.
    static RET: std::cell::RefCell<Vec<Box<[u8]>>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn fake_installed() -> bool {
    FAKE.with(|f| !f.borrow().is_empty())
}

// ---------------------------------------------------------------------------
// Public plugin API used by the engine module.
// ---------------------------------------------------------------------------

/// Run `run` with a spoofed weapon-select client command (`sel`, e.g.
/// "weapon_gauss"): CMD_ARGV(0) = classname, CMD_ARGC = 1. Pointers handed to
/// the gamedll live in FAKE until `run` returns, i.e. until ClientCommand is
/// fully done. Nested calls stack via `replace`, so reentrancy is safe.
pub fn with_weapon(sel: &str, run: impl FnOnce()) {
    let fake = vec![CString::new(sel).unwrap_or_default().into_bytes_with_nul()];
    let outer = FAKE.with(|f| {
        let mut b = f.borrow_mut();
        let outer = std::mem::replace(&mut *b, fake);
        let outermost = outer.is_empty();
        if outermost {
            // Outermost entry: earlier parked argv pointers are dead.
            RET.with(|r| r.borrow_mut().clear());
        }
        (outer, outermost)
    });
    run();
    FAKE.with(|f| {
        let mut b = f.borrow_mut();
        *b = outer.0; // drops the fake argv stack
        if outer.1 {
            // Outermost `run` done: every parked pointer is dead now.
            RET.with(|r| r.borrow_mut().clear());
        }
    });
}

/// True while the slot's hurt latch is live: a Damage user message landed
/// within the last [`HURT_LATCH`] seconds. Cleared by disconnect and map
/// change (Table reset); never exposes the damage amount.
pub(crate) fn hurt_feedback(slot: i32) -> bool {
    if !(1..=MAX_SLOT as i32).contains(&slot) {
        return false;
    }
    let now = engine::time();
    tbl(|t| now < t.hurt[slot as usize])
}

/// Inventory snapshot for a slot (1-based): (active weapon id, clip, ammo).
/// `ammo[0]` is the MP5 secondary grenade count; `ammo[1..=15]` are the primary
/// reserve counts keyed by weapon id. Unknown weapons report 0.
pub fn inventory(slot: i32) -> (u8, i32, [i32; 32]) {
    tbl(|t| {
        if !(1..=MAX_SLOT as i32).contains(&slot) {
            return (0u8, 0i32, [0i32; 32]);
        }
        let inv = &t.invs[slot as usize];
        let mut out = (inv.active, inv.clip, [0i32; 32]);
        if let Some(mp5) = &t.weapons[MP5_ID] {
            if mp5.ammo2 < MAX_AMMO {
                out.2[0] = inv.ammo_type[mp5.ammo2];
            }
        }
        for w in 1..=15usize {
            if let Some(d) = &t.weapons[w] {
                if d.ammo1 < MAX_AMMO {
                    out.2[w] = inv.ammo_type[d.ammo1];
                }
            }
        }
        out
    })
}

// ---------------------------------------------------------------------------
// Command registration (console only; pb_* is never accepted from clients).
// ---------------------------------------------------------------------------

macro_rules! cmd_trampoline {
    ($fn_name:ident, $cmd:literal) => {
        unsafe extern "C" fn $fn_name() {
            guard(|| server::command($cmd));
        }
    };
}

cmd_trampoline!(cmd_pb_status, "pb_status");
cmd_trampoline!(cmd_pb_add, "pb_add");
cmd_trampoline!(cmd_pb_kick, "pb_kick");
cmd_trampoline!(cmd_pb_list, "pb_list");
cmd_trampoline!(cmd_pb_reload, "pb_reload");
cmd_trampoline!(cmd_pb_reloadchat, "pb_reloadchat");
cmd_trampoline!(cmd_pb_debug, "pb_debug");
cmd_trampoline!(cmd_pb_nav_save, "pb_nav_save");
cmd_trampoline!(cmd_pb_nav_stats, "pb_nav_stats");
cmd_trampoline!(cmd_pb_stats, "pb_stats");

const CMD_NAMES: [&CStr; 10] = [
    c"pb_status",
    c"pb_add",
    c"pb_kick",
    c"pb_list",
    c"pb_reload",
    c"pb_reloadchat",
    c"pb_debug",
    c"pb_nav_save",
    c"pb_nav_stats",
    c"pb_stats",
];

// ---------------------------------------------------------------------------
// DLL-API pre-hooks (metamod chains into real HLDM after MRES_IGNORED).
// ---------------------------------------------------------------------------

thread_local! {
    /// A plugin loaded after GameInit first sees ServerActivate.
    static CMDS: Cell<bool> = const { Cell::new(false) };
}

fn register_commands() {
    if CMDS.get() {
        return;
    }
    CMDS.set(true);
    const TRAMPOLINES: [unsafe extern "C" fn(); 10] = [
        cmd_pb_status,
        cmd_pb_add,
        cmd_pb_kick,
        cmd_pb_list,
        cmd_pb_reload,
        cmd_pb_reloadchat,
        cmd_pb_debug,
        cmd_pb_nav_save,
        cmd_pb_nav_stats,
        cmd_pb_stats,
    ];
    for (name, f) in CMD_NAMES.iter().zip(TRAMPOLINES) {
        engine::register(name, f);
    }
}

unsafe extern "C" fn h_game_init() {
    guard(register_commands);
    set_mres(MRES_IGNORED);
}

unsafe extern "C" fn h_server_activate(
    _edicts: *mut edict_t,
    _edict_count: c_int,
    _client_max: c_int,
) {
    let mres = guard(|| {
        // Fresh level. If the previous level never deactivated (map change
        // without ServerDeactivate), shut the server down before resetting.
        if !sh().down.get() {
            server::shutdown();
        }
        sh().down.set(false);
        register_commands();
        // Drop captured game messages from the old level: their slots and
        // message ids do not survive a map change.
        PENDING.with(|p| p.borrow_mut().clear());
        // Reset the message-derived inventory cache and engine client table.
        TABLE.with(|t| *t.borrow_mut() = Table::new());
        engine::reset_clients();
        server::init();
        MRES_IGNORED
    });
    set_mres(mres);
}

unsafe extern "C" fn h_server_deactivate() {
    let mres = guard(|| {
        let s = sh();
        if !s.down.get() {
            s.down.set(true);
            server::shutdown();
        }
        MRES_IGNORED
    });
    set_mres(mres);
}

unsafe extern "C" fn h_start_frame() {
    let mres = guard(|| {
        flush_pending();
        server::frame();
        MRES_IGNORED
    });
    set_mres(mres);
}

unsafe extern "C" fn h_client_disconnect(ent: *mut edict_t) {
    let mres = guard(|| {
        let slot = if ent.is_null() { 0 } else { engine::index(ent) };
        if (1..=MAX_SLOT as i32).contains(&slot) {
            tbl(|t| {
                t.invs[slot as usize] = Inv::default();
                t.hurt[slot as usize] = 0.0;
            });
            // Drop this slot's still-unflushed game messages: they describe a
            // client that no longer exists. try_borrow_mut: PENDING may be
            // borrowed by a reentrant flush higher in the call stack.
            PENDING.with(|p| {
                if let Ok(mut q) = p.try_borrow_mut() {
                    q.retain(|(_, s, _)| *s != slot);
                }
            });
            engine::forget_client(slot);
            server::disconnect(slot);
        }
        MRES_IGNORED
    });
    set_mres(mres);
}

fn fill_dll_table(t: *mut DLL_FUNCTIONS) {
    // Write only hooked fields; GoldSrc/Xash table tails can differ in size.
    // SAFETY: metamod-owned table, server thread.
    unsafe {
        (*t).pfnGameInit = Some(h_game_init);
        (*t).pfnServerActivate = Some(h_server_activate);
        (*t).pfnServerDeactivate = Some(h_server_deactivate);
        (*t).pfnStartFrame = Some(h_start_frame);
        (*t).pfnClientDisconnect = Some(h_client_disconnect);
        (*t).pfnTouch = Some(h_touch);
    }
}

// ---------------------------------------------------------------------------
// Cmd_* interception (spoofed weapon-select only).
// ---------------------------------------------------------------------------

unsafe extern "C" fn h_cmd_argc() -> c_int {
    let (mres, v) = guard(|| {
        if fake_installed() {
            (MRES_SUPERCEDE, 1)
        } else {
            // Ignored: metamod calls the real function and uses its return.
            (MRES_IGNORED, 0)
        }
    });
    set_mres(mres);
    v
}

unsafe extern "C" fn h_cmd_argv(i: c_int) -> *const c_char {
    let (mres, p) = guard(|| -> (c_int, *const c_char) {
        if fake_installed() {
            let fake: Box<[u8]> = if i == 0 {
                FAKE.with(|f| f.borrow()[0].clone().into_boxed_slice())
            } else {
                Box::from(b"?\0".as_slice())
            };
            // Park in RET so the pointer stays valid until ClientCommand returns.
            let p = RET.with(|r| {
                r.borrow_mut().push(fake);
                r.borrow().last().unwrap().as_ptr() as *const c_char
            });
            return (MRES_SUPERCEDE, p);
        }
        (MRES_IGNORED, null())
    });
    set_mres(mres);
    p
}

unsafe extern "C" fn h_cmd_args() -> *const c_char {
    let (mres, p) = guard(|| {
        if fake_installed() {
            // Weapon-select line has no arguments.
            let p = RET.with(|r| {
                r.borrow_mut().push(Box::from(b"\0".as_slice()));
                r.borrow().last().unwrap().as_ptr() as *const c_char
            });
            (MRES_SUPERCEDE, p)
        } else {
            (MRES_IGNORED, null())
        }
    });
    set_mres(mres);
    p
}

// ---------------------------------------------------------------------------
// Engine-func interception: user messages, sounds.
// ---------------------------------------------------------------------------

/// Pre-hook for pfnTouch: crossbow bolt impact. The touching pair is
/// (bolt, player) in either order depending on the dispatch direction; the
/// bolt's bearing comes from the engine, never an owner/attacker lookup.
unsafe extern "C" fn h_touch(touched: *mut edict_t, other: *mut edict_t) {
    let mres = guard(|| {
        for (player, projectile) in [(other, touched), (touched, other)] {
            let slot = client_slot(player);
            if slot > 0 {
                if let Some(bearing) = engine::bolt_bearing(projectile) {
                    server::damage(slot, bearing);
                }
            }
        }
        MRES_IGNORED
    });
    set_mres(mres);
}

unsafe extern "C" fn h_message_begin(
    msg_dest: c_int,
    msg_type: c_int,
    _origin: *const f32,
    ed: *mut edict_t,
) {
    let mres = guard(|| {
        let slot = if ed.is_null() { 0 } else { engine::index(ed) };
        MSG.with(|m| m.set((msg_dest, msg_type, slot)));
        BUF.with(|b| b.borrow_mut().clear());
        MRES_IGNORED
    });
    set_mres(mres);
}

unsafe extern "C" fn h_message_end() {
    let mres = guard(|| {
        let (_dest, id, slot) = MSG.with(|m| m.get());
        let bytes = BUF.with(|b| std::mem::take(&mut *b.borrow_mut()));
        // Defer parsing: metamod calls the real MessageEnd after this hook, so
        // dispatching here would run side effects inside an open message.
        PENDING.with(|p| p.borrow_mut().push((id, slot, bytes)));
        MRES_IGNORED
    });
    set_mres(mres);
}

// Dispatch at StartFrame: engine and Metamod calls cannot nest inside an open message.
thread_local! {
    static PENDING: std::cell::RefCell<Vec<(i32, i32, Vec<u8>)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

fn flush_pending() {
    let pending = PENDING.with(|p| std::mem::take(&mut *p.borrow_mut()));
    for (id, slot, bytes) in pending {
        dispatch_message(id, slot, &bytes);
    }
}

unsafe extern "C" fn h_write_byte(v: c_int) {
    let mres = guard(|| {
        BUF.with(|b| b.borrow_mut().push(v as u8));
        MRES_IGNORED
    });
    set_mres(mres);
}

unsafe extern "C" fn h_write_char(v: c_int) {
    let mres = guard(|| {
        BUF.with(|b| b.borrow_mut().push(v as i8 as u8));
        MRES_IGNORED
    });
    set_mres(mres);
}

unsafe extern "C" fn h_write_short(v: c_int) {
    let mres = guard(|| {
        BUF.with(|b| b.borrow_mut().extend_from_slice(&(v as i16).to_le_bytes()));
        MRES_IGNORED
    });
    set_mres(mres);
}

unsafe extern "C" fn h_write_long(v: c_int) {
    let mres = guard(|| {
        BUF.with(|b| b.borrow_mut().extend_from_slice(&v.to_le_bytes()));
        MRES_IGNORED
    });
    set_mres(mres);
}

unsafe extern "C" fn h_write_angle(v: f32) {
    let mres = guard(|| {
        BUF.with(|b| b.borrow_mut().push((v * (256.0 / 360.0)) as u8));
        MRES_IGNORED
    });
    set_mres(mres);
}

unsafe extern "C" fn h_write_coord(v: f32) {
    let mres = guard(|| {
        BUF.with(|b| {
            b.borrow_mut()
                .extend_from_slice(&((v * 8.0) as i16).to_le_bytes())
        });
        MRES_IGNORED
    });
    set_mres(mres);
}

unsafe extern "C" fn h_write_string(sz: *const c_char) {
    let mres = guard(|| {
        let mut s = cstr(sz).into_bytes();
        s.push(0);
        BUF.with(|b| b.borrow_mut().extend_from_slice(&s));
        MRES_IGNORED
    });
    set_mres(mres);
}

/// Slot for a real client edict, else 0. Clamping to max_clients keeps world
/// entities that reuse low edict indexes from being mistaken for players.
fn client_slot(e: *const edict_t) -> i32 {
    let slot = if e.is_null() { 0 } else { engine::index(e) };
    if (1..=MAX_SLOT as i32).contains(&slot) && slot <= engine::max_clients() {
        slot
    } else {
        0
    }
}

unsafe extern "C" fn h_emit_sound(
    entity: *mut edict_t,
    channel: c_int,
    sample: *const c_char,
    volume: f32,
    attenuation: f32,
    f_flags: c_int,
    pitch: c_int,
) {
    let mres = guard(|| {
        let _ = (channel, attenuation, f_flags, pitch);
        if entity.is_null() || volume <= 0.0 {
            // Silent / stop-sound emission: nothing to hear.
            return MRES_IGNORED;
        }
        // SAFETY: edict from the engine, server thread; field read only.
        let pos: Vec3 = unsafe { (*entity).v.origin };
        let slot = client_slot(entity);
        with_sample(sample, |bytes| {
            // "…stop…" loop samples are channel-flush noise, not cues.
            if bytes.windows(4).any(|w| w.eq_ignore_ascii_case(b"stop")) {
                return;
            }
            if slot > 0 {
                server::noise(Noise {
                    slot,
                    pos,
                    kind: Kind::classify(bytes),
                    volume,
                });
            } else {
                // World/brush emitters (doors, buttons, worldspawn): hearing
                // cue keyed by the stable sample hash; no path is ever stored.
                server::cue(hash(bytes), pos, volume);
            }
        });
        MRES_IGNORED
    });
    set_mres(mres);
}

/// Run `f` on the sample's raw bytes (never the path itself); `None` for
/// null/empty samples.
fn with_sample<R>(sample: *const c_char, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
    if sample.is_null() {
        return None;
    }
    // SAFETY: engine-owned NUL-terminated sample name, read-only.
    let bytes = unsafe { CStr::from_ptr(sample) }.to_bytes();
    (!bytes.is_empty()).then(|| f(bytes))
}

/// pfnEmitAmbientSound (ambient_generic & co): always a non-player world
/// sound, so it is always a cue. Position is authoritative here (the engine
/// passes the ambient origin, entity may be null).
unsafe extern "C" fn h_emit_ambient_sound(
    _entity: *mut edict_t,
    pos: *mut f32,
    sample: *const c_char,
    volume: f32,
    _attenuation: f32,
    _f_flags: c_int,
    _pitch: c_int,
) {
    let mres = guard(|| {
        if !pos.is_null() {
            // SAFETY: engine passes 3 readable floats for ambient sounds.
            let origin = unsafe { Vec3::from_array([*pos, *pos.add(1), *pos.add(2)]) };
            with_sample(sample, |bytes| server::cue(hash(bytes), origin, volume));
        }
        MRES_IGNORED
    });
    set_mres(mres);
}

/// PLAYBACK_EVENT origin: HLSDK may pass NULL or g_vecZero as "use emitter
/// origin"; explicit nonzero origins are kept as-is.
///
/// # Safety
/// `origin` is null or points to 3 readable floats.
unsafe fn audible_origin(origin: *const f32, fallback: Vec3) -> Vec3 {
    if origin.is_null() {
        return fallback;
    }
    // SAFETY: caller guarantees 3 readable floats.
    let v = unsafe { Vec3::from_array([*origin, *origin.add(1), *origin.add(2)]) };
    if v == Vec3::ZERO { fallback } else { v }
}

unsafe extern "C" fn h_playback_event(
    flags: c_int,
    invoker: *const edict_t,
    event_index: c_ushort,
    delay: f32,
    origin: *mut f32,
    angles: *mut f32,
    fparam1: f32,
    fparam2: f32,
    iparam1: c_int,
    iparam2: c_int,
    bparam1: c_int,
    bparam2: c_int,
) {
    let mres = guard(|| {
        let _ = (
            flags,
            event_index,
            delay,
            angles,
            fparam1,
            fparam2,
            iparam1,
            iparam2,
            bparam1,
            bparam2,
        );
        let slot = client_slot(invoker);
        if slot > 0 {
            // SAFETY: invoker from the engine, server thread; field read only.
            let fallback: Vec3 = unsafe { (*invoker).v.origin };
            // SAFETY: origin points at 3 floats or is null (HLSDK g_vecZero case).
            let pos: Vec3 = unsafe { audible_origin(origin, fallback) };
            // fparam1/fparam2 are event payload, not loudness: the weapon comes
            // from the inventory, events with an unknown active weapon are not
            // attributable shots and are skipped. Playback events carry no
            // volume field; report full loudness.
            let wid = inventory(slot).0;
            if wid > 0 {
                server::noise(Noise {
                    slot,
                    pos,
                    kind: Kind::Shot(wid),
                    volume: 1.0,
                });
            }
        }
        MRES_IGNORED
    });
    set_mres(mres);
}

fn fill_engine_table(t: *mut enginefuncs_t) {
    // Write only hooked fields; never assume the table tail's size.
    // SAFETY: metamod-owned table, server thread.
    unsafe {
        (*t).pfnMessageBegin = Some(h_message_begin);
        (*t).pfnMessageEnd = Some(h_message_end);
        (*t).pfnWriteByte = Some(h_write_byte);
        (*t).pfnWriteChar = Some(h_write_char);
        (*t).pfnWriteShort = Some(h_write_short);
        (*t).pfnWriteLong = Some(h_write_long);
        (*t).pfnWriteAngle = Some(h_write_angle);
        (*t).pfnWriteCoord = Some(h_write_coord);
        (*t).pfnWriteString = Some(h_write_string);
        (*t).pfnCmd_Argc = Some(h_cmd_argc);
        (*t).pfnCmd_Argv = Some(h_cmd_argv);
        (*t).pfnCmd_Args = Some(h_cmd_args);
        (*t).pfnEmitSound = Some(h_emit_sound);
        (*t).pfnEmitAmbientSound = Some(h_emit_ambient_sound);
        (*t).pfnPlaybackEvent = Some(h_playback_event);
    }
}

// ---------------------------------------------------------------------------
// User message parsing -> shared inventory + server events.
// ---------------------------------------------------------------------------

struct Reader<'a> {
    b: &'a [u8],
    i: usize,
}

impl Reader<'_> {
    fn byte(&mut self) -> i32 {
        let v = self.b.get(self.i).map_or(0, |v| i32::from(*v));
        self.i += 1;
        v
    }
    fn s_byte(&mut self) -> i32 {
        let v = self.b.get(self.i).map_or(0, |v| i32::from(*v as i8));
        self.i += 1;
        v
    }
    fn string(&mut self) -> String {
        let start = self.i;
        while self.i < self.b.len() && self.b[self.i] != 0 {
            self.i += 1;
        }
        let s = String::from_utf8_lossy(&self.b[start..self.i]).into_owned();
        if self.i < self.b.len() {
            self.i += 1; // NUL (absent in a truncated message: stay in bounds)
        }
        s
    }
}

/// HLDM "Damage" payload: BYTE armor-saved, BYTE health-taken, LONG damage
/// type, then the damage origin as three coords (v*8 as i16 LE, our WriteCoord
/// encoding). Returns whether the hurt latch should arm, and the origin when
/// the hit came from a nonzero external source (fall/world damage reports a
/// zero origin and no bearing).
fn parse_damage(bytes: &[u8]) -> (bool, Option<Vec3>) {
    let latched = bytes.len() >= 2 && (bytes[0] != 0 || bytes[1] != 0);
    let origin = if bytes.len() >= 12 {
        let c = |o: usize| i16::from_le_bytes([bytes[o], bytes[o + 1]]) as f32 / 8.0;
        let v = Vec3::new(c(6), c(8), c(10));
        (v != Vec3::ZERO).then_some(v)
    } else {
        None
    };
    (latched, origin)
}
/// Parse one captured user message and apply it. Never calls into `server`
/// while holding the table borrow.
fn dispatch_message(id: i32, slot: i32, bytes: &[u8]) {
    if id <= 0 || id as usize >= 256 {
        return;
    }
    let kind = tbl(|t| {
        let mut kind = t.kinds[id as usize];
        if kind == 0 {
            resolve_kinds(t);
            kind = t.kinds[id as usize];
        }
        kind
    });
    if kind == 0 || bytes.is_empty() {
        return;
    }
    let mut r = Reader { b: bytes, i: 0 };
    let valid_slot = (1..=MAX_SLOT as i32).contains(&slot);
    match kind {
        M_WEAPONLIST => {
            let name = r.string();
            let ammo1 = r.byte().max(0) as usize;
            let _max1 = r.byte();
            let ammo2 = r.byte().max(0) as usize;
            let _max2 = r.byte();
            let _bucket = r.byte();
            let _bucket_pos = r.byte();
            let wid = r.byte();
            let _flags = r.byte();
            if (1..=MAX_SLOT as i32).contains(&wid) {
                tbl(|t| {
                    // Keep raw indexes: sentinel 255 means "no ammo here" and
                    // must not alias a valid slot.
                    t.weapons[wid as usize] = Some(WeaponDef { name, ammo1, ammo2 });
                });
            }
        }
        M_CURWEAPON => {
            let state = r.byte();
            let wid = r.byte();
            let clip = r.s_byte();
            if valid_slot && state == 1 && wid > 0 && wid <= MAX_SLOT as i32 {
                tbl(|t| {
                    let inv = &mut t.invs[slot as usize];
                    inv.active = wid as u8;
                    inv.clip = clip;
                });
            }
        }
        M_AMMOX | M_AMMOPICKUP => {
            let idx = r.byte().max(0) as usize;
            let count = r.byte();
            // Sentinel / invalid indexes (255 and other out-of-range) are
            // ignored so nothing corrupts a real ammo slot.
            if valid_slot && idx < MAX_AMMO {
                tbl(|t| {
                    let inv = &mut t.invs[slot as usize];
                    if kind == M_AMMOX {
                        inv.ammo_type[idx] = count; // authoritative absolute reserve
                    } else {
                        inv.ammo_type[idx] += count; // pickup delta; AmmoX syncs after
                    }
                });
            }
        }
        M_WEAPPICKUP => {
            let wid = r.byte();
            if valid_slot && wid > 0 {
                let name = tbl(|t| {
                    t.weapons
                        .get(wid as usize)
                        .and_then(|w| w.as_ref().cloned())
                        .map(|w| w.name)
                        .unwrap_or_else(|| format!("weapon_{wid}"))
                });
                server::pickup(slot, &name);
            }
        }
        M_ITEMPICKUP => {
            let name = r.string();
            if valid_slot {
                server::pickup(slot, &name);
            }
        }
        M_DEATHMSG => {
            let killer = r.byte();
            let victim = r.byte();
            let weapon = r.string();
            server::death(killer, victim, &weapon);
        }
        M_DAMAGE => {
            let (latched, origin) = parse_damage(bytes);
            if valid_slot {
                if latched {
                    let now = engine::time();
                    tbl(|t| t.hurt[slot as usize] = now + HURT_LATCH);
                }
                if let Some(pos) = origin {
                    // Bearing only: the message never names the attacker.
                    server::damage(slot, pos);
                }
            }
        }
        M_SAYTEXT => {
            let eid = r.byte();
            let text = r.string();
            // Strip the "Name : " prefix HLDM puts on SayText.
            let text = text
                .split_once(" : ")
                .map_or(text.as_str(), |(_, m)| m)
                .to_string();
            let h = hash(text.as_bytes());
            let now = engine::time();
            // Dedup: our own bot chat loops back through the capture hook.
            let fresh = tbl(|t| {
                if t.last_hear.0 == h && (now - t.last_hear.1).abs() < 0.5 {
                    false
                } else {
                    t.last_hear = (h, now);
                    true
                }
            });
            if fresh && eid > 0 {
                server::hear(eid, &text);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn damage_latch_expiry_and_clears() {
        TABLE.with(|t| *t.borrow_mut() = Table::new());
        TABLE.with(|t| t.borrow_mut().kinds[40] = M_DAMAGE);
        // engine::time() is 0.0 without an engine: expiry lands at +0.15s,
        // so the latch reads live right after the message.
        dispatch_message(40, 6, &[10, 20, 0, 0, 0, 0]);
        assert!(hurt_feedback(6));
        assert!(!hurt_feedback(7), "latch is per slot");
        // Disconnect-style clear: exactly that slot.
        tbl(|t| t.hurt[6] = 0.0);
        assert!(!hurt_feedback(6));
        // Empty delivery is inert (dispatch bails before the match).
        dispatch_message(40, 8, &[]);
        assert!(!hurt_feedback(8));
        // Out-of-range slots never latch.
        assert!(!hurt_feedback(0));
        assert!(!hurt_feedback(33));
    }

    #[test]
    fn damage_coords_and_zero_bytes() {
        let c = |v: f32| (v * 8.0) as i16; // WriteCoord encoding
        let mut b = vec![5u8, 20]; // save, take
        b.extend_from_slice(&7i32.to_le_bytes()); // damage type (unused here)
        b.extend_from_slice(&c(512.0).to_le_bytes());
        b.extend_from_slice(&c(-256.125).to_le_bytes());
        b.extend_from_slice(&c(0.5).to_le_bytes());
        let (latched, origin) = parse_damage(&b);
        assert!(latched);
        assert_eq!(origin, Some(Vec3::new(512.0, -256.125, 0.5)));

        // Zero bytes: no damage, no latch, no bearing.
        let (latched, origin) = parse_damage(&[0, 0, 7, 0, 0, 0]);
        assert!(!latched);
        assert_eq!(origin, None);

        // Positive damage at a zero origin (fall / world) carries no bearing.
        let (latched, origin) = parse_damage(&[0, 30, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert!(latched);
        assert_eq!(origin, None);

        // Truncated coords: latch still arms, no bearing.
        let (latched, origin) = parse_damage(&[3, 3]);
        assert!(latched);
        assert_eq!(origin, None);
    }

    #[test]
    fn playback_event_origin_fallback() {
        let fallback = Vec3::new(1.0, 2.0, 3.0);
        // SAFETY: stack buffers, valid or null pointers.
        unsafe {
            assert_eq!(audible_origin(std::ptr::null(), fallback), fallback);
            let zero = [0.0f32; 3];
            assert_eq!(audible_origin(zero.as_ptr(), fallback), fallback);
            let explicit = [9.0f32, 8.0, 7.0];
            assert_eq!(
                audible_origin(explicit.as_ptr(), fallback),
                Vec3::new(9.0, 8.0, 7.0)
            );
        }
    }

    #[test]
    fn parses_real_hldm_messages() {
        TABLE.with(|t| *t.borrow_mut() = Table::new());
        // Wire ids as GoldSrc assigns them is irrelevant: seed our kind map.
        for (id, kind) in [(32, M_WEAPONLIST), (33, M_CURWEAPON), (34, M_AMMOX)] {
            TABLE.with(|t| t.borrow_mut().kinds[id as usize] = kind);
        }
        // WeaponList: name, ammo1, max1, ammo2, max2, bucket, bucketpos, id, flags
        let mut wl = b"weapon_9mmAR\0".to_vec();
        wl.extend_from_slice(&[2, 100, 9, 10, 3, 1, 4, 0]);
        dispatch_message(32, 0, &wl);
        // CurWeapon: state, weapon id, clip (signed char)
        dispatch_message(33, 5, &[1, 4, 17]);
        // AmmoX: ammo type index, count
        dispatch_message(34, 5, &[2, 50]);

        let (active, clip, ammo) = inventory(5);
        assert_eq!((active, clip), (4, 17), "MP5 active with 17 in clip");
        assert_eq!(ammo[4], 50, "MP5 primary (9mm) reserve via ammo type 2");
        assert_eq!(ammo[0], 0, "no grenades yet");
        dispatch_message(34, 5, &[9, 3]);
        assert_eq!(
            inventory(5).2[0],
            3,
            "grenades via MP5 secondary ammo type 9"
        );

        // Truncated / undersized payloads must be inert, not panic or corrupt.
        dispatch_message(33, 5, &[1]);
        dispatch_message(32, 0, b"weapon_gauss\0");
        assert_eq!(inventory(5).0, 4);
        dispatch_message(33, 0, &[1, 4, 17]); // invalid slot: ignored
        assert_eq!(inventory(5).1, 17);
    }

    #[test]
    fn ammo_pickup_is_delta_then_ammo_x_is_authoritative() {
        TABLE.with(|t| *t.borrow_mut() = Table::new());
        for (id, kind) in [(32, M_WEAPONLIST), (34, M_AMMOX), (35, M_AMMOPICKUP)] {
            TABLE.with(|t| t.borrow_mut().kinds[id as usize] = kind);
        }
        let wl = |name: &[u8], a1: u8, a2: u8, wid: u8| {
            let mut m = name.to_vec();
            m.push(0);
            m.extend_from_slice(&[a1, 100, a2, 10, 3, 1, wid, 0]);
            m
        };
        // MP5 (9mmAR) and the 9mm pistol share ammo type 2; Gauss and Egon
        // share uranium as ammo type 8. HLDM weapon ids per GoldSrc.
        dispatch_message(32, 0, &wl(b"weapon_9mmAR", 2, 9, MP5_ID as u8));
        dispatch_message(32, 0, &wl(b"weapon_glock", 2, 255, 2));
        dispatch_message(32, 0, &wl(b"weapon_gauss", 8, 255, 9));
        dispatch_message(32, 0, &wl(b"weapon_egon", 8, 255, 10));
        dispatch_message(32, 0, &wl(b"weapon_crowbar", 255, 255, 1));

        // AmmoX is the absolute reserve...
        dispatch_message(34, 5, &[2, 50]);
        let inv = inventory(5).2;
        assert_eq!(inv[MP5_ID], 50, "9mm reserve via MP5 primary");
        assert_eq!(inv[2], 50, "9mm reserve via glock: same ammo type");
        assert_eq!(inv[0], 0, "no MP5 grenades yet");
        assert_eq!(
            inventory(5).2[1],
            0,
            "crowbar reports no ammo (255 sentinel)"
        );

        // ...AmmoPickup is only a delta on top of the current reserve.
        dispatch_message(35, 5, &[2, 10]);
        assert_eq!(
            inventory(5).2[MP5_ID],
            60,
            "pickup applied as delta, not clobber"
        );

        // A follow-up AmmoX sync is authoritative: no double counting.
        dispatch_message(34, 5, &[2, 53]);
        let inv = inventory(5).2;
        assert_eq!(inv[MP5_ID], 53, "AmmoX overwrites pickup, not adds");
        assert_eq!(inv[2], 53, "shared 9mm type stays consistent for glock");

        // Shared uranium: one AmmoX updates both Gauss and Egon.
        dispatch_message(34, 5, &[8, 20]);
        let inv = inventory(5).2;
        assert_eq!(inv[9], 20, "gauss uranium");
        assert_eq!(inv[10], 20, "egon uranium (same type)");

        // Sentinel / out-of-range indexes are inert.
        dispatch_message(34, 5, &[255, 99]);
        dispatch_message(35, 5, &[255, 99]);
        dispatch_message(34, 5, &[200, 99]);
        let inv = inventory(5).2;
        assert_eq!(inv[MP5_ID], 53, "sentinel index must not corrupt ammo");
        assert_eq!(inv[31], 0, "255 must not alias slot 31 or 0");
    }
}

// ---------------------------------------------------------------------------
// Exported ABI.
// ---------------------------------------------------------------------------

/// Metamod calls this with the real engine table + globalvars; the engine
/// module keeps them. Never touch it from Meta_Attach.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn GiveFnptrsToDll(
    pengfuncs: *mut enginefuncs_t,
    p_globals: *mut globalvars_t,
) {
    guard(|| unsafe { engine::init_engine(pengfuncs, p_globals) });
}

/// Old-style game dll interface (also used by metamod via META_FUNCTIONS).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn GetEntityAPI(t: *mut DLL_FUNCTIONS, iv: c_int) -> c_int {
    guard(|| {
        if t.is_null() || iv != DLL_INTERFACE_VERSION {
            return 0;
        }
        fill_dll_table(t);
        1
    })
}

/// HL SDK2 interface (metamod merges: unwritten fields stay NULL = no hook).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn GetEntityAPI2(t: *mut DLL_FUNCTIONS, iv: *mut c_int) -> c_int {
    guard(|| {
        if t.is_null() || iv.is_null() || unsafe { *iv } != DLL_INTERFACE_VERSION {
            return 0;
        }
        fill_dll_table(t);
        1
    })
}

/// Engine function interception (metamod merges: unwritten fields stay NULL).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn GetEngineFunctions(t: *mut enginefuncs_t, iv: *mut c_int) -> c_int {
    guard(|| {
        if t.is_null() || iv.is_null() || unsafe { *iv } != ENGINE_INTERFACE_VERSION {
            return 0;
        }
        fill_engine_table(t);
        1
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Meta_Init() {
    // Nothing needed before Query; kept for the 5:13 protocol.
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Meta_Query(
    ifvers: *mut c_char,
    plinfo: *mut *mut PluginInfo,
    mutil: *mut MutilFuncs,
) -> c_int {
    guard(|| {
        if ifvers.is_null() || plinfo.is_null() || mutil.is_null() {
            return 0;
        }
        // Accept any metamod 5.x; we only rely on 5:13 utilities.
        // SAFETY: metamod passes a NUL-terminated version string.
        let their_major = unsafe { CStr::from_ptr(ifvers) }
            .to_string_lossy()
            .split(':')
            .next()
            .unwrap_or("")
            .to_string();
        if their_major != "5" {
            return 0;
        }
        sh().mutil.set(mutil);
        // SAFETY: metamod-owned out-pointer, server thread.
        unsafe {
            *plinfo = addr_of!(INFO) as *mut PluginInfo;
        }
        1
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Meta_Attach(
    _now: c_int,
    ft: *mut MetaFunctions,
    mg: *mut MetaGlobals,
    gamedll: *mut GamedllFuncs,
) -> c_int {
    guard(|| {
        if ft.is_null() {
            return 0;
        }
        let s = sh();
        s.mg.set(mg);
        s.attached.set(true);
        s.down.set(false);
        // SAFETY: metamod-owned structures, server thread.
        unsafe {
            if !gamedll.is_null() {
                s.gamedll.set((*gamedll).dllapi_table);
            }
            let call = if s.mutil.get().is_null() {
                None
            } else {
                (*s.mutil.get()).call_game_entity
            };
            if let (Some(call), false) = (call, s.gamedll.get().is_null()) {
                engine::init_game(s.gamedll.get(), call, plid());
            }
            (*ft) = MetaFunctions {
                get_entity_api: Some(GetEntityAPI),
                get_entity_api_post: None,
                get_entity_api2: Some(GetEntityAPI2),
                get_entity_api2_post: None,
                get_newdll_functions: None,
                get_newdll_functions_post: None,
                get_engine_functions: Some(GetEngineFunctions),
                get_engine_functions_post: None,
            };
        }
        1
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Meta_Detach(_now: c_int, _reason: c_int) -> c_int {
    guard(|| {
        let s = sh();
        if !s.attached.get() {
            return 0;
        }
        if !s.down.get() {
            s.down.set(true);
            server::shutdown();
        }
        s.attached.set(false);
        CMDS.set(false);
        s.mg.set(null_mut());
        s.gamedll.set(null_mut());
        1
    })
}
