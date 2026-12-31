//! Stock HLDM item scoring: which pickups are worth a trip right now.
//!
//! Value scale matches the goal scores elsewhere (0..~120): longjump 95,
//! gauss 90, armor 85, RPG 75, crossbow 70, shotgun 65, generic ammo 40.
//! Only visible state (`Player.ammo`, `weapons`, `health`, `armor`) is used;
//! charger charge levels and other hidden state are never assumed.

use crate::world::{Item, Player, Profile};

/// One weapon family: canonical classname plus aliases, GoldSrc weapon id
/// (bit index == id), fresh-pickup desirability, and the maximum reserve
/// HLDM lets you carry (`dlls/weapons.h`, HLSDK).
///
/// Reserve slots in `Player.ammo` (index == weapon id) exist only for guns
/// the plugin tracks; consumables (grenade / tripmine / satchel / snark)
/// keep their count at their own `ammo[id]` slot. `ammo[0]` is the MP5
/// AR-grenade pool.
type WeaponDef = (&'static str, u32, &'static [&'static str], f32, i32);

const WEAPONS: &[WeaponDef] = &[
    ("weapon_crowbar", 1, &[], 10.0, 0),
    ("weapon_9mmhandgun", 2, &["weapon_glock"], 20.0, 250),
    ("weapon_357", 3, &[], 55.0, 36),
    ("weapon_9mmAR", 4, &["weapon_mp5"], 60.0, 250),
    ("weapon_crossbow", 6, &[], 70.0, 50),
    ("weapon_shotgun", 7, &[], 65.0, 125),
    ("weapon_rpg", 8, &[], 75.0, 5),
    ("weapon_gauss", 9, &[], 90.0, 100),
    ("weapon_egon", 10, &[], 60.0, 100),
    ("weapon_hornetgun", 11, &[], 15.0, 0),
    ("weapon_handgrenade", 12, &[], 30.0, 10),
    ("weapon_tripmine", 13, &[], 30.0, 5),
    ("weapon_satchel", 14, &[], 35.0, 5),
    ("weapon_snark", 15, &[], 25.0, 15),
];

/// Ammo entity -> reserve slots it refills and aliases. A slot weapon must
/// be owned for the box to be worth taking. `ammo_gaussclip` is uranium,
/// shared by the gauss and the egon; the 9mm aliases all refill the same
/// pool, `ammo_ARgrenades` only the MP5 grenade pool at `ammo[0]`.
type AmmoDef = (&'static str, &'static [usize], i32, &'static [&'static str]);

const AMMO: &[AmmoDef] = &[
    (
        "ammo_9mmclip",
        &[2, 4],
        250,
        &[
            "ammo_glockclip",
            "ammo_9mmbox",
            "ammo_9mmAR",
            "ammo_mp5clip",
        ],
    ),
    ("ammo_357", &[3], 36, &[]),
    ("ammo_buckshot", &[7], 125, &[]),
    ("ammo_crossbow", &[6], 50, &[]),
    ("ammo_rpgclip", &[8], 5, &[]),
    ("ammo_gaussclip", &[9, 10], 100, &[]),
    ("ammo_ARgrenades", &[0], 10, &["ammo_mp5grenades"]),
];

/// Baseline score for an ammo box when the matching reserve is empty.
const AMMO_BASE: f32 = 40.0;
/// Baseline score for armor when fully missing (battery / recharge).
const ARMOR_BASE: f32 = 85.0;
/// Baseline score for health when fully missing (kit / health charger).
const HEALTH_BASE: f32 = 85.0;
/// MP5 AR-grenade reserve slot (mirrors the plugin mapping).
const GRENADE_SLOT: usize = 0;
/// Weapon id of the MP5: the AR-grenade pool's owner.
const MP5_ID: u32 = 4;

fn owned(me: &Player, id: u32) -> bool {
    // The inventory bit can lag the held gun; the active weapon is proof
    // enough of ownership.
    me.weapons & (1 << id) != 0 || me.active as u32 == id
}

/// How full the emptiest view of a shared pool is: slots mirror one ammo
/// type, so the fullest slot is the honest pool level.
fn pool_missing(me: &Player, slots: &[usize], cap: i32) -> f32 {
    slots
        .iter()
        .map(|&s| (cap - me.ammo[s]).max(0))
        .min()
        .unwrap_or(0) as f32
}

/// Codex builds the optimal kit: top-tier weapons, jump module, armor.
fn codex(profile: &Profile, classname: &str) -> bool {
    profile.name.ends_with("Codex")
        && matches!(
            classname,
            "weapon_gauss"
                | "weapon_rpg"
                | "weapon_crossbow"
                | "weapon_egon"
                | "item_longjump"
                | "item_battery"
                | "func_recharge"
                | "item_wallbattery"
        )
}

/// Raw score of picking this item up now; 0 = not at all. Callers decide
/// whether unavailable (already taken) items may still be pursued.
pub(crate) fn value(it: &Item, me: &Player, profile: &Profile) -> f32 {
    let c = it.classname.as_str();
    let v = match c {
        // Consumables refill: worth exactly how much we are missing.
        "item_healthkit" | "item_healthcharger" | "func_healthcharger" => {
            if me.health >= 100.0 {
                0.0
            } else {
                HEALTH_BASE * (1.0 - me.health / 100.0)
            }
        }
        "item_battery" | "func_recharge" | "item_wallbattery" => {
            if me.armor >= 100.0 {
                0.0
            } else {
                ARMOR_BASE * (1.0 - me.armor / 100.0)
            }
        }
        "item_longjump" => {
            if me.longjump {
                0.0
            } else {
                95.0
            }
        }
        _ => {
            if let Some(&(_, id, _, base, cap)) = WEAPONS
                .iter()
                .find(|(w, _, a, _, _)| *w == c || a.contains(&c))
            {
                if owned(me, id) {
                    // No duplicate weapons; consumables may be topped up.
                    if id < 12 {
                        return 0.0;
                    }
                    let have = me.ammo[id as usize];
                    return base * ((cap - have).max(0) as f32) / cap as f32;
                }
                // Marksman kit scales with aim, brawling kit with aggression.
                let stat = if matches!(id, 3 | 6 | 9) {
                    profile.aim as f32
                } else if matches!(id, 4 | 7 | 12 | 13 | 14) {
                    profile.aggression as f32
                } else {
                    5.0
                };
                base * (0.85 + stat * 0.03)
            } else if let Some(&(_, slots, cap, _)) =
                AMMO.iter().find(|(a, _, _, al)| *a == c || al.contains(&c))
            {
                // Box only helps a weapon we actually carry; the AR-grenade
                // slot belongs to the MP5.
                let owner_ok = if slots == &[GRENADE_SLOT] {
                    owned(me, MP5_ID)
                } else {
                    slots.iter().any(|&s| owned(me, s as u32))
                };
                if !owner_ok {
                    return 0.0;
                }
                AMMO_BASE * pool_missing(me, slots, cap) / cap as f32
            } else {
                0.0
            }
        }
    };
    if codex(profile, c) { v * 1.2 } else { v }
}

/// HLDM respawn timings (seconds, per `multiplay_gamerules.cpp`): weapons
/// and ammo come back after 20 s, items after 30 s; the health charger
/// drips back over a minute, the HEV charger over 30 s.
pub(crate) fn respawn_time(classname: &str) -> f32 {
    match classname {
        "item_healthcharger" | "func_healthcharger" => 60.0,
        "func_recharge" | "item_wallbattery" => 30.0,
        c if c.starts_with("weapon_") || c.starts_with("ammo_") => 20.0,
        _ => 30.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    fn profile(name: &str, aim: u8, aggr: u8) -> Profile {
        Profile {
            name: name.into(),
            model: String::new(),
            aim,
            aggression: aggr,
            senses: 5,
            chat: 5,
        }
    }

    fn me(health: f32, armor: f32, weapons: u32, ammo: [i32; 32]) -> Player {
        Player {
            pos: Vec3::ZERO,
            health,
            armor,
            weapons,
            ammo,
            ..Player::default()
        }
    }

    fn item(classname: &str) -> Item {
        Item {
            id: 1,
            pos: Vec3::ZERO,
            classname: classname.into(),
            available: true,
        }
    }

    const NONE: [i32; 32] = [0; 32];

    #[test]
    fn baselines_for_a_naked_spawn() {
        let p = profile("Bot", 5, 5);
        let b = me(100.0, 0.0, 0, NONE);
        let cases = [
            ("item_longjump", 95.0),
            ("weapon_gauss", 90.0),
            ("item_battery", 85.0),
            ("weapon_rpg", 75.0),
            ("weapon_crossbow", 70.0),
            ("weapon_shotgun", 65.0),
        ];
        for (c, want) in cases {
            let v = value(&item(c), &b, &p);
            assert!((v - want).abs() < 0.01, "{c} -> {v}, want {want}");
        }
    }

    #[test]
    fn classnames_and_aliases_price_identically() {
        let p = profile("Bot", 5, 5);
        let b = me(100.0, 0.0, 0, NONE);
        let pairs = [
            ("weapon_9mmhandgun", "weapon_glock"),
            ("weapon_9mmAR", "weapon_mp5"),
            ("ammo_9mmclip", "ammo_glockclip"),
            ("ammo_9mmclip", "ammo_9mmbox"),
            ("ammo_9mmclip", "ammo_9mmAR"),
            ("ammo_9mmclip", "ammo_mp5clip"),
            ("ammo_ARgrenades", "ammo_mp5grenades"),
        ];
        for (a, b2) in pairs {
            assert_eq!(
                value(&item(a), &b, &p),
                value(&item(b2), &b, &p),
                "{a} vs {b2}"
            );
        }
    }

    #[test]
    fn owned_weapons_are_worthless_including_hornet() {
        let p = profile("Bot", 5, 5);
        let mut a = NONE;
        a[2] = 250; // glock reserve full
        a[7] = 125; // shotgun buckshot reserve full
        let held = me(100.0, 0.0, (1 << 11) | (1 << 7) | (1 << 2), a);
        for c in ["weapon_hornetgun", "weapon_shotgun", "weapon_glock"] {
            assert_eq!(value(&item(c), &held, &p), 0.0, "{c}");
        }
        // The active weapon counts as owned even when its bit is missing:
        // the gun itself is worthless, but its dry reserve still pays.
        let mut active = me(100.0, 0.0, 0, NONE);
        active.active = 7;
        assert_eq!(value(&item("weapon_shotgun"), &active, &p), 0.0);
        assert!((value(&item("ammo_buckshot"), &active, &p) - 40.0).abs() < 0.01);
        // A full reserve through the active weapon leaves nothing to gain.
        let mut full = me(100.0, 0.0, 0, NONE);
        full.active = 7;
        full.ammo[7] = 125;
        assert_eq!(value(&item("ammo_buckshot"), &full, &p), 0.0);
        // No false positives: an unrelated active id owns nothing.
        let mut other = me(100.0, 0.0, 0, NONE);
        other.active = 5;
        assert_eq!(value(&item("ammo_buckshot"), &other, &p), 0.0);
        let mut lj = me(100.0, 0.0, 0, NONE);
        lj.longjump = true;
        assert_eq!(value(&item("item_longjump"), &lj, &p), 0.0);
    }

    #[test]
    fn full_reserves_and_full_meters_zero_out() {
        let p = profile("Bot", 5, 5);
        let mut a = NONE;
        a[9] = 100; // uranium full
        let g = me(100.0, 0.0, 1 << 9, a);
        assert_eq!(value(&item("ammo_gaussclip"), &g, &p), 0.0);
        let full = me(100.0, 100.0, 0, NONE);
        assert_eq!(value(&item("item_battery"), &full, &p), 0.0);
        assert_eq!(value(&item("item_healthkit"), &full, &p), 0.0);
        assert_eq!(value(&item("func_recharge"), &full, &p), 0.0);
    }

    #[test]
    fn consumables_refill_proportionally() {
        let p = profile("Bot", 5, 5);
        let hurt = me(50.0, 25.0, 0, NONE);
        assert!((value(&item("item_healthkit"), &hurt, &p) - 42.5).abs() < 0.01);
        assert!((value(&item("item_battery"), &hurt, &p) - 63.75).abs() < 0.01);
    }

    #[test]
    fn ammo_needs_its_weapon_and_shared_uranium_counts_egon() {
        let p = profile("Bot", 5, 5);
        let dry = me(100.0, 0.0, 0, NONE);
        assert_eq!(value(&item("ammo_gaussclip"), &dry, &p), 0.0);
        assert_eq!(value(&item("ammo_buckshot"), &dry, &p), 0.0);
        let egon = me(100.0, 0.0, 1 << 10, NONE);
        assert!(value(&item("ammo_gaussclip"), &egon, &p) > 0.0);
        // 9mm boxes are the bullet pool, not grenades: a full pool through
        // either shared slot means no value.
        let mut a = NONE;
        a[2] = 250;
        let glock = me(100.0, 0.0, (1 << 2) | (1 << 4), a);
        assert_eq!(value(&item("ammo_9mmAR"), &glock, &p), 0.0);
    }

    #[test]
    fn crossbow_bolts_follow_the_hlsdk_cap_of_fifty() {
        let p = profile("Bot", 5, 5);
        let dry = me(100.0, 0.0, 1 << 6, NONE);
        let v = value(&item("ammo_crossbow"), &dry, &p);
        assert!((v - 40.0).abs() < 0.01, "{v}");
        let mut a = NONE;
        a[6] = 25;
        let half = me(100.0, 0.0, 1 << 6, a);
        assert!((value(&item("ammo_crossbow"), &half, &p) - 20.0).abs() < 0.01);
    }

    #[test]
    fn ar_grenade_box_is_the_mp5_grenade_pool() {
        let p = profile("Bot", 5, 5);
        let mp5 = me(100.0, 0.0, 1 << 4, NONE);
        let v = value(&item("ammo_ARgrenades"), &mp5, &p);
        assert!((v - 40.0).abs() < 0.01);
        let mut a = NONE;
        a[0] = 10;
        let stocked = me(100.0, 0.0, 1 << 4, a);
        assert_eq!(value(&item("ammo_mp5grenades"), &stocked, &p), 0.0);
        // No MP5, no reason to carry grenades.
        assert_eq!(
            value(&item("ammo_ARgrenades"), &me(100.0, 0.0, 0, NONE), &p),
            0.0
        );
        // 9mm full through the MP5 slot zeroes the shared pool even while
        // the pistol slot still reads empty: the fullest slot is honest.
        let mut b = NONE;
        b[4] = 250;
        let bullets_full = me(100.0, 0.0, (1 << 2) | (1 << 4), b);
        assert_eq!(value(&item("ammo_9mmclip"), &bullets_full, &p), 0.0);
        // AR grenades are a separate pool: dry grenades still pay.
        assert!((value(&item("ammo_ARgrenades"), &bullets_full, &p) - 40.0).abs() < 0.01);
    }

    #[test]
    fn owned_consumables_top_up_to_the_limit() {
        let p = profile("Bot", 5, 5);
        let mut a = NONE;
        a[12] = 4; // four of ten hand grenades
        let g = me(100.0, 0.0, 1 << 12, a);
        assert!((value(&item("weapon_handgrenade"), &g, &p) - 18.0).abs() < 0.01);
        let t = me(100.0, 0.0, 1 << 13, NONE); // tripmine id 13, none carried
        assert!((value(&item("weapon_tripmine"), &t, &p) - 30.0).abs() < 0.01);
        let mut s = NONE;
        s[14] = 5; // satchel id 14, full
        let sat = me(100.0, 0.0, 1 << 14, s);
        assert_eq!(value(&item("weapon_satchel"), &sat, &p), 0.0);
        let mut n = NONE;
        n[15] = 10; // snark id 15, five short
        let snark = me(100.0, 0.0, 1 << 15, n);
        assert!((value(&item("weapon_snark"), &snark, &p) - 25.0 * 5.0 / 15.0).abs() < 0.01);
    }

    #[test]
    fn profile_tunes_marksman_and_brawler_kit() {
        let naked = me(100.0, 0.0, 0, NONE);
        let sharp = profile("Bot", 10, 1);
        let brute = profile("Bot", 1, 10);
        assert!(
            value(&item("weapon_gauss"), &naked, &sharp)
                > value(&item("weapon_gauss"), &naked, &brute)
        );
        assert!(
            value(&item("weapon_shotgun"), &naked, &brute)
                > value(&item("weapon_shotgun"), &naked, &sharp)
        );
    }

    #[test]
    fn codex_prefers_the_optimal_kit() {
        let naked = me(100.0, 0.0, 0, NONE);
        let other = profile("Bot", 5, 5);
        let codex = profile("[42] GPT-5.2-Codex", 5, 5);
        for c in [
            "weapon_gauss",
            "item_longjump",
            "item_battery",
            "weapon_rpg",
        ] {
            assert!(
                value(&item(c), &naked, &codex) > value(&item(c), &naked, &other),
                "{c}"
            );
        }
        // Shotgun is not part of the prestige kit: no bonus.
        assert_eq!(
            value(&item("weapon_shotgun"), &naked, &codex),
            value(&item("weapon_shotgun"), &naked, &other)
        );
    }

    #[test]
    fn unknown_classnames_are_free() {
        let p = profile("Bot", 5, 5);
        let b = me(100.0, 0.0, 0, NONE);
        assert_eq!(value(&item("monster_cockroach"), &b, &p), 0.0);
        assert_eq!(value(&item("ammo_uranium"), &b, &p), 0.0);
    }

    #[test]
    fn respawn_table_matches_multiplay_gamerules() {
        assert_eq!(respawn_time("weapon_gauss"), 20.0);
        assert_eq!(respawn_time("weapon_hornetgun"), 20.0);
        assert_eq!(respawn_time("ammo_gaussclip"), 20.0);
        assert_eq!(respawn_time("item_healthkit"), 30.0);
        assert_eq!(respawn_time("item_battery"), 30.0);
        assert_eq!(respawn_time("item_longjump"), 30.0);
        assert_eq!(respawn_time("item_healthcharger"), 60.0);
        assert_eq!(respawn_time("func_healthcharger"), 60.0);
        assert_eq!(respawn_time("func_recharge"), 30.0);
        assert_eq!(respawn_time("item_wallbattery"), 30.0);
        assert_eq!(respawn_time("something_else"), 30.0);
    }
}
