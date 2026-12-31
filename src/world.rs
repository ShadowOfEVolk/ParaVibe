//! World geometry and entity views. Safe types shared by all modules.

use glam::Vec3;

/// Ray/hull trace result against the world.
#[derive(Clone, Copy, Debug, Default)]
pub struct Trace {
    pub fraction: f32,
    pub end: Vec3,
    pub normal: Vec3,
    pub start_solid: bool,
    pub all_solid: bool,
    pub hit: i32, // edict index, 0 = world
}

pub trait Geometry {
    fn trace(&self, from: Vec3, to: Vec3) -> Trace;
    fn sound_trace(&self, from: Vec3, to: Vec3) -> Trace {
        self.trace(from, to)
    }
    fn hull(&self, from: Vec3, to: Vec3, duck: bool) -> Trace;
    fn hazardous(&self, point: Vec3) -> bool;
    fn unsafe_path(&self, from: Vec3, to: Vec3) -> bool {
        liquid_path(from, to, |p| self.hazardous(p))
    }
}

/// Point contents cannot be swept like a solid hull. Sample the walk up to
/// and including the destination, not the starting point we need to leave.
pub(crate) fn liquid_path(from: Vec3, to: Vec3, mut hazardous: impl FnMut(Vec3) -> bool) -> bool {
    let steps = (from.distance(to) / 16.0).ceil().max(1.0) as usize;
    (1..steps).any(|i| hazardous(from.lerp(to, i as f32 / steps as f32))) || hazardous(to)
}

/// Bot personality parsed from characters.cfg.
#[derive(Clone, Debug)]
pub struct Profile {
    pub name: String,
    pub model: String,
    pub aim: u8,        // 1..=10
    pub aggression: u8, // 1..=10
    pub senses: u8,     // 1..=10
    pub chat: u8,       // 1..=10
}

/// Player entity view.
#[derive(Clone, Copy, Debug, Default)]
pub struct Player {
    pub slot: i32,
    pub pos: Vec3,
    pub eye: Vec3,
    pub velocity: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub zoomed: bool,
    pub health: f32,
    pub armor: f32,
    pub weapons: u32,
    pub active: u8,
    pub ammo: [i32; 32], // indexed by weapon
    pub clip: i32,
    pub longjump: bool,
    pub alive: bool,
    pub grounded: bool,
    pub water: i32,
    pub ladder: bool,
    pub team: i32,
    pub ducked: bool,
    pub max_speed: f32,
    pub userid: i32,
    pub fake: bool,
    pub proxy: bool,
    /// GoldSrc observer (FL_SPECTATOR, or iuser1 > 0 while nonsolid).
    pub spectator: bool,
    /// Stable nonzero name hash (engine::opponent_key); 0 = no identity.
    pub identity: u64,
    /// This slot took damage within the last ~0.15 s (Damage message latch
    /// or a positive dmg_take caught in the snapshot). No amount attached.
    pub hurt_feedback: bool,
}

/// Pickup item view.
#[derive(Clone, Debug, Default)]
pub struct Item {
    pub id: i32,
    pub pos: Vec3,
    pub classname: String,
    pub available: bool,
}

/// Per-frame bot output handed to engine drive.
#[derive(Clone, Debug, Default)]
pub struct Action {
    pub angles: Vec3,
    pub forward: f32,
    pub side: f32,
    pub up: f32,
    pub buttons: u16,
    pub selection: Option<&'static str>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_sensible() {
        let t = Trace::default();
        assert_eq!(t.hit, 0);
        let p = Player::default();
        assert!(!p.alive && !p.fake && !p.spectator && !p.proxy && p.slot == 0);
    }

    #[test]
    fn action_default_selection_none() {
        assert!(Action::default().selection.is_none());
    }
}
