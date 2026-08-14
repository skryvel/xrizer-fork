//! Per-game workarounds keyed on the game's executable name, in the spirit
//! of GPU driver application profiles. Environment variables always override
//! the corresponding quirk.

use std::sync::OnceLock;

#[derive(Debug, Default, Clone, Copy)]
pub struct Quirks {
    /// Don't expose generic trackers to this game. Trackers identify as Vive
    /// Trackers, which some games sniff to pick a controller scheme (e.g.
    /// SUPERHOT VR switches to its Vive scheme - where dropping items
    /// requires a trackpad - when it sees one).
    pub no_generic_trackers: bool,

    /// Report linear velocities computed from position deltas instead of the
    /// runtime's. Some runtimes under-report linear velocity (measured ~0.43x
    /// on WiVRn), which makes throwing objects nearly impossible in games that
    /// use controller velocity for it. Position-derived velocities stay
    /// correct even on runtimes without the problem, just redundant.
    /// Env override: XRIZER_SYNTHESIZED_VELOCITY=1/0.
    pub synthesized_velocity: bool,
}

/// Tracking glitches can teleport the controller for a frame; without a cap, a
/// synthesized velocity happily turns that into a rocket-powered throw.
/// Slightly above the fastest plausible human hand speed.
pub const MAX_SYNTHESIZED_SPEED: f32 = 12.0;

/// Same idea for angular velocity: a hand rotating faster than this is a
/// tracking glitch, not a wrist.
pub const MAX_SYNTHESIZED_ANGULAR_SPEED: f32 = 50.0;

/// Whether to report linear velocities computed from position deltas, honouring
/// the XRIZER_SYNTHESIZED_VELOCITY override.
pub fn synthesized_velocity() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        env_override("XRIZER_SYNTHESIZED_VELOCITY").unwrap_or(get().synthesized_velocity)
    })
}

/// Whether the seated zero pose gets placed at the user's head instead of being
/// left wherever the runtime's LOCAL space happens to sit.
/// Env override: XRIZER_SEATED_ZERO_AT_HEAD=1/0.
pub fn seated_zero_at_head() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_override("XRIZER_SEATED_ZERO_AT_HEAD").unwrap_or(true))
}

/// Whether the automatic seated zero pose also recentres the direction the user
/// is facing. Off by default: it fires during startup, so it would make
/// whichever way the head happened to point become the world's forward. Useful
/// when the runtime's forward is wrong and you can face your play direction
/// while the game loads. Env override: XRIZER_SEATED_ZERO_YAW=1/0.
pub fn seated_zero_yaw() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_override("XRIZER_SEATED_ZERO_YAW").unwrap_or(false))
}

/// Whether a controller stays connected while its interaction profile reads
/// null. Runtimes can report null for a poll or two mid-switch, and unplugging
/// the controller for that frame sprays deactivate/activate events at the game.
/// Env override: XRIZER_KEEP_CONTROLLERS_CONNECTED=1/0.
pub fn keep_controllers_connected() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_override("XRIZER_KEEP_CONTROLLERS_CONNECTED").unwrap_or(false))
}

/// How long a freshly started session waits for a real interaction profile
/// before it accepts khr/simple_controller. Runtimes report the simple profile
/// first and upgrade a few seconds later (measured ~6s on WiVRn), but games
/// read the controller properties once, when the controller connects. A game
/// that reads them during that window sees render model "generic_controller"
/// and controller type "<unknown>", and picks a controller scheme meant for a
/// device with no thumbstick - Skyrim VR ends up with dead menu navigation.
/// Env override: XRIZER_SIMPLE_PROFILE_GRACE_MS, where 0 disables the wait.
pub fn simple_profile_grace() -> std::time::Duration {
    static GRACE: OnceLock<std::time::Duration> = OnceLock::new();
    *GRACE.get_or_init(|| {
        let ms = env_override_u64("XRIZER_SIMPLE_PROFILE_GRACE_MS").unwrap_or(8000);
        std::time::Duration::from_millis(ms)
    })
}

/// A boolean environment override, if one is set. Anything other than 1/true
/// disables the quirk, so a game profile can be turned off as well as on.
fn env_override(var: &str) -> Option<bool> {
    let value = std::env::var(var).ok()?;
    let value = value.trim();
    Some(value == "1" || value.eq_ignore_ascii_case("true"))
}

/// A numeric environment override, if one is set and parses.
fn env_override_u64(var: &str) -> Option<u64> {
    std::env::var(var).ok()?.trim().parse().ok()
}

pub fn get() -> Quirks {
    static QUIRKS: OnceLock<Quirks> = OnceLock::new();
    *QUIRKS.get_or_init(|| {
        let Some(exe) = game_exe_name() else {
            return Quirks::default();
        };

        let quirks = match exe.to_lowercase().as_str() {
            "superhotvr.exe" => Quirks {
                no_generic_trackers: true,
                ..Default::default()
            },
            // Half-Life 2: VR Mod (and episodes) computes throws from hand velocity
            "hl2.exe" => Quirks {
                synthesized_velocity: true,
                ..Default::default()
            },
            _ => Quirks::default(),
        };

        if quirks.no_generic_trackers || quirks.synthesized_velocity {
            log::info!("Applying game quirks for {exe}: {quirks:?}");
        }
        quirks
    })
}

/// The basename of the game's executable. Wine rewrites argv[0] to the
/// Windows path of the .exe, so this works for Proton games too.
fn game_exe_name() -> Option<String> {
    let cmdline = std::fs::read_to_string("/proc/self/cmdline")
        .ok()
        .and_then(|args| {
            args.split('\0').next().map(|argv0| {
                argv0
                    .rsplit(['/', '\\'])
                    .next()
                    .unwrap_or(argv0)
                    .to_string()
            })
        });

    cmdline
        .filter(|name| !name.is_empty())
        .or_else(|| {
            // comm is truncated to 15 characters, but it's better than nothing.
            std::fs::read_to_string("/proc/self/comm")
                .ok()
                .map(|s| s.trim().to_string())
        })
        .filter(|name| !name.is_empty())
}

#[cfg(test)]
mod tests {
    #[test]
    fn exe_name_resolves() {
        // The test runner is a normal Linux process, so this should always
        // produce something.
        assert!(super::game_exe_name().is_some());
    }
}
