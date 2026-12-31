//! Runtime configuration: paravibe.toml settings + characters.cfg profiles.

use crate::world::Profile;
use std::path::Path;

#[derive(Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct TomlSettings {
    bot_count: Option<usize>,
    reserve_slots: Option<usize>,
    seed: Option<u64>,
    chat_enabled: Option<bool>,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub profiles: Vec<Profile>,
    pub bot_count: usize,
    pub reserve_slots: usize,
    pub seed: u64,
    pub chat_enabled: bool,
}

/// Read a leading quoted string, advancing `rest` past it. None if malformed.
fn quoted(rest: &mut &str) -> Option<String> {
    let after = rest.trim_start().strip_prefix('"')?;
    let end = after.find('"')?;
    let value = after[..end].to_string();
    *rest = &after[end + 1..];
    Some(value)
}

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 31
        && !name.chars().any(|c| c.is_control())
        && !name.contains(['/', '\\', ';', '%', '"'])
}

fn valid_model(model: &str) -> bool {
    !model.is_empty()
        && model.len() <= 31
        && model.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Parse a characters.cfg line: `"name" "model" aim aggression senses chat [# comment]`.
/// Returns None for blank/comment-only lines.
fn parse_profile_line(line: &str) -> Option<Result<Profile, String>> {
    let line = line.trim_start();
    if line.is_empty() || line.starts_with('#') {
        return None;
    }
    let mut rest = line;
    let bad = |rest: &str, why: &str| Some(Err(format!("{why}: {rest:?}")));

    let name = quoted(&mut rest)?;
    let model = quoted(&mut rest)?;
    let mut nums = rest.trim().split_whitespace();
    let mut vals = [0u8; 4];
    for slot in &mut vals {
        let Some(tok) = nums.next() else {
            return bad(rest, "too few numbers");
        };
        match tok.parse::<u8>() {
            Ok(v) => *slot = v,
            Err(_) => return bad(tok, "not a number"),
        }
    }
    let [aim, aggression, senses, chat] = vals;
    // Anything left over must be a trailing comment.
    if let Some(extra) = nums.next() {
        if !extra.starts_with('#') {
            return bad(extra, "unexpected token");
        }
    }
    for (field, v) in [
        ("aim", aim),
        ("aggression", aggression),
        ("senses", senses),
        ("chat", chat),
    ] {
        if !(1..=10).contains(&v) {
            return bad(&v.to_string(), &format!("{field} out of range"));
        }
    }
    if !valid_name(&name) || !safe_rel_path(&name) {
        return bad(&name, "invalid character name");
    }
    if !valid_model(&model) {
        return bad(&model, "invalid model");
    }
    Some(Ok(Profile {
        name,
        model,
        aim,
        aggression,
        senses,
        chat,
    }))
}

/// Reject anything that would escape the personality directory when a profile
/// name is resolved to `<name>.txt`. Applied to every parsed profile name.
fn safe_rel_path(name: &str) -> bool {
    !name.is_empty()
        && !name.contains('\0')
        && !name.contains("..")
        && !name.starts_with('/')
        && !name.contains('\\')
}

impl Config {
    /// Load settings from `<dir>/paravibe.toml` and profiles from `<dir>/characters.cfg`.
    pub fn load(dir: &Path) -> Result<Self, String> {
        let toml_path = dir.join("paravibe.toml");
        let raw = std::fs::read_to_string(&toml_path)
            .map_err(|e| format!("reading {}: {e}", toml_path.display()))?;
        let settings: TomlSettings =
            toml::from_str(&raw).map_err(|e| format!("parsing {}: {e}", toml_path.display()))?;

        let cfg_path = dir.join("characters.cfg");
        let text = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("reading {}: {e}", cfg_path.display()))?;
        let mut profiles = Vec::new();
        for line in text.lines() {
            match parse_profile_line(line) {
                Some(Ok(p)) => {
                    if profiles.iter().any(|q: &Profile| q.name == p.name) {
                        return Err(format!("duplicate character name: {}", p.name));
                    }
                    profiles.push(p);
                }
                Some(Err(e)) => return Err(format!("{}: {e}", cfg_path.display())),
                None => {}
            }
        }
        if profiles.is_empty() {
            return Err("no profiles in characters.cfg".into());
        }

        let bot_count = settings.bot_count.unwrap_or(3);
        let reserve_slots = settings.reserve_slots.unwrap_or(1);
        if reserve_slots == 0 {
            return Err("reserve_slots must be >= 1".into());
        }
        if bot_count == 0 || bot_count > 3 {
            return Err("bot_count must be 1..=3".into());
        }
        if bot_count > profiles.len() {
            return Err(format!(
                "bot_count {bot_count} exceeds the {len} defined profile(s)",
                len = profiles.len()
            ));
        }

        Ok(Config {
            profiles,
            bot_count,
            reserve_slots,
            seed: settings.seed.unwrap_or(42),
            chat_enabled: settings.chat_enabled.unwrap_or(true),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn parses_quoted_lines() {
        let p = parse_profile_line(r#""[42] GPT-5.2"    "gordon"   6   5   7  10"#)
            .unwrap()
            .unwrap();
        assert_eq!(p.name, "[42] GPT-5.2");
        assert_eq!(p.model, "gordon");
        assert_eq!((p.aim, p.aggression, p.senses, p.chat), (6, 5, 7, 10));
    }

    #[test]
    fn skips_comments_and_blank() {
        assert!(parse_profile_line("# Name  Model").is_none());
        assert!(parse_profile_line("").is_none());
        assert!(parse_profile_line("   ").is_none());
    }

    #[test]
    fn rejects_bad_lines() {
        let bad = |s: &str| parse_profile_line(s).unwrap().unwrap_err();
        assert!(bad(r#""x" "y" 0 5 5 5"#).contains("aim")); // out of range
        assert!(bad(r#""x" "y" 5 5 5 5 9"#).contains("unexpected"));
        assert!(bad(r#""x" "y" 5 5 5"#).is_empty() == false); // too few numbers
        assert!(bad(r#""x" "mo del" 5 5 5 5"#).contains("model"));
        assert!(bad(r#""a/b" "y" 5 5 5 5"#).contains("name"));
        assert!(bad(&format!(r#""{}" "y" 5 5 5 5"#, "n".repeat(32))).contains("name"));
    }

    #[test]
    fn path_safety() {
        assert!(safe_rel_path("[42] GPT-5.2"));
        assert!(!safe_rel_path("../etc/passwd"));
        assert!(!safe_rel_path("/abs"));
        assert!(!safe_rel_path("a\0b"));
        assert!(!safe_rel_path(""));
    }

    #[test]
    fn loads_repo_config() {
        let dir = Path::new("config");
        let cfg = Config::load(dir).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            (cfg.bot_count, cfg.reserve_slots, cfg.seed, cfg.chat_enabled),
            (3, 1, 42, true)
        );
        assert!(cfg.profiles.len() >= 20);
    }

    fn write_tmp(tag: &str, toml: &str, chars: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("paravibe-test-{tag}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("paravibe.toml"), toml).unwrap();
        fs::write(dir.join("characters.cfg"), chars).unwrap();
        dir
    }

    #[test]
    fn strict_settings_validation() {
        let ok = write_tmp(
            "ok",
            "bot_count = 2\nreserve_slots = 1\nseed = 7\nchat_enabled = false\n",
            r#""a" "gordon" 5 5 5 5
"b" "helmet" 5 5 5 5
"#,
        );
        let cfg = Config::load(&ok).unwrap();
        assert_eq!(
            (cfg.bot_count, cfg.reserve_slots, cfg.seed, cfg.chat_enabled),
            (2, 1, 7, false)
        );
        fs::remove_dir_all(&ok).unwrap();

        for (tag, toml, why) in [
            ("rs0", "reserve_slots = 0\n", "reserve_slots"),
            ("bc0", "bot_count = 0\n", "bot_count"),
            ("bc4", "bot_count = 4\n", "bot_count"),
        ] {
            let dir = write_tmp(
                tag,
                toml,
                r#""a" "gordon" 5 5 5 5
"#,
            );
            assert!(Config::load(&dir).unwrap_err().contains(why), "case {tag}");
            fs::remove_dir_all(&dir).unwrap();
        }

        // bot_count above the number of profiles is refused; a small server
        // never refuses to start — the live capacity in the frame loop
        // decides how many bots actually fit.
        let dir = write_tmp(
            "over",
            "bot_count = 2\nreserve_slots = 1\n",
            r#""a" "gordon" 5 5 5 5
"#,
        );
        assert!(Config::load(&dir).unwrap_err().contains("exceeds"));
        fs::remove_dir_all(&dir).unwrap();

        // Unknown toml key rejected.
        let dir = write_tmp(
            "unknown",
            "bot_count = 1\nwat = 3\n",
            r#""a" "gordon" 5 5 5 5
"#,
        );
        assert!(Config::load(&dir).is_err());
        fs::remove_dir_all(&dir).unwrap();

        // Trailing comment in characters.cfg accepted.
        let dir = write_tmp(
            "comment",
            "bot_count = 1\n",
            r#""a" "gordon" 5 5 5 5 # lead bot
"#,
        );
        assert!(Config::load(&dir).is_ok());
        fs::remove_dir_all(&dir).unwrap();

        // Duplicate names rejected.
        let dir = write_tmp(
            "dup",
            "bot_count = 1\n",
            r#""a" "gordon" 5 5 5 5
"a" "helmet" 5 5 5 5
"#,
        );
        assert!(Config::load(&dir).unwrap_err().contains("duplicate"));
        fs::remove_dir_all(&dir).unwrap();
    }
}
