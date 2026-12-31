//! Port of Parabot's PB_Chat: personality dictionaries, event phrases,
//! keyword replies and delayed delivery within the GoldSrc chat budget.

#![forbid(unsafe_code)]

use std::path::Path;

use crate::world::Profile;

/// A bot that can speak: entity slot plus index into the profile list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Speaker {
    pub slot: i32,
    pub profile: usize,
}

/// Game event a bot may comment on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    Join,
    Kill,
    Death,
    Weapon,
}

// Dictionary sections; order matches the @-headers in personality files.
const DIED: usize = 0;
const KILLED: usize = 1;
const WEAPON: usize = 2;
const JOINED: usize = 3;
const UNKNOWN: usize = 4;
const EVENT_COUNT: usize = 5;
const HEADERS: [&str; EVENT_COUNT] = [
    "@GOT_KILLED",
    "@KILLED_PLAYER",
    "@GOT_WEAPON",
    "@JOINED_SERVER",
    "@REPLY_UNKNOWN",
];

/// GoldSrc SayText budget: phrase + nick + framing must fit into 190 bytes.
const DELIVERY_LIMIT: usize = 190;
/// A spoken line may not repeat for this many seconds.
const REPEAT_AFTER: f32 = 600.0;
/// Maximum reply chain depth (a depth-N message triggers depth N+1 up to here).
const MAX_DEPTH: u8 = 2;

#[derive(Debug)]
struct Line {
    text: String,
    // Last time this line was spoken; lines rest after REPEAT_AFTER seconds.
    time: f32,
}

impl Line {
    fn new(text: &str) -> Self {
        Self {
            text: text.to_owned(),
            time: -1000.0,
        }
    }
}

#[derive(Debug, Default)]
struct Reply {
    keys: Vec<String>,
    lines: Vec<Line>,
}

/// Which dictionary block a suggestion draws from.
#[derive(Clone, Copy)]
enum Source {
    Event(usize),
    Reply(usize),
    ModelKill(usize),
    ModelReply(usize),
}

#[derive(Debug, Default)]
struct Book {
    events: [Vec<Line>; EVENT_COUNT],
    replies: Vec<Reply>,
    // "@KILLED_MODEL \"Persona\"": lines for killing that persona.
    model_kills: Vec<(String, Vec<Line>)>,
    // "@REPLY_MODEL \"Persona\" \"key\"": replies to that persona only.
    model_replies: Vec<(String, Reply)>,
    speech: bool,
}

impl Book {
    /// Reply for a heard message. A model-specific reply that matches wins
    /// over the generic keyword replies; `author` is the normalized persona
    /// name of the message author, if the author is one of our bots.
    fn match_reply(&self, text: &str, author: Option<&str>) -> Option<Source> {
        if let Some(author) = author {
            for (i, (model, reply)) in self.model_replies.iter().enumerate() {
                if model == author && reply.keys.iter().any(|k| text.contains(k.as_str())) {
                    return Some(Source::ModelReply(i));
                }
            }
        }
        let mut best = None;
        let mut longest = 0;
        for (i, reply) in self.replies.iter().enumerate() {
            for key in &reply.keys {
                if key.len() > longest && text.contains(key.as_str()) {
                    longest = key.len();
                    best = Some(i);
                }
            }
        }
        best.map(Source::Reply)
    }
}

#[derive(Clone, Copy)]
enum BlockRef {
    Event(usize),
    Reply(usize),
    ModelKill(usize),
    ModelReply(usize),
}

impl BlockRef {
    fn is_empty(self, book: &Book) -> bool {
        match self {
            BlockRef::Event(i) => book.events[i].is_empty(),
            BlockRef::Reply(i) => book.replies[i].lines.is_empty(),
            BlockRef::ModelKill(i) => book.model_kills[i].1.is_empty(),
            BlockRef::ModelReply(i) => book.model_replies[i].1.lines.is_empty(),
        }
    }
}

// Where a pending line lives, so delivery can mark it as used.
#[derive(Clone, Copy)]
enum Loc {
    Event(usize, usize, usize),      // book, section, line
    Reply(usize, usize, usize),      // book, reply, line
    ModelKill(usize, usize, usize),  // book, entry, line
    ModelReply(usize, usize, usize), // book, entry, line
}

/// Split a leading `"quoted"` token into its content and the remainder.
fn parse_quoted(s: &str) -> Option<(&str, &str)> {
    let rest = s.strip_prefix('"')?;
    let end = rest.find('"')?;
    Some((&rest[..end], &rest[end + 1..]))
}

struct Pending {
    speaker: Speaker,
    text: String,
    deliver: f32,
    depth: u8,
    loc: Loc,
}

/// Uppercase everything and blank out punctuation, so key matching is
/// punctuation- and case-insensitive for both keys and chat text.
fn normalize(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii() && ",;-'()/.!?[]:".contains(c) {
                ' '
            } else {
                c
            }
        })
        .flat_map(|c| c.to_uppercase())
        .collect()
}

/// Strip bracketed tags such as "[42]" and leading spaces from a name.
fn short_name(name: &str) -> &str {
    let mut s = name.trim_start();
    while let Some(rest) = s.strip_prefix('[') {
        match rest.find(']') {
            Some(end) => s = rest[end + 1..].trim_start(),
            None => break,
        }
    }
    s
}

/// Expand %s (victim/killer/author) and %w (weapon) placeholders.
fn substitute(tmpl: &str, other: &str, weapon: &str) -> String {
    let mut out = String::with_capacity(tmpl.len());
    let mut chars = tmpl.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '%' {
            match chars.peek() {
                Some('%') => {
                    out.push('%');
                    chars.next();
                    continue;
                }
                Some('s') if !other.is_empty() => {
                    out.push_str(short_name(other));
                    chars.next();
                    continue;
                }
                Some('w') if !weapon.is_empty() => {
                    let w = weapon.strip_prefix("weapon_").unwrap_or(weapon);
                    out.push_str(w);
                    chars.next();
                    continue;
                }
                _ => {}
            }
        }
        out.push(c);
    }
    out
}

fn read_book(path: &Path, personal: bool) -> Result<Book, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    // Personal files keep phrases short so replies always fit the budget.
    let max_line = if personal { 160 } else { 240 };
    let mut book = Book::default();
    let mut block: Option<BlockRef> = None;
    let at = |n: usize, msg: &str| format!("{}:{}: {msg}", path.display(), n + 1);
    for (n, raw_line) in raw.lines().enumerate() {
        let s = raw_line.trim();
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        if let Some(text) = s.strip_prefix('@') {
            // Personal dictionaries may not contain an empty section.
            if personal && block.is_some_and(|b| b.is_empty(&book)) {
                return Err(at(n, "empty section"));
            }
            block = None;
            if text.eq_ignore_ascii_case("USE_SPEECH_SYNTHESIS") {
                book.speech = true;
                continue;
            }
            if let Some(i) = HEADERS
                .iter()
                .position(|h| text.eq_ignore_ascii_case(&h[1..]))
            {
                block = Some(BlockRef::Event(i));
                continue;
            }
            if let Some(rest) = text.strip_prefix("REPLY ") {
                let mut reply = Reply::default();
                let mut rest = rest.trim();
                while !rest.is_empty() {
                    rest = rest.trim_start_matches([' ', ',']);
                    let Some(restq) = rest.strip_prefix('"') else {
                        return Err(at(n, "expected quoted @REPLY key"));
                    };
                    let Some(end) = restq.find('"') else {
                        return Err(at(n, "unterminated @REPLY key"));
                    };
                    if end > 0 {
                        reply.keys.push(normalize(&restq[..end]));
                    }
                    rest = &restq[end + 1..];
                }
                if reply.keys.is_empty() {
                    return Err(at(n, "@REPLY without keys"));
                }
                book.replies.push(reply);
                block = Some(BlockRef::Reply(book.replies.len() - 1));
                continue;
            }
            if let Some(rest) = text.strip_prefix("KILLED_MODEL ") {
                let (model, tail) = parse_quoted(rest.trim())
                    .ok_or_else(|| at(n, "@KILLED_MODEL needs a quoted persona name"))?;
                if !tail.trim().is_empty() {
                    return Err(at(n, "unexpected text after the model name"));
                }
                book.model_kills.push((normalize(model), Vec::new()));
                block = Some(BlockRef::ModelKill(book.model_kills.len() - 1));
                continue;
            }
            if let Some(rest) = text.strip_prefix("REPLY_MODEL ") {
                let (model, tail) = parse_quoted(rest.trim())
                    .ok_or_else(|| at(n, "@REPLY_MODEL needs a quoted persona name"))?;
                let (key, tail) = parse_quoted(tail.trim())
                    .ok_or_else(|| at(n, "@REPLY_MODEL needs a quoted key"))?;
                if !tail.trim().is_empty() {
                    return Err(at(n, "unexpected text after the key"));
                }
                let mut reply = Reply::default();
                reply.keys.push(normalize(key));
                book.model_replies.push((normalize(model), reply));
                block = Some(BlockRef::ModelReply(book.model_replies.len() - 1));
                continue;
            }
            return Err(at(n, "unknown @-section"));
        }
        let Some(b) = block else {
            return Err(at(n, "line outside a section"));
        };
        if s.len() > max_line {
            return Err(at(n, &format!("phrase longer than {max_line} bytes")));
        }
        match b {
            BlockRef::Event(i) => book.events[i].push(Line::new(s)),
            BlockRef::Reply(i) => book.replies[i].lines.push(Line::new(s)),
            BlockRef::ModelKill(i) => book.model_kills[i].1.push(Line::new(s)),
            BlockRef::ModelReply(i) => book.model_replies[i].1.lines.push(Line::new(s)),
        }
    }
    if personal {
        if book.events.iter().any(|e| e.is_empty()) {
            return Err(format!("{}: empty event section", path.display()));
        }
        if book.replies.is_empty() || book.replies.iter().any(|r| r.lines.is_empty()) {
            return Err(format!("{}: empty reply block", path.display()));
        }
    }
    Ok(book)
}

/// Chat scheduler: loads one dictionary per personality and queues spoken
/// lines with typing-speed delays, pacing, repeats and reply chains.
pub struct Chat {
    books: Vec<Book>,
    profiles: Vec<Profile>,
    pending: Option<Pending>,
    last_chat: f32,
    // xorshift64* state; deterministic so tests can reproduce runs.
    rng: u64,
}

impl Chat {
    /// Load `<name>.txt` for every profile from `dir`, which is the
    /// `config/personalities` directory itself. A "[42] X" profile is a
    /// personal dictionary (strict validation) read from X.txt.
    pub fn load(dir: &Path, profiles: &[Profile]) -> Result<Self, String> {
        let mut books = Vec::with_capacity(profiles.len());
        for p in profiles {
            let personal = p.name.starts_with("[42] ");
            let base = if personal {
                &p.name[5..]
            } else {
                p.name.as_str()
            };
            if base.is_empty() || base.contains('/') || base.contains('\\') {
                return Err(format!("bad personality name {:?}", p.name));
            }
            let path = dir.join(format!("{base}.txt"));
            books.push(read_book(&path, personal)?);
        }
        Ok(Self {
            books,
            profiles: profiles.to_vec(),
            pending: None,
            last_chat: -1000.0,
            rng: 0x9E37_79B9_7F4A_7C15,
        })
    }

    // Inclusive random integer in lo..=hi.
    fn range(&mut self, lo: u64, hi: u64) -> u64 {
        debug_assert!(hi >= lo);
        let mut s = self.rng;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        self.rng = s;
        lo + ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 33) % (hi - lo + 1))
    }

    fn profile_name(&self, sp: Speaker) -> &str {
        short_name(&self.profiles[sp.profile].name)
    }

    /// Queue a line from the block `src`, honoring repeats, budget and pacing.
    fn suggest(
        &mut self,
        now: f32,
        sp: Speaker,
        src: Source,
        other: &str,
        weapon: &str,
        depth: u8,
    ) {
        let len = match src {
            Source::Event(s) => self.books[sp.profile].events[s].len(),
            Source::Reply(r) => self.books[sp.profile].replies[r].lines.len(),
            Source::ModelKill(e) => self.books[sp.profile].model_kills[e].1.len(),
            Source::ModelReply(e) => self.books[sp.profile].model_replies[e].1.lines.len(),
        };
        if len == 0 {
            return;
        }
        let mut idx = self.range(0, len as u64 - 1) as usize;
        let lines: &[Line] = match src {
            Source::Event(s) => &self.books[sp.profile].events[s],
            Source::Reply(r) => &self.books[sp.profile].replies[r].lines,
            Source::ModelKill(e) => &self.books[sp.profile].model_kills[e].1,
            Source::ModelReply(e) => &self.books[sp.profile].model_replies[e].1.lines,
        };
        for i in 0..len {
            idx = (idx + i) % len;
            let line = &lines[idx];
            if now >= line.time && now - line.time < REPEAT_AFTER {
                continue;
            }
            let text = substitute(&line.text, other, weapon);
            // The real netname is unknown here; reserve the profile name as its proxy.
            if text.len() + self.profile_name(sp).len() + 6 > DELIVERY_LIMIT {
                continue;
            }
            let mut deliver = now + 1.0 + text.chars().count() as f32 * 0.075;
            if self.last_chat <= now && deliver < self.last_chat + 3.0 {
                deliver = self.last_chat + 3.0;
            }
            let loc = match src {
                Source::Event(s) => Loc::Event(sp.profile, s, idx),
                Source::Reply(r) => Loc::Reply(sp.profile, r, idx),
                Source::ModelKill(e) => Loc::ModelKill(sp.profile, e, idx),
                Source::ModelReply(e) => Loc::ModelReply(sp.profile, e, idx),
            };
            self.pending = Some(Pending {
                speaker: sp,
                text,
                deliver,
                depth,
                loc,
            });
            return;
        }
    }

    /// Pick the best responder among `online` for a heard message and queue its reply.
    fn respond(
        &mut self,
        now: f32,
        source: Option<Speaker>,
        other: &str,
        msg: &str,
        online: &[Speaker],
        depth: u8,
    ) {
        if depth > MAX_DEPTH || self.pending.is_some() || self.books.is_empty() {
            return;
        }
        let text = format!(" {} ", normalize(msg));
        let author = source.map(|s| normalize(self.profile_name(s)));
        let mut best = 0u8;
        let mut count = 0u64;
        let mut pick: Option<(Speaker, Option<Source>)> = None;
        for &sp in online {
            if source.is_some_and(|s| s.slot == sp.slot) {
                continue;
            }
            let matched = self.books[sp.profile].match_reply(&text, author.as_deref());
            let name = normalize(self.profile_name(sp));
            let first = name.split(' ').next().unwrap_or("").to_string();
            // Addressing beats keywords: full name > first word > key match.
            let mut rank = u8::from(matched.is_some());
            if !name.is_empty() && text.contains(&format!(" {name} ")) {
                rank += 4;
            } else if !first.is_empty() && text.contains(&format!(" {first} ")) {
                rank += 2;
            }
            if depth > 0 && rank == 0 {
                continue;
            }
            if rank < best {
                continue;
            }
            if rank > best {
                count = 0;
                best = rank;
            }
            count += 1;
            if self.range(1, count) == 1 {
                pick = Some((sp, matched));
            }
        }
        let Some((sp, answer)) = pick else { return };
        // Denominators are 10x the original PB_Chat values so utterances stay
        // 10x rarer across keywords, mentions, chains and addressed replies.
        // Explicitly addressed lines (full-name mention) are a flat 1-in-10
        // for ANY profile, at any depth; other paths keep profile-relative odds.
        let (roll_max, threshold) = if best >= 2 {
            (100, 10)
        } else if depth > 0 {
            (120, self.profiles[sp.profile].chat as u64)
        } else if best > 0 {
            (100, self.profiles[sp.profile].chat as u64)
        } else {
            (200, self.profiles[sp.profile].chat as u64)
        };
        if self.range(1, roll_max) > threshold {
            return;
        }
        self.suggest(
            now,
            sp,
            answer.unwrap_or(Source::Event(UNKNOWN)),
            other,
            "",
            depth,
        );
    }

    /// A bot reacts to a game event (kill, death, pickup, join).
    pub fn event(&mut self, now: f32, bot: Speaker, event: Event, other: &str, weapon: &str) {
        if self.pending.is_some() {
            return;
        }
        let rate = self.profiles[bot.profile].chat as u64;
        // 10x the original PB_Chat denominators; see respond().
        let roll_max = if event == Event::Join { 120 } else { 300 };
        if self.range(1, roll_max) > rate {
            return;
        }
        let src = match event {
            Event::Death => Source::Event(DIED),
            Event::Weapon => Source::Event(WEAPON),
            Event::Join => Source::Event(JOINED),
            Event::Kill => {
                // A killed bot persona may have dedicated kill lines.
                let norm = normalize(short_name(other));
                self.books[bot.profile]
                    .model_kills
                    .iter()
                    .position(|(m, _)| *m == norm)
                    .map(Source::ModelKill)
                    .unwrap_or(Source::Event(KILLED))
            }
        };
        self.suggest(now, bot, src, other, weapon, 0);
    }

    /// A human player said something on the public chat.
    pub fn hear(&mut self, now: f32, human: &str, text: &str, online: &[Speaker]) {
        self.respond(now, None, human, text, online, 0);
    }

    /// Deliver the queued line when its typing delay elapsed. Returns the
    /// message text without the speaker's nick; the reply chain continues
    /// internally with depth + 1.
    pub fn tick(&mut self, now: f32, online: &[Speaker]) -> Option<(Speaker, String)> {
        let stale = match &self.pending {
            None => return None,
            Some(p) => {
                if p.deliver > now + 10.0 {
                    // Stale queue (e.g. time jumped after a reload).
                    true
                } else if now < p.deliver {
                    return None;
                } else {
                    // Speaker gone or disconnected meanwhile.
                    !online.iter().any(|s| *s == p.speaker)
                }
            }
        };
        if stale {
            self.pending = None;
            return None;
        }
        let p = self.pending.take().unwrap();
        match p.loc {
            Loc::Event(b, s, l) => self.books[b].events[s][l].time = now,
            Loc::Reply(b, r, l) => self.books[b].replies[r].lines[l].time = now,
            Loc::ModelKill(b, e, l) => self.books[b].model_kills[e].1[l].time = now,
            Loc::ModelReply(b, e, l) => self.books[b].model_replies[e].1.lines[l].time = now,
        }
        self.last_chat = now;
        let other = self.profile_name(p.speaker).to_owned();
        let text = p.text.clone();
        self.respond(now, Some(p.speaker), &other, &text, online, p.depth + 1);
        Some((p.speaker, text))
    }

    /// A player left the server; drop its queued line.
    pub fn disconnect(&mut self, slot: i32) {
        if self
            .pending
            .as_ref()
            .is_some_and(|p| p.speaker.slot == slot)
        {
            self.pending = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    // Single-line blocks in the core sections: suggest() always picks
    // index 0 there, so the tests below stay deterministic.
    const DICT: &str = "\
@JOINED_SERVER
joined %s
@KILLED_PLAYER
%s dies by %w
@KILLED_MODEL \"TestB\"
TestB down, 100%% by my hand
@GOT_KILLED
avenged %s
@GOT_WEAPON
picked %w
@REPLY_UNKNOWN
no clue about %s
@REPLY \" HI \"
hello %s
@REPLY \" CHAIN \"
hey TestB
@REPLY \" SPEED \"
speed 100%%
@REPLY \" PLAN \"
plan ok, TestB check it
@REPLY_MODEL \"TestA\" \"PLAN\"
plan signed by TestA
";

    fn profile(name: &str) -> Profile {
        Profile {
            name: name.to_owned(),
            model: "model".to_owned(),
            aim: 5,
            aggression: 5,
            senses: 5,
            chat: 10,
        }
    }

    fn load(dir: &Path, profiles: &[Profile]) -> Chat {
        Chat::load(dir, profiles).expect("load")
    }

    fn setup(names: &[&str]) -> (std::path::PathBuf, Vec<Profile>) {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "paravibe-chat-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        let mut profiles = Vec::new();
        for name in names {
            let base = name.strip_prefix("[42] ").unwrap_or(name);
            fs::write(dir.join(format!("{base}.txt")), DICT).unwrap();
            profiles.push(profile(name));
        }
        (dir, profiles)
    }

    fn speaker(slot: i32, idx: usize) -> Speaker {
        Speaker { slot, profile: idx }
    }

    // Smallest xorshift64* state whose `skip`-th subsequent roll passes the
    // rate gate: draw `skip` candidate-pick rolls happen before the gate roll.
    fn gate_seed(skip: u64, span: u64, max: u64) -> u64 {
        let roll = |s: u64| -> u64 { 1 + ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 33) % span) };
        for s in 1u64.. {
            let mut x = s;
            let mut ok = true;
            // range() advances the state before computing each roll; mirror it.
            let step = |x: &mut u64| {
                *x ^= *x << 13;
                *x ^= *x >> 7;
                *x ^= *x << 17;
            };
            for _ in 0..skip {
                // Candidate-pick rolls always draw range(1, 1); value unused.
                step(&mut x);
                let _ = roll(x);
            }
            step(&mut x);
            if roll(x) > max {
                ok = false;
            }
            if ok {
                return s;
            }
        }
        unreachable!()
    }

    #[test]
    fn parses_and_substitutes() {
        let (dir, profiles) = setup(&["TestA"]);
        let mut chat = load(&dir, &profiles);
        let a = speaker(1, 0);
        chat.rng = gate_seed(1, 100, 10);
        chat.hear(10.0, "Bob", "hi TESTA", &[a]);
        // 9 chars -> delay 1.675 s; before that nothing is delivered.
        assert_eq!(chat.tick(10.5, &[a]), None);
        let (sp, text) = chat.tick(12.0, &[a]).expect("delivered");
        assert_eq!(sp, a);
        assert_eq!(text, "hello Bob");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn unknown_reply_for_unmatched_text() {
        let (dir, profiles) = setup(&["TestA"]);
        let mut chat = load(&dir, &profiles);
        let a = speaker(1, 0);
        chat.rng = gate_seed(1, 100, 10);
        chat.hear(0.0, "Bob", "blabla TestA", &[a]);
        let (_, text) = chat.tick(10.0, &[a]).expect("delivered");
        assert_eq!(text, "no clue about Bob");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn addressing_beats_keyword() {
        let (dir, profiles) = setup(&["TestA", "TestB"]);
        let mut chat = load(&dir, &profiles);
        let a = speaker(1, 0);
        let b = speaker(2, 1);
        // B matches the "HI" key, A is addressed by name: A must win.
        chat.rng = gate_seed(1, 100, 10);
        chat.hear(0.0, "Bob", "hi TestA", &[a, b]);
        let (sp, _) = chat.tick(10.0, &[a, b]).expect("delivered");
        assert_eq!(sp, a);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn reply_chain_is_capped_at_three() {
        let (dir, profiles) = setup(&["TestA", "TestB"]);
        let mut chat = load(&dir, &profiles);
        let a = speaker(1, 0);
        let b = speaker(2, 1);
        // "hey TestB" is triggered by the CHAIN key; every later hop is
        // driven by the name mention inside the previous line. Each respond
        // pass re-seeds so its rate-gate roll is deterministic.
        chat.rng = gate_seed(1, 100, 10);
        chat.hear(0.0, "Bob", "chain TestA", &[a, b]);
        chat.rng = gate_seed(1, 100, 10);
        let (sp1, t1) = chat.tick(10.0, &[a, b]).expect("first");
        assert_eq!((sp1, t1.as_str()), (a, "hey TestB"));
        // B heard "hey TestB": addressed by name, answers the unknown block.
        chat.rng = gate_seed(1, 100, 10);
        let (sp2, t2) = chat.tick(20.0, &[a, b]).expect("second");
        assert_eq!(sp2, b);
        assert_eq!(t2, "no clue about TestA");
        // A hears B's line: depth 2 is still allowed, one more hop.
        chat.rng = gate_seed(1, 100, 10);
        let (sp3, t3) = chat.tick(30.0, &[a, b]).expect("third");
        assert_eq!(sp3, a);
        assert_eq!(t3, "no clue about TestB");
        // Depth 3 must be rejected: the chain stops after three messages.
        assert_eq!(chat.tick(60.0, &[a, b]), None);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn repeats_are_blocked_within_window() {
        let (dir, profiles) = setup(&["TestA"]);
        let mut chat = load(&dir, &profiles);
        let a = speaker(1, 0);
        // Direct suggest() keeps the test clear of the random rate gate.
        chat.suggest(0.0, a, Source::Event(JOINED), "Bob", "", 0);
        assert!(chat.tick(10.0, &[a]).is_some(), "join delivered");
        // The single join line was used <600 s ago: nothing new may queue.
        chat.suggest(20.0, a, Source::Event(JOINED), "Bob", "", 0);
        assert_eq!(chat.tick(30.0, &[a]), None);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn weapon_and_kill_placeholders() {
        let (dir, profiles) = setup(&["TestA"]);
        let mut chat = load(&dir, &profiles);
        let a = speaker(1, 0);
        chat.suggest(0.0, a, Source::Event(KILLED), "Bob", "weapon_crowbar", 0);
        let (_, text) = chat.tick(10.0, &[a]).expect("delivered");
        assert_eq!(text, "Bob dies by crowbar");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn disconnect_cancels_pending_line() {
        let (dir, profiles) = setup(&["TestA"]);
        let mut chat = load(&dir, &profiles);
        let a = speaker(1, 0);
        chat.suggest(0.0, a, Source::Event(JOINED), "Bob", "", 0);
        chat.disconnect(1);
        assert_eq!(chat.tick(10.0, &[a]), None);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn gone_speaker_cancels_delivery() {
        let (dir, profiles) = setup(&["TestA"]);
        let mut chat = load(&dir, &profiles);
        let a = speaker(1, 0);
        chat.suggest(0.0, a, Source::Event(JOINED), "Bob", "", 0);
        assert_eq!(chat.tick(10.0, &[]), None);
        fs::remove_dir_all(&dir).unwrap();
    }

    // After one candidate draw these yield 4 and 25 respectively out of 100.
    const ADDR_PASS_SEED: u64 = 9;
    const ADDR_FAIL_SEED: u64 = 1;
    const RATE10_ONLY_SEED: u64 = 9;

    #[test]
    fn addressed_gate_is_flat_for_any_profile() {
        for chat in [1u8, 10] {
            let (dir, mut profiles) = setup(&["TestA"]);
            profiles[0].chat = chat;
            let mut chat_c = load(&dir, &profiles);
            let a = speaker(1, 0);
            // Gate roll 4 <= 10: delivered regardless of profile chattiness.
            chat_c.rng = ADDR_PASS_SEED;
            chat_c.hear(0.0, "Bob", "hey TestA", &[a]);
            assert!(
                chat_c.tick(10.0, &[a]).is_some(),
                "addressed line must fire for chat={chat}"
            );
            // Gate roll 25 > 10: never delivered, even at chat=10.
            chat_c.rng = ADDR_FAIL_SEED;
            chat_c.hear(20.0, "Bob", "hey TestA", &[a]);
            assert_eq!(
                chat_c.tick(30.0, &[a]),
                None,
                "gate must block at chat={chat}"
            );
            fs::remove_dir_all(&dir).unwrap();
        }
    }

    #[test]
    fn keyword_gate_keeps_profile_odds() {
        // "hi" matches the HI key without naming anyone: rank 1, so the
        // profile-relative gate (rate out of 100) decides.
        let (dir, mut profiles) = setup(&["TestA"]);
        let a = speaker(1, 0);
        profiles[0].chat = 10;
        let mut chatty = load(&dir, &profiles);
        chatty.rng = RATE10_ONLY_SEED;
        chatty.hear(0.0, "Bob", "hi", &[a]);
        assert!(chatty.tick(10.0, &[a]).is_some(), "chat=10 passes roll 4");
        profiles[0].chat = 1;
        let mut quiet = load(&dir, &profiles);
        quiet.rng = RATE10_ONLY_SEED;
        quiet.hear(0.0, "Bob", "hi", &[a]);
        assert_eq!(quiet.tick(20.0, &[a]), None, "chat=1 fails roll 4");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn personal_dictionary_is_strict() {
        let dir = std::env::temp_dir().join(format!("paravibe-chat-strict-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let short = DICT.replace("@GOT_WEAPON\npicked %w\n", "");
        fs::write(dir.join("Missing.txt"), &short).unwrap();
        fs::write(dir.join("Traversal.txt"), DICT).unwrap();
        let profiles = [
            profile("[42] Missing"),
            profile("[42] ../Traversal"),
            profile("Shared"),
        ];
        fs::write(dir.join("Shared.txt"), DICT).unwrap();
        assert!(
            Chat::load(&dir, &profiles).is_err(),
            "missing section must fail"
        );
        assert!(
            Chat::load(&dir, &profiles[1..]).is_err(),
            "path traversal must fail"
        );
        assert!(Chat::load(&dir, &profiles[2..]).is_ok());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn oversized_phrase_is_skipped_at_delivery() {
        let dir = std::env::temp_dir().join(format!("paravibe-chat-long-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        // 200 x's: allowed in a shared file (<=240) but over the 190-byte budget.
        let long = DICT.replace("joined %s", "joined xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx");
        fs::write(dir.join("Long.txt"), long).unwrap();
        let mut chat = load(&dir, &[profile("Long")]);
        chat.suggest(0.0, speaker(1, 0), Source::Event(JOINED), "Bob", "", 0);
        assert_eq!(chat.tick(10.0, &[speaker(1, 0)]), None);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn percent_escape_renders_as_one_percent() {
        let (dir, profiles) = setup(&["TestA"]);
        let mut chat = load(&dir, &profiles);
        let a = speaker(1, 0);
        chat.rng = gate_seed(1, 100, 10);
        chat.hear(0.0, "Bob", "speed TestA", &[a]);
        let (_, text) = chat.tick(10.0, &[a]).expect("delivered");
        assert_eq!(text, "speed 100%");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn killing_a_persona_uses_model_lines_then_falls_back() {
        let (dir, profiles) = setup(&["TestA", "TestB"]);
        let mut chat = load(&dir, &profiles);
        let a = speaker(1, 0);
        // Force the random rate gate open before each event.
        chat.rng = gate_seed(0, 300, 10);
        chat.event(0.0, a, Event::Kill, "TestB", "weapon_deagle");
        let (_, text) = chat.tick(10.0, &[a]).expect("model kill line");
        assert_eq!(text, "TestB down, 100% by my hand");
        // A non-persona victim falls back to the generic kill block.
        chat.rng = gate_seed(0, 300, 10);
        chat.event(20.0, a, Event::Kill, "Bob", "weapon_deagle");
        let (_, text) = chat.tick(30.0, &[a]).expect("generic kill line");
        assert_eq!(text, "Bob dies by deagle");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn model_reply_wins_over_generic_reply() {
        let (dir, profiles) = setup(&["TestA", "TestB"]);
        let mut chat = load(&dir, &profiles);
        let a = speaker(1, 0);
        let b = speaker(2, 1);
        chat.rng = gate_seed(1, 100, 10);
        chat.hear(0.0, "Bob", "plan TestA", &[a, b]);
        // A replies through the generic PLAN block (higher rank than B's key match).
        chat.rng = gate_seed(1, 100, 10);
        let (sp1, t1) = chat.tick(10.0, &[a, b]).expect("first");
        assert_eq!((sp1, t1.as_str()), (a, "plan ok, TestB check it"));
        // B hears it from TestA: the model-specific reply beats the generic one.
        let (sp2, t2) = chat.tick(20.0, &[a, b]).expect("second");
        assert_eq!(sp2, b);
        assert_eq!(t2, "plan signed by TestA");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn loads_real_dictionary_set() {
        let cfg = crate::config::Config::load(Path::new("config"))
            .unwrap_or_else(|e| panic!("config: {e}"));
        let chat = Chat::load(Path::new("config/personalities"), &cfg.profiles).expect("chat load");
        assert_eq!(chat.books.len(), cfg.profiles.len());
        for book in &chat.books {
            assert!(book.events.iter().all(|e| !e.is_empty()));
            assert!(!book.replies.is_empty());
        }
        // Model-specific sections are present in the real dictionaries.
        assert!(chat.books.iter().any(|b| !b.model_kills.is_empty()));
        assert!(chat.books.iter().any(|b| !b.model_replies.is_empty()));
    }

    #[test]
    fn real_model_pair_exchanges() {
        let cfg = crate::config::Config::load(Path::new("config")).unwrap();
        let gpt = cfg
            .profiles
            .iter()
            .position(|p| p.name.ends_with("GPT-5.2"))
            .unwrap();
        let mut chat = Chat::load(Path::new("config/personalities"), &cfg.profiles).unwrap();
        let gpt = speaker(1, gpt);
        chat.rng = gate_seed(0, 300, 10);
        chat.event(0.0, gpt, Event::Kill, "Grok 4.1", "weapon_ak47");
        let (_, text) = chat.tick(10.0, &[gpt]).expect("model kill line");
        assert!(
            text.contains("рассуждения") || text.contains("токены"),
            "{text}"
        );
    }
}
