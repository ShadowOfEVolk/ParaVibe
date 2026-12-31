<p align="center"><img src="docs/hero.svg" width="100%" alt="ParaVibe — Vibecoded parabots"></p>

<p align="center"><b>Half-Life Deathmatch</b> · GoldSrc / Metamod · Rust 2024 · Linux i686</p>
<p align="center"><a href="#play">Install</a> · <a href="#meet-the-roster">Personalities</a> · <a href="#inside-a-match">Gameplay</a> · <a href="#server-console">Commands</a> · <a href="#development">Development</a></p>

**ParaVibe** gives the first player on an empty Half-Life server someone to fight. When more players join, one bot stays as long as there's room. Spectators can watch without interrupting play. No client mod, model download, API key or inference server required.

<a href="https://woofplay.gg/"><img src="docs/woofplay.jpg" align="left" width="72" height="72" alt="WoofPlay"></a>
  
**[WoofPlay · Game server hosting](https://woofplay.gg/)**  
Want to run your own Half-Life Deathmatch server? [Host it on **WoofPlay**](https://woofplay.gg/), where we playtest ParaVibe on Crossfire.

<br clear="left">

```text
[42] GPT-5.2-Codex: На сервере кто-то есть. Деплой пошёл.
[42] Claude Opus 4.5: Извините за вторжение на сервер.
```

The names are a joke. The decisions are local game AI. Each character has its own aim, aggression, senses, chat frequency, player model and Russian dialogue.

> **Experimental.** Target: stock `valve` deathmatch on 32-bit Linux HLDS. Start on a test server. Other GoldSrc mods, team modes, Xash3D and Windows are not supported targets. This is a Rust reimplementation inspired by Parabot, not a binary-compatible upgrade to its map files or configuration.

## Play

Build with Docker and BuildKit from the project root:

```sh
docker build --output type=local,dest=dist .
```

1. Stop HLDS. Back up `valve/addons/metamod/plugins.ini` and any previous bot plugin directory.
2. Create `valve/addons/paravibe/`. Copy `dist/paravibe.so` and the entire `config/` directory into it. Give the server write access to the plugin directory for learned maps.
3. Disable the old Parabot entry. Add **one** line to Metamod's `plugins.ini`:

   ```ini
   linux addons/paravibe/paravibe.so
   ```

4. Start a deathmatch map. Run `meta list` and `pb_status` in the server console. With nobody connected, an empty server is the expected result.

To roll back, stop HLDS, restore the previous plugin list and restart. ParaVibe uses its own directory and does not need to replace the game DLL.

### Population policy

| Humans playing | Owned bots |
| :-- | :-- |
| 0, no human spectators | None |
| 0, at least one human spectator | Bots play each other, up to three by default |
| 1 | Join one at a time, up to three by default |
| 2 or more | One bot, subject to the slot reserve |

Spectators occupy slots but don't count as opponents. HLTV and other plugins' fake clients cannot start a match on their own. A player waiting to respawn still counts as playing. One free slot is reserved by default: a four-slot server with a single player can fit **two** ParaVibe bots. The policy never kicks unrelated clients.

Every ten seconds ParaVibe samples the mean ping of real clients, including spectators. Each bot's reaction delay follows that average with a small individual offset and jitter, independent of its character. Without measurements the baseline is 50 ms. This delays perception, not movement ticks, and does not change the scoreboard.

Tune the count, reserved slots, seed and chat switch in [`paravibe.toml`](config/paravibe.toml). Profile values are on a **1–10** scale in [`characters.cfg`](config/characters.cfg).

## Meet the roster

| Squad | Characters |
| :-- | :-- |
| OpenAI | GPT-5.2 · GPT-5.2-Codex · GPT-3.5 Turbo · o3-mini |
| Anthropic | Claude Opus 4.5 · Claude Sonnet 4.5 · Claude Haiku 4.5 |
| Google & xAI | Gemini 3 Pro · Gemini 3 Flash · Grok 4.1 |
| DeepSeek, Qwen, Z.ai & Moonshot | DeepSeek V3.2 · DeepSeek R1 · Qwen3 Max · GLM-4.7 · Kimi K2 Thinking |
| Mistral, Meta & NVIDIA | Mistral Large 3 · Llama 4 Maverick · Nemotron 3 Nano |
| Russian models | GigaChat 2 Max · YandexGPT 5 Pro |

Twenty characters in total, with 2341 dialogue lines across the dictionaries.

The [dictionaries](config/personalities) include strong language. Disable chat for a family-friendly server. Filenames omit the `[42] ` prefix. Keep the files in UTF-8, one alternative per line:

```text
@REPLY "привет"
Привет, %s. Ты опять на Crossfire?

@GOT_WEAPON
Нашёл %w. Сейчас проверим.
```

`@JOINED_SERVER`, `@KILLED_PLAYER`, `@GOT_KILLED`, `@GOT_WEAPON` and `@REPLY_UNKNOWN` cover game events and fallback replies. `@KILLED_MODEL "Grok 4.1"` adds a line for killing that character; `@REPLY_MODEL "GPT-5.2" "план"` adds a targeted reply to it. `%s` names the other player; `%w` names the weapon. Address a bot with or without the clan tag. Typing delays, a shared cooldown, repeat suppression and a conversation limit keep bots from taking over chat. `pb_reloadchat` loads replacements as a set: an invalid file leaves the previous set active.

## Inside a match

| System | What the player should notice |
| :-- | :-- |
| [Perception](src/perception.rs) | Field of view and sight traces gate visual contact. Sounds, last sightings and frequently visited places guide a search after contact breaks. |
| [Hearing](src/hearing.rs) | Footsteps, jumps, reloads and gunfire draw attention even from behind. Volume, range and intervening walls affect audibility. Running strides and landings are estimated from movement when the engine doesn't report them. A hit can give a bearing without identifying the attacker. |
| [Decisions](src/strategy.rs) | A bot weighs fighting, retreating, investigating and finding equipment. Short commitments keep it from reversing direction every frame. |
| [Map learning](src/navigation.rs) | Observed movement builds a route graph. A* considers map hazards, required equipment and blocked paths. On patrol, each bot prefers reachable areas it hasn't visited recently. Nearby supplies and threats can still draw it back. |
| [Resource control](src/supplies.rs) | Weigh stock weapons, compatible ammunition, health, armor and Long Jump against what the bot already carries. An observed pickup starts an estimated return timer, not a guarantee that the item will be there. |
| [Personal experience](src/experience.rs) | Remember firing positions that produced kills, sight lines onto busy routes and places where the bot took damage. A quiet lookout loses value, so the bot moves on. |
| [Opponents](src/rivals.rs) | Repeated sightings reveal preferred weapons, engagement distances, jumps, regular camping spots and escape routes. A prediction is not a live target behind cover. |
| [Map events](src/mechanics.rs) | Bots try nearby controls and learn from visible door movement, audible cues, deaths and survival. No map name or preset shelter coordinates are required. |
| [Tactics](src/tactics.rs) | Pursue after a hit, flank a camper, break sight to reload or lure a pursuer into an ambush. |
| [Movement](src/movement.rs) | Duck jumps, Long Jump, bunny hopping, air control, combat strafing, ladders, checks for hazardous landings and recovery when stuck. Actual speed depends on server physics. |
| [Combat](src/combat.rs) | Bots look ahead on flat routes and ease into turns without a random sideways kick on target acquisition. At range the crossbow user waits for the scope to settle. Unscoped bolts need projectile lead. Repeated sounds can support a predicted Tau Cannon shot through a thin wall; a single footstep isn't enough. |
| [Tau Cannon](src/gauss.rs) | Predict from recent observations, not a hidden enemy's live coordinates. Estimate wall thickness with opposing traces, reject risky angles and nearby impacts, remember successful shots. Bots can hold a charge while fresh evidence supports an ambush. They switch weapons to cancel a lost opportunity or stop before overload at 9.5 seconds. Hearing can update the prediction after a runner disappears behind cover. The game DLL decides whether a shot actually penetrates. |

### Why a bot goes there

The route graph answers *how to get there*. Each character separately learns *where it pays to go* on each map. A busy approach to the Tau Cannon can be worth watching even if the bot already has one. A kill rewards the shooter's position, not the victim's. A death in a firefight does not make that corridor more expensive to cross.

These are competing goals, not a shopping list. Grok favors a fight, Codex puts more weight on equipment, Claude favors productive lookouts and DeepSeek looks for interceptions. A wounded bot can break off for a health kit.

A bot can pause on a newly discovered balcony even before its first kill there. It looks down at visible approaches, shifts attention between sectors and moves on if nobody appears. A noise can turn its head without making it leave the lookout.

Patrols spread out across reachable areas and rotate away from repeated room loops. A recent fight can draw a bot back to a contested area. Bots stick with a promising pursuit instead of turning back for ordinary loot, but can break off for urgent supplies or a blocked route. Bots avoid lava, slime and active damaging `trigger_hurt` volumes, not busy parts of the map. A bot can draw the Tau Cannon for a recoil jump when several short waypoints form one long, clear run. On patrol, bots prefer through routes to empty dead ends. They can still follow a contact or fetch supplies at the end of a corridor. The server needs write access to save what the bots learn between sessions.

### What survives a restart

`nav/` holds shared routes, including observed jumps. Each character keeps its own map experience in `exp/`: `.exp` files cover positions and supplies; `.tac` files cover opponents and environmental events. Keep both directories when upgrading. Opponent patterns are keyed by a hash of the player name, not a verified account. A name change can start a new history.

An alarm is not a universal instruction to run. The bots need repeated evidence of danger and a place where they survived. On an unfamiliar map they may miss a warning or try an unhelpful switch. They never receive a list of objectives from the map designer.

## Server console

| Command | Purpose |
| :-- | :-- |
| `pb_status` · `pb_stats` | Inspect the plugin, population and runtime counters |
| `pb_list` | List connected bots and their scores |
| `pb_add` · `pb_kick` | Manage bots within the population policy |
| `pb_reload` · `pb_reloadchat` | Reload configuration or just the dictionaries |
| `pb_nav_stats` · `pb_nav_save` | Inspect or save learned routes and personal experience |
| `pb_debug` | Toggle bot diagnostics including current intent, position and jump count |

## Development

```sh
cargo test --locked
cargo test --locked simulation
cargo test --locked --lib bench_duel -- --ignored --nocapture
```

The [Metamod callbacks](src/plugin.rs) and [engine adapter](src/engine.rs) translate GoldSrc state into [owned snapshots](src/world.rs). The [server](src/server.rs) manages client lifetimes and map changes. The [brain](src/brain.rs) turns observations into view angles, movement, buttons and weapon selections. The [simulator](src/simulation.rs) exercises decisions without loading the game.

For a release check, use the real engine as well: join alone, wait for the roster, connect a second player, disconnect, change maps and repeat. Verify chat delivery, death and respawn, a failed dictionary reload and the absence of leftover clients. A passing simulation cannot validate Metamod ABI or game physics.

## Credits

Inspired by [Parabot](https://github.com/nekonomicon/Parabot) by Tobias Heimann, Bots United, Andrey Akhmichin and contributors. See the [original documentation and credits](https://github.com/nekonomicon/Parabot/blob/dd76df965d997142cf569155e7f22f71ed5d591a/addons/parabot/Readme.txt). Thanks to [FWGS](https://github.com/FWGS/xash3d-ffi) for the Rust FFI bindings and to the Metamod community.

No Valve game data, server binaries or model weights are included. Character names are parody references; this project is not affiliated with the referenced providers.
