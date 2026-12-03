# Shift tracking: design

Status: **investigation**. Nothing is built yet. This doc collects the goals, what we already know,
the biggest unknowns and the spikes that should answer them. Open questions are at the end.

## Goals

1. **Who is on the ice, when.** Identify every skater by jersey number and team, and produce an
   on/off-ice timeline for each one.
2. **Only game time counts.** Warm-up, intermissions and after the game are excluded. Inside a
   period, wall time counts, stoppages included.
3. **Stats derived from the timeline:**
   - shift count and shift length per player;
   - linemates: who plays with whom, and for how long;
   - +/- per player, from goals plus who was on the ice at the time.
4. **Good enough to trust.** Shift stats tolerate small timing errors. A wrong identity is much
   worse. A player credited with another player's shifts makes every stat wrong. Identity accuracy
   matters more than timing accuracy.

Non-goals for now: goalies (always on, except when pulled), puck tracking, live/real-time use.

## What we already have (from autotrack)

| Piece | Where | Use here |
|---|---|---|
| YOLO11x person boxes on the full-res ice band, 5 samples/s | `af/extract_dets.py`, `autotrack_cache/dets` | candidate skaters; may be too sparse for tracking (see below) |
| Ice mask: on-ice vs off-ice by foot position | `af/icemask.py`, `af/players.py` | on-ice skater filter; separates bench/crowd |
| Period windows (clock running + skaters on ice) | `af/gameinfo.py`, `af/scoreboard.py` | goal 2: the time that counts |
| Goals with team, board + play confirmed | `af/events.py` | +/- input. Board times can be 20–40 s late; the faceoff-based time is better |
| Faceoff detection | `af/events.py` | line changes cluster around faceoffs; good anchor points |
| Review mode in the app | `review.py` | pattern for a human fixing low-confidence spots |

## First look: can we read the numbers? (2026-11-08, Sharks v Wookies)

Measured from the cached detections (one 22-minute file, full-res rotated band):

| Where the skater is | Median box height |
|---|---|
| Far third of the ice | ~110 px |
| Middle third | ~170 px |
| Near third | ~225 px |
| Bench / along the near boards | ~290 px (lower body hidden by the boards) |

A back number is roughly 15–20% of body height, so digits are about **15–20 px tall on the far
side** and **35–45 px near the camera**. Crops at full resolution (scaled up for viewing):

![stoppage crops](st-crops-stoppage.jpg)

*At a stoppage:* near and middle skaters' backs are clearly readable (41, 21, 9, 3, and names
too). Far-side skaters and anyone facing the camera are not.

![play crops](st-crops-play.jpg)

![play frame](st-band-play.jpg)

*In play, far end:* motion blur and the distance make most numbers unreadable. "98" near the far net
is readable. Bench players along the near boards are large and their backs face the camera (17,
14, 7 readable).

Early read:
- **On-ice reads will be intermittent.** We'll get a confident read now and then, mostly near the
  camera and with the player's back turned, and nothing in between. So identity has to be
  *carried* by tracking between reads, not read every frame.
- **The benches are the easiest place to read numbers.** Players sit or stand still for 30–90 s
  with their backs to the camera, at the largest size in the frame.
- **Team is easy.** Jersey colour separates the two teams and referees (stripes) in every crop.
- **The current detection band clips the right-hand bench.** Rows 1550–2600 of the rotated
  frame cut through it. Bench reading needs its own crop of the raw frame.

## Approaches

### A. Track on the ice and read numbers (the direct approach)

Detect, then track (multi-object tracker), then classify team by colour, then read numbers when
legible, then vote per tracklet, then stitch tracklets into players.

- + Gives positions too (useful later: zone time, heat maps).
- − Tracking breaks in scrums, at the boards and on line changes. Each break makes a new
  tracklet that needs an identity, and it may never get a legible read.
- − Players on the same team look alike apart from the number, so appearance re-ID helps less than
  in most sports.

### B. Read the bench and subtract (the indirect approach)

On ice = roster − on bench − in the penalty box.

- + The reads are easy (big, still, backs to camera), with dozens of frames to vote over per
  shift.
- + Shift changes happen at the bench gates, which are fixed and known positions.
- − No roster is given, so it works from a "seen at least once" list. A player who is never read
  is invisible to it.
- − Bench players crouch, overlap, turn around and stand in the gate. Being *absent* from the bench
  is weak evidence on its own.
- − Needs the whole of both benches (and the penalty box) in frame.

### C. Combine them (the likely answer)

Treat it as a state-estimation problem. Each player has a hidden on/off state over time, and every
read is evidence:

- number read on the ice → strong *on*;
- number read on the bench → strong *off*;
- each team has about 5 skaters on the ice (more or fewer on penalties, or with the goalie
  pulled), so the count of skaters per team, which we already measure, is a constraint;
- shifts change near the bench gates, mostly at faceoffs and on the fly through the gate area;
- shifts are rarely under ~15 s or over ~3 min.

A per-team HMM / Viterbi (or a small ILP) over 1 s steps fits this well: the state is the set of
players on the ice; emissions are the number reads; transitions are cheap only when a player passes
the gate. This is the direction to aim for, but only after the spikes show what evidence we really
get.

### Candidate 1: track persistently, attach numbers opportunistically

A hybrid of A and C. Keep each person's track alive for as long as possible. Attach a number to
the track only when a read is high-confidence, which mostly happens on the bench. Then confirm or
correct it whenever another easy read comes along.

How one shift looks:

1. A player sits on the bench, back to the camera. Their track collects number reads over many
   frames until one number wins clearly. **The identity is fixed here.**
2. They go through the gate onto the ice. The track continues through the gate, so the identity
   goes with them. **That's their "on" time.**
3. On the ice, reads are rare. The track carries the identity, and any confident on-ice read
   confirms it or flags a conflict.
4. They come back through the gate. **That's their "off" time.** A bench read confirms who it
   was.

So each shift has two strong anchors, the bench read before and the bench read after. The weak
link is step 3: **keeping one unbroken track for a whole 30–90 s shift on the ice.** When a track
breaks mid-shift, the pieces have to be joined again. The tools for that:

- **Team colour:** a broken piece can only join a piece of the same team.
- **Head count:** each team has about 5 skaters on the ice, so if one track ends and another
  starts nearby, they're very likely the same player.
- **Gate events:** a player can only leave the ice through a gate (or the penalty box door). A
  track that disappears mid-ice didn't leave; it broke.
- **Appearance:** helmet colour, socks, stick tape, size. This is weak between teammates, but
  helps to bridge short gaps.

The gates matter a lot: on/off events are *gate crossings*, not "numbers stopped being read".
That makes the timing precise even when identity is uncertain.

### Candidate 2 (recommended to spike first): the bench ledger

Shift tracking only needs **on or off**, not where each player is on the ice. And everything
needed for on/off happens **at the bench, near the camera**, where players are biggest and reads
are easiest. So don't track whole shifts on the ice at all:

- **The ledger:** for each team, keep track of who is on the bench. A confident number read on
  the bench means that player is *off*, as of now.
- **Crossings:** detect people crossing the bench boards (through the gate, or hopping over,
  which is common on line changes on the fly). Track them only for the few seconds around the
  crossing, at full rate, close to the camera. A person going out who was read on the bench
  just before is that number going *on*. A person coming in who is read on the bench shortly
  after is that number coming *off*.
- **Checks:** each team's on-ice count is about 5, which the ice mask already measures. "Number
  N is on the ice" also means N is *not* read on the bench for the whole shift, which is cheap
  to check. Long bench silences, and players sitting down without being read, are what fill the
  optional shift-review mode.
- **On-ice tracking is optional.** It's only for confirming (a confident on-ice read of N means N
  is on) and for later features like positions.

Why spike this first: it turns the riskiest problem (an unbroken 30–90 s track on the ice) into
a much easier one (a 2–5 s track at the boards, close to the camera). If the bench reads are as
reliable as the first look suggests, this may be enough on its own. If not, candidate 1 builds
on the same parts: the reader, the bench and gate regions, and the debug view.

**Backfilling the first shift.** The starting players aren't read before they go on, so their
identities arrive later and are copied backwards:
- along the track: a track that starts on the ice and is read on the bench after crossing
  carries the number back over its ice part;
- by elimination at a period start: everyone is either on the ice or on the bench. So a number
  first seen on the bench, with no sighting before, started on the ice, and its first shift
  runs from the period start until then. (The spike's version is the crude form of this. It
  doesn't yet check that the player wasn't sitting unread on the bench at the start, which the
  head count can catch.)

The same applies after each intermission, since every period starts this way.

Risks specific to it:
- A player gets onto the ice without ever being read on the bench (sat facing the ice the whole
  time, hidden behind teammates, or went straight from the penalty box).
- Several players cross at once in a line change, so who-went-out can be ambiguous. Matching by
  the bench reads that *disappear* at that moment should resolve most of it.
- Coaches and spare players standing at the bench boards look like players. Team colour and
  "never crosses" filter them out.

### Not pursued (yet), and why

- **Face recognition.** Helmets, cages and visors, at this distance. No.
- **Wearables / RFID.** Hardware on players, so out of scope for a camera-only product.
- **Fully manual tagging, or routine shift review.** Ruled out: you don't want to review on/off
  events. The automatic result has to stand on its own, and an optional mode exists only for
  spot fixes.
- **A second camera.** It might come up if one bench is out of frame, but not for now.

## Spikes (investigation phase)

**First results:** [shift-tracking-spike-bench.md](shift-tracking-spike-bench.md). The bench
ledger identified all 17 skaters within 5 minutes using by-eye reads. Bench lists were right in
11 of 14 spot checks. The open item is a real number reader.

Each spike is end-to-end on real footage and ends with a number, not an opinion.

1. **Ground truth.** For ~5 minutes of 2026-11-08, label who is on the ice for each team (number
   + in/out times). Without it, nothing below can be scored. A labelling tool proposes number
   reads and bench crossings (a vision LLM can propose the numbers), and a person confirms or
   corrects them.
2. **Number legibility.** Sample ~500 skater crops across the ice and benches. Label them
   (readable / number / unreadable), then measure what share is readable by ice depth, facing and
   motion. Try off-the-shelf readers: a scene-text OCR (PARSeq / PaddleOCR), the SoccerNet
   jersey-number pipeline, and a vision LLM as an upper bound. The output is **reads per player per
   minute on the ice** and **read accuracy**.
3. **Bench reading.** Crop both benches (and the gates) from the raw frame and read the numbers
   over a few shifts. Measure how often every bench player gets a confident read within ~10 s of
   sitting down. This is the identity anchor, so it has to be very reliable.
4. **Tracking a whole shift.** Run an off-the-shelf tracker (ByteTrack / BoT-SORT, which ship
   with ultralytics) at 15–30 fps over bench + gate + ice for a few minutes. Measure the share
   of shifts tracked unbroken from gate out to gate in. Where they break, measure how often
   team colour + head count + gate rules join the pieces correctly. **This is the riskiest
   spike.**
5. **Bench ledger end-to-end (candidate 2).** Bench reads + crossing detection + head-count check,
   producing on/off timelines for both teams, scored against spike 1. With the debug video.
6. **Fusion (only if 5 falls short).** Add on-ice tracking (candidate 1) where the ledger is
   unsure.

Spikes 2 and 4 share the labelling work and the reader, so they can run together.

## Data structures (draft)

| Name | Shape | Notes |
|---|---|---|
| `Detection` | t, box, conf, team, track_id | extends today's cache; team from colour |
| `NumberRead` | t, track_id or bench slot, number, prob, where (`ice`/`bench`/`box`) | a reader's output, kept raw so it can be refused later |
| `Tracklet` | id, team, t0..t1, number distribution | votes from its reads |
| `Roster` | team → set of numbers | discovered from confident reads; no names |
| `ShiftTimeline` | (team, number) → list of (t_on, t_off) | the main output, in game-video time |
| `GameWindow` | period intervals | from autotrack |
| `shifts.json` | per game, next to `auto_path.pkl` | timeline + stats + low-confidence spots for review |

Derived stats are computed from `ShiftTimeline` + `GameWindow` + goals, and never stored as the
truth.

## Tech choices (tentative)

- Python, inside this repo, as a sibling package to `af/` (for example `st/`), reusing its decode,
  geometry, ice mask and period code.
- ultralytics for detection and tracking (already a dependency); add an OCR model chosen by spike
  2.
- The same cache-heavy, re-run-cheaply pattern as autotrack: slow GPU passes cached under
  `DIR\autotrack_cache` (or a sibling cache folder), fast logic on top.
- Detections today are 5 samples/s. Tracking will likely want 15+ fps around the benches and in
  scrums, so the extraction pass may need a higher rate or a second pass.

## Decisions

- **Both teams, every game.**
- **Players are identified by number only.** No names, and no roster is required as input. The
  game's roster is *discovered*: the set of numbers read confidently for each team. A roster
  could be added later as an optional prior, but nothing should depend on it. Consequence for B:
  "not on the bench" only means "on the ice" for numbers already discovered.
- **Shift length is wall time inside periods,** stoppages included. No clock reading is needed;
  the period windows from autotrack are enough.
- **+/-:** every goal gives +1 to the scoring team's skaters on the ice and −1 to the other
  team's, unless it was a power-play goal, in which case no +/- is given at all. Penalties are not
  detected. Instead, review asks about each goal: "Was this a power-play goal?" The answer is
  stored on the goal event, and the default is "no" until answered.
- **Reliability: mostly automatic.** A target of roughly 90–95% of on-ice time assigned to the
  right number, with no routine human pass over shifts. Low-confidence on/off events are still
  computed and stored (with their confidence) in `shifts.json`, but they are **not** part of the
  normal review flow. They sit behind a separate key or mode, for when something looks wrong.
  The normal review flow only gains the per-goal power-play question.
- **One rink, one mount, but not fixed pixels.** The camera's tilt and rotation move a little
  between games: on 2026-11-22 the boards rail is ~165 px higher in the frame than on
  2026-11-08. So the rail and the bench strip are placed per game from that game's autotrack ice
  mask (the foot of the near boards), with the rail at a fixed per-column offset from it
  (`st/regions.py`: `game_rail`, `game_strip`). On 2026-11-08 this reproduces the hand-measured
  rail to within 1 px and the same ledger. The bench sections (x ranges) are still constants.
- **Method: still open.** Two candidates: persistent tracking with numbers attached when they're
  easy (below), and a bench ledger that avoids whole-shift tracking on the ice (below).
- **Debug view on a switch.** Track ids, number reads with confidence, the identity attached to
  each track, and on/off events drawn over the video. During the spikes this is a debug-video
  command (like `python -m af.debugvid`). Later it's a toggle key in the app.
- **Ground-truth game: `D:\RawVideo\2026-11-08` (Sharks v Wookies).** There is no existing shift
  log or game sheet, so labels are made with a small tool: it proposes number reads and gate
  crossings, and a person confirms or corrects them.

## Open questions

2. Is a game sheet or score sheet available to check results against?
5. Are both benches and the penalty box fully in the camera frame at every game?
8. Duplicate numbers on one team, or players without a number (subs in plain jerseys)?
