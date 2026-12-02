# Spike: bench ledger (2026-11-08, Sharks v Wookies)

Branch `shift-tracking`. Code in `st/`. Cache in `D:\RawVideo\2026-11-08\shift_cache\`.

## Setup

- **Regions** (`st/regions.py`), in the base-rotation full-res frame (4799 px wide):
  a strip x 300–4400, y 2050–3250 covering the near ice, the boards and both benches, plus
  the boards rail line and three sections (left bench, middle, right bench).

  ![regions](st-regions.jpg)

- **Pass 1** (`python -m st.bench_extract GAME START END`): GPU decode at 10 fps, warp the strip at
  full resolution, YOLO11x + ByteTrack (ultralytics built-in), torso colour per box, upper-body
  crops every 3rd frame per track, plus a half-res strip proxy video. About 4.4 fps on the
  RTX 4080, so ~11 min per 5 min of game.
- **Teams** (`st/teams.py`): fixed colour rules for the spike: light blue = Sharks (A), dark =
  Wookies (B).
- **Contact sheets** (`python -m st.sheets CACHE OUT`): crops spread over each track, one row per
  track, for reading numbers by eye.
- **Ledger** (`python -m st.ledger CACHE`): track labels (`labels.json`) → per-number zone per
  second (ice or bench, from feet vs the rail) → on/off timeline and shifts.
- **Debug video** (`python -m st.debugvid CACHE OUT.mp4`): boxes coloured by team, with the track
  id, number and zone, the rail, and a panel with each team's on-ice and bench numbers from the
  ledger.

## No number reader yet

There's no OCR model in the venv, and installing one (PARSeq via torch.hub, plus timm and
pytorch-lightning) was blocked by the permission system while you were away. For this spike, the
numbers are read **by eye from the contact sheets** (by Claude, in-session). This measures
**whether the information is there** and whether the ledger logic works given correct reads.
It does not measure a production reader. Choosing and installing a reader is a decision for
you.

## Findings

### Autotrack's period 1 start is wrong on this game

`af.gameinfo` reports period 1 as 549–2157 s. 549–~900 s is **warm-up**: each team skates in its
own half, the benches are empty, and the board counts down a warm-up clock. The board shows
20:00 at 900 s, and play starts at about 930 s. The period rule ("clock running with skaters on
the ice") can't tell warm-up from play. That matters here (goal 2: only game time counts), and
it also means autotrack's intermission cut and P(live) are fed warm-up as play. Possible fixes:
read the clock digits (a reset to 20:00 marks the start), or detect warm-up from both teams
staying in their own halves.

The spike window is therefore **930–1230 s** (the first 5 minutes of play).

### Bench numbers are readable; near-ice numbers often are

![sample sheet](st-sheet-sample.jpg)

From the contact sheets (136 tracks on or near the benches, plus 8 found later), every skater
on both teams was identified within the 5 minutes:

- **Sharks (light blue):** 8, 9, 17, 33, 40, 55, 88 (7 skaters, a short bench)
- **Wookies (black):** 2, 3, 4, 11, 14, 21, 24, 27, 41, 63 (10 skaters, two lines)

Players standing at the bench boards have their backs to the camera and are read easily, often
together with the name bar. Seated players are harder (the number is lower on the back and
the bench rail hides part of it), but still mostly readable. Near-ice skaters (box taller than
150 px) are readable whenever their back is turned. Far-ice skaters are not.

Share of detections that ended up with a number (by eye, so an upper bound for any reader):

| | Sharks | Wookies |
|---|---|---|
| on the bench | 68% | 55%* |
| near ice (box > 150 px) | 65% | 48% |
| all ice | 25% | 18% |

\* Spectators in dark clothes standing among the Wookies bench count as "black team" in the
denominator, so the real share is higher.

### Tracking: stable on the bench, fragmented on the ice

- **722 tracks in 5 minutes,** median length about 4 s. Far-ice tracks break constantly.
- **Bench tracks are long:** 21 PRICE, 41 KASSEL, 4 KOVIESSEN and 63 TYHY each held one
  track for 60–90 s on the bench.
- **ID switches inside a track are common** at the boards and in the bench crowd: a track
  becomes someone else partway through. 15 of the ~114 labelled tracks needed splitting into
  several identities. A real reader has to read *continuously* along a track and split it when
  the number changes, not assign one number per track.
- **Team colour** needs a rule that tolerates the bench shadow: light blue there drops to V ≈ 70.
  The first rule dropped six Sharks bench tracks, including 33 BEVERIDGE entirely, and the
  Sharks results were badly wrong until it was fixed. The black team also attracts spectators
  in dark coats.

### Ledger results

The ledger uses per-second zones (ice or bench, from feet vs the rail) for each identified
number, then fills unseen gaps. Two ways of filling:

| Gap filling | Sharks: exactly 5 on ice | Sharks: 4–6 | Wookies: exactly 5 | Wookies: 4–6 |
|---|---|---|---|---|
| switch at the gap midpoint | 45% of seconds | 92% | 29% | 72% |
| switch placed to keep 5 on the ice, unseen shifts allowed | 78% | 95% | 91% | 100% |

The second row is **partly circular**: it optimises the very count it's scored on. The
independent check is the debug video. At 7 moments spread over the 5 minutes, I compared the
ledger's bench lists against who is visibly on each bench:

![spot check](st-spot-check.jpg)

- **Wookies: 7 of 7 correct.**
- **Sharks: 4 of 7 correct.** Two errors are an 8 vs 88 mix-up (a partly hidden "88" reads as
  "8", and one track holds both). One is 9 shown on the bench while he was on the ice (a short
  ice sighting lost to smoothing).

There's no ground truth for exact on/off *times* yet, so timing accuracy is **not measured**.

### What went wrong or wasn't done

- **No explicit crossing detection.** On/off comes from the zone (feet vs the rail) flipping,
  not from a tracked crossing at the gates. Players leaning over the boards and ice players right
  at the boards sit near the line, which the 3 s debounce mostly absorbs.
- **Unseen shifts are guesses.** 33 was never seen on the ice. The count rule gives him one long
  shift (1052–1230 s), which is plausible but unverified. A player with long gaps between
  sightings will always be weak.
- **Labels were made by eye** (Claude reading the sheets). A real reader will be worse, and
  hidden digits (8 vs 88, 3 vs 33, 4 vs 14 vs 24) are the main risk. Knowing the game's
  discovered roster helps: "8" partly hidden next to an "88" read is ambiguous, and should stay
  unread until confirmed.

### Speed

Measured on 10 s with the GPU otherwise idle:

| Stage | ms per frame (10 fps output) |
|---|---|
| ffmpeg decode + download of every source frame, then fps filter | ~104 |
| YOLO11x + ByteTrack at imgsz 2560 | ~79 (26 at imgsz 1600) |
| warp of the strip (CPU) | ~26 |
| torso colour | ~2 |

So ~3–4 fps; ~12 min per 5 min of game, or ~2.5 h per game. Fixes, in order: decode in a
background thread (overlaps with YOLO); drop frames on the GPU before downloading
(`-hwaccel_output_format cuda` + fps filter + `hwdownload`); YOLO at 1600 on the bench part
of the strip; warp on the GPU. Getting under ~30 min per game looks realistic. Running only the
benches and the near ice at full rate, and the far ice not at all, would cut it further.

## Conclusions

1. **The bench ledger works for identity.** Every skater was identified from the benches and
   near ice within 5 minutes, and the bench lists were right in 11 of 14 spot checks. The
   failures were specific: hidden two-digit numbers, and one team-colour bug.
2. **Bench + near-ice tracking is good enough; far-ice tracking isn't needed** for on/off.
3. **The count constraint matters a lot.** It fills unseen gaps far better than the midpoint
   rule, and is the main tool against the long gaps of players who are rarely seen.
4. **The biggest open item is the reader.** Everything above assumes reads as good as a person
   squinting at crops. That needs a real model, which needs a package install (see below).
5. **Warm-up detection is a prerequisite** (and an autotrack bug), since it decides when
   period 1 starts.

## Reader: off-the-shelf PARSeq

Installed (`timm`, `pytorch-lightning`, `nltk` in the venv; the model and weights in
`~/.cache/torch/hub`). `st/reader.py` reads a torso window of each crop. `st/eval_reader.py`
scores it against the by-eye labels. `st/autolabel.py` turns its reads into track labels for
the ledger.

**Framing matters a lot.** Standing bench players' boxes end at the boards, so the number sits
at 20–60% of the crop height, not lower. Squashing the window to PARSeq's 4:1 input works far
better than padding it. Reading 6 windows/squash variants and keeping the most confident read:

| confidence ≥ | reads | precision | labelled segments with a correct read | segments with a wrong read |
|---|---|---|---|---|
| 0.90 | 278 | 92% | 50 / 120 | 17 |
| 0.95 | 123 | 97% | 39 / 120 | 4 |

(Many labelled segments have no readable crop at all, since I labelled whole tracks from one
or two reads. So "of 120" understates it.)

**End to end** (reads at ≥0.95 → track labels → ledger), compared per second with the by-eye
ledger:

- It found 13 of the 17 skaters. **Missing:** Sharks 8; Wookies 2, 3, 63.
- It invented 6 numbers: Sharks 7, 10, 34; Wookies 1, 7, 17. These are mostly partial reads of
  17/27/41. Two of them (A#7, B#17) end up "on the ice" for most of the window and push real
  players off.
- **On/off agreement with the by-eye ledger: 55% of player-seconds.** Good for some players
  (33 and 11 at 99%, 40 and 55 at ~91%, 21 and 27 at ~88%), bad for others (4 at 33%, 14 at
  42%, 24 at 43%).

**So off the shelf it isn't enough.** Next, in order of expected payoff:

1. **Fine-tune PARSeq on our crops.** That's the standard route (SoccerNet's jersey-number
   pipelines do this). Training labels come from the by-eye sheets: crops in labelled segments
   where the number is visible. That needs a per-crop "visible" pass, which is a quick sheet
   review, faster than track labelling.
2. **Stricter roster discovery.** Require several reads on *different tracks* before a number
   joins the game's roster, and drop a number that is a substring of a much more frequent one
   (7 inside 17/27, 1 inside 11/41).
3. **Trust bench reads over ice reads.** Bench crops are bigger and steadier. On-ice reads
   should confirm known numbers, not add new ones.

## Round 2: stricter bench rule, stricter roster, fine-tuned reader

### Off-ice needs the box to reach well below the rail

From the debug video (Brad): skaters close to the bench were being called "bench". Measured
feet-to-rail distance:

- Bench players: YOLO boxes them down to their hidden feet, **median ~340 px below the rail**.
- Skaters at the boards: their feet bunch up just above the rail, with perspective spill up to
  ~100 px below it.

The new rule (`st/ledger.py`): **ice** if feet > 25 px above the rail, **bench** only if feet
> 150 px below it, **unknown** (no evidence) in between. The debug video now marks unknown as
`?`. With by-eye labels, both teams then hold 5 on the ice in 99% of seconds.

### Results

`st/compare.py` scores a reader-driven ledger against the by-eye ledger, per player-second
(a missing player counts as always off):

| Reader | Rules | Agreement |
|---|---|---|
| stock PARSeq | team per track, numbers read twice | 0.55 |
| stock | + strict roster (bench reads on ≥2 tracks, or ≥3 tracks anywhere; drop substrings of much more frequent numbers) | 0.69 |
| stock | + team per read (crop colour) | 0.64 |
| **fine-tuned** (time split) | strict roster, team per read | **0.81** |
| fine-tuned | + ignore reads from boxes < 150 px | 0.78 |

The ignore-small-boxes filter removes far-ice misreads but costs real reads, so it's an
option (`--min-read-h`) and off by default.

### Fine-tuning

`st/finetune.py` trains on 520 crops with a visible number (marked by eye on per-player grids,
`vis/visible.json`, 17 players, 48 sampled crops each), with jittered windows and light
augmentation, 30 epochs, a few minutes on the 4080. Scored on held-out *visible* crops (most
confident read over the 6 windows):

| Split | Top read correct | Read at conf ≥ 0.95 (precision) |
|---|---|---|
| stock, Wookies crops | 23% | 2% (100%) |
| **team**: train Sharks (192 crops), test Wookies | **40%** | 10% (91%) |
| stock, last 100 s | 23% | 2% (100%) |
| **time**: train first 200 s (354), test last 100 s | **72%** | 54% (95%) |

- **The time split is optimistic.** It's the same players and jerseys, and the end-to-end 0.81
  includes the training period. It's the score for "fine-tuned on this game". It says nothing
  about a new game.
- **The team split is the honest generalisation test**, a new jersey style and new numbers,
  and the gain is much smaller (23% → 40%). 192 crops of 7 numbers isn't enough to teach
  "jersey digits" in general.
- **New failure: the fine-tuned model reads the other team's numbers.** Sharks crops come out
  as "11" (a Wookies number) and Wookies crops as "8" or "40" (Sharks numbers). These
  invented numbers (A#11, B#8, B#40) pass the roster rules and take up ice time. It has
  partly memorised the training numbers.

### What this says

- The rules matter as much as the reader. Strict roster + bench weighting took stock from 0.55
  to 0.69 with no new model.
- Fine-tuning on the game itself works (0.81), which suggests a **per-game bootstrap**: a short
  human pass over roster grids ("is this #21?" for one grid per discovered number, a minute or
  two per game), then fine-tune or few-shot on that game. That conflicts with "mostly
  automatic", but the pass is per *number*, not per shift.
- For a reader that works on a new game with no human pass, it needs **far more varied
  training data**: several games, many jersey styles. The SoccerNet jersey-number data could
  pre-train it (a large download; not done).

## Round 3: manual validation and anonymous crossings

**Validation page** (`python -m st.validate CACHE`).
- **What it shows:** the review video, plus one timeline row per player. The truth starts as a copy of the ledger.
- **How to use it:** you confirm, move, add or delete shift starts and ends. It saves `truth.json`.
- **Scoring:** `python -m st.score CACHE LEDGER...` scores a ledger against players marked done. It also scores every confirmed edge, whether or not the player is done.

**First findings from the user's review (10 edges confirmed):**
- **Wookies 27 was lost on the ice during their first shift.** The ledger ended the shift at 996 with no crossing, because the 5-skater fit paired it with 2 coming on at 996. Really, 27 stayed on until 1031.2 and 2 came on at 1026.
- **14 and 24 checked out as different players.** A suspected 14/24 mix-up on the far-left bench turned out to be two different skaters standing together at 933–943 s: track 36 is GODFREY #14, track 51 is #24. Both labels are right. Crowded benches are still the hardest place to read numbers.

**Anonymous crossings** (`st/crossings.py`). Any track of a team going between the ice and the bench counts, with or without a number. There are two kinds:
- a zone flip within one track: at most 3 s apart, or up to 10 s if the track was followed without a break through the boards zone
- a hand-off: a track ends on one side and a track of the same team starts on the other within 2.5 s and 250 px

In 930–1230 s this found 45 crossings for the Wookies and 9 for the Sharks. The Sharks dressed 7 skaters and rarely change.

**Ledger change.** A switch now has to sit within 1.5 s of a crossing of the player's team in the right direction. Otherwise it pays a 200 penalty, which is far larger than any count error. Two more costs:
- **Shared crossing:** each crossing another player's switch already uses costs 100.
- **Penalty-free fallback:** staying in the last-seen state until first seen on the other side costs nothing.

Results:
- Wookies 27 and 2 move to the 1020–1034 line change (truth: 1031, 1026).
- Two confirmed Sharks edges at 941 move to 944 and 948. No Sharks crossing was detected there: 40 is first seen when already on the bench.

**Tried and rejected:** a 4x cost for 6 on the ice plus a 25 no-crossing penalty. The count fit started drifting again (B#14 off at 948, a 7 s phantom shift for B#63).

**The "seen on the ice" count is too noisy to use.** It counts each team's detections on the ice. It includes the goalie, referees in dark pants classify as Wookies, and light jerseys at the far end are often missed. Sharks read 2–4 when 5 are on. It's shown in the page as a hint only.

Confirmed-edge scores (10 edges, mostly confirmed at the old ledger's times, so biased toward it):

| Ledger | Within 2 s | Within 10 s |
|---|---|---|
| old ledger (count only) | 8 | 8 |
| with crossings | 6 | 9 |

More truth is needed before tuning further.

## Decisions needed

- **Per-game bootstrap vs fully automatic reader:** is a one-to-two-minute roster check per game
  acceptable (confirm one crop grid per discovered number)? If not, the next step is
  pre-training on public jersey-number data plus more of your games.

- **Ground truth for timing:** a person needs to confirm on/off times for these 5 minutes. The
  debug video (`D:\RawVideo\2026-11-08\shift_cache\bench_930_1230\debug_930_1230.mp4`) is the
  starting point.
- **Fine-tuning data:** OK to spend time building per-crop training labels (by-eye sheets,
  then person spot-checks) for fine-tuning the reader?
