# Spike: whole-ice tracking at the native frame rate (2026-11-08, Sharks v Wookies)

Branch `player-tracking` (off `shift-tracking`). Code in `pt/`. Cache in
`D:\RawVideo\2026-11-08\track_cache\dets_930_1230\`. Same window as the bench spike: 930–1230 s,
the first 5 minutes of play.

**Question:** how long can an off-the-shelf tracker hold one player on the ice, at the camera's
native 25 fps? This decides whether continuous player tracking (with identity carried between
number reads, and backfilled after a loss) is a realistic base for shift tracking and the
later metrics.

## Setup

- **Detection once, trackers offline** (`python -m pt.extract GAME START END`): every frame at
  25 fps, the base-rotation frame from the far boards to below both benches (x 0–4800,
  y 1550–3250), YOLO11x at full resolution (imgsz 4800, FP16). 7,500 frames, 324k boxes, 41 min
  on the RTX 4080 (3.1 fps). Plus a half-res video of the region.
- **Trackers** (`python -m pt.track CACHE --trackers ...`): all ship with ultralytics 8.4 and
  run on the cached boxes in under 75 s each for the 5 minutes: ByteTrack, BoT-SORT, OC-SORT,
  Deep OC-SORT, FastTrack, TrackTrack, plus `eiou`: ByteTrack matched on enlarged boxes (the core
  of Deep-EIoU, built for fast sports motion). No appearance model (ReID) yet, no camera-motion
  compensation (fixed camera).
- **Scoring** (`python -m pt.score CACHE`), with no new ground truth:
  - The bench spike's by-eye number labels (its 10 fps tracks) are carried over to our boxes
    where the two frame grids coincide (every 0.2 s, IoU ≥ 0.5). 11k boxes, all 17 skaters.
    **These identities exist only near the camera** (benches, boards, near ice).
  - *breaks/min*: on-ice tracks of a team starting or ending away from the bench and the frame
    edges, per minute. A break of one player's track makes one start and one end.
  - *swaps*: tracks that carry two carried-over identities (≥ 3 boxes each).
  - *shift hold*: for each of the 19 shifts in `truth.json` that start inside the window, the
    track holding the player when they step on (labelled within 3 s of "on"), and how long it
    keeps them before ending or turning into someone else. *Fully held* = it lasts to "off".
- **Debug video** (`python -m pt.debugvid CACHE TRACKER OUT.mp4 --start --end`): boxes by team,
  track id, carried-over identity, 2 s motion trails.

## Results

5 skaters per team are on the ice, so 10 breaks/min for a team is about **2 breaks per player per
minute**.

| Tracker | lost-track buffer | on-ice tracks ≥ 1 s | median on-ice track | breaks/min Sharks | breaks/min Wookies | swaps | median shift hold | shifts fully held |
|---|---|---|---|---|---|---|---|---|
| ByteTrack | 1.2 s | 288 | 8.1 s | 13.8 | 17.6 | 3 | 7.8 s | 0 / 19 |
| BoT-SORT | 1.2 s | 269 | 8.5 s | 13.4 | 17.8 | 6 | 14.4 s | 0 / 19 |
| OC-SORT | 1.2 s | 240 | 9.3 s | 12.1 | 14.2 | 12 | 15.8 s | 0 / 19 |
| Deep OC-SORT (no ReID) | 1.2 s | 232 | 10.2 s | 11.9 | 13.4 | 12 | 12.8 s | 0 / 19 |
| FastTrack | 1.2 s | 317 | 7.3 s | 17.6 | 19.5 | 8 | 7.7 s | 0 / 19 |
| TrackTrack | 1.2 s | 347 | 6.6 s | 20.5 | 24.3 | 7 | 14.4 s | 0 / 19 |
| eiou, +30% boxes | 1.2 s | 222 | 10.5 s | 9.9 | 13.6 | 9 | 16.3 s | 0 / 19 |
| eiou, +30% | 3 s | 218 | 10.6 s | 9.5 | 13.2 | 12 | 12.7 s | 0 / 19 |
| **eiou, +60%** | **3 s** | **192** | **13.7 s** | **7.7** | **10.7** | 14 | 17.1 s | 0 / 19 |
| eiou, +60% | 6 s | 190 | 13.7 s | 7.6 | 9.8 | 15 | 16.3 s | 0 / 19 |

(For comparison, the bench spike at 10 fps over the near strip only: 722 tracks, median 4 s.)

### Where and why tracks break

For ByteTrack and for eiou +60%, each on-ice break was classed by where it happened and whether
another person was within one body height:

| | breaks | at the ends (x < 1300 or > 3500) | in the middle | near another person | alone |
|---|---|---|---|---|---|
| ByteTrack | 314 | 52% | 48% | **86%** | 14% |
| eiou +60%, 3 s | 184 | 54% | 46% | **84%** | 16% |

48% of on-ice boxes are at the ends, so **the ends break no more often than the middle.**
Resolution and lens distortion are not what breaks tracks. **Contact and occlusion are:**
faceoffs, board battles, crossing paths. The 15% "alone" breaks are detector dropouts (blur, or
a player hidden behind the net or a referee).

## What this says

1. **25 fps helps a lot, but no tracker holds a whole shift.** The median on-ice track goes from
   ~4 s (bench spike, 10 fps) to 8–14 s. Not one of 19 shifts was held from "on" to "off" by
   any tracker. A player steps on and is held for a median ~15 s of a ~45–90 s shift.
2. **Breaks and swaps trade off.** Settings that join more (larger boxes, longer buffer) break
   less but swap more (3 swaps for ByteTrack, 14–15 for eiou +60%), and those are only the swaps
   near the camera, where labels exist. A swap is worse than a break: a break leaves a gap to
   join later, a swap silently gives a player someone else's ice time. **For stitching, prefer
   the cleaner, more broken tracks** (ByteTrack / BoT-SORT), and join them in a second stage
   that can use the whole game.
3. **The problem is occlusion, not distance.** That is good news for the far end of the ice:
   tracks are as stable there as in the middle. It also says where the work is: the joins are
   needed at contact, where two or three players' tracks end and start together. Those are
   small assignment problems (2–3 in, 2–3 out) that motion, team colour and appearance can decide
   much better than a frame-to-frame tracker.
4. **The join workload is moderate.** About 2 breaks per player per minute, so about 10 joins
   per team per minute of play, mostly at contacts between 2–3 players. Each join is a choice
   among few candidates, inside a closed set of the ~5 players the ledger says are on the ice.

## Next

- **Offline stitching**, scored the same way (shift hold, swaps): join track ends to starts
  within a few seconds, same team, plausible motion (feet speed, in pixels for now, rink metres
  once calibrated), then appearance. Start from ByteTrack's cleaner tracks.
- **Appearance features** (ReID) per track: start with a generic person ReID model's embedding
  per box, then one fine-tuned on this game's own tracks (positives along a track, negatives
  from boxes seen together in a frame).
- **A small far-ice identity truth**: carried-over labels only cover the near side, so swaps on
  the far side aren't measured. About 60 s of per-player labels for one team, from the debug
  video.
- **Rink calibration** (lens + pose) for speeds in m/s, which both stitching and the
  distance/speed metric need.
- **Speed**: detection at 25 fps is 41 min per 5 min of play (8 h per game). Threaded decode is
  already in; the rest is TensorRT, and detecting the far half at a lower rate than the near
  half.

## Round 2: cutting tracks where the jersey colour changes

Brad saw Sharks #40's track swap teams in the debug video (eiou +60%, around 1018 s). The data:
track 12 held Sharks #33, then #8, then #40 on the bench side; at 1018.8 s it jumped to a Wookie
crossing past, and from about 1031 s to 1149 s it followed a referee around the whole ice.
That video was forward tracking only. What made the swap hard to see was the overlay: each
box's number was the track's most common carried-over identity, and its colour the track's
median jersey colour, both taken over the whole track. Both are now per box (below).

**`python -m pt.split CACHE TRACKER`** cuts a track where its jersey colour changes for good.
Each box gets its own class from its torso colour: Sharks (light blue), Wookies (black),
referee (warm, low-saturation mid grey), or unknown (no vote). The classes are smoothed along
the track (majority over ~0.5 s, then runs shorter than 1 s, or 3 s for referee, merged
away) and the track is cut where the remaining runs meet. Writes `tid_<TRACKER>_split.npy`.

**The first rule cut far too much.** With the bench spike's team rule (Sharks / Wookies /
other), ByteTrack got 198 cuts, and every cut that had carried-over numbers on both sides was
the same player (20 of 20). Players at the boards and in the bench shadow lose saturation and
drop to "other" for a few seconds. Colour stats of labelled boxes showed a Shark keeps its hue
(~105) even then, and referees sit apart (H ≈ 12, S ≈ 45, V ≈ 125). With those classes:

| Tracker | cuts | Sharks↔Wookies | ↔referee | checkable cuts that were the same player |
|---|---|---|---|---|
| ByteTrack | 56 (was 198) | 34 | 22 | 1 |
| eiou +60%, 3 s | 100 (was 260) | 63 | 37 | 3 |

16 random ByteTrack cuts checked by eye (crops 0.5 s either side): **11 real swaps between
players**, mostly in contact, including a referee to a Wookie; 3 spectators behind the glass
(harmless); 1 false (the Wookies goalie: white pads read as referee); 1 unclear (a referee
beside the Sharks bench).

Scores after cutting (*team swaps*: on-ice tracks whose jersey colour changes for good, a
cross-team swap measure over the whole ice, not just near the camera):

| Tracker | team swaps | swaps (carried-over numbers) | breaks/min Sharks | breaks/min Wookies | median on-ice track |
|---|---|---|---|---|---|
| ByteTrack | 37 | 3 | 13.8 | 17.6 | 8.1 s |
| ByteTrack, cut | 0 | 3 | 16.8 | 20.8 | 7.2 s |
| BoT-SORT | 25 | 6 | 13.4 | 17.8 | 8.5 s |
| BoT-SORT, cut | 0 | 6 | 15.4 | 19.8 | 7.9 s |
| eiou +60%, 3 s | 56 | 14 | 7.7 | 10.7 | 13.7 s |
| eiou +60%, 3 s, cut | 0 | 12 | 12.6 | 16.6 | 10.0 s |

What this says:

- **Cross-team swaps are common and cheap to remove.** In 5 minutes ByteTrack's on-ice tracks
  swapped team 37 times and eiou +60%'s 56 times. A cut costs about 3 more breaks per team per
  minute, and a break is the right outcome: it leaves the decision to the joining step.
- **Same-team swaps are untouched.** The swaps the carried-over numbers can see barely move
  (14 → 12 for eiou; 3 → 3 for ByteTrack): almost all of them are teammates (B#14/B#24,
  B#4/B#63, A#55/A#9), many in the crowded benches. Colour can't separate teammates;
  appearance features or the joining step must.
- **The joining tracker's gain mostly disappears once cut.** eiou +60% looked best on breaks,
  but much of that was joining across teams. Cut, it still breaks least (12.6 / 16.6 per
  minute against 16.8 / 20.8) but carries 4× ByteTrack's same-team swaps near the camera. For
  joining offline, **cut BoT-SORT or ByteTrack tracks remain the cleaner start.**
- One remaining "cross-team" labelled swap (A#17 + B#24 at 1194 s) is light blue for its whole
  4.6 s: a wrong carried-over label, not a swap.
- Known false cut: goalies (pads read as referee). Goalies need their own handling anyway
  (crease position, pads), and aren't part of shifts.

The debug video now draws everything per box: box colour is that frame's class (white =
referee, grey = unknown), and a number appears only on boxes carrying a carried-over read.
Videos for 1010–1070 s: `debug_eiou_x6_b75_1010_1070.mp4` (uncut, shows the #40 swap) and
`debug_bytetrack_split_1010_1070.mp4`.

## Round 3: same-team swaps, with appearance

Colour can't see a swap between teammates. This round tried a generic appearance embedding to
find and fix them at contacts.

- **`python -m pt.embed CACHE`**: an embedding per box from full-resolution crops (252×112),
  DINOv2 ViT-S/14, frozen: no person-ReID training, no fine-tuning. 316k boxes, 22 min (5.7 fps;
  the decode is the cost, as in pass 1).
- **`python -m pt.swaps CACHE TRACKER --mode fix|cut|both`**: contacts are episodes where two
  same-team tracked boxes overlap (IoU ≥ 0.3). For each, each track's mean embedding comes from
  the nearest *clean* boxes (overlapping no other box by more than 0.1; up to 1.5 s worth,
  within 5 s) before and after. If the crossed match beats the straight one by 0.03 it's a
  swap. It also handles a track that starts or ends in the contact (one in, two out; two in,
  one out). `fix` exchanges the tails on a swap; `cut` cuts both tracks at swaps and at
  contacts it can't decide; `both` fixes swaps and cuts undecided ones. Each contact is logged
  with its scores and, from carried-over numbers, its truth (`swaps_<tracker>_<mode>.json`).

### Can a frozen embedding tell teammates apart?

From labelled boxes only (near the camera):

| | similarity, 10th / 50th / 90th percentile |
|---|---|
| single boxes, same player, > 2 s apart (10 s test clip) | 0.54 / 0.73 / 0.84 |
| single boxes, teammates | 0.39 / 0.62 / 0.76 |
| 1.5 s window means, same player | 0.56 / 0.83 / 0.96 |
| 1.5 s window means, teammates | 0.54 / 0.75 / 0.87 |

The nearest teammate box (> 2 s apart) is the right player 62% of the time (chance ~17%).
Window means separate same player from teammate with an AUC of only 0.64. But a decision at a
contact compares before and after within a few seconds, where pose, lighting and place barely
change. Simulated with clean windows of two labelled teammates 1.5–6 s apart, **98% of
swap-or-not decisions are right.** The signal is there when clean views exist.

### At real contacts

ByteTrack (colour-cut) has 671 same-team contacts in 5 minutes:

| where | contacts | decided | undecided (no clean views on some side) | a track starts or ends in it |
|---|---|---|---|---|
| ice | 251 | 115 | 113 | 23 |
| boards (between ice and bench) | 135 | 21 | 98 | 16 |
| bench | 285 | 17 | 238 | 30 |

- **Most contacts can't be decided:** the players stay overlapped for seconds either side,
  above all on the benches, so there are no clean views to compare.
- **Real same-team swaps at contacts are rare for ByteTrack.** Of ~180 contacts where
  carried-over numbers are known on both sides, 4 were swaps. (A first truth rule also counted
  hand-offs, one track ending as another starts on the same player, as swaps. Those are
  breaks.)
- **Decisions are unreliable where they're made.** On the ice all 17 checkable non-swaps were
  kept, correctly. But of the 12 ice swaps it called (checked by eye; no numbers there), about
  3 look right (e.g. Wookies #63 at the bench at 1026.9 s), 2–3 look wrong (one hands a
  skater's track to the Sharks goalie), and the rest can't be told from the crops. At the
  boards and bench, 5 of its swaps were checkably wrong. Several "swaps" were a second,
  duplicate box on the same player ending in the contact.

### End to end

| Tracks | swaps (carried-over numbers) | team swaps | breaks/min Sharks | breaks/min Wookies | median on-ice track |
|---|---|---|---|---|---|
| ByteTrack, colour-cut | 3 | 0 | 16.8 | 20.8 | 7.2 s |
| + fix swaps by appearance | **9** | 1 | 16.4 | 20.6 | 7.4 s |
| + cut at swaps and undecided contacts | 2 | 0 | 24.4 | 25.8 | 5.9 s |
| + fix swaps, cut undecided | 5 | 1 | 22.3 | 25.4 | 6.3 s |
| eiou +60%, colour-cut | 12 | 0 | 12.6 | 16.6 | 10.0 s |
| + fix swaps by appearance | **15** | 0 | 12.6 | 16.5 | 10.0 s |
| + cut at swaps and undecided contacts | 4 | 0 | 22.4 | 24.0 | 6.5 s |
| + fix swaps, cut undecided | 9 | 0 | 20.8 | 22.2 | 6.9 s |

### What this says

1. **Fixing swaps inside tracking with a frozen embedding makes things worse** (3 → 9 swaps for
   ByteTrack, 12 → 15 for eiou). Wrong fixes outnumber right ones, and a wrong fix is a new
   swap.
2. **Cutting at uncertain contacts works, but costs as much as it saves.** eiou cut that way
   gets to 4 swaps at 22–24 breaks/min, no better than plain colour-cut ByteTrack (3 swaps at
   17–21). The cheapest clean tracklets are still **ByteTrack + colour cut**, with few teammate
   swaps near the camera (3 in 5 minutes).
3. **So teammate identity belongs in the joining step, not in the tracker.** There it's a
   choice among the ~5 players of a team on the ice, over whole tracklets, with number reads
   as anchors, and appearance is one cost among several (gap, motion, head count), not the
   only evidence at one contact.
4. **A frozen generic embedding is weak for teammates** (window AUC 0.64). For the joining
   step it should be fine-tuned on the game itself: positives along a tracklet, negatives from
   same-team players seen in the same frame. That needs no labels.
5. **Not measured:** teammate swaps on the far side, where there are no numbers. The far-ice
   truth task still stands.

## Round 4: joining tracklets

**`python -m pt.join CACHE TRACKER [--ice-only] [--accept 1.5] [--max-gap 5] [--suffix S]`**
joins colour-cut tracklets into longer tracks. Writes `tid_<TRACKER>_join<S>.npy` and
`join_<TRACKER><S>.json` (every join with its costs, zone and, from carried-over numbers, its
truth).

- **Tracklets:** player tracklets only (smoothed jersey class Sharks or Wookies, at least half
  the boxes on the ice or the bench). 405 for colour-cut ByteTrack in the 5 minutes.
- **Candidates:** same team; the start 0–5 s after the end; the start's feet reachable from where
  the end was heading (2 m + 9 m/s × gap). Pixels become metres through the box height (a
  skater's box is ~1.8 m), which absorbs most of the perspective and lens distortion with no
  rink calibration. `--ice-only`: both the end and the start on the ice.
- **Cost:** distance from the predicted point in metres ÷ (1 + gap), + 0.3 × gap, + (1 − cosine)
  of the frozen appearance means at the two ends.
- **One global assignment** (Hungarian): each end joins at most one start and each start at
  most one end, with "no join" at cost `--accept`. Joins that a cheaper option of their end or
  start would beat (that option taken by another) are left unjoined as ambiguous.

**Truth for a join:** the carried-over numbers nearest the join on each side, if read within
2 s of it. (A first version took the last and first numbers anywhere on the two tracklets; an
older read can predate an unseen swap, and it made precision look like 68%.)

### Results

| Joining | joins | checkable: right / wrong | breaks/min Sharks | breaks/min Wookies | swaps (numbers) | median on-ice track | median shift hold |
|---|---|---|---|---|---|---|---|
| none (colour-cut ByteTrack) | | | 16.8 | 20.8 | 3 | 7.2 s | 7.8 s |
| everywhere, accept 1.5 | 191 | 13 / 2 | 9.3 | 10.4 | 11 | 12.9 s | 14.6 s |
| **ice only, accept 1.5** | 127 | 5 / 0 | 9.8 | 11.3 | **4** | 10.6 s | 12.7 s |
| ice only, accept 2.0 | 147 | | 8.8 | 10.0 | 4 | 11.3 s | 12.7 s |
| ice only, accept 2.5 | 154 | | 8.4 | 9.2 | 4 | 11.9 s | 12.7 s |
| ice only, accept 2.0, gaps to 10 s | 147 | | 8.8 | 10.0 | 4 | 11.3 s | 12.7 s |
| ice only, accept 1.5, appearance × 2 | 110 | | 9.9 | 12.8 | 4 | 10.1 s | 12.7 s |
| ice only + "the only candidate either side" up to 3.0 | 130 | 5 / 1 | 9.6 | 11.1 | 4 | 10.5 s | 12.7 s |

No variant holds any of the 19 shifts from "on" to "off".

- **Joining halves the breaks.** About 2 breaks per player per minute become about 1.
- **Join on the ice only.** Most of the swaps the joins made were at the benches and boards:
  Wookies 4/63 and 14/24 standing side by side, the crowd at 930–960 s. Ice-only keeps almost
  all of the gain (9.8/11.3 against 9.3/10.4 breaks/min) at 4 swaps instead of 11. The benches
  are the ledger's ground anyway, and where numbers are read.
- **Ice joins look mostly right.** Only 6 of ~130 ice joins have numbers nearby. 15 random ice
  joins checked by eye (last box of one tracklet, first box of the next): ~11 clearly the same
  player (often a goalie, or a skater hidden for a moment), 2–3 doubtful (the box moves between
  two overlapping players), 1 a spectator at the glass.
- **Local joining has hit its limit.** Of the 117 on-ice ends left unjoined (accept 1.5, all
  zones), 89 had a candidate within reach that cost more than `accept`, 23 lost their best
  candidate to another end, and only 5 had no later tracklet within 5 s. Longer gaps add
  nothing; a higher threshold adds a few joins; more weight on the frozen appearance loses
  joins.

### What this says

1. **Short-range joining is worth doing** (ice only, accept 1.5–2.5): it halves the breaks with
   little added swapping.
2. **The rest needs global evidence**, not a better local cost. The remaining ~1 break per player
   per minute sits at contacts where 2–3 tracklets end and start together and motion can't tell
   them apart. What can:
   - **Head count:** each team has 5 skaters and a goalie on the ice, so at any moment about 6
     of its tracks should be live. Assigning tracklets to ~6 "slots" per team over a shift (min-
     cost flow) forces every on-ice end to continue somewhere.
   - **Number reads as anchors:** a read anywhere on a chain names the whole chain, and two
     reads of different numbers forbid a join.
   - **Appearance fine-tuned on the game**, for the contacts motion can't settle.
3. **Shift hold doesn't move past ~13–15 s**, because a shift still breaks once or twice somewhere
   and the hold stops at the first break. The slot assignment above is what can carry a player
   through a whole shift.

## Round 5: a busier bench (2026-11-22, Sharks v Rink Rats, 1000–1300 s)

The same pipeline on a game with a much fuller bench, with no labels (no number reads were
carried over, so swaps, shift hold and join truth can't be measured; the debug clips are the
check). Detection 41 min, appearance 23 min, the rest a few minutes.

**Two things didn't carry over between games:**

- **Fixed pixel regions.** The camera's tilt changed: the boards rail is ~165 px higher in the
  frame than on 2026-11-08. The rail and the bench strip are now placed per game from the game's
  autotrack ice mask (`st/regions.py`: `game_rail`, `game_strip`), for both `st/` and `pt/`.
  On 2026-11-08 this reproduces the hand-measured rail within 1 px and the same ledger.
- **Jersey colours.** Rink Rats wear black with a large gold logo, so on the ice their torso reads
  warm and mid-bright (H ~15, S 50–80, V 60–120), not black; their referees are also brighter.
  With the 2026-11-08 rules 39% of on-ice boxes were unknown. `pt/split.py` now has a hand-set
  colour profile per game folder (`PROFILES`): 26% unknown on the ice.

**Scoring change:** a track's team for counting breaks is now the label of its longest smoothed
colour run with the game's profile (was `st.teams.classify` on the track's median colour, which
only knows 2026-11-08). That moves 2026-11-08's numbers (colour-cut ByteTrack 16.8/20.8 →
21.2/21.9 breaks per team-minute); both games below use the new rule.

| | 2026-11-08 | 2026-11-22 |
|---|---|---|
| people in view per frame | 43 (bench 10) | 49 (bench 17) |
| cross-team swaps the colour cut removes (ByteTrack) | 37 | 54 |
| colour-cut ByteTrack: breaks/min Sharks / opponent | 21.2 / 21.9 | 23.2 / 31.4 |
| median on-ice track | 7.2 s | 6.6 s |
| + ice-only joins, accept 1.5: joins | 127 | 171 |
| breaks/min Sharks / opponent | 12.0 / 11.6 | 12.7 / 18.6 |
| median on-ice track | 10.6 s | 9.5 s |
| + ice-only joins, accept 2.0: breaks/min | 10.6 / 10.1 | 11.7 / 17.6 |

- **The busier bench barely matters on the ice.** The Sharks track as well as in the first game.
  The extra people are on the bench, where tracks aren't trusted anyway.
- **The opponent breaks ~50% more**, which fits their colour being harder to read (more
  unknown boxes, so fewer team checks to cut and gate on).
- **Colour cuts by eye:** 15 of 16 sampled on-ice Shark/Rink Rat cuts are real swaps. Off the ice
  they're worse: Sharks in the bench shadow read as the dark team, and a person printed on a
  boards advert is detected and flickers between classes. Neither touches the on-ice numbers;
  both belong to fitting colours per game.

Debug clips: `D:\RawVideo\2026-11-22-Sharks\track_cache\dets_1000_1300\debug_bytetrack_split.mp4`
and `debug_bytetrack_split_join_ice.mp4`.

## Round 6: detection at lower cost (tiles, scaled-down passes)

**`python -m pt.tiles GAME START END [--every 2]`** runs, on one frame every 2 s (150 frames
per game), the full-resolution pass (4799 × 1700 at imgsz 4800, what `pt.extract` does) and
cheaper variants, and scores each against the full pass on the same frames: recall of its boxes
with conf ≥ 0.3 (IoU ≥ 0.5), by box height and zone. FP16, GPU time only, RTX 4080.

| variant | ms/frame 11-08 / 11-22 | recall 11-08 / 11-22 | boxes < 60 px tall | on the ice |
|---|---|---|---|---|
| full, imgsz 4800 (reference) | 204 / 194 | – | – | – |
| 1280 tiles (5 × 2, ≥ 256 px overlap) | 359 / 336 | 99.7% / 99.0% | 99.6% / 99.2% | 100% / 99.7% |
| whole band, imgsz 3200 | 80 / 74 | 99.1% / 98.9% | 98.9% / 98.7% | 99.6% / 99.5% |
| whole band, imgsz 2560 | 52 / 49 | 97.7% / 96.4% | 96.1% / 87.9% | 99.4% / 93.0% |
| whole band, imgsz 1920 | 35 / 34 | 86.5% / 88.1% | 56.7% / 50.9% | 99.2% / 85.9% |

- **Tiles cost more, not less.** Covering 1700 px of height with 1280 px tiles takes two rows
  overlapping by ~860 px, so ten tiles are ~2× the band's pixels. They find the same people as
  the full pass (0.1–0.5 extra boxes per frame), so they buy nothing here. Tiles only pay when the
  model would otherwise be run on a downscaled frame.
- **imgsz 3200 is the sweet spot**: 99% of the full pass's boxes, including the far-side skaters,
  at ~2.5× less GPU time. At 2560 the far side starts to go on 2026-11-22 (88% of small boxes,
  93% on the ice); at 1920 half the far skaters are lost.
- **Inference isn't the whole cost.** `pt.extract` runs at ~3 fps (~330 ms a frame) of which
  ~200 ms is inference; decode, warp, torso colour and the proxy encode are the rest, and run in
  series with it. At imgsz 3200 expect ~5 fps unless that work is overlapped too.
