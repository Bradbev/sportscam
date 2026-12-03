# Player tracking: feasibility, revisited with spike data (2026-12-03)

The original questions: can players be tracked continuously, so shift tracking depends less on
number reads? And are these feasible: puck control time per player, passes made and received,
distance and speed per player? Resolution and lens distortion were the suspected limits.

Data: two 5-minute windows, 2026-11-08 (930–1230 s, Sharks v Wookies, with carried-over number
labels and 15 edges confirmed by eye) and 2026-11-22 (1000–1300 s, Sharks v Rink Rats, a much
busier bench, no labels). Details in `player-tracking-spike-native.md` (Rounds 1–6).

## 1. Will tracking give better shift tracking than the bench ledger?

**Not on its own.** Continuous tracking can't carry a player's identity through a whole shift.
It can make the bench ledger more accurate, by giving it on/off timing, an on-ice head count and
more number reads. The design to aim for is the ledger plus tracking, with the ledger still
deciding who is who.

### Why tracking can't carry identity through a shift

- **Shifts are long.** The 9 complete shifts in the 2026-11-08 truth last 93–203 s.
- **Tracks are short.** After ice-only joining, each team has ~12 breaks per minute with ~6
  players on the ice: ~2 breaks per player per minute, so a 2-minute shift comes in 4–5 pieces.
- **The weak point is the joins.** Joining has hit its limit: the ~1 break per player per
  minute left is at pile-ups where 2–3 tracks end and start together and motion can't tell them
  apart. No method held any of the 19 shifts from start to end; the median hold is ~13 s.
- **Nothing else identifies teammates.** A frozen DINOv2 appearance embedding made swaps worse,
  so it can't tell same-uniform teammates apart. Far-side players are 40–60 px tall, too small to
  read numbers.

### Where tracking helps the ledger

- **On/off timing**, the ledger's weak spot. Against the 15 edges confirmed by eye:

  | Ledger | within 2 s | within 5 s | within 10 s |
  |---|---|---|---|
  | from by-eye number reads | 6 | 8 | 11 |
  | from the automatic reader | 3 | 5 | 6 |

  (Per-second agreement, 95% and 70%, is biased: the truth file was seeded from the by-eye
  ledger.) The ledger mostly knows *who* was on, not *when* they changed. Tracks at 25 fps
  across the boards give that timing.
- **On-ice head count.** The bench spike gave up on its count (Sharks read 2–4 when 5 were on).
  With whole-ice tracking each team shows 5 or 6, goalie included:

  | | 4 or fewer | 5 | 6 | 7 or more |
  |---|---|---|---|---|
  | 2026-11-08 Sharks | 17% | 40% | 41% | 2% |
  | 2026-11-08 Wookies | 14% | 31% | 48% | 6% |
  | 2026-11-22 Sharks | 37% | 48% | 12% | 2% |
  | 2026-11-22 Rink Rats | 12% | 28% | 38% | 22% |

  Good enough to rule out impossible line changes, not to place them alone.
- **More number reads per player.** On-ice pieces last ~10 s against ~4 s for the bench
  spike's tracks, so one read covers more time. Not measured.
- **A busier bench.** Tracking on the ice wasn't affected: Sharks 12.7 breaks per minute on
  2026-11-22 against 12.0 on 2026-11-08. The bench itself is still the hard area for both
  methods. Tracking takes pressure off it but doesn't fix it.

### Gaps and next step

- Only 15 edges of timing truth, and the combined design is untested.
- **Next spike:** feed the track crossings and head count into the ledger and score it. That
  needs the on/off times for the 5 minutes (~30 shifts) confirmed in the validation page.
- A bench camera is still the most direct fix for reading numbers on a crowded bench.

## 2. Distance and speed

- **Per track: feasible now**, roughly. Box height converts pixels to metres (a skater is
  ~1.8 m) without a rink calibration, and an on-ice piece of ~10 s is enough to measure speed.
- **Per player per game: not feasible yet.** It needs the identity that breaks every ~30 s.
- **Feasible now:** team totals; top speeds of tracks that carry a number read; per-shift
  figures once the ledger gives the shifts.
- **For accurate metres:** a lens model plus a rink calibration, which needs the rink
  measurements.

## 3. Puck control and passes

- **Unmeasured:** there's no puck-detection data yet.
- Both need a puck detector. The puck is a few pixels and blurred at 25 fps on the far side.
- Both also need to know which player has the puck at that moment: the identity problem again.
- **Which team has the puck** looks more reachable than which player. Player-level control and
  passes are the least feasible of the three metrics.
- Next step if wanted: a puck-detection spike.

## 4. Resolution and distortion

- **Resolution limits identity, not detection.** Full-resolution detection finds the far-side
  players. The band scaled down to 3200 px finds 99% of the same boxes at 2.5× less GPU time;
  1280 px tiles find the same people and are slower (Round 6). What resolution blocks is
  reading far numbers and telling teammates apart.
- **Distortion hasn't blocked anything so far.** Placing the rail from each game's ice mask, and
  converting with box height, absorb it. It matters again for metric distance and speed.

## 5. Each game needs its own setup

- **Camera position:** the tilt moved the boards rail 165 px between the two games. The rail and
  bench strip are now placed automatically from each game's ice mask.
- **Team colours:** the Rink Rats (black with a gold logo) needed their own hand-set profile.
  Fitting team colours per game automatically is still a task.
