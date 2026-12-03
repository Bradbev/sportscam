# Player tracking: tasks

## TODO
- Slot assignment per team over a shift (min-cost flow: ~5 skaters + goalie live at once), on top of the ice-only joins
- Number reads as anchors in joining: a read names its chain; two different reads forbid a join
- Team colours fitted per game (2-cluster + referee) instead of hand-set profiles; bench shadow and boards adverts; goalies handled separately
- Appearance fine-tuned per game without labels (positives along a tracklet, negatives from same-team players in the same frame), for the joining step
- Duplicate boxes on one player (two overlapping tracks of the same person): merge before joining
- Far-ice identity truth: ~60 s of per-player labels for one team, to measure swaps away from the camera
- Rink calibration: lens model (Gyroflow profile or checkerboard) + pose from rink markings; needs rink measurements
- Check the camera settings: stabilisation off, distortion correction off
- Speed: detect at imgsz 3200 (99% of full-res boxes, 2.5x less GPU), overlap decode/warp/colour with inference; then TensorRT
- Feasibility of distance/speed per player, once tracking + calibration work
- Feasibility of puck control time and passes

## DONE
- Native-rate detection cache over the whole ice + benches (pt/extract.py): 930–1230 s of 2026-11-08, 41 min on the 4080
- Offline tracker runner over cached boxes (pt/track.py): ultralytics ByteTrack, BoT-SORT, OC-SORT, Deep OC-SORT, FastTrack, TrackTrack, plus expanded-IoU ByteTrack
- Tracker scoring from the bench spike's carried-over labels (pt/score.py): breaks/min, swaps, shift hold
- Debug video with tracks, teams and carried-over identities (pt/debugvid.py)
- Tracker comparison and break analysis; write-up in player-tracking-spike-native.md
- Cut tracks where the jersey colour changes (pt/split.py): removes all cross-team swaps (37 per 5 min for ByteTrack) for ~3 more breaks per team per minute
- Per-box debug overlay (box colour = that frame's class, numbers only where read) and a whole-ice team-swap score
- Same-team swaps with a frozen DINOv2 embedding at contacts (pt/embed.py, pt/swaps.py): fixing makes swaps worse (3 -> 9); cutting costs as much as it saves; teammate identity moves to the joining step
- Local tracklet joining (pt/join.py): global assignment of ends to starts on motion, gap and appearance; ice only halves the breaks (16.8/20.8 -> 9.8/11.3 per team-minute) for 3 -> 4 swaps; no shift held whole yet
- Busier bench (2026-11-22, no labels): per-game rail and strip from the ice mask (st/ and pt/), a colour profile for Rink Rats; Sharks track as well as on 2026-11-08, the opponent breaks ~50% more
- Detection cost (pt/tiles.py): 1280 tiles cost 1.7x the full pass for the same boxes; the band at imgsz 3200 keeps 99% of boxes at 2.5x less GPU time
