# Player tracking: tasks

## TODO
- Offline stitching of cut BoT-SORT/ByteTrack tracks (team, gap, motion; closed set from the ledger), scored by shift hold and swaps
- Team colours fitted per game (2-cluster + referee) instead of 2026-11-08 constants; goalies handled separately
- Appearance fine-tuned per game without labels (positives along a tracklet, negatives from same-team players in the same frame), for the joining step
- Duplicate boxes on one player (two overlapping tracks of the same person): merge before joining
- Far-ice identity truth: ~60 s of per-player labels for one team, to measure swaps away from the camera
- Rink calibration: lens model (Gyroflow profile or checkerboard) + pose from rink markings; needs rink measurements
- Check the camera settings: stabilisation off, distortion correction off
- Speed: TensorRT detector, far half at a lower detection rate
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
