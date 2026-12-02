# Shift tracking: tasks

## TODO
- Validate the whole first period of 2026-11-08 (930–2157 s, cache bench_930_2157): reader-seeded truth, with the 930–1230 truth carried over (extracted, read, ledger built with `--roster` from the 930–1230 truth; ready to check: `python -m st.validate D:\RawVideo\2026-11-08\shift_cache\bench_930_2157`)
- Decide: per-game roster check (confirm one crop grid per number) vs a fully automatic reader
- Reader generalisation: label a second game (different jerseys) and test the team-split model on it
- Stop cross-team number leaks: a number read on one team's crops shouldn't come from the other team's training set
- Pre-train on public jersey-number data (SoccerNet) if the per-game check is ruled out
- Ground truth: confirm on/off times for 930–1230 s of 2026-11-08 with `python -m st.validate CACHE` (writes truth.json), then score with `python -m st.score CACHE ledger.json ledger_auto_parseq_jersey_time.json`
- Hold back partly hidden two-digit reads (8 vs 88)
- Warm-up detection, so period 1 starts at the real start (also fixes autotrack's period/cut times)
- Team colour: fit the two jersey colours per game (2-cluster) instead of fixed rules; keep spectators out
- Tune crossing-aware switch placement once more truth is in (Sharks 941 change has no detected crossing)
- Check track 2631 (1171–1184 s, labelled 14): the crops look more like 24
- Seen-on-ice count: exclude goalie/referees and recover far-end light jerseys before using it as evidence
- Speed: threaded decode, GPU-side frame drop, YOLO at 1600 on bench + near ice, GPU warp
- Run the ledger on a whole game and spot-check every period start
- Stats from the timeline: shift length (wall time in periods), linemates, +/-
- Review: ask "power-play goal?" for each goal; PP goals give no +/-
- Optional shift-review mode (separate key, not part of normal review) for low-confidence on/off events
- Debug overlay toggle key in the app
- Spike (only if the ledger falls short): track whole shifts on the ice

## DONE
- Measure skater box sizes by ice depth and eyeball number legibility on 2026-11-08
- Choose which candidate to spike first: bench ledger
- Map the fixed regions on the raw frame (st/regions.py, st-regions.jpg)
- Bench extractor: YOLO11x + ByteTrack on the near strip at 10 fps, crops, proxy (st/bench_extract.py)
- Contact sheets for labelling (st/sheets.py)
- Label 930–1230 s by eye from the sheets (114 tracks, all 17 skaters identified)
- Ledger with 5-skater switch placement and unseen-shift insertion (st/ledger.py)
- Debug video (st/debugvid.py)
- Spot-check the ledger against the debug video (Wookies 7/7, Sharks 4/7); write up in shift-tracking-spike-bench.md
- Profile the extractor (decode ~104 ms, YOLO ~79 ms, warp ~26 ms per frame)
- Install PARSeq (requirements-shift.txt); reader with multi-window reads (st/reader.py)
- Score off-the-shelf PARSeq: 97% precision at 0.95; end-to-end ledger agrees 55% with by-eye (st/eval_reader.py, st/autolabel.py)
- Split tracks by changes of number along the track (st/autolabel.py)
- Stricter off-ice rule: bench only when feet > 150 px below the rail; unknown in between (st/ledger.py)
- Strict roster discovery + bench weighting + team per read (st/autolabel.py): stock 0.55 -> 0.69
- Per-crop visible labels (520 crops, vis/visible.json) and fine-tuning (st/finetune.py): 0.81 on this game; team-split generalisation 23% -> 40%
- Ledger comparison tool (st/compare.py)
- Manual validation page (st/validate.py + validate.html, review.mp4) and truth scoring (st/score.py: per-second agreement, crossing timing, missed/extra, misread players)
- Anonymous board crossings (st/crossings.py) used as evidence for ledger switches; validation page shows crossings, seen-on-ice counts and clearer count highlighting; score.py scores confirmed edges
- Whole-period support: extractor spans source files with game-relative times; reader trained on all 520 labelled crops (models/parseq_jersey_all.pt); validation page zooms/pans (overview strip, wheel, +/-/0), scrubs the playhead by dragging, carries an earlier truth.json in (--carry)
