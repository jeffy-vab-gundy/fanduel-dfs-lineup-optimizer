# NBA DFS (FanDuel) Optimizer & Simulator — Claude Code context

Owner (Jeff, FD entry name "icemamba") builds FanDuel NBA DFS lineups ($0.05, 150-max Main slates) with a Python optimizer/simulator (goal: rival SaberSim) and a phone web UI.
Long-term goal: **roster construction that matches top-1% winners using only pre-slate inputs, validated by offline backtests**, and engines that learn from their own results.

Read in this order: `docs/HANDOFF.md` (where we left off) → `docs/PROJECT_STATE.md` → `docs/FINDINGS.md` → `docs/RUNBOOK.md` → `docs/OPERATIONS.md` (processes, restarts, permissions).

## Environment
- Windows 10, project at `C:\nba_dfs_optimizer_and_simulator-main` (must stay OUTSIDE OneDrive).
- Ryzen 5 3600, 16 GB RAM, RX 5700 XT (DirectML only; CuPy/CUDA will NOT work).
- Python 3.13 global = CPU pipeline. `.venv-gpu` (Python 3.12) = GPU pipeline. NEVER install `torch-directml` or `numpy>=2.1` into 3.13.
- Phone/web UI: `start_web_gpu.bat` → `web_app.py` on port 8766. Desktop GUI: `new_1.py`. Master reference: `START-HERE-READ-ME.txt` (README is partly stale).
- Shell: PowerShell 5.1 (no `&&`). Git repo has a single "initial history" commit and many uncommitted/untracked files — don't commit unless asked.
- If working from a Linux sandbox/VM: numpy/pandas exist, scipy does not; the folder is reachable through the device bridge.

## Hard rules (owner preferences)
- **Never run** `update_pending\INSTALL.bat`, `scrape_fanduel.py`, `clean_slate.py`.
- Don't modify existing `.py` files without asking; write new scripts as new files.
- Back up before editing: copy to `backups/<name>_before_<change>_<YYYYMMDD_HHMMSS>.py`. Don't delete files (`rm` is off by default); use backups/copies.
- Small, surgical patches; verify with `python -m py_compile` and, for `web_app.py` JS, `node --check` on the extracted script.
- Don't change settings or code mid-slate without the owner's say-so; slates lock at fixed times and builds/swaps take ~10 min.
- Don't kill/restart other python processes (props, shadow, sweeps) when restarting the web app — check command lines first. See `docs/OPERATIONS.md`.
- Daily order: **import results BEFORE pulling projections.**
- Be honest about overfitting. In-sample recipes look great (5–40x lift) and mostly don't survive leave-one-slate-out. Always report held-out numbers.
- Plain answers; "boost" means "lift".

## Key files
- `new_1.py` — core engine (Player/PlayerPool, optimizer, sim). Everything depends on it.
- `web_app.py` — phone UI + API (Build, Swap, Backtest, Top Lineups tabs).
- `avg_targets.py` — typed average-count targets and the tilt that enforces them.
- `late_swap.py` — MILP late-swap planner; steers toward typed average targets (`_AvgTargets`).
- `swap_eta.py` — swap-time estimator (history `logs/swap_history.json`).
- `top_lineups.py` — read-only "Top Lineups" analysis (field avg vs top-1% vs suggested input).
- `backtest_v2.py` — Backtest tab replays (`settings_for` turns OFF min-proj/chalk/stars/max-teams rules on replays).
- `field_engine.py`, `field_learner.py`, `own_correct.py`, `learning_report.py`, `import_results_all.py` — field modeling / learning / results import (newer, untracked).
- `field_data/pools/<sid>.npz` + `field_data/real/<sid>.npy` — 24-slate corpus for backtests.
- `experiments/` — research scripts (`lift_search.py`, `lift_robust.py`, `pool_targets*.py`, `settings_sweep.py`, `compare_swaps.py`, `score_ledger.py`, `oracle_lab.py`, `overnight_suite.py`, ...).
- `slate_archive/<slate>/<build>/` — lineups.csv, pool.csv, settings.json per build; `results.csv` per slate.
- `profiles/*.json` — saved settings profiles. `backups/` — every pre-edit copy.

## Known caveats
- `experiments/score_ledger.py` pays every tied lineup the best tied place's full prize (no tie split) → winnings overstated. Use real split payouts (`settings_sweep.py` does).
- Slates 136036 and 136166 have no prize table in results.csv (no ROI).

## Current state in one paragraph
(12/7)
- **Baseline and the nightly backtest:**
  - Base setup = G (floor 59,900, min 2 $6K-8K, max 1 under-5%, typed averages, exposure 0.65).
  - The round 7 backtest runs 108 setups from `experiments/challengers.json` on 26 frozen history slates plus every forward slate (imported after 12/1; 7 so far), seeds 101-505 (history also pools check seeds 606-808).
  - Results feed the Top Lineups table: Chance > G, best-30 lift, vs G, Slates W-L, Seeds > G, Top-1%, Forward, Promo (Adjusted is computed, column hidden).
- **Results so far:**
  - Nothing is promoted. GB24 (gap band 4-24 pts below the best lineup; app-buildable): adjusted +0.043 / 95%, forward same as G. GB24+C4R50 and GB24+E80 are forward "better than G" (promo 5/7); a same-night rebuild (12/7 10 PM) tests whether their gap is build noise. Ranking reliability r = 0.35.
  - Late swaps in $ (9 swapped slates): net +$165.57 vs as entered, but +$5.82 without one 2nd place; lost money on 4 of 9.
  - 12/7 read-only tests: top-1% skill is real (average finish carries over); player upside does NOT repeat; slate size does not change which shapes win beyond chance; the promotion rule has a ~50% false-promotion risk by slate 30 (owner keeps it; picks from the table).
- **Promotion:** needs 15+ forward slates under a 7-condition rule fixed in advance (`backtest_summary._promo`).
- **Owner plays 150 different lineups** (max overlap 7) - no single-lineup strategies.
- **Launching:** start long jobs and the web app detached via WMI (`docs/OPERATIONS.md`).
- **Next:** see `docs/HANDOFF.md`, which is current as of 12/7 2:55 PM.

## Next steps
See `docs/HANDOFF.md` and "Open items" in `docs/PROJECT_STATE.md`.
