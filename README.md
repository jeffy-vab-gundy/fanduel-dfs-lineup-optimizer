# FanDuel DFS Lineup Optimizer

A Python toolkit for building and simulating NBA FanDuel DFS lineups. It includes projection and ownership modeling, contest field simulation, backtesting, late-swap planning, and desktop and web interfaces.

## Main entry points

- `new_1.py` — desktop optimizer and simulator
- `web_app.py` — browser based interface
- `start_web.bat` and `start_web_gpu.bat` — Windows launch helpers
- `late_swap.py` — late-swap planning
- `backtest_v2.py` and `replay_backtest.py` — backtesting
- `test_*.py` — focused test modules

See [CLAUDE.md](CLAUDE.md) and the `START-HERE-READ-ME*.txt` files for project-specific setup notes and operating guidance. Some older notes describe folders or scripts that may not be present in this upload, so check the current file tree before following a path.

## Repository notes

The project is currently kept mostly at the repository root because scripts may use root-relative paths. This README provides an index without moving files or changing those paths.

Local application settings and generated caches (including `web_prefs.json` and `news_cache.json`) belong on the machine running the app and should stay out of Git. The repository's `.gitignore` lists them. Configure local settings separately after checkout.
