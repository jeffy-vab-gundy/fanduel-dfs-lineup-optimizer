"""
web_app.py - The 1:1 mobile web version of new_1.py
===================================================
Run: python web_app.py

REVIEW FIXES (search for "REVIEW:"):
  * /api/select route was missing, so the slate / template / prize-table dropdowns
    returned 404 (only upload and sync buttons worked).
  * Player names with apostrophes (De'Aaron Fox, Jae'Sean Tate...) broke the inline
    onclick/onchange handlers in the Exposure and Pool tabs.
  * start_archive_backtest: a later local `import pandas as pd` made `pd` unbound
    earlier in the function; the swallowed error forced n_entries = 150 always.
  * Blank Seed field was sent as 0, so every web build used the fixed seed 0.
  * Blank numeric fields no longer overwrite settings with 0.
  * Settings are snapshotted per run (editing settings mid-build no longer changes it).
  * export: template path is validated (was an arbitrary file read), extra lineups
    beyond the template rows are reported instead of written with blank entry ids,
    and FanDuel ids fall back to punctuation/suffix-insensitive name matching.
  * /api/backtest (results upload) crashed on an undefined variable.
  * swap_plan could leave `running` stuck True on a bad risk value.
  * Rank ties no longer dropped from backtest field (was drop_duplicates on Rank).
  * auto_tune is imported lazily (optuna is optional); atomic prefs write; constant-time
    key check; HttpOnly cookie; file listing cached; hidden tabs stop polling.
"""
import argparse
import copy
import csv
import importlib
import io
import json
import math
import os
import re
import secrets
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.parse
import zlib
from collections import deque, Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
UPLOADS = os.path.join(HERE, "uploads")
# REVIEW: START-HERE-READ-ME says web_prefs.json lives in config/, but older code wrote it
# next to this file. Use whichever exists (so the access key never silently changes).
_PREFS_CANDIDATES = [os.path.join(HERE, "config", "web_prefs.json"), os.path.join(HERE, "web_prefs.json")]
PREFS = next((c for c in _PREFS_CANDIDATES if os.path.exists(c)), _PREFS_CANDIDATES[1])

# REVIEW: server-side sanity limits so a typo on a phone cannot request 5,000,000 sims.
SETTING_LIMITS = {
    "lineups": (1, 500), "sims": (500, 100000), "field_size": (100, 100000),
    "max_overlap": (1, 9), "max_per_team": (1, 9), "max_exposure": (0.01, 1.0),
    "candidate_mult": (1.0, 40.0), "ownership_groups": (1, 8), "optimal_sims": (0, 5000),
    "hybrid_cash_share": (0.0, 1.0), "hybrid_lottery_pct": (0.001, 0.5),
    "field_sharp_share": (0.0, 1.0), "sigma_e_scale": (0.5, 2.0), "sim_upside_trim": (0.0, 0.9), "sim_upside_knee": (1.0, 5.0), "sim_upside_knee_hi": (0.0, 5.0), "portfolio_ev_weight": (0.0, 5.0), "ownership_error": (0.0, 2.0), "min_projection": (0.0, 60.0),
    "entry_fee": (0.0, 100000.0), "contest_entries": (0, 10000000),
    "salary_cap": (20000, 100000), "salary_floor": (0, 100000),
    "min_stars": (0, 9), "min_chalk_high": (0, 9), "min_chalk_low": (0, 9), "max_teams": (0, 9),
    "min_mid_players": (0, 9), "max_lowown_players": (0, 9), "max_punt_players": (0, 9), "min_topvalue_players": (0, 9), "min_popgame_players": (0, 9), "min_popteam_players": (0, 9), "gap_below_best_min": (0.0, 100.0), "gap_below_best_max": (0.0, 100.0), "disagree_drop_low": (0.0, 0.9), "core_players": (0, 20), "core_rest_exposure": (0.0, 1.0), "max_highimp_players": (0, 9), "min_blowout_players": (0, 9), "min_own30_players": (0, 9),
    "min_player_projection": (0.0, 60.0), "star_salary": (3000, 20000), "chalk_split": (3000, 20000), "chalk_own": (0.01, 1.0),
    "min_own10_low": (0, 9), "min_own20_low": (0, 9), "min_own30_low": (0, 9),
    "min_own10_high": (0, 9), "min_own20_high": (0, 9), "min_own30_high": (0, 9), "own_split": (3000, 20000),
    "own_bump": (0.0, 1.5), "own_bump_count": (0, 500), "own_bump_proj_tol": (0.0, 50.0), "own_bump_overlap_plus": (0, 3),
    "avg_target_games": (0, 15), "avg_target_tol": (0.0, 2.0), "avg_target_proj_tol": (0.0, 50.0),
    "avg_target_stars": (0.0, 9.0), "avg_target_own10_low": (0.0, 9.0), "avg_target_own10_high": (0.0, 9.0), "avg_target_own20_low": (0.0, 9.0), "avg_target_own20_high": (0.0, 9.0), "avg_target_own30_low": (0.0, 9.0), "avg_target_own30_high": (0.0, 9.0), "avg_target_mid": (0.0, 9.0), "avg_target_lowown": (0.0, 9.0), "avg_target_lowown10": (0.0, 9.0),
    **{k: (0.0, 9.0) for k in ("avg_target_b5_0", "avg_target_b5_5", "avg_target_b5_10", "avg_target_b5_15", "avg_target_b5_20", "avg_target_b5_25", "avg_target_b5_30", "avg_target_b5_35", "avg_target_b5_40", "avg_target_b5_45", "avg_target_b5_50", "avg_target_b5_55", "avg_target_b5_60", "avg_target_b5_65", "avg_target_b10_0", "avg_target_b10_10", "avg_target_b10_20", "avg_target_b10_30", "avg_target_b10_40", "avg_target_b10_50", "avg_target_b10_60")},
    "avg_target_chalk": (0.0, 5.0), "avg_target_cheap": (0.0, 10000.0),
}
# Settings taken off the page (nov 23). They stay in the code with their default values so Backtest runs, the experiment
# scripts and old saved runs keep working, but they are reset to the default on load so nothing stays active out of sight.
# Why: Min Projection already removes low-projection players (max_under_14_proj, min_player_projection), the 30%-owned
# floors cover min_chalk_*, the ownership bump is skipped while Average targets are on, and the per-lineup floors were
# replaced by portfolio averages. To bring one back, delete its name from this set.
HIDDEN_SETTINGS = frozenset((
    "max_under_14_proj", "use_lineup_own_cap", "max_lineup_ownership", "min_player_projection",
    "min_chalk_high", "min_chalk_low", "chalk_split", "chalk_own", "proj_source2_weight",
    "own_bump", "own_bump_count", "own_bump_proj_tol", "own_bump_overlap_plus",
    "min_own10_low", "min_own20_low", "min_own30_low", "min_own10_high", "min_own20_high", "min_own30_high",
    "min_stars",       # nov 27: the per-lineup minimums above were replaced by the avg_target_own* / avg_target_stars averages
))
MAX_UPLOAD = 90 * 1024 * 1024

# Persistent browser profile so DFF login survives across runs.
# First run: folder missing -> headed browser opens for manual login.
# Subsequent runs: folder populated -> headless, reuses saved cookies.
# If cookies expire: delete this folder and re-run.
DFF_PROFILE_DIR = os.path.join(HERE, "dff_profile")

def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)): return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, (np.bool_,)): return bool(o)
    return o

def jdump(o): return json.dumps(clean(o))

def make_png(size):
    y, x = np.mgrid[0:size, 0:size].astype(float)
    c = (size - 1) / 2
    r = np.hypot(x - c, y - c) / (size / 2)
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:] = (17, 17, 20)
    ball = r < 0.78
    img[ball] = (10, 132, 255)  # V2 Blue
    line_w = 0.035
    seams = (np.abs(x - c) < line_w * size) | (np.abs(y - c) < line_w * size)
    seams |= np.abs(np.hypot(x - c * 2.1, y - c) / (size / 2) - 0.95) < line_w * 1.6
    seams |= np.abs(np.hypot(x + c * 0.1, y - c) / (size / 2) - 0.95) < line_w * 1.6
    img[ball & seams] = (30, 20, 12)
    raw = b"".join(b"\x00" + img[i].tobytes() for i in range(size))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))

class WebUI:
    def __init__(self, app):
        self.app = app
        self.lock = threading.Lock()
        self.status = "Idle"
        self.cur = 0
        self.total = 0
        self.logs = deque(maxlen=600)
        self.run_stats = {}
        self.core_log = []     # 12/6: the build's 'Core players ...' lines (Build tab shows the core)

    def log(self, msg):
        msg = str(msg)
        print(msg)
        with self.lock: self.logs.append(msg)
        if msg.startswith(("Core players", "NOTE: only")):
            self.core_log = (list(self.core_log) + [msg])[-20:]

    def update_progress(self, cur, total):
        self.cur, self.total = cur, total

    def set_status(self, s):
        self.status = str(s)
        print(f"[{s}]")

    def stats(self, **kw):
        self.run_stats.update(kw)

    def post(self, kind, payload=None):
        self.app.on_event(kind, payload)

    def tail(self, n=100):
        with self.lock: return list(self.logs)[-n:]

class WebApp:
    def __init__(self, opt, port=8766, key=None):
        self.opt = opt
        self.port = int(port)
        prefs = self._read_prefs()
        self.key = key or prefs.get("key") or secrets.token_urlsafe(12)
        self.prefs = prefs
        self.prefs["key"] = self.key
        self.settings = opt.Settings()
        self.ui = WebUI(self)
        self.lock = threading.Lock()
        self._prefs_lock = threading.Lock()  # serialises save_prefs across threads
        self.stop_event = threading.Event()
        self.running = False
        self.tuning = False
        self.tune_paused = False
        self.pause_requested = False
        self.run_id = 0
        self.worker_thread = None
        self.run_slots = []
        self.run_format = ""
        self.game_summary = []
        self.results = None
        self.preview = None
        self.news_snap = None
        self.news_pool = None
        self.last_error = ""
        self.results_report = ""
        
        # Backtest state
        self.backtest_report = ""
        
        # Swap state
        self.swap = dict(text="", name="", entries=None, result=None, report="", status="idle", labels=[])
        
        # Backtest state
        self.bt_state = {"running": False, "status": "idle", "report": None, "log": []}
        
        os.makedirs(UPLOADS, exist_ok=True)
        self._apply_saved_settings()

        # Restore the most recent build so lineups survive a restart.
        try:
            folder = self.opt.SlateArchive.get_current_folder()
            if folder:
                restored = self.opt.SlateArchive.restore_results(folder, self.ui.log)
                if restored:
                    self.results = restored
                    try:
                        self._built_at = os.path.getmtime(os.path.join(folder, "lineups.csv"))
                    except Exception:
                        self._built_at = None
                    slate_copy = os.path.join(folder, "slate.csv")
                    template_copy = os.path.join(folder, "template.csv")
                    if os.path.exists(slate_copy):
                        self.settings.slate_path = slate_copy
                    if os.path.exists(template_copy):
                        self.settings.template_path = template_copy
        except Exception as e:
            self.ui.log(f"Could not restore last run: {e}")

        from news_monitor import MonitorController
        self.monitor = MonitorController(self.settings, self.slate_names, self.lineup_counts,
                                         self.post_event, self.ui.log)
                                         
    def _fd_user(self):
        """REVIEW: FanDuel entry name used to find your own rows in a results file."""
        return str(self.prefs.get("fd_username") or "icemamba")

    def refresh_dff_projections(self):
        """DFF refresh with a safety net (see dff_guard.py). DFF serves a 25-player FREE-tier file to logged-out
        users and still shows the Download button, so a short pull is retried, and if it is still short the newest
        FULL pull from the same game date is used instead, with a loud warning. Never loads a short file."""
        self._dff_short = False
        self._dff_bad = None
        ok, msg = self._refresh_dff_once()
        tries = 1
        while (not ok) and self._dff_short and tries < 3:
            self.ui.log(f"DFF returned a short file ({msg}) - retrying ({tries}/2)...")
            time.sleep(15)
            tries += 1
            ok, msg = self._refresh_dff_once()
        if ok or not self._dff_short:
            return ok, msg
        try:
            import dff_guard
            import datetime as _dtm
            bad_path, bad = self._dff_bad
            n = int(bad.get("rows") or 0)
            what = (f"DFF only sent {n} players (free tier)" if n else
                    "DFF sent no players (logged out, or no slate is up on DFF right now)")
            head = "DFF LOGIN EXPIRED" if n else "DFF PULL FAILED"
            gdate = (dff_guard._file_game_date(bad_path) if bad_path else None) or _dtm.date.today().isoformat()
            prev, pa = dff_guard.best_earlier_pull(UPLOADS, gdate, self.settings.template_path)
            relogin = "Fix: double-click dff_login.bat, log in, then press Refresh DFF again."
            if prev:
                self.settings.slate_path = prev
                self.save_prefs()
                ok2, _m2 = self.load_preview()
                if ok2:
                    return True, (f"WARNING - {head}. {what}. Using your earlier full pull from "
                                  f"{dff_guard.pull_time_label(prev)} ({pa['message']}); anything that changed since "
                                  f"then (injuries, lineups) is NOT in it. {relogin}")
            return False, (f"WARNING - {head}. {what}, and there is no earlier full pull for {gdate}. "
                           f"Nothing was loaded. {relogin}")
        except Exception as e:
            return False, f"WARNING - DFF pull was short ({msg}) and the fallback failed: {e}"

    def _refresh_dff_once(self):
        """Uses Playwright to click Download CSV on DFF, add the Name column, and save."""
        try:
            from playwright.sync_api import sync_playwright
            import pandas as pd
            import datetime

            os.makedirs(UPLOADS, exist_ok=True)
            timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M')
            raw_path = os.path.join(UPLOADS, f"DFF_raw_{timestamp}.csv")
            final_path = os.path.join(UPLOADS, f"DFF_Projections_{timestamp}.csv")

            with sync_playwright() as p:
                first_run = (
                    not os.path.isdir(DFF_PROFILE_DIR)
                    or not os.listdir(DFF_PROFILE_DIR)
                )
                context = p.chromium.launch_persistent_context(
                    user_data_dir=DFF_PROFILE_DIR,
                    headless=not first_run,
                )
                page = context.pages[0] if context.pages else context.new_page()

                try:
                    page.goto(
                        "https://www.dailyfantasyfuel.com/nba/projections/fanduel/",
                        timeout=30000,
                    )
                    page.wait_for_load_state("networkidle", timeout=30000)

                    # SANITY CHECK: Ensure we landed on the FanDuel page,
                    # not the DraftKings default.
                    page_text = page.content()
                    if "DRAFTKINGS NBA PROJECTIONS" in page_text:
                        context.close()
                        return False, (
                            "Scraper landed on DraftKings instead of FanDuel. "
                            "DFF may have changed their URL structure. "
                            "Check the URL manually."
                        )
                    if "FANDUEL NBA PROJECTIONS" not in page_text:
                        print("  WARNING: Could not confirm FANDUEL header. Proceeding anyway...")

                    # Detect login wall: the Download CSV button is the
                    # signal that we're on the projections page.
                    if page.locator("text=Download CSV").count() == 0:
                        if not first_run:
                            context.close()
                            self._dff_short = True
                            self._dff_bad = (None, {"rows": 0})
                            return False, (
                                "No Download button on DFF (logged out, or no slate is up right now). "
                                "If a slate is live, double-click dff_login.bat to log in again."
                            )

                        # First run: open headed, wait for manual login
                        print("  DFF login required. Browser is open.")
                        print("  Log in, then the script will auto-continue.")
                        deadline = time.time() + 180
                        logged_in = False
                        while time.time() < deadline:
                            page.wait_for_timeout(5000)
                            if (
                                "projections" in page.url.lower()
                                and page.locator("text=Download CSV").count() > 0
                            ):
                                logged_in = True
                                break
                            # After login, re-navigate to projections
                            if "projections" not in page.url.lower():
                                try:
                                    page.goto(
                                        "https://www.dailyfantasyfuel.com/nba/projections/fanduel/",
                                        timeout=15000,
                                    )
                                    page.wait_for_load_state("networkidle", timeout=15000)
                                except Exception:
                                    pass
                        if not logged_in:
                            context.close()
                            return False, (
                                "DFF login timed out after 3 minutes. "
                                "Re-run and log in faster."
                            )
                        print("  Logged in.")

                    with page.expect_download(timeout=20000) as download_info:
                        page.click("text=Download CSV")

                    download = download_info.value
                    download.save_as(raw_path)
                finally:
                    context.close()

            if not os.path.exists(raw_path):
                return False, "Download failed: file not found."

            # DFF GUARD: judge the file we actually received before it can become the slate.
            _a = None
            try:
                import dff_guard
                _a = dff_guard.assess(raw_path, self.settings.template_path)
            except Exception as _e:
                print(f"  (DFF guard skipped: {_e})")
            if _a is not None and _a["level"] == "fail":
                _rej = os.path.join(UPLOADS, f"REJECTED_short_pull_{timestamp}_{int(time.time()) % 100000}.csv")
                try:
                    os.replace(raw_path, _rej)      # a rename, not a delete: keeps it out of the slate list
                except Exception:
                    _rej = raw_path
                self._dff_short = True
                self._dff_bad = (_rej, _a)
                return False, "DFF pull rejected: " + _a["message"]

            # Read the downloaded CSV
            df = pd.read_csv(raw_path)
            
            # Drop any completely empty rows
            df = df.dropna(how='all')
            
            # 1. Create the "Name" column exactly like the Excel formula
            if "first_name" in df.columns and "last_name" in df.columns:
                df.insert(1, "Name", df["first_name"].astype(str) + " " + df["last_name"].astype(str))
            elif "Name" not in df.columns:
                # Fallback just in case they change the format
                cols_lower = {str(c).strip().lower(): c for c in df.columns}
                name_col = cols_lower.get("name") or cols_lower.get("player")
                if name_col and name_col != "Name":
                    df.rename(columns={name_col: "Name"}, inplace=True)
                else:
                    return False, f"Could not find name columns. Columns found: {list(df.columns)}"

            # 2. Map DFF column names to the ones new_1.py expects
            rename_map = {
                "ppg_projection": "projection",
                "ownership_projection": "ownership",
                "over_under": "total",
                "injury_status": "injury"
            }
            # FIX: pandas 3.x deprecates inplace=True on rename()
            df = df.rename(columns=rename_map)

            # Save the cleaned CSV
            df.to_csv(final_path, index=False)

            # Set as the active slate
            self.settings.slate_path = final_path
            self.save_prefs()
            ok, msg = self.load_preview()
            if not ok:   # REVIEW: was ignored, so "Loaded N players" showed even for an unusable file
                return False, f"DFF file saved but could not be used: {msg}"

            _note = ""
            if _a is not None and _a.get("message"):
                _note = (" WARNING: " if _a["level"] == "warn" else " (") + _a["message"] + ("" if _a["level"] == "warn" else ")")
            return True, f"Loaded {len(df)} players from DFF and set as slate.{_note}"
        except Exception as e:
            return False, f"Refresh failed: {e}"
  
    def sync_downloads_template(self):
        """Scans ONLY the dedicated fanduel_sync folder for the latest PLAYER LIST."""
        import glob
        import shutil
        
        sync_dir = os.path.join(HERE, "fanduel_sync")
        os.makedirs(sync_dir, exist_ok=True)
        
        files = [f for f in glob.glob(os.path.join(sync_dir, "*.csv")) 
                 if "players-list" in os.path.basename(f).lower() and "entries" not in os.path.basename(f).lower()]
        
        if not files:
            return False, "No *-players-list.csv found in the 'fanduel_sync' folder."
            
        latest_file = max(files, key=os.path.getmtime)
        filename = os.path.basename(latest_file)
        
        os.makedirs(UPLOADS, exist_ok=True)
        dest_path = os.path.join(UPLOADS, filename)
        shutil.copyfile(latest_file, dest_path)
        self._files_cache = None
        
        self.settings.template_path = dest_path
        self.save_prefs()
        return True, f"Synced Player List: {filename}"
     
    def sync_entries_template(self):
        """Scans ONLY the dedicated fanduel_sync folder for the latest ENTRIES template."""
        import glob
        import shutil
        
        sync_dir = os.path.join(HERE, "fanduel_sync")
        os.makedirs(sync_dir, exist_ok=True)
        
        files = [f for f in glob.glob(os.path.join(sync_dir, "*.csv")) 
                 if "entries" in os.path.basename(f).lower() or "upload" in os.path.basename(f).lower()]
        
        if not files:
            return False, "No *-entries-upload-template.csv found in the 'fanduel_sync' folder."
            
        latest_file = max(files, key=os.path.getmtime)
        filename = os.path.basename(latest_file)
        
        os.makedirs(UPLOADS, exist_ok=True)
        dest_path = os.path.join(UPLOADS, filename)
        shutil.copyfile(latest_file, dest_path)
        self._files_cache = None
        
        self.ui.log(f"Synced entries template: {filename}")
        return True, f"Synced Entries Template: {filename}"

    def sync_swap_entries(self):
        """Scans ONLY the dedicated fanduel_sync folder for ENTRIES to swap."""
        import glob
        sync_dir = os.path.join(HERE, "fanduel_sync")
        os.makedirs(sync_dir, exist_ok=True)
        
        files = [f for f in glob.glob(os.path.join(sync_dir, "*.csv")) if "entries" in os.path.basename(f).lower()]
        if not files:
            return False, "No *-entries-upload-template.csv found in the 'fanduel_sync' folder."
            
        latest_file = max(files, key=os.path.getmtime)
        filename = os.path.basename(latest_file)
        
        with open(latest_file, "rb") as f:
            data = f.read()
            
        msg = self.swap_upload(filename, data)
        return True, f"Synced: {filename} ({msg})"
        
    def load_latest_archive(self):
        import glob
        archive_folder = os.path.join(HERE, "slate_archive")
        # Use ** and recursive=True to dig through all the nested ID/date folders
        files = glob.glob(os.path.join(archive_folder, "**", "slate.csv"), recursive=True)
        
        if not files:
            return False, "No archived slates found."
        
        latest_file = max(files, key=os.path.getmtime)
        self.settings.slate_path = latest_file
        self.save_prefs()
        
        ok, msg = self.load_preview()
        if ok:
            return True, f"Loaded latest archive: {msg}"
        else:
            return False, msg
            
    def _read_prefs(self):
        try:
            with open(PREFS, "r", encoding="utf-8") as f: return json.load(f)
        except Exception: return {}

    def save_prefs(self):
        with self._prefs_lock:
            saved = {}
            for k, v in self.settings.__dict__.items():
                if not k.startswith('_'): saved[k] = v
            self.prefs["settings"] = saved
            try:
                tmp = PREFS + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f: json.dump(clean(self.prefs), f)
                os.replace(tmp, PREFS)   # atomic, a crash can no longer truncate the key file
            except Exception as e:
                if "WinError 32" not in str(e):   # Windows may lock the file for a millisecond
                    self.ui.log(f"Could not save prefs: {e}")

    def _apply_saved_settings(self):
        saved = self.prefs.get("settings", {})
        for k, v in saved.items():
            if hasattr(self.settings, k):
                try: setattr(self.settings, k, v)
                except Exception: pass
        if self.settings.roster_format not in self.opt.ROSTER_FORMATS:
            self.settings.roster_format = self.opt.DEFAULT_FORMAT
        try:     # hidden settings always sit at their default, so nothing stays active where the page can't show it
            _dflt = self.opt.Settings()
            _reset = []
            for _k in sorted(HIDDEN_SETTINGS):
                if hasattr(self.settings, _k) and hasattr(_dflt, _k) and getattr(self.settings, _k) != getattr(_dflt, _k):
                    _reset.append(f"{_k} {getattr(self.settings, _k)!r} -> {getattr(_dflt, _k)!r}")
                    setattr(self.settings, _k, getattr(_dflt, _k))
            if _reset:
                self.ui.log("Hidden settings reset to their defaults: " + "; ".join(_reset))
        except Exception:
            pass
            
        # GHOST FILE FIX: If the saved template or slate was deleted, clear it
        # so the UI doesn't silently default to the first file while the backend
        # holds onto a deleted path.
        if self.settings.template_path and not os.path.exists(self.settings.template_path):
            self.ui.log(f"Cleared deleted template path: {self.settings.template_path}")
            self.settings.template_path = ""
        if self.settings.slate_path and not os.path.exists(self.settings.slate_path):
            self.ui.log(f"Cleared deleted slate path: {self.settings.slate_path}")
            self.settings.slate_path = ""

    def on_event(self, kind, payload):
        if kind == "news":
            snap, rep_, pool = payload
            self.news_snap, self.news_pool = snap, pool
            self.monitor.set_baseline(snap, self.settings.news_overrides)
        elif kind == "game_summary":
            self.game_summary = payload or []
        elif kind == "stopped":
            # FIX #1c: Pipeline.run() posts this before returning None.
            # Sets the phone status so it doesn't stay stuck on "Simulating".
            self.ui.set_status("Stopped")

    def post_event(self, kind, payload=None):
        if kind == "rebuild":
            ok, msg = self.start_run()
            self.ui.log("Rebuild requested: " + msg)

    def send_push(self, title, body):
        """Sends a push notification via ntfy.sh using the saved topic."""
        topic = self.prefs.get("topic", "")
        if not topic: return
        try:
            import urllib.request
            req = urllib.request.Request(
                f"https://ntfy.sh/{topic}",
                data=body.encode('utf-8'),
                headers={
                    "Title": title.encode('ascii', 'ignore').decode(),
                    "Tags": "basketball",
                    "Priority": "default"
                },
                method="POST"
            )
            urllib.request.urlopen(req, timeout=5)
        except Exception as e:
            self.ui.log(f"Push notification failed: {e}")

    def _pools(self):
        res = self.results
        return [self.preview, self.news_pool, getattr(res, "pool", None) if res else None]

    def slate_names(self):
        from nba_news import name_key
        out = {}
        for pool in self._pools():
            if pool is None: continue
            try:
                for p in pool.all_players(): out[name_key(p.name)] = p.name
                for n in list(getattr(pool, "news_removed", {}) or {}): out[name_key(n)] = n
            except Exception: pass
        return out

    def lineup_counts(self):
        from nba_news import name_key
        res = self.results
        if not res or not res.lineups: return {}, 0
        try:
            pl = res.pool.all_players()
            counts = {}
            for lu in res.lineups:
                for i in lu:
                    k = name_key(pl[i].name)
                    counts[k] = counts.get(k, 0) + 1
            return counts, len(res.lineups)
        except Exception: return {}, 0

    def list_files(self, fresh=False):
        # REVIEW: state polling hit a recursive glob over slate_archive every 1.5-6 s.
        now = time.time()
        c = getattr(self, "_files_cache", None)
        if c and not fresh and now - c[0] < 5.0:
            return c[1]
        out = self._scan_files()
        self._files_cache = (now, out)
        return out

    def _scan_files(self):
        import glob
        seen_paths = set()
        files_dict = {}
        sync_folder = os.path.join(HERE, "fanduel_sync")
        os.makedirs(sync_folder, exist_ok=True)
        
        for folder in (UPLOADS, HERE, sync_folder):
            try:
                for n in os.listdir(folder):
                    p = os.path.join(folder, n)
                    if n.lower().endswith((".csv", ".txt")) and os.path.isfile(p) and p not in seen_paths:
                        seen_paths.add(p)
                        where = "sync folder" if folder == sync_folder else ("uploads" if folder == UPLOADS else "app folder")
                        
                        if n not in files_dict or os.path.getmtime(p) > files_dict[n]["mtime"]:
                            files_dict[n] = dict(name=n, where=where, path=p, size=os.path.getsize(p), mtime=os.path.getmtime(p))
            except Exception: pass

        # Search every single subfolder in slate_archive
        archive_folder = os.path.join(HERE, "slate_archive")
        for p in glob.glob(os.path.join(archive_folder, "**", "slate.csv"), recursive=True):
            if p in seen_paths: continue
            
            # NEW: Ignore fake test slates generated by selftest.py
            p_norm = p.replace("\\", "/")
            if "/1/" in p_norm or "/unknown_" in p_norm:
                continue
                
            seen_paths.add(p)
            
            # Create a readable date from the file's modification time
            import datetime
            mtime = os.path.getmtime(p)
            date_str = datetime.datetime.fromtimestamp(mtime).strftime("%Y-%m-%d_%H%M")
            
            # NEW: Extract the real slate ID (e.g. 136378) from the folder path
            slate_id = os.path.basename(os.path.dirname(os.path.dirname(p)))
            friendly_name = f"Archive_{slate_id}_{date_str}_slate.csv"
            
            files_dict[friendly_name] = dict(name=friendly_name, where="archive", path=p, size=os.path.getsize(p), mtime=mtime)

        out = list(files_dict.values())
        out.sort(key=lambda d: -d["mtime"])
        return out

    def select_file(self, kind, path):
        allowed = {d["path"] for d in self.list_files(fresh=True)}
        if path not in allowed: return False, "file not found"
        if kind == "slate":
            self.settings.slate_path = path
            ok, msg = self.load_preview()
            self.save_prefs()
            return ok, msg
        if kind == "template":
            self.settings.template_path = path
            self.save_prefs()
            return True, f"template: {os.path.basename(path)}"
        if kind == "payout":
            self.settings.payout_file = path
            self.save_prefs()
            try:
                from payouts import PayoutTable
                t = PayoutTable.from_file(path, self.settings.contest_entries or 1, self.settings.entry_fee or 1)
                return True, f"prize table: {len(t.rows)} bands, {t.paid:,} paid places"
            except Exception as e:
                self.settings.payout_file = ""
                return False, f"could not read the prize table: {e}"
        return False, "unknown kind"

    def load_preview(self):
        s = self.settings
        try:
            pool = self.opt.DataLoader().load_slate(s.slate_path, s, self.ui.log)
            
            if len(pool) == 0:
                return False, "0 players loaded. DFF deletes projections after games end. To backtest, use a slate CSV from your 'slate_archive' folder on your PC."
                
            self.opt.OwnershipEngine().apply(pool, len(s.slots()), log=self.ui.log)
            
            # NEW: Apply the current news snapshot to the preview pool so Play% is accurate
            if self.news_snap is not None:
                import nba_news as nn
                try:
                    nn.apply_news(pool, self.news_snap, s.news_overrides, log=lambda *a: None)
                except Exception as e:
                    self.ui.log(f"Preview news apply failed: {e}")
                    
            self.preview = pool
            return True, f"slate loaded: {len(pool)} players"
        except Exception as e:
            self.preview = None
            return False, f"could not read slate: {e}"
            
    def save_upload(self, kind, filename, data):
        name = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(filename or "upload.csv"))[:80]
        if not name.lower().endswith((".csv", ".txt")) or (kind != "payout" and name.lower().endswith(".txt")):
            name += ".csv"
        path = os.path.join(UPLOADS, name)
        with open(path, "wb") as f: f.write(data)
        ok, msg = self.select_file(kind, path)
        return ok, msg

    def apply_settings(self, d):
        s = self.settings
        errs = []
        if "fd_username" in d:
            self.prefs["fd_username"] = re.sub(r"[^A-Za-z0-9_.\- ]", "", str(d.get("fd_username") or ""))[:40]
        for k, v in d.items():
            if k == "fd_username" or not hasattr(s, k):
                continue
            try:
                cur = getattr(s, k)
                typ = type(cur)
                if typ == dict:
                    continue  # skip dicts
                # REVIEW: a blank box means "unset" for the seed and "leave as is" for everything
                # else. It used to become 0, i.e. a fixed seed of 0 on every web build.
                if v is None or (isinstance(v, str) and v.strip() == ""):
                    if k == "seed" or cur is None:
                        setattr(s, k, None)
                    elif typ == str:
                        setattr(s, k, "")      # clearing a text box really clears it
                    continue
                if k == "seed" or cur is None:
                    v = int(float(v))
                elif typ == bool: v = str(v).lower() in ("1", "true", "on", "yes")
                elif typ == int: v = int(float(v))
                elif typ == float: v = float(v)
                elif typ == str: v = str(v)
                if k in SETTING_LIMITS and not isinstance(v, bool):
                    lo, hi = SETTING_LIMITS[k]
                    v = min(max(v, lo), hi)
                setattr(s, k, v)
            except Exception: errs.append(f"{k}: invalid value")
        self.save_prefs()
        return errs

    def start_run(self):
        s = self.settings
        with self.lock:
            if self.running: return False, "a run is already in progress"
            if self.tuning: return False, "Auto-Tune is currently running. Please wait." # NEW           
            if self.worker_thread and self.worker_thread.is_alive():
                return False, "previous run is still finishing, please wait a moment"
            if not s.slate_path or not os.path.exists(s.slate_path): return False, "choose a slate file first"
            
            try:
                test_pool = self.opt.DataLoader().load_slate(s.slate_path, s, lambda *a: None)
                if len(test_pool) == 0:
                    return False, "0 players loaded. DFF deletes projections after games end. To backtest, select a slate from your 'slate_archive' folder."
            except Exception as e:
                return False, f"Failed to read slate: {e}"

            self.running = True
            self.last_error = ""
            self.stop_event.clear()
            self.run_id += 1
            current_id = self.run_id
            self.run_slots = [n for n, _ in s.slots()]
            self.run_format = s.roster_format
            
        self.ui.cur = self.ui.total = 0
        self.save_prefs()
        _fd_note = ""
        try:   # FD Research second source - reads the file you dropped in the inbox, logs one line,
               # never changes the build (see fd_intake.py)
            import fd_intake
            _r = fd_intake.on_build(self.settings.slate_path, self.ui.log)
            if _r and _r.get("note"):
                _fd_note = " | " + _r["note"]
        except Exception:
            pass
        s = copy.deepcopy(self.settings)   # REVIEW: snapshot, so Save Settings mid-build cannot change this run

        def work():
            try:
                _t0 = time.time()
                self.ui.core_log = []
                res = self.opt.Pipeline(s, self.ui, self.stop_event).run()
                
                # FIX #1b: Pipeline.run() returns None on user stop (it catches
                # StopRequested internally). Guard against None so we don't
                # crash archive_run() and so the status flips to "Stopped".
                if res is None:
                    self.ui.set_status("Stopped")
                    return
                
                try:     # add what the average-target settings ended up as to the Simulation Report
                    import avg_targets as _at
                    _txt = _at.summary_text(s, res.pool, res.lineups)
                    if _txt:
                        res.report = (res.report or "").rstrip() + "\n\n" + _txt + "\n"
                except Exception:
                    pass
                if self.run_id == current_id:
                    self.results = res
                    self._built_at = time.time()      # 12/1: a new build replaces any post-swap portfolio
                    folder = None
                    try:
                        folder = self.opt.SlateArchive().archive_run(s, res, self.ui.log)
                        self.opt.SlateArchive.save_current(folder, self.ui.log)
                    except Exception as e:
                        self.ui.log(f"Slate archive failed: {e}")
                    self._save_core(s, folder, len(res.lineups))   # 12/6: Build tab shows the core players
                    try:     # 12/8: Players page player curve - each player's sim spread saved with the build
                        import player_curve as _pcv
                        self._curves = _pcv.save_build(res.pool, folder)
                    except Exception as e:
                        self._curves = None
                        self.ui.log(f"Player curves not saved: {type(e).__name__}: {e}")
                    self.ui.set_status(f"Done - {len(res.lineups)} lineups")
                    try:
                        import web_extras; web_extras.record_build(s, time.time() - _t0)
                    except Exception: pass
                    self.send_push("Build Complete ✅", f"{len(res.lineups)} lineups are ready to review.")
                    try:   # 12/1: Field tab + Check my build stay current without pressing Simulate field
                        import field_view
                        threading.Thread(target=field_view.auto_after_build, args=(self, self.ui.log), daemon=True).start()
                    except Exception:
                        pass
                
            except Exception as e:
                if isinstance(e, self.opt.StopRequested):
                    self.ui.log("Build stopped by user.")
                    self.ui.set_status("Stopped")
                elif self.run_id == current_id:
                    self.last_error = str(e)
                    self.ui.log(traceback.format_exc())
                    self.ui.set_status("Error - see log")
                    self.send_push("Build Failed ❌", self.last_error[:200])
                
            finally:
                if self.run_id == current_id:
                    self.running = False

        self.worker_thread = threading.Thread(target=work, daemon=True)
        self.worker_thread.start()
        return True, "run started" + _fd_note

    def stop_run(self):
        self.stop_event.set()
        self.run_id += 1
        self.running = False
        return "stopping..."

    def start_tuning(self):
        with self.lock:
            if self.running: return False, "a build is currently running"
            if self.tuning: return False, "tuning is already in progress"
            self.tuning = True
            self.tune_paused = False
            self.pause_requested = False
        
        try:
            import auto_tune   # REVIEW: lazy, optuna is an optional dependency
        except Exception as e:
            self.tuning = False
            return False, f"Auto-Tune unavailable ({e}). Install it with: pip install optuna"
        threading.Thread(target=auto_tune.run_tuning, args=(self.opt, self, 30), daemon=True).start()
        return True, "Auto-Tune started!"

    def _save_core(self, s, folder, n):
        """12/6 (owner: show the core on the Build tab). Reads this build's 'Core players (...)' log line (new_1._core_rest_reselect)
        into self.core_info and <build folder>/core.json. Core off -> None. Never raises."""
        try:
            k = int(getattr(s, "core_players", 0) or 0)
            info = None
            if k > 0:
                lines = list(getattr(self.ui, "core_log", []) or [])
                main = next((m for m in lines if m.startswith("Core players (")), None)
                names = []
                if main and "):" in main:
                    body = main.split("):", 1)[1].split(" | ")[0]
                    for m in re.finditer(r"\s*(.+?) (\d+)%->(\d+)%(?:,|$)", body):
                        names.append([m.group(1).strip(), int(m.group(2)), int(m.group(3))])
                info = dict(when=time.time(), folder=folder or "", k=k, n=int(n), names=names,
                            rest=float(getattr(s, "core_rest_exposure", 0.0) or 0.0), top=float(getattr(s, "max_exposure", 1.0) or 1.0),
                            notes=[m for m in lines if m is not main][:6])
                raised = [m for m in lines if m.startswith("Core players cap raise") and " with everyone else at " in m]
                mr = re.search(r" with everyone else at (\d+)%", raised[-1]) if raised else None
                if mr and int(mr.group(1)) / 100.0 > info["rest"] + 1e-9:     # 12/6 cap raise: the cap actually used
                    info["rest_set"], info["rest"] = info["rest"], int(mr.group(1)) / 100.0
            self.core_info = info
            self._core_loaded = True
            if folder and info is not None:
                with open(os.path.join(folder, "core.json"), "w", encoding="utf-8") as f:
                    json.dump(info, f, indent=1)
        except Exception as e:
            self.ui.log(f"Core players: could not save the core list ({e})")

    def _core_state(self):
        """The last build's core (12/6). After a restart: read back from the current build's core.json (None if absent)."""
        if not getattr(self, "_core_loaded", False):
            self._core_loaded = True
            self.core_info = None
            try:
                cur = os.path.join(os.path.dirname(os.path.abspath(__file__)), "slate_archive", "current_run.json")
                with open(cur, encoding="utf-8") as f:
                    folder = json.load(f).get("folder") or ""
                p = os.path.join(folder, "core.json")
                if folder and os.path.exists(p):
                    with open(p, encoding="utf-8") as f:
                        self.core_info = json.load(f)
            except Exception:
                self.core_info = None
        return getattr(self, "core_info", None)

    def state_json(self):
        st = self.monitor.state.snapshot(lambda k: self.lineup_counts()[0].get(k, 0),
                                         self.lineup_counts()[1], self.settings.news_overrides)
        res = self.results
        
        # Grab settings definitions from new_1.py dynamically
        schema = []
        # Build the settings in logical priority order for mobile
        priority_keys = [
            # STRATEGY FIRST
            ("portfolio_mode", "Portfolio Mode", "choice", ["uniform", "hybrid"]),
            ("hybrid_cash_share", "Hybrid Cash %", "float", None),
            ("hybrid_lottery_pct", "Hybrid Lottery %", "float", None),
            ("contest_objective", "Contest Objective", "choice", ["ev", "lottery_top05", "lottery_top4", "lottery_top1"]),
            ("lineups", "Lineups", "int", (1, 500)),
            ("max_exposure", "Max Exposure %", "float", (1, 100)), # Note: scaled
            ("core_players", "Core Players: after the build, the N most-used players keep Max Exposure (0 = off; late swap keeps it)", "int", None),
            ("core_rest_exposure", "Core Players: everyone else max exposure % (e.g. 35; the 150 are picked again)", "float", None),
            ("min_projection", "Min Projection", "float", (0, 50)),
            ("max_under_14_proj", "Max <14 Proj Players", "int", (1, 9)),
            ("use_lineup_own_cap", "Use Lineup Own Cap", "bool", None),
            ("max_lineup_ownership", "Max Lineup Own (0-1)", "float", None),
            ("min_lineup_ownership", "Min Lineup Own (e.g. 1.7)", "float", None),
            ("min_lineup_projection", "Min Lineup Proj Score (0 = off)", "float", None),
            ("min_stars", "Min $9K+ Players (0 = off)", "int", None),
            ("min_chalk_high", "Min Chalk Players $8K+ (0 = off)", "int", None),
            ("min_chalk_low", "Min Chalk Players under $8K (0 = off)", "int", None),
            ("min_own10_low", "Min 10%+ Owned Players under $7K (0 = off)", "int", None),
            ("min_own20_low", "Min 20%+ Owned Players under $7K (0 = off)", "int", None),
            ("min_own30_low", "Min 30%+ Owned Players under $7K (0 = off)", "int", None),
            ("min_own10_high", "Min 10%+ Owned Players $7K+ (0 = off)", "int", None),
            ("min_own20_high", "Min 20%+ Owned Players $7K+ (0 = off)", "int", None),
            ("min_own30_high", "Min 30%+ Owned Players $7K+ (0 = off)", "int", None),
            ("own_bump", "Ownership bump over base avg (0 = off, e.g. 0.1)", "float", None),
            ("own_bump_count", "Min lineups at/above the bumped average", "int", None),
            ("own_bump_proj_tol", "Max avg projection give-up (pts)", "float", None),
            ("own_bump_overlap_plus", "Bump may raise Max Overlap by (0 = no)", "int", None),
            ("avg_target_mode", "Average targets (mirror stored winners)", "choice", ["off", "winners"]),
            ("avg_target_tier", "Mirror which lineups", "choice", ["Top 1%", "Top 5%", "Top 150", "Field"]),
            ("avg_target_games", "Mirror slates with N games (0 = this slate's)", "int", None),
            ("avg_target_tol", "Average target tolerance (+/- players)", "float", None),
            ("avg_target_side", "Adjust buckets", "choice", ["both", "min", "max"]),
            ("avg_target_proj_tol", "Max avg projection give-up for targets (pts)", "float", None),
            ("avg_target_stars", "Your avg $9K+ players per lineup (0 = off)", "float", None),
            ("avg_target_own10_low", "Your avg 10%+ owned players under $7K per lineup (0 = off)", "float", None),
            ("avg_target_own10_high", "Your avg 10%+ owned players $7K+ per lineup (0 = off)", "float", None),
            ("avg_target_own20_low", "Your avg 20%+ owned players under $7K per lineup (0 = off)", "float", None),
            ("avg_target_own20_high", "Your avg 20%+ owned players $7K+ per lineup (0 = off)", "float", None),
            ("avg_target_own30_low", "Your avg 30%+ owned players under $7K per lineup (0 = off)", "float", None),
            ("avg_target_own30_high", "Your avg 30%+ owned players $7K+ per lineup (0 = off)", "float", None),
            ("avg_target_mid", "Your avg $6K-8K players per lineup (0 = off)", "float", None),
            ("avg_target_lowown", "Your avg players under 5% owned per lineup (0 = off)", "float", None),
            ("avg_target_lowown10", "Your avg players under 10% owned per lineup (0 = off)", "float", None),
            ("avg_target_b5_0", "Your avg players projected 0-5% owned per lineup (0 = off)", "float", None),
            ("avg_target_b5_5", "Your avg players projected 5-10% owned per lineup (0 = off)", "float", None),
            ("avg_target_b5_10", "Your avg players projected 10-15% owned per lineup (0 = off)", "float", None),
            ("avg_target_b5_15", "Your avg players projected 15-20% owned per lineup (0 = off)", "float", None),
            ("avg_target_b5_20", "Your avg players projected 20-25% owned per lineup (0 = off)", "float", None),
            ("avg_target_b5_25", "Your avg players projected 25-30% owned per lineup (0 = off)", "float", None),
            ("avg_target_b5_30", "Your avg players projected 30-35% owned per lineup (0 = off)", "float", None),
            ("avg_target_b5_35", "Your avg players projected 35-40% owned per lineup (0 = off)", "float", None),
            ("avg_target_b5_40", "Your avg players projected 40-45% owned per lineup (0 = off)", "float", None),
            ("avg_target_b5_45", "Your avg players projected 45-50% owned per lineup (0 = off)", "float", None),
            ("avg_target_b5_50", "Your avg players projected 50-55% owned per lineup (0 = off)", "float", None),
            ("avg_target_b5_55", "Your avg players projected 55-60% owned per lineup (0 = off)", "float", None),
            ("avg_target_b5_60", "Your avg players projected 60-65% owned per lineup (0 = off)", "float", None),
            ("avg_target_b5_65", "Your avg players projected 65-70% owned per lineup (0 = off)", "float", None),
            ("avg_target_b10_0", "Your avg players projected 0-10% owned per lineup (0 = off)", "float", None),
            ("avg_target_b10_10", "Your avg players projected 10-20% owned per lineup (0 = off)", "float", None),
            ("avg_target_b10_20", "Your avg players projected 20-30% owned per lineup (0 = off)", "float", None),
            ("avg_target_b10_30", "Your avg players projected 30-40% owned per lineup (0 = off)", "float", None),
            ("avg_target_b10_40", "Your avg players projected 40-50% owned per lineup (0 = off)", "float", None),
            ("avg_target_b10_50", "Your avg players projected 50-60% owned per lineup (0 = off)", "float", None),
            ("avg_target_b10_60", "Your avg players projected 60-70% owned per lineup (0 = off)", "float", None),
            ("avg_target_chalk", "Your avg players among the 5 most-owned per lineup (0 = off)", "float", None),
            ("avg_target_cheap", "Your avg cheapest-player salary $ (+/- $100; 0 = off)", "float", None),
            ("max_teams", "Max Teams Used (0 = off)", "int", None),
            ("min_player_projection", "Min Player Proj in a Lineup (0 = off)", "float", None),
            ("min_mid_players", "Min $6K-8K Players in EVERY Lineup (0 = off)", "int", None),
            ("max_lowown_players", "Max Players under 5% Owned in EVERY Lineup (9 = off)", "int", None),
            ("max_punt_players", "Max Punts ($4,500 or less) in EVERY Lineup (0 = no punts, 9 = off)", "int", None),
            ("min_topvalue_players", "Min Top-10 Value Plays in EVERY Lineup (best pts per $1K, projected 15+; 0 = off)", "int", None),
            ("min_popgame_players", "Min Players from the Most Popular Game in EVERY Lineup (highest projected ownership; 0 = off)", "int", None),
            ("min_popteam_players", "Min Players from the Most Popular Team in EVERY Lineup (highest projected ownership; setup PT2 = 2; 0 = off)", "int", None),
            ("gap_below_best_min", "Gap Band: EVERY lineup at least this many pts below tonight's best possible lineup (setup GB24 = 4)", "float", None),
            ("gap_below_best_max", "Gap Band: ...and at most this many pts below it (setup GB24 = 24; 0 = off; late swap keeps it)", "float", None),
            ("disagree_drop_low", "Disagreement filter: drop this share of candidate lineups where our in-house model agrees most with DFF (GB24+DIS = 0.333; 0 = off; needs about 10-30 s for tonight's in-house projections)", "float", None),
            ("disagree_signed", "Disagreement filter: drop the lineups DFF likes most vs our model instead (GB24+DIS-)", "bool", None),
            ("max_highimp_players", "Max Players from Above-Average Implied Teams in EVERY Lineup (Vegas; 9 = off)", "int", None),
            ("min_blowout_players", "Min Players from 10+ Spread Games in EVERY Lineup (Vegas; 0 = off, skipped if none)", "int", None),
            ("min_own30_players", "Min Players Projected 30%+ Owned in EVERY Lineup (0 = off)", "int", None),

            # ML FEATURES
            ("use_gb_ownership", "Gradient-boosted ownership", "bool", None),
            ("use_proj_correction", "Learned projection correction", "bool", None),
            ("own_correct", "Correct projected ownership under 10% (targets + tables follow)", "bool", None),
            ("sim_upside_trim", "Sim upside trim (0 = off, 0.5 = halve the excess above the knee)", "float", None),
            ("sim_upside_knee", "Sim upside knee for players under the salary below (x projection)", "float", None),
            ("sim_upside_knee_hi", "Sim upside knee for players at/above that salary (0 = same as the other knee)", "float", None),
            ("portfolio_ev_weight", "Portfolio pick: weight on each lineup's own average payout (0.15 = default; higher favours single-lineup quality over coverage)", "float", None),
            
            # ADVANCED CONSTRAINTS
            ("field_size", "Field Size", "int", (200, 20000)),
            ("max_overlap", "Max Overlap", "int", (1, 8)),
            ("candidate_mult", "Candidate Multiplier", "float", (1, 20)),
            ("sims", "Simulations", "int", (500, 50000)),
            ("sim_engine", "Simulation Engine", "choice", ["game", "pbp", "blend"]),
        ]
        
        priority_keys = [e for e in priority_keys if e[0] not in HIDDEN_SETTINGS]

        # Build the prioritized fields
        for key, label, typ, extra in priority_keys:
            scale = 100 if key in ("max_exposure", "core_rest_exposure") else 1
            if key == "hybrid_cash_share" or key == "hybrid_lottery_pct":
                scale = 100
            schema.append({"label": label, "key": key, "type": typ, "extra": extra, "scale": scale})
            
        # Add the remaining numeric fields from SETTING_FIELDS that we didn't prioritize
        prioritized_set = {k[0] for k in priority_keys}
        for name, attr, typ, scale in self.opt.SETTING_FIELDS:
            if attr not in prioritized_set and attr not in HIDDEN_SETTINGS:
                schema.append({"label": name, "key": attr, "type": typ.__name__, "scale": scale})
                
        # Add remaining booleans and dropdowns
        schema.extend([
            {"label": "Measure sim params from NBA stats", "key": "use_nba_feed", "type": "bool", "extra": None, "scale": 1},
            {"label": "Simulate full contest field (slower)", "key": "use_full_contest_field", "type": "bool", "extra": None, "scale": 1},
            {"label": "Teammate pair correlations", "key": "use_pair_corr", "type": "bool", "extra": None, "scale": 1},
            {"label": "Team blowout profiles", "key": "use_team_profiles", "type": "bool", "extra": None, "scale": 1},
            {"label": "Calibrate sim shape", "key": "calibrate_shape", "type": "bool", "extra": None, "scale": 1},
            {"label": "Live injury news + lines", "key": "use_news", "type": "bool", "extra": None, "scale": 1},
            {"label": "Use live lines over slate file", "key": "news_refresh_lines", "type": "bool", "extra": None, "scale": 1},
            {"label": "Also override ownership from slate file", "key": "gb_override_file", "type": "bool", "extra": None, "scale": 1},
            {"label": "Contest Type", "key": "contest_type", "type": "choice", "extra": ["Single Entry", "3-Max", "150-Max"], "scale": 1},
            {"label": "Roster Format", "key": "roster_format", "type": "choice", "extra": list(self.opt.ROSTER_FORMATS), "scale": 1},
        ])

        # GPU toggle — only shown when torch-directml is importable in this
        # process (i.e. running under the .venv-gpu Python 3.12 venv).
        try:
            import torch_directml as _  # noqa: F401
            schema.append({"label": "AMD GPU acceleration (DirectML)",
                           "key": "use_gpu", "type": "bool",
                           "extra": None, "scale": 1})
        except ImportError:
            pass
        
        return dict(
            running=self.running, 
            tuning=self.tuning,
            tune_paused=self.tune_paused,
            pause_requested=self.pause_requested,
            status=self.ui.status, cur=self.ui.cur, total=self.ui.total,
            log=self.ui.tail(50), run_id=self.run_id, n_lineups=len(res.lineups) if res else 0,
            error=self.last_error,
            settings={k: getattr(self.settings, k) for k in self.settings.__dict__ if not k.startswith('_') and not isinstance(getattr(self.settings, k), dict)},
            schema=schema,
            slate=os.path.basename(self.settings.slate_path or ""),
            template=os.path.basename(self.settings.template_path or ""),
            payout=os.path.basename(self.settings.payout_file or ""),
            files=[dict(name=d["name"], where=d["where"], path=d["path"]) for d in self.list_files()],
            alerts=st["alerts"][:10], monitor=dict(running=self.monitor.monitor is not None,
                                                   last_check=st["last_check"], eta=st["eta"],
                                                   error=st["error"], source=st["source"]),
            now=time.time(), backtest_report=self.backtest_report, fd_username=self._fd_user(),
            prebuild=self._prebuild_info(), core=self._core_state()
        )

    def _prebuild_info(self):
        # Build-tab checklist (11/30): last finished slate has results, projections time, manual news, player limits.
        out = {}
        s = self.settings
        try:
            lim = s.player_limits or {}
            out["news_n"] = len(s.news_overrides or {})
            out["mins_n"] = sum(1 for v in lim.values() if v and (v[0] or 0) > 0)
            out["maxes_n"] = sum(1 for v in lim.values() if v and len(v) > 1 and v[1] is not None)
            sp = s.slate_path or ""
            out["proj_time"] = os.path.getmtime(sp) if sp and os.path.exists(sp) else None
        except Exception as e:
            out["error"] = str(e)
        now = time.time()
        c = getattr(self, "_pb_cache", None)
        if c and now - c[0] < 60:
            out.update(c[1]); return out
        arch = {}
        try:
            today = time.strftime("%Y%m%d")
            root = os.path.join(HERE, "slate_archive")
            best = None
            for sid in os.listdir(root):
                d = os.path.join(root, sid)
                if not sid.isdigit() or not os.path.isdir(d): continue
                days = [b[:8] for b in os.listdir(d) if b[:8].isdigit() and b[:8] < today]
                if days:
                    key = (max(days), sid)
                    if best is None or key > best[0]:
                        best = (key, os.path.exists(os.path.join(d, "results.csv")))
            if best:
                arch = dict(last_slate=best[0][1], last_slate_day=best[0][0], results_ok=best[1])
        except Exception as e:
            arch = dict(arch_error=str(e))
        self._pb_cache = (now, arch)
        out.update(arch)
        return out
        
    def log_json(self):
        return dict(
            log=self.ui.tail(100),
            running=self.running,
            status=self.ui.status,
            cur=self.ui.cur,
            total=self.ui.total
        )
    def lineups_json(self, q=None):
        pinfo = None
        try:     # 12/1: after a late swap show the lineups you hold now (?orig=1 = the original build)
            import portfolio
            pinfo = portfolio.info(self)
            if pinfo and not (q or {}).get("orig"):
                return dict(lineups=portfolio.lineups(self) or [], port=pinfo, view="current")
        except Exception:
            pinfo = None
        d = self._lineups_build()
        d.update(port=pinfo, view="build")
        return d

    def _lineups_build(self):
        res = self.results
        if not res: return dict(lineups=[])
        pl = res.pool.all_players()
        slots = self.run_slots or [n for n, _ in self.settings.slots()]
        out = []
        for k, (lu, st) in enumerate(zip(res.lineups, res.lineup_stats)):
            out.append(dict(
                n=k + 1, salary=st.get("salary"), proj=st.get("proj"), own=st.get("own"),
                top1=st.get("top1"), roi=st.get("roi"), corr=st.get("corr"),
                players=[dict(slot=slots[j] if j < len(slots) else "", name=pl[i].name, team=pl[i].team,
                              salary=pl[i].salary, proj=pl[i].projection, own=pl[i].ownership * 100,
                              risk=getattr(pl[i], "play_prob", 1.0) < 0.995)
                         for j, i in enumerate(lu)]))
        return dict(lineups=out)

    def exposure_json(self, q=None):
        # Use results if they exist, otherwise fall back to the preview slate
        pool = self.results.pool if self.results else self.preview
        if not pool:
            return dict(rows=[], n=0)
        try:     # 12/1: after a late swap, Exp% = the lineups you hold now, with the before-swap % alongside
            import portfolio
            pinfo = portfolio.info(self)
            ex = portfolio.exposure(self) if pinfo and not (q or {}).get("orig") else None
        except Exception:
            pinfo, ex = None, None
        if ex is not None:
            rows = []
            for p in pool.all_players():
                lim = self.settings.player_limits.get(p.name, [0.0, None])
                a, b, _ = ex.get(getattr(p, "player_id", None), (0.0, 0.0, p.name))
                rows.append(dict(name=p.name, team=p.team, exp=a, was=b, own=p.ownership * 100, lev=a - p.ownership * 100,
                                 proj=p.projection, val=p.projection / max(p.salary / 1000, 1.0),
                                 min=lim[0], max=lim[1], risk=getattr(p, "play_prob", 1.0) < 0.995))
            rows.sort(key=lambda r: -r["exp"])
            return dict(rows=rows, n=pinfo["n"], port=pinfo, view="current")

        n = len(self.results.lineups) if self.results else 0
        cnt = {}
        if self.results:
            for lu in self.results.lineups:
                for i in lu:
                    cnt[i] = cnt.get(i, 0) + 1
                    
        rows = []
        rows = []
        for p in pool.all_players():
            lim = self.settings.player_limits.get(p.name, [0.0, None])
            exp = (100.0 * cnt.get(p.idx, 0) / n) if n > 0 else 0.0
            
            # NEW: Calculate value (points per $1k)
            val = p.projection / max(p.salary / 1000, 1.0)
            
            rows.append(dict(name=p.name, team=p.team, exp=exp, own=p.ownership * 100,
                             lev=exp - p.ownership * 100, proj=p.projection, val=val,
                             min=lim[0], max=lim[1], risk=getattr(p, "play_prob", 1.0) < 0.995))
                             
        # Sort by exposure if lineups exist, otherwise sort by ownership so the best plays are on top
        rows.sort(key=lambda r: -r["exp"] if n > 0 else -r["own"])
        return dict(rows=rows, n=n, port=pinfo, view="build")   # 12/1: keep the banner (and its switch-back button) in original mode

    def pool_json(self):
        pool = self.results.pool if self.results else self.preview
        if pool is None: return dict(rows=[], source="none")
        ih, ih_meta, _ihk = {}, {}, None
        try:   # 12/7: in-house projections (dis_filter.py) for the Players page - never breaks the page
            import dis_filter as _disf
            ih, ih_meta = _disf.numbers(getattr(self.settings, "slate_path", "") or "")
            _ihk = _disf.key
        except Exception as _e:
            ih_meta = dict(error=f"{type(_e).__name__}: {_e}")
        ih_meta = dict(ih_meta, busy=bool(getattr(self, "inhouse_busy", False)), last_error=getattr(self, "inhouse_error", "") or "")
        rows = []
        for p in pool.all_players():
            lim = self.settings.player_limits.get(p.name, [0.0, None])
            _h = ih.get(_ihk(p.name)) if (ih and _ihk) else None
            rows.append(dict(name=p.name, team=p.team, pos="/".join(p.positions), salary=p.salary,
                             proj=p.projection, own=p.ownership * 100,
                             ceil=float(getattr(p, "ceiling", 0) or 0), floor=float(getattr(p, "floor", 0) or 0),
                             value=p.projection / max(p.salary, 1) * 1000, minutes=p.minutes,
                             play=getattr(p, "play_prob", 1.0), status=getattr(p, "injury", "") or "",
                             opp=p.opponent, min=lim[0], max=lim[1],
                             ours=None if _h is None else _h[0], ours_out=bool(_h and _h[1]),
                             diff=None if _h is None else _h[0] - float(p.projection or 0.0)))
        return dict(rows=rows, source="results" if self.results else "preview", inhouse=ih_meta)

    def make_inhouse(self):
        """12/7: Players page button - tonight's in-house projections (experiments/live_standalone.py via dis_filter, ~15 s)."""
        if getattr(self, "inhouse_busy", False):
            return False, "already making them"
        path = getattr(self.settings, "slate_path", "") or ""
        if not path or not os.path.exists(path):
            return False, "choose a slate file first"
        self.inhouse_busy, self.inhouse_error = True, ""

        def _go():
            try:
                import dis_filter as _disf
                msgs = []
                out, _info = _disf.make_live(path, msgs.append)
                if not out:
                    self.inhouse_error = msgs[-1] if msgs else "failed"
            except Exception as e:
                self.inhouse_error = f"{type(e).__name__}: {e}"
            finally:
                self.inhouse_busy = False
        threading.Thread(target=_go, daemon=True).start()
        return True, "Making tonight's in-house projections (about 15 s)..."

    def player_curve_json(self, q):
        """12/8: Players page - tap a player: the sim's spread from the last build next to his real NBA games."""
        import player_curve as _pcv
        name = (q.get("name") or [""])[0]
        folder = None
        if self.results:
            try:
                folder = self.opt.SlateArchive.get_current_folder()
            except Exception:
                folder = None
        pool = self.results.pool if self.results else self.preview
        return _pcv.player_view(name, pool, self.results is not None, getattr(self, "_curves", None), folder)

    def games_json(self):
        """Games tab: every player on tonight's FanDuel slate, by game and team - in the pool or not, and why not."""
        try:
            return self._games_json()
        except Exception as e:
            return dict(error=f"{type(e).__name__}: {e}", games=[], summary={}, source="none", n_lineups=0)

    def _games_json(self):
        from nba_news import name_key as nk
        s = self.settings
        pool = self.results.pool if self.results else self.preview

        def num(x):
            try:
                x = float(x)
                return x if np.isfinite(x) else None
            except Exception:
                return None

        def txt(v):
            try:
                return "" if v is None or pd.isna(v) else str(v).strip()
            except Exception:
                return str(v).strip()

        def read(path):
            try:
                if path and os.path.exists(path):
                    d = pd.read_csv(path)
                    d.columns = d.columns.str.lower().str.strip()
                    return d
            except Exception:
                pass
            return None

        in_pool = {}
        if pool is not None:
            for p in pool.all_players():
                in_pool[nk(p.name)] = p
        removed = {nk(n) for n in (getattr(pool, "news_removed", None) or {})} if pool is not None else set()
        dff_out = {nk(n) for n in (getattr(pool, "out_names", None) or [])} if pool is not None else set()
        over = {nk(k): num(v) for k, v in (s.news_overrides or {}).items()}
        feed = dict(self.news_snap.injuries) if self.news_snap is not None else {}
        counts, nl = self.lineup_counts()
        min_proj = float(getattr(s, "min_projection", 0.0) or 0.0)
        include = {nk(n) for n in (getattr(s, "pool_include", None) or [])}

        # the DFF cheat sheet: projections for most of the slate
        dff = {}
        d = read(s.slate_path)
        if d is not None:
            dl = self.opt.DataLoader()
            cols = list(d.columns)
            m = {k: dl._find(cols, k) for k in ("name", "salary", "projection", "team", "opp", "ownership",
                                                "injury", "position", "spread", "total")}
            if m["name"]:
                oscale = 1.0
                if m["ownership"]:
                    mx = pd.to_numeric(d[m["ownership"]], errors="coerce").max()
                    oscale = 100.0 if (pd.notna(mx) and mx <= 1.5) else 1.0
                for _, r in d.iterrows():
                    def g(key):
                        return r[m[key]] if m[key] else None
                    own = num(g("ownership"))
                    dff[nk(r[m["name"]])] = dict(
                        name=txt(r[m["name"]]), proj=num(g("projection")), sal=num(g("salary")),
                        own=None if own is None or own <= 0 else own * oscale,
                        inj=txt(g("injury")), spread=num(g("spread")), total=num(g("total")),
                        team=txt(g("team")).upper(), opp=txt(g("opp")).upper(), pos=txt(g("position")),
                        imp=num(r.get("implied_team_score")))

        # the FanDuel player list is the full slate; without it, fall back to the DFF sheet
        roster = []
        tp = read(s.template_path)
        if tp is not None and ("nickname" in tp.columns or ("first name" in tp.columns and "last name" in tp.columns)):
            for _, r in tp.iterrows():
                nm = txt(r.get("nickname")) or (txt(r.get("first name")) + " " + txt(r.get("last name"))).strip()
                if not nm:
                    continue
                roster.append(dict(name=nm, team=txt(r.get("team")).upper(), opp=txt(r.get("opponent")).upper(),
                                   game=txt(r.get("game")), pos=txt(r.get("position")), sal=num(r.get("salary")),
                                   fd=txt(r.get("injury indicator")).upper()))
        else:
            for v in dff.values():
                roster.append(dict(name=v["name"], team=v["team"], opp=v["opp"], game="", pos=v["pos"], sal=v["sal"], fd=""))

        games = {}
        for rr in roster:
            k = nk(rr["name"])
            p = in_pool.get(k)
            f = dff.get(k, {})
            row = dict(name=rr["name"], pos=rr["pos"], salary=rr["sal"], in_pool=p is not None, override=False,
                       proj=f.get("proj"), own=f.get("own"), play=1.0, exp=0.0, min=0.0, max=None, kind="ok", reason="",
                       dff_name=f.get("name") or rr["name"], added=False)
            if p is not None:
                lim = s.player_limits.get(p.name, [0.0, None])
                own = num(p.ownership)
                row.update(name=p.name, salary=num(p.salary), proj=num(p.projection),
                           own=None if own is None else own * 100.0,
                           play=num(getattr(p, "play_prob", 1.0)) or 0.0,
                           exp=(100.0 * counts.get(k, 0) / nl) if nl > 0 else 0.0,
                           min=lim[0], max=lim[1], added=(k in include))
            else:
                st = feed.get(k)
                if over.get(k) == 0.0:
                    row.update(kind="out", reason="Out: your manual override (News tab)", override=True)
                elif k in removed or k in dff_out:
                    if st:
                        row.update(kind="out", reason="Out: " + str(st.get("status") or "news"))
                    elif k in dff_out:
                        row.update(kind="out", reason="Out: DFF injury tag")
                    else:
                        row.update(kind="out", reason="Removed by news at your last build")
                elif st and num(st.get("prob")) == 0.0:
                    row.update(kind="out", reason="Out: " + str(st.get("status") or "news feed"))
                elif rr["fd"] == "O" and not f:
                    row.update(kind="out", reason="FanDuel lists him as out (O)")
                elif not f or f.get("proj") is None:
                    row.update(kind="none", reason="No projection in your DFF file")
                elif f.get("sal") is None or f["sal"] <= 0:
                    row.update(kind="none", reason="No salary in the DFF file")
                elif f["proj"] < min_proj:
                    if k in include:
                        row.update(kind="add", added=True, reason=f"Added by you ({f['proj']:.1f} proj, under Min Projection {min_proj:g}) - joins your next build")
                    else:
                        row.update(kind="low", reason=f"Projection {f['proj']:.1f} is under Min Projection {min_proj:g}")
                else:
                    row.update(kind="none", reason="Not in the pool")
            gkey = rr["game"] or " vs ".join(sorted(x for x in (rr["team"], rr["opp"]) if x)) or "?"
            G = games.setdefault(gkey, dict(game=gkey, teams={}, total=None, spreads={}, imps={}))
            G["teams"].setdefault(rr["team"] or "?", []).append(row)
            if f.get("total") is not None and G["total"] is None:
                G["total"] = f["total"]
            if f.get("spread") is not None and rr["team"] not in G["spreads"]:
                G["spreads"][rr["team"]] = f["spread"]
            if f.get("imp") is not None and rr["team"] not in G["imps"]:
                G["imps"][rr["team"]] = f["imp"]

        summ = dict(total=0, in_pool=0, out=0, low=0, none=0, add=0)
        out_games = []
        for gkey, G in games.items():
            parts = gkey.split("@")
            order = [x for x in parts if x in G["teams"]] + [x for x in G["teams"] if x not in parts]
            teams = []
            for tm in order:
                pl = sorted(G["teams"][tm], key=lambda r: (-(r["salary"] or 0), r["name"]))
                for r in pl:
                    summ["total"] += 1
                    summ["in_pool" if r["kind"] == "ok" else r["kind"]] += 1
                teams.append(dict(team=tm, imp=G["imps"].get(tm), n=len(pl),
                                  n_pool=sum(1 for r in pl if r["in_pool"]), players=pl))
            fav = min(G["spreads"].items(), key=lambda kv: kv[1]) if G["spreads"] else None
            out_games.append(dict(game=gkey, total=G["total"], fav=fav[0] if fav and fav[1] < 0 else None,
                                  spread=fav[1] if fav and fav[1] < 0 else None,
                                  n=sum(x["n"] for x in teams), n_pool=sum(x["n_pool"] for x in teams), teams=teams))
        out_games.sort(key=lambda x: (-(x["total"] or 0), x["game"]))
        return dict(source="results" if self.results else ("preview" if pool is not None else "none"),
                    n_lineups=nl, min_projection=min_proj, games=out_games, summary=summ,
                    have_template=tp is not None)

    def report_json(self):
        if not self.results: return dict(report="No data yet.", game_summary=[], learning=[])
        
        game_summary = self.game_summary
        
        # Get Learning Summary
        learning = []
        summary = self.opt.ContestLearningEngine(self.settings.contest_type).summarize()
        if summary:
            learning = [
                ("Historical Contests", summary["contests"]),
                ("Average Salary Used", f"${summary['avg_salary']:,.0f}"),
                ("Average Ownership Sum", f"{summary['avg_ownership']:.1f}%"),
                ("Average Stud Count", f"{summary['avg_studs']:.2f}"),
                ("Average Value Count", f"{summary['avg_values']:.2f}"),
                ("Average Largest Team Stack", f"{summary['avg_stack']:.2f}"),
                ("Average Game Total", f"{summary['avg_game_total']:.1f}"),
            ]
            
        return dict(report=self.results.report, game_summary=game_summary, learning=learning)

    def news_json(self):
        snap = self.news_snap
        slate = set(self.slate_names())
        inj = []
        if snap is not None:
            for k, i in snap.injuries.items():
                inj.append(dict(name=i["name"], team=i["team"], status=i["status"], prob=i["prob"],
                                note=i.get("comment", "")[:240], slate=k in slate))
            inj.sort(key=lambda r: (not r["slate"], r["prob"]))
        mon = self.monitor
        return dict(
            injuries=inj, overrides=dict(self.settings.news_overrides),
            age=(time.time() - snap.fetched_at) / 60 if snap and snap.fetched_at else None,
            source=snap.source if snap else "none",
            monitor=dict(running=mon.monitor is not None,
                         interval=self.prefs.get("interval", 90), topic=self.prefs.get("topic", "")),
            messages=mon.state.messages[:4]
        )

    def fetch_news(self):
        import nba_news as nn
        snap = nn.NewsFeed(log=self.ui.log).get(force=True)
        self.news_snap = snap
        self.monitor.known.update({k: i["name"] for k, i in snap.injuries.items()})
        return f"{len(snap.injuries)} injury rows, {len(snap.games)} games ({snap.source})"

    def set_override(self, name, prob):
        self.settings.news_overrides[name] = min(max(float(prob), 0.0), 1.0)
        self.save_prefs()

    def clear_override(self, name):
        self.settings.news_overrides.pop(name, None)
        self.save_prefs()

    def monitor_control(self, d):
        if d.get("action") == "stop":
            self.monitor.stop()
            return "monitor stopped"
        interval = max(30.0, float(d.get("interval") or 90))
        topic = re.sub(r"[^A-Za-z0-9_-]", "", str(d.get("topic") or ""))
        self.prefs.update(interval=interval, topic=topic, monitor=True)
        self.save_prefs()
        self.monitor.start(interval, topic, False, 0, click_url=self.url_hint())
        if self.news_snap is not None:
            self.monitor.set_baseline(self.news_snap, self.settings.news_overrides)
        return f"watching every {int(interval)}s" + (f", push to '{topic}'" if topic else "")

    def export_csv(self, entries_template_path=None):
        res = self.results
        if not res or not res.lineups: 
            raise ValueError("No lineups yet - run a build first")
        
        # 1. Identify the PLAYERS LIST (where we get IDs from)
        # This is always self.settings.template_path, set by the top dropdown
        players_list_path = self.settings.template_path
        
        if not players_list_path or not os.path.exists(players_list_path):
            raise FileNotFoundError("No valid FanDuel players-list found. Tap 'Find Template in PC Downloads'.")

        if entries_template_path and entries_template_path not in {d["path"] for d in self.list_files(fresh=True)}:
            # REVIEW: the path came from the phone; it used to be opened as-is (arbitrary file read)
            raise ValueError("entries template must be one of the files listed in the app")

        # Load the IDs from the players list
        try:
            disk_ids = self.opt.DataLoader().load_ids(players_list_path)
            self.ui.log(f"Export: Loaded {len(disk_ids)} IDs from {os.path.basename(players_list_path)}")
        except Exception as e:
            raise ValueError(f"Failed to read players-list {os.path.basename(players_list_path)}: {e}")

        # 2. Identify the ENTRIES TEMPLATE (where we write the lineups)
        # This comes from the template_path parameter (passed by the entsel dropdown)
        entries_template = entries_template_path
        if not entries_template or not os.path.exists(entries_template):
            # If no entries template is selected, fall back to standard export
            fd_file, path = tempfile.mkstemp(suffix=".csv")
            os.close(fd_file)
            try:
                import dataclasses
                st = dataclasses.replace(self.settings, roster_format=self.settings.roster_format)
                self.opt.Exporter().export(res.pool, res.lineups, st, disk_ids, path)
                with open(path, "rb") as f: return f.read()
            finally:
                try: os.remove(path)
                except Exception: pass

        # 3. Write to the Entries Template
        import csv
        with open(entries_template, "r", encoding="utf-8-sig") as f:
            reader = list(csv.reader(f))
            
        header = reader[0] if reader else []
        new_reader = [header]

        # REVIEW: match ids by name_key when exact names differ (PJ vs P.J., Jr. suffixes)
        key_ids = {}
        for nm, v in disk_ids.items():
            key_ids.setdefault(self.opt.name_key(nm), []).append(v)

        n_rows = max(len(reader) - 1, 0)
        if n_rows == 0:
            raise ValueError("The entries template has no entry rows.")
        if len(res.lineups) > n_rows:
            self.ui.log(f"WARNING: {len(res.lineups)} lineups but the entries template has only {n_rows} rows; "
                        f"the extra {len(res.lineups) - n_rows} lineups are NOT exported.")
        elif len(res.lineups) < n_rows:
            self.ui.log(f"Note: template has {n_rows} rows but only {len(res.lineups)} lineups were built; "
                        f"the remaining rows are left out of the file.")

        players = res.pool.all_players()
        for i, lu in enumerate(res.lineups[:n_rows]):
            # Keep metadata from the template row (entry_id, etc.)
            orig_row = reader[i+1] if i+1 < len(reader) else [""] * 14
            new_row = list(orig_row[:4])
            
            # Ensure row is long enough to hold 9 players (cols E-M, indices 4-12)
            while len(new_row) < 13:
                new_row.append("")
                
            for j, player_idx in enumerate(lu):
                p = players[player_idx]
                norm = self.opt.normalize_name(p.name)
                fd = disk_ids.get(norm) or res.id_map.get(norm)
                if not fd:
                    cands_ = key_ids.get(self.opt.name_key(p.name), [])
                    if len(cands_) == 1: fd = cands_[0]
                pid = fd["id"] if isinstance(fd, dict) else (fd or p.player_id)
                
                if not pid:
                    raise ValueError(f"No FanDuel ID found for {p.name}. Is the player list from the right slate?")
                
                new_row[4 + j] = pid
                
            # Pad the rest of the row with empty strings (removes player pool data)
            while len(new_row) < len(header):
                new_row.append("")
                
            # Clear instruction column
            if len(new_row) > 14:
                new_row[14] = ""
                
            new_reader.append(new_row)
            
        fd_file, path = tempfile.mkstemp(suffix=".csv")
        os.close(fd_file)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerows(new_reader)
        
        self.ui.log(f"Exported {len(new_reader) - 1} lineups cleanly to entries template.")
        
        try:
            with open(path, "rb") as f:
                return f.read()
        finally:
            try: os.remove(path)
            except Exception: pass
                
    # ---------------- Late Swap ----------------
    def _snap_entries(self, data, tag):
        """Keep a timestamped copy of every entries file loaded into / exported from the Swap tab (slate_archive/<id>/entries_snapshots),
        so the pre-lock lineups and every late-swap round can be compared against the results afterwards. Never raises."""
        try:
            import hashlib
            sp = str(getattr(self.settings, "slate_path", "") or "")
            sid = os.path.basename(os.path.dirname(os.path.dirname(sp))) if sp else ""
            sid = sid if sid.isdigit() else "unsorted"
            d = os.path.join(HERE, "slate_archive", sid, "entries_snapshots")
            os.makedirs(d, exist_ok=True)
            raw = data if isinstance(data, (bytes, bytearray)) else str(data).encode("utf-8")
            h = hashlib.sha1(raw).hexdigest()[:10]
            if any(h in f for f in os.listdir(d)):
                return None                                   # identical file already kept
            path = os.path.join(d, f"entries_{time.strftime('%Y%m%d_%H%M%S')}_{tag}_{h}.csv")
            with open(path, "wb") as f:
                f.write(raw)
            self.ui.log(f"Saved a copy of the entries file: {os.path.relpath(path, HERE)}")
            return path
        except Exception:
            return None

    def swap_upload(self, filename, data):
        from late_swap import parse_entries, entry_count
        self._snap_entries(data, "loaded")
        text = data.decode("utf-8-sig", "replace")
        labels = [n for n, _ in self.settings.slots()]
        ent = parse_entries(text, labels)
        self.swap.update(text=text, name=os.path.basename(filename or "entries.csv"), entries=ent, result=None,
                         report="", status="loaded", labels=labels)
        try:
            import portfolio
            portfolio.save(self, None, self.ui.log)
        except Exception:
            pass
        return f"{entry_count(ent)} entries loaded ({self.settings.roster_format})"

    def swap_plan(self, d):
        sw = self.swap
        if sw["entries"] is None: return False, "upload your entries file first"
        # REVIEW: parse inputs BEFORE flipping self.running; a bad value used to leave it stuck True
        try:
            mode = d.get("mode", "fix")
            manual = [t.strip() for t in str(d.get("lock_teams", "")).replace(";", ",").split(",") if t.strip()]
            risk = min(max(float(d.get("risk_prob", 60)) / 100.0, 0.0), 1.0)
        except (TypeError, ValueError):
            return False, "risk % must be a number"
        with self.lock:
            if self.running: return False, "a run is already in progress"
            if not self.settings.slate_path or not os.path.exists(self.settings.slate_path):
                return False, "choose the slate file first (Build tab)"
            self.running = True
            self.stop_event.clear()
        sw["status"] = "planning"
        s = self.settings
        import swap_eta
        sw["prog"] = dict(t0=time.time(), k=0, n=0, elapsed=0.0, t_log=None, t_first=None, mode=mode)

        def _swlog(msg):                                   # feeds the Swap tab's time estimate, then logs as before
            swap_eta.progress_from_log(sw["prog"], msg)
            self.ui.log(msg)

        def work():
            try:
                import late_swap
                from nba_news import canon_team
                pipe = self.opt.Pipeline(s, self.ui, self.stop_event)
                pipe.stop_after_field = True
                pipe.run()
                if getattr(pipe, "context", None) is None: 
                    raise RuntimeError("Simulation was stopped by user before completing.")                
                games = self.news_snap.games if self.news_snap is not None else []
                
                # THIS IS THE ACTUAL LOGIC THAT WAS MISSING
                res = late_swap.plan_swaps(pipe.context, s, sw["entries"], games=games, manual_locks=manual,
                                           mode=mode, risk_prob=risk, log=_swlog, canon=canon_team, stop=self.stop_event,
                                           rules_mod=self.opt)
                sw["result"] = res
                sw["rules_report"] = res.get("rules_report", "")
                sw["report"] = late_swap.report_text(res, 150) + ("\n\n" + sw["rules_report"] if sw["rules_report"] else "")
                sw["status"] = "done"
                _snapf = None
                try:   # 11/30: keep the swap-time news so a backtest can replay it (never affects the swap)
                    import swap_snapshot
                    _snapf = swap_snapshot.save(self.opt, s, pipe, res, mode, self.ui.log)
                except Exception:
                    pass
                try:   # 12/1: the lineups you hold after this swap (Lineups / Players / Field tabs, Check my build)
                    import portfolio
                    portfolio.save(self, _snapf, self.ui.log)
                except Exception:
                    pass
                try:
                    _p = sw["prog"]
                    swap_eta.record(mode, res.get("n_entries", 0), res.get("n_need", 0), time.time() - _p["t0"],
                                    (_p["t_first"] - _p["t0"]) if _p.get("t_first") else 0.0)
                except Exception:
                    pass
                self.ui.set_status("Swap plan ready")
                
                # Send Push Success
                self.send_push("Swap Complete ✅", "Your late-swap plan is ready to review.")
                
            except Exception as e:
                if isinstance(e, self.opt.StopRequested) or self.stop_event.is_set():
                    sw["status"] = "stopped by user"
                    self.ui.set_status("Swap stopped")
                else:
                    sw["status"] = "error: " + str(e)
                    sw["report"] = traceback.format_exc()
                    self.ui.log(sw["report"])
                    self.ui.set_status("Swap failed - see log")
                    self.send_push("Swap Failed ❌", sw["status"])
                
            finally:
                self.running = False

        threading.Thread(target=work, daemon=True).start()
        return True, "planning swaps (re-simulating)"

    def news_preview_start(self):
        """12/4 (owner OK): Swap-tab button. Runs experiments/news_preview.py in its own process (read-only: OUT players,
        biggest reprices, held lineups, as the swap's news step would do it right now) and keeps its table for the tab."""
        np_ = self.__dict__.setdefault("_np", dict(status="idle", text="", started=None, done=None))
        if np_.get("status") == "running":
            return False, "a news preview is already running"
        np_.update(status="running", text="", started=time.strftime("%I:%M:%S %p").lstrip("0"), done=None)

        def work():
            try:
                r = subprocess.run([sys.executable, os.path.join(HERE, "experiments", "news_preview.py")], cwd=HERE,
                                   capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
                                   env=dict(os.environ, PYTHONIOENCODING="utf-8"))
                out = (r.stdout or "").strip()
                if r.returncode != 0 and not out:
                    out = f"news preview failed (exit {r.returncode}): {(r.stderr or '').strip()[-800:]}"
                np_.update(status="done", text=out or "(no output)")
            except Exception as e:
                np_.update(status="done", text=f"news preview failed: {type(e).__name__}: {e}")
            finally:
                np_["done"] = time.strftime("%I:%M:%S %p").lstrip("0")

        threading.Thread(target=work, daemon=True).start()
        return True, "news preview started (about 15-30 s)"

    def news_preview_state(self):
        return dict(self.__dict__.get("_np") or dict(status="idle", text="", started=None, done=None))

    def swap_state(self):
        import late_swap
        sw = self.swap
        res = sw["result"]
        return dict(status=sw["status"], name=sw["name"], loaded=sw["entries"] is not None,
                    n_entries=late_swap.entry_count(sw["entries"]) if sw["entries"] else 0,
                    report=sw["report"], rules_report=sw.get("rules_report", ""), summary=res["summary"] if res else "",
                    eta=self._swap_eta(sw),
                    plan=[dict(entry=p["entry"], status=p["status"], changes=p["changes"],
                               roi_before=p.get("roi_before"), roi_after=p.get("roi_after"))
                          for p in (res["plan"] if res else [])],
                    port=self._port_summary(),
                    running=self.running)

    def _port_summary(self):
        try:
            import portfolio
            return portfolio.summary(self)
        except Exception as e:
            return dict(error=f"{type(e).__name__}: {e}")

    def _swap_eta(self, sw):
        """Time estimate for the Swap tab: both modes before a plan, live time left during one. Never raises."""
        try:
            import swap_eta, late_swap
            n = late_swap.entry_count(sw["entries"]) if sw["entries"] else 0
            out = dict(fix=swap_eta.estimate("fix", n), optimize=swap_eta.estimate("optimize", n), live=None)
            pr = sw.get("prog")
            if sw.get("status") == "planning" and pr:
                out["live"] = swap_eta.live(pr, pr.get("mode", "fix"), n)
            return out
        except Exception:
            return None

    def swap_export(self):
        import late_swap
        sw = self.swap
        if not sw["result"]: raise ValueError("no swap plan yet")
        out = late_swap.write_entries(sw["entries"], sw["result"]["new_ids"], sw["result"]["names_by_id"]).encode("utf-8")
        self._snap_entries(out, "swapexport")
        return out

    def payout_presets_json(self):
        """Real prize tables built from slate_archive by experiments/make_payout_presets.py (read-only)."""
        pth = os.path.join(HERE, "experiments", "payout_presets.json")
        try:
            with open(pth, "r", encoding="utf-8") as f:
                d = json.load(f)
            return dict(presets=d.get("presets", []), built=d.get("built", ""))
        except FileNotFoundError:
            return dict(presets=[], built="")
        except Exception as e:
            return dict(presets=[], built="", error=str(e))

    def get_presets(self):
        import glob
        out = {}
        # Point to the new profiles subfolder
        profiles_dir = os.path.join(HERE, "profiles")
        os.makedirs(profiles_dir, exist_ok=True)
        
        for f in glob.glob(os.path.join(profiles_dir, "*.json")):
            filename = os.path.basename(f)
            name = filename.replace(".json", "").title().replace("_", " ")
            try:
                with open(f, "r", encoding="utf-8") as file:
                    data = json.load(file)
                    
                    # Unwrap if necessary
                    if isinstance(data, dict) and "settings" in data and isinstance(data["settings"], dict):
                        data = data["settings"]
                        
                    # Validate it looks like a settings dict
                    if isinstance(data, dict) and ("max_exposure" in data or "portfolio_mode" in data or "lineups" in data):
                        out[name] = data
            except Exception as e:
                self.ui.log(f"Failed to load preset {name}: {e}")
        return out

    def save_preset(self, name, data):
        if not name: return False, "Name required"
        name = re.sub(r"[^A-Za-z0-9_\- ]", "", name).strip()
        if not name: return False, "Invalid name"
        
        profiles_dir = os.path.join(HERE, "profiles")
        os.makedirs(profiles_dir, exist_ok=True)
        
        path = os.path.join(profiles_dir, f"{name}.json")
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            return True, f"Saved profiles/{name}.json"
        except Exception as e:
            return False, str(e)

    def list_archives(self):

        import glob
        arch_root = os.path.join(HERE, "slate_archive")
        out = []
        if not os.path.exists(arch_root): return out
        
        import datetime as dt
        for d in glob.glob(os.path.join(arch_root, "*")):
            if os.path.isdir(d) and re.match(r"^\d+$", os.path.basename(d)):
                res_file = os.path.join(d, "results.csv")
                if os.path.exists(res_file):
                    # Find all runs for this slate
                    runs = sorted(glob.glob(os.path.join(d, "*/slate.csv")))
                    if not runs: continue
                    
                    # User preference: pick the run between 5:45 PM and 7:00 PM EST,
                    # closest to 7:00 PM. Fallback to latest if none match.
                    best_run = runs[-1]
                    min_diff = float('inf')
                    for r in runs:
                        folder_name = os.path.basename(os.path.dirname(r))
                        try:
                            run_dt = dt.datetime.strptime(folder_name, "%Y%m%d_%H%M%S")
                            start_window = run_dt.replace(hour=17, minute=45, second=0, microsecond=0)
                            end_window = run_dt.replace(hour=19, minute=0, second=0, microsecond=0)
                            
                            if start_window <= run_dt <= end_window:
                                diff = (end_window - run_dt).total_seconds()
                                if diff < min_diff:
                                    min_diff = diff
                                    best_run = r
                        except ValueError:
                            continue
                            
                    out.append({
                        "slate_id": os.path.basename(d),
                        "path": best_run,
                        "results_path": res_file
                    })
        return out

    def start_archive_backtest(self, slate_id, mode="rebuild"):
        if self.running or self.bt_state["running"]: 
            return False, "A run is already in progress"
        
        archives = {a["slate_id"]: a for a in self.list_archives()}
        if slate_id not in archives: 
            return False, "Archive not found"
        
        a = archives[slate_id]
        
        # If loading existing, we skip the pool rebuild and simulation
        if mode == "existing":
            def work_existing():
                try:
                    archive_folder = os.path.dirname(a["path"])
                    res = self.opt.SlateArchive.restore_results(archive_folder, self.ui.log)
                    if not res or not res.lineups:
                        raise RuntimeError("Could not load archived lineups from this folder.")
                    
                    self.bt_state["status"] = "analyzing"
                    import copy
                    s_copy = copy.deepcopy(self.settings)
                    
                    # NEW: Load the archived settings to get the correct entry fee / contest size
                    settings_path = os.path.join(archive_folder, "settings.json")
                    if os.path.exists(settings_path):
                        try:
                            import json
                            with open(settings_path, "r") as f:
                                sd = json.load(f)
                            for k, v in sd.items():
                                if hasattr(s_copy, k):
                                    setattr(s_copy, k, v)
                        except Exception as e:
                            self.ui.log(f"Could not load archived settings: {e}")

                    report = self._build_backtest_report(a, res, len(res.lineups), s_copy)
                    self.bt_state.update({"report": report, "status": "done", "running": False})
                except Exception as e:
                    import traceback
                    self.bt_state.update({"status": "error", "log": [str(e)], "running": False})
                    self.ui.log(f"Backtest failed: {e}\n{traceback.format_exc()}")
                finally:
                    self.running = False
                    self.bt_state["running"] = False
            
            self.bt_state = {"running": True, "status": "loading", "report": None, "log": []}
            self.running = True
            threading.Thread(target=work_existing, daemon=True).start()
            return True, f"Loading archived lineups for Slate {slate_id}..."
        
        # Read actual user entries to determine how many lineups to build
        try:
            # FIX: Add low_memory=False to prevent DtypeWarning crashes
            df = pd.read_csv(a["results_path"], encoding="utf-8-sig", on_bad_lines="skip", low_memory=False)
            user_df = df[df['EntryName'].astype(str).str.contains(self._fd_user(), case=False, na=False, regex=False)]
            n_entries = len(user_df) if len(user_df) > 0 else 150
        except Exception:
            n_entries = 150

        # FIX: Use a copy of settings so we don't overwrite the user's active slate
        s_copy = copy.deepcopy(self.settings)
        s_copy.slate_path = a["path"]
        tmpl = os.path.join(os.path.dirname(a["path"]), "template.csv")
        if os.path.exists(tmpl): 
            s_copy.template_path = tmpl
        
        s_copy.lineups = n_entries

        # NEW: Verify this is actually the Main slate and not After Hours / Night
        try:
            # REVIEW: no local `import pandas as pd` here - it made `pd` unbound further up this
            # function, which the broad except below turned into "always 150 entries".
            df_check = pd.read_csv(s_copy.slate_path)
            # Normalize columns to lowercase to find 'slate' (Col H)
            df_check.columns = [str(c).strip().lower() for c in df_check.columns]
            if "slate" in df_check.columns:
                unique_slates = df_check["slate"].dropna().astype(str).str.strip().unique()
                # Check if "Main" is in any of the slate names
                if not any("main" in str(s).lower() for s in unique_slates):
                    error_msg = f"BACKTEST ABORTED: Slate file is not 'Main'. Found: {unique_slates}. You likely downloaded DFF projections after games started."
                    self.ui.log(error_msg)
                    self.bt_state.update({"running": False, "status": "error", "report": None, "log": [error_msg]})
                    self.running = False
                    return False, error_msg
                else:
                    self.ui.log(f"Backtest validation passed: Slate is 'Main'.")
            else:
                self.ui.log("WARNING: Could not find a 'slate' column to verify this is the Main slate.")
        except Exception as e:
            self.ui.log(f"WARNING: Failed to validate slate column ({e}). Proceeding anyway.")
        
        # FIX: Backtests must NOT apply today's live injury news to a past slate.
        # Instead, we use the results.csv to determine exactly who played, and override the slate file.
        try:
            df_res = pd.read_csv(a["results_path"], encoding="utf-8-sig", on_bad_lines="skip", low_memory=False)
            played_names = set()
            banned_names = []
            for _, row in df_res.drop_duplicates(subset=['Player']).iterrows():
                name = re.sub(r'\s*\(\d+-\d+\)', '', str(row['Player'])).strip()
                fpts = pd.to_numeric(row.get('FPTS'), errors='coerce')
                
                # NEW RULE: If FPTS > 0, they played. If FPTS == 0 or NaN, they are OUT.
                # This ensures we don't cheat by removing players who played but busted.
                if pd.notna(fpts) and fpts > 0.0:
                    played_names.add(self.opt.name_key(name))
                else:
                    banned_names.append(name)
            
            # Load the slate pool to get exact names and build overrides
            temp_pool = self.opt.DataLoader().load_slate(a["path"], s_copy, lambda *a: None)
            overrides = {}
            for p in temp_pool.all_players():
                if self.opt.name_key(p.name) in played_names:
                    overrides[p.name] = 1.0
                else:
                    overrides[p.name] = 0.0
            
            # Prefer availability exactly as it was known when this run was built (archived
            # pool.csv); fall back to the results-based hindsight rule above.
            try:
                bt_ovr, bt_info = self.opt.build_time_availability(a["path"], self.ui.log)
            except Exception as e:
                bt_ovr, bt_info = None, str(e)
            if bt_ovr is not None:
                overrides = bt_ovr
                self.ui.log(f"Backtest: using BUILD-TIME availability ({bt_info}).")
            else:
                self.ui.log(f"Backtest: build-time availability unavailable ({bt_info}); using results-based availability.")
            # Players the crowd already knew were out by lock (scored 0 AND on under 2% of contest lineups): a build made at lock
            # would not have used them, but the saved pull can pre-date the news.  Players who played are never removed.
            try:
                import backtest_lockouts
                backtest_lockouts.apply_lock_outs(overrides, a["results_path"], self.opt.name_key, self.ui.log)
            except Exception as e:
                self.ui.log(f"Backtest: lock-time outs not applied ({e})")
            s_copy.news_overrides = overrides
            s_copy.use_news = True            # Enable news pipeline to apply overrides
            s_copy.skip_live_news = True      # But DO NOT fetch today's ESPN feed
            s_copy.news_refresh_lines = False
            s_copy.news_reprice = 0.0
            s_copy.news_own_boost = 0.0
            self.ui.log(f"Backtest: Applied historical news overrides. {len(played_names)} players marked active.")
            
            # Log the busted players so you can verify the name-matching worked
            if banned_names:
                self.ui.log(f"Backtest: Banned {len(banned_names)} players (e.g., {', '.join(banned_names[:5])}).")
        except Exception as e:
            self.ui.log(f"Failed to build historical news overrides: {e}. Falling back to slate-file news.")
            s_copy.use_news = False

        # No look-ahead: only NBA game logs from before the slate's date are used.
        try:
            s_copy.asof_date = self.opt.slate_asof_date(a["path"])
            if s_copy.asof_date:
                self.ui.log(f"Backtest: NBA game logs cut at {s_copy.asof_date} (no look-ahead).")
            else:
                self.ui.log("WARNING: slate has no game_date; NBA logs are NOT date-limited.")
        except Exception:
            pass
        # Leave-one-slate-out: learned models (ownership / projection correction) keep whatever
        # the user has switched on, but never train on the slate being backtested.
        s_copy.exclude_slate_id = str(slate_id)
        self.bt_state = {"running": True, "status": "building", "report": None, "log": []}
        self.running = True # Block other builds
        self.stop_event.clear()
        
        def work():
            try:
                res = self.opt.Pipeline(s_copy, self.ui, self.stop_event).run()
                if res is None: 
                    raise RuntimeError("Stopped by user.")
                
                self.bt_state["status"] = "analyzing"
                report = self._build_backtest_report(a, res, n_entries, s_copy)
                self.bt_state.update({"report": report, "status": "done", "running": False})
            except Exception as e:
                # Catch any crashes in the report generation so the app doesn't hang
                import traceback
                self.bt_state.update({"status": "error", "log": [str(e)], "running": False})
                self.ui.log(f"Backtest failed: {e}\n{traceback.format_exc()}")
            finally:
                self.running = False
                # Guarantee the UI unlocks
                self.bt_state["running"] = False

        threading.Thread(target=work, daemon=True).start()
        return True, f"Backtesting Slate {slate_id}..."

    def _build_backtest_report(self, archive, res, n_entries, s_copy):
        import numpy as np
        from collections import Counter
        
        # FIX: Add low_memory=False to prevent DtypeWarning crashes
        df = pd.read_csv(archive["results_path"], encoding="utf-8-sig", on_bad_lines="skip", low_memory=False)
        user_df = df[df['EntryName'].astype(str).str.contains(self._fd_user(), case=False, na=False, regex=False)].copy()
        
        # 1. Player Lookups (FPTS and ID->Name mapping)
        player_df = df[['Player', 'FPTS']].dropna()
        player_lookup = {self.opt.name_key(k): float(v) for k, v in zip(player_df['Player'], pd.to_numeric(player_df['FPTS'], errors='coerce')) if pd.notna(v)}
        
        id_to_name = {}
        contest_own = {}
        # Extract %Drafted and ID mapping from unique player rows
        for _, r in df.drop_duplicates(subset=['Player']).iterrows():
            p_str = str(r['Player'])
            m = re.search(r'(.*?)\s*\((\d+-\d+)\)', p_str)
            if m:
                pid = m.group(2)
                id_to_name[pid] = m.group(1).strip()
                try:
                    own_str = str(r.get('%Drafted', '0')).replace('%','')
                    contest_own[pid] = float(own_str)
                except:
                    contest_own[pid] = 0.0

        # 2. Actual Results
        def parse_won(x):
            try: return float(str(x).replace('$','').replace(',',''))
            except: return 0.0

        # FIX: Safely handle missing 'Won' column by checking common alternatives
        won_col = next((c for c in ['Won', 'Winnings', 'Prize', 'Payout', 'Amount Won'] if c in user_df.columns), None)
        if won_col:
            user_df['WonNum'] = user_df[won_col].apply(parse_won)
            actual_won = user_df['WonNum'].sum()
        else:
            actual_won = 0.0
            
        fee = s_copy.entry_fee or 0.05
        actual_spent = len(user_df) * fee

        actual_exp = Counter()
        actual_scores = []
        for _, row in user_df.iterrows():
            lineup_str = str(row['Lineup'])
            pids = re.findall(r"\((\d+-\d+)\)", lineup_str)
            for pid in pids:
                actual_exp[pid] += 1
            
            score = sum(player_lookup.get(self.opt.name_key(id_to_name.get(pid, "")), 0) for pid in pids)
            actual_scores.append(score)

        # 3. Backtest Results
        backtest_exp = Counter()
        backtest_scores = []
        pl = res.pool.all_players()
        for lu in res.lineups:
            line_score = 0
            for i in lu:
                pid = getattr(pl[i], 'player_id', None)
                if pid:
                    backtest_exp[pid] += 1
                line_score += player_lookup.get(self.opt.name_key(pl[i].name), 0)
            backtest_scores.append(line_score)

        # Backtest Winnings (exact calculation based on actual results.csv)
        fee = s_copy.entry_fee or 0.05
        
        # Extract actual field points and payouts from the results file
        # We drop duplicates based on 'Rank' because the results.csv has one row per player
        try:
            # REVIEW: keep every entry row (ties share a Rank; drop_duplicates(Rank) removed them)
            entry_df = df.copy()
            entry_df['Rank'] = pd.to_numeric(entry_df['Rank'], errors='coerce')
            entry_df = entry_df[entry_df['Rank'].notna()].sort_values('Rank', kind='mergesort')
            field_points = entry_df['Points'].values.astype(float)
            n_field = len(field_points)
            field_points_asc = field_points[::-1]  # ascending for searchsorted
            
            def parse_payout(x):
                try: return float(str(x).replace('$','').replace(',',''))
                except: return 0.0
                
            # FIX: Safely handle missing 'Won' column for the field payouts
            field_won_col = next((c for c in ['Won', 'Winnings', 'Prize', 'Payout', 'Amount Won'] if c in entry_df.columns), None)
            if field_won_col:
                payouts_by_rank = entry_df[field_won_col].apply(parse_payout).values
            else:
                payouts_by_rank = np.zeros(n_field)
        except Exception:
            field_points_asc = np.array([])
            payouts_by_rank = np.array([])
            n_field = 0

        backtest_won = 0.0
        tier_owns = {"won": [], "top1": [], "top5": [], "cashed": [], "missed": []}
        
        if n_field > 0 and len(backtest_scores) > 0:
            for lu, score in zip(res.lineups, backtest_scores):
                # Calculate total ownership for this specific lineup
                total_own = sum(pl[i].ownership for i in lu) * 100
                
                idx = np.searchsorted(field_points_asc, score, side='right')
                rank = n_field - idx + 1
                pct = rank / n_field
                
                if rank <= len(payouts_by_rank):
                    prize = payouts_by_rank[rank - 1]
                    backtest_won += prize
                    is_cashed = prize > 0
                else:
                    is_cashed = False

                if rank == 1:
                    tier_owns["won"].append(total_own)
                if pct <= 0.01:
                    tier_owns["top1"].append(total_own)
                if pct <= 0.05:
                    tier_owns["top5"].append(total_own)
                
                if is_cashed:
                    tier_owns["cashed"].append(total_own)
                else:
                    tier_owns["missed"].append(total_own)

        backtest_spent = len(res.lineups) * fee

        def avg_own(lst): return sum(lst)/len(lst) if lst else 0.0
        own_analysis_text = (
            f"\n=== LINEUP OWNERSHIP ANALYSIS ===\n"
            f"1st Place ({len(tier_owns['won'])} lineups):   {avg_own(tier_owns['won']):.1f}% avg own\n"
            f"Top 1%    ({len(tier_owns['top1'])} lineups):   {avg_own(tier_owns['top1']):.1f}% avg own\n"
            f"Top 5%    ({len(tier_owns['top5'])} lineups):   {avg_own(tier_owns['top5']):.1f}% avg own\n"
            f"Cashed    ({len(tier_owns['cashed'])} lineups):   {avg_own(tier_owns['cashed']):.1f}% avg own\n"
            f"Missed    ({len(tier_owns['missed'])} lineups):   {avg_own(tier_owns['missed']):.1f}% avg own\n"
        )

        # 4. Exposure Table
        exp_table = []
        all_pids = set(actual_exp.keys()) | set(backtest_exp.keys())
        for pid in all_pids:
            name = id_to_name.get(pid, pid)
            # FIX: A pandas DataFrame cannot be evaluated as a boolean directly.
            a_pct = actual_exp[pid] / len(user_df) * 100 if len(user_df) > 0 else 0
            b_pct = backtest_exp[pid] / len(res.lineups) * 100 if res.lineups else 0
            c_pct = contest_own.get(pid, 0.0)
            exp_table.append({
                "name": name, "id": pid,
                "actual_pct": a_pct, "backtest_pct": b_pct, "contest_pct": c_pct, "diff": b_pct - a_pct
            })
        exp_table.sort(key=lambda x: abs(x["diff"]), reverse=True)

        # NEW: Calculate Ownership Tiers for Web Backtest
        actual_tier_owns = {"won": [], "top1": [], "top5": [], "cashed": [], "missed": []}
        proj_your_tier_owns = {"won": [], "top1": [], "top5": [], "cashed": [], "missed": []}
        field_tier_owns = {"won": [], "top1": [], "top5": [], "cashed": [], "missed": []}
        proj_field_tier_owns = {"won": [], "top1": [], "top5": [], "cashed": [], "missed": []}

        if n_field > 0:
            # 1. Build the ownership map from the newly generated pool
            proj_own_map = {p.name: p.ownership * 100 for p in res.pool.all_players()}

            # 2. Process User's Actual Lineups (from CSV) AND New Backtest Lineups
            for lu, score in zip(res.lineups, backtest_scores):
                y_proj_own = sum(proj_own_map.get(res.pool.all_players()[i].name, 0) for i in lu)
                
                idx = np.searchsorted(field_points_asc, score, side='right')
                rank = n_field - idx + 1
                pct = rank / n_field
                is_cashed = payouts_by_rank[rank - 1] > 0 if rank <= len(payouts_by_rank) else False

                if rank == 1: proj_your_tier_owns["won"].append(y_proj_own)
                if pct <= 0.01: proj_your_tier_owns["top1"].append(y_proj_own)
                if pct <= 0.05: proj_your_tier_owns["top5"].append(y_proj_own)
                if is_cashed: proj_your_tier_owns["cashed"].append(y_proj_own)
                else: proj_your_tier_owns["missed"].append(y_proj_own)

            # 3. Process the Field's Lineups
            field_df = df.drop_duplicates(subset=['Lineup']) if 'Lineup' in df.columns else pd.DataFrame()
            for _, f_row in field_df.iterrows():
                f_lineup_str = str(f_row['Lineup'])
                f_pids = re.findall(r"\((\d+-\d+)\)", f_lineup_str)
                if not f_pids: continue
                
                f_score = pd.to_numeric(f_row.get('Points'), errors='coerce')
                if pd.isna(f_score): continue
                
                f_total_own = sum(contest_own.get(pid, 0.0) for pid in f_pids)
                f_proj_own = sum(proj_own_map.get(id_to_name.get(pid, ""), 0.0) for pid in f_pids)
                
                f_idx = np.searchsorted(field_points_asc, f_score, side='right')
                f_rank = n_field - f_idx + 1
                f_pct = f_rank / n_field
                f_cashed = payouts_by_rank[f_rank - 1] > 0 if f_rank <= len(payouts_by_rank) else False

                if f_rank == 1: field_tier_owns["won"].append(f_total_own)
                if f_pct <= 0.01: field_tier_owns["top1"].append(f_total_own)
                if f_pct <= 0.05: field_tier_owns["top5"].append(f_total_own)
                if f_cashed: field_tier_owns["cashed"].append(f_total_own)
                else: field_tier_owns["missed"].append(f_total_own)

                if f_rank == 1: proj_field_tier_owns["won"].append(f_proj_own)
                if f_pct <= 0.01: proj_field_tier_owns["top1"].append(f_proj_own)
                if f_pct <= 0.05: proj_field_tier_owns["top5"].append(f_proj_own)
                if f_cashed: proj_field_tier_owns["cashed"].append(f_proj_own)
                else: proj_field_tier_owns["missed"].append(f_proj_own)

            # 4. Process the User's ACTUAL entered lineups.
            #    Ownership source = contest %Drafted (same as field_tier_owns).
            for (_, user_row), user_score in zip(user_df.iterrows(), actual_scores):
                u_lineup_str = str(user_row['Lineup'])
                u_pids = re.findall(r"\((\d+-\d+)\)", u_lineup_str)
                if not u_pids: continue
                u_total_own = sum(contest_own.get(pid, 0.0) for pid in u_pids)

                u_idx = np.searchsorted(field_points_asc, user_score, side='right')
                u_rank = n_field - u_idx + 1
                u_pct = u_rank / n_field
                u_cashed = payouts_by_rank[u_rank - 1] > 0 if u_rank <= len(payouts_by_rank) else False

                if u_rank == 1: actual_tier_owns["won"].append(u_total_own)
                if u_pct <= 0.01: actual_tier_owns["top1"].append(u_total_own)
                if u_pct <= 0.05: actual_tier_owns["top5"].append(u_total_own)
                if u_cashed: actual_tier_owns["cashed"].append(u_total_own)
                else: actual_tier_owns["missed"].append(u_total_own)

        def avg_own(lst): return sum(lst)/len(lst) if lst else 0.0
        
        def _all_of(d): return d["cashed"] + d["missed"]      # every lineup is in exactly one of Cashed / Missed
        _field_all_own = []                                    # contest ownership of EVERY field entry (duplicates count)
        try:
            for _ls in df["Lineup"].dropna():
                _ps = re.findall(r"\((\d+-\d+)\)", str(_ls))
                if _ps:
                    _field_all_own.append(sum(contest_own.get(_p, 0.0) for _p in _ps))
        except Exception:
            _field_all_own = _all_of(field_tier_owns)
        _W = 52
        def _own_row(label, f, a, r):
            return f"{label:<12}| {avg_own(f):>7.1f}%  | {avg_own(a):>8.1f}%  | {avg_own(r):>8.1f}%\n"
        own_comparison_text = (
            f"\n=== CHALK AUDIT: FIELD vs YOU ACTUAL vs YOU REBUILD ===\n"
            f"Field/YouActual use contest %Drafted. YouRebuild uses model projection.\n"
            f"\n"
            f"Tier        |  Field    | You Actual | You Rebuild\n"
            + "-" * _W + "\n"
            + _own_row("1st Place", field_tier_owns['won'], actual_tier_owns['won'], proj_your_tier_owns['won'])
            + _own_row("Top 1%", field_tier_owns['top1'], actual_tier_owns['top1'], proj_your_tier_owns['top1'])
            + _own_row("Top 5%", field_tier_owns['top5'], actual_tier_owns['top5'], proj_your_tier_owns['top5'])
            + _own_row("Cashed", field_tier_owns['cashed'], actual_tier_owns['cashed'], proj_your_tier_owns['cashed'])
            + _own_row("Missed", field_tier_owns['missed'], actual_tier_owns['missed'], proj_your_tier_owns['missed'])
            + "-" * _W + "\n"
            + _own_row("All lineups", _field_all_own, _all_of(actual_tier_owns), _all_of(proj_your_tier_owns))
            + f"\nAll lineups = every lineup: Field {len(_field_all_own):,} entries | You Actual "
              f"{len(_all_of(actual_tier_owns)):,} | You Rebuild {len(_all_of(proj_your_tier_owns)):,}\n"
              f"(the tier rows count each distinct field lineup once: {len(_all_of(field_tier_owns)):,} of them)\n"
        )

        # The chalk audit uses PROJECTED ownership in every column (never the contest's real %Drafted)
        try:
            own_comparison_text = self._ownership_audit_text(
                archive, res, df, user_df, id_to_name, field_points_asc, payouts_by_rank, n_field, actual_scores, backtest_scores)
        except Exception as _e:
            own_comparison_text += f"\n(projected-ownership version unavailable: {_e})\n"
        # NEW: the same audit for the lineup's PROJECTED SCORE
        try:
            proj_comparison_text = self._projection_audit_text(
                archive, res, df, user_df, id_to_name, field_points_asc, payouts_by_rank, n_field, actual_scores, backtest_scores)
        except Exception as _e:
            proj_comparison_text = f"Projected score audit unavailable: {_e}"
        return {
            "actual": {"entries": len(user_df), "spent": actual_spent, "won": actual_won, "roi": (actual_won - actual_spent) / max(actual_spent, 1), "best_score": max(actual_scores) if actual_scores else 0},
            "backtest": {"entries": len(res.lineups), "spent": backtest_spent, "won": backtest_won, "roi": (backtest_won - backtest_spent) / max(backtest_spent, 1), "best_score": max(backtest_scores) if backtest_scores else 0},
            "exposure": exp_table,
            "ownership_comparison": own_comparison_text,
            "projection_comparison": proj_comparison_text
        }
    def _ownership_audit_text(self, archive, res, df, user_df, id_to_name, field_points_asc, payouts_by_rank,
                              n_field, actual_scores, backtest_scores):
        """Backtest tab chalk audit: the nine players' PROJECTED ownership added up - never the contest's real %Drafted.
        Every column uses the same projected ownership: the rebuilt pool's, and for players the rebuilt pool dropped
        (filters, injuries) the slate file's own ownership.  The tiers come from each lineup's REAL finish; the number
        shown is the projection."""
        nk = self.opt.name_key
        pl = res.pool.all_players()
        own = {nk(p.name): float(p.ownership) * 100.0 for p in pl}
        try:
            raw = pd.read_csv(archive["path"], low_memory=False)
            raw.columns = raw.columns.str.lower().str.strip()
            cols = list(raw.columns)
            dl = self.opt.DataLoader()
            c_name, c_own = dl._find(cols, "name"), dl._find(cols, "ownership")
            if c_name and c_own:
                vals = pd.to_numeric(raw[c_own], errors="coerce")
                scale = 1.0 if (vals.max() > 1.5) else 100.0      # the slate file may hold fractions or percent points
                for n_, v_ in zip(raw[c_name], vals):
                    k = nk(str(n_))
                    if pd.notna(v_) and k not in own:
                        own[k] = float(v_) * scale
        except Exception:
            pass
        if n_field <= 0 or not own:
            return "Chalk audit unavailable (no contest data)."
        pid_own = {pid: own.get(nk(nm)) for pid, nm in id_to_name.items()}

        def new_tiers():
            return {"won": [], "top1": [], "top5": [], "cashed": [], "missed": []}

        def add(d, score, value):
            idx = np.searchsorted(field_points_asc, score, side="right")
            rank = n_field - idx + 1
            pct = rank / n_field
            cashed = payouts_by_rank[rank - 1] > 0 if rank <= len(payouts_by_rank) else False
            if rank == 1: d["won"].append(value)
            if pct <= 0.01: d["top1"].append(value)
            if pct <= 0.05: d["top5"].append(value)
            (d["cashed"] if cashed else d["missed"]).append(value)

        def from_pids(lineup_str):
            pids = re.findall(r"\((\d+-\d+)\)", str(lineup_str))
            if not pids:
                return None
            tot = 0.0
            for pid in pids:
                v = pid_own.get(pid)
                if v is None:
                    return None
                tot += v
            return tot

        F, A, R = new_tiers(), new_tiers(), new_tiers()
        skipped = {"field": 0, "actual": 0}
        F_all = []                                   # EVERY field entry (a lineup entered twice counts twice)
        if "Lineup" in df.columns and "Points" in df.columns:
            memo = {}
            for lu_str in df["Lineup"].dropna():
                if lu_str not in memo:
                    memo[lu_str] = from_pids(lu_str)
                if memo[lu_str] is not None:
                    F_all.append(memo[lu_str])
            fdf = df.drop_duplicates(subset=["Lineup"])
            for lu_str, pts in zip(fdf["Lineup"], pd.to_numeric(fdf["Points"], errors="coerce")):
                if pd.isna(pts) or not re.search(r"\(\d+-\d+\)", str(lu_str)):
                    continue
                v = memo.get(lu_str)
                if v is None:
                    skipped["field"] += 1
                    continue
                add(F, float(pts), v)
        for lu_str, score in zip(user_df["Lineup"], actual_scores):
            if not re.search(r"\(\d+-\d+\)", str(lu_str)):
                continue
            v = from_pids(lu_str)
            if v is None:
                skipped["actual"] += 1
                continue
            add(A, float(score), v)
        for lu, score in zip(res.lineups, backtest_scores):
            add(R, float(score), float(sum(pl[i].ownership for i in lu)) * 100.0)

        def cell(lst, w):
            return f"{sum(lst) / len(lst):>{w}.1f}%" if lst else f"{'-':>{w}} "

        def row(label, f, a, r):
            return f"{label:<12}| {cell(f, 7)}  | {cell(a, 8)}  | {cell(r, 8)}\n"

        def every(d):
            return d["cashed"] + d["missed"]

        W = 52
        text = (
            f"\n=== CHALK AUDIT: FIELD vs YOU ACTUAL vs YOU REBUILD ===\n"
            f"Chalk = the nine players' PROJECTED ownership added up (the model's numbers, not the contest's real %Drafted).\n"
            f"All three columns use the same projected ownership, so a difference comes from who was picked.\n"
            f"The tiers come from each lineup's real finish.\n"
            f"\n"
            f"Tier        |  Field    | You Actual | You Rebuild\n"
            + "-" * W + "\n"
            + row("1st Place", F["won"], A["won"], R["won"])
            + row("Top 1%", F["top1"], A["top1"], R["top1"])
            + row("Top 5%", F["top5"], A["top5"], R["top5"])
            + row("Cashed", F["cashed"], A["cashed"], R["cashed"])
            + row("Missed", F["missed"], A["missed"], R["missed"])
            + "-" * W + "\n"
            + row("All lineups", F_all, every(A), every(R))
            + f"\nAll lineups = every lineup: Field {len(F_all):,} entries | You Actual {len(every(A)):,} | "
              f"You Rebuild {len(every(R)):,}\n"
              f"(the tier rows count each distinct field lineup once: {len(every(F)):,} of them)\n"
        )
        if skipped["field"] or skipped["actual"]:
            text += (f"Left out for a player with no projected ownership: Field {skipped['field']:,}, "
                     f"You Actual {skipped['actual']:,}\n")
        return text

    def _projection_audit_text(self, archive, res, df, user_df, id_to_name, field_points_asc, payouts_by_rank,
                               n_field, actual_scores, backtest_scores):
        """Backtest tab: the chalk audit's tiers (1st / top 1% / top 5% / cashed / missed) for the lineup's PROJECTED score,
        i.e. the nine players' projections added up.  The tiers come from each lineup's REAL finish; the number shown is
        the projection.  Every column uses the same projections: the rebuilt pool's, and for players the rebuilt pool
        dropped (filters, injuries) the slate file's own projection."""
        nk = self.opt.name_key
        pl = res.pool.all_players()
        proj = {nk(p.name): float(p.projection) for p in pl}
        try:
            raw = pd.read_csv(archive["path"], low_memory=False)
            raw.columns = raw.columns.str.lower().str.strip()
            cols = list(raw.columns)
            dl = self.opt.DataLoader()
            c_name, c_proj = dl._find(cols, "name"), dl._find(cols, "projection")
            if c_name and c_proj:
                for n_, v_ in zip(raw[c_name], pd.to_numeric(raw[c_proj], errors="coerce")):
                    k = nk(str(n_))
                    if pd.notna(v_) and k not in proj:
                        proj[k] = float(v_)
        except Exception:
            pass
        if n_field <= 0 or not proj:
            return "Projected score audit unavailable (no contest data)."
        pid_proj = {pid: proj.get(nk(nm)) for pid, nm in id_to_name.items()}

        def new_tiers():
            return {"won": [], "top1": [], "top5": [], "cashed": [], "missed": []}

        def add(d, score, value):
            idx = np.searchsorted(field_points_asc, score, side="right")
            rank = n_field - idx + 1
            pct = rank / n_field
            cashed = payouts_by_rank[rank - 1] > 0 if rank <= len(payouts_by_rank) else False
            if rank == 1: d["won"].append(value)
            if pct <= 0.01: d["top1"].append(value)
            if pct <= 0.05: d["top5"].append(value)
            (d["cashed"] if cashed else d["missed"]).append(value)

        def from_pids(lineup_str):
            pids = re.findall(r"\((\d+-\d+)\)", str(lineup_str))
            if not pids:
                return None
            tot = 0.0
            for pid in pids:
                v = pid_proj.get(pid)
                if v is None:
                    return None
                tot += v
            return tot

        F, A, R = new_tiers(), new_tiers(), new_tiers()
        skipped = {"field": 0, "actual": 0}
        F_all = []                                   # EVERY field entry (a lineup entered twice counts twice)
        if "Lineup" in df.columns and "Points" in df.columns:
            memo = {}
            for lu_str in df["Lineup"].dropna():
                if lu_str not in memo:
                    memo[lu_str] = from_pids(lu_str)
                if memo[lu_str] is not None:
                    F_all.append(memo[lu_str])
            fdf = df.drop_duplicates(subset=["Lineup"])
            for lu_str, pts in zip(fdf["Lineup"], pd.to_numeric(fdf["Points"], errors="coerce")):
                if pd.isna(pts) or not re.search(r"\(\d+-\d+\)", str(lu_str)):
                    continue
                v = memo.get(lu_str)
                if v is None:
                    skipped["field"] += 1
                    continue
                add(F, float(pts), v)
        for lu_str, score in zip(user_df["Lineup"], actual_scores):
            if not re.search(r"\(\d+-\d+\)", str(lu_str)):
                continue
            v = from_pids(lu_str)
            if v is None:
                skipped["actual"] += 1
                continue
            add(A, float(score), v)
        for lu, score in zip(res.lineups, backtest_scores):
            add(R, float(score), float(sum(pl[i].projection for i in lu)))

        def cell(lst, w):
            return f"{sum(lst) / len(lst):>{w}.1f} " if lst else f"{'-':>{w}} "

        def row(label, f, a, r):
            return f"{label:<12}| {cell(f, 7)}  | {cell(a, 8)}  | {cell(r, 8)}\n"

        def every(d):
            return d["cashed"] + d["missed"]

        W = 52
        text = (
            f"\n=== PROJECTED SCORE AUDIT: FIELD vs YOU ACTUAL vs YOU REBUILD ===\n"
            f"Projected score = the nine players' projections added up. All three columns use the same projections,\n"
            f"so a difference comes from who was picked. The tiers come from each lineup's real finish.\n"
            f"\n"
            f"Tier        |  Field    | You Actual | You Rebuild\n"
            + "-" * W + "\n"
            + row("1st Place", F["won"], A["won"], R["won"])
            + row("Top 1%", F["top1"], A["top1"], R["top1"])
            + row("Top 5%", F["top5"], A["top5"], R["top5"])
            + row("Cashed", F["cashed"], A["cashed"], R["cashed"])
            + row("Missed", F["missed"], A["missed"], R["missed"])
            + "-" * W + "\n"
            + row("All lineups", F_all, every(A), every(R))
            + f"\nAll lineups = every lineup: Field {len(F_all):,} entries | You Actual {len(every(A)):,} | "
              f"You Rebuild {len(every(R)):,}\n"
              f"(the tier rows count each distinct field lineup once: {len(every(F)):,} of them)\n"
        )
        if skipped["field"] or skipped["actual"]:
            text += (f"Left out for a player with no projection: Field {skipped['field']:,}, "
                     f"You Actual {skipped['actual']:,}\n")
        return text

    def run_backtest(self, filename, data):
        # Save the uploaded results file
        name = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(filename or "results.csv"))[:90]
        path = os.path.join(UPLOADS, name)
        with open(path, "wb") as f: f.write(data)
        
        if not self.results or len(self.results.lineups) == 0:
            self.backtest_report = "Error: You must optimize and generate lineups first before backtesting!"
            return self.backtest_report

        try:
            results_df = self.opt.read_results_csv(path)
            results_df.columns = [str(c).strip() for c in results_df.columns]
            if 'Player' not in results_df.columns or 'FPTS' not in results_df.columns:
                self.backtest_report = "Error: Results file needs 'Player' and 'FPTS' columns."
                return self.backtest_report

            player_df = results_df[['Player', 'FPTS']].dropna()
            player_lookup = {
                self.opt.name_key(k): float(v)
                for k, v in zip(player_df['Player'], pd.to_numeric(player_df['FPTS'], errors='coerce'))
                if pd.notna(v)
            }

            _pool_keys = {self.opt.name_key(p.name) for p in self.results.pool.all_players()}
            _hits = len(_pool_keys & set(player_lookup))
            if _hits == 0:
                self.backtest_report = "Error: none of the pool players matched names in the results file."
                return self.backtest_report

            scored_lineups = []
            players = self.results.pool.all_players()
            for index, lineup in enumerate(self.results.lineups):
                total_actual_points = 0
                for player_idx in lineup:
                    total_actual_points += player_lookup.get(self.opt.name_key(players[player_idx].name), 0.0)
                scored_lineups.append(total_actual_points)

            # Learning
            slate_id = os.path.basename(path)
            learning = self.opt.ContestLearningEngine(self.settings.contest_type)
            learning.remove_slate(slate_id)
            ranked_lineups = sorted(zip(self.results.lineups, scored_lineups), key=lambda x: x[1], reverse=True)
            for lineup, total_actual_points in ranked_lineups[:30]:
                ownership_sum = sum(players[i].ownership * 100 for i in lineup)
                salary_used = sum(players[i].salary for i in lineup)
                stud_count = sum(1 for i in lineup if players[i].salary >= 9000)
                value_count = sum(1 for i in lineup if players[i].salary <= 5000)
                team_counts = Counter(players[i].team for i in lineup)
                max_team_stack = max(team_counts.values())
                game_totals = [players[i].total for i in lineup if players[i].total]
                avg_game_total = np.mean(game_totals) if game_totals else 0
                
                learning.save_profile(
                    self.opt.HistoricalContestProfile(
                        slate_id=slate_id, salary_used=salary_used, ownership_sum=ownership_sum,
                        stud_count=stud_count, value_count=value_count, max_team_stack=max_team_stack,
                        avg_game_total=avg_game_total, lineup_score=total_actual_points
                    )
                )

            top_contest_score = results_df['Points'].max() if 'Points' in results_df.columns else "n/a"

            cal_df, cal_info = self.opt.calibration_rows(self.results.pool, player_lookup, slate_id)
            cal_log = self.opt.CalibrationLog()
            if len(cal_df): cal_log.save(cal_df, slate_id)

            cal_text = self.opt.calibration_report(
                cal_df, f"THIS SLATE ({cal_info['active']} active matched, {cal_info['dnp']} DNP, {cal_info['unmatched']} not in results)"
            )
            cal_all = cal_log.load()
            if cal_all["slate_id"].nunique() > 1:
                cal_text += "\n\n" + self.opt.calibration_report(cal_all, "ALL SAVED SLATES")

            own_text = ""
            try:
                own_info = self.opt.GBOwnershipModel().save_slate(self.results.pool, self.opt.parse_drafted(results_df), slate_id, len(self.settings.slots()))
                if own_info.get("saved"): own_text += f"Ownership data saved: {own_info['saved']} players\n"
            except Exception as e: own_text += f"Ownership data not saved: {e}\n"

            try:
                _by_id, _by_name = self.opt.results_player_scores(results_df)
                _pi = self.opt.ProjectionModel().save_slate(
                    self.results.pool, _by_id, _by_name, slate_id,
                    self.opt.load_cached_logs(self.settings.nba_cache_dir), len(self.settings.slots())
                )
                if _pi.get("saved"): own_text += f"Projection data saved: {_pi['saved']} players\n"
            except Exception as e: own_text += f"Projection data not saved: {e}\n"

            # Stats
            _ids = [m.group(1) for m in (self.opt._PID_RE.search(str(x)) for x in player_df['Player']) if m]
            self.opt.SlateArchive().attach_results(self.opt.SlateArchive.fd_slate_id(_ids), path)
            _st = self.opt.contest_rank_stats(results_df, scored_lineups)
            
            # Prize Simulation
            prize_text = ""
            try:
                fee = float(self.settings.entry_fee or 0)
                payout_path = self.settings.payout_file or ""
                prizes = None
                if getattr(self.settings, "payout_tiers_text", "") and fee > 0:
                    entries = int(pd.to_numeric(results_df["Points"], errors="coerce").notna().sum())
                    t = self.opt.PayoutTable(self.settings.payout_tiers_text, entries, fee)
                    prizes = self.opt.contest_prize_stats(results_df, scored_lineups, t, fee)
                elif payout_path and os.path.exists(payout_path) and fee > 0:
                    from payouts import PayoutTable as ExtTable
                    entries = int(pd.to_numeric(results_df["Points"], errors="coerce").notna().sum())
                    t = ExtTable.from_file(payout_path, entries, fee)
                    prizes = self.opt.contest_prize_stats(results_df, scored_lineups, t, fee)
                
                if prizes:
                    prize_text = (
                        f"\n=== PRIZE SIMULATION ===\n"
                        f"Contest: {prizes['entries']:,} entries @ ${prizes['fee']:.2f} = ${prizes['entries']*prizes['fee']:,.0f} prize pool\n"
                        f"You submitted {prizes['n_submitted']} entries = ${prizes['total_spent']:,.2f}\n"
                        f"Total won: ${prizes['total_won']:,.2f} (best single lineup: ${prizes['best_prize']:,.2f} at rank {prizes['best_rank']})\n"
                        f"Cashed: {prizes['cashing']}/{prizes['n_submitted']}\n"
                        f"Net: {prizes['net']:+,.2f} | ROI: {prizes['roi']*100:+.1f}%\n"
                    )
            except Exception as e: prize_text = f"Prize simulation failed: {e}\n"

            # Field Analysis
            field_text = ""
            try:
                if "Lineup" in results_df.columns and "Points" in results_df.columns:
                    proj_lookup = {str(p.player_id): p.projection for p in self.results.pool.all_players() if getattr(p, "player_id", None)}
                    entries = results_df[["Points", "Lineup"]].dropna(subset=["Lineup"]).copy()
                    entries["Rank"] = results_df.loc[entries.index, "Rank"].fillna(999999) if "Rank" in results_df.columns else entries["Points"].rank(ascending=False, method="min")
                    total_entries = len(entries)
                    cash_cutoff = total_entries * 0.42
                    if getattr(self.settings, "payout_tiers_text", "") and self.settings.contest_entries > 0:
                        try:
                            t = self.opt.PayoutTable(self.settings.payout_tiers_text, self.settings.contest_entries, self.settings.entry_fee)
                            cash_cutoff = min(t.ends[-1], total_entries)
                        except Exception: pass

                    c15_l = c18_l = c15_c = c18_c = c15_p = c18_p = c15_t = c18_t = 0
                    for _, row in entries.iterrows():
                        lineup_str = str(row["Lineup"])
                        player_ids = re.findall(r"\((\d+(?:-\d+)?)\)", lineup_str) or re.findall(r"\b(\d{5,}(?:-\d+)?)\b", lineup_str)
                        has_15 = has_18 = False
                        num_15 = num_18 = 0
                        for pid in player_ids:
                            proj = proj_lookup.get(pid) or proj_lookup.get(pid.split("-")[-1])
                            if proj is not None:
                                if proj < 15.0: has_15 = True; num_15 += 1
                                if proj < 18.0: has_18 = True; num_18 += 1
                        is_cashed = row["Rank"] <= cash_cutoff
                        if has_15: c15_l += 1
                        if has_18: c18_l += 1
                        c15_t += num_15; c18_t += num_18
                        if is_cashed:
                            if has_15: c15_c += 1
                            if has_18: c18_c += 1
                            c15_p += num_15; c18_p += num_18

                    field_text = (
                        f"\n--- FIELD 'CHEAP PLAYER' ANALYSIS (Cash Line: Top {cash_cutoff:,.0f} of {total_entries:,}) ---\n"
                        f"PLAYERS < 15 FPTS:\n  Lineups with at least one: {c15_l:,} ({c15_l/max(total_entries,1):.1%} of field)\n"
                        f"  Those that cashed: {c15_c:,} ({c15_c/max(c15_l,1):.1%})\n"
                        f"  Total <15 players in cashed lineups: {c15_p:,}\n\n"
                        f"PLAYERS < 18 FPTS:\n  Lineups with at least one: {c18_l:,} ({c18_l/max(total_entries,1):.1%} of field)\n"
                        f"  Those that cashed: {c18_c:,} ({c18_c/max(c18_l,1):.1%})\n"
                        f"  Total <18 players in cashed lineups: {c18_p:,}\n"
                    )
            except Exception as e: field_text = f"Field analysis failed: {e}\n"

            report = (
                f"=== HISTORICAL PERFORMANCE DASHBOARD ===\n"
                f"Top Entry Score in This Contest: {top_contest_score} pts\n"
                f"Your Best Lineup Realized Score: {round(max(scored_lineups), 2)} pts\n"
                f"Your Average Lineup Score: {round(sum(scored_lineups)/len(scored_lineups), 2)} pts\n\n"
            )
            if _st:
                report += f"Best lineup would have finished {_st['best_rank']} of {_st['field']:,} (top {_st['best_pct']:.2%}); lineups in top 1%/5%/20%: {_st['top1']}/{_st['top5']}/{_st['top20']}\n"
            
            report += prize_text + field_text + "\n" + cal_text + "\n\n" + own_text   # REVIEW: own_analysis_text was undefined here
            self.backtest_report = report
            
        except Exception as e:
            self.backtest_report = f"Failed to parse backtest: {str(e)}\n{traceback.format_exc()}"
            
        return self.backtest_report

    def addresses(self):
        out, ts_ips = [], []
        # Try Tailscale CLI first (but safely)
        for exe in ("tailscale", r"C:\Program Files\Tailscale\tailscale.exe"):
            try:
                r = subprocess.run(
                    [exe, "ip", "-4"],
                    capture_output=True, text=True, timeout=2,
                    creationflags=subprocess.CREATE_NO_WINDOW  # Prevents conhost.exe from spawning!
                )
                ts_ips = [ip for ip in r.stdout.split() if ip.startswith("100.")]
                if ts_ips: break
            except Exception:
                continue
        for ip in ts_ips: out.append(("Tailscale", ip))
        # Fallback: local IP
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("10.255.255.255", 1))
            out.append(("home wifi", s.getsockname()[0]))
            s.close()
        except Exception:
            pass
        return out

    def url_hint(self):
        a = self.addresses()
        host = a[0][1] if a else "127.0.0.1"
        return f"http://{host}:{self.port}/?k={self.key}"

def make_handler(app):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def _q(self): return urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        def _authed(self):
            def same(a, b): return secrets.compare_digest(str(a).encode(), str(b).encode())
            if same(self._q().get("k", [""])[0], app.key): return True
            for part in (self.headers.get("Cookie") or "").split(";"):
                if same(part.strip(), f"dfs_k={app.key}"): return True
            return False
        def _send(self, body, ctype="application/json", code=200, cookie=False):
            b = body.encode("utf-8") if isinstance(body, str) else body
            try:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(b)))
                self.send_header("Cache-Control", "no-store")
                if cookie: self.send_header("Set-Cookie", f"dfs_k={app.key}; Path=/; Max-Age=31536000; SameSite=Lax; HttpOnly")
                self.end_headers()
                self.wfile.write(b)
            except (ConnectionResetError, BrokenPipeError):
                pass # Ignore if the phone dropped the connection
        def _err(self, msg, code=400): self._send(jdump({"error": str(msg)}), code=code)
        def _body(self):
            n = int(self.headers.get("Content-Length", 0) or 0)
            if n > MAX_UPLOAD: raise ValueError("file too large")
            return self.rfile.read(n) if n else b""

        def do_GET(self):
            path = urllib.parse.urlparse(self.path).path
            if path in ("/icon-192.png", "/icon-512.png", "/apple-touch-icon.png"):
                size = 512 if "512" in path else (180 if "apple" in path else 192)
                return self._send(make_png(size), "image/png")
            if path == "/sw.js": return self._send("self.addEventListener('fetch',()=>{});", "application/javascript")
            if not self._authed(): return self._send("forbidden", "text/plain", 403)
            try:
                if path == "/": return self._send(PAGE.replace("__KEY__", app.key), "text/html; charset=utf-8", cookie=True)
                if path == "/manifest.json":
                    return self._send(jdump(dict(name="NBA DFS V2", short_name="DFS V2", display="standalone", start_url=f"/?k={app.key}", background_color="#0e0e10", theme_color="#0a84ff", icons=[dict(src="/icon-192.png", sizes="192x192", type="image/png"), dict(src="/icon-512.png", sizes="512x512", type="image/png")])), "application/manifest+json")
                
                routes = {"/api/state": app.state_json, "/api/log": app.log_json, "/api/lineups": lambda: app.lineups_json(self._q()), "/api/exposure": lambda: app.exposure_json(self._q()),
                          "/api/pool": app.pool_json, "/api/player_curve": lambda: app.player_curve_json(self._q()), "/api/games": app.games_json, "/api/news": app.news_json, "/api/report": app.report_json,
                          "/api/swap/state": app.swap_state, "/api/news_preview/state": app.news_preview_state, "/api/backtest/archives": lambda: {"archives": app.list_archives()},
                          "/api/backtest/state": lambda: app.bt_state, "/api/presets": app.get_presets,
                          "/api/payout_presets": app.payout_presets_json}
                if path in routes: return self._send(jdump(routes[path]()))
                if path.startswith("/api/bt2/"):
                    import backtest_v2
                    return self._send(jdump(backtest_v2.handle_get(app, path, self._q())))
                if path == "/api/props":
                    import web_extras
                    return self._send(jdump(dict(view=web_extras.props_view(app), status=web_extras.props_status())))
                if path.startswith("/api/learning/"):
                    import learning_report
                    q = self._q()
                    if path == "/api/learning/slates": return self._send(jdump(learning_report.list_slates()))
                    if path == "/api/learning/size_tables":
                        import size_tables
                        return self._send(jdump(size_tables.get(HERE, bool(getattr(app.settings, 'own_correct', False)))))
                    if path == "/api/learning/report":
                        return self._send(jdump(learning_report.report(q.get("slate", [""])[0], q.get("source", ["entered"])[0])))
                    return self._err("not found", 404)
                if path == "/api/roi":                       # 12/5: ROI tab (roi_report.py; cached, rebuilt on import)
                    import roi_report
                    return self._send(jdump(roi_report.get(HERE)))
                if path == "/api/last_contest":
                    import contest_review
                    return self._send(jdump(contest_review.latest()))
                if path == "/api/buildcheck":
                    import build_check
                    return self._send(jdump(build_check.api(app, self._q())))
                if path == "/api/field":
                    import field_view
                    return self._send(jdump(field_view.api(app, self._q())))
                if path == "/api/toplineups":
                    import top_lineups
                    return self._send(jdump(top_lineups.api(app, self._q())))
                if path in ("/api/tonight", "/api/autotune", "/api/compare"):
                    import web_extras
                    q = self._q()
                    if path == "/api/tonight": return self._send(jdump(web_extras.tonight(app, q.get("lock", [""])[0])))
                    if path == "/api/autotune": return self._send(jdump(web_extras.autotune_panel(app)))
                    return self._send(jdump(web_extras.compare_builds(q.get("old", [None])[0], q.get("new", [None])[0])))
                
                if path in ("/api/export.csv", "/api/swap/export.csv"):
                    q = self._q()
                    if path == "/api/export.csv":
                        tpl = q.get("template", [None])[0]
                        data = app.export_csv(tpl)
                    else:
                        data = app.swap_export()
                        
                    self.send_response(200)
                    self.send_header("Content-Type", "text/csv")
                    self.send_header("Content-Disposition", f'attachment; filename="{path.split("/")[-1]}"')
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    try:
                        self.wfile.write(data)
                    except (ConnectionResetError, BrokenPipeError):
                        pass
                    return
                return self._err("not found", 404)
            except Exception as e:
                try:
                    return self._err(e, 500)
                except (ConnectionResetError, BrokenPipeError):
                    pass

        def do_POST(self):
            if not self._authed(): return self._send("forbidden", "text/plain", 403)
            path = urllib.parse.urlparse(self.path).path
            try:
                raw = self._body()
                if path == "/api/upload":
                    q = self._q()
                    ok, msg = app.save_upload(q.get("kind", ["slate"])[0], q.get("name", ["upload.csv"])[0], raw)
                    return self._send(jdump(dict(ok=ok, message=msg)))
                if path == "/api/swap/upload":
                    q = self._q()
                    return self._send(jdump(dict(ok=True, message=app.swap_upload(q.get("name", ["entries.csv"])[0], raw))))
                if path == "/api/backtest":
                    q = self._q()
                    return self._send(jdump(dict(ok=True, message=app.run_backtest(q.get("name", ["results.csv"])[0], raw))))
                
                d = json.loads(raw.decode("utf-8")) if raw else {}
                if path == "/api/presets/save":
                    ok, msg = app.save_preset(d.get("name"), d.get("settings"))
                    return self._send(jdump(dict(ok=ok, message=msg)))
                if path.startswith("/api/bt2/"):
                    import backtest_v2
                    return self._send(jdump(backtest_v2.handle_post(app, path, d)))
                if path == "/api/backtest/run":
                    if d.get("settings"):
                        errs = app.apply_settings(d["settings"])
                        if errs:
                            return self._send(jdump(dict(ok=False, message="settings: " + "; ".join(errs))))
                    ok, msg = app.start_archive_backtest(d.get("slate_id"), mode=d.get("mode", "rebuild"))
                    return self._send(jdump(dict(ok=ok, message=msg)))
                if path == "/api/settings":
                    errs = app.apply_settings(d)
                    return self._send(jdump(dict(ok=not errs, message="; ".join(errs) or "saved")))
                if path == "/api/select":   # REVIEW: this route was missing; the dropdowns call it
                    ok, msg = app.select_file(d.get("kind"), d.get("path"))
                    return self._send(jdump(dict(ok=ok, message=msg)))
                if path == "/api/pool_include":
                    from nba_news import name_key as _nk
                    nm = str(d.get("name") or "").strip()
                    if not nm:
                        return self._send(jdump(dict(ok=False, message="no player name")))
                    tk = _nk(nm)
                    cur = [n for n in (app.settings.pool_include or []) if _nk(n) != tk]
                    if d.get("on"): cur.append(nm)
                    app.settings.pool_include = cur
                    app.save_prefs()
                    try: app.load_preview()
                    except Exception: pass
                    msg = (f"{nm} is in your pool from your next build (ownership for the slate re-estimates a little)" if d.get("on")
                           else f"{nm} is out of your pool again from your next build")
                    return self._send(jdump(dict(ok=True, message=msg)))
                if path == "/api/minexp":   # 11/30: Top Lineups - L25 + S35 player minimums from the last build
                    import top_lineups
                    if d.get("action") == "set" and app.running:
                        return self._send(jdump(dict(ok=False, message="A build or swap is running - wait until it finishes.")))
                    try:
                        return self._send(jdump(top_lineups.minexp_api(app, d)))
                    except Exception as e:
                        return self._send(jdump(dict(ok=False, message=f"{type(e).__name__}: {e}")))
                if path == "/api/limits":
                    name = d.get("name")
                    if name:
                        min_v = float(d.get("min", 0))
                        max_v = d.get("max")
                        app.settings.player_limits[name] = [min_v, float(max_v) if max_v else None]
                        app.save_prefs()
                    return self._send(jdump(dict(ok=True)))
                if path == "/api/reset_limits":
                    app.settings.player_limits.clear()
                    app.save_prefs()
                    return self._send(jdump(dict(ok=True, message="All limits reset")))                    
                if path == "/api/props/refresh":
                    import web_extras
                    ok, msg = web_extras.props_refresh(app)
                    return self._send(jdump(dict(ok=ok, message=msg)))
                if path == "/api/eta":
                    import web_extras
                    cur = {k: getattr(app.settings, k, None) for k in ("sims", "field_size", "lineups", "sim_engine", "use_gpu", "use_full_contest_field")}
                    cur.update({k: v for k, v in (d.get("settings") or {}).items() if k in cur and v is not None})
                    return self._send(jdump(web_extras.estimate_build(cur, d.get("lock", ""), app.tuning)))
                if path == "/api/run":
                    if d.get("settings"): app.apply_settings(d["settings"])
                    ok, msg = app.start_run()
                    return self._send(jdump(dict(ok=ok, message=msg)))
                if path == "/api/stop":
                    return self._send(jdump(dict(ok=True, message=app.stop_run())))
                if path == "/api/override":
                    if d.get("clear_all"):            # 11/30: News-tab "Clear all manual overrides"
                        n = len(app.settings.news_overrides)
                        app.settings.news_overrides.clear()
                        app.save_prefs()
                        try: app.load_preview()
                        except Exception: pass
                        try:
                            if app.news_snap is not None: app.monitor.set_baseline(app.news_snap, app.settings.news_overrides)
                        except Exception: pass
                        return self._send(jdump(dict(ok=True, message=f"Cleared {n} manual override(s) - the news feed decides who plays again")))
                    if d.get("clear") and d.get("name"):
                        from nba_news import name_key as _nk
                        _tk = _nk(d["name"])
                        for _k in [k for k in list(app.settings.news_overrides) if _nk(k) == _tk]:
                            app.clear_override(_k)
                        try: app.load_preview()
                        except Exception: pass
                        msg = f"{d['name']}: override cleared - back in your next build (unless the news feed has them out)"
                    elif d.get("text"): msg = app.monitor.apply_manual_text(d["text"]); app.save_prefs()
                    else: app.set_override(d["name"], d["prob"]); msg = f"{d['name']} set to {float(d['prob']):.0%}"
                    return self._send(jdump(dict(ok=True, message=msg)))
                if path == "/api/monitor":
                    return self._send(jdump(dict(ok=True, message=app.monitor_control(d))))
                if path == "/api/news/fetch":
                    return self._send(jdump(dict(ok=True, message=app.fetch_news())))
                if path == "/api/news_preview":
                    ok, msg = app.news_preview_start()
                    return self._send(jdump(dict(ok=ok, message=msg)))
                if path == "/api/inhouse":     # 12/7: Players page - make tonight's in-house projections
                    ok, msg = app.make_inhouse()
                    return self._send(jdump(dict(ok=ok, message=msg)))
                if path == "/api/swap/plan":
                    ok, msg = app.swap_plan(d)
                    return self._send(jdump(dict(ok=ok, message=msg)))
                if path == "/api/refresh_dff":
                    ok, msg = app.refresh_dff_projections()
                    return self._send(jdump(dict(ok=ok, message=msg)))
                if path == "/api/sync_template":
                    ok, msg = app.sync_downloads_template()
                    return self._send(jdump(dict(ok=ok, message=msg)))
                if path == "/api/sync_entries":
                    ok, msg = app.sync_entries_template()
                    return self._send(jdump(dict(ok=ok, message=msg)))                    
                if path == "/api/load_latest_archive":
                    ok, msg = app.load_latest_archive()
                    return self._send(jdump(dict(ok=ok, message=msg)))
                if path == "/api/sync_swap_entries":
                    ok, msg = app.sync_swap_entries()
                    return self._send(jdump(dict(ok=ok, message=msg)))
                if path == "/api/tune":
                    ok, msg = app.start_tuning()
                    return self._send(jdump(dict(ok=ok, message=msg)))
                if path == "/api/tune/pause":
                    app.pause_requested = True
                    return self._send(jdump(dict(ok=True, message="Pausing after current trial...")))
                if path == "/api/tune/resume":
                    app.tune_paused = False
                    app.tuning = True          # FIX: distinguish resume from stop
                    return self._send(jdump(dict(ok=True, message="Resuming Auto-Tune...")))
                if path == "/api/tune/stop":
                    app.tuning = False
                    app.tune_paused = False
                    app.pause_requested = False
                    return self._send(jdump(dict(ok=True, message="Stopping Auto-Tune...")))
                return self._err("not found", 404)
                
            except Exception as e:
                try:
                    return self._err(e, 500)
                except (ConnectionResetError, BrokenPipeError):
                    pass
    return H

def serve(app, host="0.0.0.0"):
    httpd = ThreadingHTTPServer((host, app.port), make_handler(app))
    return httpd

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes"><meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="theme-color" content="#0e0e10"><title>NBA DFS</title>
<link rel="manifest" href="/manifest.json?k=__KEY__"><link rel="apple-touch-icon" href="/apple-touch-icon.png">
<style>
:root{--bg:#0e0e10;--card:#1a1a1e;--line:#2a2a30;--tx:#f2f2f5;--mu:#9a9aa5;--ac:#ff8a2b;--bad:#ff453a;--ok:#30d158;--warn:#ffb340}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:15px -apple-system,Segoe UI,Roboto,sans-serif;padding-top:env(safe-area-inset-top);padding-bottom:calc(64px + env(safe-area-inset-bottom))}
header{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 14px}
h1{font-size:16px;margin:0;display:flex;justify-content:space-between;align-items:center}
.sub{color:var(--mu);font-size:12px;margin-top:3px}
.bar{height:5px;background:var(--line);border-radius:3px;margin-top:6px;overflow:hidden}.bar i{display:block;height:100%;background:var(--ac);width:0}
#banner{display:none;background:var(--bad);color:#fff;padding:10px 14px;font-weight:600}
nav{position:fixed;bottom:0;left:0;right:0;background:#151518;border-top:1px solid var(--line);display:flex;padding-bottom:env(safe-area-inset-bottom);z-index:9;overflow-x:auto}
nav button{flex:1;min-width:60px;background:none;border:0;color:var(--mu);padding:11px 0 9px;font-size:12px}
nav button.on{color:var(--ac);font-weight:700}
.tab{display:none;padding:10px}.tab.on{display:block}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px;margin-bottom:10px}
.row{display:flex;gap:8px;align-items:center;justify-content:space-between;margin:6px 0}
.mu{color:var(--mu);font-size:12px}.b{font-weight:600}
button.p,button.s,button.d{border:0;border-radius:10px;padding:12px 14px;font-size:15px;font-weight:600;color:#fff}
button.p{background:var(--ac);color:#111}button.s{background:#34343c}button.d{background:var(--bad)}
.full{width:100%}.two{display:flex;gap:8px}.two>*{flex:1}
input,select{width:100%;background:#0b0b0d;color:var(--tx);border:1px solid var(--line);border-radius:9px;padding:10px;font-size:15px}
input[type=checkbox]{width:22px;height:22px}
table{width:100%;border-collapse:collapse;font-size:13px}th,td{padding:7px 5px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{color:var(--mu);font-weight:600;position:sticky;top:0;background:var(--bg)}
.scroll{overflow-x:auto}
summary{cursor:pointer;list-style:none;font-weight:600}summary::-webkit-details-marker{display:none}
summary::before{content:'\25B8  ';color:var(--mu)}details[open]>summary::before{content:'\25BE  '}
table.pooltb td:first-child,table.pooltb th:first-child{position:sticky;left:0;background:var(--card);z-index:1}
table.pooltb th:first-child{background:var(--bg);z-index:2}
.pname{text-decoration:underline dotted;text-underline-offset:3px;cursor:pointer}
.pcv{position:fixed;inset:0;z-index:60;background:rgba(0,0,0,.62);display:none;align-items:flex-start;justify-content:center;padding:calc(10px + env(safe-area-inset-top)) 8px calc(84px + env(safe-area-inset-bottom));overflow-y:auto}
button.pcvx{position:fixed;left:50%;transform:translateX(-50%);bottom:calc(14px + env(safe-area-inset-bottom));width:min(560px,calc(100% - 16px));z-index:61;font-size:16px;padding:14px;box-shadow:0 2px 12px rgba(0,0,0,.6)}
.pcvbox{width:100%;max-width:560px;margin:0;--cv1:#338ced;--cv2:#e76624}
.pcvh{display:flex;justify-content:space-between;align-items:flex-start;gap:8px;margin-bottom:6px}
.pcvr{min-height:34px;margin:4px 2px;font-size:12px;line-height:1.35}
table.pcvt{font-size:12px;width:100%;margin-top:6px}table.pcvt td,table.pcvt th{padding:4px 3px}
.cvsw{display:inline-block;width:10px;height:10px;border-radius:2px;vertical-align:-1px;margin-right:4px}
.lim{width:44px;padding:3px 2px;font-size:12px;text-align:center;background:#000;border:1px solid #444}
tr.hasl td:first-child{box-shadow:inset 3px 0 0 var(--ac)}
.rtag{display:none;color:var(--warn);font-size:11px}
.gchip{display:inline-block;padding:2px 8px;border-radius:8px;font-size:11px;background:#2a2a30;color:var(--mu)}
.gchip.out{background:#3a1c1a;color:var(--bad)}.gchip.low{background:#3a2e12;color:var(--warn)}.gchip.add{background:#12331f;color:var(--ok,#4ade80)}
@media(max-width:600px){table.pooltb{font-size:12px}table.pooltb th,table.pooltb td{padding:6px 3px}table.pooltb td:first-child{white-space:normal;min-width:96px;max-width:116px;line-height:1.25}table.pooltb .c-play{display:none}.rtag{display:inline}.lim{width:38px}}
.pl{display:flex;justify-content:space-between;padding:5px 0;border-bottom:1px solid var(--line);font-size:14px}.pl:last-child{border:0}
.sl{color:var(--mu);width:38px;display:inline-block}.risk{color:var(--warn)}.neg{color:var(--bad)}.pos{color:var(--ok)}
pre{white-space:pre-wrap;font-size:11px;color:var(--mu);max-height:350px;overflow:auto;margin:0;font-family:monospace}
.al{border-left:4px solid var(--bad)}.al.up{border-left-color:var(--ok)}.al.dn{border-left-color:var(--warn)}
.fld{margin-bottom:9px}.fld label{display:block;margin-bottom:3px;color:var(--mu);font-size:12px}
.chk{display:flex;justify-content:space-between;align-items:center;margin:12px 0;font-size:14px}
/* Toggle Switch CSS */
.buildbar{position:sticky;bottom:calc(46px + env(safe-area-inset-bottom));z-index:4;background:var(--bg);padding:8px 0 6px;margin-bottom:10px}
.buildbar #runb{padding:15px;font-size:16px}
details.fg{border-top:1px solid #333;padding:10px 0 4px}details.fg>summary{font-size:13px;color:var(--tx);margin-bottom:6px}
details.fg2{margin:8px 0 4px;padding:8px;background:#141417;border-radius:8px}
.fgc{font-weight:400;margin-left:6px}
.ck{display:flex;gap:8px}.ck>span:first-child{width:20px;flex-shrink:0}
details.tlx{border-top:1px solid var(--line);padding:9px 0 3px}details.tlx>summary{font-size:14px}
table.btt th{font-size:11px}table.btt td:first-child,table.btt th:first-child{position:sticky;left:0;background:var(--card);z-index:1}
table.btt td:first-child{white-space:normal;min-width:112px;max-width:150px;line-height:1.25}
table.btt tr.up td:first-child{box-shadow:inset 3px 0 0 var(--ok)}table.btt tr.dn td:first-child{box-shadow:inset 3px 0 0 var(--bad)}table.btt tr.eq td:first-child{box-shadow:inset 3px 0 0 #555}
table.btt tr.base td,table.btt tr.base td:first-child{background:#202026}table.btt tr.r{cursor:pointer}
.btk{font-weight:700}.btd{display:block;color:var(--mu);font-size:11px;font-weight:400}.btr{display:block;color:var(--mu);font-size:10px;font-weight:400}
.btg{font-size:10px;color:var(--mu);margin-left:2px}table.btt tr.det td{background:#141417;white-space:normal;text-align:left;position:static;padding:0}
.btdg{position:sticky;left:0;width:min(560px,calc(100vw - 60px));padding:8px;display:grid;grid-template-columns:repeat(auto-fill,minmax(118px,1fr));gap:6px 12px;font-size:12px}
.btdg span{display:block;color:var(--mu);font-size:10px}
.hero{display:flex;gap:8px;margin:8px 0 6px}.hero>div{flex:1;background:#0b0b0d;border:1px solid var(--line);border-radius:10px;padding:8px}
.hero .v{font-size:22px;font-weight:700}.hero .l{font-size:11px;color:var(--mu)}
.chip{display:inline-block;font-size:11px;padding:2px 8px;border-radius:8px;margin:2px 4px 2px 0}.c-up{background:#12331f;color:var(--ok)}.c-eq{background:#2a2a30;color:var(--mu)}.c-dn{background:#3a1c1a;color:var(--bad)}
.switch{position:relative;display:inline-block;width:50px;height:28px;flex-shrink:0}
.switch input{opacity:0;width:0;height:0}
.slider{position:absolute;cursor:pointer;top:0;left:0;right:0;bottom:0;background-color:#333;transition:.3s;border-radius:34px}
.slider:before{position:absolute;content:"";height:22px;width:22px;left:3px;bottom:3px;background-color:#fff;transition:.3s;border-radius:50%}
input:checked + .slider{background-color:var(--ac)}
input:checked + .slider:before{transform:translateX(22px)}
</style></head><body>
<header><h1><span>NBA DFS V2</span><span id="st" class="mu"></span></h1><div class="sub" id="sub"></div>
<div class="bar"><i id="pb"></i></div></header>
<div id="banner" onclick="seen();show('news')"></div>

<div class="tab on" id="t-run">
 <div class="card"><div class="b">&#9312; Slate</div>
  <select id="slsel" onchange="pick('slate',this.value)"></select>
  <select id="tpsel" onchange="pick('template',this.value)" style="margin-top:6px"></select>
  <button class="p full" style="margin-top:8px" onclick="refreshDFF()">Refresh DFF Projections</button>
  <button class="s full" style="margin-top:8px" onclick="syncTemplate()">📥 Sync player list from fanduel_sync</button>
  <details style="margin-top:10px"><summary class="mu">More slate options</summary>
   <div class="two" style="margin-top:8px"><button class="s" onclick="$('upS').click()">Upload slate</button><button class="s" onclick="$('upT').click()">Upload template</button></div>
   <button class="s full" style="margin-top:8px" onclick="loadLatestArchive()">📂 Load Latest Archived Slate</button>
  </details>
  <input type="file" id="upS" accept=".csv" hidden onchange="up('slate',this)"><input type="file" id="upT" accept=".csv" hidden onchange="up('template',this)">
 </div>
 <div class="card"><div class="b">&#9313; Setup</div>
  <select id="presetSelect" onchange="applyPreset(this.value)" style="margin-top:8px">
    <option value="">Custom (Manual)</option>
  </select>
  <div id="activeSettings" style="margin-top:8px;padding:8px;background:#0b0b0d;border-radius:8px;font-size:12px;line-height:1.5">Loading settings...</div>
  <button class="s full" style="margin-top:8px;font-size:13px" onclick="savePresetPrompt()">💾 Save Current Settings as Preset</button>
 </div>
 <div class="card"><div class="b">Before you build</div><div id="pbchk" style="font-size:13px;line-height:1.7;margin-top:4px">checking...</div></div>
 <div class="buildbar">
  <div class="two"><button class="p" id="runb" onclick="run()">Build Lineups</button><button class="d" id="stopb" onclick="stop()" style="display:none">Stop</button></div>
  <div class="mu" id="lastlog" style="margin-top:5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis"></div>
 </div>
 <button class="s full" id="tunebtn" onclick="runTune()" style="display:none">Auto-Tune</button>
 <div class="two" id="tune_controls" style="display:none; margin-top:8px">
   <button class="s" id="pausetunebtn" onclick="pauseTune()">⏸️ Pause</button>
   <button class="p" id="resumetunebtn" onclick="resumeTune()" style="display:none">▶️ Resume</button>
   <button class="d" id="stoptunebtn" onclick="stopTune()">🛑 Stop</button>
 </div>
 <div class="mu" id="runmsg" style="margin:8px 2px"></div>
 <div class="card"><div class="b">Prize Table</div>
  <select id="payoutPreset" onchange="loadPayoutPreset(this.value)" style="margin:8px 0">
    <option value="">-- Select a prize table --</option>
    <optgroup label="Real tables from your archive" id="payoutReal"></optgroup>
  </select>
  <div class="mu" id="payoutRealNote" style="margin-bottom:6px"></div>
  <div class="mu">Only changes the ROI numbers, not which lineups get built.</div>
  <button class="s full" style="margin-top:8px" onclick="$('upP').click()">Upload custom prize table</button>
  <input type="file" id="upP" accept=".csv,.txt" hidden onchange="up('payout',this)">
 </div>
 <div class="card" style="padding:0">
   <div onclick="$('settings_body').style.display = $('settings_body').style.display === 'none' ? 'block' : 'none'" style="padding:12px; font-weight:600; cursor:pointer; background:#1a1a1e; border-radius:12px; outline: none; user-select: none;">⚙️ Settings (Advanced) - Tap to expand</div>
   <div id="settings_body" style="display:none; padding:12px; border-top:1px solid var(--line)">
     <input id="fsearch" placeholder="Search settings..." oninput="formFilter()" style="margin-bottom:8px">
     <div class="chk" style="margin:4px 0 10px"><span>Only show what's on</span><label class="switch"><input type="checkbox" id="fonly" onchange="formFilter()"><span class="slider"></span></label></div>
     <div id="form"></div>
     <button class="s full" style="margin-top:10px" onclick="saveSet()">Save Settings</button>
   </div>
 </div>
 <details class="card" style="padding:12px">
   <summary>Log</summary>
   <div class="row" style="margin:8px 0"><span class="mu">Last 100 lines</span>
     <button class="s" style="padding:4px 8px; font-size:12px" onclick="$('log').textContent='No logs yet.'; S.log=[]">Clear</button></div>
   <pre id="log" style="max-height:260px; min-height:80px; background:#0b0b0d; border:1px solid var(--line); border-radius:8px; padding:8px; color:#aaa;"></pre>
 </details>
</div>

<div class="tab" id="t-tl">
 <div class="card"><div class="b">Setup</div>
  <select id="tl_sel" onchange="tlPickSetup(this.value)" style="margin-top:8px"><option>G</option></select>
  <div id="tl_setupbox" style="margin-top:6px"><span class="mu">Loading...</span></div>
  <div class="b" style="margin-top:14px">Check my build</div>
  <button class="full" style="margin-top:6px" onclick="loadBc()">Check my last build against this setup</button><div id="bc_out" style="margin-top:6px"></div>
 </div>
 <div class="card" id="tl_mxcard"><div class="mu">Loading...</div></div>
 <div class="card" id="tl_bt"><div class="mu">Loading backtest results...</div></div>
 <div class="card"><div class="b">Ownership &amp; rule tables</div><div class="mu" id="tl_asof" style="margin-top:2px"></div>
  <details class="tlx" style="margin-top:8px"><summary class="mu">Table options (slate size, winners)</summary>
   <div class="row"><span>Slate size in games (0 = tonight's)</span><input id="tl_g" type="number" value="0" style="width:80px"></div>
   <div class="row"><span>Use stored slates within +/- games</span><input id="tl_w" type="number" value="1" style="width:80px"></div>
   <div class="row"><span>Winners to learn from</span><select id="tl_t" style="width:auto"><option>Top 1%</option><option>Top 5%</option><option>Top 10%</option></select></div>
   <button class="p full" style="margin-top:8px" onclick="loadTl()">Update</button>
  </details>
  <div id="tl_msg" class="mu" style="margin-top:6px"></div>
  <div id="tl_out"></div>
 </div>
</div>

<div class="tab" id="t-fd">
 <div class="card"><div class="b">Field - the simulated contest (everyone else)</div>
  <div class="mu" style="margin:4px 0 8px">One field drawn with the same field model your builds use, for tonight's pool. Your rules do not apply to it. It re-simulates by itself after every build.</div>
  <button class="s full" onclick="loadFd(1)">Simulate again</button><div id="fd_msg" class="mu" style="margin-top:6px"></div></div>
 <div id="fd_out"></div>
 <div class="card" id="fd_acc"><div class="b">How accurate is the sim field?</div><div class="mu" style="margin-top:4px">Loading...</div></div>
</div>

<div class="tab" id="t-lu">
 <div class="card">
   <input id="luq" placeholder="Search player in lineups (e.g. Tatum)" oninput="loadLu()" style="margin-bottom:8px">
   <div class="two" style="margin-bottom:8px">
     <select id="lusort" onchange="loadLu()">
       <option value="none">Sort: Default</option>
       <option value="proj">Sort: Highest Proj</option>
       <option value="roi">Sort: Highest ROI</option>
       <option value="salary">Sort: Highest Salary</option>
     </select>
   </div>   
   <div class="b" style="margin-bottom:6px">FanDuel Entries Template</div>
   <div class="mu" style="margin-bottom:8px">Select the <i>entries-upload-template.csv</i> from your `fanduel_sync` folder. Lineups will be injected starting at cell E2.</div>
   <select id="entsel" style="margin-bottom:8px"></select>
   <button class="s full" style="margin-top:8px; margin-bottom:8px" onclick="syncEntries()">📥 Sync entries template from fanduel_sync</button>
 </div>
 <div class="two" style="margin-bottom:10px">
   <button class="p" onclick="dl()">Download FanDuel CSV</button>
   <button class="s" onclick="load('lu')">Refresh</button>
 </div>
 <div class="card" id="repcard">
   <details id="repdet" open>
     <summary>Simulation Report</summary>
     <pre id="simrep" style="margin-top:8px">No data yet.</pre>
   </details>
   <details id="learndet" style="margin-top:10px">
     <summary>Last contest: you vs top 1%</summary>
     <div id="lcbox" class="mu" style="margin-top:6px">Loading...</div>
   </details>
 </div>
 <div id="luport"></div>
 <div id="lulist"></div>
</div>

<div class="tab" id="t-pl">
 <div class="row" style="margin-bottom:8px; padding: 0 2px;">
   <span class="b">Player Pool &amp; Exposure Limits</span>
   <button class="s" style="padding:6px 10px; font-size:12px; background:var(--bad)" onclick="resetExposure()">Reset All Limits</button>
 </div>
 <div class="two" style="margin-bottom:6px">
   <input id="plq" placeholder="Search player or team..." oninput="rPool()">
   <button class="s" style="width:auto;padding:0 12px;white-space:nowrap" onclick="toggleRisk()" id="riskBtn">Hide 100%</button>
 </div>
 <div class="mu" style="margin:0 2px 8px">Ceil = simulated 95th-percentile score; Up = Ceil / Proj (higher = more upside for the same projection; shows after a build). Exp% = share of your current lineups. Type Min% / Max% to set a limit (saved as you type). Orange bar = limit set. Ours = our in-house projection (minutes x points per minute + the latest NBA injury report; green = higher than Proj, red = lower); Diff = Ours - Proj (sort it to see where we disagree with DFF most - what GB24+DIS uses). Tap a player's name to see his curve: the sim's chance of 2x-7x next to his real games.</div>
 <div id="plih" class="mu" style="margin:0 2px 8px"></div>
 <div id="plport"></div>
 <div class="card scroll" style="padding:0"><table id="pltb" class="pooltb"></table></div>
 <div id="pcv" class="pcv" onclick="if(event.target===this)closeCurve()"><div class="card pcvbox" id="pcvb"></div><button class="s pcvx" onclick="closeCurve()">Close</button></div>
</div>

<div class="tab" id="t-gm">
 <div class="row" style="margin-bottom:8px; padding: 0 2px;">
   <span class="b">Games &amp; Teams on the Slate</span>
   <button class="s" style="padding:6px 10px; font-size:12px" onclick="loadGm()">Refresh</button>
 </div>
 <div class="two" style="margin-bottom:6px">
   <input id="gmq" placeholder="Search player or team..." oninput="rGm()">
   <button class="s" style="width:auto;padding:0 12px;white-space:nowrap" onclick="gmToggleMissing()" id="gmMissBtn">Missing only</button>
 </div>
 <div class="mu" id="gmsum" style="margin:0 2px 8px"></div>
 <div id="gmbody"></div>
</div>

<div class="tab" id="t-sw">
 <div class="card"><div class="b">Late Swap</div>
  <button class="s full" style="margin-top:8px" onclick="$('upW').click()">Upload entries CSV</button>
  <button class="s full" style="margin-top:8px" onclick="syncSwapEntries()">📥 Sync entries from fanduel_sync folder</button>
  <input type="file" id="upW" accept=".csv" hidden onchange="upSwap(this)"><div class="mu" id="swfile" style="margin-top:6px"></div></div>
 <div class="card"><div class="b">News preview</div><div class="mu">What the swap's news step would do right now: OUT players, biggest reprices, held lineups. Read-only; changes nothing.</div>
  <button class="s full" style="margin-top:8px" onclick="newsPreview()">📰 News preview</button><div class="mu" id="npmsg" style="margin-top:6px"></div>
  <pre id="npout" style="display:none;white-space:pre-wrap;font-size:11px;max-height:480px;overflow:auto;margin-top:6px"></pre></div>
 <div class="card"><div class="two"><div class="fld"><label>Change</label><select id="swmode" onchange="loadSwap()"><option value="fix">OUT players only</option><option value="optimize">Re-optimize</option></select></div>
  <div class="fld"><label>OUT if % &lt; </label><input id="swrisk" type="number" value="60"></div></div>
  <button class="p full" onclick="planSwap()">Plan Swaps</button><div class="mu" id="swmsg" style="margin-top:6px"></div>
  <div class="mu" id="swtimer" style="margin-top:6px;font-weight:bold"></div></div>
 <div id="swres"></div>
</div>

<div class="tab" id="t-bt">
 <div class="card">
   <div class="b" style="margin-bottom:4px">Backtest</div>
   <div class="mu" style="margin-bottom:10px">Re-test on past slates that have results. <b>5 most recent</b> is the quick check; <b>All</b> is the full test; <b>One slate</b> also shows the detail vs your real entries. Close Auto-Tune first for fair timing.</div>
   <div class="two">
     <div class="fld"><label>Scope</label><select id="btscope" onchange="btScopeUi()"><option value="recent5">5 most recent slates</option><option value="all">All archived slates</option><option value="one">One slate</option></select></div>
     <div class="fld" id="btonebox" style="display:none"><label>Slate</label><select id="btsel"></select></div>
   </div>
   <div class="fld"><label>Mode</label><select id="btmode"><option value="rebuild">Rebuild with my current settings (slow, tests your settings)</option><option value="existing">Evaluate the lineups I archived (instant, grades past builds)</option></select></div>
   <div class="fld"><label>News to replay (rebuild only)</label><select id="btnews"><option value="build">Build before lineup lock</option><option value="swap">Last late swap of the contest day (falls back to the build if none was saved)</option></select></div>
   <div class="two">
     <div class="fld"><label>Seed (blank = settings seed)</label><input id="btseed" type="number" inputmode="numeric" placeholder="e.g. 42"></div>
     <div class="fld"><label>Lineups per slate (blank = your real count)</label><input id="btlu" type="number" inputmode="numeric" placeholder="e.g. 150"></div>
   </div>
   <div class="chk"><span>Match each slate's real contest size &amp; payouts</span><input id="btmatch" type="checkbox" checked></div>
   <div class="fld"><label>Name this run (optional)</label><input id="btlabel" placeholder="e.g. min_projection 8"></div>
   <input id="btuser" placeholder="Your FanDuel entry name (to find your lineups)" onchange="saveUser(this.value)" style="margin-bottom:8px">
   <div class="two"><button class="p full" id="btgo" onclick="bt2Start()">Run backtest</button><button class="d full" onclick="bt2Stop()">Stop</button></div>
   <div class="mu" id="btmsg" style="margin-top:8px;font-weight:bold;color:var(--ac)"></div>
   <div class="bar"><i id="btbar"></i></div>
 </div>
 <div id="btprog"></div>
 <div id="btres"></div>
 <div id="btleg"></div>
 <div class="card">
   <div class="b">Compare two runs</div>
   <div class="mu" style="margin:3px 0 8px">Slate-by-slate difference (B minus A). Two runs with the same settings but different seeds show you the pure simulation noise.</div>
   <div class="two"><div class="fld"><label>A (before)</label><select id="btcmpa"></select></div><div class="fld"><label>B (after)</label><select id="btcmpb"></select></div></div>
   <button class="s full" onclick="btCompare()">Compare</button>
   <div id="btcmp" style="margin-top:8px"></div>
 </div>
 <div class="card">
   <div class="b">Engine calibration</div>
   <div class="mu" style="margin:3px 0 8px">Checks the engine's own predictions (projection, ceiling/floor, GPP probability, ownership) against what really happened, using the same scope above. Instant, no rebuild.</div>
   <button class="s full" onclick="btCalib()">Run calibration</button>
   <div id="btcal" style="margin-top:8px"></div>
 </div>
 <div class="card"><div class="b">Saved runs</div><div id="btruns" class="mu" style="margin-top:6px">none yet</div></div>
</div>

<div class="tab" id="t-tn">
 <div class="card"><div class="row"><span class="b">Slate lock time</span><input id="lockt" type="time" style="width:130px" onchange="setLock(this.value)"></div>
  <div class="mu">Used for the build-time warning. Saved on this device.</div></div>
 <div class="card"><div class="row"><span class="b">Tonight checklist</span><span id="tn_sum" class="b"></span></div><div id="tn_items"></div></div>
 <div class="card"><div class="b">Auto-Tune</div><div id="at_box" class="mu">loading...</div></div>
 <div class="card"><div class="b">Compare builds (same slate)</div><div id="cmp_box" class="mu">loading...</div></div>
</div>
<div class="tab" id="t-pr">
 <div class="card"><div class="row"><span class="b">SportsGameOdds usage</span><span id="pr_left" class="b"></span></div>
  <div class="bar"><i id="pr_bar"></i></div><div id="pr_use" class="mu" style="margin-top:8px">loading...</div>
  <button class="p full" id="pr_btn" style="margin-top:10px" onclick="prRefresh()">🔄 Refresh props</button><div id="pr_msg" class="mu" style="margin-top:6px"></div></div>
 <div class="card"><div class="row"><span class="b">Props vs your projections</span><span id="pr_age" class="mu"></span></div>
  <div class="two" style="flex-wrap:wrap;gap:6px;margin:6px 0"><button class="s" onclick="prS('gap')">Biggest gap</button><button class="s" onclick="prS('hi')">Props higher</button><button class="s" onclick="prS('lo')">Props lower</button><button class="s" onclick="prS('move')">Moved most</button><button class="s" onclick="prS('sal')">Salary</button></div>
  <div class="scroll"><table id="pr_tbl"></table></div><div id="pr_note" class="mu" style="margin-top:8px"></div></div>
</div>
<div class="tab" id="t-lr">
 <div class="card" id="sz_card"><div class="row"><span class="b">Ownership by slate size</span><span id="sz_age" class="mu"></span></div>
  <div class="mu" style="margin:4px 0 8px">Average number of players per lineup in each bucket, by how many games were on the slate. Rebuilt automatically every time you import results.</div>
  <div id="sz_tabs" style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px"></div>
  <div class="scroll"><table class="pooltb" id="sz_tbl"></table></div><div id="sz_note" class="mu" style="margin-top:8px"></div></div>
 <div class="card" id="bk_card" style="display:none"><div class="row"><span class="b">Projected-ownership brackets</span><span id="bk_age" class="mu"></span></div>
  <div class="mu" style="margin:4px 0 8px">Average players per lineup whose projected ownership falls in each bracket, by slate size, plus how the Top 1% differs from the field. Rebuilt automatically every time you import results.</div>
  <div id="bk_views" style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px"></div>
  <div id="bk_sub" style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px"></div>
  <div class="scroll"><table class="pooltb" id="bk_tbl"></table></div><div id="bk_note" class="mu" style="margin-top:8px"></div></div>
 <div class="card" id="st_card" style="display:none"><div class="row"><span class="b">How lineups are built</span><span id="st_age" class="mu"></span></div>
  <div class="mu" style="margin:4px 0 8px">Average per lineup across all finished slates (each slate counts once): the whole field, the Top 1% of the real contest, and your own archived builds. Rebuilt automatically every time you import results.</div>
  <div class="scroll"><table class="pooltb" id="st_tbl"></table></div><div id="st_note" class="mu" style="margin-top:8px"></div></div>
 <div class="card" id="my_card" style="display:none"><div class="row"><span class="b">Your real results</span><span id="my_age" class="mu"></span></div>
  <div class="mu" style="margin:4px 0 8px">Every contest you entered: entry fee x entries as cost, prize from that contest's own prize table. Rebuilt automatically every time you import results.</div>
  <div id="my_sum"></div><div class="scroll"><table class="pooltb" id="my_tbl"></table></div><div id="my_note" class="mu" style="margin-top:8px"></div></div>
 <div class="card"><div class="b">Post-contest report</div>
  <div class="mu" style="margin:4px 0 8px">Pick a finished slate (results imported) to see why your lineups did or did not cash.</div>
  <select id="lr_slate" onchange="lrPickSlate()"></select>
  <select id="lr_src" onchange="loadLrReport()" style="margin-top:6px"></select>
  <button class="s full" style="margin-top:8px" onclick="loadLrReport()">Refresh report</button></div>
 <div id="lr_out"></div>
</div>
<div class="tab" id="t-roi">
 <div class="card"><div class="row"><span class="b">ROI - all slates</span><span id="roi_age" class="mu"></span></div>
  <div id="roi_all" class="mu">loading...</div></div>
 <div class="card"><div class="row"><span class="b">Latest week</span><span id="roi_wk_lbl" class="mu"></span></div><div id="roi_wk"></div></div>
 <div class="card"><div class="b">By week</div>
  <div class="mu" style="margin:4px 0 8px">Monday-Sunday by game date. <b>Held out</b> = the same ROI with every single lineup that returned more than $50 taken out of the winnings (its entry fee stays in): the week without the rare big hit.</div>
  <div class="scroll"><table class="pooltb" id="roi_tbl"></table></div></div>
 <div class="card"><details class="tlx"><summary>Every slate</summary><div class="scroll"><table class="pooltb" id="roi_sl"></table></div></details>
  <div id="roi_note" class="mu" style="margin-top:8px"></div></div>
</div>
<div id="etaov" style="display:none;position:fixed;inset:0;background:rgba(0,0,0,.7);z-index:99;align-items:center;justify-content:center;padding:18px">
 <div class="card" style="max-width:380px;width:100%;margin:0"><div class="b" style="font-size:17px">Build time estimate</div>
  <div id="eta_body" style="margin:10px 0"></div>
  <div class="fld"><label>Slate lock (HH:MM, 24h)</label><input id="eta_lock" type="time" onchange="setLock(this.value);etaCheck()"></div>
  <div class="two"><button class="s" onclick="$('etaov').style.display='none'">Cancel</button><button class="p" id="eta_go" onclick="$('etaov').style.display='none';runGo()">Build anyway</button></div></div></div>

<div class="tab" id="t-news">
 <div class="card"><div class="row"><div class="b">Manual overrides <span class="mu" id="ovn"></span></div>
   <button class="d" style="padding:7px 10px;font-size:13px" onclick="clearOv()">Clear all</button></div>
  <div class="mu" id="ovlist" style="margin-top:4px">-</div></div>
 <div class="card"><div class="b">Watch & Alerts</div><div class="mu" id="mon"></div>
  <div class="two"><div class="fld"><label>Interval</label><input id="mint" type="number" value="90"></div>
  <div class="fld"><label>ntfy Topic</label><input id="mtop"></div></div>
  <div class="two"><button class="s" onclick="mon('start')">Start</button><button class="s" onclick="mon('stop')">Stop</button></div></div>
 <div class="card"><div class="b">Quick update</div><input id="qtx" placeholder="tatum out; brown q" style="margin:6px 0">
  <div class="two"><button class="s" onclick="quick()">Apply</button><button class="p" onclick="run()">Rebuild</button></div><div class="mu" id="qmsg"></div></div>
 <div id="alerts"></div>
 <div class="card">
   <div class="row" style="margin-bottom:8px">
     <div class="b">Injury Report</div>
     <button class="s" style="padding:4px 8px; font-size:12px" onclick="fetchNews()">Refresh News</button>
   </div>
   <div id="inj" class="mu"></div>
 </div>
</div>

<nav>
 <button id="n-run" class="on" onclick="show('run')">⚡ Build</button>
 <button id="n-tl" onclick="show('tl')">🏆 Top Lineups</button>
 <button id="n-fd" onclick="show('fd')">👥 Field</button>
 <button id="n-lu" onclick="show('lu')">📋 Lineups</button>
 <button id="n-pl" onclick="show('pl')">🏀 Players</button>
 <button id="n-gm" onclick="show('gm')">🏟️ Games</button>
 <button id="n-sw" onclick="show('sw')">🔄 Swap</button>
 <button id="n-bt" onclick="show('bt')">📊 Backtest</button>
 <button id="n-news" onclick="show('news')">📰 News</button>
 <button id="n-tn" onclick="show('tn')">🌙 Tonight</button>
 <button id="n-pr" onclick="show('pr')">📈 Props</button>
 <button id="n-lr" onclick="show('lr')">🧠 Learning</button>
 <button id="n-roi" onclick="show('roi')">💰 ROI</button>
</nav>

<script>
const K="__KEY__";const $=id=>document.getElementById(id);
const esc=s=>String(s==null?'':s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
async function api(path,body,raw){const u=path+(path.includes('?')?'&':'?')+'k='+K;const o=body===undefined?{}:{method:'POST',body:raw?body:JSON.stringify(body)};
 const r=await fetch(u,o);const t=await r.text();let j={};try{j=JSON.parse(t)}catch(e){}if(!r.ok)throw new Error(j.error||t||r.status);return j}
let S=null,tab='run',lastRun=-1,poolRows=[],sortKey='proj',sortDir=-1;
const f0=(x,d=0)=>x==null?'-':Number(x).toFixed(d);
function toast(msg){
  let t = document.getElementById('toast');
  if(!t){
    t = document.createElement('div');
    t.id = 'toast';
    t.style = 'position:fixed;bottom:80px;left:50%;transform:translateX(-50%);background:#30d158;color:#000;padding:12px 24px;border-radius:30px;font-weight:bold;opacity:0;transition:opacity 0.3s;z-index:100;pointer-events:none;text-align:center;width:80%;font-size:14px;';
    document.body.appendChild(t);
  }
  t.textContent = msg;
  t.style.opacity = '1';
  clearTimeout(t.timer);
  t.timer = setTimeout(()=>t.style.opacity='0', 2500);
}
function show(t){
  tab=t;
  for(const x of['run','tl','fd','lu','pl','gm','sw','bt','news','tn','pr','lr','roi']){
    $('t-'+x).classList.toggle('on',x==t);
    $('n-'+x).classList.toggle('on',x==t)
  }
  window.scrollTo(0,0);
  load(t)
}
function load(t){
  if(t=='tl')loadTl();
  else if(t=='fd')loadFd(0);
  else if(t=='lu'){loadLu();loadRs()}
  else if(t=='pl')loadPl();
  else if(t=='gm')loadGm();
  else if(t=='sw')loadSwap();
  else if(t=='bt')loadBt();
  else if(t=='news')loadNews();
  else if(t=='tn')loadTn();
  else if(t=='pr')loadPr();
  else if(t=='lr')loadLr();
  else if(t=='roi')loadRoi();
}
let hideHealthy = false;
function toggleRisk() {
  hideHealthy = !hideHealthy;
  $('riskBtn').style.background = hideHealthy ? 'var(--bad)' : '#34343c';
  $('riskBtn').textContent = hideHealthy ? 'Showing Risk' : 'Hide 100%';
  rPool();
}
function seen(){localStorage.setItem('seen',String(S?S.now:Date.now()/1000));$('banner').style.display='none'}
async function poll(){if(document.hidden){setTimeout(poll,10000);return}
 try{S=await api('/api/state');render();}catch(e){$('st').textContent='offline'}
 setTimeout(poll,S&&S.running?1500:6000)}
function render(){
  try {
    const s=S;
    if (!s) return;
    s.files = s.files || [];
    s.alerts = s.alerts || [];
    s.monitor = s.monitor || {};
    
    if(s.schema && s.settings && $('form').innerHTML.trim() === ''){ buildForm(); }
    
    $('st').textContent = s.running ? 'running' : 'idle';
    $('sub').textContent = s.status + (s.monitor.running ? ' · watching news' : '') + (s.monitor.eta ? ' · ' + s.monitor.eta : '');
    $('runb').style.display = s.running ? 'none' : 'block';
    $('stopb').style.display = s.running ? 'block' : 'none';
    
    // NEW: Handle Tuning UI
    const isTuningProcessAlive = s.tuning || s.tune_paused;
    
    if (isTuningProcessAlive) {
      $('tune_controls').style.display = 'flex';
      
      if (s.tune_paused) {
        // Paused State
        $('st').textContent = 'paused';
        $('tunebtn').textContent = 'Auto-Tune Paused';
        $('tunebtn').style.background = '#34343c';
        $('tunebtn').disabled = true;
        $('runb').disabled = false; // Allow builds while paused
        
        $('pausetunebtn').style.display = 'none';
        $('resumetunebtn').style.display = 'block';
      } else {
        // Running State
        $('st').textContent = 'tuning';
        $('tunebtn').textContent = 'Tuning... Check Log';
        $('tunebtn').style.background = 'var(--warn)';
        $('tunebtn').disabled = true;
        $('runb').disabled = true; // Block builds while running
        
        if (s.pause_requested) {
          $('pausetunebtn').textContent = 'Pausing...';
          $('pausetunebtn').disabled = true;
        } else {
          $('pausetunebtn').textContent = '⏸️ Pause';
          $('pausetunebtn').disabled = false;
        }
        
        $('pausetunebtn').style.display = 'block';
        $('resumetunebtn').style.display = 'none';
      }
    } else {
      // Idle State
      $('tune_controls').style.display = 'none';
      $('tunebtn').textContent = '⚡ Auto-Tune: Run Next Stage';
      $('tunebtn').style.background = '#34343c';
      $('tunebtn').disabled = false;
      $('runb').disabled = false;
    }
    $('runmsg').textContent = s.error ? ('Error: ' + s.error) : (s.running ? s.status : (s.n_lineups ? s.n_lineups + ' lineups ready' : ''));
    
    const activeSlates = s.files.filter(f => f.name.includes('DFF') || (f.name.includes('slate') && !f.name.startsWith('Archive_')));
    const archivedSlates = s.files.filter(f => f.name.startsWith('Archive_')).slice(0, 10);
    fillSel('slsel', activeSlates.concat(archivedSlates), s.slate);
    fillSel('tpsel', s.files.filter(f => f.name.includes('players-list') || f.name.includes('template')).slice(0, 5), s.template);
    const entryFiles = s.files.filter(f => f.name.toLowerCase().includes('entries') || f.name.toLowerCase().includes('upload') || f.name.toLowerCase().includes('template'));
    fillSel('entsel', entryFiles.length > 0 ? entryFiles : s.files, "");
    
    const lastSeenTime = parseFloat(localStorage.getItem('seen') || '0');
    const freshAlerts = s.alerts.filter(a => a.t > lastSeenTime);
    if (freshAlerts.length) {
      $('banner').style.display = 'block';
      $('banner').textContent = 'LATE NEWS: ' + freshAlerts.slice(0,3).map(a => a.name + ' ' + lab(a.new)).join(', ') + ' — tap';
    }
    
    if (s.run_id !== lastRun) { lastRun = s.run_id; load(tab); }
    if (tab == 'news') rAlerts();
    if ($('btuser') && document.activeElement !== $('btuser') && !$('btuser').value) $('btuser').value = s.fd_username || '';
    renderSummary(); renderPrebuild();
    
  } catch(e) { console.error("Render error:", e); }
}

// NEW: Dedicated fast log poller
let lastLogLen = 0;
async function pollLog(){
  if(document.hidden){setTimeout(pollLog,10000);return}
  try {
    const d = await api('/api/log');
    const logBox = $('log');
    if (logBox) {
      if (d.log && d.log.length > 0) {
        logBox.textContent = d.log.join('\n');
        if ($('lastlog')) $('lastlog').textContent = d.log[d.log.length - 1];
        // Only auto-scroll if we're already near the bottom
        if (lastLogLen !== d.log.length) {
          logBox.scrollTop = logBox.scrollHeight;
          lastLogLen = d.log.length;
        }
      } else {
        logBox.textContent = "No logs yet. Run a build or click a sync button.";
      }
    }
    // Update progress bar based on log poll too (faster feedback)
    if (d.running && d.total > 0) {
      const pct = Math.round(100 * d.cur / d.total);
      $('pb').style.width = pct + '%';
    }
  } catch(e) {}
  setTimeout(pollLog, 2000);
}

function fillSel(id,files,cur){
  const el=$(id);
  const v=files.map(f=>f.name+'|'+f.path).join('#');
  if(el.dataset.v===v+cur)return;
  el.dataset.v=v+cur;
  el.innerHTML='<option value="">choose...</option>'+files.map(f=>`<option value="${esc(f.path)}"${f.name==cur?' selected':''}>${esc(f.name)} (${esc(f.where)})</option>`).join('')
}
// Build-tab redesign 11/30: settings in collapsible groups, one-band targets in their own drop-down,
// search + "only show what's on", hybrid fields only in hybrid mode.
const FORM_GROUPS=[['strategy','Strategy'],['avg','Average targets'],['rules','Per-lineup rules (every lineup)'],['ml','Machine learning'],['engine','Engine tuning'],['data','Data, feeds & contest']];
const GROUP_START={avg_target_mode:'avg',max_teams:'rules',use_gb_ownership:'ml',field_size:'engine',use_nba_feed:'data'};
const OFF9=new Set(['max_lowown_players','max_highimp_players','max_punt_players']);
function fRow(f,v){
  let h;
  if(f.type=='bool')h=`<div class="chk"><span>${esc(f.label)}</span><label class="switch"><input type="checkbox" id="f_${f.key}"${v?' checked':''}><span class="slider"></span></label></div>`;
  else if(f.type=='choice')h=`<div class="fld"><label>${esc(f.label)}</label><select id="f_${f.key}">${(f.extra||[]).map(o=>`<option value="${esc(o)}"${o==v?' selected':''}>${esc(o)}</option>`).join('')}</select></div>`;
  else if(f.type=='str')h=`<div class="fld"><label>${esc(f.label)}</label><input id="f_${f.key}" value="${esc(v)}"></div>`;
  else h=`<div class="fld"><label>${esc(f.label)}</label><input id="f_${f.key}" type="number" step="any" value="${(v===null||v==='')?'':Math.round(v*f.scale*1e6)/1e6}"></div>`;
  return `<div class="frow" data-k="${esc(f.key)}" data-l="${esc(String(f.label).toLowerCase())}">${h}</div>`;
}
function rowOff(k){
  const el=$('f_'+k); if(!el)return true;
  if(el.type=='checkbox')return !el.checked;
  if(el.tagName=='SELECT')return el.value=='off';
  if(el.type=='number'){if(el.value==='')return true;const n=Number(el.value);return n==0||(OFF9.has(k)&&n>=9)}
  return el.value==='';
}
function buildForm(){
  try {
    if(!S || !S.schema || !S.settings) return;
    let grp='strategy';const parts={},band=[];FORM_GROUPS.forEach(g=>parts[g[0]]=[]);
    for(const f of S.schema){
      const v = S.settings[f.key] !== undefined ? S.settings[f.key] : "";
      if(GROUP_START[f.key])grp=GROUP_START[f.key];
      const r=fRow(f,v);
      if(/^avg_target_b(5|10)_/.test(f.key))band.push(r);else parts[grp].push(r);
    }
    let h='';
    for(const [g,lab] of FORM_GROUPS){
      if(!parts[g].length&&!(g=='avg'&&band.length))continue;
      h+=`<details class="fg" data-g="${g}"${g=='strategy'?' open':''}><summary>${lab}<span class="mu fgc" id="fgc_${g}"></span></summary>${parts[g].join('')}`;
      if(g=='avg'&&band.length)h+=`<details class="fg2" id="fgband"><summary class="mu">One-band ownership targets (${band.length})</summary>${band.join('')}</details>`;
      h+='</details>';
    }
    $('form').innerHTML=h;
    // When any input changes, flip the preset dropdown to Custom
    $('form').addEventListener('input', () => { $('presetSelect').value = ""; formFilter(); renderSummary(); etaSoon(); });
    $('form').addEventListener('change', () => { $('presetSelect').value = ""; formFilter(); renderSummary(); etaSoon(); });
    formFilter(); renderSummary(); etaSoon();
  } catch(e) {
    console.error("Error building form:", e);
    $('form').innerHTML = `<div class="mu" style="color:var(--bad)">Error loading settings: ${e.message}</div>`;
  }
}
function formFilter(){
  const q=($('fsearch')?$('fsearch').value:'').trim().toLowerCase(), only=$('fonly')&&$('fonly').checked;
  const hyb=$('f_portfolio_mode')&&$('f_portfolio_mode').value=='hybrid';
  document.querySelectorAll('#form .frow').forEach(r=>{
    const k=r.dataset.k;
    let vis=(!q||r.dataset.l.includes(q)||k.includes(q))&&(!only||!rowOff(k));
    if((k=='hybrid_cash_share'||k=='hybrid_lottery_pct')&&!hyb)vis=false;
    r.style.display=vis?'':'none';
  });
  document.querySelectorAll('#form details').forEach(d=>{
    const rows=[...d.querySelectorAll('.frow')], any=rows.some(r=>r.style.display!='none');
    d.style.display=(q||only)&&!any?'none':'';
    if(q&&any)d.open=true;
  });
  for(const g of['avg','rules']){
    const c=$('fgc_'+g);if(!c)continue;
    const n=[...document.querySelectorAll(`#form details[data-g="${g}"] .frow`)].filter(r=>!/^avg_target_(mode|tier|games|tol|side|proj_tol)$/.test(r.dataset.k)&&!rowOff(r.dataset.k)).length;
    c.textContent=n?`(${n} on)`:'(all off)';
  }
}
let PRESETS={};
function curSettings(){const o=Object.assign({},(S&&S.settings)||{});if($('form').innerHTML.trim())Object.assign(o,readForm());return o}
function slab(k){const f=S&&S.schema&&S.schema.find(x=>x.key==k);return f?f.label:k}
function same(a,b){
  const z=v=>(v===null||v===undefined||v==='')?0:v;
  a=z(a);b=z(b);
  if(typeof a=='boolean'||typeof b=='boolean')return !!a==!!b;
  const x=Number(a),y=Number(b);
  if(!isNaN(x)&&!isNaN(y))return Math.abs(x-y)<1e-6;
  return String(a)==String(b);
}
function fmtv(k,v){
  if(v===null||v===undefined||v==='')return 'off';
  if(typeof v=='boolean')return v?'on':'off';
  const f=S&&S.schema&&S.schema.find(x=>x.key==k);
  if(f&&f.scale&&f.scale!=1&&!isNaN(Number(v)))return Math.round(Number(v)*f.scale*100)/100+'%';
  return String(v);
}
function renderSummary(){
  if(!S||!S.settings||!$('activeSettings'))return;
  const o=curSettings(),simMap={game:"Game",pbp:"PBP",blend:"Blend"},pb=S.prebuild||{};
  let h=`<b>${o.lineups}</b> lineups · <b>${Math.round(o.max_exposure*100)}%</b> max exp · <b>${simMap[o.sim_engine]||'Game'}</b> sim · <b>${o.field_size}</b> field`;
  const r=[];
  if(Number(o.avg_target_lowown)>0)r.push(`under-5% avg <b>${o.avg_target_lowown}</b>`);
  if(o.max_lowown_players!=null&&Number(o.max_lowown_players)<9)r.push(`max under-5%/lineup <b>${o.max_lowown_players}</b>`);
  if(o.max_punt_players!=null&&Number(o.max_punt_players)<9)r.push(Number(o.max_punt_players)==0?`<b>no punts</b>`:`max punts <b>${o.max_punt_players}</b>`);
  if(Number(o.min_popgame_players)>0)r.push(`popular game <b>${o.min_popgame_players}+</b>`);
  if(Number(o.min_popteam_players)>0)r.push(`popular team <b>${o.min_popteam_players}+</b>`);
  if(Number(o.gap_below_best_max)>0)r.push(`gap band <b>${Number(o.gap_below_best_min)||0}-${o.gap_below_best_max}</b> below best`);
  if(Number(o.core_players)>0&&Number(o.core_rest_exposure)>0)r.push(`core <b>${o.core_players}</b> · others max <b>${Math.round(o.core_rest_exposure*100)}%</b>`);
  if(Number(o.min_mid_players)>0)r.push(`$6-8K <b>${o.min_mid_players}+</b>`);
  if(Number(o.max_teams)>0)r.push(`max teams <b>${o.max_teams}</b>`);
  if(o.avg_target_mode&&o.avg_target_mode!='off')r.push(`mirror <b>${esc(o.avg_target_tier||'')}</b> winners`);
  const nAvg=Object.keys(o).filter(k=>/^avg_target_/.test(k)&&!/_(mode|tier|games|tol|side|proj_tol|lowown)$/.test(k)&&Number(o[k])>0).length;
  if(nAvg)r.push(`<b>${nAvg}</b> other avg target${nAvg>1?'s':''}`);
  h+=`<div style="margin-top:3px">${r.length?r.join(' · '):'<span class="mu">no lineup rules on</span>'}</div>`;
  const C=S.core;   // 12/6: the last build's core players (first pass -> final share)
  if(C&&C.names&&C.names.length){let t='';try{t=new Date(C.when*1000).toLocaleTimeString([],{hour:'numeric',minute:'2-digit'})}catch(e){}
    h+=`<div style="margin-top:3px">Core (build at ${t}): `+C.names.map(x=>`<b>${esc(x[0])}</b> ${x[1]}%→${x[2]}%`).join(' · ')+
      ` <span class="mu">· others max ${Math.round((C.rest||0)*100)}%${C.rest_set?` (raised from ${Math.round(C.rest_set*100)}% to fill)`:''} · ${C.n} lineups · late swap picks its own core from your entries</span></div>`;}
  else if(C&&C.k>0)h+=`<div class="mu" style="margin-top:3px">Core: not applied on the last build${C.notes&&C.notes.length?' - '+esc(C.notes[0]):''}</div>`;
  h+=`<div class="mu" style="margin-top:3px">Player minimums: ${pb.mins_n||0} · Manual news changes: ${pb.news_n||0}</div>`;
  let base='';try{base=localStorage.getItem('dfs_preset_base')||''}catch(e){}
  const P=PRESETS[base];
  if(P){
    const d=Object.keys(P).filter(k=>$('f_'+k)&&!same(P[k],o[k]));
    if(!d.length)h+=`<div style="margin-top:4px;color:var(--ok)">Preset: ${esc(base)} ✓ unchanged</div>`;
    else h+=`<details style="margin-top:4px"><summary style="color:var(--warn);font-weight:400">Custom: ${d.length} change${d.length>1?'s':''} from ${esc(base)}</summary>`+
      d.map(k=>`<div class="mu">${esc(slab(k))}: ${esc(fmtv(k,P[k]))} → <b style="color:var(--tx)">${esc(fmtv(k,o[k]))}</b></div>`).join('')+`</details>`;
  }else h+=`<div class="mu" style="margin-top:4px">No preset picked - pick one above to track changes.</div>`;
  const prev=$('activeSettings').querySelector('details'),wasOpen=prev&&prev.open;
  $('activeSettings').innerHTML=h;
  if(wasOpen){const d=$('activeSettings').querySelector('details');if(d)d.open=true}
}
let ETA=null,etaT=null;
function etaSoon(){clearTimeout(etaT);etaT=setTimeout(updEta,1500)}
async function updEta(){
  if(!S||S.running||tab!='run'||!$('form').innerHTML.trim())return;
  try{ETA=await api('/api/eta',{settings:readForm(),lock:getLock()});
    $('runb').textContent=`Build Lineups (~${ETA.text})`;renderPrebuild();}catch(e){}
}
function renderPrebuild(){
  const el=$('pbchk');if(!el||!S)return;const pb=S.prebuild||{};
  const L=(ok,t)=>`<div class="ck"><span>${ok===true?'✅':ok===false?'❌':'⚠️'}</span><span>${t}</span></div>`;
  let h='';
  if(pb.last_slate)h+=pb.results_ok?L(true,`Results imported for last slate (${esc(pb.last_slate)})`)
    :L(false,`Results NOT imported for last slate (${esc(pb.last_slate)}) - run import_results.bat before pulling projections`);
  if(pb.proj_time){
    const t=new Date(pb.proj_time*1000),age=(Date.now()/1000-pb.proj_time)/3600,today=t.toDateString()==new Date().toDateString();
    const ts=t.toLocaleTimeString([],{hour:'numeric',minute:'2-digit'})+(today?'':' '+t.toLocaleDateString([],{month:'numeric',day:'numeric'}));
    h+=L(today?(age<6?true:null):false,`Projections pulled ${ts} (${age<1?Math.round(age*60)+' min':age.toFixed(1)+' h'} ago)`);
  }else h+=L(false,'No slate loaded');
  h+=L(pb.news_n?null:true,pb.news_n?`${pb.news_n} manual news change${pb.news_n>1?'s':''} active (News tab)`:'No manual news changes');
  h+=L(true,`${pb.mins_n||0} player minimum${pb.mins_n==1?'':'s'} set`+(pb.maxes_n?`, ${pb.maxes_n} max${pb.maxes_n>1?'es':''}`:''));
  if(ETA)h+=L((ETA.warnings||[]).length?null:true,`Build time ~${esc(ETA.text)} (finish about ${esc(ETA.finish)})`+((ETA.warnings||[]).length?`<div class="mu">${(ETA.warnings||[]).map(esc).join('<br>')}</div>`:''));
  el.innerHTML=h;
}
function readForm(){
  if(!S || !S.schema) return {};
  const o={};
  for(const f of S.schema){
    const el=$('f_'+f.key);
    if(!el)continue;
    o[f.key]=f.type=='bool'?el.checked:(f.type=='str'||f.type=='choice'?el.value:(el.value===''?null:el.value/f.scale));   // REVIEW: blank -> null, not 0
  }
  return o;
}
async function saveSet(){
  const o=readForm();
  const r=await api('/api/settings',o);
  $('runmsg').textContent=r.message;
  toast("Settings saved!");
}

// --- Settings Presets ---
async function savePresetPrompt() {
    const name = prompt("Enter a name for this preset (e.g., 'Tuning 11-10'):");
    if (!name) return;
    const o = readForm();
    const r = await api('/api/presets/save', { name: name, settings: o });
    try { localStorage.setItem('dfs_preset_base', name.replace(/[^A-Za-z0-9_\- ]/g, '').trim().replace(/\b\w/g, c => c.toUpperCase())) } catch(e) {}
    toast(r.message);
    loadPresets();
}

async function loadPresets() {
    try {
        const d = await api('/api/presets');
        const sel = $('presetSelect');
        const current = sel.value;
        PRESETS = {};
        for (const k of Object.keys(d)) if (!/^(autotune|runtime dials)/i.test(k)) PRESETS[k] = d[k];   // tuner files are not setups
        sel.innerHTML = '<option value="">Custom (Manual)</option>' + 
            Object.keys(PRESETS).map(k => `<option value="${esc(k)}">${esc(k)}</option>`).join('');
        let base=''; try{ base=localStorage.getItem('dfs_preset_base')||'' }catch(e){}
        if (!current && base && PRESETS[base] && S && S.settings && Object.keys(PRESETS[base]).every(k => !$('f_'+k) || same(PRESETS[base][k], curSettings()[k]))) sel.value = base;
        renderSummary();
        if (current) sel.value = current;
    } catch(e) { console.error("Could not load presets", e); }
}

async function applyPreset(name) {
    if (!name) return; 
    try {
        const d = await api('/api/presets');
        const preset = d[name];
        if (!preset) return;
        try { localStorage.setItem('dfs_preset_base', name) } catch(e) {}
        
        // Apply to form fields
        for (const [k, v] of Object.entries(preset)) {
            const el = $('f_' + k);
            if (el) {
                const scale = S.schema.find(s => s.key === k)?.scale || 1;
                if (el.type === 'checkbox') el.checked = !!v;
                else if (el.tagName === 'SELECT') el.value = v;
                else el.value = (v===null||v==='')?'':Math.round(v * scale * 1e6)/1e6;
            }
        }
        
        // Trigger backend save
        await saveSet();
        toast(`Applied preset: ${name}`);
    } catch(e) {
        toast("Failed to apply preset");
    }
}
let REAL_PRESETS = {};
async function loadRealPresets() {
  try {
    const d = await api('/api/payout_presets');
    const g = $('payoutReal'); if(!g) return;
    REAL_PRESETS = {};
    g.innerHTML = '';
    (d.presets || []).forEach(p => {
      REAL_PRESETS[p.key] = p;
      const o = document.createElement('option');
      o.value = 'p:' + p.key;
      o.textContent = `${p.label} - real table (${Number(p.entries).toLocaleString()} entries, ${p.n_contests} seen)`;
      g.appendChild(o);
    });
    g.style.display = (d.presets || []).length ? '' : 'none';
    if($('payoutRealNote')) $('payoutRealNote').textContent = (d.presets || []).length
      ? 'Real tables are rebuilt from your results files by experiments\\make_payout_presets.py.' : '';
    payoutDefault();
  } catch(e) { console.error('Could not load real payout presets', e); }
}
function payoutDefault(){
  if(!S||!S.settings){setTimeout(payoutDefault,1000);return}
  const sel=$('payoutPreset'),st=S.settings;
  const m=Object.values(REAL_PRESETS).find(p=>Number(p.entries)==Number(st.contest_entries)&&Math.abs(Number(p.fee)-Number(st.entry_fee))<1e-9);
  if(m){sel.value='p:'+m.key;return}
  if(!S.payout&&REAL_PRESETS['2k']){sel.value='p:2k';loadPayoutPreset('p:2k')}   // default: real $2K Piggy table
}
async function loadPayoutPreset(val) {
  if(!val) return;
  let entries, fee, tiers;
  
  if(val.startsWith('p:')) {
    const p = REAL_PRESETS[val.slice(2)];
    if(!p) { toast('Preset not found'); return; }
    entries = p.entries; fee = p.fee; tiers = p.tiers;
  } else if(val === '12k') {
    entries = 207792; fee = 0.05;
    tiers = `1,1,350\n2,2,250\n3,3,150\n4,4,125\n5,5,100\n6,6,75\n7,8,50\n9,10,30\n11,12,20\n13,15,15\n16,20,10\n21,30,7.5\n31,50,5\n51,75,3\n76,100,2\n101,250,1\n251,500,0.75\n501,1000,0.50\n1001,2000,0.30\n2001,5000,0.20\n5001,10000,0.15\n10001,30000,0.12\n30001,87175,0.10`;
  } else if(val === '4k') {
    entries = 95808; fee = 0.05;
    tiers = `1,1,200\n2,2,100\n3,3,50\n4,4,30\n5,5,25\n6,6,20\n7,7,15\n8,8,12\n9,10,10\n11,12,8\n13,15,6\n16,20,4\n21,25,3\n26,30,2\n31,40,1.5\n41,50,1\n51,75,0.75\n76,100,0.5\n101,150,0.4\n151,250,0.35\n251,500,0.3\n501,1000,0.25\n1001,2255,0.2\n2256,5000,0.15\n5001,10000,0.12\n10001,28750,0.1`;
  } else if(val === '3.5k') {
    entries = 83832; fee = 0.05;
    tiers = `1,1,150\n2,2,100\n3,3,70\n4,4,50\n5,5,30\n6,6,20\n7,7,15\n8,8,10\n9,10,7.5\n11,12,5\n13,15,4\n16,20,3\n21,25,2.5\n26,30,2\n31,40,1.5\n41,60,1.25\n61,100,1\n101,150,0.75\n151,250,0.5\n251,500,0.3\n501,1000,0.25\n1001,3000,0.2\n3001,7500,0.15\n7501,22880,0.1`;
  }
  
  const payload = { contest_entries: entries, entry_fee: fee, payout_tiers_text: tiers };
  await api('/api/settings', payload);
  
  // NEW: Update the actual input boxes on the screen so you can see the change
  if (S && S.settings) {
    S.settings.contest_entries = entries;
    S.settings.entry_fee = fee;
    if ($('f_contest_entries')) $('f_contest_entries').value = entries;
    if ($('f_entry_fee')) $('f_entry_fee').value = fee;
  }
  
  toast("Payout structure loaded!");
  poll();
}
async function pick(kind,path){if(!path)return;try{const r=await api('/api/select',{kind,path});$('runmsg').textContent=r.message;poll()}catch(e){$('runmsg').textContent='Error: '+e.message}}
async function saveUser(v){try{await api('/api/settings',{fd_username:v});toast('Entry name saved')}catch(e){toast('Error: '+e.message)}}
async function up(kind,inp){const f=inp.files[0];if(!f)return;$('runmsg').textContent='uploading...';
 const r=await api('/api/upload?kind='+kind+'&name='+encodeURIComponent(f.name),await f.arrayBuffer(),true);$('runmsg').textContent=r.message;inp.value='';poll()}
async function runTune() {
  if(!confirm("This runs ONE auto-tune stage (several hours) and then stops. Check the Log for the result; the next tap runs the next stage. Proceed?")) return;
  const r = await api('/api/tune', {});
  toast(r.message);
  poll();
}
async function pauseTune() {
  const r = await api('/api/tune/pause', {});
  toast(r.message);
  poll();
}
async function resumeTune() {
  const r = await api('/api/tune/resume', {});
  toast(r.message);
  poll();
}
async function stopTune() {
  if(!confirm("Are you sure you want to completely stop the Auto-Tune session?")) return;
  const r = await api('/api/tune/stop', {});
  toast(r.message);
  poll();
}
async function runGo(){try{const r=await api('/api/run',{settings:readForm()});$('runmsg').textContent=r.message;show('run');poll()}catch(e){$('runmsg').textContent=e.message}}
function getLock(){try{return localStorage.getItem('dfs_lock')||''}catch(e){return ''}}
function setLock(v){try{localStorage.setItem('dfs_lock',v||'')}catch(e){}}
async function etaCheck(){
  const lk=$('eta_lock').value||getLock();
  try{
    const e=await api('/api/eta',{settings:readForm(),lock:lk});
    const col={ok:'var(--ok)',tight:'var(--warn)',danger:'var(--bad)',late:'var(--bad)'}[e.verdict];
    let h=`<div style="font-size:26px;font-weight:700">~${e.text}</div><div class="mu">typical range ${e.range} &middot; ${e.basis}</div><div style="margin-top:6px">Would finish about <b>${e.finish}</b></div>`;
    if(e.lock){const m={ok:'Fits before lock.',tight:'Tight: little safety margin before lock.',danger:'May NOT finish before lock at the slow end.',late:'Lock time has already passed.'}[e.verdict];
      h+=`<div style="margin-top:8px;color:${col};font-weight:700">${e.lock} lock - ${e.minutes_left} min left. ${m}</div>`}
    else h+=`<div class="mu" style="margin-top:8px">Enter the lock time below to get a fit check.</div>`;
    for(const w of e.warnings||[])h+=`<div class="risk" style="margin-top:6px">&#9888; ${w}</div>`;
    $('eta_body').innerHTML=h;
    $('eta_go').textContent=(e.verdict=='danger'||e.verdict=='late')?'Build anyway (risky)':(e.verdict=='tight'?'Build anyway':'Build now');
  }catch(x){$('eta_body').textContent='Could not estimate ('+x.message+')'}
}
async function run(){$('eta_lock').value=getLock();$('eta_body').textContent='estimating...';$('etaov').style.display='flex';etaCheck()}
let PR=null,prSort='gap',prT0=0,prTimer=null;
const prCd=()=>{const e=Math.floor((Date.now()-prT0)/1000);return Math.max(0,(PR&&PR.status?PR.status.cooldown_sec:0)-e)};
function prS(k){prSort=k;prRender()}
async function loadPr(){
  try{PR=await api('/api/props');prT0=Date.now()}catch(e){$('pr_use').textContent=e.message;return}
  prUsage();prRender();clearInterval(prTimer);prTimer=setInterval(prTick,1000);
}
function prTick(){
  if(tab!='pr'){clearInterval(prTimer);return}
  const st=PR&&PR.status,b=$('pr_btn');if(!st)return;
  if(st.running){b.disabled=true;b.textContent='Refreshing...';return}
  const c=prCd();b.disabled=c>0;b.textContent=c>0?`Next refresh in ${Math.floor(c/60)}:${String(c%60).padStart(2,'0')}`:'🔄 Refresh props';
}
function prUsage(){
  const st=PR.status,u=st.usage||{},s=u.ok?u:(u.stale||{});
  if(s.month_max){const left=s.month_left,mx=s.month_max;
    $('pr_left').textContent=`${left} of ${mx} left`;$('pr_left').className='b '+(left<100?'neg':(left<400?'risk':'pos'));
    $('pr_bar').style.width=(100*(mx-left)/mx)+'%';}
  let h='';
  if(!u.ok)h+=`<div class="risk">&#9888; ${u.message||'usage unavailable'}${u.stale?' (showing last known)':''}</div>`;
  if(st.refreshes_left!=null)h+=`<div>&#8776; <b>${st.refreshes_left}</b> refreshes left (each costs ~${st.cost_per_refresh} objects${st.cost_measured?', measured':', estimate'})</div>`;
  if(st.safe_per_day!=null)h+=`<div>Safe pace: about ${st.safe_per_day} objects/day until the month resets (~${st.resets_about})</div>`;
  if(st.last_refresh)h+=`<div>Last refresh: ${st.last_refresh}</div>`;
  $('pr_use').innerHTML=h||'';$('pr_msg').textContent=st.message||'';
}
async function prRefresh(){
  const st=PR.status;
  if(!confirm(`Refresh props? It costs about ${st.cost_per_refresh} of your ${st.usage&&st.usage.month_left!=null?st.usage.month_left:'?'} remaining objects.`))return;
  try{const r=await api('/api/props/refresh',{});$('pr_msg').textContent=r.message;if(r.ok)prWait()}catch(e){$('pr_msg').textContent=e.message}
}
async function prWait(){
  for(let i=0;i<60;i++){await new Promise(r=>setTimeout(r,3000));try{await loadPr();if(!PR.status.running)break}catch(e){}}
}
function prRender(){
  const v=PR.view;if(!v||!v.ok){$('pr_tbl').innerHTML='';$('pr_note').textContent=(v&&v.message)||'';return}
  $('pr_age').textContent=`snapshot ${v.age}`;
  let r=v.rows.slice();
  if(prSort=='hi')r=r.filter(x=>x.gap!=null).sort((a,b)=>b.gap-a.gap);
  else if(prSort=='lo')r=r.filter(x=>x.gap!=null).sort((a,b)=>a.gap-b.gap);
  else if(prSort=='move')r.sort((a,b)=>b.max_move-a.max_move);
  else if(prSort=='sal')r.sort((a,b)=>b.salary-a.salary);
  else r.sort((a,b)=>Math.abs(b.gap==null?0:b.gap)-Math.abs(a.gap==null?0:a.gap));
  const cell=(m)=>m&&m.line!=null?`${m.line}${m.move?` <span class="${m.move>0?'pos':'neg'}">${m.move>0?'&#9650;':'&#9660;'}${Math.abs(m.move)}</span>`:''}`:'-';
  let h='<tr><th>Player</th><th>Sal</th><th>Proj</th><th>Props</th><th>Gap</th><th>Pts</th><th>Reb</th><th>Ast</th><th>3PM</th></tr>';
  for(const x of r)h+=`<tr><td>${x.name}</td><td>${(x.salary/1000).toFixed(1)}k</td><td>${x.proj}</td><td>${x.props_fp??'-'}</td><td class="${x.gap>=1.5?'pos':(x.gap<=-1.5?'neg':'')}">${x.gap==null?'-':(x.gap>0?'+':'')+x.gap}</td><td>${cell(x.pts)}</td><td>${cell(x.reb)}</td><td>${cell(x.ast)}</td><td>${cell(x.tpm)}</td></tr>`;
  $('pr_tbl').innerHTML=h;
  let n=`${v.n_matched} of ${v.n_pool} pool players have props. `;
  if(v.missing_props&&v.missing_props.length)n+=`No props for: ${v.missing_props.join(', ')} (often means out or a news change - check them). `;
  $('pr_note').textContent=n+v.note+' Arrows show movement from the opening line.';
}
async function loadBc(){
 $('bc_out').innerHTML='<span class="mu">Checking...</span>';
 try{const d=await api('/api/buildcheck?setup='+encodeURIComponent(tlSetup||'G'));
  if(!d.ok){$('bc_out').innerHTML='<span class="mu">'+esc(d.message)+'</span>';return}
  const pc=x=>Math.round(100*x)+'%',f=(x,k=2)=>x==null?'-':Number(x).toFixed(k);
  let h='<div class="mu">Checked against setup <b>'+esc(d.setup)+'</b> (pick another in the dropdown above, then check again).</div>';
  h+='<div class="scroll"><table style="font-size:13px"><tr><th>Rule</th><th>Your '+d.n+' lineups</th><th>Setup '+esc(d.setup)+'</th><th>Setting</th></tr>';
  for(const r of d.rules){const bad=r.need?(!r.on||r.share<0.999):r.on;
   h+='<tr><td>'+esc(r.rule)+(r.note?' <span class="mu">('+esc(r.note)+')</span>':'')+'</td><td>'+(r.need?(r.share>=0.999?'&#9989; ':'&#10060; '):'')+pc(r.share)+'</td><td>'+(r.need?'needed':'<span class="mu">not in setup</span>')+'</td><td>'+(r.on?'on':'<span class="mu">off</span>')+(bad?' &#10060;':'')+'</td></tr>'}
  h+='</table></div>';
  if(d.limits&&d.limits.length){h+='<div class="scroll" style="margin-top:6px"><table style="font-size:13px"><tr><th>Player limit</th><th>Min</th><th>Max</th><th>Your exposure</th><th></th></tr>';
   for(const x of d.limits)h+='<tr><td>'+esc(x.name)+' <span class="mu">'+esc(x.team)+(x.rules&&x.rules.length?' '+esc(x.rules.join('+')):'')+(x.in_pool?'':' (not in pool)')+'</span></td><td>'+(x.min>0?pc(x.min):'-')+'</td><td>'+(x.max==null?'-':pc(x.max))+'</td><td>'+pc(x.exp)+'</td><td>'+(x.ok?'&#9989;':'&#10060; '+(x.exp<x.min?'under':'over'))+'</td></tr>';
   h+='</table></div><div class="mu">Min% in the build is a soft push, not a hard rule - a red row means the build fell short.</div>'}
  h+='<div class="scroll" style="margin-top:6px"><table style="font-size:13px"><tr><th>Average per lineup</th><th>Yours</th><th>Target</th></tr>';
  for(const a of d.averages)h+='<tr><td>'+esc(a.name)+'</td><td>'+f(a.yours)+'</td><td>'+(a.target==null?'-':a.target)+'</td></tr>';
  const e=d.exposure,st=d.stack;
  h+='<tr><td>Highest exposure ('+esc(e.player)+')</td><td>'+pc(e.max_share)+'</td><td>'+pc(e.target)+'</td></tr>';
  h+='<tr><td>Second-biggest stack (info; field '+(st.field_second==null?'- run Field tab':f(st.field_second))+')</td><td>'+f(st.yours_second)+'</td><td>-</td></tr></table></div>';
  if(d.notes&&d.notes.length)h+='<div class="mu" style="margin-top:4px">'+d.notes.map(esc).join('<br>')+'</div>';
  $('bc_out').innerHTML=h;
 }catch(e){$('bc_out').textContent=e.message}
}
let FD=null,fdSort='you',fdGap=false;
async function loadFd(run){
 $('fd_msg').textContent=run?'Simulating 20,000 field lineups (about 10-20 s)...':'';
 loadFdAcc();
 try{const d=await api('/api/field'+(run?'?run=1':''));
  if(!d.ok){if(!run)return loadFd(1);$('fd_msg').textContent=d.message||'No data';return}   // nothing yet (e.g. after a restart): simulate once
  FD=d;renderFd();
 }catch(e){$('fd_msg').textContent=e.message}
}
function fdS(k){fdSort=k;renderFd()}
function fdG(){fdGap=!fdGap;renderFd()}
function renderFd(){
  const d=FD;if(!d)return;
  $('fd_msg').textContent=d.n.toLocaleString()+' lineups from the '+d.source+', simulated '+d.when+(d.auto?' (automatically after the build)':'')+' in '+d.secs+' s.';
  const pc=x=>x==null?'-':(100*x).toFixed(0)+'%',sh=d.shape,du=d.dup,Y=d.yours,ys=Y?Y.shape:null,hasY=d.players.some(p=>p.yours!=null);
  let h='';
  // players: you vs field vs projected
  let P=d.players.slice();
  if(fdSort=='you'&&hasY)P.sort((a,b)=>Math.abs(b.yours-b.sim)-Math.abs(a.yours-a.sim));
  else if(fdSort=='field')P.sort((a,b)=>Math.abs(b.diff)-Math.abs(a.diff));
  else P.sort((a,b)=>b.sim-a.sim);
  if(fdGap)P=P.filter(p=>Math.abs(p.diff)>=3||(hasY&&Math.abs(p.yours-p.sim)>=3));
  const bt=(k,l)=>'<button class="s" style="padding:5px 9px;font-size:12px;'+(fdSort==k?'background:var(--ac);color:#111':'')+'" onclick="fdS(\''+k+'\')">'+l+'</button>';
  if(hasY){   // 12/1: the takeaway in plain words - your biggest bets vs the field, and why you hold them
    const W=p=>(p.why||[]).join(', ')||'optimizer',nw=p=>(p.why||[]).some(x=>x.startsWith('news'));
    const over=d.players.filter(p=>p.yours>=15&&p.sim>0&&p.yours/p.sim>=1.5).sort((a,b)=>(b.yours-b.sim)-(a.yours-a.sim)).slice(0,5);
    const fade=d.players.filter(p=>p.sim>=15&&p.yours/p.sim<=0.5).sort((a,b)=>(b.sim-b.yours)-(a.sim-a.yours)).slice(0,3);
    const li=(p,t)=>'<div class="pl"><span>'+(nw(p)?'⚠️ ':'')+'<b>'+esc(p.name)+'</b> <span class="mu">'+esc(p.team)+'</span><br><span class="mu">'+esc(W(p))+'</span></span><span style="text-align:right">'+t+'</span></div>';
    h+='<details class="card tlx" open style="padding:12px"><summary>Your biggest bets vs the field</summary><div class="mu" style="margin:2px 0 6px">Check the news behind each before lock. ⚠️ = depends on a manual news override.</div>';
    h+='<div class="mu" style="margin-top:6px">OVERWEIGHT - you hold far more than the field</div>'+(over.length?over.map(p=>li(p,'<b>'+p.yours+'%</b> <span class="mu">vs '+p.sim+'%</span><br><span class="pos">'+(p.yours/p.sim).toFixed(1)+'×</span>')).join(''):'<div class="mu">none</div>');
    h+='<div class="mu" style="margin-top:8px">FADED CHALK - the field loves them, you mostly skip them</div>'+(fade.length?fade.map(p=>li(p,'<b>'+p.yours+'%</b> <span class="mu">vs '+p.sim+'%</span><br><span class="neg">'+(p.yours/p.sim).toFixed(2)+'×</span>')).join(''):'<div class="mu">none</div>');
    h+='<div class="mu" style="margin-top:6px">Everything else is close to the field. No proven lift comes from changing exposures off this card - it is for catching a bet you did not mean to make.</div></details>';
  }
  h+='<details class="card tlx" open style="padding:12px"><summary>Players: you vs field vs projected</summary>';
  h+='<div class="row" style="flex-wrap:wrap;justify-content:flex-start;gap:6px;margin:8px 0">'+(hasY?bt('you','Your gap vs field'):'')+bt('field','Field vs projected')+bt('sim','Most in field')+'<button class="s" style="padding:5px 9px;font-size:12px;'+(fdGap?'background:var(--ac);color:#111':'')+'" onclick="fdG()">Gaps 3+ pts only</button></div>';
  if(!hasY)h+='<div class="mu">Your exposure appears after a build of this slate.</div>';
  h+='<div class="scroll"><table class="pooltb"><tr><th>Player</th><th class="c-play">Sal</th><th>Proj own</th><th>Sim field</th>'+(hasY?'<th>Yours</th><th>÷ field</th><th style="text-align:left">Why</th>':'')+'</tr>';
  for(const p of P){const r=hasY&&p.sim>0?p.yours/p.sim:null,dc=p.diff>=3?'pos':(p.diff<=-3?'neg':'');
    h+='<tr><td>'+esc(p.name)+' <span class="mu">'+esc(p.team)+'</span></td><td class="c-play">'+(p.salary/1000).toFixed(1)+'k</td><td>'+p.own+'%</td><td class="'+dc+'">'+p.sim+'%</td>'+
      (hasY?'<td><b>'+p.yours+'%</b></td><td class="'+(r==null?'':(r>=1.5?'pos':(r<=0.5?'neg':'')))+'">'+(r==null?(p.yours>0?'only you':'-'):r.toFixed(2)+'×')+'</td><td class="mu" style="text-align:left;white-space:normal;min-width:90px;font-size:11px">'+esc((p.why||[]).join(', '))+'</td>':'')+'</tr>'}
  h+='</table></div><div class="mu" style="margin-top:4px">Sim field in green/red = 3+ pts above/below projected ownership. You ÷ field above 1 = you are overweight vs everyone else.</div></details>';
  // shape: field vs yours
  const row=(l,f,y)=>'<tr><td>'+l+'</td><td>'+f+'</td>'+(ys?'<td><b>'+y+'</b></td>':'')+'</tr>';
  h+='<details class="card tlx" style="padding:12px"><summary>Shape: field vs yours</summary><div class="scroll"><table><tr><th></th><th>Field</th>'+(ys?'<th>Yours</th>':'')+'</tr>';
  h+=row('Lineup total ownership (25th / median / 75th)',sh.own_p25+'% / '+sh.own_p50+'% / '+sh.own_p75+'%',ys?ys.own_p25+'% / '+ys.own_p50+'% / '+ys.own_p75+'%':'');
  h+=row('Salary left: $0 / $100 or less / $500 or less',pc(sh.left0)+' / '+pc(sh.left100)+' / '+pc(sh.left500),ys?pc(ys.left0)+' / '+pc(ys.left100)+' / '+pc(ys.left500):'');
  h+=row('Biggest team stack: 1 / 2 / 3 / 4+',sh.stack.map(pc).join(' / '),ys?ys.stack.map(pc).join(' / '):'');
  h+=row('Second-biggest stack (avg)',sh.stack_second,ys?ys.stack_second:'');
  h+=row('Avg players $6K-8K',sh.mid_avg,ys?ys.mid_avg:'');
  h+=row('Avg players under 5% owned',sh.low_avg,ys?ys.low_avg:'');
  h+=row('Avg players from '+esc(sh.pop_game),sh.pop_avg,ys?ys.pop_avg:'');
  h+=row('Avg lineup projection',sh.proj_avg,ys?ys.proj_avg:'');
  h+='</table></div></details>';
  // duplicates, scaled to the chosen contest
  const sc=d.scale;
  h+='<details class="card tlx" style="padding:12px"><summary>Duplicates</summary><div class="mu" style="margin-top:4px">Share of entries: unique '+pc(du.unique)+' | copied 2-5x '+pc(du.c2_5)+' | 6-20x '+pc(du.c6_20)+' | 21x+ '+pc(du.c21)+' | '+du.distinct.toLocaleString()+' distinct lineups'+(sc?'. Your contest has '+d.contest_entries.toLocaleString()+' entries = '+sc+'x this field, so real copies are about '+sc+'x the sim count.':'')+'</div>';
  h+='<div class="scroll"><table><tr><th>Sim copies</th>'+(sc?'<th>Est. real</th>':'')+'<th>Share</th><th>Sal</th><th>Proj</th><th>Own</th><th>Players</th></tr>'+d.top.map(t=>'<tr><td>'+t.copies+'</td>'+(sc?'<td><b>~'+Math.round(t.copies*sc)+'</b></td>':'')+'<td>'+t.share+'%</td><td>'+(t.salary/1000).toFixed(1)+'k</td><td>'+t.proj+'</td><td>'+t.own+'%</td><td style="white-space:normal">'+esc(t.players)+'</td></tr>').join('')+'</table></div></details>';
  h+='<details class="card tlx" style="padding:12px"><summary>Field lineups that already meet your rules</summary><div class="scroll"><table>'+d.rules.map(r=>'<tr><td>'+esc(r.rule)+'</td><td>'+pc(r.share)+'</td></tr>').join('')+'</table></div></details>';
  $('fd_out').innerHTML=h;
}
async function loadFdAcc(){
  try{const a=await api('/api/field?acc=1');const el=$('fd_acc');
    let h='<div class="b">How accurate is the sim field?</div>';
    if(!a.ok){h+='<div class="mu" style="margin-top:4px">'+(a.updating?'Calculating from your stored slates (about 2 min)... reopen the tab shortly.':esc(a.error||'Not calculated yet.'))+'</div>';el.innerHTML=h;if(a.updating)setTimeout(()=>{if(tab=='fd')loadFdAcc()},30000);return}
    const m=a.mean,mh=a.mean_held,ma=a.mean_abs,f=(x,k=1)=>x==null?'-':Number(x).toFixed(k),sg=(x,k=1)=>x==null?'-':(x>0?'+':'')+Number(x).toFixed(k);
    h+='<div class="mu" style="margin-top:4px">Each stored slate: one field drawn by the model, compared with the real contest. '+a.n+' slates ('+a.n_held+' held-out: model fit without that slate). Made '+esc(a.made)+(a.updating?' · updating with new results...':'')+'. Refreshes by itself after each results import.</div>';
    h+='<div class="hero"><div><div class="l">Player ownership error</div><div class="v">'+f(m.own_err_sim)+' <span style="font-size:13px">pts</span></div><div class="l">sim field vs real (avg per player)</div></div><div><div class="l">Projected ownership error</div><div class="v">'+f(m.own_err_proj)+' <span style="font-size:13px">pts</span></div><div class="l">pre-lock projection vs real</div></div></div>';
    h+='<div class="scroll"><table style="font-size:13px"><tr><th>Sim minus real (avg)</th><th>All</th><th>Held-out</th><th>Typical miss</th></tr>';
    h+='<tr><td>Lineup total ownership (pts)</td><td>'+sg(m.lineup_own)+'</td><td>'+sg(mh.lineup_own)+'</td><td>'+f(ma.lineup_own)+'</td></tr>';
    h+='<tr><td>Lineup salary ($)</td><td>'+sg(m.salary,0)+'</td><td>'+sg(mh.salary,0)+'</td><td>'+f(ma.salary,0)+'</td></tr>';
    h+='<tr><td>Unique-lineup share</td><td>'+sg(100*m.unique)+'%</td><td>'+sg(mh.unique==null?null:100*mh.unique)+'%</td><td>'+f(100*ma.unique)+'%</td></tr>';
    h+='<tr><td>3+ team stacks share</td><td>'+sg(100*m.stack3p)+'%</td><td>'+sg(mh.stack3p==null?null:100*mh.stack3p)+'%</td><td>'+f(100*ma.stack3p)+'%</td></tr></table></div>';
    h+='<details class="tlx" style="margin-top:6px"><summary class="mu">Per slate (newest first)</summary><div class="scroll"><table style="font-size:12px"><tr><th>Slate</th><th>Own err sim</th><th>Own err proj</th><th>Lineup own</th><th>Salary</th><th>Unique</th><th>3+ stacks</th></tr>'+
      a.rows.map(r=>'<tr><td>'+esc(r.slate)+(r.held_out?'':' <span class="mu">(in-sample)</span>')+'</td><td>'+f(r.own_err_sim)+'</td><td>'+f(r.own_err_proj)+'</td><td>'+sg(r.lineup_own)+'</td><td>'+sg(r.salary,0)+'</td><td>'+sg(100*r.unique)+'%</td><td>'+sg(100*r.stack3p)+'%</td></tr>').join('')+'</table></div></details>';
    el.innerHTML=h;
  }catch(e){$('fd_acc').innerHTML='<div class="b">How accurate is the sim field?</div><div class="mu">'+esc(e.message)+'</div>'}
}

let tlApply=null,tlSetups=null,tlSetup='G';
try{tlSetup=localStorage.getItem('tl_setup')||'G'}catch(e){}
const TL_L={salary_floor:'Salary floor',min_mid_players:'Min $6K-8K players',max_lowown_players:'Max under-5% players',max_exposure:'Max exposure',avg_target_mid:'Typed avg $6K-8K',avg_target_lowown:'Typed avg under 5%',min_popgame_players:'Min from most popular game',min_popteam_players:'Min from most popular team',gap_below_best_min:'Gap band: min pts below best lineup',gap_below_best_max:'Gap band: max pts below best lineup',max_highimp_players:'Max from above-avg implied teams',min_blowout_players:'Min from 10+ spread games',min_own30_players:'Min projected 30%+ owned',min_topvalue_players:'Min top-10 value plays',max_per_team:'Max players per team',min_stack:'Min stack (one team)',max_punt_players:'Max punts ($4.5K or less)'};
let tlLive={};   // 12/1: live suggestion for the typed averages (tonight's pool + every imported result)
function tlSetupHtml(){
 const S=tlSetups&&tlSetups[tlSetup];
 if(!S)return '<div class="mu">Setup '+esc(tlSetup)+' cannot be applied: '+esc((window.tlNA||{})[tlSetup]||'not an app setting')+' (no app setting for it yet).</div>';
 let h='<div class="scroll"><table style="font-size:13px"><tr><th>Setting</th><th>Setup '+esc(tlSetup)+'</th><th>Live</th><th>Now</th><th></th></tr>';
 for(const x of S.rows){const lv=tlLive[x.key];
  h+='<tr><td style="white-space:normal">'+esc(TL_L[x.key]||x.key)+'</td><td>'+(x.off?'off ('+x.g+')':x.g)+'</td><td class="mu">'+(lv==null||x.off?'':Number(lv).toFixed(2))+'</td><td>'+(x.now==null?'-':x.now)+'</td><td>'+(x.match?'&#9989;':'&#10060;')+'</td></tr>'}
 if(S.minexp)h+='<tr><td colspan="5" style="white-space:normal;color:var(--warn)">+ player minimums '+esc(S.minexp)+': after building, use Set minimums on the card below (it is set to '+esc(S.minexp)+'), then rebuild.</td></tr>';
 if(S.other_on&&S.other_on.length)h+='<tr><td>Other typed averages</td><td>off (0)</td><td>'+esc(S.other_on.join(', '))+' on</td><td>&#10060;</td></tr>';
 return h+'</table></div><button class="p full" style="margin-top:8px" onclick="applySetupG()">Apply setup '+esc(tlSetup)+' (turns everything else off)</button>';
}
async function mxDo(action){
 const cb=mxCombo||'L25+S35';
 if(action=='set'&&!confirm('Set '+cb+' player minimums from your last build? (rebuild afterwards)'))return;
 if(action=='clear'&&!confirm('Remove the minimums this button set?'))return;
 const el=$('tl_mx');if(el)el.textContent='Working...';
 let r;try{r=await api('/api/minexp',{action:action,combo:cb})}catch(e){if(el)el.textContent='Error: '+e.message;return}
 let h='<div class="mu">'+esc(r.message||'')+'</div>';
 if(r.picks&&r.picks.length){h+='<div class="scroll"><table style="font-size:13px"><tr><th>Player</th><th>Rule</th><th>Min</th><th>Last build</th><th>Ceiling</th><th>Ceil/$1K</th><th>Proj own</th><th>Set now</th></tr>';
  for(const p of r.picks)h+='<tr><td>'+esc(p.name)+' <span class="mu">'+esc(p.team)+' $'+p.salary+'</span></td><td>'+esc(p.rules.join('+'))+'</td><td>'+Math.round(p.pct*100)+'%</td><td>'+p.exp_last+'%</td><td>'+p.ceiling+'</td><td>'+p.ceil_per_k+'</td><td>'+p.own+'%</td><td>'+(p.min_now>0?p.min_now+'%':'-')+'</td></tr>';
  h+='</table></div>'}
 if(el)el.innerHTML=h;if(action!='show')toast(r.message||'done');
}
function tlPickSetup(v){tlSetup=v;try{const S=tlSetups&&tlSetups[v];if(S&&S.minexp){mxCombo=S.minexp;if(window._tld)$('tl_mxcard').innerHTML=tlMxHtml(window._tld)}}catch(e){};try{localStorage.setItem('tl_setup',v)}catch(e){};const el=$('tl_setupbox');if(el)el.innerHTML=tlSetupHtml()+tlLiveNote();if($('bc_out'))$('bc_out').innerHTML=''}
function tlLiveNote(){return Object.keys(tlLive).length?'<div class="mu" style="margin-top:4px">Live = what tonight\'s pool and every imported result suggest now. The setup keeps the values the backtest tested; a live version gets tested overnight before it replaces them.</div>':''}
function tgBt(id){const e=$(id);if(e)e.style.display=e.style.display=='none'?'':'none'}
function tlBtHtml(d){
 const B=d.backtest;if(!B||!B.rows)return '<div class="mu">No backtest results yet.</div>';
 const n=(x,k=2)=>x==null?'-':Number(x).toFixed(k);
 const secs=B.sections||[{key:'r4',title:'Rebuild backtest',sub:B.n_slates+' slates',seeds:[]},{key:'r6',title:'Player-minimum tests',sub:'',seeds:[]}];
 const live={};if(d.setup){if(d.setup.avg)live['G']=d.setup.avg.every.mult;if(d.setup.avg_pop)live['K']=d.setup.avg_pop.every.mult;if(d.setup.avg_leads)live['X']=d.setup.avg_leads.every.mult}
 const grp=r=>r.group||'r4',bk=k=>k.replace(' (min tests)','');
 let best=null,gbig=null,h0='';
 for(const S of secs){const rows=B.rows.filter(r=>grp(r)==S.key),G=rows.find(r=>r.base||bk(r.key)=='G');if(!G)continue;
  if(!gbig||G.n_slates>gbig.n_slates)gbig=G;
  for(const r of rows){if(r===G||r.exp==null)continue;const dv=r.hits1-G.lift_t1*r.exp;if(!best||dv>best.dv)best={dv,key:bk(r.key),noise:Math.sqrt(G.hits1)}}}
 const R7=B.rows.filter(r=>r.group=='r7'&&r.held),G7=R7.find(r=>r.base);
 if(G7){   // 12/1: hero = held-out seeds (never used to pick), so the card can't be fooled by in-sample luck
  const cand=R7.filter(r=>r!==G7&&r.b30&&(r.short_builds||0)<=0.1).sort((a,b)=>(b.b30.chance||0)-(a.b30.chance||0));
  const c=cand.find(r=>!r.app||r.app.ready)||cand[0],c0=cand[0];
  const sx=x=>(x>=0?'+':'')+Number(x).toFixed(2)+'×';
  h0='<div class="b">Backtest results <span class="mu">· best-30 lift</span></div><div class="hero">';
  if(c&&c.b30&&G7.b30){
   const pk=(c.b30.chance||0)>=0.75?c:G7;
   h0+='<div><div class="l">★ Play: '+esc(pk.key)+(pk===G7?' (no setup at 75%+ yet)':'')+'</div><div class="v">'+(pk===G7?n(G7.b30.lift)+'×':Math.round(100*c.b30.chance)+'%')+'</div><div class="l">'+(pk===G7?'best-30 lift':'chance better than G · best-30 '+n(c.b30.lift)+'× ('+sx(c.b30.vs_g)+') · slates '+c.b30.better+'-'+(c.b30.slates-c.b30.better-(c.b30.ties||0))+(c.b30.ties?' ('+c.b30.ties+' same)':''))+(pk.fwd_b30&&pk!==G7?' · forward '+sx(pk.fwd_b30.vs_g):'')+'</div>'+(c0&&c0!==c?'<div class="l">Higher but backtest-only: '+esc(c0.key)+' '+Math.round(100*c0.b30.chance)+'%</div>':'')+'</div>';
   h0+='<div><div class="l">G baseline</div><div class="v">'+n(G7.b30.lift)+'×</div><div class="l">top-1% '+n(G7.lift_t1)+'× · '+G7.n_slates+' slate-runs</div></div></div>';
  } else h0='';
  const RL=(secs.find(s=>s.key=='r7')||{}).reliability;
  window._rl=RL?'<div class="card" style="margin:6px 0;padding:8px 10px;border-left:3px solid '+(RL.b30.r>=0.4?'var(--ok)':'var(--warn)')+'"><b>Does the leaderboard repeat on different slates?</b> best-30 r = '+(RL.b30.r>=0?'+':'')+RL.b30.r.toFixed(2)+' · top-1% r = '+(RL.t1.r>=0?'+':'')+RL.t1.r.toFixed(2)+' <span class="mu">(1 = same ranking on two halves of the slates, 0 = noise). '+(RL.b30.r>=0.4?'Differences are starting to mean something.':'Below +0.4: treat the ranking as unproven - only clear "worse than G" results are reliable.')+'</span></div>':'';
  if(false)
  if(c)h0+='<div><div class="l">Current Best: '+esc(c.key)+' (held-out)</div><div class="v">'+n(c.held.lift)+'×</div><div class="l">'+(c.held.vs_g>=0?'+':'')+Math.round(c.held.vs_g)+' hits vs G · '+(c.held.vs_g>c.held.noise?'beats noise':'within noise ±'+Math.round(c.held.noise))+' · picking seeds '+(c.pick.vs_g>=0?'+':'')+Math.round(c.pick.vs_g)+(c.fwd?' · forward '+(c.fwd.vs_g>=0?'+':'')+Math.round(c.fwd.vs_g):'')+'</div>'+(c0&&c0!==c?'<div class="l">Ahead but backtest-only: '+esc(c0.key)+' ('+(c0.held.vs_g>=0?'+':'')+Math.round(c0.held.vs_g)+')</div>':'')+'</div>';
  if(false)h0+='<div><div class="l">G baseline (held-out)</div><div class="v">'+n(G7.held.lift)+'×</div><div class="l">'+G7.held.hits+' top-1% hits · seeds '+esc(((secs.find(s=>s.key=='r7')||{}).held||[]).join('/'))+'</div></div></div>';
 }
 let h='<div class="b">Backtest results <span class="mu">· top 1% lift</span></div><div class="hero">';
 if(gbig)h+='<div><div class="l">Setup G (largest sample)</div><div class="v">'+n(gbig.lift_t1)+'×</div><div class="l">'+(gbig.ps?gbig.ps.length:1)+' seed'+((gbig.ps||[]).length>1?'s':'')+' · '+gbig.n_slates+' slate-runs</div></div>';
 if(best)h+='<div><div class="l">Best vs G (same runs)</div><div class="v">'+(best.dv>=0?'+':'')+Math.round(best.dv)+' <span style="font-size:13px">hits</span></div><div class="l">'+esc(best.key)+' · '+(best.dv>best.noise?'beats noise':'within noise')+'</div></div>';
 if(h0)h=h0.slice(0,-6);
 h+='</div>'+(window._rl||'')+'<div class="mu">Lift = top-1% hits ÷ what an average lineup gets (round 7: best-30 lift, see below). Each section is its own batch of runs: compare setups only against that section\'s G row.</div>';
 h+='<div style="margin:6px 0"><span class="chip c-up">beats G (more than noise)</span><span class="chip c-eq">within noise</span><span class="chip c-dn">below G</span></div>';
 h+='<div class="mu">Noise = ±√(G\'s hits). Predicted: <b>live</b> = re-weighting estimate recomputed on every results import; <b>fixed</b> = estimate made before the rebuild. Held-out (seeds not used to pick winners) starts with round 7. Backtest file '+esc(B.made||'')+'.</div>';
 secs.forEach((S,si)=>{
  const rows=B.rows.filter(r=>grp(r)==S.key);if(!rows.length)return;
  if(S.key=='r7'&&rows.some(r=>r.b30)){h+=tlR7Table(S,rows,si,live);return}
  const G=rows.find(r=>r.base||bk(r.key)=='G'),noise=G?Math.sqrt(G.hits1):0;
  h+='<details class="tlx"'+(si==0?' open':'')+'><summary>'+esc(S.title)+' <span class="mu" style="font-weight:400">· '+esc(S.sub||'')+'</span></summary>';
  if(S.note)h+='<div class="mu" style="color:var(--warn);margin-top:4px">'+esc(S.note)+'</div>';
  h+='<div class="scroll"><table class="btt" style="font-size:13px"><tr><th>Setup</th><th>Actual</th><th>vs G</th><th>Held-out</th><th>Forward</th><th>Predicted</th></tr>';
  const ord=rows.slice().sort((a,b)=>(b===G)-(a===G)||(a.held&&b.held?b.held.vs_g-a.held.vs_g:b.lift_t1-a.lift_t1));
  ord.forEach((r,ri)=>{
   const isG=r===G,dv=(G&&r.exp!=null)?r.hits1-G.lift_t1*r.exp:null;
   const hv=r.held?r.held.vs_g:null,cv=hv!=null?hv:dv,cn=hv!=null?r.held.noise:noise;
   const cls=isG?'base':(cv==null?'':(cv>cn?'up':(cv<-cn?'dn':'eq')));
   const ho=r.held?(n(r.held.lift)+'×'+(isG?'':'<span class="btr '+(hv>0.5?'pos':(hv<-0.5?'neg':''))+'">'+(hv>0?'+':'')+Math.round(hv)+' hits</span>')):'-';
   const ps=r.ps||[],rng=ps.length>1?n(Math.min(...ps))+'–'+n(Math.max(...ps)):'1 seed';
   const vs=isG?'<span class="mu">base</span>':(dv==null?'-':'<span class="'+(dv>0.5?'pos':(dv<-0.5?'neg':'mu'))+'">'+(dv>0?'+':'')+Math.round(dv)+' hits</span>');
   const k=bk(r.key),lv=live[k];
   const pr=lv!=null?n(lv)+'×<span class="btg">live</span>':(r.hypo?esc(r.hypo.replace(/x\**$/,''))+'×<span class="btg">fixed</span>':'<span class="mu">-</span>');
   const id='btd'+si+'_'+ri;
   const fv=r.fwd?r.fwd.vs_g:null,fw=r.fwd?(n(r.fwd.lift)+'×'+(isG?'<span class="btr">'+r.fwd.n+' runs</span>':'<span class="btr '+(fv>0.5?'pos':(fv<-0.5?'neg':''))+'">'+(fv>0?'+':'')+Math.round(fv)+' hits</span>')):(S.key=='r7'?'<span class="mu">none yet</span>':'-');
   const bo=(r.app&&!r.app.ready)?'<span class="btg" title="'+esc(r.app.why_not||'')+'">backtest-only</span>':'';
   h+='<tr class="r '+cls+'" onclick="tgBt(\''+id+'\')"><td><span class="btk">'+esc(k)+'</span>'+bo+'<span class="btd">'+esc(r.desc)+'</span></td><td><b>'+n(r.lift_t1)+'×</b><span class="btr">'+rng+'</span></td><td>'+vs+'</td><td>'+ho+'</td><td>'+fw+'</td><td>'+pr+'</td></tr>';
   h+='<tr class="det" id="'+id+'" style="display:none"><td colspan="6"><div class="btdg">'+
     (ps.length?'<div><span>Per seed'+(S.seeds&&S.seeds.length?' ('+esc(S.seeds.join(' / '))+')':'')+'</span>'+ps.map(x=>n(x)).join(' / ')+'×</div>':'')+
     (r.held?'<div><span>Picking seeds vs G</span>'+(r.pick.vs_g>0?'+':'')+Math.round(r.pick.vs_g)+' hits</div><div><span>Held-out vs G</span>'+(r.held.vs_g>0?'+':'')+Math.round(r.held.vs_g)+' hits (±'+Math.round(r.held.noise)+')</div>':'')+
     '<div><span>Top 2%</span>'+n(r.lift_t2)+'×</div><div><span>Top 150</span>'+n(r.lift_t150)+'×</div><div><span>Top 5%</span>'+n(r.lift_t5)+'×</div>'+
     '<div><span>Slates with a top-1%</span>'+r.top1_slates+'/'+(r.n_slates||B.n_slates)+'</div>'+(r.fwd?'<div><span>Forward vs G</span>'+(r.fwd.vs_g>0?'+':'')+Math.round(r.fwd.vs_g)+' hits (±'+Math.round(r.fwd.noise)+'), '+r.fwd.n+' slate-runs</div>':'')+(r.app&&!r.app.ready?'<div><span>In a build</span>'+esc(r.app.why_not||'not yet')+'</div>':'')+
     '<div><span>Top-1% hits</span>'+r.hits1+(r.exp!=null?' (avg lineup '+n(r.exp,1)+')':'')+'</div><div><span>Profit slates</span>'+r.profit_slates+'</div><div><span>1st places</span>'+r.firsts+'</div>'+
     '<div><span>Won / spent</span>$'+Math.round(r.won)+' / $'+Math.round(r.spent)+'</div>'+(r.hypo?'<div><span>Fixed estimate</span>'+esc(r.hypo)+'</div>':'')+'</div></td></tr>';
  });
  h+='</table></div></details>';
 });
 h+='<div class="mu" style="margin-top:8px">'+esc(B.note||'')+'</div>';
 return h;
}
let mxCombos=[],mxCombo='';
function tlR7Table(S,rows,si,live){   // 12/1: round 7 + challengers, ranked by best-30 lift (aimed at winning); top-1% alongside
 const n=(x,k=2)=>x==null?'-':Number(x).toFixed(k),sx=x=>(x>=0?'+':'')+Number(x).toFixed(2)+'×';
 const G=rows.find(r=>r.base);
 let h='<details class="tlx"'+(si==0?' open':'')+'><summary>'+esc(S.title)+' <span class="mu" style="font-weight:400">· '+esc(S.sub||'')+'</span></summary>';
 h+='<div class="mu" style="margin-top:4px">★ = play: highest Chance &gt; G among buildable setups if 75%+, else G. Chance &gt; G = average of the chance its average best-30 edge is above 0 and the chance it beats G on most slates. Best-30 = how high your best 30 of 150 lineups finish vs the best 30 of 150 average entries (1.00× = average). '+esc(S.note||'')+'</div>';
 h+='<div style="margin:6px 0"><span class="chip c-up">better than G (whole range)</span><span class="chip c-eq">same as G (within noise)</span><span class="chip c-dn">worse than G</span></div>';
 const fs=(S.fwd_slates||[]).length,pm=S.promo_min||15,ready=rows.filter(r=>r.promo&&r.promo.ready);
 h+='<div class="card" style="margin:6px 0;padding:8px 10px;border-left:3px solid '+(ready.length?'var(--ok)':'var(--mu)')+'"><b>Promotion</b> · base: <b>'+esc(S.base||'G')+'</b> · forward slates '+fs+'/'+pm+(ready.length?' · <span class="pos">PROMOTE '+esc(ready.map(r=>r.key).join(', '))+'</span>':' · no setup passes all 7 yet')+'</div>';
 h+='<div class="scroll"><table class="btt" style="font-size:13px"><tr><th>Setup</th><th>Chance &gt; G</th><th>Best-30</th><th>vs G</th><th>Slates W-L</th><th>Seeds &gt; G</th><th>Top-1%</th><th>Forward</th><th>Promo</th></tr>';
 const shb=r=>(r.short_builds||0)>0.1?1:0;
 const ord=rows.filter(r=>r.b30).sort((a,b)=>(b===G)-(a===G)||shb(a)-shb(b)||(b.b30.chance||0)-(a.b30.chance||0));
 const star=ord.find(r=>r!==G&&!shb(r)&&(!r.app||r.app.ready)&&(r.b30.chance||0)>=0.75);
 ord.forEach((r,ri)=>{
  const isG=r===G,b=r.b30,cls=isG?'base':(b.verdict.startsWith('better')?'up':(b.verdict.startsWith('worse')?'dn':'eq'));
  const bo=(r.app&&!r.app.ready)?'<span class="btg" title="'+esc(r.app.why_not||'')+'">backtest-only</span>':'';
  const sh=(r.short_builds||0)>0.1?'<span class="btg" title="built fewer than 150 lineups on many slates">short builds</span>':'';
  const vs=isG?'<span class="mu">base</span>':'<span class="'+(b.vs_g>0.005?'pos':(b.vs_g<-0.005?'neg':'mu'))+'">'+sx(b.vs_g)+'</span>';
  const ch=isG?'<span class="mu">-</span>':(b.chance==null?'<span class="mu">'+b.slates+' slate'+(b.slates==1?'':'s')+'</span>':'<b class="'+(b.chance>=0.75?'pos':(b.chance<0.4?'neg':''))+'">'+Math.round(100*b.chance)+'%</b>');
  const sl=isG?'<span class="mu">-</span>':b.better+'-'+(b.slates-b.better-(b.ties||0))+(b.ties?'<span class="btr">'+b.ties+' same</span>':'');
  const st=(r===star||(isG&&!star))?'<span class="pos">★ </span>':'';
  const sdn=b.seeds_n||0,sdb=b.seeds_better||0,sdc=isG||!sdn?'<span class="mu">-</span>':'<b class="'+(sdb==sdn?'pos':(2*sdb<sdn?'neg':''))+'">'+sdb+'/'+sdn+'</b>';
  const f=r.fwd_b30,fw=f?(n(f.lift)+'×'+(isG?'<span class="btr">'+f.n+' runs</span>':'<span class="btr '+(f.vs_g>0.005?'pos':(f.vs_g<-0.005?'neg':''))+'">'+sx(f.vs_g)+'</span>')):'<span class="mu">none yet</span>';
  const id='btd'+si+'_'+ri;
  h+='<tr class="r '+cls+'" onclick="tgBt(\''+id+'\')"><td><span class="btk">'+st+esc(r.key)+'</span>'+bo+sh+'<span class="btd">'+esc(r.desc)+'</span></td><td>'+ch+'</td><td>'+n(b.lift)+'×</td><td>'+vs+'</td><td>'+sl+'</td><td>'+sdc+'</td><td>'+n(r.lift_t1)+'×</td><td>'+fw+'</td><td>'+(r.promo?'<b class="'+(r.promo.ready?'pos':(r.promo.met>=5?'':'mu'))+'">'+r.promo.met+'/'+r.promo.of+'</b>':'<span class="mu">base</span>')+'</td></tr>';
  const ps=r.ps||[];
  h+='<tr class="det" id="'+id+'" style="display:none"><td colspan="9"><div class="btdg">'+
   (!isG&&b.seed_vs?'<div><span>Best-30 vs G per seed</span>'+b.seed_vs.map((v,j)=>(b.seeds||[])[j]+': '+(v==null?'-':sx(v))).join(' · ')+'</div>':'')+
   (r.promo?r.promo.conds.map(c=>'<div><span>'+(c.ok?'✅ ':'❌ ')+esc(c.label)+'</span>'+esc(c.value)+'</div>').join(''):'')+
   (isG?'':'<div><span>Chance avg edge &gt; 0 / wins most slates</span>'+Math.round(100*(b.p_mean||0))+'% / '+Math.round(100*(b.p_most||0))+'%</div><div><span>Top-1% vs G</span>'+(r.hits1-G.lift_t1*r.exp>0?'+':'')+Math.round(r.hits1-G.lift_t1*r.exp)+' hits</div><div><span>Best-30 vs G, 90% range</span>'+sx(b.lo)+' to '+sx(b.hi)+'</div><div><span>Verdict</span>'+esc(b.verdict)+'</div>')+
   (r.held&&!isG?'<div><span>Top-1% picking / held-out seeds</span>'+(r.pick.vs_g>0?'+':'')+Math.round(r.pick.vs_g)+' / '+(r.held.vs_g>0?'+':'')+Math.round(r.held.vs_g)+' hits</div>':'')+
   (ps.length?'<div><span>Top-1% lift per seed</span>'+ps.map(x=>n(x)).join(' / ')+'×</div>':'')+
   '<div><span>Top 5%</span>'+n(r.lift_t5)+'×</div><div><span>Top-1% hits</span>'+r.hits1+' (avg lineup '+n(r.exp,1)+')</div>'+
   '<div><span>Won / spent</span>$'+Math.round(r.won)+' / $'+Math.round(r.spent)+'</div>'+((r.short_builds||0)>0.1?'<div><span>Short builds</span>'+Math.round(100*r.short_builds)+'% of slate-runs under 150 lineups - not comparable</div>':'')+
   (r.app&&!r.app.ready?'<div><span>In a build</span>'+esc(r.app.why_not||'not yet')+'</div>':'')+'</div></td></tr>';
 });
 return h+'</table></div></details>';
}
function tlMxHtml(d){   // 12/1: dropdown of minimum combos that held up in round 7 (picking seeds AND held-out), best first
 mxCombos=d.minexp_combos||[];
 if(mxCombos.length){
  if(!mxCombos.some(c=>c.key==mxCombo))mxCombo=(mxCombos.some(c=>c.key==d.minexp_combo)?d.minexp_combo:mxCombos[0].key);
  const c=mxCombos.find(x=>x.key==mxCombo)||mxCombos[0];
  const sg=x=>x==null?'-':(x>0?'+':'')+Math.round(x);
  return '<div class="b">Player minimums</div><select id="mx_combo" style="margin-top:6px" onchange="mxCombo=this.value;$(\'tl_mxcard\').innerHTML=tlMxHtml(window._tld)">'+
   mxCombos.map(x=>'<option value="'+esc(x.key)+'"'+(x.key==c.key?' selected':'')+'>'+esc(x.key)+' · '+(x.chance==null?'-':Math.round(100*x.chance)+'% > G')+' · best-30 '+(x.held>=0?'+':'')+Number(x.held).toFixed(2)+'x</option>').join('')+'</select>'+
   '<div class="mu" style="margin-top:6px">'+esc(c.desc)+'. Best-30 lift '+(c.lift==null?'-':Number(c.lift).toFixed(2))+'x, '+(c.held>=0?'+':'')+Number(c.held).toFixed(2)+'x vs G - '+esc(c.verdict)+(c.fwd!=null?' · forward '+(c.fwd>=0?'+':'')+Number(c.fwd).toFixed(2)+'x':'')+'. Combos not behind G come first.</div>'+
   '<div class="mu" style="margin-top:4px">'+c.rules.map(esc).join(' · ')+'. Ceilings exist only after a build: build the setup, set these, rebuild. Late swap keeps max limits but NOT minimums - use Fix mode to keep them.</div>'+
   '<div class="two" style="margin-top:8px"><button class="full" onclick="mxDo(\'show\')">Show picks</button><button class="p full" onclick="mxDo(\'set\')">Set minimums</button></div><button class="full" style="margin-top:6px" onclick="mxDo(\'clear\')">Clear these minimums</button><div id="tl_mx" style="margin-top:6px"></div>';
 }
 const B=d.backtest,rows=(B&&B.rows)||[],r=rows.find(x=>x.key=='L25+S35'),G=rows.find(x=>x.key=='G (min tests)');
 let t='';
 if(r&&G){const dv=Math.round(r.hits1-G.lift_t1*r.exp),nz=Math.sqrt(G.hits1);
  t='Backtest ('+((r.ps||[]).length||'?')+' seeds, '+r.n_slates+' slate-runs): G + L25 + S35 '+Number(r.lift_t1).toFixed(2)+'× vs G '+Number(G.lift_t1).toFixed(2)+'× top 1% ('+(dv>=0?'+':'')+dv+' hits; '+(dv>nz?'beats noise':'within noise, not proven')+'). '}
 return '<div class="b">Add L25 + S35 player minimums</div><div class="mu" style="margin-top:4px">'+t+'L25 = top-3 ceiling among players under 15% owned, min 25%. S35 = top-3 ceiling per $1K, min 35%. Ceilings exist only after a build: build the setup, set these, rebuild. Late swap keeps max limits but NOT minimums - use Fix mode to keep them.</div>'
  +'<div class="two" style="margin-top:8px"><button class="full" onclick="mxDo(\'show\')">Show picks</button><button class="p full" onclick="mxDo(\'set\')">Set minimums</button></div><button class="full" style="margin-top:6px" onclick="mxDo(\'clear\')">Clear these minimums</button><div id="tl_mx" style="margin-top:6px"></div>';
}
async function applySetupG(){
 const S=tlSetups&&tlSetups[tlSetup],a=S?S.apply:tlApply; if(!a)return;
 const on=S?S.rows.filter(x=>!x.off).map(x=>(TL_L[x.key]||x.key)+' '+x.g).join(', '):'';
 if(!confirm('Apply setup '+tlSetup+'? ('+Object.keys(a).length+' settings)\n\nON: '+(on||'-')+'.\nOFF: every other rule and lead, max teams, every other typed average.'+(tlSetup=='A'?'\nMax exposure is left as it is.':'')))return;
 try{const r=await api('/api/settings',a);toast(r.ok?'Setup '+tlSetup+' applied (everything else off)':('Not saved: '+r.message));
  // 12/1 fix: rebuild the Build form from the saved settings, or Build would send the form's stale values back
  try{S=await api('/api/state');$('form').innerHTML='';render()}catch(e){}
  loadTl()}catch(e){toast(e.message)}
}
async function loadTl(){
 const g=$('tl_g').value||0,w=$('tl_w').value||1,t=$('tl_t').value;
 $('tl_msg').textContent='Calculating...';
 try{const d=await api('/api/toplineups?games='+g+'&width='+w+'&tier='+encodeURIComponent(t));
  if(!d.ok){$('tl_msg').textContent=d.message||'No data';$('tl_out').innerHTML='';$('tl_setupbox').innerHTML='<span class="mu">'+esc(d.message||'No data')+'</span>';return}
  tlApply=d.apply||null;tlSetups=d.setups||null;window.tlNA=d.not_applyable||{};
  const n=(x,k=2)=>x==null?'-':Number(x).toFixed(k);
  tlLive={};for(const gr of d.groups||[])for(const r of gr.rows)if((r.key=='avg_target_mid'||r.key=='avg_target_lowown')&&r.suggested!=null)tlLive[r.key]=r.suggested;
  // setup dropdown: every applyable setup, labelled with its lift from the backtest section it was graded in
  const B=d.backtest,lift={};if(B&&B.rows)for(const r of B.rows){const k=r.key.replace(' (min tests)',''),own=k==r.key;if(lift[k]==null||(r.n_slates||0)>(lift[k].n||0))lift[k]=Object.assign({},lift[k],{v:r.lift_t1,n:r.n_slates});if(own)lift[k].desc=r.desc}
  // 12/1: label = the same numbers as the table (round 7 held-out lift and vs G; forward once there are forward slates); best first
  const r7={};if(B&&B.rows)for(const r of B.rows)if(r.group=='r7'&&r.held)r7[r.key]=r;
  const sg=x=>(x>0?'+':'')+Math.round(x);
  const lab=k=>{const r=r7[k];if(!r)return lift[k]?' - '+n(lift[k].v)+'x':'';
   if(!r.b30)return '';
   const s2=x=>(x>=0?'+':'')+Number(x).toFixed(2);
   if(k=='G')return ' - base · best-30 '+n(r.b30.lift)+'x';
   return ' - '+Math.round(100*(r.b30.chance||0))+'% > G · best-30 '+n(r.b30.lift)+'x · '+r.b30.better+'/'+r.b30.slates+(r.fwd_b30?' · fwd '+s2(r.fwd_b30.vs_g):'')};
  const kv=k=>r7[k]&&r7[k].b30?(r7[k].b30.chance||0)-((r7[k].short_builds||0)>0.1?10:0):-999;
  const keys=Object.keys(d.setups||{}).sort((a,b)=>(b=='G')-(a=='G')||(kv(b)-kv(a)));if(!keys.includes(tlSetup))tlSetup='G';
  $('tl_sel').innerHTML=keys.map(k=>'<option value="'+esc(k)+'"'+(k==tlSetup?' selected':'')+'>'+esc(k+' '+((r7[k]&&r7[k].desc)||(lift[k]&&lift[k].desc)||''))+lab(k)+'</option>').join('');
  $('tl_setupbox').innerHTML=tlSetupHtml()+tlLiveNote();
  window._tld=d;$('tl_mxcard').innerHTML=tlMxHtml(d);
  $('tl_bt').innerHTML=tlBtHtml(d);
  const ao=d.as_of?new Date(d.as_of*1000):null;
  $('tl_asof').textContent='Recomputed for tonight\'s pool ('+d.pool_players+' players, '+d.pool_games+' games) from '+d.slates.length+' stored slates of '+d.sizes.join('/')+' games'+(ao?' · last results import '+ao.toLocaleDateString([],{month:'numeric',day:'numeric'})+' '+ao.toLocaleTimeString([],{hour:'numeric',minute:'2-digit'}):'')+'. Updates after each results import.';
  $('tl_msg').textContent=d.tier+' lineups.';
  let h='';
  if(d.setup){
    const pc=x=>x==null?'-':Math.round(x*100)+'%',sim=d.setup.similar,all=d.setup.every;
    h+='<details class="tlx"><summary>Rule lift estimates <span class="mu" style="font-weight:400">(in-sample, optimistic)</span></summary><div class="mu" style="margin-top:4px">Share of field vs '+esc(d.tier)+' lineups meeting each rule. Lift = '+esc(d.tier)+' share / field share ('+d.slates.length+' similar slates; all '+d.setup.n_all+' slates in the last column).</div><div class="scroll"><table style="font-size:13px"><tr><th>Rule</th><th>Field</th><th>Top</th><th>Lift (similar)</th><th>Helped</th><th>Lift (all)</th></tr>';
    sim.forEach((r,i)=>{const a=all[i];h+='<tr><td>'+esc(r.label)+'</td><td>'+pc(r.field)+'</td><td>'+pc(r.top)+'</td><td><b>'+n(r.mult)+'x</b> ('+n(r.lo)+'-'+n(r.hi)+')</td><td>'+r.helped+'/'+r.n+'</td><td>'+n(a.mult)+'x ('+a.helped+'/'+a.n+')</td></tr>'});
    const ex=(v,lab)=>{const S=v.similar,E=v.every;return '<tr><td><b>'+lab+'</b></td><td>-</td><td>-</td><td><b>'+n(S.mult)+'x</b> (worst '+n(S.worst)+')</td><td>'+S.helped+'/'+S.n+'</td><td><b>'+n(E.mult)+'x</b> ('+E.helped+'/'+E.n+')</td></tr>'};
    if(d.setup.avg)h+=ex(d.setup.avg,'G: rules + typed averages ($6K-8K '+d.setup.avg.amid+', under 5% '+d.setup.avg.alow+')');
    if(d.setup.avg_pop)h+=ex(d.setup.avg_pop,'K: + '+d.setup.avg_pop.min_pop+'+ from most popular game');
    if(d.setup.avg_leads)h+=ex(d.setup.avg_leads,'X: + popular game + 4 leads');
    h+='</table></div></details>';
  }
  (d.groups||[]).forEach((gr,gi)=>{
    const br=gr.total!=null;
    h+='<details class="tlx"'+(gi==0?' open':'')+'><summary>'+esc(gr.name)+'</summary>'+(br?'<div class="mu" style="margin-top:4px">The raw suggestions add up to '+n(gr.total,1)+' players; the last column rescales them to exactly 9.</div>':'')+'<div class="scroll"><table style="font-size:13px"><tr><th>Setting</th><th>Pool</th><th>Field avg</th><th>Top vs field</th><th>Type this</th>'+(br?'<th>Sums to 9</th>':'')+'</tr>';
    for(const r of gr.rows){
      if(!r.members&&br)continue;
      const mult=r.mult==null?'-':n(r.mult)+'x ('+n(r.lo)+'-'+n(r.hi)+')';
      const typ=r.suggested==null?'<span class="mu">'+esc(r.note||'-')+'</span>':'<b>'+n(r.suggested)+'</b>';
      h+='<tr><td>'+esc(r.label)+'</td><td>'+r.members+'</td><td>'+n(r.field)+'</td><td>'+mult+'</td><td>'+typ+'</td>'+(br?'<td>'+((r.scaled==null||!r.members)?'-':n(r.scaled))+'</td>':'')+'</tr>';
    }
    h+='</table></div></details>';
  });
  $('tl_out').innerHTML=h;
 }catch(e){$('tl_msg').textContent=e.message}
}
async function loadTn(){
  $('lockt').value=getLock();
  try{const t=await api('/api/tonight?lock='+encodeURIComponent(getLock()));
    $('tn_sum').textContent=t.summary;$('tn_sum').className='b '+(t.summary=='READY'?'pos':(t.summary=='NOT READY'?'neg':'risk'));
    $('tn_items').innerHTML=t.items.map(i=>`<div class="pl"><span>${{ok:'&#9989;',warn:'&#9888;&#65039;',bad:'&#10060;'}[i.status]} ${i.label}</span><span class="mu" style="text-align:right">${i.detail}</span></div>`).join('')}catch(e){$('tn_items').textContent=e.message}
  try{const a=await api('/api/autotune');
    let h=!a.exists?'No Auto-Tune state yet.':`<div class="pl"><span>Status</span><span>${a.running?(a.paused?'paused':'RUNNING'):'idle'}</span></div><div class="pl"><span>Next stage</span><span>${a.next_stage}</span></div><div class="pl"><span>Cached trial runs</span><span>${a.cached_runs??'-'}</span></div><div class="pl"><span>Last activity</span><span>${a.last_activity}</span></div>`;
    for(const x of a.history||[])h+=`<div class="pl"><span>Stage ${x.stage} ${x.name}</span><span class="mu" style="text-align:right;white-space:normal">${x.result}</span></div>`;
    if((a.recent_log||[]).length)h+=`<pre style="margin-top:6px">${a.recent_log.join('\n')}</pre>`;
    $('at_box').innerHTML=h}catch(e){$('at_box').textContent=e.message}
  try{const c=await api('/api/compare');
    if(!c.ok){$('cmp_box').textContent=c.message;return}
    const f=(s)=>`${s.n} lineups, proj ${s.proj.toFixed(1)}, own ${s.own.toFixed(0)}%, ${s.unique} players`;
    let h=`<div class="mu">${c.old} &rarr; ${c.new}</div><div class="pl"><span>Old</span><span>${f(c.old_stats)}</span></div><div class="pl"><span>New</span><span>${f(c.new_stats)}</span></div><div class="pl"><span>Identical lineups</span><span>${c.identical_lineups}</span></div>`;
    h+=`<div class="pl"><span>Stack mix (max from one team)</span><span class="mu">old ${Object.entries(c.old_stats.stacks).map(([k,v])=>k+':'+Math.round(v*100)+'%').join(' ')} | new ${Object.entries(c.new_stats.stacks).map(([k,v])=>k+':'+Math.round(v*100)+'%').join(' ')}</span></div>`;
    h+='<div class="b" style="margin-top:8px">Biggest exposure moves</div>'+c.moves.map(m=>`<div class="pl"><span>${m.name}</span><span class="${m.delta>0?'pos':'neg'}">${m.old}% &rarr; ${m.new}% (${m.delta>0?'+':''}${m.delta})</span></div>`).join('');
    $('cmp_box').innerHTML=h}catch(e){$('cmp_box').textContent=e.message}
}

let szData=null,szTier='Field';try{szTier=localStorage.getItem('sz_tier')||'Field'}catch(e){}
async function loadSz(){
  try{szData=await api('/api/learning/size_tables');renderSz()}
  catch(e){$('sz_tbl').innerHTML='';$('sz_tabs').innerHTML='';$('sz_note').textContent=e.message}
}
function szPick(t){szTier=t;try{localStorage.setItem('sz_tier',t)}catch(e){}renderSz()}
function renderSz(){
  const r=szData;if(!r)return;
  if(!r.ok){$('sz_tbl').innerHTML='';$('sz_tabs').innerHTML='';$('sz_age').textContent='';$('sz_note').textContent=r.message||'No slates in the field corpus yet. Import results first.';return}
  const names=r.tiers.concat(['Minimums']);if(!names.includes(szTier))szTier='Field';
  $('sz_tabs').innerHTML=names.map(x=>`<button class="${x===szTier?'p':'s'}" onclick="szPick('${x}')">${x==='Minimums'?'Suggested minimums':x}</button>`).join('');
  $('sz_age').textContent=r.n_slates+' slates, newest '+r.newest;
  const head='<tr><th>Bucket</th>'+r.sizes.map(g=>`<th>${g} games<br><span class="mu">n=${r.n_by_size[g]}</span></th>`).join('')+'</tr>';
  let rows;
  if(szTier==='Minimums'){
    rows=r.minimums.map(m=>'<tr><td>'+esc(m.bucket)+'</td>'+r.sizes.map(g=>{const c=m.cells[g];return `<td title="${esc(c.detail||'')}">${c.k?'<b>'+c.k+'</b>':'<span class="mu">off</span>'}</td>`}).join('')+'</tr>').join('');
    const jt=r.joint||{};
    if(Object.keys(jt).length){
      rows+='<tr><td><b>All of these at once: Top 1% lineups that pass</b></td>'+r.sizes.map(g=>{const j=jt[g];return j?`<td title="${j.n} slates"><b>${Math.round(j['Top 1%']*100)}%</b></td>`:'<td class="mu">-</td>'}).join('')+'</tr>';
      rows+='<tr><td>All of these at once: whole field that passes</td>'+r.sizes.map(g=>{const j=jt[g];return j?`<td title="${j.n} slates">${Math.round(j['Field']*100)}%</td>`:'<td class="mu">-</td>'}).join('')+'</tr>'
    }
    $('sz_note').textContent='Suggested minimum = the highest count that at least '+Math.round(r.min_share*100)+'% of Top 5% lineups held, using slates of that size that had enough such players. Each row is judged on its own, so a lineup that meets ALL of them at once is much rarer: see the last two rows. To mirror winners without forcing every lineup, use Average targets in Settings instead. "off" means no minimum is supported. Columns with n=1 or 2 are one or two nights, so treat them as a hint.'
  }else{
    rows=(r.tables[szTier]||[]).map(m=>{const nine=m.bucket.startsWith('$9K')||m.bucket.startsWith('5 most')||m.bucket.startsWith('$6K');return '<tr><td>'+(nine?'<b>'+esc(m.bucket)+'</b>':esc(m.bucket))+'</td>'+r.sizes.map(g=>{const c=m.cells[g];return c?`<td title="${c.n} of ${c.of} slates">${nine?'<b>':''}${Number(c.v).toFixed(1)}${c.n<c.of?'*':''}${nine?'</b>':''}</td>`:'<td class="mu">-</td>'}).join('')+'</tr>'}).join('');
    $('sz_note').textContent='Average players per lineup, across '+({Field:'the whole field','Top 5%':'the top 5% of finishers','Top 1%':'the top 1% of finishers','Top 150':'the 150 best lineups'}[szTier]||szTier)+'. n = finished slates behind the column. * = not every slate of that size had such a player in its pool. Last rebuilt '+String(r.built).replace('T',' ')+'.'
  }
  $('sz_tbl').innerHTML=head+rows;
  renderBk();renderSt();renderMy()
}
let bkView='5',bkTier='Top 1%',bkScope='All slates';try{bkView=localStorage.getItem('bk_view')||'5';bkTier=localStorage.getItem('bk_tier')||'Top 1%';bkScope=localStorage.getItem('bk_scope')||'All slates'}catch(e){}
function bkSet(k,v){if(k=='v')bkView=v;else if(k=='t')bkTier=v;else bkScope=v;try{localStorage.setItem(k=='v'?'bk_view':k=='t'?'bk_tier':'bk_scope',v)}catch(e){}renderBk()}
function renderBk(){
  const r=szData,card=$('bk_card');
  if(!r||!r.ok||!r.brackets){card.style.display='none';return}
  card.style.display='';
  $('bk_age').textContent=r.n_slates+' slates, newest '+r.newest;
  const views=[['5','5% brackets'],['10','10% brackets'],['c5','Top 1% vs field (5%)'],['c10','Top 1% vs field (10%)'],['sl','Slates']];
  if(!views.some(v=>v[0]==bkView))bkView='5';
  $('bk_views').innerHTML=views.map(v=>`<button class="${v[0]===bkView?'p':'s'}" onclick="bkSet('v','${v[0]}')">${v[1]}</button>`).join('');
  let sub='',head='',rows='',note='';
  if(bkView=='5'||bkView=='10'){
    if(!r.tiers.includes(bkTier))bkTier='Top 1%';
    sub=r.tiers.map(x=>`<button class="${x===bkTier?'p':'s'}" onclick="bkSet('t','${x}')">${x}</button>`).join('');
    const cols=r.brackets.cols;
    head='<tr><th>Projected own</th>'+cols.map(c=>`<th>${esc(c.label)}<br><span class="mu">n=${c.n}</span></th>`).join('')+'</tr>';
    rows=(r.brackets.data[bkView][bkTier]||[]).map(m=>'<tr><td>'+esc(m.bucket)+'</td>'+cols.map(c=>{const x=m.cells[c.key];return x?`<td title="${x.n} of ${x.of} slates">${Number(x.v).toFixed(2)}${x.n<x.of?'*':''}</td>`:'<td class="mu">-</td>'}).join('')+'</tr>').join('');
    note='Average players per lineup in each projected-ownership bracket (lower edge included), across '+({Field:'the whole field','Top 5%':'the top 5% of finishers','Top 1%':'the top 1% of finishers','Top 150':'the 150 best lineups'}[bkTier]||bkTier)+'. Each row adds up to 9 across brackets. n = finished slates behind the column. * = not every slate of that size had a player in that bracket (those slates are left out of the average). No player has been projected above 65%.';
  }else if(bkView=='c5'||bkView=='c10'){
    const scopes=Object.keys(r.compare);if(!scopes.includes(bkScope))bkScope='All slates';
    sub=scopes.map(x=>`<button class="${x===bkScope?'p':'s'}" onclick="bkSet('s','${x}')">${x}</button>`).join('');
    head='<tr><th>Projected own</th><th>Field</th><th>Top 1%</th><th>Diff</th><th>Slates<br>up / down</th><th>Diff /<br>spread</th></tr>';
    rows=((r.compare[bkScope]||{})[bkView=='c5'?'5':'10']||[]).map(m=>{const big=m.z!=null&&Math.abs(m.z)>=2;const cl=m.diff>0?'pos':m.diff<0?'neg':'';
      return `<tr><td>${esc(m.bucket)}</td><td>${m.field.toFixed(2)}</td><td>${m.top1.toFixed(2)}</td><td class="${cl}">${m.diff>0?'+':''}${m.diff.toFixed(2)}</td><td>${m.up} / ${m.down}<span class="mu"> of ${m.n}</span></td><td>${m.z==null?'<span class="mu">-</span>':(big?'<b>':'')+(m.z>0?'+':'')+m.z.toFixed(1)+(big?'</b>':'')}</td></tr>`}).join('');
    note='Slate by slate, how many more (+) or fewer (-) players the top 1% of finishers held in each bracket than the whole field, averaged over slates where the pool had a player in that bracket. Diff / spread is the average difference divided by its standard error: within about +/-2 is indistinguishable from chance, and it is blank with fewer than 3 slates.';
  }else{
    head='<tr><th>Slate</th><th>Date</th><th>Games</th><th>Field lineups</th></tr>';
    const sl=(r.slates||[]).slice().sort((a,b)=>String(b.date||'').localeCompare(String(a.date||''))||Number(b.id)-Number(a.id));
    rows=sl.map(s=>`<tr><td>${esc(s.id)}</td><td>${esc(s.date||'-')}</td><td><b>${s.games}</b></td><td>${Number(s.lineups).toLocaleString()}</td></tr>`).join('');
    note=sl.length+' finished slates in the field corpus. Only slates with imported results and at least 100 field lineups are included.';
  }
  $('bk_sub').innerHTML=sub;$('bk_tbl').innerHTML=head+rows;$('bk_note').textContent=note
}
function renderSt(){
  const r=szData,card=$('st_card');
  if(!r||!r.ok||!r.structure){card.style.display='none';return}
  card.style.display='';const st=r.structure;
  $('st_age').textContent=st.n+' slates'+(r.own_fixed?' (corrected ownership)':'');
  const fm=(k,v)=>v==null?'-':(k.indexOf('$')>=0||k.indexOf('points')>=0||k.indexOf('(%)')>=0?v.toFixed(k.indexOf('$')>=0?0:1):v.toFixed(2));
  const head='<tr><th>Feature</th><th>Field</th><th>Top 1%</th><th>Your builds</th><th>Top 1% vs field</th></tr>';
  const rows=st.rows.map(x=>`<tr><td>${x.feature}</td><td>${fm(x.feature,x.field)}</td><td>${fm(x.feature,x.top1)}</td><td>${fm(x.feature,x.mine)}</td><td>${x.top1>=x.field?'+':''}${fm(x.feature,x.top1-x.field)} <span class="mu">(${x.up} up / ${x.down} down)</span></td></tr>`).join('');
  $('st_tbl').innerHTML=head+rows;
  $('st_note').textContent='Your builds: '+st.n_mine+' of '+st.n+' slates have an archived build. Top 1% is picked by actual results, so stacked lineups are over-represented there by nature; read it as where winners sit, not proof that more is better. Ownership is the projection at build time.'
}
function renderMy(){
  const r=szData,card=$('my_card'),m=r&&r.my_results;
  if(!m){card.style.display='none';return}
  card.style.display='';
  const $$=v=>v==null?'-':'$'+v.toFixed(2),pc=v=>v==null?'-':(v>=0?'+':'')+(100*v).toFixed(1)+'%';
  $('my_age').textContent=m.n+' contests';
  $('my_sum').innerHTML=`<div class="pl"><span>Spent / won</span><span>${$$(m.cost)} / ${$$(m.won)} <span class="mu">(net ${$$(m.net)})</span></span></div>`+
   `<div class="pl"><span>ROI</span><span class="${m.roi>=0?'pos':'neg'}">${pc(m.roi)}</span></div>`+
   `<div class="pl"><span>ROI without your best contest (${esc(m.top_id)}, ${$$(m.top_won)})</span><span class="${(m.roi_ex_top||0)>=0?'pos':'neg'}">${pc(m.roi_ex_top)}</span></div>`+
   `<div class="pl"><span>Contests that returned more than the cost</span><span>${m.n_profit} of ${m.n}</span></div>`+
   `<div class="pl"><span>Median contest return</span><span>${$$(m.median_ret)}</span></div>`;
  $('my_tbl').innerHTML='<tr><th>Slate</th><th>Date</th><th>Field</th><th>Best</th><th>Cashed</th><th>Cost</th><th>Won</th><th>Net</th></tr>'+
   m.rows.slice().reverse().map(x=>{const n=(x.won!=null&&x.cost!=null)?x.won-x.cost:null;
    return `<tr><td>${esc(x.id)}</td><td>${esc(x.date||'')}</td><td>${(x.field||0).toLocaleString()}</td><td>${x.best==null?'-':x.best.toLocaleString()}</td><td>${x.cashed==null?'-':x.cashed+'/'+x.entries}</td><td>${$$(x.cost)}</td><td>${x.won==null?'no prize table':$$(x.won)}</td><td class="${n==null?'mu':(n>=0?'pos':'neg')}">${n==null?'-':(n>=0?'+':'')+n.toFixed(2)}</td></tr>`}).join('');
  $('my_note').textContent='A handful of contests usually decides the total, so judge by the ROI without the best contest and the count of contests that returned more than they cost, not by ROI alone. '+(m.n_noprize?m.n_noprize+' contest(s) have no prize table in the results file and are left out of the totals.':'')
}
async function loadRoi(){
  let r;try{r=await api('/api/roi')}catch(e){$('roi_all').textContent=e.message;return}
  if(!r||!r.ok){$('roi_all').textContent='No results imported yet.';return}
  const m=v=>v==null?'-':(v<0?'-$':'$')+Math.abs(v).toFixed(2),sg=v=>v==null?'-':(v>=0?'+$':'-$')+Math.abs(v).toFixed(2),
   pc=v=>v==null?'-':(v>=0?'+':'')+(100*v).toFixed(1)+'%',cl=v=>v==null?'mu':(v>=0?'pos':'neg'),
   two=(n,p)=>`<span class="${cl(n)}">${sg(n)}</span><br><span class="${cl(p)}" style="font-size:11px">${pc(p)}</span>`,
   bst=b=>b?`${esc(b.id)} <span class="mu">${esc((b.date||'').slice(5))}</span><br><span class="${cl(b.net)}">${sg(b.net)}</span> <span class="${cl(b.roi)}" style="font-size:11px">${pc(b.roi)}</span>`:'-',
   hero=(t,big)=>`<div class="hero"><div><div class="v ${cl(t.roi)}">${pc(t.roi)}</div><div class="l">ROI · net ${sg(t.net)}</div></div>`+
    `<div><div class="v ${cl(t.held_roi)}">${pc(t.held_roi)}</div><div class="l">held out · net ${sg(t.held_net)}</div></div></div>`+
    `<div class="pl"><span>Spent / won</span><span>${m(t.spent)} / ${m(t.won)} <span class="mu">(${t.slates} slates, ${t.entries} entries)</span></span></div>`+
    `<div class="pl"><span>Held out: lineups over $${big}</span><span>${t.held_n?t.held_n+' ('+m(t.held_amt)+')':'none'}</span></div>`+
    `<div class="pl"><span>Biggest slate win</span><span>${t.best?esc(t.best.id)+' '+esc(t.best.date)+': '+sg(t.best.net)+' ('+pc(t.best.roi)+')':'-'}</span></div>`;
  const o=r.overall,W=r.weeks.filter(w=>w.slates>0);
  $('roi_age').textContent='as of '+r.as_of;
  $('roi_all').classList.remove('mu');
  $('roi_all').innerHTML=hero(o,r.big);
  if(W.length){$('roi_wk_lbl').textContent=W[0].label;$('roi_wk').innerHTML=hero(W[0],r.big)}
  $('roi_tbl').innerHTML='<tr><th>Week</th><th>Spent</th><th>Won</th><th>ROI</th><th>Held out</th><th>Biggest slate win</th></tr>'+
   r.weeks.map(w=>w.slates?`<tr><td>${esc(w.label)}<br><span class="mu" style="font-size:11px">${w.slates} slate${w.slates>1?'s':''}</span></td><td>${m(w.spent)}</td><td>${m(w.won)}</td>`+
    `<td>${two(w.net,w.roi)}</td><td>${two(w.held_net,w.held_roi)}${w.held_n?'<br><span class="mu" style="font-size:11px">'+w.held_n+' held ('+m(w.held_amt)+')</span>':''}</td><td>${bst(w.best)}</td></tr>`
    :`<tr><td>${esc(w.label)}</td><td colspan="5" class="mu">no payout data (${esc(w.no_payout.join(', '))})</td></tr>`).join('');
  $('roi_sl').innerHTML='<tr><th>Slate</th><th>Date</th><th>Entries</th><th>Spent</th><th>Won</th><th>Net / ROI</th><th>Best lineup</th></tr>'+
   r.slates.map(x=>`<tr><td>${esc(x.id)}</td><td>${esc(x.date)}</td><td>${x.entries}</td><td>${m(x.spent)}</td><td>${x.won==null?'<span class="mu">no data</span>':m(x.won)}</td>`+
    `<td>${x.won==null?'-':two(x.net,x.roi)}</td><td>${x.best_lineup==null?'-':m(x.best_lineup)}</td></tr>`).join('');
  $('roi_note').textContent='Money is what FanDuel actually paid (the Won column of your entries in each results file, ties already split); spent = entries x entry fee. '+
   (r.no_payout.length?r.no_payout.join(', ')+' have no payout data in the results file and are left out of every total. ':'')+'Updates by itself after every results import.'
}
let lrSlates=[],lrKey='';
async function loadLr(){
  loadSz();
  try{const r=await api('/api/learning/slates');const sl=r.slates||[];const key=sl.map(s=>s.id+':'+s.builds.length).join('|');
    if(key!==lrKey){lrKey=key;lrSlates=sl;const cur=$('lr_slate').value;
      $('lr_slate').innerHTML=sl.length?sl.map(s=>`<option value="${esc(s.id)}">${esc(s.title)}</option>`).join(''):'<option value="">No slates with results yet</option>';
      let saved=cur;if(!saved){try{saved=localStorage.getItem('lr_slate')||''}catch(e){}}
      if(saved&&sl.some(s=>s.id==saved))$('lr_slate').value=saved;
      lrPickSlate()}
    else if(!$('lr_out').innerHTML)lrPickSlate()
  }catch(e){$('lr_out').innerHTML='<div class="card neg">'+esc(e.message)+'</div>'}
}
function lrPickSlate(){
  const id=$('lr_slate').value;try{localStorage.setItem('lr_slate',id)}catch(e){}
  const s=lrSlates.find(x=>x.id==id);
  $('lr_src').innerHTML='<option value="entered">My entered lineups (after late swap)</option>'+((s&&s.builds)||[]).map(b=>`<option value="${esc(b.name)}">What-if: the ${esc(b.label)}${b.swap?'':' build'}</option>`).join('');
  loadLrReport()
}
let lrSeq=0;
async function loadLrReport(){
  const id=$('lr_slate').value;
  if(!id){$('lr_out').innerHTML='<div class="card mu">No finished slates yet. Run import_results.bat after the contest, then reopen this tab.</div>';return}
  const my=++lrSeq;
  $('lr_out').innerHTML='<div class="card mu">Analyzing... the first load of a slate takes a few seconds.</div>';
  try{const r=await api('/api/learning/report?slate='+encodeURIComponent(id)+'&source='+encodeURIComponent($('lr_src').value));
    if(my===lrSeq)renderLr(r)}
  catch(e){if(my===lrSeq)$('lr_out').innerHTML='<div class="card neg">'+esc(e.message)+'</div>'}
}
function lrTbl(cols,rows){
  if(!rows||!rows.length)return '<div class="mu">Nothing to show.</div>';
  return '<div class="scroll"><table><tr>'+cols.map(c=>`<th>${c[0]}</th>`).join('')+'</tr>'+rows.map(r=>'<tr>'+cols.map(c=>`<td>${c[1](r)}</td>`).join('')+'</tr>').join('')+'</table></div>'
}
function renderLr(r){
  if(!r.ok){$('lr_out').innerHTML=`<div class="card">${esc(r.message||'No report available.')}</div>`;return}
  const h=r.head,n=(x,d)=>x==null?'-':Number(x).toFixed(d==null?1:d),pc=x=>x==null?'-':Math.round(x)+'%',$$=x=>x==null?'-':(x<0?'-$':'$')+Math.abs(x).toFixed(2);
  const df=x=>x==null?'-':`<span class="${x>=0?'pos':'neg'}">${x>0?'+':''}${Number(x).toFixed(1)}</span>`;
  const row=(a,b)=>`<div class="pl"><span>${a}</span><span style="text-align:right">${b}</span></div>`;
  let o=`<div class="card"><div class="b">${esc(h.contest)}</div><div class="mu" style="margin-top:3px">${esc(r.label)}</div>`+(r.notes||[]).map(x=>`<div class="mu" style="margin-top:4px">${esc(x)}</div>`).join('')+'</div>';
  o+=`<div class="card"><div class="b" style="margin-bottom:6px">What happened</div>${(r.takeaways||[]).map(x=>`<div style="margin:7px 0;line-height:1.35">&bull; ${esc(x)}</div>`).join('')}</div>`;
  o+=`<div class="card"><div class="b" style="margin-bottom:4px">The numbers</div>`
    +row('Entries in the contest',Number(h.entries).toLocaleString())+row('Paid places',Number(h.paid_places).toLocaleString())
    +row('Cash line (points)',n(h.cash_line))+row('Top lineups line ('+esc(h.top_label)+')',n(h.top_line))+row('Field median / best score',n(h.field_median)+' / '+n(h.top_score))
    +row('Your lineups',h.mine)+row('Your average score',n(h.mine_avg)+(h.gap_to_line!=null?` <span class="mu">(${n(Math.abs(h.gap_to_line))} ${h.gap_to_line>0?'below':'above'} the cash line)</span>`:''))
    +row('Your best finish',Number(h.mine_best_rank).toLocaleString()+' ('+n(h.mine_best_score)+' pts)')+row('Cashed',h.mine_cashed+' of '+h.mine)
    +row('Won / cost / net',`${$$(h.mine_won)} / ${$$(h.mine_cost)} / <span class="${h.mine_net>=0?'pos':'neg'}">${$$(h.mine_net)}</span>`)+'</div>';
  if(r.bands)o+=`<div class="card"><div class="b" style="margin-bottom:4px">Where your lineups landed vs the cash line</div>${r.bands.map(b=>row(b.label,b.n+' <span class="mu">('+Math.round(b.n/h.mine*100)+'%)</span>')).join('')}</div>`;
  o+=`<div class="card"><div class="b">Who was in the cashing lineups</div><div class="mu" style="margin:3px 0 6px">Sorted by how much more often cashing lineups used the player than the whole field did. "Top" = the ${esc(h.top_label)}.</div>`
    +lrTbl([['Player',x=>esc(x.name)],['Field',x=>pc(x.field)],['Cashers',x=>pc(x.cashers)],['Top',x=>pc(x.top)],['You',x=>`<b>${pc(x.mine)}</b>`],['Proj',x=>n(x.proj)],['Actual',x=>n(x.fpts)]],r.who)+'</div>';
  if(r.core){const c=r.core;
    o+=`<div class="card"><div class="b">Chalk core: how many of them did the lineup have?</div><div class="mu" style="margin:3px 0 6px">${c.players.map(esc).join(', ')}</div>`
      +lrTbl([['Core players held',x=>x.hits],['Field lineups',x=>pc(x.field_pct)],['Field cash rate',x=>pc(x.field_cash)],['Your lineups',x=>x.mine_n],['Your cash rate',x=>pc(x.mine_cash)]],c.rows)+'</div>'}
  o+=`<div class="card"><div class="b">Low-owned players the top lineups had</div><div class="mu" style="margin:3px 0 6px">Field ownership 20% or less, but in many of the top lineups.</div>`
    +lrTbl([['Player',x=>esc(x.name)],['Salary',x=>x.salary==null?'-':'$'+Number(x.salary).toLocaleString()],['Actual',x=>n(x.fpts)],['Field',x=>pc(x.field)],['Top',x=>pc(x.top)],['You',x=>`<b>${pc(x.mine)}</b>`],['In pool',x=>r.has_pool?(x.in_pool?'yes ('+n(x.proj)+' proj)':'no'):'-']],r.low)+'</div>';
  o+=`<div class="card"><div class="b">Your biggest overweights vs the field</div><div class="mu" style="margin:3px 0 6px">Players you used at least 10 points more than the field. Diff = actual minus projection.</div>`
    +lrTbl([['Player',x=>esc(x.name)],['You',x=>`<b>${pc(x.mine)}</b>`],['Field',x=>pc(x.field)],['Proj',x=>n(x.proj)],['Actual',x=>n(x.fpts)],['Diff',x=>df(x.diff)]],r.over)+'</div>';
  if(r.misses&&r.misses.length)o+=`<details class="card"><summary>Biggest projection misses (worst 5, best 5)</summary><div style="margin-top:8px">`
    +lrTbl([['Player',x=>esc(x.name)],['Salary',x=>'$'+Number(x.salary).toLocaleString()],['Proj',x=>n(x.proj)],['Actual',x=>n(x.fpts)],['Diff',x=>df(x.diff)],['Field',x=>pc(x.field)],['You',x=>pc(x.mine)]],r.misses)+'</div></details>';
  if(r.own&&r.own.length)o+=`<details class="card"><summary>Ownership estimate misses</summary><div style="margin-top:8px">`
    +lrTbl([['Player',x=>esc(x.name)],['Estimated',x=>pc(x.est)],['Actual',x=>pc(x.actual)],['Off by',x=>df(x.diff)]],r.own)+'</div></details>';
  if(!r.has_pool)o+='<div class="card mu">No archived build was found for this slate, so projections and pool checks are blank.</div>';
  $('lr_out').innerHTML=o
}
async function stop(){const r=await api('/api/stop',{});$('runmsg').textContent=r.message}
async function dl(){
  const tpl = $('entsel').value;
  if(!tpl) { if(!confirm("No entries template selected. Download raw CSV instead?")) return; }
  try{
    const url = '/api/export.csv?k=' + K + (tpl ? '&template=' + encodeURIComponent(tpl) : '');
    const r = await fetch(url);
    if(!r.ok){const j=await r.json().catch(()=>({}));alert(j.error||'export failed');return}
    const blob = await r.blob();
    const file = new File([blob],'FanDuel-Entries.csv',{type:'text/csv'});
    if(navigator.canShare&&navigator.canShare({files:[file]})){
      try{await navigator.share({files:[file],title:'FanDuel Entries'});return}
      catch(e){if(e.name=='AbortError')return}
    }
    const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='FanDuel-Entries.csv';document.body.appendChild(a);a.click();a.remove()
  } catch(e){alert(e.message)}
}
function portOrig(){try{return localStorage.getItem('dfs_port_orig')==='1'}catch(e){return false}}
function portToggle(){try{localStorage.setItem('dfs_port_orig',portOrig()?'0':'1')}catch(e){}loadLu();loadPl()}
function portBanner(d){   // 12/1: which lineups am I looking at - after the late swap, or the original build?
  const p=d&&d.port; if(!p) return '';
  const cur=d.view==='current';
  const what=p.swapped?('after the '+esc(p.when)+' swap · '+p.changed+' of '+p.n+' entries changed'):('your uploaded entries ('+p.n+') · no swap planned yet');
  return '<div class="card" style="border-left:3px solid '+(cur?'var(--ok)':'var(--bad)')+';padding:10px 12px">'+
    (cur?'<b>Showing what you hold now</b> - '+what+(p.swapped?'. Exp% shows the change vs before the swap.':''):'<b>Showing the ORIGINAL build</b> - not what you hold after the swap.')+
    '<br><button class="s" style="margin-top:6px;padding:5px 10px;font-size:12px" onclick="portToggle()">'+(cur?'Show original build':'Show what I hold now')+'</button></div>';
}
async function loadLu(){
  const d=await api('/api/lineups'+(portOrig()?'?orig=1':''));
  $('luport').innerHTML=portBanner(d);
  const el=$('lulist');
  if(!d.lineups.length){el.innerHTML='<div class="card mu">No lineups yet.</div>';return}
  
  // 1. Filter
  const q = ($('luq').value || '').toLowerCase();
  let filtered = d.lineups;
  if (q) filtered = filtered.filter(l => l.players.some(p => p.name.toLowerCase().includes(q)));
  
  if (!filtered.length) {
    el.innerHTML = `<div class="card mu">No lineups found containing "${esc(q)}"</div>`;
    return;
  }

  // 2. Sort
  const sortBy = $('lusort').value;
  if (sortBy === 'proj') filtered.sort((a,b) => b.proj - a.proj);
  else if (sortBy === 'roi') filtered.sort((a,b) => b.roi - a.roi);
  else if (sortBy === 'salary') filtered.sort((a,b) => b.salary - a.salary);

  // 3. Render (same as before)
  el.innerHTML=filtered.map(l=>`
    <div class="card" style="padding:0;overflow:hidden">
      <div onclick="this.nextElementSibling.style.display=this.nextElementSibling.style.display==='none'?'block':'none'" style="padding:12px;display:flex;justify-content:space-between;background:#222;cursor:pointer">
        <span class="b">${d.view==='current'?'Entry':'Lineup'} #${l.n}${l.changed?` <span class="gchip add">${l.changed} swapped</span>`:''}</span>
        <span class="mu">${f0(l.proj,1)}p · ${l.salary!=null?'$'+Number(l.salary).toLocaleString():'-'}${l.roi!=null?` · <span class="${l.roi>=0?'pos':'neg'}">ROI ${l.roi>=0?'+':''}${f0(100*l.roi)}%</span>`:''}</span>
      </div>
      <div style="display:none;padding:10px">
        ${l.players.map(p=>`<div class="pl"><span><span class="sl">${esc(p.slot)}</span>${p.was!=null?`<span class="mu" style="text-decoration:line-through">${esc(p.was)}</span> → <b class="pos">${esc(p.name)}</b>`:esc(p.name)} ${p.name.toLowerCase().includes(q)&&q?'<span class="pos">🎯</span>':''}</span><span class="mu">${p.proj!=null?f0(p.proj,1):'-'}</span></div>`).join('')}
      </div>
    </div>`).join('')
}

async function loadPl(){
  const [p, e] = await Promise.all([api('/api/pool'), api('/api/exposure'+(portOrig()?'?orig=1':''))]);
  const ex = {}, exw = {};
  for (const r of (e.rows || [])) { ex[r.name] = r.exp; if (r.was!=null) exw[r.name] = r.was; }
  $('plport').innerHTML = portBanner(e);
  hasLineups = (e.n || 0) > 0;
  poolRows = (p.rows || []).map(r => Object.assign(r, {exp: ex[r.name] || 0, was: exw[r.name], val: r.value, up: (r.ceil>0&&r.proj>0)?r.ceil/r.proj:0}));
  const ih = p.inhouse || {};
  $('plih').innerHTML = ihLine(ih);
  if (ih.busy) setTimeout(loadPl, 3000);
  if (!plSorted) { sortKey = hasLineups ? 'exp' : 'proj'; sortDir = -1; plSorted = true; }
  rPool();
}
let hasLineups = false, plSorted = false;
function ihLine(m){   // 12/7: in-house projections status + button (Players page)
 const b=`<button class="s" style="width:auto;padding:4px 10px;font-size:12px;margin-left:6px" onclick="makeIH()" ${m.busy?'disabled':''}>${m.busy?'Making...':'Make in-house projections'}</button>`;
 let t=m.file?`In-house projections: ${esc(m.source||'')}${m.made?', made '+esc(m.made):''}${m.report_time?' (NBA report '+esc(m.report_time)+')':''}${m.model?' - '+m.model+' players':''}`:'In-house projections: none for this slate yet';
 if(m.last_error)t+=` - <span class="neg">${esc(m.last_error)}</span>`;
 if(m.error)t+=` - <span class="neg">${esc(m.error)}</span>`;
 return t+b}
async function makeIH(){try{const r=await api('/api/inhouse',{});toast(r.message);setTimeout(loadPl,2500)}catch(e){toast('Error: '+e.message)}}
const ihCls=r=>r.ours_out?'neg':(Math.abs(r.diff)<0.5?'mu':(r.diff>0?'pos':'neg'));
// 12/8: Players page - tap a player: the sim's curve from the last build next to his real games (player_curve.py)
let cvD=null;
async function showCurve(name){
  $('pcv').style.display='flex';
  $('pcvb').innerHTML='<div class="mu">Loading '+esc(name)+'...</div>';
  try{cvD=await api('/api/player_curve?name='+encodeURIComponent(name));rCurve()}
  catch(e){$('pcvb').innerHTML='<div class="pcvh"><span class="neg">Error: '+esc(e.message)+'</span></div>'}
}
function closeCurve(){$('pcv').style.display='none'}
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&$('pcv')&&$('pcv').style.display==='flex')closeCurve()});
const cvPct=x=>x==null?'-':(x>=0.995?'100%':(x<0.005&&x>0?'<1%':Math.round(100*x)+'%'));
function cvGeo(d){
  const sm=d.sim,R=d.real||{},G=(R.games||[]);
  const p99=sm?sm.pct['99']:0,rmax=G.reduce((m,g)=>Math.max(m,g.fd),0);
  let xmax=Math.max(p99,rmax,d.thr[3],20)*1.05;xmax=Math.min(Math.ceil(xmax/10)*10,140);
  const W=340,L=10,PW=W-20,X=v=>L+Math.max(0,Math.min(v,xmax))/xmax*PW;
  const col=9,ncol=Math.floor(PW/col),cnt=new Array(ncol).fill(0),dots=[];
  for(const g of G.filter(g=>g.cur).concat(G.filter(g=>!g.cur))){
    const c=Math.min(ncol-1,Math.max(0,Math.floor((X(g.fd)-L)/col)));dots.push([c,cnt[c]++,g]);}
  const mx=Math.max(1,...cnt);
  const yT=16,yS=118,yD0=130,H2=mx*9+2,yD=yD0+H2,H=yD+20;
  return {sm,R,G,xmax,W,L,PW,X,col,dots,yT,yS,yD,H};
}
function curveSvg(d){
  const g=cvGeo(d),sm=g.sm,X=g.X;
  let s=`<svg id="pcvs" viewBox="0 0 ${g.W} ${g.H}" width="100%" style="display:block;touch-action:pan-y;user-select:none">`;
  if(sm){
    const c=sm.hist.c,w=sm.hist.w,k=[1,2,3,2,1],sc=c.map((v,i)=>{let a=0,b=0;for(let j=-2;j<=2;j++){const q=c[i+j];if(q!=null){a+=q*k[j+2];b+=k[j+2]}}return a/b});
    const top=Math.max(...sc,1e-9);let p=`M${X(0).toFixed(1)},${g.yS}`;
    sc.forEach((v,i)=>{const x=(i+0.5)*w;if(x<=g.xmax)p+=` L${X(x).toFixed(1)},${(g.yS-v/top*(g.yS-g.yT-6)).toFixed(1)}`});
    p+=` L${X(Math.min(sc.length*w,g.xmax)).toFixed(1)},${g.yS} Z`;
    s+=`<path d="${p}" fill="var(--cv1)" fill-opacity=".28" stroke="var(--cv1)" stroke-width="2" stroke-linejoin="round"/>`;
  } else s+=`<text x="${g.W/2}" y="${(g.yS+g.yT)/2}" fill="var(--mu)" font-size="11" text-anchor="middle">No sim curve yet - build first</text>`;
  s+=`<line x1="${g.L}" x2="${g.L+g.PW}" y1="${g.yS}" y2="${g.yS}" stroke="var(--line)"/><line x1="${g.L}" x2="${g.L+g.PW}" y1="${g.yD}" y2="${g.yD}" stroke="var(--line)"/>`;
  let lastLab=-99;
  d.mults.forEach((m,i)=>{const t=d.thr[i];if(t>g.xmax)return;const x=X(t);
    s+=`<line x1="${x.toFixed(1)}" x2="${x.toFixed(1)}" y1="${g.yT}" y2="${g.yD}" stroke="var(--mu)" stroke-opacity=".55" stroke-dasharray="3 3"/>`;
    if(x-lastLab>=15){s+=`<text x="${x.toFixed(1)}" y="11" fill="var(--mu)" font-size="10" text-anchor="middle">${m}x</text>`;lastLab=x}});
  const px=X(d.proj);
  s+=`<line x1="${px.toFixed(1)}" x2="${px.toFixed(1)}" y1="${g.yT}" y2="${g.yS}" stroke="var(--tx)" stroke-opacity=".75" stroke-width="1.5"/><text x="${(px+3).toFixed(1)}" y="${g.yS-4}" fill="var(--tx)" font-size="10">proj</text>`;
  for(const [c,r,gm] of g.dots){const cx=g.L+c*g.col+g.col/2,cy=g.yD-5-r*9;
    s+=gm.cur?`<circle cx="${cx}" cy="${cy}" r="4" fill="var(--cv2)" stroke="var(--card)" stroke-width="1"/>`:`<circle cx="${cx}" cy="${cy}" r="3.25" fill="none" stroke="var(--cv2)" stroke-width="1.5"/>`}
  const step=g.xmax<=80?10:20;
  for(let v=0;v<=g.xmax;v+=step)s+=`<text x="${X(v).toFixed(1)}" y="${g.yD+14}" fill="var(--mu)" font-size="10" text-anchor="middle">${v}</text>`;
  s+=`<line id="pcvl" x1="0" x2="0" y1="${g.yT}" y2="${g.yD}" stroke="var(--tx)" stroke-width="1" style="display:none"/>`;
  s+=`<rect x="${g.L}" y="0" width="${g.PW}" height="${g.H}" fill="transparent" onpointerdown="cvMove(event)" onpointermove="cvMove(event)"/></svg>`;
  return s;
}
function cvSimAtLeast(sm,v){   // share of sims scoring v or more (from the 2-pt histogram; 0 pts = did not play)
  if(!sm)return null;if(v<=0)return 1;const c=sm.hist.c,w=sm.hist.w;let a=0;
  c.forEach((q,i)=>{const lo=i*w,hi=lo+w;if(lo>=v)a+=q;else if(hi>v)a+=q*(hi-v)/w});return a}
function cvMove(e){
  const d=cvD;if(!d||!d.ok)return;const g=cvGeo(d),svg=$('pcvs'),b=svg.getBoundingClientRect();
  const xs=(e.clientX-b.left)/b.width*g.W,v=Math.max(0,Math.min(g.xmax,(xs-g.L)/g.PW*g.xmax));
  const l=$('pcvl');l.setAttribute('x1',xs);l.setAttribute('x2',xs);l.style.display='';
  const G=g.G,cur=G.filter(x=>x.cur),old=G.filter(x=>!x.cur),n=(a)=>a.filter(x=>x.fd>=v).length;
  let t=`<b>${v.toFixed(1)}+ pts</b> (${(v/(d.salary/1000)).toFixed(1)}x): sim ${g.sm?cvPct(cvSimAtLeast(g.sm,v)):'-'}`+
    ` · this season ${n(cur)} of ${cur.length} games · last season ${n(old)} of ${old.length}`;
  let near=null;for(const x of G)if(Math.abs(x.fd-v)<=g.xmax/60&&(!near||Math.abs(x.fd-v)<Math.abs(near.fd-v)))near=x;
  if(near)t+=`<br>Game: ${esc(near.date)} ${esc(near.vs)} - ${near.fd} pts in ${near.min} min`;
  $('pcvr').innerHTML=t;
}
function rCurve(){
  const d=cvD,cl='';
  if(!d.ok){$('pcvb').innerHTML=`<div class="pcvh"><span class="neg">${esc(d.error||'Not available')}</span>${cl}</div>`;return}
  const row=poolRows.find(r=>r.name===d.name)||{},R=d.real||{},sm=d.sim,G=R.games||[];
  let h=`<div class="pcvh"><div><b>${esc(d.name)}</b> <span class="mu">${esc(d.team)}${d.opp?' vs '+esc(d.opp):''} · $${f0(d.salary/1000,1)}k · proj ${f0(d.proj,1)} · ${f0(d.minutes)} min · own ${f0(d.own)}%${hasLineups?' · our exp '+f0(row.exp)+'%':''}${d.play<0.995?' · plays '+Math.round(d.play*100)+'%':''}</span></div>${cl}</div>`;
  h+=curveSvg(d);
  h+=`<div class="mu" style="font-size:11px;margin:2px 2px 0"><span class="cvsw" style="background:var(--cv1)"></span>${sm?esc(d.sim_note)+', '+sm.n+' runs':esc(d.sim_note)}`+
     `<br><svg width="10" height="10" style="vertical-align:-1px;margin-right:4px"><circle cx="5" cy="5" r="4" fill="var(--cv2)"/></svg>Real games this season (${G.filter(x=>x.cur).length})`+
     ` &nbsp;<svg width="10" height="10" style="vertical-align:-1px;margin-right:4px"><circle cx="5" cy="5" r="3.25" fill="none" stroke="var(--cv2)" stroke-width="1.5"/></svg>last season (${G.filter(x=>!x.cur).length}) - one dot per game. Dashed lines = 2x-7x of tonight's salary.</div>`;
  h+='<div id="pcvr" class="mu pcvr">Drag across the chart to read the chance of reaching any score.</div>';
  h+='<div class="scroll"><table class="pcvt"><tr><th style="text-align:left">Chance of</th>'+d.mults.map(m=>`<th>${m}x</th>`).join('')+'</tr>';
  h+='<tr><td class="mu">pts needed</td>'+d.thr.map(t=>`<td class="mu">${f0(t,1)}</td>`).join('')+'</tr>';
  h+='<tr><td><span class="cvsw" style="background:var(--cv1)"></span><b>Sim</b></td>'+d.mults.map((m,i)=>`<td><b>${sm?cvPct(sm.probs[i]):'-'}</b></td>`).join('')+'</tr>';
  for(const r of (R.rows||[]))h+=`<tr><td style="text-align:left;white-space:normal">${esc(r.label)} <span class="mu">(${r.n}${r.n?', '+f0(r.avg_min)+' min':''})</span></td>`+d.mults.map((m,i)=>`<td>${r.n?cvPct(r.probs[i]):'-'}</td>`).join('')+'</tr>';
  h+='</table></div>';
  h+='<div class="scroll"><table class="pcvt"><tr><th style="text-align:left">Spread (FD pts)</th><th>Median</th><th>90th</th><th>Top</th></tr>';
  if(sm)h+=`<tr><td style="text-align:left">Sim <span class="mu">(top = 99th pct; 95th = ceiling ${f0(sm.pct['95'],1)})</span></td><td>${f0(sm.pct['50'],1)}</td><td>${f0(sm.pct['90'],1)}</td><td>${f0(sm.pct['99'],1)}</td></tr>`;
  for(const r of (R.rows||[]))if(r.n)h+=`<tr><td style="text-align:left;white-space:normal">${esc(r.label)} <span class="mu">(top = best game)</span></td><td>${f0(r.median,1)}</td><td>${f0(r.p90,1)}</td><td>${f0(r.max,1)}</td></tr>`;
  h+='</table></div>';
  if(sm&&sm.zero>=0.005)h+=`<div class="mu" style="font-size:11px;margin-top:4px">Sim: 0 pts (does not play) in ${cvPct(sm.zero)} of runs - counted in the chances, not drawn.</div>`;
  if(!R.found)h+=`<div class="mu" style="margin-top:4px">${esc(R.note||'No real games found.')}</div>`;
  h+=`<div style="margin-top:8px">Max% <input type="number" inputmode="decimal" class="lim" style="width:56px" value="${row.max!=null?Math.round(row.max*1000)/10:''}" data-n="${esc(d.name)}" onchange="setLimit(this.dataset.n,'max',this.value)"> <span class="mu" style="font-size:11px">same box as the Max% column (applies to the next build)</span></div>`;
  h+=`<div class="mu" style="font-size:11px;margin-top:6px">Multiples use tonight's salary for every game. Real games: NBA box scores${R.logs_through?' through '+esc(R.logs_through):''}, FD pts = PTS + 1.2 REB + 1.5 AST + 3 STL + 3 BLK - TOV. The sim is the build's own (after the upside trim and play chance).</div>`;
  $('pcvb').innerHTML=h;
}
function sortBy(k){if(sortKey==k)sortDir=-sortDir;else{sortKey=k;sortDir=(k=='name')?1:-1}rPool()}
function rPool(){
  const q=($('plq').value||'').toLowerCase();
  let rows=poolRows.filter(r=>!q||(r.name+' '+r.team).toLowerCase().includes(q));
  if (hideHealthy) rows = rows.filter(r => r.play < 0.995);
  const key = r => sortKey=='max' ? (r.max==null ? -1 : r.max) : (sortKey=='diff' ? (r.diff==null ? (sortDir>0?Infinity:-Infinity) : r.diff) : r[sortKey]);
  rows.sort((a,b)=>{
    const x=key(a), y=key(b);
    const c = (x>y)-(x<y);
    return c ? sortDir*c : (b.proj - a.proj);
  });
  const th=(k,t,c='')=>`<th class="${c}" onclick="sortBy('${k}')" style="cursor:pointer;color:${sortKey===k?'var(--ac)':'var(--mu)'}">${t}${sortKey===k?(sortDir>0?' ▲':' ▼'):''}</th>`;
  const inp=(r,t,v)=>`<input type="number" inputmode="decimal" class="lim" value="${v}" data-n="${esc(r.name)}" onchange="setLimit(this.dataset.n,'${t}',this.value)">`;
  $('pltb').innerHTML='<tr>'+th('name','Player')+th('salary','Sal')+th('proj','Proj')+th('diff','Diff')+th('val','Val')+th('own','Own%')+th('ceil','Ceil')+th('up','Up')+th('exp','Exp%')+th('play','Play','c-play')+th('min','Min%')+th('max','Max%')+'</tr>'+
  rows.map(r=>{
    const playPct = r.play >= 0.995 ? '100%' : Math.round(r.play*100)+'%';
    const playClass = r.play < 0.995 ? 'risk' : 'mu';
    const hasL = r.min>0 || r.max!=null;
    return `
    <tr class="${hasL?'hasl':''}">
      <td><span class="pname" data-n="${esc(r.name)}" onclick="showCurve(this.dataset.n)">${esc(r.name)}</span> <span class="mu">${esc(r.team)}</span> ${r.play<0.995?`<span class="rtag">${playPct}</span>`:''}</td>
      <td>${f0(r.salary/1000,1)}k</td>
      <td>${f0(r.proj,1)}${r.ours!=null?`<br><span class="${ihCls(r)}" style="font-size:10px">${r.ours_out?'ours OUT':'ours '+f0(r.ours,1)}</span>`:''}</td>
      <td class="${r.diff==null?'mu':ihCls(r)}">${r.diff==null?'-':(r.diff>0?'+':'')+f0(r.diff,1)}</td>
      <td style="color:var(--ok)">${f0(r.val,2)}</td>
      <td>${f0(r.own)}</td>
      <td>${r.ceil>0?f0(r.ceil,1):'-'}</td>
      <td class="mu">${r.ceil>0&&r.proj>0?f0(r.ceil/r.proj,2)+'x':'-'}</td>
      <td>${hasLineups?f0(r.exp)+(r.was!=null&&Math.abs(r.exp-r.was)>=0.5?`<br><span class="${r.exp>r.was?'pos':'neg'}" style="font-size:10px">${r.exp>r.was?'+':''}${f0(r.exp-r.was)}</span>`:''):'-'}</td>
      <td class="c-play ${playClass}" style="font-size:11px">${playPct}</td>
      <td>${inp(r,'min',r.min?r.min*100:'')}</td>
      <td>${inp(r,'max',r.max!=null?r.max*100:'')}</td>
    </tr>`
  }).join('')||'<tr><td colspan="12" class="mu" style="text-align:center">No players match filter</td></tr>'
}

async function setLimit(name,type,val){
  const payload={name:name};
  if(type=='min')payload.min=val?parseFloat(val)/100:0;else payload.max=val?parseFloat(val)/100:null;
  // keep the other side of the limit when only one box was edited
  const row=poolRows.find(r=>r.name===name);
  if(row){
    if(type=='min'){payload.max=row.max;} else {payload.min=row.min||0;}
  }
  try{
    await api('/api/limits',payload);
    if(row){ if(type=='min')row.min=payload.min; else row.max=payload.max; }
    rPool();
  }catch(e){alert("Error saving limit")}
}
let gmData=null, gmOpen={}, gmMissing=false;
async function loadGm(){
  try{gmData=await api('/api/games')}catch(e){$('gmbody').innerHTML='<div class="card mu">Could not load the slate: '+esc(e.message)+'</div>';return}
  rGm();
}
function gmTog(k,o){gmOpen[k]=o}
function gmToggleMissing(){
  gmMissing=!gmMissing;
  $('gmMissBtn').style.background=gmMissing?'var(--bad)':'#34343c';
  $('gmMissBtn').textContent=gmMissing?'Showing missing':'Missing only';
  rGm();
}
function gmRow(p,nl){
  const inp=(t,v)=>`<input type="number" inputmode="decimal" class="lim" value="${v}" data-n="${esc(p.name)}" onchange="gmLimit(this.dataset.n,'${t}',this.value)">`;
  const btn=(label,fn,nm)=>`<button class="s" style="padding:3px 8px;font-size:11px" data-n="${esc(nm)}" onclick="${fn}(this.dataset.n)">${label}</button>`;
  if(p.in_pool){
    const hasL=p.min>0||p.max!=null;
    return `<tr class="${hasL?'hasl':''}"><td>${esc(p.name)} <span class="mu">${esc(p.pos)}</span>${p.play<0.995?` <span class="rtag" style="display:inline">${Math.round(p.play*100)}%</span>`:''}${p.added?` <span class="gchip add">added</span> `+btn('Take out','gmTakeOut',p.dff_name||p.name):''}</td>`+
      `<td>${p.salary?f0(p.salary/1000,1)+'k':'-'}</td><td>${f0(p.proj,1)}</td><td>${p.own==null?'-':f0(p.own)}</td><td>${nl>0?f0(p.exp):'-'}</td>`+
      `<td>${inp('min',p.min?p.min*100:'')}</td><td>${inp('max',p.max!=null?p.max*100:'')}</td></tr>`;
  }
  return `<tr><td>${esc(p.name)} <span class="mu">${esc(p.pos)}</span></td><td>${p.salary?f0(p.salary/1000,1)+'k':'-'}</td>`+
    `<td class="mu">${p.proj!=null?f0(p.proj,1):'-'}</td><td colspan="4" style="text-align:left;white-space:normal">`+
    `<span class="gchip ${p.kind}">${esc(p.reason)}</span>`+
    (p.override?' '+btn('Put back','gmPutBack',p.name):'')+
    (p.kind=='low'?' '+btn('Put in pool','gmPutIn',p.dff_name||p.name):'')+
    (p.kind=='add'?' '+btn('Take out','gmTakeOut',p.dff_name||p.name):'')+`</td></tr>`;
}
async function gmInclude(name,on){
  try{const r=await api('/api/pool_include',{name:name,on:on});toast(r.message||'Saved');loadGm()}
  catch(e){alert('Could not save: '+e.message)}
}
function gmPutIn(n){return gmInclude(n,true)}
function gmTakeOut(n){return gmInclude(n,false)}
function rGm(){
  const g=gmData; if(!g)return;
  if(g.error){$('gmbody').innerHTML='<div class="card mu">'+esc(g.error)+'</div>';$('gmsum').textContent='';return}
  const q=($('gmq').value||'').toLowerCase(), sm=g.summary||{};
  const src=g.source=='results'?`the pool from your last build (${g.n_lineups} lineups)`:(g.source=='preview'?'the preview pool (no build yet)':'no pool loaded');
  $('gmsum').innerHTML=`<b>${sm.in_pool||0}</b> of ${sm.total||0} players on the slate are in your pool &middot; ${sm.out||0} out &middot; ${sm.low||0} under Min Projection (${g.min_projection}) &middot; ${sm.none||0} with no projection.${sm.add?` ${sm.add} added by you, joining your next build.`:''}<br>Showing ${src}. Min%/Max% are saved as you type and only apply to players in the pool.`;
  let html='';
  for(const gm of g.games){
    let inner='', any=false;
    for(const t of gm.teams){
      const rows=t.players.filter(p=>(!q||(p.name+' '+t.team).toLowerCase().includes(q))&&(!gmMissing||!p.in_pool));
      if(!rows.length)continue;
      any=true;
      inner+=`<div class="b" style="margin:10px 2px 4px">${esc(t.team)} <span class="mu">&middot; ${t.n_pool} of ${t.n} in pool${t.imp!=null?' &middot; implied '+f0(t.imp,1):''}</span></div>`+
        `<div class="scroll"><table class="pooltb"><tr><th>Player</th><th>Sal</th><th>Proj</th><th>Own%</th><th>Exp%</th><th>Min%</th><th>Max%</th></tr>`+
        rows.map(p=>gmRow(p,g.n_lineups)).join('')+`</table></div>`;
    }
    if(!any)continue;
    const open=(q||gmMissing)?true:!!gmOpen[gm.game];
    const meta=[gm.total!=null?'O/U '+f0(gm.total,1):'',gm.fav?gm.fav+' '+f0(gm.spread,1):'',gm.n_pool+'/'+gm.n+' in pool'].filter(Boolean).join(' &middot; ');
    html+=`<details class="card" ${open?'open':''} ontoggle="gmTog('${esc(gm.game)}',this.open)"><summary>${esc(gm.game.replace('@',' @ '))} <span class="mu">${meta}</span></summary>${inner}</details>`;
  }
  $('gmbody').innerHTML=html||'<div class="card mu" style="text-align:center">No players match</div>';
}
async function gmLimit(name,type,val){
  let row=null;
  for(const gm of gmData.games)for(const t of gm.teams)for(const p of t.players)if(p.name===name)row=p;
  const payload={name:name};
  if(type=='min'){payload.min=val?parseFloat(val)/100:0;payload.max=row?row.max:null}
  else{payload.max=val?parseFloat(val)/100:null;payload.min=row?(row.min||0):0}
  try{await api('/api/limits',payload);if(row){row.min=payload.min;row.max=payload.max}rGm()}catch(e){alert('Error saving limit')}
}
async function gmPutBack(name){
  try{const r=await api('/api/override',{name:name,clear:true});toast(r.message||'Override cleared');loadGm()}
  catch(e){alert('Could not clear the override: '+e.message)}
}
async function resetExposure() {
  if(!confirm("Are you sure you want to clear all Min/Max limits?\n\nThe app will use your global settings for exposure.")) return;
  try {
    await api('/api/reset_limits', {});
    toast("All limits reset to default!");
    loadPl();
  } catch(e) {
    alert("Error resetting limits: " + e.message);
  }
}


function repDetInit(){
  for (const id of ['repdet','learndet']) {
    const el=$(id); if(!el) continue;
    try { const v=localStorage.getItem('det_'+id); if(v!==null) el.open=(v==='1'); } catch(e){}
    el.addEventListener('toggle',()=>{ try{localStorage.setItem('det_'+id, el.open?'1':'0')}catch(e){} });
  }
}
repDetInit();
async function loadRs(){
  const d=await api('/api/report');
  $('simrep').textContent=d.report;
  loadLc();
}
async function loadLc(){   // 12/1: last imported contest - you (held + build) vs the real top 1% and the field; updates on each import
  const el=$('lcbox');if(!el)return;
  let d;try{d=await api('/api/last_contest')}catch(e){el.textContent='Could not load: '+e.message;return}
  if(!d.ok){el.textContent=d.message||'No imported results yet.';return}
  const m=x=>x==null?'-':'$'+Number(x).toFixed(2),sg=(x,k=0)=>x==null?'-':(x>0?'+':'')+Number(x).toFixed(k);
  const S=d.shape,H=d.held,B=d.build,V=d.swap_value;
  const rows=[['Salary','salary',0],['Ownership (real)','own',0],['Studs $9K+','studs',2],['Mid $6K-8K','mid',2],['Under-5% owned','low',2],['Biggest stack','stack',2],['Games covered','games',2]];
  const f=(x,k)=>x==null?'-':(k==0?Math.round(x).toLocaleString():Number(x).toFixed(k));
  let h='<div><b>Slate '+esc(d.slate)+'</b> · '+esc(d.contest||'')+' · '+Number(d.entries).toLocaleString()+' entries</div>';
  h+='<div class="scroll" style="margin-top:6px"><table style="font-size:13px"><tr><th style="text-align:left"></th><th>Field</th><th>Top 1%</th><th>Held</th><th>Build</th></tr>'+
    rows.map(r=>{const t=S.top1[r[1]],y=S.held[r[1]];const off=t!=null&&y!=null&&Math.abs(y-t)>(r[2]==0?(r[1]=='salary'?150:15):0.3);
      return '<tr><td style="text-align:left">'+r[0]+'</td><td class="mu">'+f(S.field[r[1]],r[2])+'</td><td><b>'+f(t,r[2])+'</b></td><td'+(off?' style="color:var(--warn)"':'')+'>'+f(y,r[2])+'</td><td class="mu">'+f(S.build[r[1]],r[2])+'</td></tr>'}).join('')+'</table></div>';
  h+='<div class="mu" style="margin-top:4px">Orange = your held lineups are far from the top 1% on that line. One slate is noise - look for the same gap across many.</div>';
  h+='<div class="pl" style="margin-top:8px"><span>What you held</span><span>'+H.cashed+' cashed · top-1% '+H.top1+' · won <b>'+m(H.won)+'</b></span></div>';
  h+='<div class="pl"><span>Build as built <span class="mu">('+esc(d.ref_label)+')</span></span><span>'+B.cashed+' cashed · top-1% '+B.top1+' · won '+m(B.won)+'</span></div>';
  h+='<div class="pl"><span><b>Swap value</b>'+(d.n_swapped!=null?' <span class="mu">('+d.n_swapped+' entries swapped)</span>':'')+'</span><span class="'+((V.won||0)>=0?'pos':'neg')+'">'+(V.won==null?'-':(V.won>=0?'+':'-')+'$'+Math.abs(V.won).toFixed(2))+' · '+sg(V.avg,1)+' pts/lineup · '+sg(V.cashed)+' cashes</span></div>';
  h+='<div class="mu" style="margin-top:4px">Held = your real entries (after late swap and any edits). Build = the build they came from, graded as if entered unchanged. Setups are judged on the build; swap value shows what the swap was worth.</div>';
  el.innerHTML=h;
}
function lab(p){return p<=0.1?'OUT':p>=0.95?'ACTIVE':Math.round(p*100)+'%'}
function rAlerts(){$('alerts').innerHTML=S.alerts.map(a=>`<div class="card al ${a.new>a.old?'up':(a.new>0.1?'dn':'')}"><div class="b">${esc(a.name)}: ${lab(a.old)} → ${lab(a.new)}</div><div class="mu">${a.lineups?a.lineups+' lineups · ':''}${Math.max(0,Math.round((S.now-a.t)/60))} min ago</div></div>`).join('')}
async function clearOv(){
  const n=Object.keys(window._ov||{}).length;
  if(!n){toast('No manual overrides');return}
  if(!confirm(`Clear all ${n} manual override(s)? Players go back to what the news feed says.`))return;
  const r=await api('/api/override',{clear_all:true});toast(r.message);loadNews();poll();
}
async function loadNews(){
  const d=await api('/api/news');
  window._ov=d.overrides||{};
  const ov=Object.entries(window._ov).sort((a,b)=>a[1]-b[1]);
  $('ovn').textContent='('+ov.length+')';
  $('ovlist').innerHTML=ov.length?ov.map(([k,v])=>`${esc(k)} <b style="color:${v<0.5?'var(--bad)':'var(--tx)'}">${Math.round(v*100)}%</b>`).join(' · '):'None - the news feed decides who plays.';
  rAlerts();seen();
  $('mon').textContent=d.monitor.running?'Watching news...':'Monitor off';
  if(d.monitor.topic&&!$('mtop').value)$('mtop').value=d.monitor.topic;
  if(d.monitor.interval)$('mint').value=d.monitor.interval;
  
  if (d.injuries && d.injuries.length > 0) {
    $('inj').innerHTML = d.injuries.map((r,i)=>`
      <div class="pl" onclick="setP(${i})">
        <span>${esc(r.name)} <span class="mu">${esc(r.team)}</span></span>
        <span class="${r.prob<0.995?'risk':''}">${esc(r.status)} · ${Math.round(r.prob*100)}%</span>
      </div>`).join('');
    window._inj=d.injuries;
  } else {
    $('inj').innerHTML = '<div class="mu">No news loaded yet. Tap "Refresh News" above to pull the latest injury report.</div>';
  }
}
async function fetchNews(){
  const btn = event.target;
  const oldText = btn.textContent;
  btn.textContent = 'Fetching...';
  btn.disabled = true;
  try {
    const r = await api('/api/news/fetch', {});
    toast(r.message);
    await loadNews(); // Reload the UI with the new data
  } catch(e) {
    toast("Error: " + e.message);
  } finally {
    btn.textContent = oldText;
    btn.disabled = false;
  }
}
async function setP(i){const r=window._inj[i];const v=prompt('Play % for '+r.name,Math.round(r.prob*100));if(v===null)return;
 await api('/api/override',{name:r.name,prob:parseFloat(v)/100});loadNews()}
async function quick(){const t=$('qtx').value.trim();if(!t)return;const r=await api('/api/override',{text:t});$('qmsg').textContent=r.message;$('qtx').value='';loadNews()}
async function mon(a){const r=await api('/api/monitor',{action:a,interval:$('mint').value,topic:$('mtop').value});$('qmsg').textContent=r.message;loadNews();poll()}

async function upSwap(inp){const f=inp.files[0];if(!f)return;try{const r=await api('/api/swap/upload?name='+encodeURIComponent(f.name),await f.arrayBuffer(),true);$('swmsg').textContent=r.message}catch(e){$('swmsg').textContent=e.message}inp.value='';loadSwap()}
async function newsPreview(){try{const r=await api('/api/news_preview',{});$('npmsg').textContent=r.message;if(r.ok)setTimeout(npPoll,1500)}catch(e){$('npmsg').textContent=e.message}}
async function npPoll(){try{const d=await api('/api/news_preview/state');if(d.status==='running'){$('npmsg').textContent='running since '+d.started+' ...';setTimeout(npPoll,2000);return}if(d.status==='done'){$('npmsg').textContent='as of '+d.done+' (also saved in experiments/out/news_preview.txt)';const o=$('npout');o.textContent=d.text;o.style.display='block'}}catch(e){$('npmsg').textContent=e.message}}
async function planSwap(){try{const r=await api('/api/swap/plan',{mode:$('swmode').value,risk_prob:$('swrisk').value});$('swmsg').textContent=r.message;poll();setTimeout(loadSwap,2500)}catch(e){$('swmsg').textContent=e.message}}
async function dlSwap(){try{const r=await fetch('/api/swap/export.csv?k='+K);if(!r.ok)return;const blob=await r.blob();
 const file=new File([blob],'entries_after_swaps.csv',{type:'text/csv'});
 if(navigator.canShare&&navigator.canShare({files:[file]})){try{await navigator.share({files:[file]});return}catch(e){if(e.name=='AbortError')return}}
 const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='entries_after_swaps.csv';document.body.appendChild(a);a.click();a.remove()}catch(e){alert(e.message)}}
async function loadSwap(){const d=await api('/api/swap/state');
 $('swfile').textContent=d.loaded?(d.name+' - '+d.n_entries+' entries'):'No entries file uploaded';
 try{const e=d.eta,m=$('swmode').value;let t='';
  if(e&&e.live)t='⏱ '+e.live.text;
  else if(e&&e[m]&&d.loaded)t='⏱ Estimated time: about '+e[m].text+' (typically '+e[m].range+'; '+e[m].basis+')';
  $('swtimer').textContent=t}catch(x){}
 let h='';if(d.summary)h+=`<div class="card"><div class="b">${esc(d.summary)}</div><button class="p full" style="margin-top:8px" onclick="dlSwap()">Download CSV</button></div>`;
 if(d.port&&d.port.moves){const P=d.port;   // 12/1: what the swap did to your portfolio
  h+='<div class="card"><div class="b">What this swap changed</div><div class="mu" style="margin:2px 0 6px">'+P.changed+' of '+P.n+' entries changed. Lineups and Players tabs now show these lineups.</div>'+
   P.checks.map(c=>'<div class="pl"><span>'+(c.ok?'✅ ':'⚠️ ')+esc(c.label)+'</span><span class="mu" style="text-align:right;white-space:normal">'+esc(c.text)+'</span></div>').join('')+
   '<div class="mu" style="margin-top:8px">BIGGEST EXPOSURE MOVES</div>'+(P.moves.length?P.moves.map(m=>'<div class="pl"><span>'+esc(m.name)+'</span><span>'+f0(m.before)+'% → <b>'+f0(m.after)+'%</b> <span class="'+(m.after>m.before?'pos':'neg')+'">'+(m.after>m.before?'+':'')+f0(m.after-m.before)+'</span></span></div>').join(''):'<div class="mu">none</div>')+'</div>';}
 if(d.rules_report)h+=`<div class="card"><details open><summary>Swap rule check</summary><pre style="margin-top:8px;white-space:pre-wrap">${esc(d.rules_report)}</pre></details></div>`;
 h+=d.plan.map(p=>`<div class="card"><div class="b">Entry ${p.entry}</div>`+(p.changes.length?p.changes.map(c=>`<div class="pl"><span><span class="sl">${esc(c[0])}</span>${esc(c[1])} → <b>${esc(c[2])}</b></span><span class="mu">${esc(c[3])}</span></div>`).join(''):`<div class="mu">${esc(p.status)}</div>`)+'</div>').join('');
 $('swres').innerHTML=h;if(d.running)setTimeout(loadSwap,2500)}
async function refreshDFF(){
  const btn = event.target;
  const oldText = btn.textContent;
  btn.textContent = 'Scraping DFF...';
  btn.disabled = true;
  try {
    const r = await api('/api/refresh_dff', {});
    $('runmsg').textContent = r.message;
    if (r.ok) { poll(); } // reload the slate selector
  } catch(e) {
    $('runmsg').textContent = 'Error: ' + e.message;
  } finally {
    btn.textContent = oldText;
    btn.disabled = false;
  }
}
async function loadLatestArchive() {
    const btn = event.target;
    const oldText = btn.textContent;
    btn.textContent = 'Searching Archive...';
    btn.disabled = true;
    try {
        const r = await api('/api/load_latest_archive', {});
        $('runmsg').textContent = r.message;
        if (r.ok) { poll(); }
    } catch (e) {
        $('runmsg').textContent = 'Error: ' + e.message;
    } finally {
        btn.textContent = oldText;
        btn.disabled = false;
    }
}
async function syncTemplate(){
  const btn = event.target;
  const oldText = btn.textContent;
  btn.textContent = 'Searching Downloads...';
  btn.disabled = true;
  try {
    const r = await api('/api/sync_template', {});
    $('runmsg').textContent = r.message;
    if (r.ok) { poll(); } // reload the template dropdown
  } catch(e) {
    $('runmsg').textContent = 'Error: ' + e.message;
  } finally {
    btn.textContent = oldText;
    btn.disabled = false;
  }
}
async function syncEntries(){
  const btn = event.target;
  const oldText = btn.textContent;
  btn.textContent = 'Searching Downloads...';
  btn.disabled = true;
  try {
    const r = await api('/api/sync_entries', {});
    $('runmsg').textContent = r.message;
    if (r.ok) { 
      // Force instant reload of the state and dropdown
      S = await api('/api/state'); 
      const entryFiles = S.files.filter(f => f.name.toLowerCase().includes('entries') || f.name.toLowerCase().includes('upload'));
      fillSel('entsel', entryFiles.length > 0 ? entryFiles : S.files, "");
      toast("Template Synced!"); 
    }
  } catch(e) {
    $('runmsg').textContent = 'Error: ' + e.message;
  } finally {
    btn.textContent = oldText;
    btn.disabled = false;
  }
}
async function syncSwapEntries() {
  const btn = event.target;
  const oldText = btn.textContent;
  btn.textContent = 'Searching...';
  btn.disabled = true;
  try {
    const r = await api('/api/sync_swap_entries', {});
    $('swmsg').textContent = r.message;
    if (r.ok) { toast("Swap Entries Synced!"); loadSwap(); }
  } catch(e) {
    $('swmsg').textContent = 'Error: ' + e.message;
  } finally {
    btn.textContent = oldText;
    btn.disabled = false;
  }
}

// --- Backtest v2 (scorecard, scopes, compare, calibration) ---
let BT=null,btShown=null,btPolling=false,btExRows=[],btSortKey='diff',btSortDir=-1;
const btF={
 pct2:v=>v==null?'-':(v*100).toFixed(2)+'%',
 pct1:v=>v==null?'-':(v*100).toFixed(1)+'%',
 fin:v=>v==null?'-':'top '+(v*100).toFixed(0)+'%',
 fin2:v=>v==null?'-':'top '+(v*100).toFixed(2)+'%',
 roi:v=>v==null?'-':(v>=0?'+':'')+v.toFixed(0)+'%'
};
const btD=(fmt,v)=>v==null?'-':(fmt=='roi'?(v>=0?'+':'')+v.toFixed(1)+' pts':(v>=0?'+':'')+(v*100).toFixed(2)+' pts');
const btT=s=>{if(s==null)return '-';s=Math.round(s);const h=Math.floor(s/3600),m=Math.floor(s%3600/60),x=s%60;return h?`${h}:${String(m).padStart(2,'0')}:${String(x).padStart(2,'0')}`:`${m}:${String(x).padStart(2,'0')}`};
const btLab={holdout:'holdout',tuning:'tuning (in-sample)',new:'new',excluded:'tiny slate'};
const btSg=v=>v==null?'-':(v>=0?'+':'')+v.toFixed(2);

function btScopeUi(){$('btonebox').style.display=$('btscope').value=='one'?'block':'none'}

async function loadBt(){
  try{BT=await api('/api/bt2/slates')}catch(e){$('btmsg').textContent='Error: '+e.message;return}
  const cur=$('btsel').value;
  $('btsel').innerHTML=BT.slates.map(s=>`<option value="${s.slate_id}">${s.slate_id}${s.date?' · '+s.date:''} · ${btLab[s.label]||s.label}</option>`).join('');
  if(cur)$('btsel').value=cur;else if(BT.slates.length)$('btsel').value=BT.slates[BT.slates.length-1].slate_id;
  btScopeUi();btRuns(BT.runs||[]);
  if(!btPolling){btPolling=true;btPoll()}
}

function btRuns(runs){
  if(BT)BT.runs=runs;
  const a=$('btcmpa').value,b=$('btcmpb').value;
  const opt=runs.map(r=>`<option value="${r.id}">${esc(r.title)} · ${esc((r.created||'').replace('T',' ').slice(5,16))}</option>`).join('');
  $('btcmpa').innerHTML=opt;$('btcmpb').innerHTML=opt;
  if(runs.length>1){$('btcmpa').value=a||runs[1].id;$('btcmpb').value=b||runs[0].id}
  else if(runs.length){$('btcmpa').value=runs[0].id;$('btcmpb').value=runs[0].id}
  $('btruns').innerHTML=runs.length?runs.map(r=>`<div class="pl"><span>${esc(r.title)}<div class="mu">${esc((r.created||'').replace('T',' ').slice(0,16))} · ${r.n_slates} slate(s)${r.top1!=null?' · top-1% '+btF.pct2(r.top1):''}${r.partial?' · partial':''}</div></span><button class="s" style="padding:6px 12px" onclick="btOpen('${r.id}',true)">Open</button></div>`).join(''):'none yet';
}

async function btPoll(){
  if(tab!='bt'){btPolling=false;return}
  let s;try{s=await api('/api/bt2/state')}catch(e){btPolling=false;return}
  btProg(s);
  if(s.running){setTimeout(btPoll,2500);return}
  btPolling=false;
  if(s.status=='done'&&s.run_id&&s.run_id!=btShown){await btOpen(s.run_id,false);try{btRuns((await api('/api/bt2/runs')).runs)}catch(e){}}
  else if(s.status=='error'&&s.error)$('btres').innerHTML=`<div class="card" style="color:var(--bad)">${esc(s.error)}</div>`;
}

function btProg(s){
  const tot=s.total||0;
  let pct=0;if(tot){pct=100*((s.done||0)+(s.running?0.4:0))/tot;if(!s.running&&s.status=='done')pct=100}
  $('btbar').style.width=Math.min(100,pct)+'%';
  $('btgo').disabled=!!s.running;
  if(s.running)$('btmsg').textContent=(s.message&&s.message.indexOf('stopping')==0)?s.message:`${s.status} · ${btT(s.elapsed)} elapsed${s.eta!=null?' · about '+btT(s.eta)+' left':''}`;
  else if(s.status=='done')$('btmsg').textContent='Done: '+(s.message||'');
  else if(s.status=='error')$('btmsg').textContent='Error';
  else if(s.status=='stopped')$('btmsg').textContent=s.message||'Stopped';
  const rows=s.slates||[];
  if(!rows.length||(!s.running&&s.status=='done')){$('btprog').innerHTML='';return}
  $('btprog').innerHTML=`<div class="card"><div class="b" style="margin-bottom:6px">Progress</div><div class="scroll"><table><tr><th>Slate</th><th>Set</th><th>Status</th><th>Top 1%</th><th>Top 5%</th><th>Time</th></tr>`+
   rows.map(r=>`<tr><td>${r.slate_id}</td><td>${esc(btLab[r.label]||r.label||'')}</td><td>${esc(r.status)}${r.note?' - '+esc(String(r.note).slice(0,60)):''}</td><td>${r.flat?r.flat.hits_top_1:'-'}</td><td>${r.flat?r.flat.hits_top_5:'-'}</td><td>${r.secs!=null?btT(r.secs):'...'}</td></tr>`).join('')+`</table></div></div>`;
}

async function bt2Start(){
  const scope=$('btscope').value,mode=$('btmode').value;
  if(scope=='one'&&!$('btsel').value){$('btmsg').textContent='Pick a slate first.';return}
  if(mode=='rebuild'&&scope!='one'){
    const n=scope=='all'?((BT&&BT.slates||[]).filter(s=>!s.excluded).length||'all'):5;
    if(!confirm(`Rebuilding ${n} slates takes roughly ${scope=='all'?'30-60 minutes':'12-20 minutes'} (about 2.5 minutes per slate) and uses most of your CPU. Continue?`))return;
  }
  $('btres').innerHTML='';$('btleg').innerHTML='';$('btmsg').textContent='Starting...';
  try{
    const r=await api('/api/bt2/start',{scope:scope,mode:mode,slate_id:$('btsel').value,seed:$('btseed').value,lineups:$('btlu').value,match:$('btmatch').checked,label:$('btlabel').value,news:$('btnews').value,settings:readForm()});
    $('btmsg').textContent=r.message||(r.ok?'Started':'Failed');
    if(!r.ok){toast(r.message||'Could not start');return}
  }catch(e){$('btmsg').textContent='Error: '+e.message;return}
  btShown=null;btPolling=true;
  setTimeout(btPoll,800);
}
async function bt2Stop(){try{const r=await api('/api/bt2/stop',{});$('btmsg').textContent=r.message}catch(e){$('btmsg').textContent='Error: '+e.message}}

async function btOpen(id,scroll){
  let r;try{r=await api('/api/bt2/run?id='+encodeURIComponent(id))}catch(e){$('btres').innerHTML=`<div class="card neg">${esc(e.message)}</div>`;return}
  if(r.ok===false){$('btres').innerHTML=`<div class="card neg">${esc(r.message)}</div>`;return}
  btShown=id;btRender(r);
  if(scroll)window.scrollTo({top:$('btres').getBoundingClientRect().top+window.scrollY-60,behavior:'smooth'});
}

function btCell(c,fmt){
  if(!c||c.mean==null)return '-';
  return btF[fmt](c.mean)+(c.lo!=null?`<div class="mu">${btF[fmt](c.lo)} to ${btF[fmt](c.hi)}</div>`:`<div class="mu">too few slates</div>`);
}

function btRender(r){
  const ag=r.aggregate||{};let gs=['all','holdout','tuning','new'].filter(g=>ag[g]);
  if(ag.all&&ag.tuning&&ag.tuning.n_slates==ag.all.n_slates)gs=gs.filter(g=>g!='tuning');
  const nm={all:'All',holdout:'Holdout',tuning:'Tuning (in-sample)',new:'New'};
  let h=`<div class="card"><div class="row"><span class="b">${esc(r.title)}</span><span class="mu">${esc((r.created||'').replace('T',' ').slice(0,16))}</span></div>`;
  if(r.partial)h+=`<div class="risk">Stopped early - only the finished slates are included.</div>`;
  h+=`<div class="mu">${r.mode=='rebuild'?'Rebuilt with the settings in force at run time':'Archived lineups, no rebuild'} · settings fingerprint ${esc(r.settings_hash||'')}${r.seed!=null?' · seed '+r.seed:''}</div></div>`;
  h+=`<div class="card"><div class="b" style="margin-bottom:6px">How fair is this test?</div>`+(r.fairness||[]).map(f=>`<div style="margin:5px 0;font-size:13px" class="${f.level=='warn'?'risk':(f.level=='ok'?'pos':'mu')}">${f.level=='warn'?'&#9888;':(f.level=='ok'?'&#10003;':'&#8505;')} ${esc(f.text)}</div>`).join('')+`</div>`;
  h+=`<div class="card"><div class="b" style="margin-bottom:2px">Scorecard</div><div class="mu" style="margin-bottom:6px">Average per slate, with a 90% interval that resamples slates. Wide intervals mean the difference between two runs may be luck.</div><div class="scroll"><table><tr><th></th>${gs.map(g=>`<th>${nm[g]} (${ag[g].n_slates})</th>`).join('')}</tr>`;
  ((BT&&BT.metrics)||[]).forEach(m=>{h+=`<tr><td style="white-space:normal;min-width:150px">${esc(m[1])}</td>`+gs.map(g=>`<td>${btCell(ag[g].metrics[m[0]],m[2])}</td>`).join('')+`</tr>`});
  h+=`</table></div>`;
  const a=ag.all;
  if(a)h+=`<div class="mu" style="margin-top:8px">Hits: ${a.hits.top_0_1} in the top 0.1%, ${a.hits.top_1} in the top 1%, ${a.hits.top_5} in the top 5%, out of ${a.lineups} lineups on ${a.n_slates} slate(s).</div>`;
  h+=`</div>`;
  h+=`<div class="card"><div class="b" style="margin-bottom:6px">By slate</div><div class="scroll"><table><tr><th>Slate</th><th>Set</th><th>Lineups</th><th>Top 1%</th><th>Top 5%</th><th>Best finish</th><th>ROI</th><th>Time</th></tr>`+
   (r.slates||[]).map(s=>s.status=='ok'?`<tr><td>${s.slate_id}</td><td>${esc(btLab[s.label]||s.label||'')}</td><td>${s.flat.n_lineups}</td><td>${s.flat.hits_top_1}</td><td>${s.flat.hits_top_5}</td><td>${btF.fin2(s.flat.best_pct)}</td><td>${btF.roi(s.flat.roi)}</td><td>${btT(s.secs)}</td></tr>`:`<tr><td>${s.slate_id}</td><td colspan="7" class="mu" style="text-align:left;white-space:normal">${esc(s.status)}${s.note?': '+esc(String(s.note).slice(0,140)):''}</td></tr>`).join('')+`</table></div></div>`;
  $('btres').innerHTML=h;
  $('btleg').innerHTML='';
  if(r.legacy){btExRows=[];renderBt(r.legacy)}
}

// --- one-slate detail vs your real entries (the original report) ---
function renderBt(r) {
    if (r.error) { $('btleg').innerHTML = `<div class="card mu">${esc(r.error)}</div>`; return; }
    let h = `
    <div class="card">
      <div class="b" style="margin-bottom:8px">Versus your real entries (this slate)</div>
      <table style="width:100%; font-size:13px;">
        <tr><th></th><th>Actual</th><th>Backtest</th><th>Diff</th></tr>
        <tr><td>Entries</td><td>${r.actual.entries}</td><td>${r.backtest.entries}</td><td>${r.backtest.entries - r.actual.entries}</td></tr>
        <tr><td>Spent</td><td>$${r.actual.spent.toFixed(2)}</td><td>$${r.backtest.spent.toFixed(2)}</td><td>$${(r.backtest.spent - r.actual.spent).toFixed(2)}</td></tr>
        <tr><td>Won</td><td>$${r.actual.won.toFixed(2)}</td><td>$${r.backtest.won.toFixed(2)}</td><td>$${(r.backtest.won - r.actual.won).toFixed(2)}</td></tr>
        <tr><td>ROI</td><td>${(r.actual.roi*100).toFixed(1)}%</td><td>${(r.backtest.roi*100).toFixed(1)}%</td><td>${((r.backtest.roi - r.actual.roi)*100).toFixed(1)}%</td></tr>
        <tr><td>Best Score</td><td>${r.actual.best_score.toFixed(1)}</td><td>${r.backtest.best_score.toFixed(1)}</td><td>${(r.backtest.best_score - r.actual.best_score).toFixed(1)}</td></tr>
      </table>
    </div>
    <div class="card">
      <div class="b" style="margin-bottom:8px">Exposure Diff</div>
      <input id="btq" placeholder="Search player..." oninput="renderBtExposure()" style="margin-bottom:8px">
      <div class="scroll"><table style="width:100%; font-size:13px;">
        <thead>
          <tr>
            <th onclick="sortBt('name')" style="cursor:pointer">Player</th>
            <th onclick="sortBt('actual_pct')" style="cursor:pointer">Actual %</th>
            <th onclick="sortBt('backtest_pct')" style="cursor:pointer">Optimal %</th>
            <th onclick="sortBt('contest_pct')" style="cursor:pointer">Contest %</th>
            <th onclick="sortBt('diff')" style="cursor:pointer">Diff</th>
          </tr>
        </thead>
        <tbody id="btexpbody"></tbody>
      </table></div>
    </div>`;
    if (r.ownership_comparison) {
        h += `<div class="card">
          <div class="b" style="margin-bottom:8px">Projected Ownership: Field vs You</div>
          <pre style="margin:0; white-space:pre-wrap; color:var(--tx)">${esc(r.ownership_comparison.trim())}</pre>
        </div>`;
    }
    if (r.projection_comparison) {
        h += `<div class="card">
          <div class="b" style="margin-bottom:8px">Projected Score: Field vs You</div>
          <pre style="margin:0; white-space:pre-wrap; color:var(--tx)">${esc(r.projection_comparison.trim())}</pre>
        </div>`;
    }
    $('btleg').innerHTML = h;
    btExRows = r.exposure || [];
    renderBtExposure();
}

function sortBt(k) {
    if (btSortKey === k) btSortDir = -btSortDir;
    else { btSortKey = k; btSortDir = -1; }
    renderBtExposure();
}

function renderBtExposure() {
    const q = ($('btq') ? $('btq').value : '').toLowerCase();
    let rows = btExRows.filter(r => !q || r.name.toLowerCase().includes(q));
    rows.sort((a, b) => {
        if (btSortKey === 'name') return btSortDir * a.name.localeCompare(b.name);
        return btSortDir * ((a[btSortKey] || 0) - (b[btSortKey] || 0));
    });
    const top = rows.slice(0, 100);
    $('btexpbody').innerHTML = top.map(e => `
        <tr>
            <td>${esc(e.name)}</td>
            <td>${e.actual_pct.toFixed(1)}%</td>
            <td>${e.backtest_pct.toFixed(1)}%</td>
            <td>${(e.contest_pct || 0).toFixed(1)}%</td>
            <td style="color:${Math.abs(e.diff)>15?'var(--warn)':'inherit'}">${e.diff>0?'+':''}${e.diff.toFixed(1)}%</td>
        </tr>`).join('');
}

// --- compare two saved runs ---
async function btCompare(){
  const a=$('btcmpa').value,b=$('btcmpb').value;
  if(!a||!b){$('btcmp').innerHTML='<div class="mu">Run at least one backtest first.</div>';return}
  $('btcmp').innerHTML='<div class="mu">comparing...</div>';
  let c;try{c=await api('/api/bt2/compare?a='+encodeURIComponent(a)+'&b='+encodeURIComponent(b))}catch(e){$('btcmp').innerHTML=`<div class="neg">${esc(e.message)}</div>`;return}
  if(c.ok===false){$('btcmp').innerHTML=`<div class="neg">${esc(c.message)}</div>`;return}
  const cm=c.compare;
  let h=(c.notes||[]).map(n=>`<div class="risk" style="margin:4px 0;font-size:13px">&#9888; ${esc(n)}</div>`).join('');
  h+=`<div class="mu">${cm.n_common} slate(s) in common${(cm.only_a.length||cm.only_b.length)?` (only in A: ${cm.only_a.length}, only in B: ${cm.only_b.length})`:''}</div>`;
  h+=`<div class="scroll"><table><tr><th></th><th>B minus A</th><th>B better on</th><th></th></tr>`+cm.rows.map(r=>`<tr><td style="white-space:normal;min-width:130px">${esc(r.label)}</td><td>${btD(r.fmt,r.mean_diff)}${r.lo!=null?`<div class="mu">${btD(r.fmt,r.lo)} to ${btD(r.fmt,r.hi)}</div>`:''}</td><td>${r.b_wins} of ${r.n}</td><td class="${r.verdict=='B better'?'pos':(r.verdict=='A better'?'neg':'mu')}">${esc(r.verdict)}</td></tr>`).join('')+`</table></div>`;
  if((c.settings_diff||[]).length)h+=`<div class="b" style="margin-top:10px">Settings that differ</div>`+c.settings_diff.map(d=>`<div class="pl"><span>${esc(d.key)}</span><span>${esc(JSON.stringify(d.a))} &rarr; ${esc(JSON.stringify(d.b))}</span></div>`).join('');
  else h+=`<div class="mu" style="margin-top:8px">No setting differences recorded between these runs.</div>`;
  $('btcmp').innerHTML=h;
}

// --- engine calibration ---
async function btCalib(){
  const scope=$('btscope').value,sid=$('btsel').value;
  $('btcal').innerHTML='<div class="mu">checking the archived pools against the real results...</div>';
  let c;try{c=await api('/api/bt2/calibration?scope='+encodeURIComponent(scope)+'&slate_id='+encodeURIComponent(sid||''))}catch(e){$('btcal').innerHTML=`<div class="neg">${esc(e.message)}</div>`;return}
  if(!c.ok){$('btcal').innerHTML=`<div class="neg">${esc(c.message||'failed')}</div>`;return}
  const p=c.projection||{},sp=c.spread||{},g=c.gpp||{},o=c.ownership||{},bc=p.bias_ci||{};
  let h=`<div class="mu">${c.n_slates} slate(s) · ${c.matched} players matched to real results · ${(c.dnp_share*100).toFixed(1)}% did not play (left out of the projection checks)</div>`;
  if((c.notes||[]).length)h+=`<div class="mu">${c.notes.map(esc).join('<br>')}</div>`;
  h+=`<div class="b" style="margin-top:10px">Projections</div><div class="mu">actual minus projected fantasy points; positive = the model under-projects</div>`;
  h+=`<div class="pl"><span>Average error (bias)</span><span>${btSg(p.bias)} FP${bc.lo!=null?` <span class="mu">(${btSg(bc.lo)} to ${btSg(bc.hi)})</span>`:''}</span></div>`;
  h+=`<div class="pl"><span>Typical miss (MAE / RMSE)</span><span>${p.mae!=null?p.mae.toFixed(2):'-'} / ${p.rmse!=null?p.rmse.toFixed(2):'-'}</span></div>`;
  h+=`<div class="pl"><span>Slope of actual on projection</span><span>${p.slope!=null?p.slope.toFixed(2):'-'} <span class="mu">(1.00 = ideal)</span></span></div>`;
  h+=`<div class="scroll"><table><tr><th>Salary</th><th>n</th><th>Projected</th><th>Actual</th><th>Bias</th><th>MAE</th></tr>`+(p.tiers||[]).map(t=>`<tr><td>${esc(t.tier)}</td><td>${t.n}</td><td>${t.mean_proj.toFixed(1)}</td><td>${t.mean_actual.toFixed(1)}</td><td>${btSg(t.bias)}</td><td>${t.mae.toFixed(1)}</td></tr>`).join('')+`</table></div>`;
  const noBias=bc.lo!=null&&bc.lo<=0&&bc.hi>=0;
  h+=`<div class="mu" style="margin:4px 0">${noBias?'No detectable overall bias.':(p.bias>0?'Projections run LOW overall.':'Projections run HIGH overall.')}</div>`;
  h+=`<div class="b" style="margin-top:10px">Ceiling and floor</div><div class="mu">The 95th-percentile ceiling should be beaten about 5% of the time; the 10th-percentile floor missed about 10%.</div>`;
  if(sp.over_ceiling!=null){
    const oc=sp.over_ceiling,uf=sp.under_floor;
    h+=`<div class="pl"><span>Players above their ceiling</span><span>${(oc*100).toFixed(1)}% <span class="mu">(target 5%)</span></span></div>`;
    h+=`<div class="pl"><span>Players below their floor</span><span>${(uf*100).toFixed(1)}% <span class="mu">(target 10%)</span></span></div>`;
    h+=`<div class="${oc<0.035||oc>0.07?'risk':'mu'}" style="margin:4px 0">${oc<0.035?'Simulated upside looks too WIDE (ceilings are rarely reached).':(oc>0.07?'Simulated upside looks too NARROW (ceilings are beaten too often).':'Upside spread looks about right.')} ${uf>0.13?'Floors are missed too often (downside too narrow).':(uf<0.07?'Floors are rarely missed (downside too wide).':'Downside spread looks about right.')}</div>`;
    h+=`<div class="scroll"><table><tr><th>Salary</th><th>Above ceiling</th><th>Below floor</th></tr>`+(p.tiers||[]).map(t=>`<tr><td>${esc(t.tier)}</td><td>${(t.over_ceiling*100).toFixed(1)}%</td><td>${(t.under_floor*100).toFixed(1)}%</td></tr>`).join('')+`</table></div>`;
  }
  h+=`<div class="b" style="margin-top:10px">GPP-hit probability</div><div class="mu">Each player's predicted chance of reaching the GPP value line, against how often it happened.</div>`;
  if(g.bins&&g.bins.length){
    h+=`<div class="scroll"><table><tr><th>Predicted</th><th>n</th><th>Avg predicted</th><th>Actually hit</th></tr>`+g.bins.map(b=>`<tr><td>${(b.lo*100).toFixed(0)}-${(b.hi*100).toFixed(0)}%</td><td>${b.n}</td><td>${(b.predicted*100).toFixed(1)}%</td><td>${(b.actual*100).toFixed(1)}%</td></tr>`).join('')+`</table></div>`;
    h+=`<div class="mu" style="margin-top:4px">Skill versus always guessing the average: ${g.skill!=null?(g.skill*100).toFixed(1)+'%':'-'} (0% = no better than the average rate; higher is better). Average predicted ${(g.mean_predicted*100).toFixed(1)}% vs actual ${(g.base_rate*100).toFixed(1)}%.</div>`;
  }
  h+=`<div class="b" style="margin-top:10px">Ownership</div>`;
  if(o.n){
    h+=`<div class="pl"><span>Typical miss (MAE)</span><span>${o.mae.toFixed(2)} pts</span></div><div class="pl"><span>Bias (predicted minus actual)</span><span>${btSg(o.bias)} pts</span></div><div class="pl"><span>Rank correlation</span><span>${o.rank_corr.toFixed(3)}</span></div>`;
    h+=`<div class="scroll"><table><tr><th>Predicted</th><th>n</th><th>Avg predicted</th><th>Avg actual</th><th>MAE</th></tr>`+(o.bins||[]).map(b=>`<tr><td>${b.lo}-${b.hi}%</td><td>${b.n}</td><td>${b.predicted.toFixed(1)}%</td><td>${b.actual.toFixed(1)}%</td><td>${b.mae.toFixed(1)}</td></tr>`).join('')+`</table></div>`;
  }else h+=`<div class="mu">No contest ownership found in the results files.</div>`;
  h+=`<div class="mu" style="margin-top:8px">${esc(c.caveat||'')}</div>`;
  $('btcal').innerHTML=h;
}

if('serviceWorker' in navigator&&window.isSecureContext)navigator.serviceWorker.register('/sw.js').catch(()=>{});
poll();
pollLog();  // FIX #3: single start of both pollers (previously called twice)
loadPresets(); // Load settings presets on startup
loadRealPresets(); // Real prize tables from the archive
setInterval(updEta, 60000); // Build button shows the estimated build time
</script></body></html>"""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--host", default="0.0.0.0", help="use 127.0.0.1 to disable phone access")
    ap.add_argument("--engine", default="new_1")
    ap.add_argument("--no-monitor", action="store_true")
    args = ap.parse_args()

    # NEW: Check if the port is already in use by an old Python process
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(('127.0.0.1', args.port)) == 0:
            print(f"\nERROR: Port {args.port} is already in use!")
            print("This means an old version of web_app.py is still running in the background.")
            print("Please close any other Python terminal windows, or restart your computer, then try again.\n")
            return

    opt = importlib.import_module(args.engine)
    app = WebApp(opt, args.port)
    httpd = serve(app, args.host)

    print("\nNBA DFS web app is running. Open on your phone:")
    addrs = app.addresses() or [("this PC", "127.0.0.1")]
    for label, ip in addrs:
        print(f"  {label:38s} http://{ip}:{args.port}/?k={app.key}")
    print("\nKeep this window open. Ctrl+C to quit.\n")

    if not args.no_monitor:
        try: app.monitor_control(dict(action="start", interval=app.prefs.get("interval", 90), topic=app.prefs.get("topic", "")))
        except Exception as e: print(f"(news watch not started: {e})")
    # Pre-fetch news on startup so the News tab is populated immediately
    try:
        app.fetch_news()
    except Exception:
        pass        
    app.save_prefs()
    try: httpd.serve_forever()
    except KeyboardInterrupt: pass
    finally: app.monitor.stop(); httpd.server_close()

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()  # Required for Windows multiprocessing
    main()