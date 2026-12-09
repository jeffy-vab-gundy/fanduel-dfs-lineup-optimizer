"""
auto_tune.py - STAGED tuning (v8)
=================================

Each click of "Auto-Tune" runs exactly ONE stage, prints what won, saves the
new base and stops.  The next click starts the next stage from the improved
base.  State lives in  profiles/autotune_state.json.

Stages
    0  World model     field_sharp_share, ownership_error, ownership_groups
    1  Player filters  min_projection, lineup-ownership band
    2  Portfolio shape hybrid cash/lottery split, overlap, exposure, uniform vs hybrid
    3  Construction    leverage, gpp_variance_weight, gpp_corr_weight, randomness
    4  Engine/features PLAYER-level calibration (no contest sim): sigma, half-life, ablations, upside trim, engine blend
    5  Learned models  GB ownership / projection correction (already in the base; skipped unless you turn them off)

Method (every stage)
    * Starting point is the BASE below (your winning profile) plus whatever earlier
      stages adopted.  Nothing else changes.
    * Same slates, same seed for every trial -> paired comparison.
    * Baseline is re-run at the start of every stage, and once more with a different
      seed to measure the Monte-Carlo noise floor.
    * Metric: share of your lineups that finish in the contest's top 1%
      (also reports top 0.1%, top 0.01%, first place and ROI).
    * Each variant changes one setting.  It is ADOPTED only if the 90% bootstrap CI of
      its per-slate improvement is above zero AND the mean improvement is larger than
      the noise floor.  If several variants win, they are combined and re-tested;
      if the combination is not better, only the best single change is kept.
    * Every 4th slate (by id) is held out of all decisions and only reported.
    * Finished (slate, config, seed) runs are cached in logs/autotune_cache.json, so a
      stopped stage resumes quickly and re-running costs nothing.  The cache is
      invalidated automatically when new_1.py changes.

Controls
    FORCE_STAGE = None   -> run the next unfinished stage (normal)
    FORCE_STAGE = 2      -> re-run stage 2 on the current base (does not rewind later stages)
    Delete profiles/autotune_state.json to start over from BASE.
    python auto_tune.py --status | --reset | --run   (console helpers)
"""

import os
import sys
import gc
import glob
import json
import time
import copy
import re
import hashlib
import datetime
import threading
import traceback

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

# ============================================================
# CONFIGURATION
# ============================================================
FORCE_STAGE = None

FIXED_SEED = 42            # used for every trial (paired)
NOISE_SEED = 43            # baseline repeat, only to measure noise
FEE = 0.05
CI_LEVEL = 0.90
BOOTSTRAP_N = 2000
PRIMARY_METRIC = "hr_01"          # share of lineups finishing top 1%
MIN_EFFECT_FLOOR = 0.0005         # never adopt a gain smaller than 0.05 pct-points
SLATE_TIMEOUT_SEC = 1800          # per slate per trial
HOLDOUT_EVERY = 4                 # every 4th slate is held out
MIN_SLATES_FOR_HOLDOUT = 8
MIN_TUNE_SLATES = 4
MIN_TEAMS = 6                     # skip tiny slates (e.g. the 2-game slate 136288)
EXCLUDED_SLATES = {"136288"}
USE_HISTORICAL_AVAILABILITY = True   # same as the Backtest tab: players with 0 FPTS are out

# Optional overrides applied on top of the base for every trial (e.g. {"sims": 3000}
# to speed tuning up).  Keep empty to tune exactly what you play.
BASE_OVERRIDES = {}

STATE_FILE = os.path.join(HERE, "profiles", "autotune_state.json")
CACHE_FILE = os.path.join(HERE, "logs", "autotune_cache.json")
CACHE_VERSION = "v8.0"

# Reference prize table (scaled to each slate's field size).  This is the $3.5K Piggy
# table from the profile you won with.
REF_PAYOUT_TEXT = (
    "1,1,150\n2,2,100\n3,3,70\n4,4,50\n5,5,30\n6,6,20\n7,7,15\n8,8,10\n9,10,7.5\n"
    "11,12,5\n13,15,4\n16,20,3\n21,25,2.5\n26,30,2\n31,40,1.5\n41,60,1.25\n61,100,1\n"
    "101,150,0.75\n151,250,0.5\n251,500,0.3\n501,1000,0.25\n1001,3000,0.2\n"
    "3001,7500,0.15\n7501,22880,0.1"
)
REF_FIELD_SIZE = 83832

# ============================================================
# BASE PROFILE  (the settings you won with)
# ============================================================
DEFAULT_BASE = {
    "roster_format": "PG/SG/SF/PF/C + G/F + F/C + 2 UTIL",
    "salary_cap": 60000,
    "salary_floor": 59800,
    "lineups": 150,
    "max_overlap": 5,
    "max_per_team": 3,
    "min_stack": 0,
    "max_exposure": 0.35,
    "sims": 5000,
    "field_size": 6000,
    "candidate_mult": 8.0,
    "leverage": 0.1,
    "randomness": 0.1,
    "gpp_variance_weight": 0.3,
    "gpp_corr_weight": 0.1,
    "use_full_contest_field": True,
    "min_projection": 11.0,
    "contest_type": "150-Max",
    "contest_objective": "ev",
    "portfolio_mode": "hybrid",
    "hybrid_cash_share": 0.8,
    "hybrid_lottery_pct": 0.05,
    "ownership_error": 0.25,
    "sim_upside_trim": 0.0,
    "use_nba_feed": True,
    "nba_halflife": 5.0,
    "use_pair_corr": True,
    "use_gb_ownership": True,      # live builds run the learned models; the base now matches
    "use_proj_correction": True,
    "use_team_profiles": True,
    "calibrate_shape": True,
    "use_news": True,
    "news_own_boost": 0.5,
    "news_reprice": 1.0,
    "contest_entries": 83832,
    "entry_fee": 0.05,
    "payout_tiers_text": REF_PAYOUT_TEXT,
    "sim_engine": "game",
    "pbp_blend": 0.5,
    "optimal_sims": 300,
    "gb_full_trust_slates": 20,
    "seed": None,
    "construction_weight": 0.0,
    "news_weight": 0.0,
    "proj_source2_weight": 0.0,
    "player_limits": {},
}


# ============================================================
# SMALL HELPERS
# ============================================================
class _UserStop(Exception):
    pass


class SilentUI:
    def log(self, msg): pass
    def update_progress(self, cur, total): pass
    def set_status(self, s): pass
    def post(self, kind, payload=None): pass
    def stats(self, **kw): pass


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _atomic_write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_jsonable(data), f, indent=2)
    os.replace(tmp, path)


def _pct(x, d=2):
    return f"{100.0 * x:.{d}f}%"


_ORD = re.compile(r"(\d[\d,]*)\s*(?:st|nd|rd|th)?", re.I)


def parse_contest_payouts(results_df):
    """The REAL prize table, entry fee and entries from a FanDuel results file.

    The file carries them in 'Prize Rank' / 'Prize Payout' (rows like '9th - 10th' / '$7.50') and
    'Contest Info' / 'Contest Value' ('Entry Fee', 'Seats Filled').  Returns
    (payout_text 'from,to,dollars' lines, fee, entries) or None when the file has no table."""
    try:
        cols = {str(c).strip(): c for c in results_df.columns}
        if "Prize Rank" not in cols or "Prize Payout" not in cols:
            return None
        pr = results_df[[cols["Prize Rank"], cols["Prize Payout"]]].dropna()
        rows, prev = [], 0
        for rk, pay in zip(pr.iloc[:, 0].astype(str), pr.iloc[:, 1].astype(str)):
            nums = [int(x.replace(",", "")) for x in _ORD.findall(rk)]
            if not nums:
                continue
            a, b = nums[0], nums[-1] if len(nums) > 1 else nums[0]
            prize = float(re.sub(r"[^0-9.]", "", pay) or 0)
            if prize <= 0 or a <= prev:
                continue
            rows.append((a, max(a, b), prize))
            prev = max(a, b)
        if not rows:
            return None
        fee, seats = None, None
        if "Contest Info" in cols and "Contest Value" in cols:
            ci = results_df[[cols["Contest Info"], cols["Contest Value"]]].dropna()
            for k, v in zip(ci.iloc[:, 0].astype(str), ci.iloc[:, 1].astype(str)):
                kl = k.strip().lower()
                if kl == "entry fee":
                    fee = float(re.sub(r"[^0-9.]", "", v) or 0) or None
                elif kl == "seats filled":
                    seats = int(float(re.sub(r"[^0-9.]", "", v) or 0)) or None
        if not fee:
            return None
        text = "\n".join(f"{a},{b},{p:g}" for a, b, p in rows)
        return text, float(fee), seats
    except Exception:
        return None


_LU_SLOT = re.compile(r"(?:^|,\s*)(?:PG|SG|SF|PF|C|G|F|UTIL)\s+(.+?)\s*\((\d+-\d+)\)")


def real_lineup_sample(results_df, opt, n=20000, seed=0):
    """A random sample of the contest's REAL lineups as lists of (player_id, name_key).
    Used by the calibration report to score the real field under the simulated players."""
    try:
        if "Lineup" not in results_df.columns:
            return []
        col = results_df["Lineup"].dropna().astype(str)
        col = col[col.str.len() > 10]
        if col.empty:
            return []
        if len(col) > n:
            col = col.sample(n=n, random_state=seed)
        out = []
        for s in col:
            m = _LU_SLOT.findall(s)
            if len(m) >= 8:
                out.append([(pid, opt.name_key(nm)) for nm, pid in m])
        return out
    except Exception:
        return []


def scaled_payout_text(ref_text, ref_field, actual_field):
    """Scale the rank bands of the reference prize table to a different field size."""
    if actual_field <= 0 or ref_field <= 0:
        return ref_text
    scale = actual_field / ref_field
    out, prev_max = [], 0
    for line in ref_text.strip().split("\n"):
        parts = line.split(",")
        if len(parts) != 3:
            continue
        try:
            mn, mx, mult = int(parts[0]), int(parts[1]), parts[2]
        except ValueError:
            continue
        new_mn = max(prev_max + 1, int(np.ceil(mn * scale)))
        new_mx = max(new_mn, int(np.ceil(mx * scale)))
        if new_mn > actual_field:
            break
        new_mx = min(new_mx, actual_field)
        out.append(f"{new_mn},{new_mx},{mult}")
        prev_max = new_mx
    return "\n".join(out) if out else ref_text


def bootstrap_ci(values, ci=CI_LEVEL, n_boot=BOOTSTRAP_N):
    vals = np.asarray(values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if len(vals) < 2:
        v = float(vals[0]) if len(vals) == 1 else 0.0
        return (v, v)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    return (float(np.percentile(means, alpha * 100)),
            float(np.percentile(means, (1 - alpha) * 100)))


# ============================================================
# STATE / CACHE
# ============================================================
def _load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                st = json.load(f)
            if isinstance(st, dict) and "base" in st:
                return st
        except Exception:
            pass
    return None


LIVE_SKIP = {"slate_path", "template_path", "player_limits", "seed", "asof_date", "exclude_slate_id", "news_overrides",
             "payout_file", "payout_tiers_text", "contest_entries", "entry_fee", "output_path", "slate_date",
             "proj_source2_path", "use_gpu", "gpu_device_id", "lineups", "nba_cache_dir", "sims"}


def _live_profile():
    """(settings, source) of the most recent archived live build = what you actually play.  Per-slate and
    machine-specific fields are left out (Auto-Tune sets those itself)."""
    try:
        runs = sorted(glob.glob(os.path.join(_archive_root(), "*", "*", "settings.json")),
                      key=lambda p: os.path.basename(os.path.dirname(p)))
        for path in reversed(runs):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    d = json.load(f)
            except Exception:
                continue
            d = d.get("settings", d) if isinstance(d, dict) else {}
            out = {k: v for k, v in d.items() if k not in LIVE_SKIP}
            if out:
                rel = os.path.relpath(path, _archive_root()).replace(os.sep, "/")
                return out, rel
    except Exception:
        pass
    return {}, ""


def _new_state():
    live, src = _live_profile()
    base = copy.deepcopy(DEFAULT_BASE)
    base.update(live)
    return {
        "version": 8,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "base": base,
        "origin": src or "built-in DEFAULT_BASE",
        "next_stage": 0,
        "holdout": [],
        "history": [],
        "avg_slate_sec": None,
    }


def _save_state(state):
    state["updated"] = datetime.datetime.now().isoformat(timespec="seconds")
    _atomic_write_json(STATE_FILE, state)


def _load_cache():
    try:
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            c = json.load(f)
        return c if isinstance(c, dict) else {}
    except Exception:
        return {}


def _save_cache(cache):
    try:
        _atomic_write_json(CACHE_FILE, cache)
    except Exception:
        pass


def _code_fingerprint(opt):
    """Cache is only valid for the exact engine file it was produced with."""
    try:
        p = sys.modules[opt.__name__].__file__
        st = os.stat(p)
        return f"{os.path.basename(p)}:{st.st_size}:{int(st.st_mtime)}"
    except Exception:
        return "unknown"


def _push(app, title, body):
    try:
        app.send_push(title, body)
    except Exception:
        pass


# ============================================================
# SLATES
# ============================================================
def _archive_root():
    return os.path.join(HERE, "slate_archive")


def _list_slate_ids():
    root = _archive_root()
    if not os.path.isdir(root):
        return []
    return sorted(d for d in os.listdir(root)
                  if d.isdigit() and os.path.isdir(os.path.join(root, d)))


def _pick_run(slate_dir):
    """Same rule as the web Backtest tab: the build closest to 7:00 PM within
    5:45-7:00 PM, otherwise the latest build."""
    runs = sorted(glob.glob(os.path.join(slate_dir, "*", "slate.csv")))
    if not runs:
        return None
    best, min_diff = runs[-1], float("inf")
    for r in runs:
        folder = os.path.basename(os.path.dirname(r))
        try:
            run_dt = datetime.datetime.strptime(folder, "%Y%m%d_%H%M%S")
        except ValueError:
            continue
        start = run_dt.replace(hour=17, minute=45, second=0, microsecond=0)
        end = run_dt.replace(hour=19, minute=0, second=0, microsecond=0)
        if start <= run_dt <= end:
            diff = (end - run_dt).total_seconds()
            if diff < min_diff:
                min_diff, best = diff, r
    return best


def load_slate_data(sid, opt, log):
    """Everything needed to run and score one archived slate.  None if unusable."""
    sdir = os.path.join(_archive_root(), str(sid))
    results_file = os.path.join(sdir, "results.csv")
    run_slate = _pick_run(sdir)
    if not os.path.exists(results_file):
        log(f"  slate {sid}: skipped - no results.csv in slate_archive/{sid} (results not attached)")
        return None
    if not run_slate:
        log(f"  slate {sid}: skipped - no archived build (no */slate.csv) in slate_archive/{sid}")
        return None
    try:
        results_df = opt.read_results_csv(results_file)
        if "Points" not in results_df.columns:
            log(f"  slate {sid}: results file has no Points column, skipped")
            return None
        pts = pd.to_numeric(results_df["Points"], errors="coerce").dropna().values
        if len(pts) < 100:
            log(f"  slate {sid}: only {len(pts)} entries in results, skipped")
            return None
        by_id, by_name = opt.results_player_scores(results_df)

        s0 = opt.Settings()
        s0.min_projection = 0.0
        pool = opt.DataLoader().load_slate(run_slate, s0, lambda *a: None)
        players = pool.all_players()
        if len({p.team for p in players}) < MIN_TEAMS:
            log(f"  slate {sid}: fewer than {MIN_TEAMS} teams (too small), skipped")
            return None

        overrides = {}
        if USE_HISTORICAL_AVAILABILITY:
            played = {k for k, v in by_name.items() if v > 0}
            overrides = {p.name: (1.0 if opt.name_key(p.name) in played else 0.0)
                         for p in players}

        n_field = int(len(pts))
        real_tbl = parse_contest_payouts(results_df)
        if real_tbl:
            payout_text, fee, seats = real_tbl
            payout_src = "real prize table"
            if seats and abs(seats - n_field) > max(50, 0.02 * n_field):
                log(f"  slate {sid}: note - 'Seats Filled' {seats:,} differs from entries in the file {n_field:,}")
        else:
            payout_text = scaled_payout_text(REF_PAYOUT_TEXT, REF_FIELD_SIZE, n_field)
            fee, payout_src = FEE, "scaled reference table (no prize table in the results file)"
        log(f"  slate {sid}: payouts = {payout_src}, fee ${fee:g}")
        tmpl = os.path.join(os.path.dirname(run_slate), "template.csv")
        return {
            "sid": str(sid),
            "slate_path": run_slate,
            "template_path": tmpl if os.path.exists(tmpl) else "",
            "field_pts": np.sort(pts.astype(np.float64)),
            "n_field": n_field,
            "by_id": by_id,
            "by_name": by_name,
            "overrides": overrides,
            "asof": opt.slate_asof_date(run_slate) if hasattr(opt, "slate_asof_date") else "",
            "payout_text": payout_text,
            "fee": float(fee),
            "payout_src": payout_src,
            "real_lineups": real_lineup_sample(results_df, opt),
            "sig": f"{run_slate}|{os.path.getsize(results_file)}|asof|pay:{hashlib.md5(f"{payout_text}|{fee}".encode()).hexdigest()[:8]}",
        }
    except Exception as e:
        log(f"  slate {sid}: could not load ({type(e).__name__}: {e}), skipped")
        return None


# ============================================================
# SCORING
# ============================================================
def score_lineups(lineups, pool, data, opt):
    """Rank every lineup against the real contest and collect tail metrics."""
    players = pool.all_players()
    by_id, by_name = data["by_id"], data["by_name"]
    scored = []
    for lu in lineups:
        total = 0.0
        for idx in lu:
            p = players[idx]
            v = by_id.get(str(p.player_id)) if getattr(p, "player_id", None) else None
            if v is None:
                v = by_name.get(opt.name_key(p.name), 0.0)
            total += float(v)
        scored.append(total)
    if not scored:
        return None

    asc = data["field_pts"]
    n = data["n_field"]
    desc = asc[::-1]

    def thr(frac):
        return float(desc[max(0, min(n - 1, int(n * frac)))])

    t01, t001, t0001 = thr(0.01), thr(0.001), thr(0.0001)
    t_first = float(asc[-1])

    try:
        table = opt.PayoutTable(data["payout_text"], n, data.get("fee", FEE))
    except Exception:
        table = opt.PayoutTable(REF_PAYOUT_TEXT, REF_FIELD_SIZE, FEE)

    prizes, best_rank = 0.0, n
    h01 = h001 = h0001 = h1 = 0
    for sc in scored:
        if sc >= t01: h01 += 1
        if sc >= t001: h001 += 1
        if sc >= t0001: h0001 += 1
        if sc >= t_first: h1 += 1
        rank = 1 + n - int(np.searchsorted(asc, sc, side="right"))
        best_rank = min(best_rank, rank)
        try:
            prize = float(table(np.array([rank / n]))[0]) * data.get("fee", FEE)
        except Exception:
            prize = 0.0
        if np.isfinite(prize):
            prizes += prize

    m = len(scored)
    spent = max(m * data.get("fee", FEE), 1e-9)
    return {
        "n_lineups": m,
        "n_hits_01": h01, "n_hits_001": h001, "n_hits_0001": h0001, "n_first": h1,
        "hr_01": h01 / m, "hr_001": h001 / m,
        "best_pct": best_rank / n,
        "total_roi": (prizes - spent) / spent * 100.0,
    }


# ============================================================
# RUNNING ONE (config, slate, seed)
# ============================================================
def _mean(res, metric):
    vals = [r[metric] for r in res.values()]
    return float(np.mean(vals)) if vals else 0.0


class Runner:
    def __init__(self, opt, app):
        self.opt = opt
        self.app = app
        self.fp = _code_fingerprint(opt)
        self.cache = _load_cache()
        self.slate_secs = []

    # ---- control flags from the web app
    def _alive(self):
        return bool(getattr(self.app, "tuning", False) or getattr(self.app, "tune_paused", False))

    def _wait_if_paused(self):
        app = self.app
        if getattr(app, "pause_requested", False):
            app.tune_paused = True
            app.pause_requested = False
            app.tuning = False
            _push(app, "Auto-Tune paused", "Paused between trials.")
            while getattr(app, "tune_paused", False):
                time.sleep(2)
            app.tuning = True
            _push(app, "Auto-Tune resumed", "Starting the next trial.")
        if not self._alive():
            raise _UserStop()

    def _key(self, cfg, data, seed):
        blob = json.dumps({"cfg": _jsonable(cfg), "ovr": _jsonable(BASE_OVERRIDES),
                           "slate": data["sig"], "seed": seed, "fp": self.fp,
                           "v": CACHE_VERSION, "hist": USE_HISTORICAL_AVAILABILITY},
                          sort_keys=True, default=str)
        return hashlib.md5(blob.encode()).hexdigest()

    def _settings(self, cfg, data, seed):
        s = self.opt.Settings()
        for k, v in cfg.items():
            if hasattr(s, k):
                setattr(s, k, copy.deepcopy(v))
        for k, v in BASE_OVERRIDES.items():
            if hasattr(s, k):
                setattr(s, k, copy.deepcopy(v))
        s.seed = seed
        s.slate_path = data["slate_path"]
        s.template_path = data["template_path"]
        s.player_limits = {}
        s.contest_entries = data["n_field"]
        s.entry_fee = data.get("fee", FEE)
        s.payout_tiers_text = data["payout_text"]
        if USE_HISTORICAL_AVAILABILITY:
            s.use_news = True
            s.skip_live_news = True
            s.news_overrides = dict(data["overrides"])
            s.news_refresh_lines = False
            s.news_reprice = 0.0
            s.news_own_boost = 0.0
        else:
            s.use_news = False
        if data.get("asof"):
            s.asof_date = data["asof"]
        if hasattr(s, "exclude_slate_id"):
            s.exclude_slate_id = str(data["sid"])
        return s

    def run(self, cfg, data, seed):
        """Metrics dict (cached or fresh), or None if the slate failed / timed out."""
        key = self._key(cfg, data, seed)
        if key in self.cache:
            r = dict(self.cache[key])
            r["cached"] = True
            return r

        self._wait_if_paused()
        s = self._settings(cfg, data, seed)
        stop = threading.Event()
        done = threading.Event()
        flags = {"timeout": False, "user": False}
        t0 = time.time()

        def watcher():
            while not done.wait(1.0):
                if not self._alive():
                    flags["user"] = True
                    stop.set()
                    return
                if time.time() - t0 > SLATE_TIMEOUT_SEC:
                    flags["timeout"] = True
                    stop.set()
                    return

        threading.Thread(target=watcher, daemon=True).start()
        res = None
        try:
            res = self.opt.Pipeline(s, SilentUI(), stop).run()
        except Exception as e:
            if not flags["user"]:
                self.app.ui.log(f"    {data['sid']} FAILED: {type(e).__name__}: {e}")
                self.app.ui.log(traceback.format_exc()[-600:])
        finally:
            done.set()
        secs = time.time() - t0

        if flags["user"]:
            raise _UserStop()
        if flags["timeout"]:
            self.app.ui.log(f"    {data['sid']} timed out after {SLATE_TIMEOUT_SEC}s "
                            f"(left out of this comparison)")
            return None
        if not res or not res.lineups:
            return None

        m = score_lineups(res.lineups, res.pool, data, self.opt)
        del res
        gc.collect()
        if m is None:
            return None
        m["secs"] = round(secs, 1)
        self.cache[key] = m
        _save_cache(self.cache)
        self.slate_secs.append(secs)
        m = dict(m)
        m["cached"] = False
        return m

    def run_config(self, label, cfg, slates, seed):
        """Run one config on every slate. Returns {sid: metrics}."""
        out = {}
        t0 = time.time()
        for data in slates:
            m = self.run(cfg, data, seed)
            if m is None:
                continue
            out[data["sid"]] = m
            tail = " (cached)" if m.get("cached") else f" ({m.get('secs', 0):.0f}s)"
            self.app.ui.log(
                f"    {data['sid']} | n={m['n_lineups']} top1%={m['n_hits_01']} "
                f"top.1%={m['n_hits_001']} first={m['n_first']} roi={m['total_roi']:+.0f}%{tail}"
            )
        self.app.ui.log(
            f"  -> {label}: top-1% rate {_pct(_mean(out, 'hr_01'))} "
            f"| {len(out)}/{len(slates)} slates | {time.time() - t0:.0f}s"
        )
        return out


# ============================================================
# STAGE DEFINITIONS
# ============================================================
def _fmt(v):
    return f"{v:g}" if isinstance(v, float) else str(v)


def _v(group, changes, label=None):
    if label is None:
        label = ", ".join(f"{k}={_fmt(v)}" for k, v in changes.items())
    return {"group": group, "changes": changes, "label": label}


def _stage0():
    out = [_v("sharp", {"field_sharp_share": v}) for v in (0.0, 0.25, 0.8)]
    out += [_v("own_err", {"ownership_error": v}) for v in (0.15, 0.40, 0.80)]   # measured error is about 0.8
    out += [_v("own_groups", {"ownership_groups": v}) for v in (1, 3)]
    return out


def _stage1():
    out = [_v("min_proj", {"min_projection": v}) for v in (8.0, 14.0, 16.0)]
    out.append(_v("own_band", {"use_lineup_own_cap": True, "min_lineup_ownership": 1.8,
                               "max_lineup_ownership": 2.6}, "lineup ownership band 1.80-2.60"))
    out.append(_v("own_band", {"use_lineup_own_cap": True, "min_lineup_ownership": 2.25,
                               "max_lineup_ownership": 2.37}, "lineup ownership band 2.25-2.37"))
    return out


def _stage2():
    out = [_v("cash", {"hybrid_cash_share": v}) for v in (0.0, 0.1, 0.25, 0.5, 0.8)]
    out += [_v("lottery", {"hybrid_lottery_pct": v}) for v in (0.01, 0.05, 0.10)]
    out += [_v("overlap", {"max_overlap": v}) for v in (4, 6)]
    out += [_v("exposure", {"max_exposure": v}) for v in (0.35, 0.60)]
    out.append(_v("mode", {"portfolio_mode": "uniform", "contest_objective": "ev"},
                  "uniform portfolio, EV objective"))
    out.append(_v("mode", {"portfolio_mode": "uniform", "contest_objective": "lottery_top05"},
                  "uniform portfolio, top-5% objective"))
    return out


def _stage3():
    out = [_v("leverage", {"leverage": v}) for v in (0.0, 0.2, 0.3)]
    out += [_v("variance", {"gpp_variance_weight": v}) for v in (0.1, 0.5)]
    out += [_v("corr", {"gpp_corr_weight": v}) for v in (0.0, 0.25)]
    out += [_v("random", {"randomness": v}) for v in (0.05, 0.2)]
    return out


def _stage4():
    """Engine / feature switches, judged on PLAYER-level calibration (see run_calibration_stage)."""
    out = [_v("sigma", {"sigma_e_scale": v}) for v in (0.9, 1.1)]
    out += [_v("halflife", {"nba_halflife": v}) for v in (3.0, 12.0)]
    out += [
        _v("abl_shape", {"calibrate_shape": False}, "turn OFF shape calibration"),
        _v("abl_pair", {"use_pair_corr": False}, "turn OFF teammate pair correlations"),
        _v("abl_team", {"use_team_profiles": False}, "turn OFF team blowout profiles"),
        _v("learned", {"use_proj_correction": False}, "turn OFF learned projection correction"),
        _v("tail", {"sim_upside_trim": 0.25}, "upside trim 0.25 (knee 1.5x)"),
        _v("tail", {"sim_upside_trim": 0.5}, "upside trim 0.5 (knee 1.5x)"),
        _v("tail", {"sim_upside_trim": 0.5, "sim_upside_knee": 1.2}, "upside trim 0.5 (knee 1.2x)"),
        _v("tail", {"sim_upside_trim": 0.5, "sim_upside_knee_hi": 1.2},
           "upside trim 0.5 (1.5x; 1.2x for $5k+)"),
        _v("engine", {"sim_engine": "blend", "pbp_blend": 0.25}, "sim engine blend (25% play-by-play)"),
        _v("engine", {"sim_engine": "blend", "pbp_blend": 0.5}, "sim engine blend (50% play-by-play)"),
        _v("engine", {"sim_engine": "blend", "pbp_blend": 0.75}, "sim engine blend (75% play-by-play)"),
    ]
    return out


def _stage5():
    return [
        _v("gb", {"use_gb_ownership": True}, "turn ON gradient-boosted ownership"),
        _v("proj", {"use_proj_correction": True}, "turn ON learned projection correction"),
        _v("both", {"use_gb_ownership": True, "use_proj_correction": True},
           "turn ON both learned models"),
    ]


def _stage5_gate(opt):
    if hasattr(opt.Settings(), "exclude_slate_id"):
        return None
    return ("Stage 5 is skipped for now: the learned models train on every saved slate, "
            "including the one being scored, so backtests of them would be leaked and "
            "over-optimistic. It needs a leave-this-slate-out option in new_1.py "
            "(Settings.exclude_slate_id). Nothing was changed.")


# ============================================================
# STAGE 4 - ENGINE CALIBRATION (player level; no contest simulation)
# ============================================================
# Why this stage exists: whether the simulator's PLAYER distributions are right is a question about
# thousands of player outcomes (about 110 per slate), not about the ~30 contest top-1% finishes the
# other stages count.  Each trial here builds the simulated pool exactly as a real build does, stops
# before any lineup is chosen, and scores the pool against what the players actually scored:
#     * Brier score of gpp_prob (the chance a player returns gpp_value_multiple x salary/1000)
#     * quantile loss of the ceiling (p95) and floor (p10)   -> penalises too wide AND too narrow
#     * ceiling / floor coverage (target 5% above the ceiling, 10% below the floor)
#     * projection MAE and bias
# A variant is adopted only if a slate-bootstrap CI says it is better on Brier or quantile loss, by more
# than the seed-to-seed noise, with nothing else materially worse.  It runs in about a minute per
# variant per slate on the PC's CPU and needs no prize tables.
CAL_SIMS = 2000                       # enough for stable p95/p10, much cheaper than a full build
CAL_MIN_PROJ = 8.0                    # score only players a lineup could plausibly use
CAL_CAPTURE = {                       # settings that only make the pre-selection part cheaper
    "portfolio_mode": "uniform", "contest_objective": "ev", "optimal_sims": 0, "candidate_mult": 1.0,
    "lineups": 6, "use_full_contest_field": False, "field_size": 1500, "min_projection": 6.0,
    # construction limits are irrelevant here and can make the 6-lineup candidate step infeasible
    "max_under_14_proj": 99, "use_lineup_own_cap": False, "max_exposure": 1.0, "max_overlap": 8,
    "min_stack": 0, "max_per_team": 4, "min_lineup_ownership": 0.0,
}
CAL_FORCE = {"use_gb_ownership": True, "use_proj_correction": True}   # what the live builds run
CAL_MIN_BRIER = 0.0002                # smallest Brier gain worth adopting (0.1% of skill)
CAL_MIN_QLOSS = 0.01                  # smallest quantile-loss gain worth adopting (points)
CAL_MAE_TOL = 0.05                    # projection MAE may not get worse by more than this (points)
CAL_CACHE_FILE = os.path.join(HERE, "logs", "autotune_cal_cache.json")
CAL_CACHE_VERSION = "cal1"
_CAL_COLS = ["n", "n_played", "over", "under", "abs_err", "err", "q_loss", "n_gpp", "brier", "hit", "gpp_sum",
             "ceil_ratio"]


class _Captured(Exception):
    pass


def _capture_pool(opt, settings, stop):
    """Run the pipeline up to portfolio selection and return the simulated pool as a DataFrame."""
    box = {}
    orig = opt.PortfolioBuilder.select

    def hook(self, P, member, n, settings_, pool, *a, **k):
        box["df"] = pool.to_dataframe()
        raise _Captured()

    opt.PortfolioBuilder.select = hook
    try:
        try:
            opt.Pipeline(settings, SilentUI(), stop).run()
        except _Captured:
            pass
    finally:
        opt.PortfolioBuilder.select = orig
    return box.get("df")


def _pinball(y, q, tau):
    d = y - q
    return np.where(d >= 0, tau * d, (tau - 1.0) * d)


def calibration_stats(df, data, opt, mult):
    """Sufficient statistics for one pool on one slate (summable across slates)."""
    if df is None or len(df) == 0:
        return None
    by_id, by_name = data["by_id"], data["by_name"]
    pid = df["player_id"].astype(str).tolist() if "player_id" in df.columns else [""] * len(df)
    act = []
    for p, nm in zip(pid, df["name"].tolist()):
        v = by_id.get(p)
        if v is None:
            v = by_name.get(opt.name_key(nm))
        act.append(np.nan if v is None else float(v))
    d = df.assign(actual=act)
    d = d[d["actual"].notna() & (d["projection"] >= CAL_MIN_PROJ)]
    if len(d) < 10:
        return None
    played = d[d["actual"] > 0]
    e = played["actual"].values - played["projection"].values
    hit = (d["actual"].values >= mult * d["salary"].values / 1000.0).astype(float)
    gp = d["gpp_prob"].values.astype(float)
    q = (_pinball(played["actual"].values, played["ceiling"].values, 0.95)
         + _pinball(played["actual"].values, played["floor"].values, 0.10))
    return {
        "n": int(len(d)), "n_played": int(len(played)),
        "over": int((played["actual"].values > played["ceiling"].values).sum()),
        "under": int((played["actual"].values < played["floor"].values).sum()),
        "abs_err": float(np.abs(e).sum()), "err": float(e.sum()), "q_loss": float(q.sum()),
        "n_gpp": int(len(d)), "brier": float(((gp - hit) ** 2).sum()), "hit": float(hit.sum()),
        "gpp_sum": float(gp.sum()),
        "ceil_ratio": float((played["ceiling"].values / np.maximum(played["projection"].values, 1.0)).sum()),
    }


def _pooled(rows):
    """rows: list of stat dicts -> pooled metrics."""
    t = {k: float(sum(r[k] for r in rows)) for k in _CAL_COLS}
    npl, ng = max(t["n_played"], 1.0), max(t["n_gpp"], 1.0)
    base_rate = t["hit"] / ng
    brier0 = base_rate * (1 - base_rate)
    over, under = t["over"] / npl, t["under"] / npl
    return {
        "brier": t["brier"] / ng, "skill": (1 - (t["brier"] / ng) / brier0) if brier0 > 0 else 0.0,
        "q_loss": t["q_loss"] / npl, "over": over, "under": under,
        "cov_err": abs(over - 0.05) + abs(under - 0.10),
        "mae": t["abs_err"] / npl, "bias": t["err"] / npl,
        "pred_gpp": t["gpp_sum"] / ng, "act_gpp": base_rate, "ceil_ratio": t["ceil_ratio"] / npl,
        "players": int(t["n_played"]),
    }


def _cal_boot(var_rows, base_rows, n_boot=BOOTSTRAP_N):
    """Paired slate bootstrap of (base - variant) for metrics where LOWER is better."""
    ids = sorted(set(var_rows) & set(base_rows))
    if len(ids) < 2:
        return None
    v = [var_rows[i] for i in ids]
    b = [base_rows[i] for i in ids]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    keys = ("brier", "q_loss", "cov_err", "mae")
    out = {k: [] for k in keys}
    for row in idx:
        pv = _pooled([v[j] for j in row])
        pb = _pooled([b[j] for j in row])
        for k in keys:
            out[k].append(pb[k] - pv[k])
    point_v, point_b = _pooled(v), _pooled(b)
    res = {"n": len(ids)}
    alpha = (1.0 - CI_LEVEL) / 2.0 * 100
    for k in keys:
        arr = np.array(out[k])
        res[k] = {"mean": float(point_b[k] - point_v[k]), "lo": float(np.percentile(arr, alpha)),
                  "hi": float(np.percentile(arr, 100 - alpha))}
    res["var"], res["base"] = point_v, point_b
    return res


def _cal_win(c, noise):
    """True if clearly better on Brier or quantile loss and nothing material is worse."""
    if not c:
        return False
    nb = max(noise.get("brier", 0.0), CAL_MIN_BRIER)
    nq = max(noise.get("q_loss", 0.0), CAL_MIN_QLOSS)
    better = ((c["brier"]["lo"] > 0 and c["brier"]["mean"] > nb)
              or (c["q_loss"]["lo"] > 0 and c["q_loss"]["mean"] > nq))
    worse = (c["brier"]["mean"] < -nb or c["q_loss"]["mean"] < -nq or c["mae"]["mean"] < -CAL_MAE_TOL)
    return bool(better and not worse)


def _cal_verdict(c, noise, win):
    if not c:
        return "n/a"
    if win:
        return "WIN"
    nb = max(noise.get("brier", 0.0), CAL_MIN_BRIER)
    nq = max(noise.get("q_loss", 0.0), CAL_MIN_QLOSS)
    if c["brier"]["mean"] < -nb or c["q_loss"]["mean"] < -nq or c["mae"]["mean"] < -CAL_MAE_TOL:
        return "worse"
    return "no clear change"


class CalRunner(Runner):
    """Runs (config, slate, seed) up to the simulated pool and returns calibration statistics."""

    def __init__(self, opt, app):
        super().__init__(opt, app)
        try:
            with open(CAL_CACHE_FILE, "r", encoding="utf-8") as f:
                c = json.load(f)
            self.cache = c if isinstance(c, dict) else {}
        except Exception:
            self.cache = {}

    def _key(self, cfg, data, seed):
        blob = json.dumps({"cfg": _jsonable(cfg), "cap": _jsonable(CAL_CAPTURE), "force": _jsonable(CAL_FORCE),
                           "sims": CAL_SIMS, "minp": CAL_MIN_PROJ, "slate": data["sig"], "seed": seed,
                           "fp": self.fp, "v": CAL_CACHE_VERSION}, sort_keys=True, default=str)
        return hashlib.md5(blob.encode()).hexdigest()

    def run(self, cfg, data, seed):
        key = self._key(cfg, data, seed)
        if key in self.cache:
            r = dict(self.cache[key])
            r["cached"] = True
            return r
        self._wait_if_paused()
        full = dict(cfg)
        for k, v in CAL_FORCE.items():
            full.setdefault(k, v)
        s = self._settings(full, data, seed)
        for k, v in CAL_CAPTURE.items():
            if hasattr(s, k):
                setattr(s, k, v)
        s.sims = CAL_SIMS
        mult = float(getattr(s, "gpp_value_multiple", 5.5))
        stop = threading.Event()
        done = threading.Event()
        flags = {"user": False, "timeout": False}
        t0 = time.time()

        def watcher():
            while not done.wait(1.0):
                if not self._alive():
                    flags["user"] = True
                    stop.set()
                    return
                if time.time() - t0 > SLATE_TIMEOUT_SEC:
                    flags["timeout"] = True
                    stop.set()
                    return

        threading.Thread(target=watcher, daemon=True).start()
        df = None
        try:
            df = _capture_pool(self.opt, s, stop)
        except Exception as e:
            if not flags["user"]:
                self.app.ui.log(f"    {data['sid']} FAILED: {type(e).__name__}: {e}")
        finally:
            done.set()
        if flags["user"]:
            raise _UserStop()
        st = calibration_stats(df, data, self.opt, mult) if not flags["timeout"] else None
        gc.collect()
        if st is None:
            return None
        st["secs"] = round(time.time() - t0, 1)
        self.cache[key] = st
        try:
            _atomic_write_json(CAL_CACHE_FILE, self.cache)
        except Exception:
            pass
        self.slate_secs.append(st["secs"])
        out = dict(st)
        out["cached"] = False
        return out

    def run_config(self, label, cfg, slates, seed):
        out = {}
        t0 = time.time()
        for data in slates:
            m = self.run(cfg, data, seed)
            if m is not None:
                out[data["sid"]] = m
        pm = _pooled(list(out.values())) if out else None
        if pm:
            self.app.ui.log(
                f"  -> {label}: Brier {pm['brier']:.4f} | q-loss {pm['q_loss']:.3f} | beat ceiling "
                f"{pm['over'] * 100:.1f}% | below floor {pm['under'] * 100:.1f}% | MAE {pm['mae']:.2f} "
                f"| {len(out)}/{len(slates)} slates, {pm['players']} players | {time.time() - t0:.0f}s")
        return out


def run_calibration_stage(opt, app, state, stage_idx):
    stage = STAGES[stage_idx]
    log = app.ui.log
    started = time.time()
    runner = CalRunner(opt, app)
    base = copy.deepcopy(state["base"])
    for k, v in CAL_FORCE.items():
        base.setdefault(k, v)
    defaults = opt.Settings()
    log("=" * 62)
    log(f" AUTO-TUNE STAGE {stage_idx}: {stage['name']}")
    log("=" * 62)
    log("Loading archived slates...")
    tune, hold = _choose_slates(state, opt, log)
    if len(tune) < MIN_TUNE_SLATES:
        log(f"Only {len(tune)} usable slates with results (need {MIN_TUNE_SLATES}). Nothing changed.")
        return
    _save_state(state)
    allsl = tune + hold
    tune_ids = {d["sid"] for d in tune}
    log(f"Scoring slates ({len(tune)} decide, {len(hold)} holdout report only): {[d['sid'] for d in allsl]}")
    variants = _usable_variants(stage, base, defaults, log)
    if not variants:
        log("No variants to test in this stage for the current base. Moving on.")
        _finish_stage_state(state, stage_idx, stage, {"changes": {}})
        return
    n_cfg = 2 + len(variants)
    per = state.get("avg_cal_sec")
    if per:
        log(f"{len(variants)} variants + baseline + noise repeat on {len(allsl)} slates: about "
            f"{n_cfg * len(allsl) * per / 3600.0:.1f} h if nothing is cached (last measured {per:.0f}s per slate).")

    log(f"\n[1/{n_cfg}] BASELINE (seed {FIXED_SEED})")
    base_res = runner.run_config("baseline", base, allsl, FIXED_SEED)
    log(f"\n[2/{n_cfg}] BASELINE REPEAT (seed {NOISE_SEED}) - measures Monte-Carlo noise")
    rep_res = runner.run_config("baseline repeat", base, allsl, NOISE_SEED)
    base_t = {k: v for k, v in base_res.items() if k in tune_ids}
    rep_t = {k: v for k, v in rep_res.items() if k in tune_ids}
    if len(base_t) < MIN_TUNE_SLATES:
        log("Too few baseline slates completed. Nothing changed.")
        return
    nc = _cal_boot(rep_t, base_t)
    noise = {k: abs(nc[k]["mean"]) for k in ("brier", "q_loss", "cov_err", "mae")} if nc else {}

    results = []
    for i, v in enumerate(variants):
        log(f"\n[{3 + i}/{n_cfg}] {v['label']}")
        cfg = copy.deepcopy(base)
        cfg.update(v["changes"])
        res = runner.run_config(v["label"], cfg, allsl, FIXED_SEED)
        c = _cal_boot({k: x for k, x in res.items() if k in tune_ids}, base_t)
        w = _cal_win(c, noise)
        results.append({"variant": v, "cmp": c, "win": w, "res": res})
        if runner.slate_secs:
            state["avg_cal_sec"] = float(np.mean(runner.slate_secs))

    winners = {}
    for r in results:
        if r["win"]:
            g = r["variant"]["group"]
            score = r["cmp"]["q_loss"]["mean"] / max(CAL_MIN_QLOSS, 1e-9) + r["cmp"]["brier"]["mean"] / CAL_MIN_BRIER
            r["score"] = score
            if g not in winners or score > winners[g]["score"]:
                winners[g] = r
    adopted, note = {}, ""
    if winners:
        ranked = sorted(winners.values(), key=lambda r: -r["score"])
        if len(ranked) == 1:
            adopted = dict(ranked[0]["variant"]["changes"])
        else:
            combo = {}
            for r in ranked:
                combo.update(r["variant"]["changes"])
            log(f"\n[confirm] combining {len(ranked)} winning changes: {combo}")
            cfg = copy.deepcopy(base)
            cfg.update(combo)
            cres = runner.run_config("combined winners", cfg, allsl, FIXED_SEED)
            cc = _cal_boot({k: x for k, x in cres.items() if k in tune_ids}, base_t)
            bs = ranked[0]["cmp"]
            nq = max(noise.get("q_loss", 0.0), CAL_MIN_QLOSS)
            nb = max(noise.get("brier", 0.0), CAL_MIN_BRIER)
            if (_cal_win(cc, noise) and cc["q_loss"]["mean"] >= bs["q_loss"]["mean"] - nq
                    and cc["brier"]["mean"] >= bs["brier"]["mean"] - nb):
                adopted, note = combo, "(combination confirmed)"
            else:
                adopted = dict(ranked[0]["variant"]["changes"])
                note = "(combination did not confirm; kept only the best single change)"

    hold_line = None
    if adopted and hold:
        new_cfg = copy.deepcopy(base)
        new_cfg.update(adopted)
        nres = runner.run_config("holdout: new base", new_cfg, hold, FIXED_SEED)
        hb = {k: v for k, v in base_res.items() if k not in tune_ids}
        hc = _cal_boot(nres, hb)
        if hc:
            hold_line = (f"Holdout ({hc['n']} slates, informational): Brier {hc['brier']['mean']:+.4f}, "
                         f"quantile loss {hc['q_loss']['mean']:+.3f}, MAE {hc['mae']['mean']:+.3f} "
                         f"(positive = new base better)")
            if hc["brier"]["mean"] < -noise.get("brier", 0) and hc["q_loss"]["mean"] < -noise.get("q_loss", 0):
                hold_line += "  <-- WARNING: holdout disagrees; treat this change as unproven"

    new_base = copy.deepcopy(base)
    new_base.update(adopted)
    changes_txt = {k: (_current(base, defaults, k), v) for k, v in adopted.items()
                   if _current(base, defaults, k) != v}
    profiles = os.path.join(HERE, "profiles")
    start_path = os.path.join(profiles, "autotune_start.json")
    if not os.path.exists(start_path):
        _atomic_write_json(start_path, {"settings": state["base"]})
    _atomic_write_json(os.path.join(profiles, "autotune_current.json"), {"settings": new_base})
    _atomic_write_json(os.path.join(profiles, f"autotune_after_stage{stage_idx}.json"), {"settings": new_base})

    b = _pooled(list(base_t.values()))
    lines = ["", "=" * 62, f" AUTO-TUNE STAGE {stage_idx} COMPLETE: {stage['name']}", "=" * 62,
             f"Scored {len(base_t)} deciding slates, {b['players']} players (+{len(hold)} holdout slates).",
             f"Baseline: Brier {b['brier']:.4f} (skill {b['skill'] * 100:+.1f}%) | GPP-hit predicted "
             f"{b['pred_gpp'] * 100:.1f}% vs actual {b['act_gpp'] * 100:.1f}% | beat ceiling {b['over'] * 100:.1f}% "
             f"(target 5%) | below floor {b['under'] * 100:.1f}% (target 10%) | MAE {b['mae']:.2f} | "
             f"bias {b['bias']:+.2f}",
             "Seed noise (baseline vs repeat): " + ", ".join(
                 f"{k} {noise.get(k, 0):.4f}" for k in ("brier", "q_loss", "cov_err", "mae")),
             "", "Gains are (baseline - variant); positive = variant better. Brier/q-loss CI = 90% across slates.",
             f"{'variant':36s} {'dBrier':>8s} {'dQloss':>8s} {'q-loss 90% CI':>16s} {'beat95':>7s} "
             f"{'<floor':>7s} {'dMAE':>7s}  verdict"]
    for r in sorted(results, key=lambda r: -(r["cmp"]["q_loss"]["mean"] if r["cmp"] else -9)):
        c = r["cmp"]
        if not c:
            lines.append(f"{r['variant']['label'][:36]:36s}   (no completed slates)")
            continue
        lines.append(
            f"{r['variant']['label'][:36]:36s} {c['brier']['mean']:+8.4f} {c['q_loss']['mean']:+8.3f} "
            f"[{c['q_loss']['lo']:+6.3f},{c['q_loss']['hi']:+6.3f}] {c['var']['over'] * 100:6.1f}% "
            f"{c['var']['under'] * 100:6.1f}% {c['mae']['mean']:+7.3f}  {_cal_verdict(c, noise, r['win'])}")
    lines.append("")
    if adopted:
        lines.append("WINNER: " + "; ".join(f"{k} {a} -> {b_}" for k, (a, b_) in changes_txt.items())
                     + (f" {note}" if note else ""))
        for k, (a, b_) in changes_txt.items():
            lines.append(f"   {k}: {a} -> {b_}")
        if hold_line:
            lines.append(hold_line)
    else:
        lines.append("WINNER: none. No variant was clearly better calibrated than the baseline, so the base is unchanged.")
    lines.append("Saved: profiles/autotune_current.json and profiles/autotune_after_stage%d.json" % stage_idx)
    nxt = stage_idx + 1
    if FORCE_STAGE is None:
        lines.append(f"NEXT CLICK RUNS STAGE {nxt}: {STAGES[nxt]['name']}" if nxt < len(STAGES)
                     else "That was the last stage. Final profile: profiles/autotune_current.json")
    lines.append(f"Stage took {(time.time() - started) / 60:.0f} min.")
    _announce(app, lines, os.path.join(HERE, "logs", f"autotune_stage{stage_idx}_report.txt"))
    state["base"] = new_base
    _finish_stage_state(state, stage_idx, stage, {
        "changes": {k: {"from": a, "to": b_} for k, (a, b_) in changes_txt.items()},
        "calibration": {"brier": b["brier"], "q_loss": b["q_loss"], "over": b["over"], "under": b["under"]},
        "noise": noise})
    _push(app, "Auto-Tune stage complete",
          f"Stage {stage_idx}: " + ("; ".join(f"{k} {a}->{b_}" for k, (a, b_) in changes_txt.items())
                                    if adopted else "no change"))


STAGES = [
    {"name": "World model (field assumptions)", "build": _stage0},
    {"name": "Player filters", "build": _stage1},
    {"name": "Portfolio shape", "build": _stage2},
    {"name": "Lineup construction", "build": _stage3},
    {"name": "Engine calibration (player level)", "build": _stage4, "runner": "calibration"},
    {"name": "Learned models", "build": _stage5, "gate": _stage5_gate},
]


def _current(base, defaults, key):
    return base.get(key, getattr(defaults, key, None))


def _usable_variants(stage, base, defaults, log):
    out = []
    for v in stage["build"]():
        missing = [k for k in v["changes"] if not hasattr(defaults, k)]
        if missing:
            log(f"  (skipping '{v['label']}': this new_1.py has no setting {missing})")
            continue
        if all(_current(base, defaults, k) == val for k, val in v["changes"].items()):
            continue   # already the base value
        out.append(v)
    return out


# ============================================================
# COMPARISON
# ============================================================
def compare(var_res, base_res, metric=PRIMARY_METRIC):
    ids = sorted(set(var_res) & set(base_res))
    if not ids:
        return None
    d = np.array([var_res[i][metric] - base_res[i][metric] for i in ids], dtype=np.float64)
    lo, hi = bootstrap_ci(d)
    return {"n": len(ids), "mean": float(d.mean()), "lo": lo, "hi": hi,
            "up": int((d > 0).sum()), "down": int((d < 0).sum())}


def _is_win(c, noise):
    return bool(c and c["lo"] > 0 and c["mean"] > max(noise, MIN_EFFECT_FLOOR))


# ============================================================
# ONE STAGE
# ============================================================
def _announce(app, lines, report_path=None):
    for ln in lines:
        app.ui.log(ln)
        try:
            print(ln)
        except Exception:
            pass
    if report_path:
        try:
            os.makedirs(os.path.dirname(report_path), exist_ok=True)
            with open(report_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        except Exception:
            pass


def _choose_slates(state, opt, log):
    """Load usable slates and split them into tuning / holdout (stable across stages)."""
    loaded = []
    root = _archive_root()
    if os.path.isdir(root):
        for d in sorted(os.listdir(root)):
            if os.path.isdir(os.path.join(root, d)) and not d.isdigit():
                log(f"  folder '{d}': skipped - archive folders must be named by the FanDuel slate id (digits only)")
    for sid in _list_slate_ids():
        if sid in EXCLUDED_SLATES:
            log(f"  slate {sid}: skipped - listed in EXCLUDED_SLATES")
            continue
        d = load_slate_data(sid, opt, log)
        if d:
            loaded.append(d)
    loaded.sort(key=lambda d: d["sid"])
    if not state.get("holdout") and len(loaded) >= MIN_SLATES_FOR_HOLDOUT:
        state["holdout"] = [d["sid"] for d in loaded[HOLDOUT_EVERY - 1::HOLDOUT_EVERY]]
    hold_ids = set(state.get("holdout", []))
    tune = [d for d in loaded if d["sid"] not in hold_ids]
    hold = [d for d in loaded if d["sid"] in hold_ids]
    return tune, hold


def _finish_stage_state(state, stage_idx, stage, extra):
    entry = {"stage": stage_idx, "name": stage["name"],
             "finished": datetime.datetime.now().isoformat(timespec="seconds")}
    entry.update(extra)
    state["history"].append(entry)
    if FORCE_STAGE is None:
        state["next_stage"] = stage_idx + 1
    _save_state(state)


def run_stage(opt, app, state, stage_idx):
    stage = STAGES[stage_idx]
    if stage.get("runner") == "calibration":
        return run_calibration_stage(opt, app, state, stage_idx)
    log = app.ui.log
    started = time.time()

    gate = stage.get("gate")
    msg = gate(opt) if gate else None
    if msg:
        _announce(app, ["=" * 62, f" AUTO-TUNE STAGE {stage_idx}: {stage['name']} - SKIPPED",
                        "=" * 62, msg])
        _finish_stage_state(state, stage_idx, stage, {"skipped": True, "changes": {}})
        return

    runner = Runner(opt, app)
    base = copy.deepcopy(state["base"])
    defaults = opt.Settings()
    log("=" * 62)
    log(f" AUTO-TUNE STAGE {stage_idx}: {stage['name']}")
    log("=" * 62)
    log("Loading archived slates...")
    tune, hold = _choose_slates(state, opt, log)
    if len(tune) < MIN_TUNE_SLATES:
        log(f"Only {len(tune)} usable slates with results (need {MIN_TUNE_SLATES}). Nothing changed.")
        return
    _save_state(state)   # persists the holdout split
    log(f"Tuning slates ({len(tune)}): {[d['sid'] for d in tune]}")
    log(f"Holdout slates ({len(hold)}): {[d['sid'] for d in hold]}" if hold
        else "No holdout (fewer than 8 usable slates).")

    variants = _usable_variants(stage, base, defaults, log)
    if not variants:
        log("No variants to test in this stage for the current base. Moving on.")
        _finish_stage_state(state, stage_idx, stage, {"changes": {}})
        return

    n_cfg = 2 + len(variants) + 1
    per = state.get("avg_slate_sec")
    if per:
        log(f"{len(variants)} variants + baseline + noise repeat; about "
            f"{n_cfg * len(tune) * per / 3600.0:.1f} h if nothing is cached "
            f"(last measured {per:.0f}s per slate).")
    else:
        log(f"{len(variants)} variants + baseline + noise repeat on {len(tune)} slates.")

    # ---- baseline (paired reference) and noise floor
    log(f"\n[1/{n_cfg}] BASELINE (seed {FIXED_SEED})")
    base_res = runner.run_config("baseline", base, tune, FIXED_SEED)
    log(f"\n[2/{n_cfg}] BASELINE REPEAT (seed {NOISE_SEED}) - measures Monte-Carlo noise")
    base2_res = runner.run_config("baseline repeat", base, tune, NOISE_SEED)
    nc = compare(base2_res, base_res)
    noise = abs(nc["mean"]) if nc else 0.0
    if len(base_res) < MIN_TUNE_SLATES:
        log("Too few baseline slates completed. Nothing changed.")
        return
    base_rate = _mean(base_res, "hr_01")
    base_hits = float(np.mean([r["n_hits_01"] for r in base_res.values()]))

    # ---- variants
    results = []
    for i, v in enumerate(variants):
        log(f"\n[{3 + i}/{n_cfg}] {v['label']}")
        cfg = copy.deepcopy(base)
        cfg.update(v["changes"])
        res = runner.run_config(v["label"], cfg, tune, FIXED_SEED)
        c = compare(res, base_res)
        results.append({"variant": v, "cmp": c, "win": _is_win(c, noise)})
        if runner.slate_secs:
            state["avg_slate_sec"] = float(np.mean(runner.slate_secs))

    # ---- winners: best level per group
    winners = {}
    for r in results:
        if r["win"]:
            g = r["variant"]["group"]
            if g not in winners or r["cmp"]["mean"] > winners[g]["cmp"]["mean"]:
                winners[g] = r
    adopted, note, confirm = {}, "", None
    if winners:
        ranked = sorted(winners.values(), key=lambda r: -r["cmp"]["mean"])
        best_single = ranked[0]
        if len(ranked) == 1:
            adopted = dict(best_single["variant"]["changes"])
        else:
            combo = {}
            for r in ranked:
                combo.update(r["variant"]["changes"])
            log(f"\n[confirm] combining {len(ranked)} winning changes: {combo}")
            cfg = copy.deepcopy(base)
            cfg.update(combo)
            cres = runner.run_config("combined winners", cfg, tune, FIXED_SEED)
            confirm = compare(cres, base_res)
            if (confirm and confirm["mean"] > max(noise, MIN_EFFECT_FLOOR)
                    and confirm["mean"] >= best_single["cmp"]["mean"] - noise):
                adopted, note = combo, "(combination confirmed)"
            else:
                adopted = dict(best_single["variant"]["changes"])
                note = "(combination did not beat the best single change; kept only that)"

    # ---- holdout (informational only)
    hold_line = None
    if adopted and hold:
        log("\n[holdout] checking the new base on slates never used for decisions")
        new_cfg = copy.deepcopy(base)
        new_cfg.update(adopted)
        hb = runner.run_config("holdout: old base", base, hold, FIXED_SEED)
        hn = runner.run_config("holdout: new base", new_cfg, hold, FIXED_SEED)
        hc = compare(hn, hb)
        if hc:
            hold_line = (f"Holdout ({hc['n']} slates, informational): new vs old "
                         f"{hc['mean'] * 100:+.2f} pct-pts (better on {hc['up']}, worse on {hc['down']})")
            if hc["mean"] < -noise:
                hold_line += "  <-- WARNING: holdout disagrees; treat this change as unproven"

    # ---- apply + save
    new_base = copy.deepcopy(base)
    new_base.update(adopted)
    changes_txt = {k: (_current(base, defaults, k), v) for k, v in adopted.items()}

    profiles = os.path.join(HERE, "profiles")
    start_path = os.path.join(profiles, "autotune_start.json")
    if not os.path.exists(start_path):
        _atomic_write_json(start_path, {"settings": base})
    _atomic_write_json(os.path.join(profiles, "autotune_current.json"), {"settings": new_base})
    _atomic_write_json(os.path.join(profiles, f"autotune_after_stage{stage_idx}.json"),
                       {"settings": new_base})

    # ---- report
    lines = ["", "=" * 62, f" AUTO-TUNE STAGE {stage_idx} COMPLETE: {stage['name']}", "=" * 62,
             f"Tuning slates: {len(base_res)} | holdout: {len(hold)} | metric: share of lineups "
             f"in the contest's top 1%",
             f"Baseline: {_pct(base_rate)} of lineups ({base_hits:.1f} top-1% lineups per slate) | "
             f"noise floor +/-{_pct(noise)}",
             "", f"{'variant':44s} {'vs base':>9s}  {'90% CI':>17s}  up/down  verdict"]
    for r in sorted(results, key=lambda r: -(r["cmp"]["mean"] if r["cmp"] else -9)):
        c = r["cmp"]
        if not c:
            lines.append(f"{r['variant']['label'][:44]:44s}   (no completed slates)")
            continue
        if r["win"]:
            verdict = "WIN"
        elif c["hi"] < 0 and abs(c["mean"]) > noise:
            verdict = "worse"
        elif c["hi"] < 0:
            verdict = "lower, but within seed noise"
        else:
            verdict = "no clear change"
        lines.append(f"{r['variant']['label'][:44]:44s} {c['mean'] * 100:+8.2f}%  "
                     f"[{c['lo'] * 100:+6.2f},{c['hi'] * 100:+6.2f}]  "
                     f"{c['up']:>3d}/{c['down']:<3d}  {verdict}")
    if confirm:
        lines.append(f"{'combined winners':44s} {confirm['mean'] * 100:+8.2f}%  "
                     f"[{confirm['lo'] * 100:+6.2f},{confirm['hi'] * 100:+6.2f}]  "
                     f"{confirm['up']:>3d}/{confirm['down']:<3d}  confirm run")
    lines.append("")
    if adopted:
        lines.append("WINNER: " + "; ".join(f"{k} {a} -> {b}" for k, (a, b) in changes_txt.items())
                     + (f" {note}" if note else ""))
        lines.append("CHANGES TO BASE:")
        for k, (a, b) in changes_txt.items():
            lines.append(f"   {k}: {a} -> {b}")
        if hold_line:
            lines.append(hold_line)
    else:
        lines.append("WINNER: none. No variant beat the baseline by more than noise, "
                     "so the base is unchanged.")
    lines.append("Saved: profiles/autotune_current.json (Settings Preset -> 'Autotune Current') "
                 f"and profiles/autotune_after_stage{stage_idx}.json")
    nxt = stage_idx + 1
    if FORCE_STAGE is None:
        if nxt < len(STAGES):
            lines.append(f"NEXT CLICK RUNS STAGE {nxt}: {STAGES[nxt]['name']}")
        else:
            lines.append("That was the last stage. Final profile: profiles/autotune_current.json")
    lines.append(f"Stage took {(time.time() - started) / 60:.0f} min.")
    _announce(app, lines, os.path.join(HERE, "logs", f"autotune_stage{stage_idx}_report.txt"))

    state["base"] = new_base
    _finish_stage_state(state, stage_idx, stage, {
        "changes": {k: {"from": a, "to": b} for k, (a, b) in changes_txt.items()},
        "baseline_rate": base_rate, "noise": noise,
    })
    _push(app, "Auto-Tune stage complete",
          f"Stage {stage_idx}: " + ("; ".join(f"{k} {a}->{b}" for k, (a, b) in changes_txt.items())
                                    if adopted else "no change"))


# ============================================================
# ENTRY POINT
# ============================================================
def run_tuning(opt, app_instance, iterations=None):
    """Called by web_app (and the console helper). Runs ONE stage, then stops."""
    app = app_instance
    try:
        app.ui.set_status("Auto-Tuning")
    except Exception:
        pass
    try:
        state = _load_state()
        if state is None:
            state = _new_state()
            _save_state(state)
            app.ui.log("Auto-Tune: starting fresh from the base profile "
                       "(profiles/autotune_state.json created).")

        idx = int(FORCE_STAGE) if FORCE_STAGE is not None else int(state.get("next_stage", 0))

        if idx >= len(STAGES) or idx < 0:
            _announce(app, [
                "=" * 62, " AUTO-TUNE: ALL STAGES ARE COMPLETE", "=" * 62,
                "Final settings: profiles/autotune_current.json "
                "(Settings Preset -> 'Autotune Current').",
                "To start over delete profiles/autotune_state.json "
                "(and logs/autotune_cache.json to recompute everything).",
            ])
            return

        run_stage(opt, app, state, idx)

    except _UserStop:
        app.ui.log("Auto-Tune stopped. The stage was not marked complete; the next run restarts "
                   "it and finished slate runs are reused from the cache.")
    except Exception as e:
        app.ui.log(f"Auto-Tune FATAL: {type(e).__name__}: {e}\n{traceback.format_exc()}")
    finally:
        app.tuning = False
        app.tune_paused = False
        app.pause_requested = False
        try:
            app.ui.set_status("Idle")
        except Exception:
            pass


# ============================================================
# CONSOLE HELPERS
# ============================================================
class _ConsoleUI:
    def log(self, m): print(m)
    def set_status(self, s): print(f"[{s}]")
    def update_progress(self, c, t): pass


class _ConsoleApp:
    def __init__(self):
        self.ui = _ConsoleUI()
        self.tuning = True
        self.tune_paused = False
        self.pause_requested = False

    def send_push(self, title, body):
        pass


def _status():
    st = _load_state()
    if not st:
        print("No auto-tune state yet. The first run starts at stage 0 from the base profile.")
        return
    n = st.get("next_stage", 0)
    print(f"Next stage: {n}" + (f" ({STAGES[n]['name']})" if n < len(STAGES) else " (all done)"))
    for h in st.get("history", []):
        ch = h.get("changes") or {}
        txt = ("; ".join(f"{k} {v['from']}->{v['to']}" for k, v in ch.items())
               or ("skipped" if h.get("skipped") else "no change"))
        print(f"  stage {h['stage']} {h['name']}: {txt}")
    print("Current base differences from the original base:")
    for k, v in st["base"].items():
        if DEFAULT_BASE.get(k) != v:
            print(f"  {k}: {DEFAULT_BASE.get(k)} -> {v}")


if __name__ == "__main__":
    import importlib
    if "--status" in sys.argv:
        _status()
    elif "--rebase-live" in sys.argv:
        st = _load_state() or _new_state()
        live, src = _live_profile()
        if not live:
            print("no archived live build with settings.json found; nothing changed")
        else:
            st["base"] = copy.deepcopy(DEFAULT_BASE)
            st["base"].update(live)
            st["origin"] = src
            st.setdefault("notes", []).append(
                f"{datetime.datetime.now().isoformat(timespec='seconds')}: base rebased onto live build {src}; "
                f"earlier stage results were measured on the old base")
            _save_state(st)
            print(f"base rebased onto the live build {src}; next stage is {st.get('next_stage', 0)}")
    elif "--reset" in sys.argv:
        if os.path.exists(STATE_FILE):
            os.remove(STATE_FILE)
            print("removed", STATE_FILE)
    elif "--run" in sys.argv:
        sys.path.insert(0, HERE)
        if "--stage" in sys.argv:
            FORCE_STAGE = int(sys.argv[sys.argv.index("--stage") + 1])
        run_tuning(importlib.import_module("new_1"), _ConsoleApp())
    else:
        print(__doc__)
