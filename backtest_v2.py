"""
backtest_v2.py - the rebuilt Backtest engine behind the web app's Backtest tab.
===============================================================================
What it adds over the old single-slate backtest
  * a percentile SCORECARD (lineups in the top 0.1% / 1% / 5% / 10% / 20%, median and best finish, cash rate, ROI and
    ROI without the single best lineup) instead of ROI alone - ROI on one slate is mostly one or two lineups
  * scopes: ONE slate, the 5 MOST RECENT slates, or ALL archived slates (quick tests vs full tests)
  * two modes: REBUILD (re-run the engine with your current settings) or EVALUATE ARCHIVED LINEUPS (instant)
  * every slate is labelled holdout / tuning (used by Auto-Tune, so flattering) / new, and results are averaged per
    slate with a 90% confidence interval that resamples SLATES (the unit that actually varies)
  * a FAIRNESS HEADER on every run: availability source, as-of date, payout table, contest size, tuning vs holdout
  * runs are saved (logs\\backtest_runs) and can be COMPARED slate by slate, with the settings that differ listed;
    two runs with identical settings but different seeds show you the pure Monte-Carlo noise
  * an ENGINE CALIBRATION view: projection bias/MAE, ceiling/floor coverage, GPP-probability reliability and
    ownership error, measured on the archived pool.csv files against what really happened

It reads and writes only: logs\\backtest_runs\\*.json.  It never edits new_1.py, auto_tune.py or any setting file.
Scoring matches auto_tune.py (same thresholds, same payout tables), so the numbers are comparable with Auto-Tune.
"""
import copy
import datetime as dt
import glob
import hashlib
import json
import os
import re
import threading
import time
import traceback

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(HERE, "logs", "backtest_runs")
AT_STATE = os.path.join(HERE, "profiles", "autotune_state.json")
DEFAULT_EXCLUDED = {"136288"}                     # 2-game slate; Auto-Tune excludes it too
CUTS = (("top_0_1", 0.001, "top 0.1%"), ("top_1", 0.01, "top 1%"), ("top_5", 0.05, "top 5%"),
        ("top_10", 0.10, "top 10%"), ("top_20", 0.20, "top 20%"))
CI = 0.90
N_BOOT = 2000
_PID = re.compile(r"\((\d+-\d+)\)")
_SKIP_KEYS = {"slate_path", "template_path", "news_overrides", "player_limits", "exclude_slate_id", "asof_date",
              "seed", "contest_entries", "entry_fee", "payout_tiers_text"}

# (key, label, format, higher_is_better) - the UI uses this to draw the scorecard
METRICS = [
    ("rate_top_0_1", "Lineups in the top 0.1%", "pct2", True),
    ("rate_top_1", "Lineups in the top 1%", "pct2", True),
    ("rate_top_5", "Lineups in the top 5%", "pct1", True),
    ("rate_top_10", "Lineups in the top 10%", "pct1", True),
    ("rate_top_20", "Lineups in the top 20%", "pct1", True),
    ("median_pct", "Median lineup finish (field percentile, lower = better)", "fin", False),
    ("best_pct", "Best lineup finish (field percentile, lower = better)", "fin2", False),
    ("cash_rate", "Cash rate", "pct1", True),
    ("roi", "ROI (lumpy - one lineup can drive it)", "roi", True),
    ("roi_ex_best", "ROI without the single best lineup", "roi", True),
]


# ======================================================================================================
# generic helpers
# ======================================================================================================
def _clean(o):
    """json-safe copy: numpy -> python, NaN/inf -> None"""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _at():
    try:
        import auto_tune
        return auto_tune
    except Exception:
        return None


def excluded():
    at = _at()
    try:
        return {str(x) for x in at.EXCLUDED_SLATES}
    except Exception:
        return set(DEFAULT_EXCLUDED)


def mean_ci(vals, rng, n_boot=N_BOOT, ci=CI):
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return dict(mean=None, lo=None, hi=None, n=0)
    mean = float(v.mean())
    if len(v) < 3:
        return dict(mean=mean, lo=None, hi=None, n=int(len(v)))
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    bm = v[idx].mean(axis=1)
    a = (1 - ci) / 2 * 100
    return dict(mean=mean, lo=float(np.percentile(bm, a)), hi=float(np.percentile(bm, 100 - a)), n=int(len(v)))


# ======================================================================================================
# scoring (mirrors auto_tune.score_lineups so the numbers line up with Auto-Tune)
# ======================================================================================================
def lineup_scores(lineups, players, by_id, by_name, name_key):
    out = []
    for lu in lineups:
        t = 0.0
        for idx in lu:
            p = players[idx]
            pid = getattr(p, "player_id", None)
            v = by_id.get(str(pid)) if pid else None
            if v is None:
                v = by_name.get(name_key(p.name), 0.0)
            t += float(v)
        out.append(t)
    return np.array(out, dtype=float)


def scorecard(scores, field_asc, prize_fn=None):
    """prize_fn(rank/n array) -> prize in dollars per lineup (already times the fee), or None to skip money."""
    s = np.asarray(scores, dtype=float)
    asc = np.asarray(field_asc, dtype=float)
    m, n = len(s), len(asc)
    if m == 0 or n == 0:
        return None
    desc = asc[::-1]
    hits = {}
    for key, frac, _ in CUTS:
        thr = float(desc[max(0, min(n - 1, int(n * frac)))])
        hits[key] = int((s >= thr).sum())
    rank = 1 + n - np.searchsorted(asc, s, side="right")
    pct = rank / n
    card = dict(n_lineups=int(m), n_field=int(n), hits=hits, first=int((s >= asc[-1]).sum()),
                best_rank=int(rank.min()), best_pct=float(pct.min()), median_pct=float(np.median(pct)),
                mean_pct=float(pct.mean()), best_score=float(s.max()), mean_score=float(s.mean()),
                top_score=float(asc[-1]), cash_rate=None, roi=None, roi_ex_best=None, won=None, spent=None,
                best_prize_share=None)
    prizes = None
    if prize_fn is not None:
        try:
            prizes = np.asarray(prize_fn(pct), dtype=float)
            prizes = np.where(np.isfinite(prizes), prizes, 0.0)
        except Exception:
            prizes = None
    if prizes is not None:
        card["_prizes"] = prizes
    return card


def finish_money(card, fee):
    """fills the money fields of a scorecard (kept separate so tests can feed prizes directly)"""
    prizes = card.pop("_prizes", None)
    if prizes is None:
        return card
    m = card["n_lineups"]
    spent = max(m * fee, 1e-9)
    won = float(prizes.sum())
    biggest = float(prizes.max()) if len(prizes) else 0.0
    card.update(cash_rate=float((prizes > 0).mean()), roi=(won - spent) / spent * 100.0,
                roi_ex_best=((won - biggest) - spent) / spent * 100.0, won=won, spent=float(spent),
                best_prize_share=(biggest / won) if won > 0 else 0.0)
    return card


def score_slate(scores, field, prize_maker=None):
    """one slate -> scorecard with money (when a payout table is available)"""
    fn = prize_maker(field) if prize_maker else None
    card = scorecard(scores, field["asc"], fn)
    if card is None:
        return None
    return finish_money(card, field.get("fee", 0.05))


def flat(card):
    f = {"n_lineups": card["n_lineups"]}
    for key, _, _ in CUTS:
        f["hits_" + key] = card["hits"][key]
        f["rate_" + key] = card["hits"][key] / card["n_lineups"]
    for k in ("median_pct", "best_pct", "mean_pct", "cash_rate", "roi", "roi_ex_best", "best_score", "mean_score"):
        f[k] = card.get(k)
    f["first"] = card.get("first", 0)
    return f


# ======================================================================================================
# aggregation and comparison
# ======================================================================================================
def aggregate(per_slate, labels, n_boot=N_BOOT, seed=0):
    """per_slate: {sid: flat}, labels: {sid: 'holdout'|'tuning'|'new'}.  Equal weight per slate."""
    rng = np.random.default_rng(seed)
    groups = {"all": list(per_slate)}
    for lab in ("holdout", "tuning", "new"):
        ids = [s for s in per_slate if labels.get(s) == lab]
        if ids:
            groups[lab] = ids
    keys = [k for k, _, _, _ in METRICS]
    out = {}
    for g, ids in groups.items():
        met = {k: mean_ci([per_slate[s].get(k) for s in ids], rng, n_boot) for k in keys}
        tot_l = sum(per_slate[s]["n_lineups"] for s in ids)
        out[g] = dict(n_slates=len(ids), lineups=int(tot_l), metrics=met,
                      hits={k: int(sum(per_slate[s]["hits_" + k] for s in ids)) for k, _, _ in CUTS})
    return out


def paired_compare(a_slates, b_slates, keys=None, n_boot=N_BOOT, seed=0):
    """a_slates/b_slates: {sid: flat}.  Slate-by-slate differences (b - a) on the slates both runs scored."""
    rng = np.random.default_rng(seed)
    common = sorted(set(a_slates) & set(b_slates))
    rows = []
    for key, label, fmt, hib in METRICS:
        if keys and key not in keys:
            continue
        d, wins, losses = [], 0, 0
        for s in common:
            x, y = a_slates[s].get(key), b_slates[s].get(key)
            if x is None or y is None:
                continue
            d.append(y - x)
            if abs(y - x) > 1e-12:
                better = (y > x) == hib
                wins += int(better)
                losses += int(not better)
        ci = mean_ci(d, rng, n_boot)
        verdict = "no clear difference"
        if ci["lo"] is not None:
            good = (ci["lo"] > 0) if hib else (ci["hi"] < 0)
            bad = (ci["hi"] < 0) if hib else (ci["lo"] > 0)
            verdict = "B better" if good else ("A better" if bad else "no clear difference")
        rows.append(dict(key=key, label=label, fmt=fmt, higher_is_better=hib, mean_diff=ci["mean"], lo=ci["lo"],
                         hi=ci["hi"], b_wins=wins, a_wins=losses, n=ci["n"], verdict=verdict))
    return dict(n_common=len(common), slates=common, only_a=sorted(set(a_slates) - set(b_slates)),
                only_b=sorted(set(b_slates) - set(a_slates)), rows=rows)


# ======================================================================================================
# settings snapshot (to show what differs between two runs)
# ======================================================================================================
def snapshot(settings):
    d = {}
    try:
        items = list(vars(settings).items())
    except TypeError:
        items = [(k, getattr(settings, k, None)) for k in dir(settings) if not k.startswith("_")]
    prim = (bool, int, float, str)
    for k, v in items:
        if k.startswith("_") or k in _SKIP_KEYS:
            continue
        if v is None or isinstance(v, prim):
            d[k] = v
        elif isinstance(v, (list, tuple)) and len(v) <= 40 and all(x is None or isinstance(x, prim) for x in v):
            d[k] = list(v)
        elif isinstance(v, dict) and len(v) <= 40 and all(x is None or isinstance(x, prim) for x in v.values()):
            d[k] = {str(a): b for a, b in v.items()}
    return _clean(d)


def settings_hash(snap):
    return hashlib.md5(json.dumps(snap, sort_keys=True, default=str).encode()).hexdigest()[:10]


def diff_settings(a, b):
    out = []
    for k in sorted(set(a) | set(b)):
        if a.get(k) != b.get(k):
            out.append(dict(key=k, a=a.get(k), b=b.get(k)))
    return out


# ======================================================================================================
# the contest: field points, payouts
# ======================================================================================================
def load_field(opt, results_path, at=None):
    """Everything needed to score lineups against the real contest of one archived slate."""
    rdf = opt.read_results_csv(results_path)
    if "Points" not in rdf.columns:
        raise ValueError("results file has no Points column")
    pts = pd.to_numeric(rdf["Points"], errors="coerce").dropna().values
    if len(pts) < 100:
        raise ValueError(f"only {len(pts)} entries in the results file")
    by_id, by_name = opt.results_player_scores(rdf)
    payout_text, fee, src = None, 0.05, "none (money columns skipped)"
    if at is not None:
        fee = float(getattr(at, "FEE", 0.05))
        try:
            real = at.parse_contest_payouts(rdf)
        except Exception:
            real = None
        if real:
            payout_text, fee, _seats = real
            src = "real prize table"
        else:
            try:
                payout_text = at.scaled_payout_text(at.REF_PAYOUT_TEXT, at.REF_FIELD_SIZE, len(pts))
                src = "scaled reference table (approximate - the results file has no prize table)"
            except Exception:
                payout_text = None
    return dict(asc=np.sort(pts.astype(np.float64)), n=int(len(pts)), by_id=by_id, by_name=by_name, rdf=rdf,
                payout_text=payout_text, fee=float(fee), payout_src=src)


def prize_maker_for(opt):
    def make(field):
        if not field.get("payout_text"):
            return None
        table = opt.PayoutTable(field["payout_text"], field["n"], field["fee"])
        fee = field["fee"]
        return lambda frac: np.asarray(table(np.asarray(frac, dtype=float)), dtype=float) * fee
    return make


# ======================================================================================================
# slates, groups, scopes
# ======================================================================================================
def game_date(a):
    try:
        with open(os.path.join(os.path.dirname(a["path"]), "meta.json")) as f:
            return str(json.load(f).get("game_date", ""))[:10]
    except Exception:
        return ""


def group_of(a, state=None, saved=None):
    sid = str(a["slate_id"])
    if sid in excluded():
        return "excluded"
    if state is None:
        try:
            with open(AT_STATE, encoding="utf-8") as f:
                state = json.load(f)
            saved = os.path.getmtime(AT_STATE)
        except Exception:
            state, saved = {}, None
    if sid in set(map(str, state.get("holdout", []))):
        return "holdout"
    try:
        rt = os.path.getmtime(a["results_path"])
    except OSError:
        rt = None
    if saved and rt and rt > saved:
        return "new"
    return "tuning"


def slate_list(app):
    try:
        with open(AT_STATE, encoding="utf-8") as f:
            state = json.load(f)
        saved = os.path.getmtime(AT_STATE)
    except Exception:
        state, saved = {}, None
    ex = excluded()
    out = []
    for a in sorted(app.list_archives(), key=lambda x: int(x["slate_id"])):
        out.append(dict(slate_id=str(a["slate_id"]), date=game_date(a), label=group_of(a, state, saved),
                        excluded=str(a["slate_id"]) in ex, path=a["path"], results_path=a["results_path"]))
    return out


def select_scope(app, scope, slate_id=None):
    items = slate_list(app)
    if scope == "one":
        return [x for x in items if x["slate_id"] == str(slate_id)]
    usable = [x for x in items if not x["excluded"]]
    if scope == "recent5":
        return usable[-5:]
    return usable


# ======================================================================================================
# building one slate's settings (same rules as the old Backtest, plus the fairness bookkeeping)
# ======================================================================================================
def settings_for(app, a, field, seed=None, lineups=None, match=True, log=print, lock_outs=False, keep_min_proj=False,
                 news="build"):
    """-> (settings, info) or (None, reason)
    news="build" (default): projections + availability from the build before lock (as always).
    news="swap" (11/30): from the last late swap on the contest day (swap_snapshot.py), if one was saved;
    otherwise falls back to the build and says so in info["news"]."""
    opt = app.opt
    s = copy.deepcopy(app.settings)
    s.pool_include = []   # tonight's Put-in-pool picks must not leak into runs on other slates
    s.slate_path = a["path"]
    tmpl = os.path.join(os.path.dirname(a["path"]), "template.csv")
    if os.path.exists(tmpl):
        s.template_path = tmpl
    rdf = field["rdf"]
    avail_path, news_label = a["path"], "build"
    if news == "swap":
        try:
            import swap_snapshot
            sp = swap_snapshot.latest(a["slate_id"], a["path"])
        except Exception as e:
            sp = None
            log(f"    swap news lookup failed ({e})")
        if sp:
            s.slate_path = avail_path = sp
            news_label = swap_snapshot.label(sp)
        else:
            news_label = "build (no late-swap snapshot saved for this slate)"
        log(f"    news: {news_label}")

    n_entries = 150
    try:
        user = app._fd_user()
        if user and "EntryName" in rdf.columns:
            u = rdf[rdf["EntryName"].astype(str).str.contains(user, case=False, na=False, regex=False)]
            if len(u) > 0:
                n_entries = int(len(u))
    except Exception:
        pass
    s.lineups = int(lineups) if lineups else n_entries

    try:   # a past slate must be the Main slate, not After Hours
        df_check = pd.read_csv(a["path"])
        df_check.columns = [str(c).strip().lower() for c in df_check.columns]
        if "slate" in df_check.columns:
            names = df_check["slate"].dropna().astype(str).str.strip().unique()
            if not any("main" in str(x).lower() for x in names):
                return None, f"slate file is not 'Main' (found {list(names)}) - DFF projections were downloaded after games started"
    except Exception as e:
        log(f"    WARNING: could not verify the slate column ({e})")

    info = dict(n_entries=n_entries, news=news_label)
    try:
        bt_ovr, bt_info = opt.build_time_availability(avail_path, log)
    except Exception as e:
        bt_ovr, bt_info = None, str(e)
    if bt_ovr is not None:
        overrides, info["availability"] = bt_ovr, ("late-swap" if avail_path != a["path"] else "build-time")
    else:
        played = {k for k, v in field["by_name"].items() if v > 0}
        temp_pool = opt.DataLoader().load_slate(a["path"], s, lambda *x: None)
        overrides = {p.name: (1.0 if opt.name_key(p.name) in played else 0.0) for p in temp_pool.all_players()}
        info["availability"] = "hindsight"
    if lock_outs:      # players the crowd already knew were out by lock (scored 0 AND on under 2% of contest lineups); players who played are never removed
        try:
            import backtest_lockouts
            info["lock_outs"] = len(backtest_lockouts.apply_lock_outs(overrides, a["results_path"], opt.name_key, log))
        except Exception as e:
            log(f"    lock-time outs not applied ({e})")
    s.news_overrides = overrides
    s.use_news = True
    s.skip_live_news = True
    s.news_refresh_lines = False
    s.news_reprice = 0.0
    s.news_own_boost = 0.0

    try:
        s.asof_date = opt.slate_asof_date(a["path"])
    except Exception:
        s.asof_date = ""
    info["asof"] = s.asof_date or ""
    s.exclude_slate_id = str(a["slate_id"])
    if keep_min_proj and float(getattr(s, "min_lineup_projection", 0.0) or 0.0) > 0.0:
        # a single-slate test: the number you typed is used as typed (it is a floor on every rebuilt lineup's projected score)
        log(f"    Min Lineup Proj Score {float(s.min_lineup_projection):.1f} is ON for this single-slate rebuild.")
    else:
        s.min_lineup_projection = 0.0   # a score target for one night does not transfer to another night's slate
    s.min_stars = s.min_chalk_high = s.min_chalk_low = s.max_teams = 0   # nor do the per-lineup rules
    s.min_player_projection = 0.0
    if seed is not None and hasattr(s, "seed"):
        s.seed = int(seed)
    info["seed"] = getattr(s, "seed", None)
    if match and field.get("payout_text") and hasattr(s, "payout_tiers_text"):
        s.contest_entries = field["n"]
        s.entry_fee = field["fee"]
        s.payout_tiers_text = field["payout_text"]
        info["contest_matched"] = True
    else:
        info["contest_matched"] = False
    return s, info


# ======================================================================================================
# the fairness header
# ======================================================================================================
def fairness(run):
    sl = [x for x in run["slates"] if x.get("status") == "ok"]
    items = []
    def add(level, text):
        items.append(dict(level=level, text=text))
    if not sl:
        return items
    mode = run["mode"]
    if mode == "existing":
        add("info", "Evaluated the lineups that were ARCHIVED when each slate was built (no rebuild) - this grades the past builds, not your current settings.")
    else:
        add("info", "Rebuilt every slate with your CURRENT settings and today's code.")
    av = [x.get("availability") for x in sl if x.get("availability")]
    if mode == "rebuild" and av:
        h = av.count("hindsight")
        if h:
            add("warn", f"{h} of {len(av)} slates used HINDSIGHT availability (0 FPTS = out) because no build-time snapshot was archived - slightly flattering.")
        else:
            add("ok", "Availability is what was known when each slate was built (archived pool), minus players who were already out at lock (scored 0 and on under 2% of contest lineups).")
        ls = av.count("late-swap")
        if ls:
            add("info", f"News: {ls} of {len(av)} slates used the LAST LATE SWAP's news and projections (saved at swap time); the rest used the build before lock.")
        elif any(str(x.get("news") or "").startswith("build (no late-swap") for x in sl):
            add("warn", "News: you chose late-swap news, but no slate had a saved late-swap snapshot - every slate used the build before lock.")
        miss = [x["slate_id"] for x in sl if not x.get("asof")]
        if miss:
            add("warn", f"No game date for slate(s) {', '.join(miss)} - NBA game logs were NOT cut at the slate date (possible look-ahead).")
        else:
            add("ok", "NBA game logs were cut at each slate's date (no look-ahead).")
        add("info", "Learned models (ownership / projection correction) skip the slate being tested but may have trained on LATER slates.")
        if run.get("match_contest"):
            add("ok", "The simulated contest uses each slate's real size, fee and prize table.")
        else:
            add("warn", "The simulated contest uses your current contest settings, not each slate's real contest.")
    src = [x.get("payout_src", "") for x in sl]
    scaled = sum(1 for p in src if p.startswith("scaled") or p.startswith("none"))
    if scaled:
        add("warn", f"{scaled} of {len(sl)} slates have no real prize table - their money columns use a scaled reference table (approximate).")
    else:
        add("ok", "Money columns use the real prize table of every slate.")
    labs = [x.get("label") for x in sl]
    h, t, n = labs.count("holdout"), labs.count("tuning"), labs.count("new")
    if t and not (h or n):
        add("warn", f"All {t} slates were used by Auto-Tune to choose settings (in-sample) - results look better than they will on new slates.")
    elif t:
        add("warn", f"{t} slate(s) are in-sample (Auto-Tune tuned on them). Judge the settings on the {h} holdout + {n} new slate(s), shown separately below.")
    else:
        add("ok", f"Only holdout/new slates ({h + n}) - not used to choose settings.")
    top1 = sum(x["card"]["hits"]["top_1"] for x in sl)
    lu = sum(x["card"]["n_lineups"] for x in sl)
    if lu:
        step = 100.0 / lu
        add("info" if top1 >= 25 else "warn",
            f"{top1} top-1% hits from {lu:,} lineups; one hit moves the top-1% rate by {step:.2f} points. "
            + ("Enough hits to read broad differences." if top1 >= 25 else "Few hits - treat the top-1% rate as a hint; the top-5%/10% rows are steadier."))
    if run.get("seed") is None:
        add("info", "Seed: the settings' own seed (blank = random each run).")
    else:
        add("info", f"Seed fixed at {run['seed']}.")
    return items


# ======================================================================================================
# saved runs
# ======================================================================================================
def _run_path(rid):
    return os.path.join(RUNS_DIR, re.sub(r"[^A-Za-z0-9_.-]", "", str(rid)) + ".json")


def save_run(run):
    os.makedirs(RUNS_DIR, exist_ok=True)
    tmp = _run_path(run["id"]) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_clean(run), f)
    os.replace(tmp, _run_path(run["id"]))


def load_run(rid):
    with open(_run_path(rid), encoding="utf-8") as f:
        return json.load(f)


def list_runs(limit=40):
    out = []
    for p in glob.glob(os.path.join(RUNS_DIR, "*.json")):
        try:
            with open(p, encoding="utf-8") as f:
                r = json.load(f)
            ag = (r.get("aggregate") or {}).get("all", {})
            m = ag.get("metrics", {})
            out.append(dict(id=r["id"], created=r.get("created", ""), title=r.get("title", r["id"]), scope=r.get("scope"),
                            mode=r.get("mode"), n_slates=ag.get("n_slates", 0), partial=bool(r.get("partial")),
                            settings_hash=r.get("settings_hash"), seed=r.get("seed"),
                            top1=(m.get("rate_top_1") or {}).get("mean"), top5=(m.get("rate_top_5") or {}).get("mean")))
        except Exception:
            continue
    out.sort(key=lambda x: x["created"], reverse=True)
    return out[:limit]


def compare_runs(a_id, b_id):
    a, b = load_run(a_id), load_run(b_id)
    fa = {x["slate_id"]: x["flat"] for x in a["slates"] if x.get("status") == "ok"}
    fb = {x["slate_id"]: x["flat"] for x in b["slates"] if x.get("status") == "ok"}
    cmp_ = paired_compare(fa, fb)
    same = a.get("settings_hash") == b.get("settings_hash") and a.get("mode") == b.get("mode")
    notes = []
    if same and a.get("seed") != b.get("seed"):
        notes.append("Same settings, different seeds: every difference below is pure simulation noise. That is your noise floor.")
    elif same and a.get("mode") == "rebuild":
        notes.append("Identical settings and seed: differences should be zero (rebuild mode) - if not, the build is not deterministic.")
    if a.get("mode") != b.get("mode"):
        notes.append("The runs use different modes (rebuild vs archived lineups) - not a like-for-like settings comparison.")
    if cmp_["n_common"] < 5:
        notes.append(f"Only {cmp_['n_common']} slates in common - differences this small are hints, not evidence.")
    return dict(a=dict(id=a["id"], title=a.get("title"), mode=a.get("mode"), seed=a.get("seed")),
                b=dict(id=b["id"], title=b.get("title"), mode=b.get("mode"), seed=b.get("seed")),
                compare=cmp_, same_settings=same, notes=notes,
                settings_diff=diff_settings(a.get("settings") or {}, b.get("settings") or {}))


# ======================================================================================================
# engine calibration: pool.csv predictions vs what happened
# ======================================================================================================
def contest_ownership(rdf, name_key):
    """results file -> ({player_id: %}, {name_key: %}) from the %Drafted column"""
    by_id, by_name = {}, {}
    if "Player" not in rdf.columns or "%Drafted" not in rdf.columns:
        return by_id, by_name
    seen = set()
    for pl, dr in zip(rdf["Player"], rdf["%Drafted"]):
        pl = str(pl)
        if pl in seen:
            continue
        seen.add(pl)
        try:
            v = float(str(dr).replace("%", "").strip())
        except ValueError:
            continue
        m = _PID.search(pl)
        if m:
            by_id[m.group(1)] = v
        by_name[name_key(re.sub(r"\s*\(\d+-\d+\)", "", pl))] = v
    return by_id, by_name


def calibration_frame(pool_df, field, name_key, own_maps, mult, sid):
    """pool.csv rows joined with actual FPTS and actual contest ownership"""
    df = pool_df.copy()
    df["actual"] = np.nan
    df["own_actual"] = np.nan
    oid, onm = own_maps
    for i, r in df.iterrows():
        pid = str(r.get("player_id", ""))
        v = field["by_id"].get(pid)
        if v is None:
            v = field["by_name"].get(name_key(r["name"]))
        if v is not None:
            df.at[i, "actual"] = float(v)
        o = oid.get(pid)
        if o is None:
            o = onm.get(name_key(r["name"]))
        if o is not None:
            df.at[i, "own_actual"] = float(o)
    df["sid"] = str(sid)
    df["mult"] = float(mult)
    return df


TIERS = ((0, 5000, "under $5k"), (5000, 7000, "$5k-7k"), (7000, 9000, "$7k-9k"), (9000, 99999, "$9k+"))
GPP_BINS = (0, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 1.0001)
OWN_BINS = (0, 2, 5, 10, 20, 101)


def calibrate(df, n_boot=N_BOOT, seed=0):
    """df from calibration_frame rows, all slates concatenated -> tables for the UI"""
    rng = np.random.default_rng(seed)
    out = dict(n_players=int(len(df)), n_slates=int(df["sid"].nunique()))
    m = df[df["actual"].notna()].copy()
    out["matched"] = int(len(m))
    played = m[m["actual"] > 0].copy()
    out["dnp_share"] = float(1 - len(played) / max(len(m), 1))
    err = played["actual"] - played["projection"]
    proj = dict(n=int(len(played)), mae=float(err.abs().mean()) if len(played) else None,
                rmse=float(np.sqrt((err ** 2).mean())) if len(played) else None,
                bias=float(err.mean()) if len(played) else None)
    if len(played) > 3 and played["projection"].std() > 0:
        proj["slope"] = float(np.polyfit(played["projection"], played["actual"], 1)[0])
        proj["corr"] = float(np.corrcoef(played["projection"], played["actual"])[0, 1])
    per = []
    for sid, g in played.groupby("sid"):
        e = g["actual"] - g["projection"]
        per.append(dict(sid=sid, n=int(len(g)), bias=float(e.mean()), mae=float(e.abs().mean())))
    proj["per_slate"] = per
    proj["bias_ci"] = mean_ci([p["bias"] for p in per], rng, n_boot)
    tiers = []
    for lo, hi, lab in TIERS:
        g = played[(played["salary"] >= lo) & (played["salary"] < hi)]
        if len(g) >= 8:
            e = g["actual"] - g["projection"]
            tiers.append(dict(tier=lab, n=int(len(g)), mean_proj=float(g["projection"].mean()), mean_actual=float(g["actual"].mean()),
                              bias=float(e.mean()), mae=float(e.abs().mean()),
                              over_ceiling=float((g["actual"] > g["ceiling"]).mean()),
                              under_floor=float((g["actual"] < g["floor"]).mean())))
    proj["tiers"] = tiers
    out["projection"] = proj
    out["spread"] = dict(over_ceiling=float((played["actual"] > played["ceiling"]).mean()) if len(played) else None,
                         under_floor=float((played["actual"] < played["floor"]).mean()) if len(played) else None,
                         target_over=0.05, target_under=0.10)

    # GPP-hit probability: hit = actual >= multiple x salary/1000 (DNPs count as misses; they are in the sim too)
    g = m.copy()
    g["hit"] = (g["actual"] >= g["mult"] * g["salary"] / 1000.0).astype(float)
    bins = []
    for lo, hi in zip(GPP_BINS[:-1], GPP_BINS[1:]):
        b = g[(g["gpp_prob"] >= lo) & (g["gpp_prob"] < hi)]
        if len(b) >= 5:
            bins.append(dict(lo=lo, hi=min(hi, 1.0), n=int(len(b)), predicted=float(b["gpp_prob"].mean()), actual=float(b["hit"].mean())))
    if len(g):
        brier = float(((g["gpp_prob"] - g["hit"]) ** 2).mean())
        base = float(g["hit"].mean())
        brier0 = float(((base - g["hit"]) ** 2).mean())
        out["gpp"] = dict(bins=bins, brier=brier, brier_base=brier0, skill=(1 - brier / brier0) if brier0 > 0 else None,
                          base_rate=base, mean_predicted=float(g["gpp_prob"].mean()), n=int(len(g)))
    else:
        out["gpp"] = dict(bins=[], n=0)

    # ownership
    o = m[m["own_actual"].notna()].copy()
    o["pred"] = o["ownership"] * 100.0
    if len(o):
        e = o["pred"] - o["own_actual"]
        own = dict(n=int(len(o)), mae=float(e.abs().mean()), bias=float(e.mean()),
                   rank_corr=float(o["pred"].rank().corr(o["own_actual"].rank())))
        ob = []
        for lo, hi in zip(OWN_BINS[:-1], OWN_BINS[1:]):
            b = o[(o["pred"] >= lo) & (o["pred"] < hi)]
            if len(b) >= 5:
                ob.append(dict(lo=lo, hi=min(hi, 100), n=int(len(b)), predicted=float(b["pred"].mean()),
                               actual=float(b["own_actual"].mean()), mae=float((b["pred"] - b["own_actual"]).abs().mean())))
        own["bins"] = ob
        own["per_slate"] = [dict(sid=sid, n=int(len(gg)), mae=float((gg["pred"] - gg["own_actual"]).abs().mean()))
                            for sid, gg in o.groupby("sid")]
        out["ownership"] = own
    else:
        out["ownership"] = dict(n=0)
    return out


def run_calibration(app, scope="all", slate_id=None):
    opt = app.opt
    at = _at()
    items = select_scope(app, scope, slate_id)
    frames, notes = [], []
    for a in items:
        sid = a["slate_id"]
        folder = os.path.dirname(a["path"])
        pool_path = os.path.join(folder, "pool.csv")
        if not os.path.exists(pool_path):
            notes.append(f"{sid}: no pool.csv in the archived run - skipped")
            continue
        try:
            field = load_field(opt, a["results_path"], at)
            pool_df = pd.read_csv(pool_path)
            need = {"name", "salary", "projection", "ownership", "ceiling", "floor", "gpp_prob"}
            if not need.issubset(pool_df.columns):
                notes.append(f"{sid}: pool.csv lacks {sorted(need - set(pool_df.columns))} - skipped")
                continue
            mult = getattr(app.settings, "gpp_value_multiple", 5.5)
            try:
                with open(os.path.join(folder, "settings.json")) as f:
                    mult = float(json.load(f).get("gpp_value_multiple", mult))
            except Exception:
                pass
            frames.append(calibration_frame(pool_df, field, opt.name_key, contest_ownership(field["rdf"], opt.name_key), mult, sid))
        except Exception as e:
            notes.append(f"{sid}: {type(e).__name__}: {e} - skipped")
    if not frames:
        return dict(ok=False, message="No usable archived slates. " + "; ".join(notes), notes=notes)
    df = pd.concat(frames, ignore_index=True)
    cal = calibrate(df)
    cal.update(ok=True, notes=notes, scope=scope, slates=[a["slate_id"] for a in items],
               caveat="Players nobody drafted are missing from the results files, so very low-owned players are under-represented.")
    return _clean(cal)


# ======================================================================================================
# running a backtest (background thread)
# ======================================================================================================
LOCK = threading.Lock()
STATE = dict(running=False, status="idle", message="", scope="", mode="", total=0, done=0, current="", t0=0.0, eta=None,
             slates=[], run_id=None, error=None)


def _fresh_state(**kw):
    STATE.clear()
    STATE.update(running=False, status="idle", message="", scope="", mode="", total=0, done=0, current="", t0=0.0,
                 eta=None, slates=[], run_id=None, error=None)
    STATE.update(kw)


def state():
    with LOCK:
        s = dict(STATE)
        s["slates"] = [dict(x) for x in STATE["slates"]]
    if s["running"] and s["t0"]:
        s["elapsed"] = time.time() - s["t0"]
    return _clean(s)


def start(app, d):
    scope = d.get("scope", "recent5")
    mode = d.get("mode", "rebuild")
    if STATE["running"] or app.running or app.bt_state.get("running") or getattr(app, "tuning", False):
        return False, "Something is already running (a build, Auto-Tune or another backtest). Stop it first."
    if scope not in ("one", "recent5", "all"):
        return False, "scope must be one / recent5 / all"
    if mode not in ("rebuild", "existing"):
        return False, "mode must be rebuild / existing"
    items = select_scope(app, scope, d.get("slate_id"))
    if not items:
        return False, "No archived slates with results to test (each needs slate_archive\\<id>\\results.csv)."
    seed = d.get("seed")
    seed = int(seed) if str(seed or "").strip() not in ("", "None", "null") else None
    lu = d.get("lineups")
    lu = int(lu) if str(lu or "").strip() not in ("", "None", "null", "0") else None
    match = bool(d.get("match", True))
    label = str(d.get("label") or "").strip()[:60]
    news = "swap" if str(d.get("news") or "build") == "swap" else "build"
    _fresh_state(running=True, status="starting", scope=scope, mode=mode, total=len(items), t0=time.time(),
                 message=f"{len(items)} slate(s) queued")
    app.running = True
    app.stop_event.clear()
    threading.Thread(target=_worker, args=(app, items, scope, mode, seed, lu, match, label, news), daemon=True).start()
    return True, f"Backtesting {len(items)} slate(s) ({'rebuild' if mode == 'rebuild' else 'archived lineups'})..."


def stop(app):
    app.stop_event.set()
    with LOCK:
        STATE["message"] = "stopping after the current slate..."
    return True, "stopping..."


def _worker(app, items, scope, mode, seed, lineups, match, label, news="build"):
    opt = app.opt
    at = _at()
    maker = prize_maker_for(opt)
    snap = snapshot(app.settings)
    results, legacy, stopped = [], None, False
    secs = []
    try:
        for i, a in enumerate(items):
            if app.stop_event.is_set():
                stopped = True
                break
            sid = a["slate_id"]
            row = dict(slate_id=sid, date=a.get("date", ""), label=a.get("label"), status="running", secs=None)
            with LOCK:
                STATE["slates"].append(dict(row))
                STATE["current"] = sid
                STATE["status"] = f"slate {sid} ({i + 1}/{len(items)})"
            t0 = time.time()
            halt = False
            try:
                field = load_field(opt, a["results_path"], at)
                info, res, s_copy = {}, None, None
                if mode == "existing":
                    folder = os.path.dirname(a["path"])
                    res = opt.SlateArchive.restore_results(folder, lambda *x: None)
                    if not res or not res.lineups:
                        raise RuntimeError("could not load the archived lineups")
                    s_copy = copy.deepcopy(app.settings)
                    try:
                        with open(os.path.join(folder, "settings.json")) as f:
                            for k, v in json.load(f).items():
                                if hasattr(s_copy, k):
                                    setattr(s_copy, k, v)
                    except Exception:
                        pass
                    info = dict(availability="archived", asof="archived", contest_matched=None)
                else:
                    s_copy, info = settings_for(app, a, field, seed, lineups, match, app.ui.log, lock_outs=True, keep_min_proj=(scope == "one"), news=news)
                    if s_copy is None:
                        row.update(status="skipped", note=info)
                    else:
                        app.ui.log(f"Backtest: slate {sid} ({i + 1}/{len(items)})")
                        res = opt.Pipeline(s_copy, app.ui, app.stop_event).run()
                        if res is None:
                            halt = True
                            row.update(status="stopped")
                if res is not None and row["status"] == "running":
                    players = res.pool.all_players()
                    scores = lineup_scores(res.lineups, players, field["by_id"], field["by_name"], opt.name_key)
                    card = score_slate(scores, field, maker)
                    if card is None:
                        raise RuntimeError("no lineups to score")
                    row.update(status="ok", card=card, flat=flat(card), availability=info.get("availability"),
                               news=info.get("news", "build"), asof=info.get("asof"), payout_src=field["payout_src"],
                               contest_matched=info.get("contest_matched"), n_lineups=card["n_lineups"],
                               seed=info.get("seed"))
                    if scope == "one":
                        try:
                            legacy = app._build_backtest_report(a, res, len(res.lineups), s_copy)
                        except Exception as e:
                            legacy = dict(error=f"legacy comparison unavailable: {e}")
            except Exception as e:
                app.ui.log(f"Backtest {sid} failed: {e}\n{traceback.format_exc()}")
                row.update(status="failed", note=f"{type(e).__name__}: {e}")
            row["secs"] = round(time.time() - t0, 1)
            if row["status"] != "stopped":
                results.append(row)
            if row["status"] in ("ok", "failed"):
                secs.append(row["secs"])
            with LOCK:       # the live table omits the heavy scorecard; the saved run keeps it
                STATE["slates"][-1] = {k: v for k, v in row.items() if k != "card"}
                STATE["done"] = len(results)
                if secs:
                    STATE["eta"] = float(np.mean(secs) * max(len(items) - len(results), 0))
            if halt:
                stopped = True
                break
        ok = [r for r in results if r.get("status") == "ok"]
        run = dict(id=dt.datetime.now().strftime("%Y%m%d_%H%M%S"), created=dt.datetime.now().isoformat(timespec="seconds"),
                   scope=scope, mode=mode, seed=seed, lineups_override=lineups, match_contest=match, settings=snap,
                   settings_hash=settings_hash(snap), partial=bool(stopped), slates=results)
        names = {"one": f"slate {items[0]['slate_id']}", "recent5": "5 most recent", "all": "all slates"}
        run["title"] = (label + " - " if label else "") + f"{names[scope]}, {'rebuild' if mode == 'rebuild' else 'archived lineups'}" \
            + (f", seed {seed}" if seed is not None else "") + (" (stopped early)" if stopped else "")
        if ok:
            per = {r["slate_id"]: r["flat"] for r in ok}
            labs = {r["slate_id"]: r.get("label") for r in ok}
            run["aggregate"] = aggregate(per, labs)
            run["fairness"] = fairness(run)
            if legacy:
                run["legacy"] = legacy
            save_run(run)
            with LOCK:
                STATE.update(run_id=run["id"], status="done", message=run["title"])
        elif stopped:
            with LOCK:
                STATE.update(status="stopped", message="Stopped before any slate finished - nothing saved.")
        else:
            with LOCK:
                STATE.update(status="error", error="No slate could be scored. " + "; ".join(
                    f"{r['slate_id']}: {r.get('note', r.get('status'))}" for r in results)[:600])
    except Exception as e:
        app.ui.log(f"Backtest crashed: {e}\n{traceback.format_exc()}")
        with LOCK:
            STATE.update(status="error", error=f"{type(e).__name__}: {e}")
    finally:
        app.running = False
        with LOCK:
            STATE["running"] = False
            STATE["eta"] = None


# ======================================================================================================
# HTTP glue (called from web_app.py)
# ======================================================================================================
def handle_get(app, path, q):
    one = lambda k: (q.get(k) or [None])[0]
    try:
        if path == "/api/bt2/state":
            return state()
        if path == "/api/bt2/slates":
            sl = slate_list(app)
            return _clean(dict(slates=[{k: v for k, v in x.items() if k not in ("path", "results_path")} for x in sl],
                               recent5=[x["slate_id"] for x in sl if not x["excluded"]][-5:], metrics=METRICS,
                               runs=list_runs()))
        if path == "/api/bt2/runs":
            return dict(runs=list_runs())
        if path == "/api/bt2/run":
            r = load_run(one("id"))
            return _clean(r)
        if path == "/api/bt2/compare":
            return _clean(compare_runs(one("a"), one("b")))
        if path == "/api/bt2/calibration":
            return run_calibration(app, one("scope") or "all", one("slate_id"))
    except FileNotFoundError:
        return dict(ok=False, message="That saved run was not found.")
    except Exception as e:
        return dict(ok=False, message=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-800:])
    return dict(ok=False, message="unknown path")


def handle_post(app, path, d):
    try:
        if path == "/api/bt2/start":
            if d.get("settings"):
                errs = app.apply_settings(d["settings"])
                if errs:
                    return dict(ok=False, message="settings: " + "; ".join(errs))
            ok, msg = start(app, d)
            return dict(ok=ok, message=msg)
        if path == "/api/bt2/stop":
            ok, msg = stop(app)
            return dict(ok=ok, message=msg)
    except Exception as e:
        return dict(ok=False, message=f"{type(e).__name__}: {e}")
    return dict(ok=False, message="unknown path")
