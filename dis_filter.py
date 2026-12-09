"""dis_filter.py (12/7 ~9 PM ET, owner "No build it now": GB24+DIS / GB24+DIS- in the app). Used by new_1.py's build when the
setting disagree_drop_low > 0 (GB24+DIS = 0.333). Same rule as experiments/rules_backtest.py extra "disagree":
  per player   d = in-house projection - the build's projection (DFF after the app's news handling); |d| for DIS, d for DIS-
               (disagree_signed). Players without an in-house number count 0.
  per lineup   the sum of d over its 9 players
  filter       the candidates below the disagree_drop_low quantile of that sum are dropped before the 150 are picked
               (in the app inside every candidate round, so a short pick makes the next round generate more candidates).
In-house projections (which file):
  1. an archived slate (slate_path under slate_archive/<sid>/) with field_data/standalone/<sid>.csv -> that file (= backtest)
  2. tonight's slate (game_date = today) -> experiments/live_standalone.py runs now (~10-30 s; last NBA report before now)
     -> field_data/standalone/live/<date>_<HHMM>.csv
  3. otherwise none -> the filter is skipped and the build goes on as plain GB24 (logged).
Never raises into the build: every failure returns None with a log line.
Players page (web_app.pool_json / make_inhouse): latest() / numbers() pick the file for the current slate (archived backtest
file, else the newest live file for the same slate date - each live CSV has a .json sidecar); make_live() = the page's button.
"""
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SA_DIR = os.path.join(HERE, "field_data", "standalone")
LIVE_DIR = os.path.join(SA_DIR, "live")
LIVE_SCRIPT = os.path.join(HERE, "experiments", "live_standalone.py")


def key(n):
    """same name key as experiments/contest_sim_setups.key and rules_backtest._dis_key (the standalone files' 'key' column)."""
    n = "".join(c for c in unicodedata.normalize("NFKD", str(n)) if not unicodedata.combining(c))
    return re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", re.sub(r"[^a-z ]", "", n.lower().replace("-", " "))).replace(" ", "")


def _sid(path):
    m = re.search(r"slate_archive[\\/](\d{5,})[\\/]", str(path or ""))
    return m.group(1) if m else None


def _slate_date(path):
    try:
        import pandas as pd
        d = pd.read_csv(path, usecols=lambda c: c == "game_date", nrows=5)
        return str(pd.Timestamp(str(d.game_date.dropna().iloc[0])).date())
    except Exception:
        return None


def _run_live(slate_path, log):
    os.makedirs(LIVE_DIR, exist_ok=True)
    out = os.path.join(LIVE_DIR, f"{datetime.now():%Y-%m-%d_%H%M}.csv")
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, LIVE_SCRIPT, "--slate", slate_path, "--out", out], cwd=HERE, capture_output=True,
                           text=True, timeout=300, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception as e:
        log(f"Disagreement filter: in-house projections failed to run ({type(e).__name__}: {e}).")
        return None, None
    info = None
    for line in reversed((r.stdout or "").strip().splitlines()):
        try:
            info = json.loads(line)
            break
        except Exception:
            continue
    if r.returncode != 0 or not info or not info.get("ok") or not os.path.exists(out):
        why = (info or {}).get("error") or (r.stderr or "").strip().splitlines()[-1:] or ["no output"]
        log(f"Disagreement filter: in-house projections failed ({why if isinstance(why, str) else why[0]}).")
        return None, None
    info["secs"] = round(time.time() - t0, 1)
    m = re.search(r"_(\d\d)_(\d\d)(AM|PM)\.pdf$", str(info.get("report") or ""))
    meta = dict(info, slate_path=os.path.abspath(slate_path), slate_date=_slate_date(slate_path),
                made=f"{datetime.now():%I:%M %p}".lstrip("0"), made_at=f"{datetime.now():%Y-%m-%d %H:%M:%S}",
                report_time=f"{int(m.group(1))}:{m.group(2)} {m.group(3)}" if m else None)
    try:   # sidecar for the Players page (which slate date these numbers are for)
        json.dump(meta, open(out[:-4] + ".json", "w", encoding="utf-8"), indent=1)
    except Exception:
        pass
    return out, meta


def make_live(slate_path, log=print):
    """Players page button: tonight's in-house projections now (only for a slate dated today)."""
    day = _slate_date(slate_path) if slate_path and os.path.exists(slate_path) else None
    if day != f"{datetime.now():%Y-%m-%d}":
        log(f"In-house projections are made only for tonight's slate (this slate is dated {day or '?'}).")
        return None, None
    return _run_live(slate_path, log)


def latest(slate_path):
    """(csv, meta) of the in-house numbers the Players page shows for this slate: an archived slate's backtest file, else the
    newest live file made for the same slate date; (None, {}) if there are none."""
    sid = _sid(slate_path)
    f = os.path.join(SA_DIR, f"{sid}.csv") if sid else None
    if f and os.path.exists(f):
        return f, dict(source=f"backtest file (slate {sid})", made=datetime.fromtimestamp(os.path.getmtime(f)).strftime("%m/%d %I:%M %p"))
    day = _slate_date(slate_path) if slate_path and os.path.exists(slate_path) else None
    if not day or not os.path.isdir(LIVE_DIR):
        return None, {}
    best = None
    for fn in os.listdir(LIVE_DIR):
        if not fn.endswith(".json"):
            continue
        try:
            m = json.load(open(os.path.join(LIVE_DIR, fn), encoding="utf-8"))
        except Exception:
            continue
        csv = os.path.join(LIVE_DIR, fn[:-5] + ".csv")
        if m.get("slate_date") == day and os.path.exists(csv) and (best is None or m.get("made_at", "") > best[1].get("made_at", "")):
            best = (csv, m)
    if best is None:
        return None, {}
    return best[0], dict(best[1], source="live")


def numbers(slate_path):
    """({name key: (in-house projection, out)}, meta) for the Players page; model players only."""
    f, meta = latest(slate_path)
    if not f:
        return {}, dict(meta)
    import pandas as pd
    d = pd.read_csv(f)
    d = d[d.sa_model.astype(bool) & d.sa.notna()]
    outs = d.out.astype(bool) if "out" in d else pd.Series(False, index=d.index)
    nums = {k: (float(v), bool(o)) for k, v, o in zip(d.key.astype(str), d.sa.astype(float), outs)}
    keep = ("source", "made", "report_time", "logs_through")
    return nums, dict({k: meta.get(k) for k in keep if meta.get(k)}, file=os.path.basename(f), model=len(nums))


def player_scores(pool, s, log=print):
    """Per-player disagreement for this build's pool (np.array in pool.all_players() order), or None (filter skipped)."""
    q = float(getattr(s, "disagree_drop_low", 0.0) or 0.0)
    if q <= 0:
        return None
    signed = bool(getattr(s, "disagree_signed", False))
    lab = "GB24+DIS-" if signed else "GB24+DIS"
    path = getattr(s, "slate_path", "") or ""
    sid = _sid(path)
    src, info = None, {}
    if sid and os.path.exists(os.path.join(SA_DIR, f"{sid}.csv")):
        src, info = os.path.join(SA_DIR, f"{sid}.csv"), {"source": f"backtest file for slate {sid}"}
    else:
        day = _slate_date(path) if path and os.path.exists(path) else None
        if day and day == f"{datetime.now():%Y-%m-%d}":
            log(f"Disagreement filter ({lab}): making tonight's in-house projections (latest NBA injury report)...")
            src, info = _run_live(path, log)
            if src:
                info["source"] = "live"
        else:
            log(f"Disagreement filter ({lab}) skipped: no in-house projections for a slate dated {day or '?'} "
                "(only tonight's slate or an archived slate with a backtest file). Building as plain GB24.")
            return None
    if not src:
        log(f"Disagreement filter ({lab}) skipped: building as plain GB24.")
        return None
    try:
        import pandas as pd
        d = pd.read_csv(src)
        d = d[d.sa_model.astype(bool) & d.sa.notna()]
        sa = dict(zip(d.key.astype(str), d.sa.astype(float)))
        pl = pool.all_players()
        has = np.array([key(p.name) in sa for p in pl])
        v = np.array([sa[key(p.name)] - float(p.projection or 0.0) if h else 0.0 for p, h in zip(pl, has)])
    except Exception as e:
        log(f"Disagreement filter ({lab}) skipped: could not read the in-house projections ({type(e).__name__}: {e}).")
        return None
    if not has.any():
        log(f"Disagreement filter ({lab}) skipped: no player in the pool matched the in-house projections.")
        return None
    log(f"Disagreement filter ({lab}): in-house model for {int(has.sum())} of {len(pl)} players ({info.get('source')}"
        + (f", report {info.get('report')}, game logs through {info.get('logs_through')}, {info.get('secs')}s" if info.get("source") == "live" else "")
        + f"); mean |model - build projection| {float(np.abs(v[has]).mean()):.2f} pts; dropping the {100 * q:.0f}% of candidates with the "
        + ("lowest model - DFF sum (DFF likes them most)." if signed else "least disagreement."))
    return v if signed else np.abs(v)


def keep_rows(member, dz, q):
    """True for the candidates kept: lineup sum of dz at or above the q quantile over these candidates (rules_backtest rule)."""
    member = np.asarray(member)
    if len(member) == 0:
        return np.zeros(0, bool)
    tot = member.astype(float) @ np.asarray(dz, float)
    t = float(np.quantile(tot, float(q)))
    return tot >= t - 1e-9
