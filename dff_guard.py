"""dff_guard.py - never let a short / logged-out DFF projection file reach the optimizer.

Why this exists: on 2026-11-19 the saved DFF login stopped working, DFF silently served its FREE tier (exactly 25
players) and the app loaded it without complaint.  A "Download CSV" button is shown to logged-out users too, so the
button is not proof of a login.  The only reliable proof is the file itself: how many players it has, and how much of
the FanDuel player list it covers.

Everything here is pure Python / pandas (no browser), and every caller wraps it so that a bug in this module can never
block you - it can only add a refusal for a file that is clearly short.

Rules (calibrated on 206 archived runs: every good DFF file covered >= 74% of its FanDuel player list; the free-tier
files covered 18%):
  FAIL  25 rows or fewer                      (the free tier is exactly 25 players)
  FAIL  covers < 55% of the FD player list    (when the list is for the same teams, i.e. not a stale one)
  WARN  fewer than 60 rows, or < 68% coverage
"""
import datetime
import glob
import os
import re
import unicodedata

FREE_TIER_ROWS = 25          # DFF's free tier cap
MIN_ROWS_WARN = 60
COVER_FAIL = 0.55
COVER_WARN = 0.68
TEAM_OVERLAP_MIN = 0.6       # below this the FD list is for another slate (stale) - the coverage test is skipped


def _norm(s):
    s = "".join(c for c in unicodedata.normalize("NFKD", str(s)) if not unicodedata.combining(c))
    return " ".join(s.lower().replace(".", "").replace("'", "").replace("-", " ").split())


def _read_csv(path):
    import pandas as pd
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path)


def _dff_names_teams(df):
    cols = {str(c).strip().lower(): c for c in df.columns}
    ncol = cols.get("name") or cols.get("player")
    if ncol is None and "first_name" in cols and "last_name" in cols:
        names = (df[cols["first_name"]].astype(str) + " " + df[cols["last_name"]].astype(str)).tolist()
    elif ncol is not None:
        names = df[ncol].astype(str).tolist()
    else:
        names = []
    tcol = cols.get("team")
    teams = {str(t).strip().upper() for t in df[tcol].dropna()} if tcol else set()
    return {_norm(n) for n in names if str(n).strip()}, teams


def _template_names_teams(path):
    df = _read_csv(path)
    cols = {str(c).strip().lower(): c for c in df.columns}
    if "nickname" in cols:
        names = df[cols["nickname"]].astype(str).tolist()
    elif "first name" in cols and "last name" in cols:
        names = (df[cols["first name"]].astype(str) + " " + df[cols["last name"]].astype(str)).tolist()
    elif "name" in cols:
        names = df[cols["name"]].astype(str).tolist()
    else:
        return set(), set()
    tcol = cols.get("team")
    teams = {str(t).strip().upper() for t in df[tcol].dropna()} if tcol else set()
    return {_norm(n) for n in names if str(n).strip()}, teams


def assess(dff_path, template_path=None):
    """Judge a DFF projections file.  Returns dict(level='ok'|'warn'|'fail', rows, coverage, message)."""
    out = dict(level="ok", rows=0, coverage=None, message="")
    try:
        df = _read_csv(dff_path).dropna(how="all")
    except Exception as e:
        return dict(level="fail", rows=0, coverage=None, message=f"could not read the DFF file: {e}")
    names, teams = _dff_names_teams(df)
    n = int(len(df))
    out["rows"] = n
    if n == 0:
        out.update(level="fail", message=(
            "DFF's file has no players in it (DFF takes projections down when a slate's games are over, so there "
            "may simply be no slate up right now)."))
        return out
    if n <= FREE_TIER_ROWS:
        out.update(level="fail", message=(
            f"DFF returned only {n} players. That is DFF's free-tier cut-off, so the saved DFF login is no longer "
            f"working (DFF still shows the download button when logged out)."))
        return out
    cov_txt = ""
    if template_path and os.path.exists(template_path):
        try:
            tnames, tteams = _template_names_teams(template_path)
            if tnames:
                same_slate = (not teams or not tteams or
                              len(teams & tteams) / max(1, len(teams | tteams)) >= TEAM_OVERLAP_MIN)
                if same_slate:
                    cov = len(tnames & names) / len(tnames)
                    out["coverage"] = cov
                    cov_txt = f", covers {cov:.0%} of the FanDuel player list ({len(tnames & names)}/{len(tnames)})"
                    if cov < COVER_FAIL:
                        out.update(level="fail", message=(
                            f"DFF file has {n} players{cov_txt}; a normal file covers 74%+. The file is missing "
                            f"players - most likely the DFF login expired and DFF served a partial list."))
                        return out
                    if cov < COVER_WARN:
                        out.update(level="warn", message=f"DFF file has {n} players{cov_txt} - lower than normal (74%+).")
                        return out
        except Exception:
            pass
    if n < MIN_ROWS_WARN:
        out.update(level="warn", message=f"DFF file has only {n} players{cov_txt} - smaller than normal.")
        return out
    out["message"] = f"{n} players{cov_txt}"
    return out


def _file_game_date(path):
    try:
        df = _read_csv(path)
        cols = {str(c).strip().lower(): c for c in df.columns}
        gd = cols.get("game_date")
        if gd is not None:
            vals = [str(v)[:10] for v in df[gd].dropna().tolist()]
            if vals:
                return max(set(vals), key=vals.count)
    except Exception:
        pass
    return None


def best_earlier_pull(uploads_dir, today_iso, template_path=None, exclude=()):
    """Newest DFF_Projections_*.csv from `today_iso` (YYYY-MM-DD, the game date) that passes assess().
    Returns (path, assess_dict) or (None, None)."""
    files = sorted(glob.glob(os.path.join(uploads_dir, "DFF_Projections_*.csv")),
                   key=os.path.getmtime, reverse=True)
    excl = {os.path.abspath(p) for p in exclude}
    for f in files:
        if os.path.abspath(f) in excl:
            continue
        if _file_game_date(f) != today_iso:
            continue
        a = assess(f, template_path)
        if a["level"] in ("ok", "warn") and a["rows"] > FREE_TIER_ROWS:
            return f, a
    return None, None


def pull_time_label(path):
    m = re.search(r"DFF_Projections_(\d{8})_(\d{2})(\d{2})", os.path.basename(path))
    if not m:
        return os.path.basename(path)
    hh, mm = int(m.group(2)), int(m.group(3))
    ap = "AM" if hh < 12 else "PM"
    return f"{(hh % 12) or 12}:{mm:02d} {ap}"


def check_before_build(slate_path, template_path, log=print):
    """Called by the optimizer right before it builds lineups.  Raises ValueError when the DFF file is clearly short."""
    if not slate_path or not os.path.exists(slate_path):
        return None
    base = os.path.basename(slate_path)
    a = assess(slate_path, template_path)
    if a["level"] == "fail":
        raise ValueError(
            f"DFF PROJECTIONS ARE INCOMPLETE - not building. {a['message']} (file: {base}). "
            f"Run dff_login.bat, log in, then press Refresh DFF again.")
    if a["level"] == "warn":
        log(f"WARNING (DFF file): {a['message']} ({base})")
    return a


def _rule_choice(run_names):
    """The web app's rule: the run built 5:45-7:00 PM closest to 7:00 PM, otherwise the latest run."""
    best, md = run_names[-1], float("inf")
    for r in run_names:
        try:
            t = datetime.datetime.strptime(r, "%Y%m%d_%H%M%S")
        except ValueError:
            continue
        a = t.replace(hour=17, minute=45, second=0, microsecond=0)
        b = t.replace(hour=19, minute=0, second=0, microsecond=0)
        if a <= t <= b and (b - t).total_seconds() < md:
            md, best = (b - t).total_seconds(), r
    return best


def pick_run(slate_dir):
    """Which archived build of a slate the models should learn from.

    Same rule as the web app, except a build whose DFF file is incomplete (see assess) is never chosen.
    Returns (run_folder_name or None, [(skipped_run, reason), ...]); None means every build is incomplete."""
    names = sorted(d for d in os.listdir(slate_dir) if os.path.isfile(os.path.join(slate_dir, d, "slate.csv")))
    skipped = []
    while names:
        r = _rule_choice(names)
        a = assess(os.path.join(slate_dir, r, "slate.csv"), os.path.join(slate_dir, r, "template.csv"))
        if a["level"] != "fail":
            return r, skipped
        skipped.append((r, a["message"]))
        names.remove(r)
    return None, skipped
