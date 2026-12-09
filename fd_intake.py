"""fd_intake.py - FanDuel Research projections as a SECOND projection source (stage 1: intake and logging only).

What this does (and only this):
  * looks in projection_data/fd_research_inbox for the newest FanDuel Research CSV that you downloaded by hand
    (the file the site calls DAILY.csv / "DAILY (4).csv"),
  * checks it (right columns, enough players, not a post-game file whose minutes have all gone to 0,
    same slate as the DFF file being built, how old it is),
  * keeps a timestamped copy in projection_data/fd_research,
  * matches its players to the DFF slate file (name first, then team + salary + similar name, so Mo/Mohamed Bamba and
    Nic/Nicolas Claxton still pair up) and writes the side-by-side pairs to projection_data/fd_pairs,
  * prints ONE short summary into the build log.

What it does NOT do: it never changes the slate file, the projections, the pool or the build.  It never deletes or
moves anything (files are only copied).  It never talks to the internet - the FanDuel download stays your own click
(FanDuel's terms prohibit automated access to the site).  Every entry point swallows its own errors, so a bug here can
only cost you a log line.

Pure standard library (csv), so it runs anywhere the app runs.
Command line:  python fd_intake.py [path\\to\\slate_or_DFF_file.csv]     (default: newest DFF_Projections_*.csv in uploads)
"""
import csv
import datetime
import difflib
import glob
import hashlib
import io
import os
import re
import shutil
import statistics
import sys
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.join(HERE, "projection_data")
INBOX = os.path.join(PROJ_DIR, "fd_research_inbox")
STORE = os.path.join(PROJ_DIR, "fd_research")
PAIRS = os.path.join(PROJ_DIR, "fd_pairs")

REQUIRED_FD_COLS = {"player", "team", "gameinfo", "salary", "minutes", "fantasy"}
MIN_ROWS = 30                 # a real slate file has 100+ players; the 0:05 "first look" had far fewer
MIN_MINUTES_SHARE = 0.5       # after games end FanDuel reports minutes as 0 for everyone: a post-game file
TEAM_OVERLAP_MIN = 0.6        # below this the FD file is for another slate (same test as dff_guard)
STALE_HOURS = 4.0             # warn when the file is older than this - injuries/lineups may have changed
FIT_MIN_PROJ = 14.0           # level comparison only uses players DFF projects at 14+ FanDuel points

# FanDuel Research spells teams out; DFF uses its own short codes (PHO, NO, NY, SA, UTA, WAS ...)
TEAM_ABBR = {
    "atlanta hawks": "ATL", "boston celtics": "BOS", "brooklyn nets": "BKN", "charlotte hornets": "CHA",
    "chicago bulls": "CHI", "cleveland cavaliers": "CLE", "dallas mavericks": "DAL", "denver nuggets": "DEN",
    "detroit pistons": "DET", "golden state warriors": "GSW", "houston rockets": "HOU", "indiana pacers": "IND",
    "los angeles clippers": "LAC", "la clippers": "LAC", "los angeles lakers": "LAL", "la lakers": "LAL",
    "memphis grizzlies": "MEM", "miami heat": "MIA", "milwaukee bucks": "MIL", "minnesota timberwolves": "MIN",
    "new orleans pelicans": "NO", "new york knicks": "NY", "oklahoma city thunder": "OKC", "orlando magic": "ORL",
    "philadelphia 76ers": "PHI", "phoenix suns": "PHO", "portland trail blazers": "POR",
    "sacramento kings": "SAC", "san antonio spurs": "SA", "toronto raptors": "TOR", "utah jazz": "UTA",
    "washington wizards": "WAS",
}
TEAM_ALIAS = {"PHX": "PHO", "NOP": "NO", "NYK": "NY", "SAS": "SA", "UTAH": "UTA", "WSH": "WAS", "BRK": "BKN",
              "GS": "GSW", "NOR": "NO", "SAN": "SA"}

_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


# ------------------------------------------------------------------ helpers
def name_key(n):
    s = "".join(c for c in unicodedata.normalize("NFKD", str(n)) if not unicodedata.combining(c)).lower()
    s = re.sub(r"[.'’`]", "", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return " ".join(t for t in s.split() if t not in _SUFFIXES)


def canon_team(t):
    t = str(t or "").strip()
    if not t:
        return ""
    low = t.lower()
    if low in TEAM_ABBR:
        return TEAM_ABBR[low]
    up = t.upper()
    return TEAM_ALIAS.get(up, up)


def _num(x, default=None):
    try:
        v = float(re.sub(r"[^0-9.\-]", "", str(x)))
        return v
    except (ValueError, TypeError):
        return default


def _read_rows(path):
    with open(path, "rb") as fh:
        raw = fh.read()
    for enc in ("utf-8-sig", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    rdr = csv.DictReader(io.StringIO(text, newline=""))
    rows = [{(k or "").strip(): (v if v is not None else "") for k, v in r.items()} for r in rdr]
    return [r for r in rows if any(str(v).strip() for v in r.values())], [(c or "").strip() for c in (rdr.fieldnames or [])]


def _sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _lower_map(cols):
    return {c.strip().lower(): c for c in cols}


def is_fd_research(cols):
    return REQUIRED_FD_COLS <= set(_lower_map(cols))


# ------------------------------------------------------------------ reading the two files
def read_fd(path):
    """FanDuel Research CSV -> list of dicts(name, key, team, salary, minutes, fd_proj, game, stats...)."""
    rows, cols = _read_rows(path)
    if not is_fd_research(cols):
        raise ValueError("not a FanDuel Research file")
    m = _lower_map(cols)
    out = []
    for r in rows:
        name = r.get(m["player"], "").strip()
        if not name:
            continue
        rec = dict(
            name=name, key=name_key(name), team=canon_team(r.get(m["team"], "")),
            salary=_num(r.get(m["salary"], ""), 0.0) or 0.0, minutes=_num(r.get(m["minutes"], ""), 0.0) or 0.0,
            fd_proj=_num(r.get(m["fantasy"], ""), 0.0) or 0.0, game=r.get(m["gameinfo"], "").strip(),
        )
        for k, col in (("pts", "points"), ("reb", "rebounds"), ("ast", "assists"), ("stl", "steals"),
                       ("blk", "blocks"), ("tov", "turnovers")):
            rec[k] = _num(r.get(m.get(col, ""), ""), None) if col in m else None
        out.append(rec)
    return out


def read_dff(path):
    """DFF slate file (raw DFF pull, the app's DFF_Projections_*.csv, or an archived slate.csv)."""
    rows, cols = _read_rows(path)
    m = _lower_map(cols)

    def col(*names):
        for n in names:
            if n in m:
                return m[n]
        return None

    ncol = col("name", "player", "nickname")
    fcol, lcol = col("first_name", "first name"), col("last_name", "last name")
    pcol = col("projection", "proj", "fpts", "ppg_projection", "fantasy_points")
    scol, tcol, gcol = col("salary"), col("team"), col("game_date")
    icol, poscol = col("injury", "injury_status"), col("position")
    out = []
    for r in rows:
        if ncol:
            name = r.get(ncol, "").strip()
        elif fcol and lcol:
            name = (r.get(fcol, "") + " " + r.get(lcol, "")).strip()
        else:
            name = ""
        if not name:
            continue
        out.append(dict(
            name=name, key=name_key(name), team=canon_team(r.get(tcol, "") if tcol else ""),
            salary=_num(r.get(scol, ""), 0.0) or 0.0 if scol else 0.0,
            proj=_num(r.get(pcol, ""), 0.0) or 0.0 if pcol else 0.0,
            injury=(r.get(icol, "") if icol else "").strip(), pos=(r.get(poscol, "") if poscol else "").strip(),
            game_date=(r.get(gcol, "")[:10] if gcol else ""),
        ))
    return out


# ------------------------------------------------------------------ checking the FD file
def validate(fd, dff_teams=None, file_age_hours=None):
    """Judge an FD file.  level: ok | warn | fail (fail = do not use it).  Never blocks anything in stage 1."""
    res = dict(level="ok", rows=len(fd), games=len({r["game"] for r in fd if r["game"]}), minutes_share=None,
               team_overlap=None, notes=[])
    if len(fd) < MIN_ROWS:
        res.update(level="fail")
        res["notes"].append(f"only {len(fd)} players (a normal file has 100+)")
        return res
    share = sum(1 for r in fd if r["minutes"] > 0) / len(fd)
    res["minutes_share"] = share
    if share < MIN_MINUTES_SHARE:
        res.update(level="fail")
        res["notes"].append("minutes are 0 for most players - this looks like a post-game file, not a projection")
        return res
    if dff_teams:
        fd_teams = {r["team"] for r in fd if r["team"]}
        ov = len(fd_teams & dff_teams) / max(1, len(fd_teams | dff_teams))
        res["team_overlap"] = ov
        if ov < TEAM_OVERLAP_MIN:
            res.update(level="fail")
            res["notes"].append("its teams do not match this slate (a different day's file?)")
            return res
    if file_age_hours is not None and file_age_hours > STALE_HOURS:
        res["level"] = "warn"
        res["notes"].append(f"file is {file_age_hours:.0f} h old - download a fresh one close to lock")
    return res


# ------------------------------------------------------------------ matching
def _similar(k1, k2):
    t1, t2 = k1.split(), k2.split()
    if t1 and t2 and t1[-1] == t2[-1]:
        return True
    return difflib.SequenceMatcher(None, k1, k2).ratio() >= 0.8


def match(fd, dff):
    """Pair DFF players with FD players.  Returns (pairs, unmatched_dff, unmatched_fd).
    pairs: list of dict(name_dff, name_fd, team, salary, proj_dff, proj_fd, fd_minutes, how, team_conflict, ...)."""
    by_key = {}
    for r in fd:
        by_key.setdefault(r["key"], []).append(r)
    used = set()
    pairs, left = [], []

    def make(d, f, how):
        conflict = bool(d["team"] and f["team"] and d["team"] != f["team"])
        return dict(name_dff=d["name"], name_fd=f["name"], team=d["team"], team_fd=f["team"],
                    salary=d["salary"], salary_fd=f["salary"], proj_dff=d["proj"], proj_fd=f["fd_proj"],
                    fd_minutes=f["minutes"], fd_pts=f["pts"], fd_reb=f["reb"], fd_ast=f["ast"], fd_stl=f["stl"],
                    fd_blk=f["blk"], fd_tov=f["tov"], dff_injury=d["injury"], how=how, team_conflict=conflict)

    # pass 1: same name (a name collision between two teams is settled by team, then by salary)
    for d in dff:
        cands = [f for f in by_key.get(d["key"], []) if id(f) not in used]
        if len(cands) > 1:
            pick = [f for f in cands if f["team"] == d["team"]] or [f for f in cands if f["salary"] == d["salary"]]
            cands = pick[:1]
        if cands:
            f = cands[0]
            # a same-name player on another team with a clearly different salary is a different person
            if (d["team"] and f["team"] and d["team"] != f["team"] and d["salary"] and f["salary"]
                    and d["salary"] != f["salary"]):
                left.append(d)
                continue
            used.add(id(f))
            pairs.append(make(d, f, "name"))
        else:
            left.append(d)

    # pass 2: same team + same salary + a similar name (nicknames: Mo/Mohamed, Nic/Nicolas, Moe/Moritz)
    still = []
    for d in left:
        cands = [f for f in fd if id(f) not in used and f["team"] == d["team"] and d["salary"] > 0
                 and f["salary"] == d["salary"] and _similar(d["key"], f["key"])]
        if len(cands) > 1:
            cands.sort(key=lambda f: -difflib.SequenceMatcher(None, d["key"], f["key"]).ratio())
        if cands:
            used.add(id(cands[0]))
            pairs.append(make(d, cands[0], "team+salary"))
        else:
            still.append(d)
    unmatched_fd = [f for f in fd if id(f) not in used]
    return pairs, still, unmatched_fd


def level_fit(pairs, min_proj=FIT_MIN_PROJ):
    """How FD's level compares with DFF's: through-origin ratio and correlation on players DFF projects >= min_proj."""
    xs = [(p["proj_dff"], p["proj_fd"]) for p in pairs
          if p["proj_dff"] >= min_proj and p["proj_fd"] > 0 and not p["dff_injury"].upper().startswith(("O", "OUT"))]
    if len(xs) < 8:
        return dict(n=len(xs), ratio=None, corr=None)
    sd = sum(a * a for a, _ in xs)
    ratio = sum(a * b for a, b in xs) / sd if sd else None
    try:
        corr = statistics.correlation([a for a, _ in xs], [b for _, b in xs])
    except Exception:
        corr = None
    return dict(n=len(xs), ratio=ratio, corr=corr)


# ------------------------------------------------------------------ the folders (copy only, never delete or move)
def _newest_fd_file(inbox, max_scan=40):
    if not os.path.isdir(inbox):
        return None
    files = [p for p in glob.glob(os.path.join(inbox, "*.csv")) if os.path.isfile(p)]
    files.sort(key=os.path.getmtime, reverse=True)
    for p in files[:max_scan]:
        try:
            _rows, cols = _read_rows(p)
            if is_fd_research(cols):
                return p
        except Exception:
            continue
    return None


def _stored_copy(src, store, pulled):
    """Keep a timestamped copy in `store` (re-use the existing copy when the same bytes are already there)."""
    os.makedirs(store, exist_ok=True)
    sha = _sha1(src)
    for p in glob.glob(os.path.join(store, "FDResearch_*.csv")):
        try:
            if os.path.getsize(p) == os.path.getsize(src) and _sha1(p) == sha:
                return p, sha
        except OSError:
            continue
    base = os.path.join(store, f"FDResearch_{pulled:%Y%m%d_%H%M}")
    dst, n = base + ".csv", 1
    while os.path.exists(dst):
        n += 1
        dst = f"{base}_{n}.csv"
    shutil.copy2(src, dst)
    return dst, sha


PAIR_COLS = ["name_dff", "name_fd", "team", "team_fd", "salary", "salary_fd", "proj_dff", "proj_fd", "fd_minutes",
             "fd_pts", "fd_reb", "fd_ast", "fd_stl", "fd_blk", "fd_tov", "dff_injury", "how", "team_conflict"]
LEDGER_COLS = ["logged_at", "game_date", "fd_file", "fd_pulled", "dff_file", "fd_rows", "games", "dff_rows",
               "dff_proj_ge10", "matched", "matched_ge10", "by_name", "by_team_salary", "team_conflicts",
               "level", "ratio_fd_over_dff", "corr", "fit_n", "unmatched_dff_ge10"]


def _write_pairs(path, pairs):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PAIR_COLS, extrasaction="ignore")
        w.writeheader()
        for p in sorted(pairs, key=lambda p: -p["proj_dff"]):
            w.writerow({k: ("" if p.get(k) is None else p.get(k)) for k in PAIR_COLS})


def _ledger_has(ledger, fd_file, dff_file):
    if not os.path.exists(ledger):
        return False
    try:
        with open(ledger, newline="", encoding="utf-8") as f:
            return any(r.get("fd_file") == fd_file and r.get("dff_file") == dff_file for r in csv.DictReader(f))
    except Exception:
        return False


def _ledger_add(ledger, rec):
    os.makedirs(os.path.dirname(ledger), exist_ok=True)
    new = not os.path.exists(ledger)
    with open(ledger, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LEDGER_COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(rec)


# ------------------------------------------------------------------ the whole thing
def run(slate_path, log=print, inbox=None, store=None, pairs_dir=None, now=None):
    """Intake + match for one DFF slate file.  Returns a result dict (never raises on bad data)."""
    return _run(slate_path, log, inbox or INBOX, store or STORE, pairs_dir or PAIRS,
                now or datetime.datetime.now())


def _run(slate_path, log, inbox, store, pairs_dir, now):
    res = dict(status="none", level=None, note="")
    src = _newest_fd_file(inbox)
    if not src:
        log("FD Research: no file in projection_data\\fd_research_inbox yet (optional second projection source - "
            "download DAILY.csv from the FanDuel Research page and drop it there).")
        return res
    pulled = datetime.datetime.fromtimestamp(os.path.getmtime(src))
    age_h = max(0.0, (now - pulled).total_seconds() / 3600.0)
    fd = read_fd(src)
    dff = read_dff(slate_path)
    dff_teams = {d["team"] for d in dff if d["team"]}
    v = validate(fd, dff_teams, age_h)
    res.update(level=v["level"], rows=v["rows"], games=v["games"], age_hours=age_h, pulled=pulled)
    when = pulled.strftime("%a %I:%M %p").replace(" 0", " ")
    head = f"FD Research: {os.path.basename(src)} from {when} ({v['rows']} players, {v['games']} games)"
    stored, sha = _stored_copy(src, store, pulled) if v["rows"] >= 1 else (None, None)
    res["stored"] = stored
    if v["level"] == "fail":
        log(f"{head} NOT USED - {'; '.join(v['notes'])}.")
        res["status"] = "rejected"
        res["note"] = f"FD Research file not used - {'; '.join(v['notes'])}"
        return res

    pairs, miss_dff, miss_fd = match(fd, dff)
    ge10 = [d for d in dff if d["proj"] >= 10 and not d["injury"].upper().startswith(("O", "OUT"))]
    ge10_keys = {id(d) for d in ge10}
    unmatched_ge10 = [d for d in miss_dff if id(d) in ge10_keys]
    matched_ge10 = len([p for p in pairs if p["proj_dff"] >= 10])
    fit = level_fit(pairs)
    by_name = sum(1 for p in pairs if p["how"] == "name")
    conflicts = [p for p in pairs if p["team_conflict"]]
    res.update(status="matched", pairs=len(pairs), matched_ge10=matched_ge10, of_ge10=len(ge10), fit=fit,
               unmatched=[d["name"] for d in unmatched_ge10])

    stamp = f"{pulled:%Y%m%d_%H%M}"
    dff_stem = os.path.splitext(os.path.basename(slate_path))[0]
    # an archived slate is always called slate.csv - put its run folder name in the pairs file name instead
    if dff_stem.lower() == "slate":
        dff_stem = os.path.basename(os.path.dirname(os.path.abspath(slate_path))) or dff_stem
    gdates = [d["game_date"] for d in dff if d["game_date"]]
    gdate = max(set(gdates), key=gdates.count) if gdates else pulled.strftime("%Y-%m-%d")
    ledger = os.path.join(pairs_dir, "ledger.csv")
    dff_id = os.path.basename(slate_path)
    if dff_id.lower() == "slate.csv":                     # archived runs are all called slate.csv: add the run folder
        dff_id = f"{dff_stem}/slate.csv"
    first_time = not _ledger_has(ledger, os.path.basename(stored or src), dff_id)
    if first_time:
        os.makedirs(pairs_dir, exist_ok=True)
        pairs_file = os.path.join(pairs_dir, f"pairs_{stamp}__{dff_stem}.csv")
        _write_pairs(pairs_file, pairs)
        res["pairs_file"] = pairs_file
        _ledger_add(ledger, dict(
            logged_at=now.strftime("%Y-%m-%d %H:%M:%S"), game_date=gdate, fd_file=os.path.basename(stored or src),
            fd_pulled=pulled.strftime("%Y-%m-%d %H:%M"), dff_file=dff_id, fd_rows=v["rows"], games=v["games"],
            dff_rows=len(dff), dff_proj_ge10=len(ge10), matched=len(pairs), matched_ge10=matched_ge10,
            by_name=by_name, by_team_salary=len(pairs) - by_name, team_conflicts=len(conflicts), level=v["level"],
            ratio_fd_over_dff=("" if fit["ratio"] is None else round(fit["ratio"], 3)),
            corr=("" if fit["corr"] is None else round(fit["corr"], 3)), fit_n=fit["n"],
            unmatched_dff_ge10="; ".join(d["name"] for d in unmatched_ge10)))

    line = f"{head}: matched {matched_ge10}/{len(ge10)} DFF players projected 10+"
    if len(pairs) - by_name:
        line += f" ({len(pairs) - by_name} by team+salary)"
    if fit["ratio"] is not None:
        line += f"; FD runs {fit['ratio']:.2f}x DFF (corr {fit['corr']:.2f}, n={fit['n']})" if fit["corr"] is not None \
            else f"; FD runs {fit['ratio']:.2f}x DFF (n={fit['n']})"
    log(line + ". Logged only - it does not change this build.")
    note = f"FD Research: matched {matched_ge10}/{len(ge10)} players projected 10+"
    if fit["ratio"] is not None:
        note += f", FD runs {fit['ratio']:.2f}x DFF"
    note += f", file from {when}"
    if v["level"] == "warn":
        note += f" ({age_h:.0f} h old - download a fresh one close to lock)"
    note += ". Logged only."
    res["note"] = note
    if unmatched_ge10:
        log("FD Research: no FD row for " + ", ".join(
            f"{d['name']} ({d['proj']:.1f})" for d in sorted(unmatched_ge10, key=lambda d: -d["proj"])[:6]) + ".")
    if conflicts:
        log("FD Research: team differs between sources for " + ", ".join(
            f"{p['name_dff']} (DFF {p['team']}, FD {p['team_fd']})" for p in conflicts[:4]) + ".")
    if v["level"] == "warn":
        log("FD Research: " + "; ".join(v["notes"]) + ".")
    return res


def on_build(slate_path, log=print):
    """Entry point for the web app: never raises, never alters the build."""
    try:
        return run(slate_path, log)
    except Exception as e:                                   # noqa: BLE001 - a log line is all this may ever cost
        try:
            log(f"FD Research check skipped ({e})")
        except Exception:
            pass
        return None


def _newest_dff(uploads=None):
    uploads = uploads or os.path.join(HERE, "uploads")
    files = sorted(glob.glob(os.path.join(uploads, "DFF_Projections_*.csv")), key=os.path.getmtime, reverse=True)
    return files[0] if files else None


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else _newest_dff()
    if not target or not os.path.exists(target):
        print("No DFF slate file found. Usage: python fd_intake.py path\\to\\DFF_Projections_....csv")
        sys.exit(1)
    print("Slate file:", target)
    r = run(target)
    if r.get("status") == "matched":
        print(f"Pairs: {r['pairs']}   file: {r.get('pairs_file', '(already logged earlier)')}")
