"""
nba_news.py - live injury news + Vegas lines for the NBA DFS optimizer
======================================================================

Free sources only (no API keys, stdlib urllib):
  * ESPN injuries   site.api.espn.com/.../basketball/nba/injuries
  * ESPN scoreboard site.api.espn.com/.../basketball/nba/scoreboard  (spread / total)
  * NBA official injury report PDF (12/4; needs pypdf; switch NBA_REPORT) - merged into the ESPN rows, newer wins

What it does for the optimizer
  1. fetch + cache news (news_cache.json; falls back to the cache if offline)
  2. map every status to a PLAY PROBABILITY (Out 0, Doubtful .08, Questionable .5 ...)
     - you can override any player by name (Settings.news_overrides)
  3. remove late-news OUT players from the pool (feeds usage-shift machinery)
  4. fill / refresh spread + total from live odds
  5. boost ownership of teammates who inherit a late scratch's role
  6. inside the simulation, players who might not play score 0 in the right
     share of sims and their teammates absorb the usage in exactly those sims,
     so lineup selection sees GTD risk instead of ignoring it

Everything fails soft: no internet -> cache -> nothing, never an exception.
"""

import json
import os
import re
import time
import unicodedata
import urllib.request
from dataclasses import dataclass, field

import numpy as np

ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
INJURY_URL = ESPN_BASE + "/injuries"
SCOREBOARD_URL = ESPN_BASE + "/scoreboard"

SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}

# status text -> probability the player plays
STATUS_PLAY_PROB = {
    "OUT": 0.0, "O": 0.0, "INJ": 0.0, "SUSPENDED": 0.0, "SUSP": 0.0,
    "OUT FOR SEASON": 0.0, "INJURED RESERVE": 0.0, "IR": 0.0,
    "DOUBTFUL": 0.08, "D": 0.08,
    "QUESTIONABLE": 0.50, "Q": 0.50, "GTD": 0.55, "GAME-TIME DECISION": 0.55,
    "DAY-TO-DAY": 0.60, "DAY TO DAY": 0.60, "DTD": 0.60,
    "PROBABLE": 0.90, "P": 0.90,
    "AVAILABLE": 1.0, "ACTIVE": 1.0, "": 1.0,
}

# comment keywords that move the probability within a status
_UP = ("expected to play", "will play", "cleared", "upgraded", "return", "probable", "full participant")
_DOWN = ("not expected", "unlikely", "ruled out", "will not play", "will miss", "downgraded", "sidelined", "surgery")

TEAM_CANON = {
    "GS": "GSW", "GSW": "GSW", "NY": "NYK", "NYK": "NYK", "NO": "NOP", "NOP": "NOP",
    "SA": "SAS", "SAS": "SAS", "PHO": "PHX", "PHX": "PHX", "BK": "BKN", "BKN": "BKN",
    "UTAH": "UTA", "UTA": "UTA", "WSH": "WAS", "WAS": "WAS", "CHO": "CHA", "CHA": "CHA",
}


def canon_team(t):
    t = str(t or "").strip().upper()
    return TEAM_CANON.get(t, t)


def name_key(name):
    """'Nikola Jokić Jr.' -> 'nikola jokic' (matches slate names to news names)."""
    s = unicodedata.normalize("NFKD", str(name))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = re.sub(r"[.'’`]", "", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return " ".join(t for t in s.split() if t not in SUFFIXES)


def status_to_prob(status, comment=""):
    st = str(status or "").strip().upper()
    p = STATUS_PLAY_PROB.get(st)
    if p is None:                                  # unknown wording
        if "OUT" in st:
            p = 0.0
        elif "DOUBT" in st:
            p = 0.08
        elif "QUEST" in st:
            p = 0.5
        elif "PROB" in st:
            p = 0.9
        elif "DAY" in st:
            p = 0.6
        else:
            p = 1.0
    if 0.0 < p < 1.0:                              # nudge inside the status using the note
        c = str(comment or "").lower()
        if any(k in c for k in _UP):
            p = min(0.95, p + 0.20)
        elif any(k in c for k in _DOWN):
            p = max(0.03, p - 0.25)
    return float(p)


# ==================================================
# FETCH
# ==================================================

def _get_json(url, timeout=8):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (dfs-optimizer)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def parse_injuries(data):
    """ESPN injuries JSON -> {name_key: dict(name, team, status, comment, date)}."""
    out = {}
    for team in (data or {}).get("injuries", []) or []:
        tname = team.get("displayName", "")
        for it in team.get("injuries", []) or []:
            ath = it.get("athlete") or {}
            name = ath.get("displayName") or ath.get("fullName") or ""
            if not name:
                continue
            status = it.get("status") or (it.get("type") or {}).get("description") or ""
            comment = it.get("shortComment") or it.get("longComment") or ""
            out[name_key(name)] = dict(
                name=name, team=tname, status=str(status), comment=str(comment),
                date=str(it.get("date", "")),
                prob=status_to_prob(status, comment),
            )
    return out


def parse_odds(data):
    """ESPN scoreboard JSON -> list of dict(home, away, spread_home, total)."""
    games = []
    for ev in (data or {}).get("events", []) or []:
        try:
            comp = ev["competitions"][0]
            teams = {c.get("homeAway"): canon_team((c.get("team") or {}).get("abbreviation"))
                     for c in comp.get("competitors", [])}
            odds = (comp.get("odds") or [None])[0]
            if not odds or "home" not in teams or "away" not in teams:
                continue
            total = odds.get("overUnder")
            spread_home = None
            det = str(odds.get("details", "")).strip().upper()
            m = re.match(r"^([A-Z]{2,4})\s+([+-]?\d+(?:\.\d+)?)$", det)
            if m:
                fav, val = canon_team(m.group(1)), float(m.group(2))
                spread_home = val if fav == teams["home"] else -val if fav == teams["away"] else None
            elif det in ("EVEN", "PK", "PICK", "PICKEM"):
                spread_home = 0.0
            if spread_home is None and odds.get("spread") is not None:
                spread_home = float(odds["spread"])
            games.append(dict(id=str(ev.get("id") or ""), home=teams["home"], away=teams["away"],
                              spread_home=spread_home,
                              total=None if total is None else float(total),
                              start=str(ev.get("date") or comp.get("date") or "")))
        except Exception:
            continue
    return games


_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_OUT_PHRASES = ("ruled out", "will not play", "will miss", "is out", "has been ruled")


def _et_datetime(ts):
    from datetime import datetime, timezone, timedelta
    try:
        from zoneinfo import ZoneInfo
        return datetime.fromtimestamp(ts, ZoneInfo("America/New_York"))
    except Exception:
        return datetime.fromtimestamp(ts, timezone(timedelta(hours=-5)))


def target_day(games, now=None):
    """US-Eastern date of the next (or in-progress) game on the slate."""
    from datetime import datetime, timezone
    now = now or time.time()
    best = None
    for g in games or []:
        try:
            t = datetime.fromisoformat(str(g.get("start", "")).replace("Z", "+00:00"))
            if t.tzinfo is None:
                t = t.replace(tzinfo=timezone.utc)
            t = t.timestamp()
        except Exception:
            continue
        if t > now - 4 * 3600 and (best is None or t < best):
            best = t
    return _et_datetime(best if best else now)


def apply_note_context(injuries, games, now=None):
    """The feed's notes are often about a PAST game ("ruled out for Monday's game")
    while the status is a generic Day-To-Day. Re-derive each probability using the
    slate's game day: notes about another day get no say, notes that rule the
    player out for the slate's day make him OUT."""
    tgt = target_day(games, now)
    tgt_wd = _WEEKDAYS[tgt.weekday()]
    for info in injuries.values():
        c = str(info.get("comment") or "").lower()
        st = info.get("status", "")
        base = status_to_prob(st, "")
        sents = [x.strip() for x in re.split(r"[.;]", c) if x.strip()]
        relevant, stale, out_today = [], False, False
        for sent in sents:
            days = {d for d in _WEEKDAYS if d in sent}
            if ("rest of" in sent and "game" in sent) or (days and tgt_wd not in days):
                stale = True                      # about an earlier game
                continue
            relevant.append(sent)
            if tgt_wd in days and any(k in sent for k in _OUT_PHRASES):
                out_today = True
        if out_today:
            prob = 0.0
        else:
            prob = status_to_prob(st, " ".join(relevant)) if relevant else base
        info["prob"] = float(prob)
        info["stale_note"] = bool(stale)
    return injuries


@dataclass
class NewsSnapshot:
    injuries: dict = field(default_factory=dict)
    games: list = field(default_factory=list)
    fetched_at: float = 0.0
    source: str = "none"          # live | cache | none


def fetch_live_scores(games, log=print, progress=None):
    """Fetches live player box scores from ESPN for games that have started.
    progress (optional dict) is filled with {name_key: share of regulation played, 1.0 = finished}."""
    import urllib.request, json, time
    
    live_scores = {}
    now = time.time()
    
    for g in games or []:
        start_time = g.get("start")
        if not start_time: continue
        
        # Check if game has started
        try:
            import datetime
            t = datetime.datetime.fromisoformat(str(start_time).replace("Z", "+00:00"))
            if t.tzinfo is None: t = t.replace(tzinfo=datetime.timezone.utc)
            if t.timestamp() > now: continue # Game hasn't started
        except Exception:
            continue

        # Find the ESPN game ID from the scoreboard data
        event_id = g.get("id")
        if not event_id: continue
        
        url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={event_id}"
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=10) as r:
                data = json.loads(r.read().decode())
                
            # share of the game played (regulation = 4 x 12 min); finished or unreadable -> 1.0
            frac_played = 1.0
            try:
                stt = data["header"]["competitions"][0]["status"]
                if not stt.get("type", {}).get("completed", False):
                    per = int(stt.get("period", 0))
                    clk = float(stt.get("clock", 0.0))          # seconds left in the period
                    if per >= 1:
                        frac_played = min(1.0, ((per - 1) * 720.0 + (720.0 - clk)) / 2880.0) if per <= 4 else 1.0
            except Exception:
                frac_played = 1.0
            # Parse the boxscore
            for team in data.get("boxscore", {}).get("players", []):
                for stat_group in team.get("statistics", []):
                    keys = stat_group.get("names", [])
                    if "PTS" not in keys or "REB" not in keys: continue
                    
                    idx_pts = keys.index("PTS")
                    idx_reb = keys.index("REB")
                    idx_ast = keys.index("AST")
                    idx_stl = keys.index("STL")
                    idx_blk = keys.index("BLK")
                    idx_tov = keys.index("TO")
                    
                    for athlete in stat_group.get("athletes", []):
                        name = athlete.get("athlete", {}).get("displayName", "")
                        stats = athlete.get("stats", [])
                        if not name or not stats: continue
                        
                        try:
                            pts = float(stats[idx_pts])
                            reb = float(stats[idx_reb])
                            ast = float(stats[idx_ast])
                            stl = float(stats[idx_stl])
                            blk = float(stats[idx_blk])
                            tov = float(stats[idx_tov])
                            
                            # Standard FanDuel scoring
                            fpts = pts + (reb * 1.2) + (ast * 1.5) + (stl * 3) + (blk * 3) - tov
                            if fpts > 0:
                                live_scores[name_key(name)] = fpts
                                if progress is not None:
                                    progress[name_key(name)] = frac_played
                        except Exception:
                            continue
        except Exception as e:
            log(f"Failed to fetch live scores for game {event_id}: {e}")
            
    return live_scores

# ==================================================
# NBA OFFICIAL INJURY REPORT (12/4, owner OK "Yes to the web app changes")
# The league's PDF (what teams file), posted every 15 min; file labels are ET.  Merged into the ESPN rows in
# NewsFeed.get(): for today's games the NEWER of the two wins (report label time vs the ESPN item's date); players only
# the report lists are added.  Needs pypdf.  Any failure -> ESPN only, never an exception.
# ==================================================
NBA_REPORT = True                     # False = ESPN only (the pre-12/4 behaviour)
NBA_REPORT_URL = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{d}_{t}.pdf"
_NBA_STATUSES = ("Out", "Doubtful", "Questionable", "Probable", "Available")


def _nba_report_labels(t):
    h12 = t.hour % 12 or 12
    ap = "AM" if t.hour < 12 else "PM"
    labs = [f"{h12:02d}_{t.minute:02d}{ap}"]
    if t.minute == 0:
        labs.append(f"{h12:02d}{ap}")                    # older seasons used hourly names
    return labs


def _parse_nba_report(data):
    """PDF bytes -> list of dict(game_date 'MM/DD/YYYY', game_time, matchup, team, name 'First Last', status, reason).
    Columns come from the header row's x positions (pypdf text positions); later pages repeat no header."""
    import io
    import pypdf
    rd = pypdf.PdfReader(io.BytesIO(data))
    rows, cols = [], None
    cur = dict(game_date=None, game_time=None, matchup=None, team="")
    for pg in rd.pages:
        toks = []
        pg.extract_text(visitor_text=lambda text, cm, tm, font, size:
                        toks.append((tm[4], tm[5], text.strip())) if text.strip() else None)
        hy = [y for x, y, s in toks if s == "Matchup"]
        if hy:
            hy = hy[0]
            hx = {s: x for x, y, s in toks if abs(y - hy) < 1}
            gx = sorted(x for x, y, s in toks if abs(y - hy) < 1 and s == "Game")
            if all(k in hx for k in ("Matchup", "Team", "Player", "Current", "Reason")) and len(gx) >= 2:
                cols = (gx[1] - 3, hx["Matchup"] - 3, hx["Team"] - 3, hx["Player"] - 3, hx["Current"] - 3, hx["Reason"] - 3)
        else:
            hy = float("-inf")
        if cols is None:
            continue
        xt, xm, xteam, xp, xs, xr = cols
        lines = {}
        for x, y, s in toks:
            if y > hy + 1:
                lines.setdefault(round(y, 1), []).append((x, s))
        for y in sorted(lines):
            ws = sorted(lines[y])

            def col(a, b):
                return " ".join(s for x, s in ws if a <= x < b)
            gd, gt, mu, tn = col(-1e9, xt), col(xt, xm), col(xm, xteam), col(xteam, xp)
            if "/" in gd:
                cur["game_date"] = gd.split()[0]
            if ":" in gt:
                cur["game_time"] = gt.split()[0]
            if "@" in mu:
                cur["matchup"] = mu.split()[0]
            if tn:
                cur["team"] = tn
            name, st = col(xp, xs), col(xs, xr)
            st = st.split()[0] if st else ""
            if st not in _NBA_STATUSES or "," not in name:
                continue
            last, first = [v.strip() for v in name.split(",", 1)]
            rows.append(dict(cur, name=f"{first} {last}", status=st, reason=col(xr, 1e9)))
    return rows


def fetch_nba_report(now=None, log=print, max_steps=12):
    """Newest NBA injury report posted at or before `now` (ET), up to 3 hours back.
    Returns (label 'YYYY-MM-DD HH_MMPM', rows for TODAY's games) or (None, [])."""
    import urllib.error
    from datetime import timedelta
    t = _et_datetime(now or time.time())
    t = t.replace(minute=(t.minute // 15) * 15, second=0, microsecond=0)
    today = t.strftime("%m/%d/%Y")
    for _ in range(max_steps):
        d = t.strftime("%Y-%m-%d")
        for lab in _nba_report_labels(t):
            req = urllib.request.Request(NBA_REPORT_URL.format(d=d, t=lab), headers={"User-Agent": "Mozilla/5.0 (dfs-optimizer)"})
            try:
                with urllib.request.urlopen(req, timeout=8) as r:
                    data = r.read()
            except urllib.error.HTTPError:
                continue                                  # 403 / 404 = not posted (yet)
            except Exception as e:
                log(f"News: NBA injury report unreachable ({type(e).__name__}) - ESPN only")
                return None, []
            if data[:4] != b"%PDF":
                continue
            return f"{d} {lab}", [r_ for r_ in _parse_nba_report(data) if r_.get("game_date") == today]
        t -= timedelta(minutes=15)
    log("News: no NBA injury report in the last 3 hours - ESPN only")
    return None, []


def merge_nba_report(injuries, rows, label):
    """Mutates the ESPN injuries dict. For each report row: newer source wins (report label time vs ESPN item date);
    players only the report lists are added. Returns short change notes."""
    from datetime import datetime
    stamp = label.split(" ", 1)[1]
    try:
        rep_t = datetime.strptime(label, "%Y-%m-%d %I_%M%p")
    except ValueError:
        rep_t = datetime.strptime(label, "%Y-%m-%d %I%p")
    notes = []
    for r in rows:
        k = name_key(r["name"])
        st = r["status"]
        comment = f"NBA report {stamp}: {st}" + (f" - {r['reason']}" if r.get("reason") else "")
        prob = status_to_prob(st, comment)
        e = injuries.get(k)
        if e is None:
            injuries[k] = dict(name=r["name"], team=r.get("team", ""), status=st, comment=comment, date=label,
                               prob=prob, source="nba_report")
            if prob < 1.0:
                notes.append(f"{r['name']} {st} (new)")
            continue
        esp_t = None
        try:
            esp_t = _et_datetime(datetime.fromisoformat(str(e.get("date", "")).replace("Z", "+00:00")).timestamp()).replace(tzinfo=None)
        except Exception:
            pass
        e["nba_status"] = st
        if esp_t is not None and esp_t > rep_t:
            continue                                      # ESPN's item is newer than the report
        if abs(float(e.get("prob", 1.0)) - prob) >= 0.05:
            notes.append(f"{r['name']} {e.get('status', '')}->{st}")
        e.update(espn_status=e.get("status", ""), espn_comment=e.get("comment", ""), status=st, comment=comment,
                 prob=prob, source="nba_report")
    return notes


class NewsFeed:

    def __init__(self, cache_path="news_cache.json", max_age_min=10, log=print):
        self.cache_path = cache_path
        self.max_age = max_age_min * 60
        self.log = log

    def _load_cache(self):
        try:
            with open(self.cache_path, "r", encoding="utf-8") as f:
                d = json.load(f)
            snap = NewsSnapshot(d.get("injuries", {}), d.get("games", []),
                                d.get("fetched_at", 0.0), "cache")
            apply_note_context(snap.injuries, snap.games)
            return snap
        except Exception:
            return None

    def _save_cache(self, snap):
        try:
            with open(self.cache_path, "w", encoding="utf-8") as f:
                json.dump(dict(injuries=snap.injuries, games=snap.games,
                               fetched_at=snap.fetched_at), f)
        except Exception:
            pass

    def get(self, force=False):
        cached = self._load_cache()
        if cached and not force and time.time() - cached.fetched_at < self.max_age:
            self.log(f"News: using cache ({int((time.time() - cached.fetched_at) / 60)} min old, "
                     f"{len(cached.injuries)} injury rows, {len(cached.games)} games)")
            return cached
        snap = NewsSnapshot(fetched_at=time.time(), source="live")
        errs = []
        try:
            snap.injuries = parse_injuries(_get_json(INJURY_URL))
        except Exception as e:
            errs.append(f"injuries: {e}")
        try:
            snap.games = parse_odds(_get_json(SCOREBOARD_URL))
        except Exception as e:
            errs.append(f"odds: {e}")
        if snap.injuries:
            apply_note_context(snap.injuries, snap.games)
        if not snap.injuries and not snap.games:
            if cached:
                self.log(f"News: live fetch failed ({'; '.join(errs)}); using stale cache")
                return cached
            self.log(f"News: unavailable ({'; '.join(errs)}); continuing without it")
            return NewsSnapshot(source="none")
        if errs:
            self.log("News: partial fetch (" + "; ".join(errs) + ")")
            if cached:                                   # keep the half that failed
                snap.injuries = snap.injuries or cached.injuries
                snap.games = snap.games or cached.games
        if NBA_REPORT:                                   # 12/4: official NBA injury report on top of ESPN
            try:
                label, rows = fetch_nba_report(log=self.log)
                if rows:
                    notes = merge_nba_report(snap.injuries, rows, label)
                    self.log(f"News: NBA injury report {label} - {len(rows)} players listed today; "
                             + (", ".join(notes[:12]) + (" ..." if len(notes) > 12 else "") if notes else "no changes vs ESPN"))
            except Exception as e:
                self.log(f"News: NBA injury report skipped ({type(e).__name__}: {e}) - ESPN only")
        self._save_cache(snap)
        self.log(f"News: live ({len(snap.injuries)} injury rows, {len(snap.games)} games)")
        return snap


# ==================================================
# APPLY TO POOL
# ==================================================

@dataclass
class NewsReport:
    removed: list = field(default_factory=list)    # (name, status) taken out of pool
    risky: list = field(default_factory=list)      # (name, status, prob) kept with play_prob<1
    resurrected: list = field(default_factory=list)  # slate file dropped them but news says healthy
    line_updates: list = field(default_factory=list)
    vacated: dict = field(default_factory=dict)    # team -> projection points vacated by removed outs
    repriced: list = field(default_factory=list)   # (name, old_proj, new_proj, extra_min, source)
    source: str = "none"


def _game_lookup(games):
    lk = {}
    for g in games:
        lk[frozenset((g["home"], g["away"]))] = g
    return lk


def apply_news(pool, snap, overrides=None, out_threshold=0.10,
               update_lines=False, log=print):
    """Mutates pool. Call after the pool is built, BEFORE ownership/sim."""
    rep = NewsReport(source=snap.source)
    overrides = {name_key(k): float(v) for k, v in (overrides or {}).items()}

    # Idempotent on a reused pool: bring back anyone a previous run removed and
    # undo that run's repricing / ownership boost before looking at the news again.
    for nm, p0 in list((getattr(pool, "news_removed", None) or {}).items()):
        pool.players.setdefault(nm, p0)
    for p in list(pool):
        for attr, base in (("projection", "pre_news_projection"), ("minutes", "pre_news_minutes"),
                           ("ownership", "pre_news_ownership")):
            if hasattr(p, base):
                setattr(p, attr, getattr(p, base))
        p.pre_news_projection, p.pre_news_minutes, p.pre_news_ownership = p.projection, p.minutes, p.ownership
        p.play_prob = 1.0
        p.news_note = ""
        p.news_reprice = 0.0

    # ---- availability
    to_remove = []
    for p in pool:
        k = name_key(p.name)
        info = snap.injuries.get(k)
        prob = overrides.get(k)
        status = info["status"] if info else ""
        if prob is None and info:
            prob = info["prob"]
        if prob is None:
            continue
        p.play_prob = float(np.clip(prob, 0.0, 1.0))
        p.news_note = (info["comment"][:140] if info else "manual override")
        if info:
            p.injury = status
        if p.play_prob <= out_threshold:
            to_remove.append(p)
        elif p.play_prob < 0.995:
            rep.risky.append((p.name, status or "override", p.play_prob))

    for p in to_remove:
        rep.removed.append((p.name, p.injury or "override"))
        rep.vacated[p.team] = rep.vacated.get(p.team, 0.0) + p.projection
        pool.players.pop(p.name, None)
    pool.news_removed = {p.name: p for p in to_remove}   # kept for repricing / ownership boost / reruns
    pool.news_out_names = [p.name for p in to_remove]

    # slate file dropped them but news says they're fine
    for nm in getattr(pool, "out_names", []) or []:
        info = snap.injuries.get(name_key(nm))
        if info is None:
            continue
        if info["prob"] >= 0.5:
            rep.resurrected.append((nm, info["status"], info["prob"]))

    # ---- lines
    if snap.games:
        lk = _game_lookup(snap.games)
        done = set()
        for p in pool:
            g = lk.get(frozenset((canon_team(p.team), canon_team(p.opponent))))
            if not g:
                continue
            team_is_home = canon_team(p.team) == g["home"]
            live_spread = None
            if g["spread_home"] is not None:
                live_spread = g["spread_home"] if team_is_home else -g["spread_home"]
            live_total = g["total"]
            key = (frozenset((p.team, p.opponent)))
            changed = False
            if live_spread is not None and (p.spread is None or
                                            (update_lines and abs(p.spread - live_spread) >= 0.5)):
                old, p.spread, changed = p.spread, live_spread, True
            if live_total is not None and (p.total is None or
                                           (update_lines and abs(p.total - live_total) >= 1.0)):
                old_t, p.total, changed = p.total, live_total, True
            if changed and key not in done:
                done.add(key)
                rep.line_updates.append((p.team, p.opponent, p.spread, p.total))
            elif not update_lines and key not in done and live_total is not None \
                    and p.total is not None and abs(p.total - live_total) >= 3:
                done.add(key)
                log(f"News: slate total for {p.team}/{p.opponent} is {p.total:g} but live is "
                    f"{live_total:g} (enable 'refresh lines' to use live)")

    pool.finalize()
    log_report(rep, log)
    return rep


# ==================================================
# REPRICING: when someone is ruled out, his teammates inherit minutes and usage
# ==================================================

def _est_minutes(p):
    m = getattr(p, "minutes", 0) or 0
    return float(m) if m > 0 else float(38 * (1 - np.exp(-max(p.projection, 0) / 18.0)))


ROLE_SIZED_REPRICE = True                                     # 12/4: False = the old one-size reprice
ROLE_SIZE_BANDS = ((15.0, 0.25), (28.0, 0.5), (float("inf"), 0.75))   # (last-5 minutes below, size)


def reprice_for_outs(pool, rep, logs=None, team_map=None, strength=1.0, log=print):
    """Raise teammates' projections (and minutes) for every news-detected OUT player.

    Two ingredients, blended:
      * evidence - how each teammate actually scored in past games WITHOUT the
        player (nba_feed with/without sample, shrunk for small samples), when logs exist
      * a minutes-redistribution prior - ~85% of the vacated minutes go to teammates
        by spare capacity, per-minute production, and position overlap with the
        player who is out, plus a small usage bump when a heavy-usage player is out
    Every teammate's gain is capped at +45% of his projection and scaled by `strength`.
    """
    removed = getattr(pool, "news_removed", None) or {}
    if not removed or strength <= 0:
        return {}
    by_team = {}
    for o in removed.values():
        by_team.setdefault(o.team, []).append(o)

    emp = {}
    if logs is not None and team_map is not None:
        try:
            import nba_feed as nf
            emp = nf.usage_shift_report(pool, logs, [o.name for o in removed.values()], team_map,
                                        news_weight=0.0, log=lambda *a, **k: None) or {}
        except Exception:
            emp = {}

    # 12/4 (owner OK; experiments/reprice_size.py PASSED both pre-set checks, FINDINGS "reprice SIZE"): size each team's
    # reprice by the ROLE of its biggest out - his average minutes over his last 5 games: <15 -> 0.25, 15-28 -> 0.5,
    # 28+ -> 0.75 (times `strength`).  No game logs at all -> the old full size (1.0).
    team_size, size_note = {}, []
    if ROLE_SIZED_REPRICE and logs is not None:
        try:
            import nba_feed as nf
            for team, outs in by_team.items():
                best, who = 0.0, None
                for o in outs:
                    g = logs[logs["key"] == nf.match_key(o.name)]
                    if "game_date" in g.columns:
                        g = g.sort_values("game_date")
                    m = float(g["min"].tail(5).mean()) if len(g) else 0.0
                    if who is None or m > best:
                        best, who = m, o.name
                team_size[team] = next(sz for lim, sz in ROLE_SIZE_BANDS if best < lim)
                size_note.append(f"{team} x{team_size[team]:g} ({who} {best:.0f} min last 5)")
        except Exception as e:
            team_size, size_note = {}, [f"role sizing skipped ({type(e).__name__}: {e}) - full size"]

    changes = {}
    for team, outs in by_team.items():
        mates = [p for p in pool if p.team == team and p.projection > 0]
        if not mates:
            continue
        t_strength = float(strength) * team_size.get(team, 1.0)
        v_min = sum(_est_minutes(o) for o in outs)
        v_fp = sum(o.projection for o in outs)
        team_fp = sum(p.projection for p in mates) + v_fp
        out_pos = set()
        for o in outs:
            out_pos |= set(o.positions or [])
        mins = np.array([_est_minutes(p) for p in mates])
        proj = np.array([p.projection for p in mates])
        fpm = proj / np.maximum(mins, 1.0)
        capacity = np.clip(38.0 - mins, 0.0, None) * (mins >= 6)
        rot = np.clip((mins / 12.0) ** 0.5, 0.7, 1.6)
        posw = np.array([1.6 if (set(p.positions or []) & out_pos) else 1.0 for p in mates])
        w = capacity * fpm * rot * posw
        if w.sum() <= 0:
            continue
        d_min = np.minimum(capacity, 0.85 * v_min * w / w.sum())
        boost = float(np.clip(1.0 + 0.25 * v_fp / max(team_fp, 1.0), 1.0, 1.2))
        prior = fpm * boost * (mins + d_min) - proj
        for j, p in enumerate(mates):
            delta = float(prior[j])
            src = "minutes model"
            e = emp.get(p.name)
            if e is not None:
                delta = 0.6 * float(e) + 0.4 * delta
                src = "with/without history + minutes model"
            delta = float(np.clip(delta, 0.0, 0.45 * p.projection)) * t_strength
            if delta < 0.15:
                continue
            old = p.projection
            p.projection = old + delta
            p.minutes = _est_minutes(p) + float(d_min[j]) * t_strength
            p.news_reprice = delta
            if getattr(p, "raw_projection", None) is not None:
                p.raw_projection = p.projection
            changes[p.name] = (old, p.projection, float(d_min[j]), src)
            rep.repriced.append((p.name, old, p.projection, float(d_min[j]), src))
    if size_note:
        log("News: reprice size by the out player's role - " + ", ".join(size_note))
    if changes:
        top = sorted(rep.repriced, key=lambda t: -(t[2] - t[1]))[:8]
        log("News: teammates repriced for " + ", ".join(o.name for o in removed.values()) + " out - "
            + ", ".join(f"{n} {a:.1f}->{b:.1f} (+{m:.0f} min)" for n, a, b, m, _ in top))
    return changes



def log_report(rep, log=print):
    if rep.removed:
        log("News: removed from pool - " + ", ".join(f"{n} ({s})" for n, s in rep.removed))
    if rep.risky:
        log("News: availability risk - " + ", ".join(f"{n} {s} {p:.0%}" for n, s, p in rep.risky))
    if rep.resurrected:
        log("News WARNING: slate file marks these OUT but news says likely to play - "
            + ", ".join(f"{n} ({s})" for n, s, _ in rep.resurrected)
            + ". Re-export your slate file if you want them included.")
    if rep.line_updates:
        log("News: lines updated for " + ", ".join(
            f"{a}/{b} (spr {s if s is None else format(s, '+g')}, tot {t})"
            for a, b, s, t in rep.line_updates[:8]))


# ==================================================
# OWNERSHIP
# ==================================================

def boost_ownership(pool, rep, strength=0.5, log=print):
    """Late scratches move the field. Teammates who inherit the role get more
    ownership (cheap ones the most); the slate's total ownership is preserved."""
    if not rep or not rep.vacated or strength <= 0:
        return
    own0 = np.array([p.ownership for p in pool], dtype=float)
    total0 = own0.sum()
    if total0 <= 0:
        return
    boosted = []
    for team, vac in rep.vacated.items():
        mates = [p for p in pool if p.team == team and p.projection > 0]
        if not mates:
            continue
        w = np.array([p.projection ** 1.5 for p in mates])
        w = w / w.sum()
        for p, wi in zip(mates, w):
            gain = vac * wi / max(p.projection, 1.0)           # fraction of own projection gained
            cheap = 1.25 if p.salary <= 5500 else (1.10 if p.salary <= 6500 else 1.0)
            # file-given ownership predates the news; estimated ownership already reacts to the
            # repriced projections, so it only needs a partial nudge (avoids double counting)
            st = strength if getattr(p, "ownership_given", False) else 0.4 * strength
            f = (1.0 + st * 2.0 * gain) * (cheap if gain > 0.05 else 1.0)
            f = float(np.clip(f, 1.0, 2.5))
            if f > 1.04:
                p.ownership = min(0.85, max(p.ownership, 0.005) * f)
                boosted.append((p.name, f))
    own1 = np.array([p.ownership for p in pool], dtype=float)
    if own1.sum() > 0:
        scale = total0 / own1.sum()
        touched = {n for n, _ in boosted}
        # take the added ownership proportionally from players who were not boosted
        un = np.array([p.name not in touched for p in pool])
        extra = own1.sum() - total0
        if un.any() and own1[un].sum() > extra > 0:
            k = 1 - extra / own1[un].sum()
            for p, u in zip(pool, un):
                if u:
                    p.ownership *= k
        else:
            for p in pool:
                p.ownership *= scale
    if boosted:
        boosted.sort(key=lambda t: -t[1])
        log("News: ownership boosted for " + ", ".join(f"{n} x{f:.2f}" for n, f in boosted[:8]))


# ==================================================
# SIMULATION
# ==================================================

def apply_availability(pool, sims, rng, redistribute=0.55, log=print):
    """In-place on sims (S, N). Players with play_prob<1 score 0 in the right
    share of sims; teammates absorb part of the vacated production in exactly
    those sims (concentrated on the highest-projected teammates)."""
    players = pool.all_players()
    risky = [p for p in players if getattr(p, "play_prob", 1.0) < 0.995]
    if not risky:
        return {}
    S, N = sims.shape
    proj = np.array([p.projection for p in players])
    team = pool.team_idx
    out_mask = np.zeros((S, N), dtype=bool)
    for p in risky:
        out_mask[:, p.idx] = rng.random(S) > p.play_prob          # True = sits
    for p in risky:
        k = p.idx
        sit = out_mask[:, k]
        if not sit.any():
            continue
        mates = np.where((team == team[k]) & (np.arange(N) != k))[0]
        if len(mates) == 0:
            continue
        w = proj[mates] ** 1.5
        w = w / w.sum()
        factor = 1.0 + redistribute * proj[k] * w / np.maximum(proj[mates], 1.0)
        factor = np.minimum(factor, 1.6)
        sims[np.ix_(sit, mates)] *= factor[None, :].astype(sims.dtype)
    sims[out_mask] = 0.0
    log("Availability: " + ", ".join(
        f"{p.name} plays {p.play_prob:.0%}" for p in risky[:10]))
    return {p.name: float(1 - out_mask[:, p.idx].mean()) for p in risky}


if __name__ == "__main__":
    import sys
    snap = NewsFeed(log=print).get(force="--refresh" in sys.argv or True)
    outs = [(v["name"], v["status"]) for v in snap.injuries.values() if v["prob"] <= 0.1]
    risky = [(v["name"], v["status"], v["prob"]) for v in snap.injuries.values() if 0.1 < v["prob"] < 0.95]
    print(f"{len(outs)} out, {len(risky)} questionable/day-to-day, {len(snap.games)} games with lines")
    for g in snap.games:
        print(f"  {g['away']} @ {g['home']}  home spread {g['spread_home']}  total {g['total']}")
