"""player_curve.py (12/8 ~1 AM ET, owner: "click on players and see what the bell curve is in the app ... I'd also want 2x, 3x").
Players page -> tap a player: the sim's spread of his FanDuel points from the last build (the same post-trim, post-availability
sims the build used) next to his real NBA games (nba_cache/player_logs_*.csv; FD = PTS + 1.2 REB + 1.5 AST + 3 STL + 3 BLK - TOV).
Value multiples (2x-7x) use TONIGHT's salary for both the sim and the real games.
save_build(pool, folder) runs right after each app build and writes <archive build folder>/player_curves.json, so the curve
survives a web app restart (and every build keeps a record of each player's sim spread for later calibration checks).
Nothing here changes a build."""
import glob
import json
import os
import time

import numpy as np
import pandas as pd

from dis_filter import key

ROOT = os.path.dirname(os.path.abspath(__file__))
MULTS = (2, 3, 4, 5, 6, 7)
PCTS = (5, 10, 25, 50, 75, 90, 95, 99)
BIN = 2.0          # histogram bin, FD points
SIM_MIN = 4.0      # "similar minutes" = within this many minutes of tonight's projected minutes
_LOGS = {"mtime": None, "df": None}


def summarize(sims, salary):
    """One player's sims -> percentiles, chance of each value multiple, share at 0 (did not play), 2-pt histogram (share of
    ALL sims per bin, 0 to his 99.9th pct; the 0-pt did-not-play spike is kept out of the histogram and reported as 'zero')."""
    s = np.asarray(sims, dtype=np.float64).ravel()
    s = s[np.isfinite(s)]
    if s.size == 0:
        return None
    thr = [k * float(salary) / 1000.0 for k in MULTS]
    played = s[s > 0.5]
    hi = float(np.percentile(played, 99.9)) if played.size else 1.0
    nb = int(min(max(np.ceil(max(hi, 1.0) / BIN), 1), 80))
    c, _ = np.histogram(played, bins=nb, range=(0.0, nb * BIN))
    return dict(n=int(s.size), mean=round(float(s.mean()), 2), zero=round(float((s <= 0.5).mean()), 4),
                pct={str(p): round(float(v), 1) for p, v in zip(PCTS, np.percentile(s, PCTS))},
                probs=[round(float((s >= t).mean()), 4) for t in thr],
                hist=dict(w=BIN, c=[round(float(x) / s.size, 5) for x in c]))


def save_build(pool, folder):
    """After an app build: every pool player's sim summary -> dict (and <folder>/player_curves.json when folder is given)."""
    players = {}
    for p in pool.all_players():
        sims = getattr(p, "simulations", None)
        if sims is None:
            continue
        sm = summarize(sims, p.salary)
        if sm:
            sm.update(salary=float(p.salary), proj=round(float(p.projection), 2))
            players[p.name] = sm
    out = dict(made=time.strftime("%Y-%m-%d %H:%M"), players=players)
    if folder and players:
        f = os.path.join(folder, "player_curves.json")
        tmp = f + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(out, fh, separators=(",", ":"))
        os.replace(tmp, f)
    return out


def load_curves(folder):
    try:
        with open(os.path.join(folder, "player_curves.json"), encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def _logs():
    files = sorted(glob.glob(os.path.join(ROOT, "nba_cache", "player_logs_*.csv")))
    mt = tuple((f, os.path.getmtime(f)) for f in files)
    if _LOGS["mtime"] != mt:
        want = ["PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE", "MATCHUP", "MIN",
                "PTS", "REB", "AST", "STL", "BLK", "TOV"]
        parts = []
        for f in files:
            d = pd.read_csv(f, usecols=lambda c: c in want)
            d["season"] = os.path.basename(f)[len("player_logs_"):-4]
            parts.append(d)
        D = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=want + ["season"])
        D["MIN"] = pd.to_numeric(D["MIN"], errors="coerce")
        for c in ("PTS", "REB", "AST", "STL", "BLK", "TOV"):
            D[c] = pd.to_numeric(D[c], errors="coerce").fillna(0)
        D["fd"] = D.PTS + 1.2 * D.REB + 1.5 * D.AST + 3 * D.STL + 3 * D.BLK - D.TOV
        D = D[D["MIN"] > 0].drop_duplicates(["PLAYER_ID", "GAME_ID"])
        D["k"] = D.PLAYER_NAME.map(key)
        _LOGS.update(mtime=mt, df=D)
    return _LOGS["df"]


def _row(label, g, thr):
    if len(g) == 0:
        return dict(label=label, n=0)
    v = g.fd.to_numpy()
    return dict(label=label, n=int(len(v)), probs=[round(float((v >= t).mean()), 4) for t in thr],
                median=round(float(np.median(v)), 1), p90=round(float(np.percentile(v, 90)), 1), max=round(float(v.max()), 1),
                avg_min=round(float(g["MIN"].mean()), 1))


def real_view(name, salary, minutes):
    """His real games: this season, last season, last 10, games within +-4 min of tonight's projected minutes."""
    D = _logs()
    g = D[D.k == key(name)]
    if len(g) == 0:
        return dict(found=False, note=f"No NBA game logs found for '{name}' (name mismatch or no games).")
    if g.PLAYER_ID.nunique() > 1:     # two players with the same name key: take the one who played most recently
        g = g[g.PLAYER_ID == g.sort_values("GAME_DATE").PLAYER_ID.iloc[-1]]
    g = g.sort_values("GAME_DATE")
    seasons = sorted(D.season.unique())
    cur = seasons[-1]
    prev = seasons[-2] if len(seasons) > 1 else None
    thr = [k * float(salary) / 1000.0 for k in MULTS]
    rows = [_row(f"This season ({cur})", g[g.season == cur], thr)]
    if prev:
        rows.append(_row(f"Last season ({prev})", g[g.season == prev], thr))
    rows.append(_row("Last 10 games", g.tail(10), thr))
    if minutes and minutes > 0:
        rows.append(_row(f"{minutes - SIM_MIN:.0f}-{minutes + SIM_MIN:.0f} min games (both seasons)",
                         g[(g["MIN"] - minutes).abs() <= SIM_MIN], thr))
    games = [dict(fd=round(float(r.fd), 1), cur=bool(r.season == cur), date=str(r.GAME_DATE)[:10], vs=str(r.MATCHUP),
                  min=int(r.MIN)) for r in g.itertuples() if r.season in (cur, prev)]
    return dict(found=True, nba_name=str(g.PLAYER_NAME.iloc[-1]), team=str(g.TEAM_ABBREVIATION.iloc[-1]), rows=rows,
                games=games, last=str(g.GAME_DATE.iloc[-1])[:10], logs_through=str(D.GAME_DATE.max())[:10])


def player_view(name, pool, have_build, cache=None, folder=None, exposure=None):
    """GET /api/player_curve?name=... for the Players page popup."""
    if pool is None:
        return dict(ok=False, error="No slate loaded.")
    p = next((x for x in pool.all_players() if x.name == name), None)
    if p is None:
        return dict(ok=False, error=f"{name} is not in the pool.")
    sal = float(p.salary)
    out = dict(ok=True, name=p.name, team=p.team, opp=getattr(p, "opponent", ""), salary=sal,
               proj=round(float(p.projection), 2), minutes=round(float(getattr(p, "minutes", 0) or 0), 1),
               own=round(float(p.ownership) * 100, 1), play=round(float(getattr(p, "play_prob", 1.0) or 1.0), 3),
               mults=list(MULTS), thr=[round(k * sal / 1000.0, 1) for k in MULTS], exposure=exposure, sim=None, sim_note="")
    if have_build:
        c = cache if cache and cache.get("players") else (load_curves(folder) if folder else None)
        sm = (c or {}).get("players", {}).get(p.name)
        if sm is None and getattr(p, "simulations", None) is not None:
            sm, made = summarize(p.simulations, sal), "this build"
        else:
            made = (c or {}).get("made", "")
        if sm is not None and abs(float(sm.get("salary", sal)) - sal) < 1:
            out["sim"] = sm
            out["sim_note"] = f"Sim from the build made {made}" if made != "this build" else "Sim from this build"
        else:
            out["sim_note"] = "No saved sim for this player (builds before 12/8 did not save it) - build again to see the curve."
    else:
        out["sim_note"] = "No build yet for this slate - the sim curve appears after a build."
    try:
        out["real"] = real_view(p.name, sal, out["minutes"])
    except Exception as e:
        out["real"] = dict(found=False, note=f"Game logs unreadable ({type(e).__name__}: {e})")
    return out
