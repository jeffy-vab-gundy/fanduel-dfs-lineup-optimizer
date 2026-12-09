"""
minutes_model_test.py - STANDALONE experiment: can a better minutes model close the gap to DFF?
===============================================================================================

Reads (never writes to) your project files:  nba_cache/player_logs_*.csv  and  slate_archive/*.
Imports nothing from new_1.py and changes nothing.  Output: printed report + minutes_model_test_report.txt.

    python minutes_model_test.py                      (run from the project folder)
    python minutes_model_test.py --project C:\\path\\to\\nba_dfs_optimizer_and_simulator-main

What it does
  1. Builds point-in-time features for every player-game (only games BEFORE that date are used).
       - the player's recent minutes (L3 / L5 / L10 / season, spread, starter-ness)
       - rest, back-to-back, games in the last 7 days, home / away
       - the team's recent strength (blowout risk proxy, no Vegas line needed)
       - TEAMMATES MISSING: which regular rotation players of his team did not play that night
         (inferred from the logs), how many minutes they normally take, how many were starters
  2. Trains a gradient-boosted minutes model walk-forward (train on the past, test on the future).
  3. Compares it with three simple minutes rules: L10 average, 75% season + 25% L5 (RotoGrinders rule of
     thumb), and a recency-weighted average.
  4. Turns minutes into a fantasy projection (minutes x recent fantasy points per minute) and compares that
     with DFF on your archived slates, using the real scores.

Honest limits: absences are taken as KNOWN at tip-off (what good news would give you); a player who is scratched
after you build is not in these numbers; DFF's own information about injuries is richer than this.
"""

import argparse
import glob
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--project", default=".")
ap.add_argument("--test-days", type=int, default=21)
args = ap.parse_args()
P = os.path.abspath(args.project)
sys.path.insert(0, P)
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(str(s))


# ------------------------------------------------------------------ data
files = sorted(glob.glob(os.path.join(P, "nba_cache", "player_logs_*.csv")))
if not files:
    sys.exit("no nba_cache/player_logs_*.csv found - run from the project folder or pass --project")
raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
raw.columns = [c.lower() for c in raw.columns]


def _min(x):
    if isinstance(x, str) and ":" in x:
        a, b = x.split(":")[:2]
        return float(a) + float(b) / 60
    return pd.to_numeric(x, errors="coerce")


raw["min"] = raw["min"].map(_min)
raw["game_date"] = pd.to_datetime(raw["game_date"])
raw = raw[raw["min"] > 0].copy()
raw["fp"] = pd.to_numeric(raw.get("fantasy_pts", np.nan), errors="coerce")
if raw["fp"].isna().all() or "fantasy_pts" not in raw.columns:
    raw["fp"] = (raw.pts + 1.2 * raw.reb + 1.5 * raw.ast + 3 * raw.stl + 3 * raw.blk - raw.tov)
raw["home"] = (~raw["matchup"].astype(str).str.contains("@")).astype(int)
raw = raw.sort_values(["game_date", "game_id", "player_id"]).reset_index(drop=True)
raw["team"] = raw["team_abbreviation"]
say(f"logs: {len(raw):,} player-games, {raw.player_id.nunique()} players, {raw.game_date.min().date()} to {raw.game_date.max().date()}")

# ------------------------------------------------------------------ team-game table & margins
tg = raw.groupby(["game_id", "team"]).agg(date=("game_date", "first"), pts=("pts", "sum")).reset_index()
opp = tg.merge(tg, on="game_id", suffixes=("", "_o"))
opp = opp[opp.team != opp.team_o]
tg = tg.merge(opp[["game_id", "team", "pts_o"]], on=["game_id", "team"], how="left")
tg["margin"] = tg.pts - tg.pts_o
tg = tg.sort_values(["team", "date", "game_id"]).reset_index(drop=True)
tg["team_form"] = tg.groupby("team")["margin"].transform(lambda s: s.shift(1).rolling(10, min_periods=3).mean())
raw = raw.merge(tg[["game_id", "team", "team_form", "margin"]], on=["game_id", "team"], how="left")
# opponent form
gm = raw.groupby(["game_id", "team"])["team_form"].first().reset_index()
oo = gm.merge(gm, on="game_id", suffixes=("", "_o"))
oo = oo[oo.team != oo.team_o][["game_id", "team", "team_form_o"]]
raw = raw.merge(oo, on=["game_id", "team"], how="left")
raw["exp_margin"] = raw.team_form.fillna(0) - raw.team_form_o.fillna(0)

# ------------------------------------------------------------------ per-player point-in-time features
raw = raw.sort_values(["player_id", "game_date", "game_id"]).reset_index(drop=True)
g = raw.groupby("player_id")
for k in (3, 5, 10):
    raw[f"m_l{k}"] = g["min"].transform(lambda s, k=k: s.shift(1).rolling(k, min_periods=1).mean())
raw["m_season"] = g["min"].transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
raw["m_ewm"] = g["min"].transform(lambda s: s.shift(1).ewm(halflife=6, min_periods=1).mean())
raw["m_sd10"] = g["min"].transform(lambda s: s.shift(1).rolling(10, min_periods=3).std())
raw["m_max10"] = g["min"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).max())
raw["m_min10"] = g["min"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).min())
raw["n_prior"] = g.cumcount()
raw["prev_date"] = g["game_date"].shift(1)
raw["rest"] = (raw.game_date - raw.prev_date).dt.days.clip(upper=10)
raw["b2b"] = (raw.rest == 1).astype(int)
raw["fpm"] = (raw.fp / raw["min"]).clip(0, 3)
raw["fpm_ewm"] = g["fpm"].transform(lambda s: s.shift(1).ewm(halflife=10, min_periods=3).mean())
raw["fp_ewm"] = g["fp"].transform(lambda s: s.shift(1).ewm(halflife=10, min_periods=3).mean())

# ------------------------------------------------------------------ teammates missing (inferred)
raw = raw.sort_values(["game_date", "game_id", "team", "player_id"]).reset_index(drop=True)
team_games = raw.groupby(["team", "game_id"]).agg(date=("game_date", "first")).reset_index().sort_values(["team", "date"])
played = raw.groupby(["team", "game_id"])["player_id"].apply(set).to_dict()
mavg = raw.set_index(["player_id", "game_id"])["m_l10"].to_dict()      # each player's L10 minutes going in
miss_rows = {}
for team, tgm in team_games.groupby("team"):
    ids = tgm["game_id"].tolist()
    for i, gid in enumerate(ids):
        prev = ids[max(0, i - 10):i]
        if len(prev) < 3:
            miss_rows[(team, gid)] = (0.0, 0, 0, 0.0)
            continue
        cnt = {}
        for pg in prev:
            for pid in played[(team, pg)]:
                cnt[pid] = cnt.get(pid, 0) + 1
        # regular rotation = appeared in >= 40% of the last games with real minutes
        now = played[(team, gid)]
        mm, nn, ns, big = 0.0, 0, 0, 0.0
        for pid, c in cnt.items():
            if pid in now or c < max(2, 0.4 * len(prev)):
                continue
            # his typical minutes = his L10 average at his last game
            last = None
            for pg in reversed(prev):
                v = mavg.get((pid, pg))
                if v is not None and not np.isnan(v):
                    last = v
                    break
            if last is None or last < 12:
                continue
            mm += last
            nn += 1
            if last >= 28:
                ns += 1
            big = max(big, last)
        miss_rows[(team, gid)] = (mm, nn, ns, big)
mm = pd.DataFrame([(k[0], k[1], *v) for k, v in miss_rows.items()],
                  columns=["team", "game_id", "miss_min", "miss_n", "miss_starters", "miss_top"])
raw = raw.merge(mm, on=["team", "game_id"], how="left")
raw["rank_in_team"] = raw.groupby(["team", "game_id"])["m_l10"].rank(ascending=False, method="first")
raw["share_vs_missing"] = raw.m_l10 / (raw.m_l10 + raw.miss_min.fillna(0) + 1e-6)

FEATS = ["m_l3", "m_l5", "m_l10", "m_season", "m_ewm", "m_sd10", "m_max10", "m_min10", "n_prior", "rest", "b2b", "home",
         "team_form", "team_form_o", "exp_margin", "miss_min", "miss_n", "miss_starters", "miss_top", "rank_in_team",
         "share_vs_missing"]
FEATS_NONEWS = [f for f in FEATS if f not in ("miss_min", "miss_n", "miss_starters", "miss_top", "rank_in_team", "share_vs_missing")]
d = raw[(raw.n_prior >= 3) & raw.m_l10.notna()].copy()
d["rule_l10"] = d.m_l10
d["rule_75_25"] = 0.75 * d.m_season + 0.25 * d.m_l5
d["rule_ewm"] = d.m_ewm
say(f"modelling rows (>=3 prior games): {len(d):,}")


# ------------------------------------------------------------------ walk-forward evaluation
def walk_forward(d, start, end, step_days=7):
    """train on everything before each week, predict that week."""
    preds = []
    cuts = pd.date_range(start, end, freq=f"{step_days}D")
    for a in cuts:
        b = a + pd.Timedelta(days=step_days)
        tr = d[d.game_date < a]
        te = d[(d.game_date >= a) & (d.game_date < b)]
        if len(te) == 0 or len(tr) < 3000:
            continue
        m = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                                          l2_regularization=1.0, random_state=0)
        m.fit(tr[FEATS], tr["min"])
        t = te.copy()
        t["pred_gbm"] = m.predict(te[FEATS]).clip(0, 48)
        m2 = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                                           l2_regularization=1.0, random_state=0).fit(tr[FEATS_NONEWS], tr["min"])
        t["pred_nonews"] = m2.predict(te[FEATS_NONEWS]).clip(0, 48)
        preds.append(t)
    return pd.concat(preds) if preds else pd.DataFrame()


def report(t, label):
    say(f"\n=== {label}: {len(t):,} player-games, {t.game_date.min().date()} to {t.game_date.max().date()} ===")
    say("  minutes model          MAE    RMSE   bias")
    for nm, c in (("L10 average", "rule_l10"), ("75% season + 25% L5", "rule_75_25"), ("recency-weighted", "rule_ewm"),
                  ("GBM, NO absence info", "pred_nonews"), ("GBM + teammates missing", "pred_gbm")):
        e = t[c] - t["min"]
        say(f"  {nm:22s} {e.abs().mean():5.2f}  {np.sqrt((e ** 2).mean()):5.2f}  {e.mean():+5.2f}")
    say("  by situation (MAE):    rows   L10   75/25  recency  noNews  GBM+miss")
    conds = [("all", t.index == t.index),
             ("no key teammate out", t.miss_min.fillna(0) < 10),
             ("10-25 min of teammates out", (t.miss_min >= 10) & (t.miss_min < 25)),
             ("25+ min of teammates out", t.miss_min >= 25),
             ("starters (L10 >= 28)", t.m_l10 >= 28),
             ("rotation (16-28)", (t.m_l10 >= 16) & (t.m_l10 < 28)),
             ("bench (< 16)", t.m_l10 < 16)]
    for nm, mk in conds:
        s = t[mk]
        if len(s) < 40:
            continue
        mae = [float((s[c] - s["min"]).abs().mean()) for c in ("rule_l10", "rule_75_25", "rule_ewm", "pred_nonews", "pred_gbm")]
        say(f"   {nm:27s} {len(s):5d}  {mae[0]:5.2f}  {mae[1]:5.2f}  {mae[2]:5.2f}   {mae[3]:5.2f}   {mae[4]:5.2f}")


last = d.game_date.max()
t1 = walk_forward(d, last - pd.Timedelta(days=args.test_days), last)
report(t1, f"TEST 1 - the most recent {args.test_days} days (train only on the past, retrained weekly)")
t2 = walk_forward(d, pd.Timestamp("2026-02-15"), pd.Timestamp("2026-04-12"))
if len(t2):
    report(t2, "TEST 2 - late last season (Feb 15 - Apr 12), a separate check")

# ------------------------------------------------------------------ fantasy projection vs DFF on archived slates
key_re = re.compile(r"[^a-z]")
ID = re.compile(r"\s*\(\d+-\d+\)\s*$")


def key(n):
    return key_re.sub("", str(n).lower().replace("jr.", "").replace("sr.", "").replace("iii", "").replace("ii", ""))


raw["key"] = raw.player_name.map(key)
rows = []
for sdir in sorted(glob.glob(os.path.join(P, "slate_archive", "1*"))):
    res = os.path.join(sdir, "results.csv")
    builds = sorted(glob.glob(os.path.join(sdir, "*", "slate.csv")))
    if not os.path.exists(res) or not builds:
        continue
    b = builds[-1]
    asof = pd.Timestamp(os.path.basename(os.path.dirname(b))[:8])
    s = pd.read_csv(b)
    pc = "ppg_projection" if "ppg_projection" in s.columns else "projection"
    nc = "Name" if "Name" in s.columns else "name"
    r = pd.read_csv(res, usecols=lambda c: c.strip() in ("Player", "FPTS"), encoding="utf-8-sig", low_memory=False).dropna()
    act = {key(ID.sub("", str(n))): float(v) for n, v in zip(r.Player, pd.to_numeric(r.FPTS, errors="coerce")) if pd.notna(v)}
    rows.append((os.path.basename(sdir), asof, s[[nc, "salary", pc]].rename(columns={nc: "name", pc: "dff"}), act))

if rows:
    # train ONE model on everything before the first archived slate; predict each slate with features as of that day
    first = min(r[1] for r in rows)
    tr = d[d.game_date < first]
    model = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                                          l2_regularization=1.0, random_state=0).fit(tr[FEATS], tr["min"])
    # that day's real appearances (who actually played) define 'missing' - taken as known news
    day = raw[(raw.game_date >= first)].copy()
    day = day.merge(d[["game_id", "player_id"] + [c for c in ("rule_75_25",)]], on=["game_id", "player_id"], how="left")
    day = day[day.m_l10.notna() & (day.n_prior >= 3)]
    model2 = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                                           l2_regularization=1.0, random_state=0).fit(tr[FEATS_NONEWS], tr["min"])
    day["pred_min"] = model.predict(day[FEATS]).clip(0, 48)
    day["proj_nonews"] = model2.predict(day[FEATS_NONEWS]).clip(0, 48) * day.fpm_ewm
    day["proj_gbm"] = day.pred_min * day.fpm_ewm
    day["proj_rule"] = day.rule_75_25.fillna(day.m_season) * day.fpm_ewm
    lookup = {(r.key, r.game_date): r for r in day.itertuples()}
    out = []
    for sid, asof, s, act in rows:
        for n, sal, dff in zip(s.name, s.salary, s.dff):
            k = key(n)
            if k not in act or act[k] <= 0:
                continue
            hit = None
            for dd in (asof, asof + pd.Timedelta(days=1)):
                hit = lookup.get((k, dd)) or hit
            if hit is None or pd.isna(hit.proj_gbm) or dff < 5:
                continue
            out.append((sid, sal, dff, hit.proj_gbm, hit.proj_rule, hit.fp_ewm, act[k], hit.proj_nonews))
    o = pd.DataFrame(out, columns=["slate", "salary", "dff", "gbm", "rule", "ewm_fp", "actual", "nonews"])
    say(f"\n=== FANTASY PROJECTION vs DFF on your archived slates ({len(o):,} players who played, DFF >= 5) ===")
    say("  projection                       MAE    RMSE   bias   corr")
    o["blend_gbm"] = 0.5 * o.dff + 0.5 * o.gbm
    o["blend_80"] = 0.8 * o.dff + 0.2 * o.gbm
    o["blend_nn"] = 0.8 * o.dff + 0.2 * o.nonews
    for nm, c in (("DFF", "dff"), ("fp-average baseline (earlier test)", "ewm_fp"), ("minutes rule x fp/min", "rule"),
                  ("NEW model, NO absence info", "nonews"), ("NEW model + teammates missing", "gbm"), ("50% DFF + 50% new", "blend_gbm"), ("80% DFF + 20% new", "blend_80"), ("80% DFF + 20% no-absence model", "blend_nn")):
        e = o[c] - o.actual
        say(f"  {nm:34s} {e.abs().mean():5.2f}  {np.sqrt((e ** 2).mean()):5.2f}  {e.mean():+5.2f}  {np.corrcoef(o[c], o.actual)[0, 1]:.3f}")
    wins = (o.groupby("slate").apply(lambda x: np.sqrt(((x.gbm - x.actual) ** 2).mean()) < np.sqrt(((x.dff - x.actual) ** 2).mean()))).sum()
    say(f"  new model beats DFF on {int(wins)} of {o.slate.nunique()} slates (RMSE)")
else:
    say("\n(no archived slates with results found - skipped the DFF comparison)")

with open("minutes_model_test_report.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
say("\nsaved minutes_model_test_report.txt (in the folder you ran this from)")
