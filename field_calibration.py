"""
field_calibration.py - learn what REAL contest fields look like, fit the synthetic one to them
==============================================================================================

    python field_calibration.py results1.csv results2.csv            report + compare
    python field_calibration.py results1.csv results2.csv --fit      also re-fit field_profile.json

Input: the FanDuel contest results CSVs (the ones with every entry's lineup and the
player table with %Drafted / FPTS / Salary).  More contests = better fit; re-run
with all of them whenever you add one.

Not measured here: team stacking (the results file has no team column).  The
generator's stack mix is unchanged; to check it, compare your slate file's teams
against the lineups yourself or ask for a --slate extension.
"""

import argparse
import importlib
import os
import re
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ID_RE = re.compile(r"(?:PG|SG|SF|PF|C)\s+(.+?)\s+\((\d+-\d+)\)")


# ==================================================
# PARSING
# ==================================================

def parse_results(path):
    d = pd.read_csv(path, encoding="utf-8-sig", engine="python", on_bad_lines="skip")
    d.columns = [str(c).strip() for c in d.columns]
    need = {"Lineup", "Player", "%Drafted", "Salary"}
    if not need.issubset(d.columns):
        raise ValueError(f"{os.path.basename(path)} is not a contest results file (missing {need - set(d.columns)})")
    pl = d[["Player", "Roster Position", "%Drafted", "FPTS", "Salary"]].dropna(subset=["Player"]).copy()
    pl["id"] = pl["Player"].str.extract(r"\((\d+-\d+)\)$")[0]
    pl["name"] = pl["Player"].str.replace(r"\s*\(\d+-\d+\)$", "", regex=True)
    pl["own"] = pl["%Drafted"].astype(str).str.rstrip("%").astype(float)
    pl["fpts"] = pd.to_numeric(pl["FPTS"], errors="coerce")
    pl["salary"] = pd.to_numeric(pl["Salary"], errors="coerce")
    pl = pl.rename(columns={"Roster Position": "pos"})[["id", "name", "pos", "own", "fpts", "salary"]]
    pl = pl.drop_duplicates("id").reset_index(drop=True)
    ent = d[["Rank", "EntryId", "EntryName", "Points", "Lineup"]].dropna(subset=["Lineup"]).copy()
    ent["ids"] = [[m[1] for m in ID_RE.findall(s)] for s in ent["Lineup"].values]
    ent["user"] = ent["EntryName"].astype(str).str.replace(r"\s*\(\d+/\d+\)$", "", regex=True)
    return ent, pl


class Contest:
    """One parsed contest: real lineups as index arrays into the player table."""

    def __init__(self, path):
        self.name = os.path.basename(path)
        ent, pl = parse_results(path)
        self.pl = pl
        idx = {i: k for k, i in enumerate(pl.id)}
        ok = ent["ids"].map(lambda L: len(L) > 0 and all(i in idx for i in L))
        ent = ent[ok].reset_index(drop=True)
        n_slots = int(ent["ids"].map(len).mode()[0])
        ent = ent[ent["ids"].map(len) == n_slots].reset_index(drop=True)
        self.ent = ent
        self.n_slots = n_slots
        self.lineups = np.array([[idx[i] for i in L] for L in ent["ids"]], dtype=np.int32)
        self.sal = pl["salary"].values.astype(float)
        self.own = pl["own"].values / 100.0                       # fractions (sum ~ n_slots)
        self.points = ent["Points"].values.astype(float)


def lineup_stats(L, sal, own):
    s = sal[L].sum(axis=1)
    o = own[L].sum(axis=1) * 100
    _, cnt = np.unique(np.sort(L, axis=1), axis=0, return_counts=True)
    n = len(L)
    return dict(
        n=n, sal_mean=s.mean(), sal_ge59800=(s >= 59800).mean(), sal_lt59000=(s < 59000).mean(),
        own_mean=o.mean(), own_sd=o.std(), own_p5=np.percentile(o, 5), own_p95=np.percentile(o, 95),
        unique=len(cnt) / n, dup_share=cnt[cnt >= 2].sum() / n, top_clone=cnt.max() / n,
    )


def fmt(st):
    return (f"sal {st['sal_mean']:6.0f} (>=59.8k {st['sal_ge59800']:.2f}, <59k {st['sal_lt59000']:.3f}) | "
            f"ownSum {st['own_mean']:5.0f} sd {st['own_sd']:4.0f} [{st['own_p5']:3.0f}-{st['own_p95']:3.0f}] | "
            f"unique {st['unique']:.2f} dup {st['dup_share']:.2f} topclone {st['top_clone']:.3f}")


# ==================================================
# REAL-FIELD REPORT
# ==================================================

def real_report(c):
    ent, n = c.ent, len(c.ent)
    print(f"\n=== {c.name}: {n:,} entries, {ent['user'].nunique():,} users, {len(c.pl)} players")
    mult_users = ent.groupby("user").size()
    print(f"  entries from users with >=100 entries: {mult_users[mult_users >= 100].sum() / n:.0%}")
    print(f"  points: mean {c.points.mean():.1f} sd {c.points.std():.1f} | p90 {np.percentile(c.points, 90):.1f} "
          f"p99 {np.percentile(c.points, 99):.1f} best {c.points.max():.1f}")
    key = pd.Series([tuple(sorted(r)) for r in c.lineups.tolist()])
    mult = key.map(key.value_counts())
    b = pd.cut(mult, [0, 1, 2, 5, 20, 100, 10 ** 7], labels=["1", "2", "3-5", "6-20", "21-100", "100+"])
    print("  share of entries by lineup multiplicity:", b.value_counts(normalize=True).sort_index().round(3).to_dict())
    own_sum = c.own[c.lineups].sum(axis=1) * 100
    pct = ent["Rank"].values / n
    top = pct <= 0.001
    print(f"  ownership sum: field {own_sum.mean():.0f} | top 0.1% of finishers {own_sum[top].mean():.0f} "
          f"(chalk {'won' if own_sum[top].mean() > own_sum.mean() else 'did NOT win'} this slate)")
    print("  " + fmt(lineup_stats(c.lineups, c.sal, c.own)))


# ==================================================
# SYNTHETIC SIDE
# ==================================================

def build_pool(opt, c):
    pool = opt.PlayerPool()
    for i, r in c.pl.iterrows():
        pos = [p for p in str(r.pos).split("/") if p in ("PG", "SG", "SF", "PF", "C")] or ["SF"]
        # projection proxy: only used to decide which popular lineups get cloned most
        pool.add_player(opt.Player(r["name"], float(r.salary), float(max(r.salary / 1000 * 4.6, 5.0)),
                                   f"T{i}", "OPP", pos, minutes=25.0, spread=0.0, total=225.0))
    pool.finalize()
    return pool


def synth_stats(opt, fm, c, pool, params, F, seed=0, reps=1):
    base = getattr(opt, "_ORIGINAL_FIELD_GENERATOR", opt.FieldGenerator)
    gen = fm.make_generator(base)(params)
    S = opt.Settings()
    sts = []
    for r in range(reps):
        rng = np.random.default_rng(seed + r)
        L = gen.generate(pool, S, rng, F, own=c.own)
        sts.append(lineup_stats(L, c.sal, c.own))
    return {k: float(np.mean([s[k] for s in sts])) for k in sts[0]}


def real_sub_stats(c, F, reps=3, seed=0):
    rng = np.random.default_rng(seed)
    sts = []
    for _ in range(reps):
        sub = c.lineups[rng.choice(len(c.lineups), min(F, len(c.lineups)), replace=False)]
        sts.append(lineup_stats(sub, c.sal, c.own))
    return {k: float(np.mean([s[k] for s in sts])) for k in sts[0]}


def loss(syn, real):
    return (abs(syn["sal_mean"] - real["sal_mean"]) / 300
            + abs(syn["sal_ge59800"] - real["sal_ge59800"]) / 0.15
            + abs(syn["sal_lt59000"] - real["sal_lt59000"]) / 0.05
            + abs(syn["own_mean"] - real["own_mean"]) / (0.10 * real["own_mean"])
            + abs(syn["own_sd"] - real["own_sd"]) / (0.15 * real["own_sd"])
            + abs(syn["own_p5"] - real["own_p5"]) / (0.5 * real["own_sd"])
            + abs(syn["own_p95"] - real["own_p95"]) / (0.5 * real["own_sd"])
            + abs(syn["unique"] - real["unique"]) / 0.05
            + abs(syn["dup_share"] - real["dup_share"]) / 0.05
            + abs(syn["top_clone"] - real["top_clone"]) / 0.01)


# ==================================================
# FIT
# ==================================================

GRID = dict(
    spend_tol=[100, 200, 300, 450, 700],
    temp_lo=[0.3, 0.45, 0.6, 0.8],
    temp_hi=[1.5, 2.0, 2.6, 3.4],
    clone_share=[0.15, 0.2, 0.25, 0.3, 0.35],
    clone_pool=[200, 400, 800, 1600],
    zipf_a=[0.7, 0.9, 1.1, 1.3],
)


def fit(opt, fm, contests, pools, F, rounds=2, log=print, on_update=None):
    reals = [real_sub_stats(c, F) for c in contests]
    params = fm.load_profile()

    def total(p):
        return sum(loss(synth_stats(opt, fm, c, pool, p, F, seed=11), rl)
                   for c, pool, rl in zip(contests, pools, reals)) / len(contests)

    best = total(params)
    log(f"  start loss {best:.2f}")
    for rd in range(rounds):
        for k, vals in GRID.items():
            for v in vals:
                if v == params[k]:
                    continue
                trial = dict(params, **{k: v})
                if trial["temp_lo"] >= trial["temp_hi"]:
                    continue
                l = total(trial)
                if l < best - 1e-9:
                    best, params = l, trial
            log(f"  round {rd + 1} {k:12s} -> {params[k]}   loss {best:.2f}")
            if on_update:
                on_update(params, best)
    return params, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--engine", default="new_1")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--F", type=int, default=4000, help="field size per scenario used for the comparison")
    a = ap.parse_args()

    opt = importlib.import_module(a.engine)
    import field_model as fm
    contests = []
    for f in a.files:
        try:
            contests.append(Contest(f))
        except Exception as e:
            print(f"skipping {f}: {e}")
    if not contests:
        sys.exit("no usable results files")
    for c in contests:
        real_report(c)
    pools = [build_pool(opt, c) for c in contests]
    base_cls = getattr(opt, "_ORIGINAL_FIELD_GENERATOR", opt.FieldGenerator)

    def synth(c, pool, params, seed=0):
        gen = fm.make_generator(base_cls)(params)
        L = gen.generate(pool, opt.Settings(), np.random.default_rng(seed), a.F, own=c.own)
        return lineup_stats(L, c.sal, c.own)

    print(f"\n--- comparison at {a.F:,} lineups per scenario (what each simulated sim sees) ---")
    for c, pool in zip(contests, pools):
        real = real_sub_stats(c, a.F)
        old = lineup_stats(base_cls().generate(pool, opt.Settings(), np.random.default_rng(0), a.F, own=c.own), c.sal, c.own)
        new = synth(c, pool, fm.load_profile())
        print(f"\n{c.name}")
        print("  REAL      " + fmt(real))
        print("  OLD synth " + fmt(old) + f"   loss {loss(old, real):5.1f}")
        print("  NEW synth " + fmt(new) + f"   loss {loss(new, real):5.1f}")

    if a.fit:
        print("\nfitting (a few minutes)...")
        # the fit uses the realistic generator's own parameters
        _orig = opt.FieldGenerator
        opt.FieldGenerator = base_cls
        meta = lambda b: dict(contests=[c.name for c in contests], loss=round(b, 2),
                              fitted=time.strftime("%Y-%m-%d %H:%M"))
        params, best = fit(opt, fm, contests, pools, a.F, rounds=a.rounds,
                           on_update=lambda p, b: fm.save_profile(p, meta(b)))
        opt.FieldGenerator = _orig
        fm.save_profile(params, meta=dict(contests=[c.name for c in contests], loss=round(best, 2),
                                          fitted=time.strftime("%Y-%m-%d %H:%M")))
        print(f"\nsaved {fm.PROFILE_PATH}\n  {params}")
        for c, pool in zip(contests, pools):
            real = real_sub_stats(c, a.F)
            print(f"\n{c.name}\n  REAL      {fmt(real)}\n  FITTED    {fmt(synth(c, pool, params))}")


if __name__ == "__main__":
    main()
