"""top_lineups.py - the "Top Lineups" tab.  READ-ONLY analysis; it never changes a setting or a build.

For every average-target setting it answers three things for TONIGHT'S pool, from the stored slates (field_data/pools + field_data/real):
  1. Field average - how many players of that kind an average FIELD lineup holds tonight (sum of projected ownership of the bucket's players,
     scaled by how far the field's real count ran from that sum on the stored slates).
  2. Top vs field - how many times more (or less) of them the top-1% lineups held than the field did, on the stored slates of a similar size
     (median, with the middle half of slates as the range).
  3. Suggested input - field average x top-vs-field multiplier: the number to type into that setting.
Only slates with a similar game count are used (+/- `width` games, widened until there are at least MIN_SLATES). A bucket with too few
slates that had such players says "few data" and gets no suggestion.   CLI test:  python top_lineups.py pool.csv [games]"""
import glob
import json
import os
import sys

import numpy as np

import avg_targets as at

HERE = os.path.dirname(os.path.abspath(__file__))
MIN_SLATES = 4
MIN_COUNT = 0.05            # a slate only counts for a bucket when the bucket's expected count is at least this many players per lineup
TIERS = {"Top 1%": 0.99, "Top 5%": 0.95, "Top 10%": 0.90}
LABELS = {
    "avg_target_chalk": "Players among 5 most-owned", "avg_target_stars": "Players $9K+ (any ownership)",
    "avg_target_mid": "Players $6K-8K", "avg_target_lowown": "Players under 5% owned", "avg_target_lowown10": "Players under 10% owned",
    "avg_target_own10_low": "10%+ owned, under $7K", "avg_target_own10_high": "10%+ owned, $7K+",
    "avg_target_own20_low": "20%+ owned, under $7K", "avg_target_own20_high": "20%+ owned, $7K+",
    "avg_target_own30_low": "30%+ owned, under $7K", "avg_target_own30_high": "30%+ owned, $7K+",
}
GROUPS = [("Main settings (setup G typed averages)", ["avg_target_mid", "avg_target_lowown"]),
          ("Other averages (off in setup G)", ["avg_target_chalk", "avg_target_stars", "avg_target_lowown10"]),
          ("Ownership x salary buckets", ["avg_target_own10_low", "avg_target_own10_high", "avg_target_own20_low", "avg_target_own20_high",
                                          "avg_target_own30_low", "avg_target_own30_high"]),
          ("5-point ownership brackets (add up to 9 players)", list(at.B5_KEYS)),
          ("10-point ownership brackets (add up to 9 players)", list(at.B10_KEYS))]
_COL = dict(zip(at.CUSTOM_KEYS, at.CUSTOM_COL))
# Setup G (rebuild backtest 11/29: 51 top-1% lineups vs 37 for the old setup, 24 slates). Used when the matching setting is off.
LEADS = dict(max_highimp_players=8, min_blowout_players=1, min_own30_players=1, min_topvalue_players=3)   # nov 29 leads (unproven)
BROKEN_OWN = {"136166"}   # stored slate with broken projected ownership; left out of the rules + averages lift (as in the experiments)
SETUP_G = dict(salary_floor=59900, min_mid_players=2, max_lowown_players=1, max_exposure=0.65, avg_target_mid=2.5, avg_target_lowown=0.1)
# 11/30 clean rebuild backtest (24 slates): G 1.42x top 1% beat K (+2 popular game) 1.28x and X (+4 leads) 1.10x -> true G has these OFF
OFF_IN_G = dict(min_popgame_players=0, min_popteam_players=0, max_highimp_players=9, min_blowout_players=0, min_own30_players=0, min_topvalue_players=0,
                gap_below_best_min=0.0, gap_below_best_max=0.0,   # 12/5: GB24 gap band off in G
                disagree_drop_low=0.0, disagree_signed=False,     # 12/7: GB24+DIS disagreement filter off in G
                core_players=0, core_rest_exposure=0.0)           # 12/6: core players off in G
SUMMARY = os.path.join(HERE, "field_data", "backtest_summary.json")
# 11/30: every setup in the backtest table, as app settings (same as experiments/rules_backtest.py CFGS4).
# Applying a setup sets these and turns every other rule / typed average off. M/N/O use caps measured on the simulated field or
# tonight's candidate lineups - there is no app setting for them, so they cannot be applied.
_K = dict(SETUP_G, min_popgame_players=2)
SETUPS = {
    "A": dict(salary_floor=59700),
    "G": dict(SETUP_G),
    "K": dict(_K),
    "L": dict(SETUP_G, min_popgame_players=3),
    "X": dict(_K, max_highimp_players=8, min_blowout_players=1, min_own30_players=1, min_topvalue_players=3),
    "Y": dict(_K, max_highimp_players=8, min_blowout_players=1, min_topvalue_players=3),
    "Z": dict(_K, max_highimp_players=8, min_own30_players=1, min_topvalue_players=3),
}
NOT_APPLYABLE = {"M": "lineup ownership cap vs the simulated field", "N": "lineup ownership cap vs tonight's candidates",
                 "O": "lineup ceiling cap vs the simulated field"}
# everything a setup can turn on, at its OFF value (exposure is not a rule: setup A keeps yours)
RULES_OFF = dict(salary_floor=0, min_mid_players=0, max_lowown_players=9, avg_target_mid=0.0, avg_target_lowown=0.0,
                 max_per_team=4, min_stack=0, max_punt_players=9,
                 # 12/1: lineup selection at the values every backtest's G used (web_prefs at the 12/1 freeze)
                 portfolio_mode="hybrid", hybrid_cash_share=0.9, contest_objective="ev", max_overlap=7, portfolio_ev_weight=0.15,
                 **OFF_IN_G)     # 12/1: team cap / min stack at the values every backtest used
REGISTRY = os.path.join(HERE, "experiments", "challengers.json")


def registry():
    """12/1: experiments/challengers.json - every setup the nightly backtest runs, with how to use it in a build."""
    try:
        with open(REGISTRY, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}
_CACHE = {}


def _flags(sal, own, split=7000.0, star=9000.0):
    return np.column_stack([at.bucket_flags(sal, own, split, star), at.extra_flags(sal, own)])    # columns follow at.NAMES (minus cheapest salary)


def _slate_stats(root, tier, split, star):
    files = sorted(glob.glob(os.path.join(root, "field_data", "pools", "*.npz")))
    reals = glob.glob(os.path.join(root, "field_data", "real", "*.npy"))
    stamp = (len(files), max((os.path.getmtime(f) for f in files), default=0), len(reals),
             max((os.path.getmtime(f) for f in reals), default=0), tier, split, star)
    hit = _CACHE.get(root)
    if hit and hit[0] == stamp:
        return hit[1]
    q = TIERS.get(tier, 0.99)
    out = []
    for f in files:
        sid = os.path.basename(f)[:-4]
        rp = os.path.join(root, "field_data", "real", sid + ".npy")
        if not os.path.exists(rp):
            continue
        try:
            z = np.load(f, allow_pickle=False)
            sal, own, act, game = (np.asarray(z[k], float) for k in ("sal", "own", "act", "game"))
            cap = float(z["cap"]) if "cap" in z.files else 60000.0
            real = np.load(rp).astype(int)
        except Exception:
            continue
        if real.ndim != 2 or len(real) < 1000:
            continue
        M = _flags(sal, own, split, star).astype(np.float32)
        sc = act[real].sum(1)
        top = sc >= np.quantile(sc, q)
        idx = np.random.default_rng(0).choice(len(real), min(len(real), 20000), replace=False)
        ismid, islow = ((sal > 6000) & (sal < 8000)).astype(np.int16), (own < 0.05).astype(np.int16)
        lead = _lead_flags(root, sid, sal, own, np.asarray(z["proj"], float), z["team"].astype(int), game.astype(int))
        pgame = int(np.argmax(np.bincount(game.astype(int), weights=own)))
        ispop = (game.astype(int) == pgame).astype(np.int16)
        trait = lambda L: np.column_stack([cap - sal[L].sum(1), ismid[L].sum(1), islow[L].sum(1), ispop[L].sum(1)]
                                          + [lead[k][L].sum(1) for k in ("imp", "blow", "own30", "tv")]).astype(np.float32)
        # columns: left $, $6K-8K, under 5%, popular game, above-avg implied team, 10+ spread game, 30%+ owned, top-10 value
        out.append(dict(sid=sid, ng=int(len(np.unique(game))), sig=own @ M, has=M.any(0),
                        fld=M[real[idx]].sum(1).mean(0), top=M[real[top]].sum(1).mean(0),
                        tr_fld=trait(real[idx]), tr_top=trait(real[top]),
                        tr_non=trait(real[np.random.default_rng(1).choice(np.flatnonzero(~top), min(int((~top).sum()), 8000), replace=False)]),
                        n_non=int((~top).sum())))
    _CACHE[root] = (stamp, out)
    return out


def _lead_flags(root, sid, sal, own, proj, team, game):
    """Per-player flags for the 11/29 leads (pre-slate only): team implied total above the slate average, game spread 10+
    (Vegas from the archived slate.csv), projected 30%+ owned, slate's top-10 projected value (pts per $1K, projected 15+)."""
    n = len(sal); out = dict(imp=np.zeros(n, bool), blow=np.zeros(n, bool), own30=own >= 0.30)
    val = np.where(proj >= 15, proj / np.maximum(sal, 1) * 1000, -1); tv = np.zeros(n, bool); tv[np.argsort(-val)[:10]] = True
    out["tv"] = tv & (val > 0)
    try:
        import sys
        ex = os.path.join(root, "experiments")
        if ex not in sys.path: sys.path.insert(0, ex)
        import idea_features as IF
        X = IF.load(sid)
        def fill(a, grp):
            a = a.copy()
            for g in np.unique(grp):
                m = grp == g
                if np.isnan(a[m]).any() and np.isfinite(a[m]).any(): a[m & np.isnan(a)] = np.nanmedian(a[m])
            a[np.isnan(a)] = np.nanmedian(a) if np.isfinite(a).any() else 0.0
            return a
        imp, spr = fill(X["implied"], team), fill(X["spread"], team)
        avg_imp = np.mean([imp[team == t].mean() for t in np.unique(team)])
        out["imp"], out["blow"] = imp > avg_imp, np.abs(spr) >= 10
    except Exception:
        pass
    return out


def _pick(stats, n_games, width):
    w = int(width)
    while True:
        use = [s for s in stats if abs(s["ng"] - n_games) <= w]
        if len(use) >= MIN_SLATES or w > 12:
            return use, w
        w += 1


def _setup_rows(use, rules):
    """Per-lineup rules of the setup: share of field vs top lineups meeting each one, on the similar-size stored slates.
    Lift = top share / field share per slate; median with the middle half of slates as the range; 'all' = pooled over those slates."""
    left, mmid, mlow = rules["max_left"], rules["min_mid"], rules["max_low"]
    tests = [(f"Salary left ${left:,.0f} or less (floor {60000 - left:,.0f})", lambda T: T[:, 0] <= left),
             (f"{mmid}+ players $6K-8K in every lineup", lambda T: T[:, 1] >= mmid),
             (f"At most {mlow} player{'s' if mlow != 1 else ''} under 5% owned", lambda T: T[:, 2] <= mlow)]
    mpop = int(rules.get("min_pop", 2) or 2)
    tests.append(("All three rules together", lambda T: tests[0][1](T) & tests[1][1](T) & tests[2][1](T)))
    tests.append((f"{mpop}+ players from the most popular game", lambda T: T[:, 3] >= mpop))
    tests.append((f"All three + {mpop}+ from the most popular game", lambda T: tests[3][1](T) & (T[:, 3] >= mpop)))
    tests.append(("Lead: at most 8 from above-average implied teams", lambda T: T[:, 4] <= 8))
    tests.append(("Lead: 1+ from a 10+ spread game (if any)", lambda T: (T[:, 5] >= 1) | (T[:, 5].max() == 0)))
    tests.append(("Lead: 1+ player projected 30%+ owned", lambda T: T[:, 6] >= 1))
    tests.append(("Lead: 3+ top-10 value plays", lambda T: T[:, 7] >= 3))
    rows = []
    for label, fn in tests:
        fs = np.array([fn(s["tr_fld"]).mean() for s in use]); ts = np.array([fn(s["tr_top"]).mean() for s in use])
        ok = fs > 0
        m = ts[ok] / fs[ok]
        rows.append(dict(label=label, field=float(fs.mean()), top=float(ts.mean()), n=int(ok.sum()),
                         mult=float(np.median(m)) if len(m) else None, lo=float(np.percentile(m, 25)) if len(m) else None,
                         hi=float(np.percentile(m, 75)) if len(m) else None, helped=int((m > 1).sum()),
                         all=float(ts.mean() / fs.mean()) if fs.mean() > 0 else None))
    return rows


def _tilt(X, w0, tv, ess_min=300.0):
    """Exponential tilt of weights w0 so the weighted means of X hit tv (same method as experiments/slate_size_targets.py)."""
    fa = w0 @ X; sd = np.sqrt(w0 @ (X - fa) ** 2) + 1e-9; Z = (X - fa) / sd; tz = (np.asarray(tv) - fa) / sd
    def state(th):
        a = Z @ th; a -= a.max(); w = w0 * np.exp(a); w /= w.sum(); m = w @ Z; return w, m, m - tz
    th = np.zeros(X.shape[1]); w, m, g = state(th)
    for _ in range(50):
        gn = np.abs(g).max()
        if gn < 1e-5: break
        C = (Z * w[:, None]).T @ Z - np.outer(m, m) + 1e-9 * np.eye(len(tv))
        try: step = np.linalg.solve(C, g)
        except np.linalg.LinAlgError: return None
        t = 1.0
        for _h in range(10):
            w2, m2, g2 = state(th - t * step)
            if np.abs(g2).max() < gn: break
            t *= 0.5
        th = th - t * step; w, m, g = w2, m2, g2
        if np.abs(th).max() > 40: return None
    if np.abs(g).max() > 1e-3 or 1.0 / (w ** 2).sum() < ess_min: return None
    return w


def _avg_lift(s, rules, amid, alow):
    """Lift of 'rules + typed averages' on one stored slate: keep field lineups meeting the rules, re-weight them so their
    average $6K-8K / under-5% counts equal the typed numbers, then top share / field top share."""
    T = np.vstack([s["tr_top"], s["tr_non"]]); nt = len(s["tr_top"])
    w = np.concatenate([np.ones(nt), np.full(len(s["tr_non"]), s["n_non"] / max(len(s["tr_non"]), 1))]); base = w[:nt].sum() / w.sum()
    ok = (T[:, 0] <= rules["max_left"]) & (T[:, 1] >= rules["min_mid"]) & (T[:, 2] <= rules["max_low"])
    if rules.get("use_pop"): ok &= T[:, 3] >= int(rules.get("min_pop", 2))
    if rules.get("use_leads"):
        ok &= (T[:, 4] <= 8) & (T[:, 6] >= 1) & (T[:, 7] >= 3)
        if T[:, 5].max() > 0: ok &= T[:, 5] >= 1
    w0 = w * ok
    if w0.sum() <= 0 or base <= 0: return None
    w0 = w0 / w0.sum()
    tg = {1: amid, 2: alow}; cols = [c for c, v in tg.items() if v and v > 0]
    wt = w0
    if cols:
        X = T[:, cols].astype(float); cur = w0 @ X; tv = np.array([tg[c] for c in cols])
        keep = (w0 @ (X - cur) ** 2) > 1e-6
        if keep.any():
            for f in (1.0, 0.75, 0.5, 0.25):
                r = _tilt(X[:, keep], w0, (cur + f * (tv - cur))[keep])
                if r is not None: wt = r; break
    return float(wt[:nt].sum() / base)


def _gm(v):
    v = np.array([x for x in v if x is not None], float)
    return float(np.exp(np.log(np.maximum(v, .05)).mean())) if len(v) else None


def compute(root, sal, own, n_games, width=1, tier="Top 1%", split=7000.0, star=9000.0, rules=None):
    sal = np.asarray(sal, float)
    own = np.asarray(own, float)
    stats = _slate_stats(root, tier, split, star)
    if not stats:
        return dict(ok=False, message="No stored slates in field_data to learn from.")
    use, w = _pick(stats, int(n_games), width)
    if not use:
        return dict(ok=False, message="No stored slates of a similar size.")
    F = _flags(sal, own, split, star)
    sig_t = own @ F.astype(float)
    rows = {}
    for key, col in _COL.items():
        if key == "avg_target_cheap":
            continue
        members = int(F[:, col].sum())
        r = dict(key=key, label=LABELS.get(key) or at.NAMES[col], members=members, field=None, mult=None, lo=None, hi=None, n=0,
                 suggested=None, slo=None, shi=None, note="")
        vals = [(s["fld"][col] / s["sig"][col], s["top"][col] / s["fld"][col]) for s in use
                if s["has"][col] and s["sig"][col] >= MIN_COUNT and s["fld"][col] >= MIN_COUNT]
        r["n"] = len(vals)
        if members == 0:
            r["note"] = "no players in tonight's pool"
        elif len(vals) < MIN_SLATES:
            r["note"] = f"few data ({len(vals)} slates)"
            r["field"] = float(sig_t[col])
        else:
            bias = float(np.median([v[0] for v in vals]))
            m = np.array([v[1] for v in vals])
            fld = float(sig_t[col] * bias)
            r.update(field=fld, mult=float(np.median(m)), lo=float(np.percentile(m, 25)), hi=float(np.percentile(m, 75)))
            r["suggested"] = min(fld * r["mult"], float(members), 9.0)
            r["slo"], r["shi"] = min(fld * r["lo"], 9.0), min(fld * r["hi"], 9.0)
        rows[key] = r
    groups = []
    for gname, keys in GROUPS:
        gr = [rows[k] for k in keys if k in rows]
        info = dict(name=gname, rows=gr, total=None)
        if "add up to 9" in gname:
            vals = [(r["suggested"] if r["suggested"] is not None else (r["field"] or 0.0)) for r in gr]
            tot = float(sum(vals))
            info["total"] = tot
            if tot > 0:
                for r, v in zip(gr, vals):
                    r["scaled"] = v * 9.0 / tot if (r["members"] or 0) > 0 else 0.0
        groups.append(info)
    rules = rules or dict(max_left=60000 - SETUP_G["salary_floor"], min_mid=SETUP_G["min_mid_players"], max_low=SETUP_G["max_lowown_players"])
    setup = dict(rules=rules, similar=_setup_rows(use, rules), every=_setup_rows(stats, rules), n_all=len(stats))
    amid, alow = float(rules.get("avg_mid", 0) or 0), float(rules.get("avg_low", 0) or 0)
    def comb(group):
        v = [_avg_lift(s, rules, amid, alow) for s in group if s["sid"] not in BROKEN_OWN]; ok = [x for x in v if x is not None]
        return dict(mult=_gm(ok), helped=int(sum(x > 1 for x in ok)), n=len(ok), worst=min(ok) if ok else None)
    setup["avg"] = dict(amid=amid, alow=alow, similar=comb(use), every=comb(stats))
    r0 = dict(rules); rules = dict(rules, use_pop=True)
    setup["avg_pop"] = dict(amid=amid, alow=alow, min_pop=int(rules.get("min_pop", 2)), similar=comb(use), every=comb(stats))
    rules = dict(r0, use_pop=True, use_leads=True)
    setup["avg_leads"] = dict(amid=amid, alow=alow, min_pop=int(rules.get("min_pop", 2)), similar=comb(use), every=comb(stats))
    rules = r0
    return dict(ok=True, n_games=int(n_games), width=w, tier=tier, slates=[s["sid"] for s in use],
                sizes=sorted({s["ng"] for s in use}), groups=groups, setup=setup)


def api(app, q):
    """Called by the web app: tonight's pool (build results, else preview) -> table."""
    pool = app.results.pool if getattr(app, "results", None) else getattr(app, "preview", None)
    if pool is None:
        return dict(ok=False, message="Load a slate first - there is no pool yet.")
    players = pool.all_players()
    sal = [float(p.salary) for p in players]
    own = [float(p.ownership or 0.0) for p in players]
    try:
        ng = int(len(np.unique(np.asarray(pool.game_idx))))
    except Exception:
        ng = 0
    g = q.get("games", [""])[0]
    n_games = int(g) if str(g).isdigit() and int(g) > 0 else ng
    try:
        width = max(0, int(q.get("width", ["1"])[0]))
    except Exception:
        width = 1
    tier = q.get("tier", ["Top 1%"])[0]
    s = app.settings
    fl, mm, ml = int(getattr(s, "salary_floor", 0) or 0), int(getattr(s, "min_mid_players", 0) or 0), int(getattr(s, "max_lowown_players", 9) if getattr(s, "max_lowown_players", 9) is not None else 9)
    rules = dict(max_left=60000 - (fl if fl > 0 else SETUP_G["salary_floor"]), min_mid=mm if mm > 0 else SETUP_G["min_mid_players"],
                 max_low=ml if ml < 9 else SETUP_G["max_lowown_players"])
    am, al = float(getattr(s, "avg_target_mid", 0) or 0), float(getattr(s, "avg_target_lowown", 0) or 0)
    rules["avg_mid"] = am if am > 0 else SETUP_G["avg_target_mid"]; rules["avg_low"] = al if al > 0 else SETUP_G["avg_target_lowown"]
    mp = int(getattr(s, "min_popgame_players", 0) or 0); rules["min_pop"] = mp if mp > 0 else 2
    res = compute(HERE, sal, own, n_games, width, tier if tier in TIERS else "Top 1%",
                  float(getattr(s, "own_split", 7000) or 7000), float(getattr(s, "star_salary", 9000) or 9000), rules)
    def _same(a, b):
        try:
            return a is not None and abs(float(a) - float(b)) < 1e-6
        except (TypeError, ValueError):
            return a is not None and str(a) == str(b)
    other_avgs = [k for k, v in vars(s).items() if k.startswith("avg_target_") and k not in RULES_OFF and isinstance(v, (int, float))
                  and not isinstance(v, bool) and k not in ("avg_target_tol", "avg_target_proj_tol", "avg_target_games")]
    res["setups"] = {}
    for key, on in SETUPS.items():
        ap = dict(RULES_OFF, avg_target_tol=0.05, avg_target_mode="off", max_teams=0)
        ap.update({k: 0.0 for k in other_avgs})          # every other typed average off, as in the backtest
        ap.update(on)
        rows = [dict(key=k, g=v, now=getattr(s, k, None), off=k not in on, match=_same(getattr(s, k, None), v))
                for k, v in ap.items() if k in RULES_OFF or k == "max_exposure"]
        on_now = [k for k in other_avgs if not _same(getattr(s, k, 0) or 0, 0)]
        res["setups"][key] = dict(apply=ap, rows=rows, other_on=on_now)
    na = dict(NOT_APPLYABLE)
    for x in registry().get("setups", []):          # 12/1: every challenger that can be used in a build joins the dropdown
        app_ = x.get("app") or {}
        if x.get("status") == "dropped":
            continue
        if not app_.get("ready") or not app_.get("settings"):
            na.setdefault(x["key"], app_.get("why_not") or "not usable in a build yet")
            continue
        if x["key"] in res["setups"] and not app_.get("minexp"):
            continue
        ap = dict(RULES_OFF, avg_target_tol=0.05, avg_target_mode="off", max_teams=0)
        ap.update({k: 0.0 for k in other_avgs}); ap.update(app_["settings"])
        rows = [dict(key=k, g=v, now=getattr(s, k, None), off=k not in app_["settings"], match=_same(getattr(s, k, None), v))
                for k, v in ap.items() if k in RULES_OFF or k == "max_exposure"]
        res["setups"][x["key"]] = dict(apply=ap, rows=rows, other_on=[k for k in other_avgs if not _same(getattr(s, k, 0) or 0, 0)],
                                       minexp=app_.get("minexp"))
    res["not_applyable"] = na
    res["apply"] = res["setups"]["G"]["apply"]            # kept for older pages
    try:
        with open(SUMMARY, encoding="utf-8") as f:
            res["backtest"] = json.load(f)
    except Exception:
        res["backtest"] = None
    res["minexp_combos"] = minexp_combos()
    res["minexp_combo"] = (getattr(app, "prefs", {}) or {}).get("minexp_combo") or ""
    res["pool_games"] = ng
    res["pool_players"] = len(players)
    try:   # 12/1: newest results.csv in the archive = when these tables last learned from new results
        import glob
        fs = glob.glob(os.path.join(HERE, "slate_archive", "*", "results.csv"))
        res["as_of"] = max(os.path.getmtime(f) for f in fs) if fs else None
        res["n_results"] = len(fs)
    except Exception:
        res["as_of"] = None
    return res


# 11/30: setup G + L25 + S35 (rebuild backtest, 2 seeds: 1.30x vs G 1.21x, +7 top-1% hits, not significant).
#   L25: top-3 projected ceiling among players projected under 15% owned -> min exposure 25%
#   S35: top-3 ceiling per $1K salary                                    -> min exposure 35%
MINEXP_RULES = [dict(key="L25", label="Top-3 ceiling under 15% owned", pct=0.25, maxown=0.15, by="ceiling"),
                dict(key="S35", label="Top-3 ceiling per $1K", pct=0.35, maxown=None, by="ceilsal")]


# 12/1: every player-minimum combo graded in round 7, as app rules (same definitions as experiments/rules_backtest.py).
# skiplow = never pick a player projected under 5% owned. "h" (hold the under-5% limits) picks the same players as the plain
# rule; in the app the build's own under-5% rules decide whether a minimum can be met.
def _r(key, label, by, pct, top=3, maxown=None, skiplow=False, group=None):
    return dict(key=key, label=label, by=by, pct=pct, top=top, maxown=maxown, skiplow=skiplow, group=group)
_RL = {"L15": _r("L15", "Top-3 ceiling under 15% owned", "ceiling", 0.15, maxown=0.15),
       "L25": _r("L25", "Top-3 ceiling under 15% owned", "ceiling", 0.25, maxown=0.15),
       "L35": _r("L35", "Top-3 ceiling under 15% owned", "ceiling", 0.35, maxown=0.15),
       "L25t2": _r("L25", "Top-2 ceiling under 15% owned", "ceiling", 0.25, top=2, maxown=0.15),
       "L25t5": _r("L25", "Top-5 ceiling under 15% owned", "ceiling", 0.25, top=5, maxown=0.15),
       "L25o10": _r("L25", "Top-3 ceiling under 10% owned", "ceiling", 0.25, maxown=0.10),
       "L25o20": _r("L25", "Top-3 ceiling under 20% owned", "ceiling", 0.25, maxown=0.20),
       "S35": _r("S35", "Top-3 ceiling per $1K", "ceilsal", 0.35),
       "S35h": _r("S35", "Top-3 ceiling per $1K", "ceilsal", 0.35),
       "S35x": _r("S35", "Top-3 ceiling per $1K, skip under-5% owned", "ceilsal", 0.35, skiplow=True),
       "S25x": _r("S25", "Top-3 ceiling per $1K, skip under-5% owned", "ceilsal", 0.25, skiplow=True),
       "S45x": _r("S45", "Top-3 ceiling per $1K, skip under-5% owned", "ceilsal", 0.45, skiplow=True),
       "S35xt2": _r("S35", "Top-2 ceiling per $1K, skip under-5% owned", "ceilsal", 0.35, top=2, skiplow=True),
       "S35xt5": _r("S35", "Top-5 ceiling per $1K, skip under-5% owned", "ceilsal", 0.35, top=5, skiplow=True),
       "MG20": _r("MG20", "$6K-8K top-3 GPP probability", "gpp", 0.20, group="mid")}
MINEXP_COMBOS = {k: [_RL[k]] for k in _RL}
for _c in ("L25+S35", "L25+S35x", "L25+S35h", "L15+S25x", "L35+S35x", "L25+S45x", "L25+S35x+MG20"):
    MINEXP_COMBOS[_c] = [_RL[x] for x in _c.split("+")]
DEFAULT_COMBO = "L25+S35"


def _registry_combos():
    """Minimum combos defined only in the registry (new challengers): app.minexp_rules = list of rule dicts like _RL's."""
    for x in registry().get("setups", []):
        mr = (x.get("app") or {}).get("minexp_rules")
        if mr and x["key"] not in MINEXP_COMBOS:
            MINEXP_COMBOS[x["key"]] = [_r(**r) for r in mr]


def minexp_combos():
    """Combos that held up in round 7: ahead of G on the picking seeds AND not behind on the held-out seeds. Best first.
    Recomputed from field_data/backtest_summary.json, so a new backtest round updates the list."""
    try:
        with open(SUMMARY, encoding="utf-8") as f:
            B = json.load(f)
    except Exception:
        B = {}
    _registry_combos()
    rows = {r["key"]: r for r in (B.get("rows") or []) if r.get("group") == "r7" and r.get("held") and r.get("pick")}
    out = []
    for k, rules in MINEXP_COMBOS.items():
        r = rows.get(k)
        if not r or r["pick"]["vs_g"] is None or r["held"]["vs_g"] is None:
            continue
        if True:   # 12/1: every combo is listed, ranked by best-30 lift vs G (the measure aimed at winning)
            b = r.get("b30") or {}
            up = (b.get("vs_g") or 0) >= 0 and not str(b.get("verdict", "")).startswith("worse")
            out.append(dict(key=k, desc=r.get("desc", k), held=round(b.get("vs_g") or 0, 3), pick=r["pick"]["vs_g"], lift=b.get("lift"),
                            noise=None, held_up=up, fwd=(r.get("fwd_b30") or {}).get("vs_g"), b30=True, chance=b.get("chance"),
                            verdict=b.get("verdict", "not graded"),
                            rules=[f"{x['key']} {x['label']} {int(round(100 * x['pct']))}%" for x in rules]))
    out.sort(key=lambda x: -(x.get("chance") or 0))
    if not out:
        out = [dict(key=DEFAULT_COMBO, desc="G + L25 + S35", held=None, pick=None, lift=None, noise=None, verdict="not graded",
                    rules=[f"{x['key']} {x['label']} {int(round(100 * x['pct']))}%" for x in MINEXP_COMBOS[DEFAULT_COMBO]])]
    return out


def minexp_picks(pool, combo=None, opt=None):
    """The players a minimum combo picks from a BUILT pool (ceilings exist only after a build). Same pick as the backtest."""
    rules = MINEXP_COMBOS.get(combo or DEFAULT_COMBO) or MINEXP_COMBOS[DEFAULT_COMBO]
    pl = [p for p in pool.all_players() if float(p.projection or 0) > 0]
    out = {}
    for r in rules:
        if r["by"] in ("ceiling", "ceilsal"):
            cand = [p for p in pl if float(getattr(p, "ceiling", 0) or 0) > 0]
        else:
            cand = [p for p in pl if float(getattr(p, "gpp_probability", 0) or 0) > 0]
        if r["maxown"] is not None:
            cand = [p for p in cand if float(p.ownership or 0) < r["maxown"]]
        if r["skiplow"]:
            cand = [p for p in cand if float(p.ownership or 0) >= 0.05] if opt is None else [p for p in cand if not opt._is_lowown(p)]
        if r["group"] == "mid":
            cand = [p for p in cand if 6000 <= float(p.salary) <= 8000] if opt is None else [p for p in cand if opt._is_mid(p)]
        key = {"ceiling": lambda p: float(p.ceiling), "ceilsal": lambda p: float(p.ceiling) / max(float(p.salary), 1.0),
               "gpp": lambda p: float(getattr(p, "gpp_probability", 0) or 0)}[r["by"]]
        for p in sorted(cand, key=key, reverse=True)[:int(r["top"])]:
            o = out.setdefault(p.name, dict(name=p.name, team=p.team, salary=int(p.salary), proj=round(float(p.projection), 1),
                                            ceiling=round(float(p.ceiling), 1), own=round(100 * float(p.ownership or 0), 1),
                                            ceil_per_k=round(1000 * float(p.ceiling) / max(float(p.salary), 1.0), 2), pct=0.0, rules=[]))
            o["pct"] = max(o["pct"], r["pct"]); o["rules"].append(r["key"])
    return list(out.values())


def minexp_api(app, d):
    """action=show: picks from the last build + their exposure in it. action=set: write them as player minimums (keeps any
    max you typed; raises it to the minimum if lower). action=clear: remove the minimums this button set."""
    action = str(d.get("action") or "show")
    s = app.settings
    prev = list((getattr(app, "prefs", {}) or {}).get("minexp_names") or [])
    if action == "clear":
        n = 0
        for nm in prev:
            lim = s.player_limits.get(nm)
            if lim:
                if lim[1] is None:
                    s.player_limits.pop(nm, None)
                else:
                    s.player_limits[nm] = [0.0, lim[1]]
                n += 1
        app.prefs["minexp_names"] = []
        app.save_prefs()
        return dict(ok=True, message=f"Removed {n} minimum(s) set by this button.", picks=[])
    res = getattr(app, "results", None)
    pool = getattr(res, "pool", None) if res is not None else None
    if pool is None:
        return dict(ok=False, message="Run a build first - ceilings only exist after a build.")
    combo = str(d.get("combo") or "") or (getattr(app, "prefs", {}) or {}).get("minexp_combo") or DEFAULT_COMBO
    if combo not in MINEXP_COMBOS:
        combo = DEFAULT_COMBO
    picks = minexp_picks(pool, combo, getattr(app, "opt", None))
    if not picks:
        return dict(ok=False, message="The last build has no ceilings - run a build first.")
    lus = [list(lu) for lu in (getattr(res, "lineups", None) or [])]
    pl = pool.all_players()
    cnt = {}
    for lu in lus:
        for i in lu:
            cnt[pl[i].name] = cnt.get(pl[i].name, 0) + 1
    for p in picks:
        p["exp_last"] = round(100.0 * cnt.get(p["name"], 0) / max(len(lus), 1), 0)
        lim = s.player_limits.get(p["name"])
        p["min_now"] = round(100 * float(lim[0] or 0), 0) if lim else 0
    if action == "set":
        for nm in prev:                         # yesterday's picks that are not picked tonight: drop their minimum
            if nm not in {p["name"] for p in picks} and s.player_limits.get(nm):
                lim = s.player_limits[nm]
                if lim[1] is None:
                    s.player_limits.pop(nm, None)
                else:
                    s.player_limits[nm] = [0.0, lim[1]]
        for p in picks:
            lim = s.player_limits.get(p["name"]) or [0.0, None]
            mx = lim[1] if len(lim) > 1 else None
            if mx is not None and float(mx) < p["pct"]:
                mx = p["pct"]
            s.player_limits[p["name"]] = [float(p["pct"]), mx]
            p["min_now"] = round(100 * p["pct"], 0)
        app.prefs["minexp_names"] = [p["name"] for p in picks]
        app.prefs["minexp_combo"] = combo
        app.save_prefs()
        return dict(ok=True, message=f"Set {len(picks)} {combo} player minimums. Rebuild to use them.", picks=picks, combo=combo)
    return dict(ok=True, message=f"{combo} picks from your last build (not set yet).", picks=picks, combo=combo)


if __name__ == "__main__":
    import time
    import pandas as pd
    P = pd.read_csv(sys.argv[1])
    t0 = time.time()
    r = compute(HERE, P.salary.values, P.ownership.values, int(sys.argv[2]) if len(sys.argv) > 2 else 5)
    print(f"{time.time() - t0:.1f}s")
    if not r["ok"]:
        print(r["message"]); sys.exit()
    print(f"{r['tier']}, {r['n_games']}-game pool, using {len(r['slates'])} slates of {r['sizes']} games\n")
    f = lambda x, d=2: "-" if x is None else f"{x:.{d}f}"
    for g in r["groups"]:
        print(g["name"] + (f"   (suggestions total {g['total']:.1f})" if g["total"] else ""))
        for x in g["rows"]:
            if x["members"] == 0 and "bracket" in g["name"]:
                continue
            sc = f"  scaled {x['scaled']:.2f}" if x.get("scaled") is not None and x["members"] else ""
            print(f"  {x['label']:<34} pool {x['members']:>3}  field {f(x['field']):>5}  x{f(x['mult']):>5} ({f(x['lo'])}-{f(x['hi'])})  n={x['n']:<2} -> input {f(x['suggested']):>5}{sc}  {x['note']}")
