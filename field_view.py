"""field_view.py - the "Field" tab: a look at the SIMULATED CONTEST FIELD (everyone else's lineups) for tonight's pool.
READ-ONLY for builds: it never changes a setting or a build. It draws one field with the same fitted field model the builds use
(field_engine.LearnerFieldGenerator, ownership-corrected) and summarises it:
  - player exposure in the sim field vs projected ownership
  - duplicates (unique share, lineups copied 2-5 / 6-20 / 21+ times, the most-copied lineups)
  - lineup total ownership, salary left, team stacks, players from the most popular game
  - how much of the field already meets your per-lineup rules (floor, $6K-8K, under-5%, popular game)
Note: the field is 20,000 lineups; the real contest can be ~94,000 - shares carry over, raw copy counts scale ~x4.7."""
import time
import numpy as np

_LAST = {}


def _pool(app):
    if getattr(app, "results", None) is not None and getattr(app.results, "pool", None) is not None:
        return app.results.pool, "last build"
    pv = getattr(app, "preview", None)
    return (pv, "slate preview") if pv is not None else (None, "")


def _mine(app, pool):
    """Your last build's lineups as player-index rows (same order as pool.all_players()), when that build is this pool."""
    res = getattr(app, "results", None)
    if res is None or getattr(res, "pool", None) is not pool or not getattr(res, "lineups", None):
        return None
    try:     # 12/1: after a late swap, "yours" = the lineups you actually hold now
        import portfolio
        cur = portfolio.mine_idx(app, pool)
        if cur is not None and len(cur):
            return cur
    except Exception:
        pass
    try:
        return np.array([list(lu) for lu in res.lineups], int)
    except Exception:
        return None


def _why(app, pool, players):
    """12/1: why you hold (or skip) each player - so the Field tab's biggest bets explain themselves."""
    s = app.settings
    lim = getattr(s, "player_limits", {}) or {}
    tagged = set((getattr(app, "prefs", {}) or {}).get("minexp_names") or [])
    picks = {}
    try:
        import top_lineups as TL
        picks = {p["name"]: p["rules"] for p in TL.minexp_picks(pool, (getattr(app, "prefs", {}) or {}).get("minexp_combo"), getattr(app, "opt", None))}
    except Exception:
        pass
    try:
        from nba_news import name_key as nk
    except Exception:
        nk = lambda x: str(x).lower().strip()
    over = {nk(k): float(v) for k, v in (getattr(s, "news_overrides", {}) or {}).items()}
    for p in players:
        w = []
        v = lim.get(p["name"]) or [0.0, None]
        mn = float(v[0] or 0); mx = v[1] if len(v) > 1 else None
        if mn > 0:
            r = picks.get(p["name"]) if p["name"] in tagged else None
            w.append(("min %d%%" % round(100 * mn)) + (" (" + "+".join(r) + " pick)" if r else " (yours)"))
        if mx is not None:
            w.append("max %d%%" % round(100 * float(mx)))
        o = over.get(nk(p["name"]))
        if o is not None:
            w.append("news override: %d%% to play" % round(100 * o))
        p["why"] = w or ["optimizer"]


def run(app, F=20000, seed=None, auto=False):
    pool, src = _pool(app)
    if pool is None:
        return dict(ok=False, message="Load a slate or run a build first - there is no pool yet.")
    import field_engine
    s = app.settings
    t0 = time.time()
    rng = np.random.default_rng(seed if seed is not None else int(time.time()))
    idx = field_engine.LearnerFieldGenerator().generate(pool, s, rng, int(F), log=None).astype(int)
    mine = _mine(app, pool)
    res = summarize(pool, s, idx, mine=mine)
    if mine is not None:                       # 12/1: the same shape numbers for YOUR lineups
        y = summarize(pool, s, mine)
        res["yours"] = dict(n=y["n"], shape=y["shape"], dup=y["dup"])
    if mine is not None:
        _why(app, pool, res["players"])
    ent = int(getattr(s, "contest_entries", 0) or 0)
    res["contest_entries"] = ent
    res["scale"] = round(ent / float(F), 2) if ent else None
    res.update(ok=True, source=src, secs=round(time.time() - t0, 1), when=time.strftime("%I:%M %p"), auto=bool(auto))
    _LAST["res"] = res
    return res


def last():
    return _LAST.get("res") or dict(ok=False, message="No simulated field yet - press Simulate field.")


def summarize(pool, s, idx, mine=None):
    pl = pool.all_players()
    n, ns = idx.shape
    sal = np.array([p.salary for p in pl], float); own = np.array([float(p.ownership or 0) for p in pl])
    proj = np.array([p.projection for p in pl], float)
    team = np.asarray(pool.team_idx).astype(int); game = np.asarray(pool.game_idx).astype(int)
    names = [p.name for p in pl]; tnames = list(getattr(pool, "team_names", []))
    cap = float(getattr(s, "salary_cap", 60000) or 60000)
    # exposures
    expo = np.bincount(idx.ravel(), minlength=len(pl)) / n
    ye = np.bincount(mine.ravel(), minlength=len(pl)) / len(mine) if mine is not None and len(mine) else None
    order = np.argsort(-np.maximum(np.maximum(expo, own), ye if ye is not None else 0))
    players = [dict(name=names[i], team=tnames[team[i]] if team[i] < len(tnames) else "", salary=int(sal[i]), proj=round(float(proj[i]), 1),
                    own=round(100 * own[i], 1), sim=round(100 * expo[i], 1), diff=round(100 * (expo[i] - own[i]), 1),
                    yours=None if ye is None else round(100 * ye[i], 1))
               for i in order if expo[i] >= 0.005 or own[i] >= 0.01 or (ye is not None and ye[i] > 0)][:80]
    # duplicates
    key = np.sort(idx, axis=1)
    uq, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    mult = cnt[np.ravel(inv)]
    dup = dict(unique=float((mult == 1).mean()), c2_5=float(((mult >= 2) & (mult <= 5)).mean()),
               c6_20=float(((mult >= 6) & (mult <= 20)).mean()), c21=float((mult >= 21).mean()), distinct=int(len(uq)))
    top = np.argsort(-cnt)[:15]
    tops = []
    for j in top:
        lu = uq[j]
        tops.append(dict(copies=int(cnt[j]), share=round(100 * cnt[j] / n, 2), salary=int(sal[lu].sum()), proj=round(float(proj[lu].sum()), 1),
                         own=round(100 * float(own[lu].sum()), 0), players=" / ".join(names[i] for i in sorted(lu, key=lambda i: -sal[i]))))
    # shape
    tot_own = own[idx].sum(1) * 100; left = cap - sal[idx].sum(1)
    r_ = np.repeat(np.arange(n), ns)
    tc = np.zeros((n, team.max() + 1), np.int16); np.add.at(tc, (r_, team[idx].ravel()), 1)
    mx = tc.max(1)
    gown = np.bincount(game, weights=own); pg = int(np.argmax(gown))
    pg_teams = sorted({tnames[t] for t in np.unique(team[game == pg]) if t < len(tnames)})
    popc = (game[idx] == pg).sum(1)
    mid = ((sal > 6000) & (sal < 8000))[idx].sum(1); low = (own < 0.05)[idx].sum(1)
    floor = float(getattr(s, "salary_floor", 0) or 0)
    mm, ml, mp = int(getattr(s, "min_mid_players", 0) or 0), int(getattr(s, "max_lowown_players", 9) or 9), int(getattr(s, "min_popgame_players", 0) or 0)
    rules = [("Salary floor %d" % floor if floor else "Salary floor (off)", (sal[idx].sum(1) >= floor) if floor else np.ones(n, bool)),
             ("%d+ $6K-8K" % mm if mm else "$6K-8K rule (off)", mid >= mm),
             ("At most %d under 5%% owned" % ml if ml < ns else "Under-5% rule (off)", low <= ml),
             ("%d+ from %s" % (mp, "-".join(pg_teams)) if mp else "Popular game rule (off)", popc >= mp)]
    allr = np.ones(n, bool)
    for _, m in rules: allr &= m
    shape = dict(
        own_p25=round(float(np.percentile(tot_own, 25)), 0), own_p50=round(float(np.percentile(tot_own, 50)), 0),
        own_p75=round(float(np.percentile(tot_own, 75)), 0),
        left0=float((left <= 0.5).mean()), left100=float((left <= 100).mean()), left500=float((left <= 500).mean()),
        stack=[float((mx <= 1).mean()), float((mx == 2).mean()), float((mx == 3).mean()), float((mx >= 4).mean())],
        pop_game="-".join(pg_teams), pop_avg=round(float(popc.mean()), 2), mid_avg=round(float(mid.mean()), 2), low_avg=round(float(low.mean()), 2),
        proj_avg=round(float(proj[idx].sum(1).mean()), 1))
    stack_second = float((-np.sort(-tc, axis=1))[:, 1].mean())
    shape["stack_second"] = round(stack_second, 2)
    return dict(n=int(n), players=players, dup=dup, top=tops, shape=shape, stack_second=stack_second,
                rules=[dict(rule=r, share=float(m.mean())) for r, m in rules] + [dict(rule="All of your rules", share=float(allr.mean()))])


def api(app, q):
    if q.get("acc", ["0"])[0] == "1":          # 12/1: "how accurate was the sim field" (cached, refreshes after imports)
        import field_accuracy
        return field_accuracy.get()
    if q.get("run", ["0"])[0] == "1":
        try:
            return run(app)
        except Exception as e:
            return dict(ok=False, message=f"Field simulation failed: {type(e).__name__}: {e}")
    return last()


def auto_after_build(app, log=None):
    """12/1: called in a background thread after each finished build, so the Field tab and Check my build are current."""
    try:
        r = run(app, auto=True)
        if log and r.get("ok"):
            log(f"Field tab: simulated {r['n']:,} field lineups after the build ({r['secs']} s)")
    except Exception as e:
        if log:
            log(f"Field tab auto-simulate skipped: {type(e).__name__}: {e}")
