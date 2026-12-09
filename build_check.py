"""build_check.py - "Your build vs targets" (Top Lineups tab). READ-ONLY: checks the last build's lineups against the
highest-lift setup (setup G + 2 from the most popular game + the 4 leads) and your typed averages.
Per rule: share of your lineups that meet it (rules are hard constraints, so 100% when the rule was on).
Averages: your 150-lineup average vs the typed target. Exposure: highest player share vs Max Exposure.
Second-biggest stack: your average vs the simulated field's (Field tab) - the field-relative lead, info only."""
import numpy as np

import top_lineups as TL


def check(app, setup_key="G"):
    res = getattr(app, "results", None)
    if res is None or not getattr(res, "lineups", None):
        return dict(ok=False, message="No build yet - run a build first.")
    opt = app.opt
    pool = res.pool
    pl = pool.all_players()
    s = app.settings
    lus = [list(lu) for lu in res.lineups]
    try:     # 12/1: after a late swap, check the lineups you actually hold now
        import portfolio
        cur = portfolio.mine_idx(app, pool)
        if cur is not None and len(cur):
            lus = [list(map(int, lu)) for lu in cur]
    except Exception:
        pass
    n = len(lus)
    R = opt._active_rules(pool, s)
    sal = np.array([p.salary for p in pl], float)
    own = np.array([float(p.ownership or 0) for p in pl])
    team = np.asarray(pool.team_idx).astype(int)
    names = [p.name for p in pl]
    cnt = lambda flag: np.array([sum(flag[i] for i in lu) for lu in lus])
    mid = np.array([opt._is_mid(p) for p in pl]); low = own < 0.05
    pgn, hin, bln, tvn, ptn = (R.get(k) or frozenset() for k in ("popgame_names", "highimp_names", "blowout_names", "topvalue_names", "popteam_names"))
    flag = lambda names_set: np.array([nm in names_set for nm in names])
    if not hin or not bln:      # a pool restored after a restart has no Vegas columns: read them from the slate file
        try:
            import pandas as pd
            sl = pd.read_csv(getattr(s, "slate_path", ""))
            tcol = "total" if "total" in sl.columns else ("over_under" if "over_under" in sl.columns else None)
            if tcol and "spread" in sl.columns:
                tm = sl.groupby("team").agg(spread=("spread", "first"), total=(tcol, "first")).dropna()
                tm["imp"] = (tm["total"] - tm["spread"]) / 2.0
                hi_t, bl_t = set(tm.index[tm["imp"] > tm["imp"].mean()]), set(tm.index[tm["spread"].abs() >= 10])
                if not hin: hin = frozenset(p.name for p in pl if p.team in hi_t)
                if not bln: bln = frozenset(p.name for p in pl if p.team in bl_t)
                R = dict(R, notes=[x for x in (R.get("notes") or []) if "Implied" not in x and "Spread" not in x])
        except Exception:
            pass
    cap = float(getattr(s, "salary_cap", 60000) or 60000)
    tot = np.array([sal[lu].sum() for lu in lus])
    # 11/30: grade against the setup picked in the Top Lineups dropdown. Rules the setup does not use are shown at G's / the
    # leads' values as info, marked "not in setup".
    S = None
    for x in TL.registry().get("setups", []):     # 12/1 fix: challenger setups (E80+MG20, U1, ...) live in the registry
        if x.get("key") == setup_key and x.get("status") != "dropped" and (x.get("app") or {}).get("settings"):
            S = dict(x["app"]["settings"]); break
    if S is None:
        S = TL.SETUPS.get(setup_key)
    if S is None:
        S, setup_key = TL.SETUPS["G"], "G"
    full = dict(TL.RULES_OFF, **S)
    T = dict(TL.SETUP_G, min_popgame_players=2, min_popteam_players=2, **TL.LEADS)   # display values for rules the setup leaves off
    for k, v in full.items():
        if TL.RULES_OFF.get(k) != v:
            T[k] = v
    need = {k: TL.RULES_OFF.get(k) != full.get(k) for k in TL.RULES_OFF}
    rows = []

    def add(label, target_txt, vals_ok, setting_on, note="", key=None):
        rows.append(dict(rule=label, target=target_txt, share=float(np.mean(vals_ok)), on=bool(setting_on), note=note,
                         need=bool(need.get(key, False))))

    add("Salary used >= %d" % T["salary_floor"], "every lineup", tot >= T["salary_floor"] - 1e-6, float(getattr(s, "salary_floor", 0) or 0) >= T["salary_floor"], key="salary_floor")
    c = cnt(mid); add("%d+ players $6K-8K" % T["min_mid_players"], "every lineup", c >= T["min_mid_players"], int(getattr(s, "min_mid_players", 0) if getattr(s, "min_mid_players", None) is not None else 0) >= T["min_mid_players"], key="min_mid_players")
    c = cnt(low); add("At most %d under 5%% owned" % T["max_lowown_players"], "every lineup", c <= T["max_lowown_players"], int(getattr(s, "max_lowown_players", 9) if getattr(s, "max_lowown_players", None) is not None else 9) <= T["max_lowown_players"], key="max_lowown_players")
    c = cnt(flag(pgn)); add("%d+ from the most popular game" % T["min_popgame_players"], "every lineup", c >= T["min_popgame_players"], int(getattr(s, "min_popgame_players", 0) if getattr(s, "min_popgame_players", None) is not None else 0) >= T["min_popgame_players"], key="min_popgame_players")
    if need.get("min_popteam_players") or int(getattr(s, "min_popteam_players", 0) or 0) > 0:     # 12/3: PT2
        c = cnt(flag(ptn)); add("%d+ from the most popular team" % T["min_popteam_players"], "every lineup", c >= T["min_popteam_players"],
                                int(getattr(s, "min_popteam_players", 0) or 0) >= T["min_popteam_players"], key="min_popteam_players")
    c = cnt(flag(hin)); add("Lead: at most %d from above-avg implied teams" % T["max_highimp_players"], "every lineup",
                             c <= T["max_highimp_players"] if hin else np.ones(n, bool), int(getattr(s, "max_highimp_players", 9) if getattr(s, "max_highimp_players", None) is not None else 9) <= T["max_highimp_players"],
                             "" if hin else "no Vegas totals tonight - skipped", key="max_highimp_players")
    c = cnt(flag(bln)); add("Lead: %d+ from a 10+ spread game" % T["min_blowout_players"], "every lineup",
                             c >= T["min_blowout_players"] if bln else np.ones(n, bool), int(getattr(s, "min_blowout_players", 0) if getattr(s, "min_blowout_players", None) is not None else 0) >= T["min_blowout_players"],
                             "" if bln else "no 10+ spread game tonight - skipped", key="min_blowout_players")
    c = cnt(own >= 0.30); add("Lead: %d+ projected 30%%+ owned" % T["min_own30_players"], "every lineup", c >= T["min_own30_players"], int(getattr(s, "min_own30_players", 0) if getattr(s, "min_own30_players", None) is not None else 0) >= T["min_own30_players"], key="min_own30_players")
    c = cnt(flag(tvn)); add("Lead: %d+ top-10 value plays" % T["min_topvalue_players"], "every lineup", c >= T["min_topvalue_players"], int(getattr(s, "min_topvalue_players", 0) if getattr(s, "min_topvalue_players", None) is not None else 0) >= T["min_topvalue_players"], key="min_topvalue_players")
    # 12/1: lineup-selection settings the setup changes (U1 = uniform + lottery_top1, ...): does the app use them?
    for k in ("portfolio_mode", "hybrid_cash_share", "contest_objective", "max_overlap", "portfolio_ev_weight", "max_exposure"):
        if k in S and (k == "max_exposure" or S[k] != TL.RULES_OFF.get(k)):
            now = getattr(s, k, None)
            try:
                same = abs(float(now) - float(S[k])) < 1e-6
            except (TypeError, ValueError):
                same = str(now) == str(S[k])
            rows.append(dict(rule=f"Setting: {k} = {S[k]}", target="app setting", share=1.0 if same else 0.0, on=same,
                             note="" if same else f"app has {now}", need=True))
    # averages
    avgs =[dict(name="$6K-8K players", target=full.get("avg_target_mid") or None, yours=float(cnt(mid).mean())),
            dict(name="Under 5% owned", target=full.get("avg_target_lowown") or None, yours=float(cnt(low).mean())),
            dict(name="From the most popular game", target=None, yours=float(cnt(flag(pgn)).mean()))]
    # exposure
    ex = np.bincount(np.concatenate(lus), minlength=len(pl)) / max(n, 1)
    j = int(np.argmax(ex))
    expo = dict(max_share=float(ex[j]), player=names[j], setting=float(getattr(s, "max_exposure", 1.0) or 1.0),
                target=float(S.get("max_exposure", getattr(s, "max_exposure", 1.0) or 1.0)))
    # player minimums / maximums you set (Players tab or the L25+S35 button): actual exposure vs the limit
    tagged = set((getattr(app, "prefs", {}) or {}).get("minexp_names") or [])
    picks = {}
    try:
        picks = {p["name"]: p["rules"] for p in TL.minexp_picks(pool)}
    except Exception:
        pass
    idx = {nm: i for i, nm in enumerate(names)}
    limits = []
    for nm, lim in sorted((getattr(s, "player_limits", {}) or {}).items()):
        mn = float(lim[0] or 0) if lim else 0.0
        mx = lim[1] if lim and len(lim) > 1 else None
        if mn <= 0 and mx is None:
            continue
        i = idx.get(nm)
        e = float(ex[i]) if i is not None else 0.0
        limits.append(dict(name=nm, team=(pl[i].team if i is not None else ""), min=mn, max=(None if mx is None else float(mx)), exp=e,
                           ok=(e >= mn - 0.5 / max(n, 1)) and (mx is None or e <= float(mx) + 0.5 / max(n, 1)),
                           in_pool=i is not None, button=nm in tagged, rules=picks.get(nm, [])))
    limits.sort(key=lambda x: (x["ok"], -x["min"]))
    # stacks
    tc = np.zeros((n, team.max() + 1), int)
    for r_, lu in enumerate(lus):
        np.add.at(tc[r_], team[lu], 1)
    srt = -np.sort(-tc, axis=1)
    stack = dict(yours_second=float(srt[:, 1].mean()), yours_biggest=float(srt[:, 0].mean()), field_second=None)
    try:
        import field_view
        fv = field_view._LAST.get("res")
        if fv and fv.get("stack_second") is not None:
            stack["field_second"] = fv["stack_second"]
    except Exception:
        pass
    return dict(ok=True, n=n, setup=setup_key, limits=limits, rules=rows, averages=avgs, exposure=expo, stack=stack, notes=list(R.get("notes") or []))


def api(app, q):
    try:
        sk = (q.get("setup") or ["G"])[0] if isinstance(q, dict) else "G"
        return check(app, str(sk))
    except Exception as e:
        return dict(ok=False, message=f"Build check failed: {type(e).__name__}: {e}")
