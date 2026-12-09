"""
test_backtest_v2.py - quick self-test of the new Backtest engine on synthetic data (no engine, no GPU, ~2 seconds).
    python test_backtest_v2.py          (run from the project folder; prints PASS or the first failure)
"""
import os, sys, tempfile
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest_v2 as bt


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def t_scorecard():
    field = np.arange(1000, dtype=float)                  # points 0..999, 1000 entries
    # top 1% threshold = desc[10] = 989 ; top 0.1% = desc[1] = 998 ; top 5% = desc[50] = 949 ; top 10% = desc[100] = 899
    scores = [999, 998, 989, 988, 949, 900, 899, 500, 10, 0]
    prize = lambda frac: np.where(np.asarray(frac) <= 0.01, 10.0, 0.0)      # $10 for the top 1% (rank <= 10)
    c = bt.scorecard(scores, field, prize)
    c = bt.finish_money(c, 1.0)
    h = c["hits"]
    check(h["top_0_1"] == 2, h)
    check(h["top_1"] == 3, h)                                      # 999, 998, 989
    check(h["top_5"] == 5, h)
    check(h["top_10"] == 7, h)
    check(c["best_rank"] == 1 and abs(c["best_pct"] - 0.001) < 1e-12, c)
    check(c["first"] == 1, c)
    # ranks: 999->1, 998->2, 989->11 (pct .011, no prize), so two lineups paid
    check(abs(c["won"] - 20.0) < 1e-9 and abs(c["spent"] - 10.0) < 1e-9, c)
    check(abs(c["roi"] - 100.0) < 1e-9, c["roi"])                  # (20-10)/10
    check(abs(c["roi_ex_best"] - 0.0) < 1e-9, c["roi_ex_best"])    # (10-10)/10 without the biggest prize
    check(abs(c["cash_rate"] - 0.2) < 1e-9, c)
    check(bt.scorecard([], field) is None, "empty")
    f = bt.flat(c)
    check(abs(f["rate_top_1"] - 0.3) < 1e-12 and f["hits_top_5"] == 5, f)


def t_aggregate_compare():
    rng = np.random.default_rng(1)
    def mk(rate, n=150):
        h = {k: int(round(rate * m * n)) for k, m in (("top_0_1", .1), ("top_1", 1), ("top_5", 5), ("top_10", 10), ("top_20", 20))}
        c = dict(n_lineups=n, hits=h, median_pct=.4, best_pct=.01, mean_pct=.4, cash_rate=.2, roi=-10.0, roi_ex_best=-50.0,
                 best_score=300, mean_score=250, first=0)
        return bt.flat(c)
    a = {str(i): mk(0.02 + 0.002 * (i % 3)) for i in range(10)}
    b = {str(i): mk(0.03 + 0.002 * (i % 3)) for i in range(10)}
    labels = {str(i): ("holdout" if i < 3 else "tuning") for i in range(10)}
    ag = bt.aggregate(a, labels)
    check(set(ag) == {"all", "holdout", "tuning"}, list(ag))
    check(ag["holdout"]["n_slates"] == 3 and ag["tuning"]["n_slates"] == 7, ag["all"])
    m = ag["all"]["metrics"]["rate_top_1"]
    check(m["lo"] <= m["mean"] <= m["hi"], m)
    cmp_ = bt.paired_compare(a, b)
    row = [r for r in cmp_["rows"] if r["key"] == "rate_top_1"][0]
    check(row["verdict"] == "B better" and row["b_wins"] == 10 and row["mean_diff"] > 0, row)
    same = bt.paired_compare(a, a)
    row = [r for r in same["rows"] if r["key"] == "rate_top_1"][0]
    check(row["verdict"] == "no clear difference" and row["mean_diff"] == 0, row)
    # lower-is-better metric: b finishing lower is better
    b2 = {k: dict(v, median_pct=v["median_pct"] - 0.05) for k, v in a.items()}
    row = [r for r in bt.paired_compare(a, b2)["rows"] if r["key"] == "median_pct"][0]
    check(row["verdict"] == "B better", row)
    # slates only one run scored are listed, not silently dropped
    c3 = dict(a); c3["99"] = mk(0.05)
    check(bt.paired_compare(a, c3)["only_b"] == ["99"], "only_b")


def t_snapshot():
    class S:
        pass
    s = S(); s.sims = 8000; s.lineups = 150; s.seed = 5; s.slate_path = "x"; s.news_overrides = {"a": 1.0}; s.name = "n"
    s.tiers = [1, 2, 3]; s.obj = object(); s._hidden = 1
    snap = bt.snapshot(s)
    check("seed" not in snap and "slate_path" not in snap and "news_overrides" not in snap and "obj" not in snap, snap)
    check(snap["sims"] == 8000 and snap["tiers"] == [1, 2, 3], snap)
    h1 = bt.settings_hash(snap); s.seed = 9
    check(bt.settings_hash(bt.snapshot(s)) == h1, "seed must not change the hash")
    s.sims = 4000
    check(bt.settings_hash(bt.snapshot(s)) != h1, "settings change must change the hash")
    check(bt.diff_settings(snap, bt.snapshot(s)) == [dict(key="sims", a=8000, b=4000)], bt.diff_settings(snap, bt.snapshot(s)))


def t_calibration():
    rng = np.random.default_rng(3)
    nk = lambda x: str(x).lower()
    frames = []
    for sid in ("1", "2", "3"):
        n = 120
        sal = rng.integers(3500, 12000, n).astype(float)
        proj = sal / 1000 * 4.2 + rng.normal(0, 2, n)
        act = proj + 2.0 + rng.normal(0, 9, n)                       # model under-projects by +2 on average
        act[:6] = 0.0                                                # DNPs
        pool = pd.DataFrame(dict(name=[f"p{i}" for i in range(n)], salary=sal, projection=proj, ownership=rng.uniform(0, .3, n),
                                 ceiling=proj + 18, floor=proj - 10, gpp_prob=np.clip((proj - 20) / 60, 0, 1), player_id=[f"{sid}-{i}" for i in range(n)]))
        field = dict(by_id={f"{sid}-{i}": float(act[i]) for i in range(n)}, by_name={})
        own_pct = pool["ownership"] * 100 + rng.normal(0, 2, n)
        omaps = ({f"{sid}-{i}": float(own_pct[i]) for i in range(n)}, {})
        frames.append(bt.calibration_frame(pool, field, nk, omaps, 5.5, sid))
    df = pd.concat(frames, ignore_index=True)
    cal = bt.calibrate(df, n_boot=200)
    p = cal["projection"]
    check(1.5 < p["bias"] < 2.5, p["bias"])                          # recovers the +2 bias (DNPs excluded)
    check(p["bias_ci"]["lo"] is not None and p["bias_ci"]["lo"] <= p["bias"] <= p["bias_ci"]["hi"], p["bias_ci"])
    check(len(p["tiers"]) >= 3 and len(p["per_slate"]) == 3, p["tiers"])
    check(0.0 <= cal["spread"]["over_ceiling"] <= 1, cal["spread"])
    check(cal["dnp_share"] > 0.03, cal["dnp_share"])
    g = cal["gpp"]
    check(g["n"] == 360 and len(g["bins"]) >= 3 and g["brier"] >= 0, g)
    o = cal["ownership"]
    check(o["n"] == 360 and 1.0 < o["mae"] < 3.5 and abs(o["bias"]) < 1.0, o)
    check(cal["n_slates"] == 3, cal)


def t_runs_store():
    old = bt.RUNS_DIR
    with tempfile.TemporaryDirectory() as d:
        bt.RUNS_DIR = d
        try:
            def mkrun(rid, seed, rate):
                per = {str(i): bt.flat(dict(n_lineups=100, hits=dict(top_0_1=0, top_1=int(rate * 100), top_5=5, top_10=10, top_20=20),
                                            median_pct=.4, best_pct=.01, mean_pct=.4, cash_rate=.2, roi=-5.0, roi_ex_best=-40.0,
                                            best_score=1, mean_score=1, first=0)) for i in range(6)}
                slates = [dict(slate_id=k, status="ok", flat=v, label="tuning") for k, v in per.items()]
                return dict(id=rid, created="2026-11-18T01:00:00", title=rid, scope="all", mode="rebuild", seed=seed, settings=dict(sims=8000),
                            settings_hash="abc", slates=slates, aggregate=bt.aggregate(per, {k: "tuning" for k in per}), partial=False)
            bt.save_run(mkrun("r1", 1, 2)); bt.save_run(mkrun("r2", 2, 3))
            check([r["id"] for r in bt.list_runs()] == ["r1", "r2"] or len(bt.list_runs()) == 2, bt.list_runs())
            cmp_ = bt.compare_runs("r1", "r2")
            check(any("noise" in n for n in cmp_["notes"]), cmp_["notes"])     # same settings hash, different seed
            check(cmp_["compare"]["n_common"] == 6, cmp_["compare"]["n_common"])
        finally:
            bt.RUNS_DIR = old


def t_fairness():
    def row(sid, label, av="build-time", src="real prize table"):
        card = dict(n_lineups=150, hits=dict(top_0_1=0, top_1=3, top_5=9, top_10=15, top_20=30))
        return dict(slate_id=sid, status="ok", label=label, availability=av, asof="2026-11-16", payout_src=src, card=card)
    run = dict(mode="rebuild", match_contest=True, seed=42, slates=[row("1", "tuning"), row("2", "holdout", "hindsight"), row("3", "new", src="scaled reference table (approximate)")])
    items = bt.fairness(run)
    txt = " | ".join(i["text"] for i in items)
    check("HINDSIGHT" in txt and "scaled" in txt and "holdout" in txt and "in-sample" in txt, txt)
    check(any(i["level"] == "warn" for i in items), items)


def main():
    tests = [t_scorecard, t_aggregate_compare, t_snapshot, t_calibration, t_runs_store, t_fairness]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print("ALL PASS")


if __name__ == "__main__":
    main()
