"""contest_review.py - "Last contest: you vs top 1%" + swap value (12/1). READ-ONLY toward builds, settings and models.

For a slate with slate_archive/<sid>/results.csv:
  held  = your real entries in the contest (named like your FD user), i.e. what you held after any late swap
  build = the archived build those entries mostly came from, graded as if entered unchanged (learning_report's what-if)
  swap value = held minus build (winnings, points, cashes, top-1%): what late swap + any manual edits were worth.
  shape = per-lineup averages for field / real top 1% / held / build: salary, ownership (real %drafted), studs ($9K+),
          mid-priced ($6K-8K), under-5% projected owned, biggest team stack, games covered.
Setups and settings are still judged on the BUILD (pre-slate) grade; held is for money and for judging swaps.
Cached in slate_archive/<sid>/contest_review.json; recomputed when results.csv or the builds change."""
import glob
import json
import math
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ARCHIVE = os.path.join(HERE, "slate_archive")


def _sig(sid):
    fs = [os.path.join(ARCHIVE, sid, "results.csv")] + glob.glob(os.path.join(ARCHIVE, sid, "*", "lineups.csv"))
    return round(max(os.path.getmtime(f) for f in fs if os.path.exists(f)), 1)


def _shape(rows_ids, pool, drafted, n_games=None):
    """rows_ids: list of lists of FD player ids. -> dict of per-lineup averages."""
    sal, team, own, game = pool["sal"], pool["team"], pool["own"], pool["game"]
    out = dict(salary=[], own=[], studs=[], mid=[], low=[], stack=[], games=[])
    for ids in rows_ids:
        ids = [x for x in ids if x in sal]
        if len(ids) < 8:
            continue
        s = [sal[x] for x in ids]
        out["salary"].append(sum(s))
        out["own"].append(100 * sum(drafted.get(x, 0.0) for x in ids))
        out["studs"].append(sum(1 for v in s if v >= 9000))
        out["mid"].append(sum(1 for v in s if 6000 < v < 8000))
        out["low"].append(sum(1 for x in ids if own[x] < 0.05))
        tc = pd.Series([team[x] for x in ids]).value_counts()
        out["stack"].append(int(tc.iloc[0]))
        out["games"].append(len({game[x] for x in ids}))
    return {k: (round(float(np.mean(v)), 2) if v else None) for k, v in out.items()} | dict(n=len(out["salary"]))


def _pool(sid, build):
    p = pd.read_csv(os.path.join(ARCHIVE, sid, build, "pool.csv"))
    p = p[p.player_id.notna()]
    g = {}
    for t, o in zip(p.team, p.opp):
        g[t] = "@".join(sorted([str(t), str(o)]))
    return dict(sal={r.player_id: float(r.salary) for r in p.itertuples()}, team={r.player_id: r.team for r in p.itertuples()},
                own={r.player_id: float(r.ownership or 0) for r in p.itertuples()},
                game={r.player_id: g.get(r.team, r.team) for r in p.itertuples()})


def compute(sid):
    import learning_report as L
    sid = str(sid)
    held = L.report(sid, "entered")
    if not held.get("ok"):
        return dict(ok=False, slate=sid, message=held.get("message", "no results"))
    P = L._load(sid)
    builds = L._builds(sid)
    ul = L._user().lower()
    mine = np.array([(n == ul) or n.startswith(ul + " (") for n in P["names"]])
    keys = {frozenset(int(x) for x in r if x >= 0) for r in P["M"][mine]}
    ref, best_n = None, 0
    for b in builds:
        lus, _ = L._read_build(sid, b)
        n = sum(1 for lu in lus if frozenset(P["id_index"].get(x, -1) for x in lu) in keys)
        if n > best_n:
            ref, best_n = b, n
    ref = ref or (builds[-1] if builds else None)
    if not ref:
        return dict(ok=False, slate=sid, message="no archived build for this slate")
    build = L.report(sid, ref)
    ids = P["ids"]
    rows = lambda mask: [[ids[i] for i in r if i >= 0] for r in P["M"][mask]]
    N = P["N"]
    top = P["rank"] <= math.ceil(0.01 * N)
    drafted = {pid: float(v.get("drafted") or 0) for pid, v in P["players"].items()}
    if drafted and max(drafted.values()) > 1.5:            # stored as percent
        drafted = {k: v / 100.0 for k, v in drafted.items()}
    pool = _pool(sid, ref)
    blus, _ = L._read_build(sid, ref)
    shape = dict(field=_shape(rows(np.ones(N, bool)), pool, drafted), top1=_shape(rows(top), pool, drafted),
                 held=_shape(rows(mine), pool, drafted), build=_shape([list(lu) for lu in blus], pool, drafted))
    H, B = held["head"], build["head"]
    cut = math.ceil(0.01 * N)
    held_top1 = int((P["rank"][mine] <= cut).sum())
    fp = {pid: (v.get("fpts") or 0.0) for pid, v in P["players"].items()}
    order = np.sort(P["pts"])
    brank = [N - int(np.searchsorted(order, round(sum(fp.get(x, 0.0) for x in lu), 1), side="right")) + 1
             for lu in blus if len(lu) >= 8]
    build_top1 = int(sum(1 for r in brank if r <= cut))
    n_swapped = None
    try:
        pc = json.load(open(os.path.join(ARCHIVE, sid, "portfolio_current.json"), encoding="utf-8"))
        n_swapped = sum(1 for a, b in zip(pc["before"], pc["after"]) if a != b)
    except Exception:
        pass
    g = lambda h, k: h.get(k)
    out = dict(ok=True, slate=sid, contest=H.get("contest"), entries=N, cash_line=H.get("cash_line"), top_line=H.get("top_line"),
               ref_build=ref, ref_label=L._build_label(ref), matched=best_n, n_swapped=n_swapped,
               held=dict(n=g(H, "mine"), avg=g(H, "mine_avg"), best_rank=g(H, "mine_best_rank"), cashed=g(H, "mine_cashed"),
                         won=g(H, "mine_won"), cost=g(H, "mine_cost"), top1=held_top1),
               build=dict(n=g(B, "mine"), avg=g(B, "mine_avg"), best_rank=g(B, "mine_best_rank"), cashed=g(B, "mine_cashed"),
                          won=g(B, "mine_won"), cost=g(B, "mine_cost"), top1=build_top1),
               shape=shape)
    hw, bw = out["held"]["won"], out["build"]["won"]
    out["swap_value"] = dict(won=round(hw - bw, 2) if hw is not None and bw is not None else None,
                             avg=round(out["held"]["avg"] - out["build"]["avg"], 1) if out["held"]["avg"] is not None and out["build"]["avg"] is not None else None,
                             cashed=(out["held"]["cashed"] - out["build"]["cashed"]) if out["held"]["cashed"] is not None and out["build"]["cashed"] is not None else None)
    out["sig"] = _sig(sid)
    with open(os.path.join(ARCHIVE, sid, "contest_review.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=float)
    return out


def latest():
    """Newest slate with results.csv (by results file time) -> cached or recomputed review."""
    fs = sorted(glob.glob(os.path.join(ARCHIVE, "*", "results.csv")), key=os.path.getmtime, reverse=True)
    for f in fs:
        sid = os.path.basename(os.path.dirname(f))
        c = os.path.join(ARCHIVE, sid, "contest_review.json")
        try:
            d = json.load(open(c, encoding="utf-8"))
            if d.get("sig") == _sig(sid):
                return d
        except Exception:
            pass
        try:
            d = compute(sid)
            if d.get("ok"):
                return d
        except Exception as e:
            return dict(ok=False, slate=sid, message=f"{type(e).__name__}: {e}")
    return dict(ok=False, message="No imported results yet.")


def lines(d):
    """Plain-text summary for the import window."""
    if not d.get("ok"):
        return [f"  contest review: {d.get('message')}"]
    h, b, v = d["held"], d["build"], d["swap_value"]
    m = lambda x: "-" if x is None else f"${x:,.2f}"
    out = [f"  what you held : {h['n']} entries, avg {h['avg']} pts, {h['cashed']} cashed, top-1% {h['top1']}, won {m(h['won'])}",
           f"  build ({d['ref_label']}, as built): avg {b['avg']} pts, {b['cashed']} cashed, top-1% {b['top1']}, won {m(b['won'])}",
           f"  swap value    : {m(v['won'])} winnings, {v['avg']:+} pts/lineup, {v['cashed']:+} cashes"
           + (f"  ({d['n_swapped']} entries swapped)" if d.get("n_swapped") is not None else "")]
    return out


if __name__ == "__main__":
    import sys
    r = compute(sys.argv[1]) if len(sys.argv) > 1 else latest()
    print("\n".join(lines(r)))
    print(json.dumps(r.get("shape"), indent=1))
