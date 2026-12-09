"""
size_tables.py - ownership-bucket tables by slate size (number of games), rebuilt from the field corpus.

Four tables (Field / Top 5% / Top 1% / Top 150 lineups). Each row is a player bucket
(salary under $7K or $7K+, at 10% / 20% / 30%+ ownership, plus "$9K+ any ownership"); each cell is the
average number of those players per lineup, averaged across the finished slates that had that many games.
A second table gives a suggested minimum for each bucket per slate size.

Source data: field_data/pools/<slate>.npz and field_data/real/<slate>.npy (written by field_learner.update_corpus
every time results are imported). Nothing here touches your settings; it only reads the corpus and writes
field_data/size_tables.json.

    python size_tables.py            rebuild and print the tables
    size_tables.get(root)            used by the web app: returns the cached tables, rebuilding them first when the
                                     corpus has changed since they were built
"""
import datetime as dt
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TH = (0.10, 0.20, 0.30)
TIERS = ("Field", "Top 5%", "Top 1%", "Top 150")
MIN_SHARE = 0.65     # suggested minimum k = highest k that at least this share of Top-5% lineups held (k or more)
MAX_K = 4
VERSION = 6          # bump when the saved JSON gains new parts, so an older cached file is rebuilt
BR_WIDTHS = {"5": tuple(range(0, 70, 5)), "10": tuple(range(0, 70, 10))}   # projected-ownership brackets (lower edges, %)
GROUPS = (("4-5 games", (4, 5)), ("6-7 games", (6, 7)), ("8+ games", tuple(range(8, 100))))


def _slate_date(root, sid):
    """Game date of an archived slate (from its slate file, else the folder's build date); '' when unknown."""
    try:
        import pandas as pd
        runs = sorted(glob.glob(os.path.join(root, "slate_archive", str(sid), "*", "slate.csv")))
        for r in runs:
            d = pd.read_csv(r, nrows=20)
            d.columns = [str(x).strip().lower() for x in d.columns]
            if "game_date" in d.columns:
                v = pd.to_datetime(d["game_date"], errors="coerce").dropna()
                if len(v):
                    return v.iloc[0].date().isoformat()
        if runs:
            f = os.path.basename(os.path.dirname(runs[-1]))
            return f"{f[:4]}-{f[4:6]}-{f[6:8]}"
    except Exception:
        pass
    return ""


def _bracket_parts(slates, nsl):
    """Average players per lineup in each projected-ownership bracket (5- and 10-point), by slate size and size group,
    plus a Top-1%-vs-Field comparison slate by slate. A slate whose pool had no player in a bracket is left out of that
    bracket (the same rule as the bucket tables)."""
    sizes = sorted(nsl)
    cols = [dict(key=str(g), label=f"{g} games", n=nsl[g]) for g in sizes]
    for lab, gs in GROUPS:
        cols.append(dict(key=lab, label=lab, n=sum(nsl.get(g, 0) for g in gs)))
    per = {}      # (width, lo) -> {tier: {sid: value}} ; and games by sid
    games = {}
    for sid, g, sal, own, real in slates:
        games[sid] = g
        N = len(real)
        cuts = {"Field": N, "Top 5%": max(int(0.05 * N), 1), "Top 1%": max(int(0.01 * N), 1), "Top 150": min(150, N)}
        for w, los in BR_WIDTHS.items():
            wi = int(w)
            for lo in los:
                flag = (own >= lo / 100.0 - 1e-9) & (own < (lo + wi) / 100.0 - 1e-9)
                if not flag.any():
                    continue
                cnt = flag[real].sum(1)
                d = per.setdefault((w, lo), {t: {} for t in TIERS})
                for t, cut in cuts.items():
                    d[t][sid] = float(cnt[:cut].mean())
    def in_col(col, g):
        if col["key"].isdigit():
            return g == int(col["key"])
        return any(g in gs for lab, gs in GROUPS if lab == col["key"])
    brackets = {}
    for w, los in BR_WIDTHS.items():
        wi = int(w)
        brackets[w] = {}
        for t in TIERS:
            rows = []
            for lo in los:
                cells = {}
                d = per.get((w, lo))
                for col in cols:
                    if not d:
                        continue
                    v = [x for sid, x in d[t].items() if in_col(col, games[sid])]
                    if v:
                        cells[col["key"]] = dict(v=round(float(np.mean(v)), 4), n=len(v), of=col["n"])
                rows.append(dict(bucket=f"{lo}-{lo + wi}%", cells=cells))
            brackets[w][t] = rows
    compare = {}
    scopes = [("All slates", None)] + [(lab, gs) for lab, gs in GROUPS]
    for lab, gs in scopes:
        compare[lab] = {}
        for w, los in BR_WIDTHS.items():
            wi = int(w)
            rows = []
            for lo in los:
                d = per.get((w, lo))
                if not d:
                    continue
                ids = [s for s in d["Field"] if gs is None or games[s] in gs]
                if not ids:
                    continue
                f = np.array([d["Field"][s] for s in ids]); t1 = np.array([d["Top 1%"][s] for s in ids])
                diff = t1 - f
                z = None
                if len(diff) > 2 and diff.std(ddof=1) > 1e-9:
                    z = float(diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff))))
                rows.append(dict(bucket=f"{lo}-{lo + wi}%", field=round(float(f.mean()), 3), top1=round(float(t1.mean()), 3),
                                 diff=round(float(diff.mean()), 3), up=int((diff > 0.005).sum()), down=int((diff < -0.005).sum()),
                                 n=len(ids), z=None if z is None else round(z, 2)))
            compare[lab][w] = rows
    return dict(cols=cols, data=brackets), compare


def _paths(root, fix=False):
    d = os.path.join(root, "field_data")
    return dict(dir=d, pools=os.path.join(d, "pools"), real=os.path.join(d, "real"),
                index=os.path.join(d, "corpus_index.json"), out=os.path.join(d, "size_tables_fixed.json" if fix else "size_tables.json"))


def _buckets(sal, own):
    out = []
    for th in TH:
        pct = f"{int(round(th * 100))}%+"
        out.append((f"Under $7K, {pct}", (own >= th) & (sal < 7000)))
        out.append((f"$7K+, {pct}", (own >= th) & (sal >= 7000)))
    out.append(("$9K+ (any ownership)", sal >= 9000))
    # same definition as avg_targets.py "Players $6K-8K": priced above $6,000 and under $8,000
    out.append(("$6K-8K (any ownership)", (np.asarray(sal) > 6000) & (np.asarray(sal) < 8000)))
    # the slate's 5 most-owned players, same definition as the "Your avg players among the 5 most-owned" setting
    # (avg_targets.py: rank by projected ownership, stable ties, rank < 5)
    rank = np.argsort(np.argsort(-np.asarray(own), kind="stable"), kind="stable")
    out.append(("5 most-owned (any salary)", rank < 5))
    return out


def _slates(root, fix=False):
    """[(slate_id, n_games, pool_arrays, real_lineups)] for every slate in the corpus that has both files."""
    p = _paths(root)
    out = []
    fixed = {}
    if fix:
        try:
            import own_correct
            fixed = own_correct.corpus_own(root)
        except Exception:
            fixed = {}
    for f in sorted(glob.glob(os.path.join(p["pools"], "*.npz"))):
        sid = os.path.basename(f)[:-4]
        rp = os.path.join(p["real"], f"{sid}.npy")
        if not os.path.exists(rp):
            continue
        try:
            z = np.load(f, allow_pickle=False)
            sal, own, game = z["sal"], z["own"], z["game"]
            real = np.load(rp).astype(int)
        except Exception:
            continue
        if real.ndim != 2 or len(real) < 100:
            continue
        out.append((sid, int(len(np.unique(game))), sal, fixed.get(sid, own), real))
    return out


STRUCT_FEATURES = ("Max players from one team", "Teams with 3+ players", "Distinct teams", "Salary left ($)",
                   "Total projected ownership (%)", "Projected points")


def _lineup_structure(team, sal, own, proj, cap, L):
    """Per-lineup values of the six structure features for lineups L (rows of pool indices)."""
    T = team[L]
    tc = np.stack([(T == t).sum(1) for t in range(int(team.max()) + 1)], 1)
    return {STRUCT_FEATURES[0]: tc.max(1), STRUCT_FEATURES[1]: (tc >= 3).sum(1), STRUCT_FEATURES[2]: (tc > 0).sum(1),
            STRUCT_FEATURES[3]: cap - sal[L].sum(1), STRUCT_FEATURES[4]: own[L].sum(1) * 100.0,
            STRUCT_FEATURES[5]: proj[L].sum(1)}


def _structure_part(root, fix=False):
    """How the lineups are built: Field vs Top 1% (real contests) vs YOUR archived build, averaged over slates.
    Each slate counts once. 'Your builds' = the archived build the corpus used for that slate (None if none found)."""
    p = _paths(root)
    fixed = {}
    if fix:
        try:
            import own_correct
            fixed = own_correct.corpus_own(root)
        except Exception:
            fixed = {}
    mine = {}
    try:
        import pandas as pd
        import field_learner as fl
        for a in fl.archive_runs(root):
            lp = os.path.join(os.path.dirname(a["path"]), "lineups.csv")
            if not os.path.exists(lp):
                continue
            d = pd.read_csv(lp)
            tc = d.groupby(["lineup", "team"]).size().unstack(fill_value=0)
            g = d.groupby("lineup")
            mine[str(a["slate_id"])] = {STRUCT_FEATURES[0]: float(tc.max(1).mean()), STRUCT_FEATURES[1]: float((tc >= 3).sum(1).mean()),
                                        STRUCT_FEATURES[2]: float((tc > 0).sum(1).mean()),
                                        STRUCT_FEATURES[3]: float((60000.0 - g["salary"].sum()).mean()),
                                        STRUCT_FEATURES[4]: float(g["ownership"].sum().mean() * 100.0),
                                        STRUCT_FEATURES[5]: float(g["projection"].sum().mean())}
    except Exception:
        mine = {}
    per = {k: dict(Field=[], top1=[], top5=[], mine=[]) for k in STRUCT_FEATURES}
    used = 0
    for f in sorted(glob.glob(os.path.join(p["pools"], "*.npz"))):
        sid = os.path.basename(f)[:-4]
        rp = os.path.join(p["real"], f"{sid}.npy")
        if not os.path.exists(rp):
            continue
        try:
            z = np.load(f, allow_pickle=False)
            L = np.load(rp).astype(int)
            team = np.asarray(z["team"]).astype(int)
            sal, proj = np.asarray(z["sal"], float), np.asarray(z["proj"], float)
            own = np.asarray(fixed.get(sid, z["own"]), float)
            cap = float(z["cap"])
        except Exception:
            continue
        if L.ndim != 2 or len(L) < 100:
            continue
        N = len(L)
        used += 1
        vals = _lineup_structure(team, sal, own, proj, cap, L)
        for k, v in vals.items():
            per[k]["Field"].append(float(v.mean()))
            per[k]["top5"].append(float(v[:max(1, int(0.05 * N))].mean()))
            per[k]["top1"].append(float(v[:max(1, int(0.01 * N))].mean()))
            if sid in mine:
                per[k]["mine"].append(mine[sid][k])
    if not used:
        return None
    rows = []
    for k in STRUCT_FEATURES:
        d = per[k]
        diff = np.array(d["top1"]) - np.array(d["Field"])
        rows.append(dict(feature=k, field=round(float(np.mean(d["Field"])), 3), top5=round(float(np.mean(d["top5"])), 3),
                         top1=round(float(np.mean(d["top1"])), 3),
                         mine=round(float(np.mean(d["mine"])), 3) if d["mine"] else None,
                         up=int((diff > 0).sum()), down=int((diff < 0).sum())))
    return dict(rows=rows, n=used, n_mine=len(per[STRUCT_FEATURES[0]]["mine"]))


def _my_results(root):
    """Your real entries in every slate_archive results.csv: cost (entries x fee), prize won from that contest's own prize
    table, best finish.  Slates whose results file has no prize table are listed but left out of the totals."""
    import sys
    import statistics
    import pandas as pd
    sys.path.insert(0, os.path.join(root, "experiments"))
    import score_ledger as sl
    user = sl.default_user()
    rows = []
    for rp in sorted(glob.glob(os.path.join(root, "slate_archive", "*", "results.csv")), key=lambda p: int(os.path.basename(os.path.dirname(p))) if os.path.basename(os.path.dirname(p)).isdigit() else 0):
        sid = os.path.basename(os.path.dirname(rp))
        try:
            ctx = sl.load_results(rp, user)
            if ctx is None:
                continue
            raw = pd.read_csv(rp, low_memory=False, encoding="utf-8-sig", usecols=lambda c: c in ("Rank", "EntryName", "Lineup"))
            nm = raw["EntryName"].astype(str).str.lower()
            u = user.lower()
            mine = raw[((nm.str.startswith(u + " (")) | (nm == u)) & raw["Lineup"].notna()]
            ranks = mine["Rank"].astype(float).values
            fee = ctx["fee"]
            row = dict(id=sid, date=_slate_date(root, sid), field=int(ctx["N"]), entries=int(len(mine)),
                       best=int(ranks.min()) if len(ranks) else None, fee=fee, cost=None, won=None, cashed=None)
            if len(mine) and fee is not None:
                row["cost"] = round(len(mine) * fee, 2)
            pay = sl.payouts_for(ranks, ctx["tiers"]) if (len(mine) and ctx["tiers"]) else None
            if pay is not None:
                row["won"] = round(float(pay.sum()), 2)
                row["cashed"] = int((pay > 0).sum())
            rows.append(row)
        except Exception:
            continue
    ok = [r for r in rows if r["won"] is not None and r["cost"]]
    if not ok:
        return None
    cost = sum(r["cost"] for r in ok)
    won = sum(r["won"] for r in ok)
    top = max(ok, key=lambda r: r["won"])
    rest = [r for r in ok if r is not top]
    rc = sum(r["cost"] for r in rest)
    return dict(rows=rows, n=len(ok), n_noprize=len(rows) - len(ok), cost=round(cost, 2), won=round(won, 2),
                net=round(won - cost, 2), roi=won / cost - 1.0, top_id=top["id"], top_won=top["won"],
                roi_ex_top=(sum(r["won"] for r in rest) / rc - 1.0) if rc > 0 else None,
                n_profit=sum(1 for r in ok if r["won"] > r["cost"]),
                median_ret=statistics.median(r["won"] for r in ok))


def build(root=HERE, fix=False):
    """Recompute everything from the corpus and save field_data/size_tables.json. Returns the result dict."""
    p = _paths(root, fix)
    slates = _slates(root, fix)
    avg = {}      # (tier, bucket, games) -> [per-slate average]
    have = {}     # (bucket, games) -> number of slates that had at least one such player in the pool
    held = {}     # (games, bucket, k) -> [(share of top-5% lineups with >= k, slate)]
    nsl = {}
    bucket_names = []
    for sid, g, sal, own, real in slates:
        N = len(real)
        rk = np.arange(N)
        masks = {"Field": np.ones(N, bool), "Top 5%": rk < int(0.05 * N), "Top 1%": rk < int(0.01 * N),
                 "Top 150": rk < 150}
        nsl[g] = nsl.get(g, 0) + 1
        for bn, flag in _buckets(sal, own):
            if bn not in bucket_names:
                bucket_names.append(bn)
            if not flag.any():
                continue
            have[(bn, g)] = have.get((bn, g), 0) + 1
            cnt = flag[real].sum(1)
            for t, m in masks.items():
                avg.setdefault((t, bn, g), []).append(float(cnt[m].mean()))
            if bn.startswith("$9K+") or bn.startswith(("5 most-owned", "$6K-8K")):
                continue
            n_have = int(flag.sum())
            for k in range(1, MAX_K + 1):
                if n_have >= k:
                    held.setdefault((g, bn, k), []).append((float((cnt[masks["Top 5%"]] >= k).mean()), sid))
    sizes = sorted(nsl)
    tables = {}
    for t in TIERS:
        rows = []
        for bn in bucket_names:
            cells = {}
            for g in sizes:
                v = avg.get((t, bn, g))
                if v:
                    cells[str(g)] = dict(v=round(float(np.mean(v)), 4), n=len(v), of=nsl[g])
            rows.append(dict(bucket=bn, cells=cells))
        tables[t] = rows
    mins = []
    for bn in bucket_names:
        if bn.startswith("$9K+") or bn.startswith(("5 most-owned", "$6K-8K")):
            continue
        cells = {}
        for g in sizes:
            best, det = 0, []
            for k in range(1, MAX_K + 1):
                L = held.get((g, bn, k), [])
                if L:
                    v = float(np.mean([a for a, _ in L]))
                    det.append(f"{k}+: {100 * v:.0f}% ({len(L)} slate{'s' if len(L) != 1 else ''})")
                    if v >= MIN_SHARE:
                        best = k
            cells[str(g)] = dict(k=best, detail="; ".join(det))
        mins.append(dict(bucket=bn, cells=cells))
    # Each suggested minimum above is judged on its own row. A lineup has to meet ALL of them at once, which is much
    # rarer, so measure that too: the share of Field / Top-5% / Top-1% lineups that meet every suggested minimum.
    kmap = {(m["bucket"], int(g)): c["k"] for m in mins for g, c in m["cells"].items()}
    acc = {}
    for sid, g, sal, own, real in slates:
        need = [(flag, kmap.get((bn, g), 0)) for bn, flag in _buckets(sal, own)
                if not bn.startswith("$9K") and not bn.startswith(("5 most-owned", "$6K-8K")) and kmap.get((bn, g), 0) > 0]
        if not need:
            continue
        ok = np.ones(len(real), bool)
        for flag, k in need:
            ok &= flag[real].sum(1) >= k
        N = len(real)
        d = acc.setdefault(g, {"Field": [], "Top 5%": [], "Top 1%": []})
        d["Field"].append(float(ok.mean()))
        d["Top 5%"].append(float(ok[:max(int(0.05 * N), 1)].mean()))
        d["Top 1%"].append(float(ok[:max(int(0.01 * N), 1)].mean()))
    joint = {str(g): dict({t: round(float(np.mean(v)), 4) for t, v in d.items()}, n=len(d["Field"]))
             for g, d in acc.items()}
    newest = max((sid for sid, *_ in slates), key=lambda s: int(s)) if slates else None
    brackets, compare = _bracket_parts(slates, nsl)
    try:
        structure = _structure_part(root, fix)
    except Exception:
        structure = None
    try:
        my_results = _my_results(root)
    except Exception:
        my_results = None
    res = dict(ok=bool(slates), built=dt.datetime.now().isoformat(timespec="seconds"), my_results=my_results,
               corpus_stamp=_stamp(root), n_slates=len(slates), newest=newest, sizes=sizes,
               n_by_size={str(g): nsl[g] for g in sizes},
               slates=[dict(id=sid, games=g, lineups=int(len(real)), date=_slate_date(root, sid)) for sid, g, _, _, real in slates],
               own_fixed=bool(fix), ver=VERSION, brackets=brackets, compare=compare, structure=structure,
               tables=tables, minimums=mins, joint=joint, min_share=MIN_SHARE, tiers=list(TIERS))
    os.makedirs(p["dir"], exist_ok=True)
    tmp = p["out"] + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f)
    os.replace(tmp, p["out"])
    return res


def _stamp(root):
    """Changes whenever a slate is added to, or re-built in, the corpus."""
    p = _paths(root)
    try:
        return f"{os.path.getmtime(p['index']):.0f}:{len(glob.glob(os.path.join(p['pools'], '*.npz')))}"
    except OSError:
        return "none"


def get(root=HERE, fix=False):
    """Cached tables; rebuilt first when the corpus changed since they were built. fix=True: built on the corrected ownership."""
    p = _paths(root, fix)
    try:
        with open(p["out"]) as f:
            cur = json.load(f)
        if cur.get("corpus_stamp") == _stamp(root) and cur.get("ver") == VERSION:
            return cur
    except Exception:
        pass
    try:
        return build(root, fix)
    except Exception as e:
        return dict(ok=False, message=f"{type(e).__name__}: {e}")


def render_text(res):
    if not res.get("ok"):
        return res.get("message") or "No slates in the field corpus yet."
    L = [f"Ownership by slate size - {res['n_slates']} slates (newest {res['newest']}), built {res['built']}",
         "Columns = games on the slate; (n) = finished slates behind the column; * = not every slate had such a player", ""]
    sizes = res["sizes"]
    head = "| Bucket | " + " | ".join(f"{g}g (n={res['n_by_size'][str(g)]})" for g in sizes) + " |"
    sep = "|---|" + "---|" * len(sizes)
    for t in res["tiers"]:
        L += [f"### {t}", head, sep]
        for r in res["tables"][t]:
            cells = []
            for g in sizes:
                c = r["cells"].get(str(g))
                cells.append("-" if not c else f"{c['v']:.1f}" + ("*" if c["n"] < c["of"] else ""))
            L.append(f"| {r['bucket']} | " + " | ".join(cells) + " |")
        L.append("")
    L += [f"### Suggested minimums (highest k that >= {int(res['min_share'] * 100)}% of Top-5% lineups held)", head, sep]
    for r in res["minimums"]:
        L.append(f"| {r['bucket']} | " + " | ".join(
            (str(r["cells"][str(g)]["k"]) if r["cells"][str(g)]["k"] else "off") for g in sizes) + " |")
    jt = res.get("joint") or {}
    if jt:
        L.append("| ALL minimums at once: share of Top-1% lineups that pass | " + " | ".join(
            (f"{100 * jt[str(g)]['Top 1%']:.0f}%" if str(g) in jt else "-") for g in sizes) + " |")
        L.append("| ALL minimums at once: share of the field that passes | " + " | ".join(
            (f"{100 * jt[str(g)]['Field']:.0f}%" if str(g) in jt else "-") for g in sizes) + " |")
    return "\n".join(L)


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else HERE
    print(render_text(build(root)))
