"""learning_report.py - the "what happened?" report behind the web app's Learning tab.

WHAT IT DOES
  Pick a finished slate (one that has results.csv in slate_archive\\<slate>\\) and it answers, in one page,
  why your lineups did or did not cash:
    1. Where the cash line was, and where your lineups landed against it.
    2. Which players were in the cashing lineups, versus the whole field, versus your lineups.
    3. The "chalk core" table: how often entries cashed by how many core players they held (field vs you).
    4. Low-owned players that were in the top lineups and what you held of them (and whether they were in your pool).
    5. Your biggest overweights versus the field and whether they hit their projection.
    6. Biggest projection misses and ownership-estimate misses.
    ...plus a few plain-language takeaways written from those numbers.

SAFE BY DESIGN
  Reads only slate_archive\\<slate>\\results.csv and slate_archive\\<slate>\\<build>\\{lineups,pool}.csv.
  Writes nothing.  It never touches the optimizer, the archive or the training data.

USAGE
  From the web app: the Learning tab.
  From a command prompt (testing):   python learning_report.py 137016 [entered|<build folder name>]
"""
import json
import math
import os
import re
import sys
import threading
from datetime import datetime

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ARCHIVE = os.path.join(HERE, "slate_archive")
_ID = re.compile(r"\((\d+-\d+)\)")
_BUILD = re.compile(r"^\d{8}_\d{6}")
_LOCK = threading.Lock()
_CACHE = {}          # slate id -> (signature, parsed results)
_HEAD = {}           # slate id -> (signature, header dict)
_MAX_CACHED = 3


# --------------------------------------------------------------------------- small helpers
def _money(x):
    s = re.sub(r"[^0-9.]", "", str(x if x is not None else ""))
    try:
        return float(s)
    except ValueError:
        return None


def _pct(x):
    s = re.sub(r"[^0-9.]", "", str(x if x is not None else ""))
    try:
        return float(s) / 100.0
    except ValueError:
        return None


def _user():
    try:
        with open(os.path.join(HERE, "web_prefs.json"), encoding="utf-8") as f:
            v = json.load(f).get("fd_username")
        if v:
            return str(v)
    except Exception:
        pass
    return "icemamba"


def _sig(path):
    try:
        st = os.stat(path)
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _slate_ids():
    if not os.path.isdir(ARCHIVE):
        return []
    out = []
    for d in os.listdir(ARCHIVE):
        if os.path.isfile(os.path.join(ARCHIVE, d, "results.csv")):
            out.append(d)
    try:
        out.sort(key=lambda s: int(re.sub(r"\D", "", s) or 0), reverse=True)
    except Exception:
        out.sort(reverse=True)
    return out


def _build_time(name):
    try:
        return datetime.strptime(name[:15], "%Y%m%d_%H%M%S")
    except ValueError:
        return None


def _build_label(name):
    t = _build_time(name)
    if not t:
        return name
    h = t.strftime("%I:%M %p").lstrip("0")
    return f"{t.month}/{t.day} {h}"


def _builds(slate_id):
    sdir = os.path.join(ARCHIVE, slate_id)
    out = []
    try:
        names = sorted(os.listdir(sdir))
    except OSError:
        return out
    for n in names:
        if _BUILD.match(n) and os.path.isfile(os.path.join(sdir, n, "lineups.csv")):
            out.append(n)
    return out


SNAPS = os.path.join(ARCHIVE, "unsorted", "entries_snapshots")


def _swaps(slate_id):
    """12/1: late-swap exports saved by the app (entries_<stamp>_swapexport_<hash>.csv) for this slate, oldest first."""
    out = []
    try:
        names = sorted(n for n in os.listdir(SNAPS) if "_swapexport_" in n and n.endswith(".csv"))
    except OSError:
        return out
    for n in names:
        try:
            with open(os.path.join(SNAPS, n), encoding="utf-8-sig") as f:
                f.readline(); row = f.readline().split(",")
            if len(row) > 4 and row[4].split(":")[0].startswith(f"{slate_id}-"):
                out.append(n)
        except OSError:
            pass
    return out


def _swap_label(n):
    m = re.search(r"entries_(\d{8}_\d{6})_", n)
    t = _build_time(m.group(1)) if m else None
    return (f"{t.month}/{t.day} {t.strftime('%I:%M %p').lstrip('0')} late swap" if t else n)


def _read_swap(n):
    lus = []
    try:
        import csv
        with open(os.path.join(SNAPS, os.path.basename(n)), encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))[1:]     # rows are wider than the header (FD's player list on the right)
        for r in rows:
            if not r or not r[0].strip().isdigit():
                continue
            lu = [x.split(":")[0].strip() for x in r[4:13] if x.strip()]
            if len(lu) == 9:
                lus.append(lu)
    except Exception:
        pass
    return lus


def _f(x, nd=1):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if math.isfinite(v) else None


# --------------------------------------------------------------------------- slate list
def _header(slate_id):
    rp = os.path.join(ARCHIVE, slate_id, "results.csv")
    sig = _sig(rp)
    hit = _HEAD.get(slate_id)
    if hit and hit[0] == sig:
        return hit[1]
    info = {}
    try:
        raw = pd.read_csv(rp, nrows=60, usecols=["Contest Info", "Contest Value"], dtype=str, encoding="utf-8-sig")
        info = dict(zip(raw["Contest Info"].dropna(), raw["Contest Value"].dropna()))
    except Exception:
        pass
    m = re.match(r"(\d{4}-\d\d-\d\d)", str(info.get("Start Time", "")))
    head = dict(contest=str(info.get("Contest Name", "")), date=m.group(1) if m else "", slate=str(info.get("Slate", "")))
    _HEAD[slate_id] = (sig, head)
    return head


def list_slates():
    out = []
    for sid in _slate_ids():
        h = _header(sid)
        builds = [dict(name=b, label=_build_label(b)) for b in _builds(sid)]
        builds += [dict(name="swap:" + n, label=_swap_label(n), swap=True) for n in _swaps(sid)]
        title = " | ".join(x for x in (sid, h.get("date", ""), h.get("contest", "")) if x)
        out.append(dict(id=sid, title=title, contest=h.get("contest", ""), date=h.get("date", ""), builds=builds))
    return dict(slates=out, user=_user())


# --------------------------------------------------------------------------- parse one results file
def _load(slate_id):
    rp = os.path.join(ARCHIVE, slate_id, "results.csv")
    sig = _sig(rp)
    with _LOCK:
        hit = _CACHE.get(slate_id)
        if hit and hit[0] == sig:
            return hit[1]
    want = ["Rank", "EntryName", "Points", "Lineup", "Won", "Player", "%Drafted", "FPTS", "Salary",
            "Contest Info", "Contest Value", "Prize Rank", "Prize Payout"]
    head = pd.read_csv(rp, nrows=0, encoding="utf-8-sig")
    cols = [c for c in want if c in head.columns]
    raw = pd.read_csv(rp, usecols=cols, dtype=str, low_memory=False, encoding="utf-8-sig")
    if "Points" not in raw.columns or "Lineup" not in raw.columns:
        raise ValueError("results.csv has no Points/Lineup columns")

    info = {}
    if "Contest Info" in raw.columns:
        info = dict(zip(raw["Contest Info"].dropna(), raw["Contest Value"].dropna()))
    paid = 0
    if "Prize Rank" in raw.columns and "Prize Payout" in raw.columns:
        for a, b in zip(raw["Prize Rank"], raw["Prize Payout"]):
            if pd.isna(a) or pd.isna(b):
                continue
            nums = [int(x) for x in re.findall(r"\d+", str(a).replace(",", ""))]
            if nums and _money(b) is not None:
                paid = max(paid, nums[-1])

    # player table (the small block beside the entries)
    players = {}
    if "Player" in raw.columns:
        for p, dr, fp, sal in zip(raw["Player"], raw.get("%Drafted", [None] * len(raw)),
                                  raw.get("FPTS", [None] * len(raw)), raw.get("Salary", [None] * len(raw))):
            m = _ID.search(str(p))
            if not m:
                continue
            nm = str(p)[:m.start()].strip()
            players[m.group(1)] = dict(name=nm, drafted=_pct(dr), fpts=_money(fp) if fp is not None and not pd.isna(fp) else None,
                                       salary=_money(sal) if sal is not None and not pd.isna(sal) else None)

    ent = raw[raw["Lineup"].notna()].copy()
    ent["_pts"] = pd.to_numeric(ent["Points"], errors="coerce")
    ent["_rank"] = pd.to_numeric(ent["Rank"], errors="coerce")
    ent = ent[ent["_pts"].notna() & ent["_rank"].notna()].sort_values(["_rank"], kind="stable").reset_index(drop=True)
    N = len(ent)
    width = 9
    id_index, ids = {}, []
    M = np.full((N, width), -1, dtype=np.int32)
    for i, s in enumerate(ent["Lineup"].values):
        for j, pid in enumerate(_ID.findall(s)[:width]):
            k = id_index.get(pid)
            if k is None:
                k = len(ids)
                id_index[pid] = k
                ids.append(pid)
            M[i, j] = k
    won = ent["Won"].map(lambda v: _money(v) or 0.0).values.astype(float) if "Won" in ent.columns else np.zeros(N)
    names = ent["EntryName"].astype(str).str.lower().values if "EntryName" in ent.columns else np.array([""] * N)
    parsed = dict(N=N, M=M, ids=ids, id_index=id_index, rank=ent["_rank"].values.astype(int),
                  pts=ent["_pts"].values.astype(float), won=won, names=names, players=players, info=info, paid=paid,
                  fee=_money(info.get("Entry Fee")), contest=str(info.get("Contest Name", "")))
    with _LOCK:
        _CACHE[slate_id] = (sig, parsed)
        while len(_CACHE) > _MAX_CACHED:
            _CACHE.pop(next(iter(_CACHE)))
    return parsed


# --------------------------------------------------------------------------- archived builds
def _read_build(slate_id, build):
    """-> (lineups: list of lists of player ids, pool: dict id -> dict(name, salary, proj, own))"""
    bdir = os.path.join(ARCHIVE, slate_id, build)
    lineups, pool = [], {}
    try:
        L = pd.read_csv(os.path.join(bdir, "lineups.csv"), dtype={"player_id": str})
        for _, g in L.groupby("lineup", sort=True):
            lineups.append([str(x) for x in g["player_id"].tolist()])
    except Exception:
        pass
    try:
        Pl = pd.read_csv(os.path.join(bdir, "pool.csv"), dtype={"player_id": str})
        for _, r in Pl.iterrows():
            pool[str(r["player_id"])] = dict(name=str(r.get("name", "")), salary=_f(r.get("salary"), 0),
                                             proj=_f(r.get("projection")), own=_f(r.get("ownership"), 4))
    except Exception:
        pass
    return lineups, pool


# --------------------------------------------------------------------------- the report
def report(slate_id, source="entered"):
    sid = re.sub(r"[^0-9A-Za-z_\-]", "", str(slate_id or ""))
    if not sid or not os.path.isfile(os.path.join(ARCHIVE, sid, "results.csv")):
        return dict(ok=False, message="That slate has no results.csv yet. Import results first.")
    P = _load(sid)
    N, M, ids, rank, pts = P["N"], P["M"], P["ids"], P["rank"], P["pts"]
    if N < 20:
        return dict(ok=False, message="The results file has too few entries to analyze.")
    players = P["players"]
    fee = P["fee"] or 0.0
    paid = int(P["paid"] or 0)
    K = len(ids)

    builds = _builds(sid)
    user = _user()
    ul = user.lower()
    mine_mask = np.array([(n == ul) or n.startswith(ul + " (") for n in P["names"]])

    # ---- which lineups are "mine"
    label = ""
    ref_build = None
    notes = []
    if source in ("", "entered", None):
        idx = np.where(mine_mask)[0]
        if len(idx) == 0:
            return dict(ok=False, message=f"No entries named '{user}' were found in this results file. "
                                          "Pick one of your archived builds in the second dropdown to see how it would have done.",
                        builds=[dict(name=b, label=_build_label(b)) for b in builds])
        mine_M = M[idx]
        mine_pts, mine_rank, mine_won = pts[idx], rank[idx], P["won"][idx]
        label = f"Your {len(idx)} entered lineups"
        # find the archived build they came from (for projections / pool)
        keys = {frozenset(int(x) for x in r if x >= 0) for r in mine_M}
        best, best_n = None, 0
        for b in builds:
            lus, _ = _read_build(sid, b)
            n = sum(1 for lu in lus if frozenset(P["id_index"].get(x, -1) for x in lu) in keys)
            if n > best_n:
                best, best_n = b, n
        ref_build = best or (builds[-1] if builds else None)
        if ref_build and best_n:
            label += f" (mostly from the {_build_label(ref_build)} build)"
    else:
        is_swap = str(source).startswith("swap:")
        b = os.path.basename(str(source)[5:] if is_swap else str(source))
        if is_swap:
            if b not in _swaps(sid):
                return dict(ok=False, message="That late-swap export was not found for this slate.")
            lus = _read_swap(b)
            ref_build = builds[-1] if builds else None
        else:
            if b not in builds:
                return dict(ok=False, message="That build was not found in the archive for this slate.")
            lus, _ = _read_build(sid, b)
            ref_build = b
        local_index = dict(P["id_index"])
        rows, rp, rr = [], [], []
        fp = {pid: (v["fpts"] or 0.0) for pid, v in players.items()}
        order = np.sort(pts)
        won_sorted = P["won"][np.argsort(-pts, kind="stable")]   # payout at each finishing place, best first
        mw = []
        for lu in lus:
            if len(lu) < 8:
                continue
            sc = round(sum(fp.get(x, 0.0) for x in lu), 1)
            greater = N - int(np.searchsorted(order, sc, side="right"))
            rp.append(sc)
            rr.append(greater + 1)
            mw.append(float(won_sorted[greater]) if greater < N else 0.0)
            r = np.full(M.shape[1], -1, dtype=np.int32)
            for j, x in enumerate(lu[:M.shape[1]]):
                if x not in local_index:
                    local_index[x] = len(local_index)
                r[j] = local_index[x]
            rows.append(r)
        if not rows:
            return dict(ok=False, message="That build has no lineups.")
        mine_M = np.array(rows)
        mine_pts, mine_rank, mine_won = np.array(rp), np.array(rr), np.array(mw)
        K = max(K, len(local_index))
        # ids for names of players nobody drafted
        inv = {v: k for k, v in local_index.items()}
        ids = [inv[i] for i in range(len(inv))]
        label = (f"{_swap_label(b)} export ({len(rows)} lineups) - what-if, scored as exported" if is_swap
                 else f"{_build_label(b)} build ({len(rows)} lineups) - what-if, NOT what you entered")
        notes.append("This is a what-if. Prizes are estimated from the real payout at the place each lineup would have taken.")

    n_mine = len(mine_pts)
    pool = {}
    if ref_build:
        _, pool = _read_build(sid, ref_build)

    def nm(pid):
        v = players.get(pid)
        if v and v["name"]:
            return v["name"]
        return pool.get(pid, {}).get("name") or pid

    # ---- headline numbers
    cash_mask = (rank <= paid) if paid else np.zeros(N, dtype=bool)
    n_cash_field = int(cash_mask.sum())
    cash_line = float(pts[cash_mask].min()) if n_cash_field else None
    top_n = int(min(N, max(math.ceil(N * 0.01), 20)))
    top_line = float(pts[:top_n].min())
    median = float(np.median(pts))
    my_cash = (mine_rank <= paid) if paid else np.zeros(n_mine, dtype=bool)
    won_total = float(mine_won.sum())
    cost = n_mine * fee
    head = dict(
        contest=P["contest"], slate=sid, entries=N, fee=fee, paid_places=paid, cash_line=_f(cash_line),
        top_label=f"top {top_n:,} lineups", top_line=_f(top_line), field_median=_f(median), field_mean=_f(pts.mean()),
        top_score=_f(pts.max()),
        mine=n_mine, mine_avg=_f(mine_pts.mean()), mine_best_rank=int(mine_rank.min()), mine_best_score=_f(mine_pts.max()),
        mine_cashed=int(my_cash.sum()), mine_won=_f(won_total, 2), mine_cost=_f(cost, 2), mine_net=_f(won_total - cost, 2),
        gap_to_line=_f(cash_line - mine_pts.mean()) if cash_line else None,
        gap_to_median=_f(median - mine_pts.mean()),
    )
    bands = None
    if cash_line is not None:
        d = cash_line - mine_pts
        bands = [dict(label="Cashed", n=int(my_cash.sum())),
                 dict(label="Missed by 0-10 pts", n=int(((~my_cash) & (d <= 10)).sum())),
                 dict(label="Missed by 10-20 pts", n=int(((~my_cash) & (d > 10) & (d <= 20)).sum())),
                 dict(label="Missed by 20-40 pts", n=int(((~my_cash) & (d > 20) & (d <= 40)).sum())),
                 dict(label="Missed by 40+ pts", n=int(((~my_cash) & (d > 40)).sum()))]

    # ---- exposures
    def expo(Msub):
        n = len(Msub)
        flat = Msub[Msub >= 0]
        cnt = np.bincount(flat, minlength=K).astype(float)
        return cnt / max(n, 1)

    field_e = expo(M)
    cash_e = expo(M[cash_mask]) if n_cash_field else np.zeros(K)
    top_e = expo(M[:top_n])
    mine_e = expo(mine_M)

    def pinfo(k):
        pid = ids[k]
        v = players.get(pid, {})
        pl = pool.get(pid)
        return dict(name=nm(pid), salary=_f(v.get("salary"), 0) or (pl or {}).get("salary"), fpts=_f(v.get("fpts")),
                    proj=(pl or {}).get("proj"), own_est=(pl or {}).get("own"), in_pool=pl is not None)

    def row(k):
        d = pinfo(k)
        d.update(field=_f(field_e[k] * 100, 0), cashers=_f(cash_e[k] * 100, 0), top=_f(top_e[k] * 100, 0), mine=_f(mine_e[k] * 100, 0))
        return d

    # ---- who was in the cashing lineups
    who = []
    if n_cash_field:
        lift = cash_e - field_e
        for k in np.argsort(-lift)[:10]:
            if lift[k] > 0.05:
                who.append(row(int(k)))

    # ---- chalk core
    core_tbl, core_names = None, []
    if n_cash_field:
        cand = np.where((cash_e >= 0.60) & (field_e >= 0.20))[0]
        cand = cand[np.argsort(-cash_e[cand])][:6]
        if len(cand) >= 2:
            core_names = [nm(ids[k]) for k in cand]
            hf = np.isin(M, cand).sum(axis=1)
            hm = np.isin(mine_M, cand).sum(axis=1)
            rows = []
            for h in range(len(cand), -1, -1):
                f_n = int((hf == h).sum())
                m_n = int((hm == h).sum())
                if f_n == 0 and m_n == 0:
                    continue
                rows.append(dict(hits=h, field_n=f_n, field_pct=_f(f_n / N * 100), field_cash=_f(cash_mask[hf == h].mean() * 100) if f_n else None,
                                 mine_n=m_n, mine_cash=_f(my_cash[hm == h].mean() * 100) if m_n else None,
                                 mine_cashed=int(my_cash[hm == h].sum())))
            core_tbl = dict(players=core_names, rows=rows, k=len(cand),
                            field_all_pct=_f((hf == len(cand)).mean() * 100), mine_all_pct=_f((hm == len(cand)).mean() * 100),
                            mine_all_n=int((hm == len(cand)).sum()))

    # ---- low-owned players in the top lineups that you missed
    low = []
    sel = np.where((field_e <= 0.20) & (top_e >= 0.30) & (top_e - field_e >= 0.20))[0]
    for k in sel[np.argsort(-(top_e[sel] - field_e[sel]))][:8]:
        low.append(row(int(k)))

    # ---- your biggest overweights vs the field
    over = []
    sel = np.where(((mine_e - field_e) >= 0.10) & (mine_e >= 0.15))[0]
    for k in sel[np.argsort(-(mine_e[sel] - field_e[sel]))][:10]:
        d = row(int(k))
        d["diff"] = _f(d["fpts"] - d["proj"]) if d.get("fpts") is not None and d.get("proj") is not None else None
        over.append(d)

    # ---- biggest projection misses (players the field actually used)
    misses = []
    if pool:
        cand = []
        for pid, pl in pool.items():
            v = players.get(pid)
            if not v or v.get("fpts") is None or pl.get("proj") is None:
                continue
            k = P["id_index"].get(pid)
            fe = field_e[k] if k is not None and k < len(field_e) else (v.get("drafted") or 0)
            if fe < 0.05 and (v.get("drafted") or 0) < 0.05:
                continue
            cand.append((v["fpts"] - pl["proj"], pid, k))
        cand.sort(key=lambda t: t[0])
        pick = cand[:5] + cand[-5:][::-1]
        for diff, pid, k in pick:
            kk = P["id_index"].get(pid)
            misses.append(dict(name=nm(pid), salary=_f(players[pid].get("salary"), 0), proj=pool[pid]["proj"], fpts=_f(players[pid]["fpts"]),
                               diff=_f(diff), field=_f((field_e[kk] if kk is not None else 0) * 100, 0),
                               mine=_f((mine_e[kk] if kk is not None and kk < len(mine_e) else 0) * 100, 0)))

    # ---- ownership estimate check
    own = []
    if pool:
        cand = []
        for pid, pl in pool.items():
            v = players.get(pid)
            if not v or v.get("drafted") is None or pl.get("own") is None:
                continue
            est = pl["own"] if pl["own"] <= 1.5 else pl["own"] / 100.0
            d = est - v["drafted"]
            if abs(d) >= 0.10 and max(est, v["drafted"]) >= 0.08:
                cand.append((abs(d), pid, est, v["drafted"]))
        cand.sort(reverse=True)
        for _, pid, est, act in cand[:8]:
            own.append(dict(name=nm(pid), est=_f(est * 100, 0), actual=_f(act * 100, 0), diff=_f((est - act) * 100, 0)))

    # ---- plain-language takeaways (numbers only, no guessing at causes)
    tk = []
    if cash_line is not None:
        tk.append(f"The cash line was {cash_line:.1f} points (field median {median:.1f}). Your lineups averaged {mine_pts.mean():.1f}, "
                  f"{abs(cash_line - mine_pts.mean()):.1f} {'below' if cash_line > mine_pts.mean() else 'above'} the line; "
                  f"{int(my_cash.sum())} of {n_mine} cashed ({my_cash.mean() * 100:.0f}%).")
    allc = [r for r in who if r["cashers"] is not None and r["cashers"] >= 90]
    if allc:
        tk.append("In 90%+ of cashing lineups: " + ", ".join(f"{r['name']} (you {r['mine']:.0f}% vs field {r['field']:.0f}%)" for r in allc) + ".")
    if core_tbl:
        full = [r for r in core_tbl["rows"] if r["hits"] == core_tbl["k"]]
        fc = full[0]["field_cash"] if full and full[0]["field_cash"] is not None else None
        tk.append(f"{core_tbl['k']} players were common to most cashing lineups ({', '.join(core_names)}). "
                  f"{core_tbl['field_all_pct']:.1f}% of the field held all of them" + (f" and {fc:.0f}% of those cashed" if fc is not None else "")
                  + f"; {core_tbl['mine_all_pct']:.1f}% of your lineups held all of them ({core_tbl['mine_all_n']} of {n_mine}).")
    if low:
        tk.append("Low-owned players that were in the top lineups: " + ", ".join(
            f"{r['name']} (field {r['field']:.0f}%, top {r['top']:.0f}%, you {r['mine']:.0f}%" + (", in your pool)" if r["in_pool"] else ", NOT in your pool)")
            if pool else f"{r['name']} (field {r['field']:.0f}%, top {r['top']:.0f}%, you {r['mine']:.0f}%)" for r in low[:4]) + ".")
    miss_over = [r for r in over if r.get("diff") is not None and r["diff"] <= -5]
    if miss_over:
        tk.append("Your biggest overweights that missed their projection: " + ", ".join(
            f"{r['name']} (you {r['mine']:.0f}% vs field {r['field']:.0f}%, {r['diff']:+.1f})" for r in miss_over[:4]) + ".")
    tk.append("This is one slate. Look for the same pattern across several before changing a setting.")

    return dict(ok=True, label=label, source=("entered" if source in ("", "entered", None) else source), notes=notes, head=head, bands=bands,
                who=who, core=core_tbl, low=low, over=over, misses=misses, own=own, takeaways=tk,
                has_pool=bool(pool), ref_build=_build_label(ref_build) if ref_build else None,
                builds=[dict(name=b, label=_build_label(b)) for b in builds])


if __name__ == "__main__":
    sl = sys.argv[1] if len(sys.argv) > 1 else (_slate_ids() or [""])[0]
    src = sys.argv[2] if len(sys.argv) > 2 else "entered"
    print(json.dumps(report(sl, src), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
