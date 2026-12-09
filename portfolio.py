"""portfolio.py - "what am I actually holding?" after a late swap (12/1).

The build's lineups (app.results) never change after a swap, so before this the Lineups / Players / Field tabs and
Check my build kept showing the ORIGINAL build. This module gives the app one CURRENT PORTFOLIO:
  - entries file uploaded on the Swap tab (what is on FanDuel), with the latest swap plan applied when there is one
  - saved to slate_archive/<fd slate id>/portfolio_current.json (and a copy in the swap snapshot folder), so it
    survives a restart; it is only used while it is newer than the build the app restored and is the same slate.
Read-only toward builds and settings: it never changes a lineup, a setting or the swap itself."""
import glob
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARCHIVE = os.path.join(HERE, "slate_archive")
_DISK = {"key": None, "data": None}


def _sid(ids):
    from collections import Counter
    c = Counter(str(i).split("-")[0] for i in ids if i and "-" in str(i))
    return c.most_common(1)[0][0] if c else None


def _from_swap(app):
    """Current portfolio from the in-memory Swap tab state, or None."""
    import late_swap
    sw = getattr(app, "swap", None) or {}
    ent = sw.get("entries")
    if not ent:
        return None
    labels = sw.get("labels") or [n for n, _ in app.settings.slots()]
    res = sw.get("result")
    new_ids = (res or {}).get("new_ids") or {}
    names = dict((res or {}).get("names_by_id") or {})
    before, after, rows = [], [], []
    for r, row in enumerate(ent["rows"][1:]):
        ids = [late_swap.cell_id(row[c]) if len(row) > c else None for c in ent["slot_cols"]]
        if not any(ids):
            continue
        for c, pid in zip(ent["slot_cols"], ids):           # "id:Name" cells carry the name
            if pid and pid not in names and len(row) > c and ":" in row[c]:
                names[pid] = row[c].split(":", 1)[1].strip()
    for row in ent["rows"][1:]:                            # FanDuel's player list (far-right "id:Name" column)
        for cell in row[max(ent["slot_cols"]) + 1:]:
            if ":" in cell:
                pid = late_swap.cell_id(cell)
                if pid and pid not in names and cell.split(":", 1)[0].strip() == pid:
                    names[pid] = cell.split(":", 1)[1].strip()
                break
    for r, row in enumerate(ent["rows"][1:]):
        ids = [late_swap.cell_id(row[c]) if len(row) > c else None for c in ent["slot_cols"]]
        if not any(ids):
            continue
        before.append(ids)
        after.append(list(new_ids.get(r, ids)))
        rows.append(r + 1)
    if not before:
        return None
    roi = {}
    for p in (res or {}).get("plan") or []:
        roi[p["entry"]] = p.get("roi_after")
    return dict(labels=labels, before=before, after=after, entry=rows, names=names, roi=[roi.get(e) for e in rows],
                swapped=bool(res), stamp=sw.get("port_stamp") or time.strftime("%Y%m%d_%H%M%S"),
                file=sw.get("name", ""), slate=_sid([x for l in before for x in l]))


def save(app, folder=None, log=print):
    """Write the current portfolio to slate_archive/<sid>/portfolio_current.json (+ a copy in the swap folder)."""
    try:
        sw = getattr(app, "swap", None) or {}
        sw["port_stamp"] = time.strftime("%Y%m%d_%H%M%S")
        sw["port_t"] = time.time()
        P = _from_swap(app)
        if not P or not P["slate"]:
            return None
        d = os.path.join(ARCHIVE, str(P["slate"]))
        os.makedirs(d, exist_ok=True)
        txt = json.dumps(P, indent=1)
        for f in [os.path.join(d, "portfolio_current.json")] + ([os.path.join(folder, "portfolio.json")] if folder else []):
            tmp = f + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(txt)
            os.replace(tmp, f)
        _DISK["key"] = None
        return P
    except Exception as e:
        log(f"(current portfolio not saved: {type(e).__name__}: {e})")
        return None


def _pool_sid(pool):
    try:
        return _sid([p.player_id for p in pool.all_players() if getattr(p, "player_id", None)])
    except Exception:
        return None


def _from_disk(app):
    res = getattr(app, "results", None)
    pool = getattr(res, "pool", None)
    sid = _pool_sid(pool) if pool is not None else None
    if not sid:
        return None
    f = os.path.join(ARCHIVE, sid, "portfolio_current.json")
    if not os.path.exists(f):
        return None
    mt = os.path.getmtime(f)
    built = getattr(app, "_built_at", None)               # a build made after the swap replaces the portfolio
    if built and built > mt:
        return None
    key = (f, mt)
    if _DISK["key"] != key:
        try:
            with open(f, encoding="utf-8") as fh:
                _DISK["data"] = json.load(fh)
            _DISK["key"] = key
        except Exception:
            return None
    return _DISK["data"]


def current(app):
    """The current portfolio dict, or None when the app has only the build (no entries uploaded / saved)."""
    P = None
    sw = getattr(app, "swap", None) or {}
    built = getattr(app, "_built_at", None)
    try:
        if not (built and built > sw.get("port_t", 0)):   # entries loaded before a newer build are stale
            P = _from_swap(app)
    except Exception:
        P = None
    if P is None:
        P = _from_disk(app)
    if P is None:
        return None
    pool = getattr(getattr(app, "results", None), "pool", None)
    if pool is not None and P.get("slate") and _pool_sid(pool) not in (None, P["slate"]):
        return None                                        # entries from another slate
    return P


def _idmap(pool):
    return {p.player_id: i for i, p in enumerate(pool.all_players()) if getattr(p, "player_id", None)}


def mine_idx(app, pool):
    """Current lineups as player-index rows for this pool (only entries whose players are all in the pool), or None."""
    P = current(app)
    if P is None or pool is None:
        return None
    m = _idmap(pool)
    rows = [[m[x] for x in ids] for ids in P["after"] if ids and all(x in m for x in ids)]
    return np.array(rows, int) if rows else None


def _exp(lus):
    from collections import Counter
    c = Counter(x for ids in lus for x in set(i for i in ids if i))
    n = max(len(lus), 1)
    return {k: 100.0 * v / n for k, v in c.items()}


def lineups(app):
    """Lineups tab rows for the current portfolio, swapped slots marked."""
    P = current(app)
    if P is None:
        return None
    pool = getattr(getattr(app, "results", None), "pool", None) or getattr(app, "preview", None)
    pl = pool.all_players() if pool is not None else []
    m = _idmap(pool) if pool is not None else {}
    out = []
    for k, (b, a) in enumerate(zip(P["before"], P["after"])):
        ps, sal, prj, own, full = [], 0, 0.0, 0.0, True
        for j, pid in enumerate(a):
            i = m.get(pid)
            nm = P["names"].get(pid, pid or "?")
            if i is not None:
                p = pl[i]
                sal += p.salary; prj += p.projection; own += p.ownership * 100
                d = dict(name=p.name, team=p.team, salary=p.salary, proj=p.projection, own=p.ownership * 100,
                         risk=getattr(p, "play_prob", 1.0) < 0.995)
            else:
                full = False
                d = dict(name=nm, team="", salary=None, proj=None, own=None, risk=False)
            d["slot"] = P["labels"][j] if j < len(P["labels"]) else ""
            if j < len(b) and b[j] != pid:
                d["was"] = P["names"].get(b[j], b[j] or "")
            ps.append(d)
        out.append(dict(n=P["entry"][k] if k < len(P["entry"]) else k + 1, salary=sal if full else None,
                        proj=prj, own=own, roi=(P["roi"][k] if k < len(P.get("roi", [])) else None),
                        top1=None, corr=None, changed=sum(1 for x in ps if "was" in x), players=ps))
    return out


def info(app):
    P = current(app)
    if P is None:
        return None
    nch = sum(1 for b, a in zip(P["before"], P["after"]) if b != a)
    st = P.get("stamp", "")
    try:
        when = time.strftime("%I:%M %p", time.strptime(st, "%Y%m%d_%H%M%S")).lstrip("0")
    except Exception:
        when = st
    return dict(n=len(P["after"]), changed=nch, swapped=bool(P.get("swapped")), when=when, file=P.get("file", ""))


def exposure(app):
    """{name: (after %, before %)} for every player in the current portfolio, plus rows for players not in the pool."""
    P = current(app)
    if P is None:
        return None
    ea, eb = _exp(P["after"]), _exp(P["before"])
    out = {}
    for pid in set(ea) | set(eb):
        out[pid] = (ea.get(pid, 0.0), eb.get(pid, 0.0), P["names"].get(pid, pid))
    return out


def summary(app):
    """Swap tab card: biggest exposure moves, and whether minimums / Max Exposure / typed averages still hold."""
    P = current(app)
    if P is None or not P.get("swapped"):
        return None
    s = app.settings
    pool = getattr(getattr(app, "results", None), "pool", None)
    ea, eb = _exp(P["after"]), _exp(P["before"])
    nm = P["names"]
    moves = sorted(((pid, eb.get(pid, 0.0), ea.get(pid, 0.0)) for pid in set(ea) | set(eb)),
                   key=lambda t: -abs(t[2] - t[1]))
    moves = [dict(name=nm.get(p, p), before=round(b, 1), after=round(a, 1)) for p, b, a in moves if abs(a - b) >= 0.5][:10]
    checks = []
    lim = getattr(s, "player_limits", {}) or {}
    byname = {}
    for pid, v in ea.items():
        byname[nm.get(pid, pid)] = v
    bbn = {nm.get(pid, pid): v for pid, v in eb.items()}
    miss = []
    for name, v in lim.items():
        mn = float((v or [0])[0] or 0)
        if mn > 0 and byname.get(name, 0.0) + 1e-6 < 100 * mn:
            miss.append(f"{name} {byname.get(name, 0.0):.0f}% (min {100 * mn:.0f}%, was {bbn.get(name, 0.0):.0f}%)")
    checks.append(dict(ok=not miss, label="Player minimums", text="all met" if not miss else "; ".join(miss[:6])))
    mx = float(getattr(s, "max_exposure", 1.0) or 1.0)
    over = sorted(((nm.get(p, p), v) for p, v in ea.items() if v > 100 * mx + 1e-6), key=lambda t: -t[1])
    checks.append(dict(ok=not over, label=f"Max Exposure {100 * mx:.0f}%",
                       text="held" if not over else ", ".join(f"{n} {v:.0f}%" for n, v in over[:6])))
    if pool is not None:
        try:
            opt = app.opt
            m = _idmap(pool)
            pl = pool.all_players()

            def avg(lus, flag):
                v = [sum(1 for x in ids if x in m and flag(pl[m[x]])) for ids in lus if all(x in m for x in ids)]
                return float(np.mean(v)) if v else None
            for key, lab, flag in (("avg_target_lowown", "Under-5% owned per lineup", lambda p: float(p.ownership or 0) < 0.05),
                                   ("avg_target_mid", "Mid-priced per lineup", opt._is_mid)):
                b, a = avg(P["before"], flag), avg(P["after"], flag)
                if a is None:
                    continue
                t = getattr(s, key, None)
                t = float(t) if t not in (None, "", 0) else None
                ok = True if t is None else abs(a - t) <= 0.15 + 1e-9
                checks.append(dict(ok=ok, label=lab, text=f"{b:.2f} → {a:.2f}" + (f" (target {t:g})" if t is not None else "")))
        except Exception:
            pass
    nch = sum(1 for b, a in zip(P["before"], P["after"]) if b != a)
    return dict(n=len(P["after"]), changed=nch, moves=moves, checks=checks)
