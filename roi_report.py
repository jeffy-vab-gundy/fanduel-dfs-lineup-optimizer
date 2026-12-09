"""roi_report.py (12/5 ~2 PM ET, owner: "add a tab to the web app with the overall ROI, weekly ROI, and weekly held out ROI
(any single lineup over $50 return), biggest slate win of the week. In both actual monetary numbers and percentage").
Read-only: feeds the web app's ROI tab (/api/roi).

Money is what FanDuel actually paid: the "Won" column of your entries in every slate_archive/<sid>/results.csv (ties already
split by FanDuel), cost = your entries x that contest's entry fee.  Slates whose results file has no Won column (136036,
136166) are listed but left out of the totals.
  ROI          = (won - spent) / spent
  held-out ROI = the same with every single lineup that returned more than $50 taken out of "won" (its entry fee stays in
                 "spent"): what the week looks like without the rare big hit.
  week         = Monday-Sunday, by the slate's game date.
  biggest slate win of the week = the slate with the highest net (won - spent) that week.
Cached in field_data/roi_report.json, rebuilt whenever a results.csv is added or changes (so it refreshes on every import).
"""
import datetime as dt
import glob
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
USER = "icemamba"
BIG = 50.0                     # a single lineup returning more than this is "held out"


def _slate_date(root, sid):
    import pandas as pd
    runs = sorted(glob.glob(os.path.join(root, "slate_archive", str(sid), "*", "slate.csv")))
    for r in runs:
        try:
            d = pd.read_csv(r, nrows=20)
            d.columns = [str(x).strip().lower() for x in d.columns]
            if "game_date" in d.columns:
                v = pd.to_datetime(d["game_date"], errors="coerce").dropna()
                if len(v):
                    return v.iloc[0].date()
        except Exception:
            continue
    if runs:
        f = os.path.basename(os.path.dirname(runs[-1]))
        try:
            return dt.date(int(f[:4]), int(f[4:6]), int(f[6:8]))
        except ValueError:
            pass
    return None


def _money(s):
    import pandas as pd
    return pd.to_numeric(s.astype(str).str.replace(r"[^0-9.\-]", "", regex=True), errors="coerce").fillna(0.0)


def _slate(root, rp, user):
    """one slate: entries, fee, cost, won, lineups over $BIG; None when you have no entries in it."""
    import pandas as pd
    sid = os.path.basename(os.path.dirname(rp))
    want = ("EntryName", "Lineup", "Won", "Contest Info", "Contest Value", "Rank")
    rd = pd.read_csv(rp, low_memory=False, encoding="utf-8-sig", usecols=lambda c: c in want)
    nm = rd["EntryName"].astype(str).str.lower()
    u = user.lower()
    mine = rd[(nm.str.startswith(u + " (") | (nm == u)) & rd["Lineup"].notna()]
    if not len(mine):
        return None
    fee, name = 0.05, ""
    if "Contest Info" in rd.columns and "Contest Value" in rd.columns:
        for k, v in rd[["Contest Info", "Contest Value"]].dropna().astype(str).itertuples(index=False):
            k = k.strip().lower()
            if k == "entry fee":
                try:
                    fee = float(re.sub(r"[^0-9.]", "", v)) or fee
                except ValueError:
                    pass
            elif k == "contest name":
                name = v.strip()
    d = _slate_date(root, sid)
    row = dict(id=sid, date=d.isoformat() if d else "", contest=name, entries=int(len(mine)), fee=fee,
               spent=round(len(mine) * fee, 2), won=None, net=None, roi=None, cashed=None, best_lineup=None,
               big=[], best_rank=None)
    try:
        row["best_rank"] = int(pd.to_numeric(mine["Rank"], errors="coerce").min())
    except Exception:
        pass
    if "Won" not in rd.columns:
        return row                                   # no payout data in this results file
    w = _money(mine["Won"])
    row.update(won=round(float(w.sum()), 2), cashed=int((w > 0).sum()), best_lineup=round(float(w.max()), 2),
               big=[round(float(x), 2) for x in sorted(w[w > BIG], reverse=True)])
    row["net"] = round(row["won"] - row["spent"], 2)
    row["roi"] = row["net"] / row["spent"] if row["spent"] else None
    return row


def _totals(rows):
    ok = [r for r in rows if r["won"] is not None]
    spent = round(sum(r["spent"] for r in ok), 2)
    won = round(sum(r["won"] for r in ok), 2)
    held_amt = round(sum(sum(r["big"]) for r in ok), 2)
    hwon = round(won - held_amt, 2)
    best = max(ok, key=lambda r: r["net"]) if ok else None
    return dict(slates=len(ok), entries=sum(r["entries"] for r in ok), spent=spent, won=won, net=round(won - spent, 2),
                roi=(won - spent) / spent if spent else None,
                held_n=sum(len(r["big"]) for r in ok), held_amt=held_amt, held_won=hwon, held_net=round(hwon - spent, 2),
                held_roi=(hwon - spent) / spent if spent else None,
                cashed=sum(r["cashed"] or 0 for r in ok),
                best=None if best is None else dict(id=best["id"], date=best["date"], spent=best["spent"], won=best["won"],
                                                    net=best["net"], roi=best["roi"], contest=best["contest"]))


def build(root=HERE, user=USER):
    files = sorted(glob.glob(os.path.join(root, "slate_archive", "*", "results.csv")))
    rows = []
    for rp in files:
        try:
            r = _slate(root, rp, user)
        except Exception:
            r = None
        if r is not None:
            rows.append(r)
    rows.sort(key=lambda r: (r["date"], r["id"]))
    weeks = {}
    for r in rows:
        if not r["date"]:
            continue
        d = dt.date.fromisoformat(r["date"])
        mon = d - dt.timedelta(days=d.weekday())
        weeks.setdefault(mon, []).append(r)
    wk = []
    for mon in sorted(weeks, reverse=True):
        t = _totals(weeks[mon])
        t.update(start=mon.isoformat(), end=(mon + dt.timedelta(days=6)).isoformat(),
                 label=f"{mon:%m/%d} - {mon + dt.timedelta(days=6):%m/%d}", n_listed=len(weeks[mon]),
                 no_payout=[r["id"] for r in weeks[mon] if r["won"] is None])
        wk.append(t)
    last = max((r["date"] for r in rows if r["won"] is not None), default="")
    return dict(ok=bool(rows), built=dt.datetime.now().isoformat(timespec="seconds"), as_of=last, user=user, big=BIG,
                overall=_totals(rows), weeks=wk, slates=list(reversed(rows)),
                no_payout=[r["id"] for r in rows if r["won"] is None])


def _stamp(root):
    out = []
    for rp in sorted(glob.glob(os.path.join(root, "slate_archive", "*", "results.csv"))):
        try:
            st = os.stat(rp)
            out.append(f"{os.path.basename(os.path.dirname(rp))}:{int(st.st_mtime)}:{st.st_size}")
        except OSError:
            pass
    return "|".join(out)


def get(root=HERE, user=USER):
    """cached report; rebuilt when any results.csv is added or changed."""
    path = os.path.join(root, "field_data", "roi_report.json")
    stamp = _stamp(root)
    try:
        with open(path, encoding="utf-8") as f:
            c = json.load(f)
        if c.get("stamp") == stamp and c.get("user") == user and c.get("big") == BIG:
            return c
    except Exception:
        pass
    res = build(root, user)
    res["stamp"] = stamp
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
    except Exception:
        pass
    return res


if __name__ == "__main__":
    r = build()
    o = r["overall"]
    print(f"overall {o['slates']} slates: spent ${o['spent']:.2f} won ${o['won']:.2f} net {o['net']:+.2f} ROI {o['roi']:+.1%} | "
          f"held-out ({o['held_n']} lineups > ${BIG:.0f}, ${o['held_amt']:.2f}) net {o['held_net']:+.2f} ROI {o['held_roi']:+.1%}")
    for w in r["weeks"]:
        if not w["slates"]:
            print(f"  {w['label']}: no payout data ({', '.join(w['no_payout'])})")
            continue
        b = w["best"]
        print(f"  {w['label']}: {w['slates']} slates spent ${w['spent']:.2f} won ${w['won']:.2f} ROI {w['roi']:+.1%} | held-out "
              f"ROI {w['held_roi']:+.1%} ({w['held_n']} held) | best {b['id']} {b['date']} net {b['net']:+.2f} ({b['roi']:+.1%})"
              + (f" | no payout data: {w['no_payout']}" if w["no_payout"] else ""))
    print("no payout data:", r["no_payout"])
