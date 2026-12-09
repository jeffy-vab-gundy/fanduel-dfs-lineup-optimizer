"""
results_import.py - drop in a FanDuel contest results file; everything else is automatic
========================================================================================

    python results_import.py results.csv [more.csv ...]
    python results_import.py --backfill        # grade your ownership on EVERY archived slate

For each results file it
  1. finds the slate you built lineups from (the app archives a copy of every run,
     keyed by the FanDuel slate id that is the prefix of every player id in the results)
  2. adds slate + results to the ownership and projection learning data
     (the same thing the Backtest tab's "Add slate + results" button does)
  3. measures YOUR ownership projections against the real %Drafted and tells you how
     big your typical miss is -> a measured value for the `ownership_error` setting
  4. keeps a running log (ownership_accuracy.csv) so the estimate firms up over slates
"""

import csv
import glob
import json
import os
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ID_TAIL = re.compile(r"\((\d+)-\d+\)\s*$")
ACC_LOG = os.path.join(HERE, "ownership_accuracy.csv")


def results_fd_id(df):
    c = Counter()
    for v in df.get("Player", pd.Series(dtype=str)).dropna().astype(str):
        m = ID_TAIL.search(v)
        if m:
            c[m.group(1)] += 1
    return c.most_common(1)[0][0] if c else None


def _archive_roots(extra=None):
    roots = []
    for r in ([extra] if extra else []) + [os.path.join(HERE, "slate_archive"), "slate_archive",
                                            os.path.join(os.getcwd(), "slate_archive")]:
        if r and os.path.isdir(r) and os.path.abspath(r) not in [os.path.abspath(x) for x in roots]:
            roots.append(r)
    return roots


def find_archived_slate(fd_id, roots=None, results_names=None):
    """Latest archived slate.csv for a FanDuel slate id; falls back to name overlap."""
    roots = roots or _archive_roots()
    best = None
    for root in roots:
        for p in glob.glob(os.path.join(root, str(fd_id), "*", "slate.csv")):
            if best is None or os.path.getmtime(p) > os.path.getmtime(best):
                best = p
    if best:
        return best, "archive (same FanDuel slate id)"
    if results_names:
        want = {re.sub(r"[^a-z]", "", n.lower()) for n in results_names}
        scored = []
        for root in roots:
            for p in glob.glob(os.path.join(root, "*", "*", "slate.csv")):
                try:
                    names = pd.read_csv(p, usecols=lambda c: c.strip().lower() in ("name", "player", "player_name")).iloc[:, 0]
                except Exception:
                    continue
                have = {re.sub(r"[^a-z]", "", str(n).lower()) for n in names}
                if have:
                    scored.append((len(have & want) / max(len(have), 1), p))
        if scored:
            sc, p = max(scored)
            if sc >= 0.8:
                return p, f"archive (player overlap {sc:.0%})"
    return None, "no archived slate found"


def _ownership_estimates(opt, slate_path, settings):
    """YOUR ownership projections for one archived build -> (DataFrame name/salary/est, source) or (None, why).

    The archived pool.csv (same folder as slate.csv) holds the ownership the optimizer actually used,
    i.e. after your learned model - that is the number to grade.  The raw slate.csv column is often
    empty (the projection source supplies none), so it is only the fallback."""
    folder = os.path.dirname(slate_path)
    pool_csv = os.path.join(folder, "pool.csv")
    if os.path.exists(pool_csv):
        try:
            pc = pd.read_csv(pool_csv)
            low = {str(c).strip().lower(): c for c in pc.columns}
            nm = next((low[k] for k in ("name", "player", "nickname") if k in low), None)
            ow, sa = low.get("ownership"), low.get("salary")
            if nm and ow and sa:
                d = pd.DataFrame({"name": pc[nm].astype(str), "salary": pd.to_numeric(pc[sa], errors="coerce"),
                                  "est": pd.to_numeric(pc[ow], errors="coerce")}).dropna()
                if len(d) >= 15:
                    return d, "pool.csv (ownership your model used)"
        except Exception:
            pass
    try:
        pool = opt.DataLoader().load_slate(slate_path, settings, lambda *a: None)
    except Exception as e:
        return None, f"slate file could not be read ({type(e).__name__})"
    given = [p for p in pool if getattr(p, "ownership_given", False)]
    if len(given) < 0.5 * len(pool):
        return None, "no ownership in pool.csv or slate.csv for this build, so your estimates can't be measured"
    d = pd.DataFrame([(p.name, p.salary, float(p.ownership)) for p in given], columns=["name", "salary", "est"])
    return d, "slate.csv ownership column"


def ownership_accuracy(opt, slate_path, settings, results_df):
    """Compare YOUR ownership projections (pool.csv, else slate.csv) with real %Drafted."""
    est_df, src = _ownership_estimates(opt, slate_path, settings)
    if est_df is None:
        return None, src
    pl = results_df[["Player", "%Drafted"]].dropna()
    actual = {}
    for nm, d in zip(pl["Player"].astype(str), pl["%Drafted"].astype(str)):
        nm = ID_TAIL.sub("", nm).strip()
        nm = re.sub(r"\s*\(\d+-\d+\)\s*$", "", nm)
        try:
            actual[opt.normalize_name(nm)] = float(d.rstrip("%")) / 100.0
        except ValueError:
            pass
    rows = []
    for nm, sal, est in zip(est_df["name"], est_df["salary"], est_df["est"]):
        a = actual.get(opt.normalize_name(nm))
        if a is None:
            continue
        rows.append((nm, sal, float(est), a))
    if len(rows) < 15:
        return None, f"only {len(rows)} players matched between {src} and results"
    df = pd.DataFrame(rows, columns=["name", "salary", "est", "act"])
    # scale: estimates may be percent points or fractions
    if df.est.sum() > 20:
        df["est"] = df.est / 100.0
    df["err"] = (df.est - df.act) * 100
    df["lerr"] = np.log((df.act + 0.005) / (df.est + 0.005))
    # log_sd: players YOU projected at >=3% (selecting on the estimate does not inflate the error);
    # log_sd_any keeps the old rule (>=3% projected OR actual) for comparison.
    big = df[df.est >= 0.03]
    big_any = df[(df.est >= 0.03) | (df.act >= 0.03)]
    out = dict(n=len(df), n_big=len(big), mae=float(df.err.abs().mean()), source=src,
               bias=float(df.err.mean()), corr=float(np.corrcoef(df.est, df.act)[0, 1]),
               log_sd=float(big.lerr.std()) if len(big) > 5 else float("nan"),
               log_sd_any=float(big_any.lerr.std()) if len(big_any) > 5 else float("nan"),
               worst=df.reindex(df.err.abs().sort_values(ascending=False).index).head(8))
    df["tier"] = pd.cut(df.salary, [0, 4600, 6600, 8600, 20000], labels=["<=4.5k", "4.6-6.5k", "6.6-8.5k", "8.6k+"])
    out["tiers"] = df.groupby("tier", observed=True).agg(n=("err", "size"), mae=("err", lambda x: x.abs().mean()),
                                                         bias=("err", "mean"), lsd=("lerr", "std")).round(2)
    return out, ""


ACC_COLS = ["slate_id", "n", "mae_pts", "bias_pts", "corr", "log_sd", "log_sd_any", "source"]


def _acc_row(slate_id, acc):
    return [str(slate_id), acc["n"], round(acc["mae"], 3), round(acc["bias"], 3), round(acc["corr"], 3),
            round(acc["log_sd"], 3), round(acc.get("log_sd_any", float("nan")), 3), acc.get("source", "")]


def _log_accuracy(slate_id, acc):
    """One row per slate id (importing the same contest twice replaces its row, never double counts)."""
    rows = []
    try:
        old = pd.read_csv(ACC_LOG, dtype={"slate_id": str})
        for _, r in old.iterrows():
            if str(r["slate_id"]) != str(slate_id):
                rows.append([r.get(c, "") if c in old.columns else "" for c in ACC_COLS])
    except Exception:
        pass
    rows.append(_acc_row(slate_id, acc))
    with open(ACC_LOG, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(ACC_COLS)
        w.writerows(rows)


def suggested_ownership_error():
    """Pooled log-error sd over all measured slates (None until at least one)."""
    try:
        d = pd.read_csv(ACC_LOG)
        d = d.dropna(subset=["log_sd"])
        if d.empty:
            return None
        return float(np.sqrt(np.average(d.log_sd ** 2, weights=d.n))), len(d)
    except Exception:
        return None


def format_accuracy(acc, slate_name):
    lines = [f"Your ownership projections vs real %Drafted ({slate_name}, {acc['n']} players, from {acc.get('source', 'slate file')}):",
             f"  average miss {acc['mae']:.1f} pts | bias {acc['bias']:+.1f} pts (est - actual) | correlation {acc['corr']:.2f}",
             f"  typical relative error (log sd, players >=3% owned) {acc['log_sd']:.2f}"
             f"   <- compare with ownership_error setting"]
    lines.append("  by salary tier (miss in ownership points):")
    for t, r in acc["tiers"].iterrows():
        lines.append(f"    {t:9s} n={int(r['n']):3d}  miss {r['mae']:4.1f}  bias {r['bias']:+5.1f}")
    lines.append("  biggest misses (est vs actual):")
    for _, r in acc["worst"].iterrows():
        lines.append(f"    {r['name'][:22]:22s} ${int(r['salary']):>5,}  est {r['est'] * 100:4.1f}%  actual {r['act'] * 100:4.1f}%")
    s = suggested_ownership_error()
    if s:
        lines.append(f"  measured so far over {s[1]} slate(s): ownership_error ~ {s[0]:.2f}"
                     + ("  (1 slate is thin evidence - keep collecting)" if s[1] < 5 else ""))
    return "\n".join(lines)


def import_results(opt, results_path, settings, log=print, slate_path=None):
    """Returns a text report. Never raises for the 'no slate found' case."""
    df = pd.read_csv(results_path, encoding="utf-8-sig", engine="python", on_bad_lines="skip")
    df.columns = [str(c).strip() for c in df.columns]
    if "Player" not in df.columns or "%Drafted" not in df.columns:
        return f"{os.path.basename(results_path)} is not a FanDuel contest results file (needs Player and %Drafted columns)."
    fd = results_fd_id(df)
    how = "chosen by you"
    if not slate_path:
        names = [ID_TAIL.sub("", str(x)).strip() for x in df["Player"].dropna()]
        slate_path, how = find_archived_slate(fd, results_names=names)
    if not slate_path:
        return (f"{os.path.basename(results_path)}: FanDuel slate {fd}. No archived slate was found for it.\n"
                f"Searched: {', '.join(os.path.abspath(r) for r in _archive_roots()) or 'no slate_archive folder found'}.\n"
                "Build lineups for that slate once (the app saves the slate copy), or pick the slate file yourself.")
    n_slots = len(settings.slots())
    pool = opt.DataLoader().load_slate(slate_path, settings, lambda *a: None)
    sid = os.path.basename(results_path)
    info = opt.GBOwnershipModel().save_slate(pool, opt.parse_drafted(df), sid, n_slots)
    by_id, by_name = opt.results_player_scores(df)
    pinfo = opt.ProjectionModel().save_slate(pool, by_id, by_name, sid,
                                             opt.load_cached_logs(settings.nba_cache_dir), n_slots)
    msg = [f"{sid}: matched slate {os.path.relpath(slate_path)} ({how})",
           f"  ownership data: {info}", f"  projection data: {pinfo}"]
    acc, why = ownership_accuracy(opt, slate_path, settings, df)
    if acc:
        _log_accuracy(fd or sid, acc)
        msg.append(format_accuracy(acc, os.path.basename(os.path.dirname(slate_path))))
    else:
        msg.append(f"  ownership accuracy not measured: {why}")
    return "\n".join(msg)


def _pick_build(slate_dir):
    """Same rule as Auto-Tune: the build closest to 7:00 PM within 5:45-7:00 PM, else the latest;
    only builds that kept an ownership source (pool.csv or slate.csv) count."""
    import datetime as _dt
    runs = sorted(glob.glob(os.path.join(slate_dir, "*", "slate.csv")))
    if not runs:
        return None
    with_pool = [r for r in runs if os.path.exists(os.path.join(os.path.dirname(r), "pool.csv"))]
    runs = with_pool or runs
    best, min_diff = runs[-1], float("inf")
    for r in runs:
        try:
            dt = _dt.datetime.strptime(os.path.basename(os.path.dirname(r)), "%Y%m%d_%H%M%S")
        except ValueError:
            continue
        start, end = dt.replace(hour=17, minute=45, second=0), dt.replace(hour=19, minute=0, second=0)
        if start <= dt <= end and (end - dt).total_seconds() < min_diff:
            min_diff, best = (end - dt).total_seconds(), r
    return best


def backfill(opt, settings, log=print, roots=None):
    """Grade your ownership projections on EVERY archived slate that has results, rewrite
    ownership_accuracy.csv (one row per slate id) and print a per-slate table."""
    roots = roots or _archive_roots()
    rows, skipped = [], []
    for root in roots:
        for d in sorted(os.listdir(root)):
            sdir = os.path.join(root, d)
            if not (os.path.isdir(sdir) and d.isdigit()):
                continue
            res = os.path.join(sdir, "results.csv")
            if not os.path.exists(res):
                skipped.append((d, "no results.csv in the slate folder"))
                continue
            build = _pick_build(sdir)
            if not build:
                skipped.append((d, "no archived build (no */slate.csv)"))
                continue
            try:
                try:
                    df = pd.read_csv(res, encoding="utf-8-sig", usecols=lambda c: str(c).strip() in ("Player", "%Drafted"))
                except Exception:
                    df = pd.read_csv(res, encoding="utf-8-sig", engine="python", on_bad_lines="skip")
                df.columns = [str(c).strip() for c in df.columns]
                if "Player" not in df.columns or "%Drafted" not in df.columns:
                    skipped.append((d, "results file has no Player / %Drafted columns"))
                    continue
                acc, why = ownership_accuracy(opt, build, settings, df)
            except Exception as e:
                skipped.append((d, f"{type(e).__name__}: {e}"))
                continue
            if not acc:
                skipped.append((d, why))
                continue
            acc["build"] = os.path.basename(os.path.dirname(build))
            rows.append((d, acc))
    with open(ACC_LOG, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(ACC_COLS)
        for d, acc in rows:
            w.writerow(_acc_row(d, acc))
    lines = ["OWNERSHIP ACCURACY ON EVERY ARCHIVED SLATE (your projections vs real %Drafted)",
             "  slate    build            players  miss(pts)  bias(pts)  corr  log-sd  source"]
    for d, a in rows:
        lines.append(f"  {d:7s}  {a['build']:15s}  {a['n']:6d}  {a['mae']:8.2f}  {a['bias']:+8.2f}  {a['corr']:5.2f}  "
                     f"{a['log_sd']:6.2f}  {a['source'].split(' (')[0]}")
    for d, why in skipped:
        lines.append(f"  {d:7s}  NOT MEASURED: {why}")
    s = suggested_ownership_error()
    lines.append(f"  measured on {len(rows)} of {len(rows) + len(skipped)} archive folders"
                 + (f" | pooled ownership_error ~ {s[0]:.2f}" if s else ""))
    lines.append(f"  saved {os.path.basename(ACC_LOG)}")
    for ln in lines:
        log(ln)
    return rows, skipped


if __name__ == "__main__":
    import importlib
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    opt = importlib.import_module("new_1")
    st = opt.Settings()
    if sys.argv[1] == "--backfill":
        backfill(opt, st)
    else:
        for f in sys.argv[1:]:
            print(import_results(opt, f, st), "\n")
