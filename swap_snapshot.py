"""swap_snapshot.py - save what the news said at each LATE SWAP, so a backtest can replay swap-time news (11/30).

save()   called by web_app.swap_plan after a swap plan finishes. Never changes the swap; failures only log.
         Writes slate_archive/<fd slate id>/swaps/<YYYYMMDD_HHMMSS>/
           swap_slate.csv     the slate file the swap used (projections at swap time)
           template.csv       the template, if any
           pool.csv           the pool AFTER news at swap time (who was still available)
           news_snapshot.json what the news feed said (same format as a build's news_snapshot.json)
           settings.json      the settings the swap ran with (min_projection is used to read pool.csv)
           meta.json          kind=late_swap, mode, entries, entries changed, when
         The slate file is named swap_slate.csv (not slate.csv) and sits one folder deeper, so nothing that lists
         builds (archive pickers, field_learner, import_results_all, backtests' build choice) ever treats it as a build.

latest() the newest swap snapshot for a slate made on the contest day (the day of the build it is compared with).
         Returns the path of its swap_slate.csv, or None."""
import dataclasses
import datetime as dt
import glob
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
ARCHIVE = os.path.join(HERE, "slate_archive")


def save(opt, settings, pipe, res=None, mode="", log=print):
    try:
        ctx = getattr(pipe, "context", None) or {}
        pool = ctx.get("pool")
        if pool is None:
            log("(swap news snapshot not saved: no pool)")
            return None
        players = pool.all_players()
        fdid = opt.SlateArchive.fd_slate_id([p.player_id for p in players if p.player_id])
        if not fdid:
            log("(swap news snapshot not saved: unknown slate id)")
            return None
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        folder = os.path.join(ARCHIVE, str(fdid), "swaps", stamp)
        os.makedirs(folder, exist_ok=True)
        for src, dst in ((getattr(settings, "slate_path", ""), "swap_slate.csv"),
                         (getattr(settings, "template_path", ""), "template.csv")):
            if src and os.path.exists(src):
                shutil.copyfile(src, os.path.join(folder, dst))
        pdf = pool.to_dataframe()
        pdf["player_id"] = [p.player_id for p in players]
        pdf.to_csv(os.path.join(folder, "pool.csv"), index=False)
        cap = getattr(pipe, "_news_capture", None)
        if cap:
            with open(os.path.join(folder, "news_snapshot.json"), "w", encoding="utf-8") as f:
                json.dump(cap, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        with open(os.path.join(folder, "settings.json"), "w") as f:
            json.dump(dataclasses.asdict(settings), f, indent=2, default=str)
        res = res or {}
        with open(os.path.join(folder, "meta.json"), "w") as f:
            json.dump(dict(kind="late_swap", fd_slate_id=str(fdid), created=stamp, mode=str(mode),
                           n_entries=res.get("n_entries"), n_changed=res.get("n_need"),
                           news_captured=bool(cap)), f, indent=2, default=str)
        log(f"Saved swap-time news snapshot to {folder}")
        return folder
    except Exception as e:
        log(f"(swap news snapshot not saved: {type(e).__name__}: {e})")
        return None


def _day(name):
    try:
        return dt.datetime.strptime(os.path.basename(name)[:8], "%Y%m%d").date()
    except ValueError:
        return None


def latest(slate_id, build_slate_path=None):
    """Newest swap snapshot of this slate taken on the contest day (= the day of the build folder, when it has a
    date-stamped name). -> path to swap_slate.csv, or None."""
    snaps = sorted(glob.glob(os.path.join(ARCHIVE, str(slate_id), "swaps", "*", "swap_slate.csv")))
    snaps = [p for p in snaps if os.path.exists(os.path.join(os.path.dirname(p), "pool.csv"))]
    if not snaps:
        return None
    day = _day(os.path.dirname(build_slate_path)) if build_slate_path else None
    if day is not None:
        snaps = [p for p in snaps if _day(os.path.dirname(p)) == day]
    return snaps[-1] if snaps else None


def label(swap_slate_path):
    try:
        t = dt.datetime.strptime(os.path.basename(os.path.dirname(swap_slate_path)), "%Y%m%d_%H%M%S")
        return "late swap " + t.strftime("%I:%M %p").lstrip("0")
    except ValueError:
        return "late swap"
