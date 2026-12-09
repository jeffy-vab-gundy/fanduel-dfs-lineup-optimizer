r"""
import_results_all.py - drop in FanDuel contest results files; every learning model is updated, no GUI needed
=============================================================================================================

    1. save the results file(s) you download from FanDuel into  results_inbox\   (any file name)
    2. double-click  import_results.bat      (or drag files onto it)

For each results file this will
  * work out the FanDuel slate id from the player ids inside the file
  * find that slate in slate_archive\<id>\ and save the file there as results.csv (like every other slate)
    - an identical file already there is left alone, a different one is kept as results.prev_<time>.csv (nothing is deleted)
  * add the slate + results to the OWNERSHIP model and the PROJECTION model (same save routines the app uses,
    keyed "<id>.csv" like the existing rows, so importing a slate twice REPLACES its rows instead of doubling them)
  * log how far your ownership projection was off (ownership_accuracy.csv) when the slate file had one
  * refresh the FIELD model, once field_learner.py exists (it re-fits from every results file in slate_archive)
  * catch up: any slate in slate_archive that has a results.csv but is missing from a model is imported too
Processed inbox files are MOVED to results_inbox\done\ (never deleted).  The models re-read their data on the next
build, so there is nothing to restart.  Backups of every file touched are copied to learning_backups\import_<time>\.

    python import_results_all.py [results.csv ...] [--report] [--no-catchup] [--dry-run]
"""
import argparse
import datetime as dt
import hashlib
import importlib
import json
import os
import shutil
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)                       # the models keep their training files in folders relative to the project root
sys.path.insert(0, HERE)

INBOX = os.path.join(HERE, "results_inbox")
DONE = os.path.join(INBOX, "done")
ARCHIVE = os.path.join(HERE, "slate_archive")
STAMP = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
BACKUP_DIR = os.path.join(HERE, "learning_backups", "import_" + STAMP)
_backed_up = set()


def say(*a):
    print(*a, flush=True)


def backup_once(path):
    """Copy a file into this run's backup folder before the first time it is changed."""
    if path in _backed_up or not os.path.exists(path):
        return
    _backed_up.add(path)
    dst = os.path.join(BACKUP_DIR, os.path.relpath(path, HERE))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(path, dst)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def slate_ids_in(path, col="slate_id"):
    if not os.path.exists(path):
        return set()
    try:
        return set(pd.read_csv(path, usecols=[col])[col].astype(str))
    except Exception:
        return set()


_SKIPPED = []     # builds of the current slate that were passed over because their DFF player pool was incomplete


def latest_slate_copy(fdid):
    """(slate.csv, run folder) of the archived run the backtests use for this slate, or (None, None).

    Same rule as the web app / Backtest: the run built between 5:45 and 7:00 PM that is closest to 7:00 PM,
    otherwise the latest run - except that a build made from an incomplete DFF file (the 25-player free tier, or a
    file covering too little of the FanDuel player list) is never used (dff_guard.pick_run)."""
    base = os.path.join(ARCHIVE, str(fdid))
    _SKIPPED[:] = []
    if not os.path.isdir(base):
        return None, None
    try:
        import dff_guard
        r, skipped = dff_guard.pick_run(base)
        _SKIPPED.extend(skipped)
        if r is None:
            return None, None
        run = os.path.join(base, r)
        return os.path.join(run, "slate.csv"), run
    except Exception:
        pass                                    # guard unavailable -> the plain rule below
    runs = sorted(d for d in os.listdir(base) if os.path.exists(os.path.join(base, d, "slate.csv")))
    if not runs:
        return None, None
    best, md = runs[-1], float("inf")
    for r in runs:
        try:
            t = dt.datetime.strptime(r, "%Y%m%d_%H%M%S")
        except ValueError:
            continue
        a, b = t.replace(hour=17, minute=45, second=0, microsecond=0), t.replace(hour=19, minute=0, second=0, microsecond=0)
        if a <= t <= b and (b - t).total_seconds() < md:
            md, best = (b - t).total_seconds(), r
    run = os.path.join(base, best)
    return os.path.join(run, "slate.csv"), run


def live_min_projection(default=8.0):
    """The min-projection filter from the live web-app settings (only that one value is read from the file)."""
    try:
        with open(os.path.join(HERE, "web_prefs.json"), "r", encoding="utf-8") as f:
            stack = [json.load(f)]
        while stack:
            o = stack.pop()
            if isinstance(o, dict):
                if "min_projection" in o and not isinstance(o["min_projection"], (dict, list)):
                    return float(o["min_projection"])
                stack.extend(v for v in o.values() if isinstance(v, (dict, list)))
            elif isinstance(o, list):
                stack.extend(v for v in o if isinstance(v, (dict, list)))
    except Exception:
        pass
    return default


def settings_for(opt, key):
    """Default settings plus the min_projection filter the slate's rows were logged with.

    Slate already logged  -> the lowest projection among its existing rows, which reproduces exactly the same player
                             pool (so re-importing a slate replaces its rows with identical players).
    New slate             -> the live web-app min_projection (what a normal build would use)."""
    s = opt.Settings()
    mp = None
    try:
        old = pd.read_csv(opt.OWN_TRAIN_FILE, usecols=["slate_id", "projection"])
        old = old[old["slate_id"].astype(str) == key]
        if len(old):
            mp = float(old["projection"].min()) - 1e-6
    except Exception:
        pass
    s.min_projection = mp if mp is not None else live_min_projection()
    return s


def file_into_archive(src, fdid, dry):
    dst = os.path.join(ARCHIVE, str(fdid), "results.csv")
    if os.path.exists(dst) and os.path.abspath(src) == os.path.abspath(dst):
        return "already the archived results.csv"
    if os.path.exists(dst):
        if md5(dst) == md5(src):
            return "archive already has this exact file (left alone)"
        prev = os.path.join(ARCHIVE, str(fdid), f"results.prev_{STAMP}.csv")
        if not dry:
            shutil.copy2(dst, prev)
            shutil.copyfile(src, dst)
        return f"replaced the older results.csv (old copy kept as {os.path.basename(prev)})"
    if not dry:
        shutil.copyfile(src, dst)
    return "saved as results.csv"


def learn_models(opt, ri, rdf, fdid, slate_path, run, dry):
    """Ownership + projection + ownership-accuracy log for one slate. Returns a list of report lines."""
    key = f"{fdid}.csv"
    s = settings_for(opt, key)
    n_slots = len(s.slots())
    pool = opt.DataLoader().load_slate(slate_path, s, lambda *a: None)
    lines = []
    if dry:
        return [f"  (dry run) would log {len(pool.all_players())} pool players as {key}"]
    for p in (opt.OWN_TRAIN_FILE, opt.PROJ_TRAIN_FILE, ri.ACC_LOG):
        backup_once(os.path.abspath(p))
    info = opt.GBOwnershipModel().save_slate(pool, opt.parse_drafted(rdf), key, n_slots)
    lines.append(f"  ownership model : {info}")
    by_id, by_name = opt.results_player_scores(rdf)
    pinfo = opt.ProjectionModel().save_slate(pool, by_id, by_name, key, opt.load_cached_logs(s.nba_cache_dir), n_slots)
    lines.append(f"  projection model: {pinfo}")
    try:
        acc, why = ri.ownership_accuracy(opt, slate_path, s, rdf)
        if acc:
            # 12/4 fix: the old 6-column write failed against the 8-column log (no slate logged since 136846);
            # results_import._log_accuracy writes all 8 columns and replaces this slate's row (plain FD id, no ".csv").
            ri._log_accuracy(fdid, acc)
            lines.append(f"  your ownership projection vs real: miss {acc['mae']:.1f} pts, corr {acc['corr']:.2f}")
        else:
            lines.append(f"  ownership accuracy not measured ({why})")
    except Exception as e:
        lines.append(f"  ownership accuracy skipped ({e})")
    return lines


def process(opt, ri, path, dry):
    """File one results file and learn from it. Returns (ok, fdid)."""
    name = os.path.basename(path)
    try:
        rdf = opt.read_results_csv(path)
        rdf.columns = [str(c).strip() for c in rdf.columns]
    except Exception as e:
        say(f"- {name}: could not read it ({e})")
        return False, None
    if "Player" not in rdf.columns or "%Drafted" not in rdf.columns:
        say(f"- {name}: not a FanDuel contest results file (needs the Player and %Drafted columns) - skipped")
        return False, None
    fdid = ri.results_fd_id(rdf)
    if not fdid:
        say(f"- {name}: could not read the FanDuel slate id from the player ids - skipped")
        return False, None
    slate_path, run = latest_slate_copy(fdid)
    if not slate_path and _SKIPPED:
        say(f"- {name}: slate {fdid}: every archived build used an incomplete DFF player list "
            f"({len(_SKIPPED)} build(s); e.g. {_SKIPPED[0][1][:90]}).")
        say(f"  archive: {file_into_archive(path, fdid, dry)}")
        say("  The results are filed, but the models were NOT updated from this slate (a pool that short would skew them).")
        return True, fdid
    if not slate_path:
        say(f"- {name}: FanDuel slate {fdid} has no archived build in slate_archive\\{fdid}\\ yet.\n"
            f"    Build lineups for that slate once (the app archives it), then import again. File left where it is.")
        return False, fdid
    say(f"- {name}: slate {fdid} -> {os.path.relpath(slate_path, HERE)}")
    if _SKIPPED:
        say(f"  skipped {len(_SKIPPED)} build(s) with an incomplete DFF player list: "
            + ", ".join(r for r, _ in _SKIPPED[:4]) + (" ..." if len(_SKIPPED) > 4 else ""))
    say(f"  archive: {file_into_archive(path, fdid, dry)}")
    for line in learn_models(opt, ri, rdf, fdid, slate_path, run, dry):
        say(line)
    return True, fdid


def catch_up(opt, ri, dry):
    """Any archived results.csv that is missing from the ownership or projection data is imported now."""
    have_own = slate_ids_in(opt.OWN_TRAIN_FILE)
    have_proj = slate_ids_in(opt.PROJ_TRAIN_FILE)
    todo = []
    if os.path.isdir(ARCHIVE):
        for d in sorted(os.listdir(ARCHIVE)):
            p = os.path.join(ARCHIVE, d, "results.csv")
            if os.path.exists(p) and (f"{d}.csv" not in have_own or f"{d}.csv" not in have_proj):
                todo.append((d, p))
    if not todo:
        say("catch-up: every archived results.csv is already in the ownership and projection data.")
        return []
    say(f"catch-up: {len(todo)} archived slate(s) missing from a model: {', '.join(d for d, _ in todo)}")
    done = []
    for d, p in todo:
        ok, _ = process(opt, ri, p, dry)
        if ok:
            done.append(d)
    return done


def status(opt, deep):
    say("\n=== MODEL STATUS ===")
    own = opt.GBOwnershipModel()
    n_o = own.load()["slate_id"].nunique() if os.path.exists(opt.OWN_TRAIN_FILE) else 0
    say(f"ownership model : {n_o} slates | model weight {min(1.0, n_o / own.full_trust):.0%} (full trust at {own.full_trust} slates)")
    pm = opt.ProjectionModel()
    dfp = pm.load()
    n_p = dfp["slate_id"].nunique() if len(dfp) else 0
    msg = f"projection model: {n_p} slates | trust {min(1.0, n_p / pm.full_trust):.0%}"
    if n_p >= 2:
        cv = pm.cross_validate(dfp)
        applied = cv["alpha"] > 0 and cv["improvement"] >= 0.005 and n_p >= pm.min_slates
        msg += (f" | out-of-sample MAE {cv['mae_raw']:.3f} -> {cv['mae_corr']:.3f} ({cv['improvement']:+.1%}) -> "
                + ("correction is APPLIED" if applied else "correction NOT applied (needs >= 0.5% gain)"))
    say(msg)
    n_s = len([d for d in os.listdir(ARCHIVE) if os.path.exists(os.path.join(ARCHIVE, d, "results.csv"))]) if os.path.isdir(ARCHIVE) else 0
    say(f"slate_archive   : {n_s} slates with a results.csv")
    if deep:
        say("\n" + own.cross_validate())
        say("\n" + pm.report())


def update_size_tables(opt, dry):
    """Refresh the 'ownership by slate size' tables (Learning tab) from the field corpus. Runs before the field-model
    re-fit, which can take a long time, so the tables are ready as soon as the new results are in."""
    try:
        st = importlib.import_module("size_tables")
        fl = importlib.import_module("field_learner")
    except ImportError:
        return
    if dry:
        say("\nsize tables     : (dry run) would rebuild")
        return
    try:
        fl.update_corpus(HERE, log=say, opt=opt)
    except Exception as e:
        say(f"\nsize tables     : corpus update failed ({e}); using the slates already in the corpus")
    try:
        r = st.build(HERE)
        say(f"\nsize tables     : rebuilt from {r['n_slates']} slates (newest {r['newest']}); see the Learning tab")
    except Exception as e:
        say(f"\nsize tables     : rebuild failed ({e}); the previous tables are unchanged")


def update_field_model(dry):
    try:
        fl = importlib.import_module("field_learner")
    except ImportError:
        say("\nfield model     : field_learner.py not installed yet - nothing to update "
            "(this step turns on by itself once it is added)")
        return
    if dry:
        say("\nfield model     : (dry run) would re-fit")
        return
    try:
        say("\nfield model     : " + str(fl.refit(HERE, log=say)))
    except Exception as e:
        say(f"\nfield model     : refit failed ({e}); the previous profile is unchanged")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="results files (default: everything in results_inbox)")
    ap.add_argument("--report", action="store_true", help="also print the full cross-validation reports")
    ap.add_argument("--no-catchup", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="show what would happen, change nothing")
    a = ap.parse_args()

    os.makedirs(INBOX, exist_ok=True)
    from_inbox = not a.files
    files = a.files or sorted(os.path.join(INBOX, f) for f in os.listdir(INBOX) if f.lower().endswith(".csv"))
    say(f"Importing {len(files)} results file(s)" + (" from results_inbox" if from_inbox else "") + (" [DRY RUN]" if a.dry_run else ""))

    opt = importlib.import_module("new_1")
    ri = importlib.import_module("results_import")

    imported = []
    for f in files:
        ok, fdid = process(opt, ri, f, a.dry_run)
        if ok:
            imported.append(fdid)
            if from_inbox and not a.dry_run:
                os.makedirs(DONE, exist_ok=True)
                dst = os.path.join(DONE, os.path.basename(f))
                if os.path.exists(dst):
                    root, ext = os.path.splitext(dst)
                    dst = f"{root}_{STAMP}{ext}"
                shutil.move(f, dst)
    if not a.no_catchup:
        imported += catch_up(opt, ri, a.dry_run)
    if imported or a.report:
        status(opt, a.report)
    update_size_tables(opt, a.dry_run)
    update_field_model(a.dry_run)
    if not a.dry_run:                       # 12/1: what you held vs the build it came from (swap value) - read-only
        try:
            import contest_review
            for fd in dict.fromkeys(x for x in imported if x):
                say(f"{chr(10)}slate {fd}: what you held vs your build")
                for line in contest_review.lines(contest_review.compute(fd)):
                    say(line)
        except Exception as e:
            say(f"(contest review skipped: {type(e).__name__}: {e})")
    if not a.dry_run and imported:          # 12/4 (owner OK): gap vs the field after every import - read-only, own process
        try:
            import subprocess
            r = subprocess.run([sys.executable, os.path.join(HERE, "experiments", "gap_tracker.py")],
                               capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600,
                               env=dict(os.environ, PYTHONIOENCODING="utf-8"))
            say("\n" + (r.stdout.strip() or f"gap tracker: no output (exit {r.returncode}) {r.stderr.strip()[-300:]}"))
        except Exception as e:
            say(f"(gap tracker skipped: {type(e).__name__}: {e})")
    if not a.dry_run and _backed_up:
        say(f"\nbackups of changed files: {os.path.relpath(BACKUP_DIR, HERE)}")
    say("\nDone. Nothing to restart: the next build reads the new data automatically.")


if __name__ == "__main__":
    main()
