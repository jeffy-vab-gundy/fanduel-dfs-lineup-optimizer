"""
web_extras.py - read-only helpers for the web app (build ETA, Tonight, Auto-Tune panel, build comparison).

Safety: this file never imports or edits new_1.py / auto_tune.py / field_model.py and never writes to
slate_archive, results, or any file the calibration report reads.  The only file it writes is
logs/build_timing.json (a tiny list of past build durations).
"""
import os, json, time, glob, datetime as dt, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
TIMING = os.path.join(HERE, "logs", "build_timing.json")
ARCHIVE = os.path.join(HERE, "slate_archive")


def _age_min(path):
    try:
        return (time.time() - os.path.getmtime(path)) / 60.0
    except Exception:
        return None


def _fmt_age(m):
    if m is None: return "missing"
    if m < 90: return f"{m:.0f} min old"
    if m < 2880: return f"{m/60:.1f} h old"
    return f"{m/1440:.1f} days old"


def _fmt_dur(sec):
    sec = int(round(sec))
    return f"{sec//60} min {sec%60:02d}s" if sec >= 60 else f"{sec}s"


def _newest(pattern):
    fs = glob.glob(pattern, recursive=True)
    return max(fs, key=os.path.getmtime) if fs else None


# ---------------------------------------------------------------- build timing / ETA
def _sig(s):
    g = (lambda k, d=None: s.get(k, d)) if isinstance(s, dict) else (lambda k, d=None: getattr(s, k, d))
    return dict(sims=int(g("sims", 0) or 0), field_size=int(g("field_size", 0) or 0),
                lineups=int(g("lineups", 0) or 0), engine=str(g("sim_engine", "game")),
                gpu=bool(g("use_gpu", False)), full_field=bool(g("use_full_contest_field", True)))


def _load_hist():
    try:
        with open(TIMING, "r", encoding="utf-8") as f:
            h = json.load(f)
        return h if isinstance(h, list) else []
    except Exception:
        return []


def record_build(settings, seconds, ok=True):
    """Called by the web app after a build finishes (best effort, never raises)."""
    try:
        if not ok or seconds < 20: return
        h = _load_hist()
        e = _sig(settings); e.update(sec=round(float(seconds), 1), ts=dt.datetime.now().isoformat(timespec="seconds"))
        h.append(e)
        os.makedirs(os.path.dirname(TIMING), exist_ok=True)
        with open(TIMING, "w", encoding="utf-8") as f:
            json.dump(h[-60:], f)
    except Exception:
        pass


def _busy_python():
    """Other heavy python processes (e.g. Auto-Tune in a console) slow a build a lot."""
    try:
        import psutil
        me = os.getpid(); out = []
        for p in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                if p.info["pid"] == me or "python" not in (p.info["name"] or "").lower(): continue
                cmd = " ".join(p.info["cmdline"] or [])
                if "multiprocessing" in cmd and "spawn" in cmd: continue
                if p.cpu_percent(interval=0.15) > 25:
                    out.append(os.path.basename(cmd.split()[1]) if len(cmd.split()) > 1 else "python")
            except Exception:
                continue
        return sorted(set(out))
    except Exception:
        return []


def estimate_build(settings_dict, lock_hhmm="", tuning=False):
    """Returns dict(seconds, low, high, basis, finish, lock, verdict, warnings)."""
    cur = _sig(settings_dict)
    hist = [h for h in _load_hist() if h.get("engine") == cur["engine"] and h.get("gpu") == cur["gpu"]]
    warns = []
    if hist:
        scaled = []
        for h in hist[-8:]:
            r = 1.0
            if h.get("sims") and cur["sims"]: r *= (cur["sims"] / h["sims"]) ** 0.85
            if h.get("lineups") and cur["lineups"]: r *= 0.7 + 0.3 * cur["lineups"] / h["lineups"]
            if h.get("field_size") and cur["field_size"]: r *= 0.8 + 0.2 * cur["field_size"] / h["field_size"]
            scaled.append(h["sec"] * r)
        est = statistics.median(scaled)
        lo, hi = min(scaled), max(scaled)
        basis = f"based on your last {len(scaled)} comparable build(s)"
    else:
        est = max(120.0, 45.0 + cur["sims"] * 0.045 + cur["lineups"] * 0.9)
        lo, hi = est * 0.6, est * 1.8
        basis = "rough guess - no build history yet (it learns after your first builds)"
    if tuning:
        warns.append("Auto-Tune is running in this app - the build cannot start until it stops.")
    busy = _busy_python()
    if busy:
        warns.append("Other heavy Python work is running (" + ", ".join(busy[:3]) + "). Builds can take 1.5-2x longer.")
        est *= 1.5; hi *= 2.0
    budget = est * 1.25  # safety margin
    now = dt.datetime.now()
    finish = now + dt.timedelta(seconds=est)
    res = dict(seconds=est, low=lo, high=hi, basis=basis, warnings=warns,
               text=_fmt_dur(est), range=f"{_fmt_dur(lo)} - {_fmt_dur(hi)}",
               finish=finish.strftime("%I:%M %p").lstrip("0"), lock="", verdict="ok", minutes_left=None)
    if lock_hhmm:
        try:
            h, m = [int(x) for x in lock_hhmm.replace(".", ":").split(":")[:2]]
            lock = now.replace(hour=h, minute=m, second=0, microsecond=0)
            if lock < now - dt.timedelta(hours=12): lock += dt.timedelta(days=1)
            left = (lock - now).total_seconds()
            res["lock"] = lock.strftime("%I:%M %p").lstrip("0")
            res["minutes_left"] = round(left / 60.0, 1)
            if left <= 0: res["verdict"] = "late"
            elif hi >= left: res["verdict"] = "danger"
            elif budget >= left: res["verdict"] = "tight"
        except Exception:
            warns.append("Could not read the lock time - use HH:MM (24h), e.g. 19:30.")
    return res


# ---------------------------------------------------------------- Tonight
def _item(label, status, detail): return dict(label=label, status=status, detail=detail)


def tonight(app, lock_hhmm=""):
    items = []
    # DFF projections
    dff = _newest(os.path.join(HERE, "uploads", "DFF_Projections_*.csv"))
    a = _age_min(dff) if dff else None
    items.append(_item("DFF projections", "bad" if a is None else ("ok" if a < 180 else "warn"),
                       _fmt_age(a) + (" - hit Refresh DFF before building" if a is None or a >= 180 else "")))
    sp = getattr(app.settings, "slate_path", "") or ""
    a = _age_min(sp) if sp and os.path.exists(sp) else None
    items.append(_item("Slate file in use", "bad" if a is None else ("ok" if a < 360 else "warn"),
                       (os.path.basename(sp) + " - " + _fmt_age(a)) if sp else "none selected"))
    # game logs / nba cache
    nb = _newest(os.path.join(HERE, "nba_cache", "**", "*"))
    a = _age_min(nb) if nb else None
    items.append(_item("NBA game-log cache", "warn" if a is None or a > 2160 else "ok", _fmt_age(a)))
    nw = os.path.join(HERE, "news_cache.json")
    a = _age_min(nw)
    items.append(_item("News cache", "warn" if a is None or a > 240 else "ok", _fmt_age(a)))
    # current build
    cf = None
    try: cf = app.opt.SlateArchive.get_current_folder()
    except Exception: pass
    if cf:
        a = _age_min(os.path.join(cf, "lineups.csv"))
        items.append(_item("Latest build", "ok", f"{len(app.results.lineups) if app.results else '?'} lineups, {_fmt_age(a)}"))
    else:
        items.append(_item("Latest build", "warn", "none archived yet"))
    # tuning / profile
    st = _read_json(os.path.join(HERE, "profiles", "autotune_state.json"))
    if st:
        n = st.get("next_stage", 0)
        items.append(_item("Auto-Tune", "warn" if getattr(app, "tuning", False) else "ok",
                           ("RUNNING - stop it before building" if getattr(app, "tuning", False) else "idle") + f", next stage {n}"))
    sh = os.path.join(HERE, "experiments", "shadow", "run_log.txt")
    a = _age_min(sh)
    items.append(_item("Shadow test", "warn" if a is None or a > 1800 else "ok",
                       "not run yet" if a is None else "last logged " + _fmt_age(a)))
    est = estimate_build(app.settings, lock_hhmm, getattr(app, "tuning", False))
    items.append(_item("Next build ETA", {"ok": "ok", "tight": "warn"}.get(est["verdict"], "bad"),
                       f"~{est['text']} (finishes ~{est['finish']})" + (f", lock {est['lock']}, {est['minutes_left']:.0f} min left" if est["lock"] else "")))
    bad = sum(i["status"] == "bad" for i in items); warn = sum(i["status"] == "warn" for i in items)
    return dict(items=items, summary="NOT READY" if bad else ("CHECK ITEMS" if warn else "READY"), eta=est)


# ---------------------------------------------------------------- Auto-Tune panel
def _read_json(p):
    try:
        with open(p, "r", encoding="utf-8") as f: return json.load(f)
    except Exception:
        return None


def autotune_panel(app):
    st = _read_json(os.path.join(HERE, "profiles", "autotune_state.json")) or {}
    cache = os.path.join(HERE, "logs", "autotune_cache.json")
    n_cache = None
    try:
        c = _read_json(cache); n_cache = len(c) if isinstance(c, dict) else None
    except Exception: pass
    hist = []
    for h in st.get("history", []):
        ch = h.get("changes") or {}
        hist.append(dict(stage=h.get("stage"), name=h.get("name"), finished=h.get("finished", ""),
                         result=("skipped" if h.get("skipped") else "; ".join(f"{k}: {v.get('from')} -> {v.get('to')}" for k, v in ch.items()) or "no winner")))
    a = _age_min(cache)
    running = bool(getattr(app, "tuning", False))
    return dict(exists=bool(st), next_stage=st.get("next_stage"), history=hist, cached_runs=n_cache,
                avg_slate_sec=st.get("avg_slate_sec"), holdout=len(st.get("holdout", []) or []),
                running=running, paused=bool(getattr(app, "tune_paused", False)),
                last_activity=_fmt_age(a), updated=st.get("updated", ""),
                recent_log=app.ui.tail(8) if running else [])


# ---------------------------------------------------------------- build comparison
def _read_lineups(folder):
    import pandas as pd
    return pd.read_csv(os.path.join(folder, "lineups.csv"))


def _summ(df):
    n = df["lineup"].nunique()
    teams = df.groupby(["lineup", "team"]).size().groupby("lineup").max()
    stack = teams.value_counts(normalize=True).sort_index()
    return dict(n=int(n), proj=float(df.groupby("lineup")["projection"].sum().mean()),
                own=float(df.groupby("lineup")["ownership"].sum().mean() * (100 if df["ownership"].max() <= 1.5 else 1)),
                stacks={int(k): round(float(v), 3) for k, v in stack.items()},
                unique=int(df["name"].nunique()))


def list_runs():
    """Archived runs of the current slate, newest first."""
    from_state = None
    try:
        with open(os.path.join(ARCHIVE, "current_run.json")) as f: from_state = json.load(f).get("folder")
    except Exception: pass
    if not from_state: return []
    slate_dir = os.path.dirname(from_state)
    runs = [d for d in glob.glob(os.path.join(slate_dir, "*")) if os.path.exists(os.path.join(d, "lineups.csv"))]
    return sorted(runs, reverse=True)


def compare_builds(a_name=None, b_name=None):
    runs = list_runs()
    if len(runs) < 2:
        return dict(ok=False, message="Need at least two builds of the same slate (found %d)." % len(runs),
                    runs=[os.path.basename(r) for r in runs])
    names = {os.path.basename(r): r for r in runs}
    ra = names.get(b_name) or runs[0]      # newer
    rb = names.get(a_name) or runs[1]      # older
    A, B = _read_lineups(rb), _read_lineups(ra)
    sa, sb = _summ(A), _summ(B)
    ea = A.groupby("name")["lineup"].nunique() / sa["n"] * 100
    eb = B.groupby("name")["lineup"].nunique() / sb["n"] * 100
    ex = (eb.reindex(ea.index.union(eb.index)).fillna(0) - ea.reindex(ea.index.union(eb.index)).fillna(0))
    rows = [dict(name=k, old=round(float(ea.get(k, 0)), 1), new=round(float(eb.get(k, 0)), 1), delta=round(float(v), 1))
            for k, v in ex.reindex(ex.abs().sort_values(ascending=False).index).head(14).items()]
    sets_a = {tuple(sorted(g["name"])) for _, g in A.groupby("lineup")}
    sets_b = {tuple(sorted(g["name"])) for _, g in B.groupby("lineup")}
    def meta(r):
        m = _read_json(os.path.join(r, "settings.json")) or {}
        return {k: m.get(k) for k in ("sims", "field_size", "lineups", "max_exposure", "leverage", "field_sharp_share", "max_overlap")}
    return dict(ok=True, old=os.path.basename(rb), new=os.path.basename(ra), old_stats=sa, new_stats=sb,
                identical_lineups=len(sets_a & sets_b), moves=rows, old_settings=meta(rb), new_settings=meta(ra),
                runs=[os.path.basename(r) for r in runs])
