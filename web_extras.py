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


# ================================================================ PROPS tab (read-only display + guarded refresh)
import re, sys, threading, unicodedata, subprocess, urllib.request

PROPS_DIR = os.path.join(HERE, "experiments", "props")
USAGE_CACHE = os.path.join(HERE, "logs", "props_usage.json")
COOLDOWN_SEC = 600          # SportsGameOdds updates its odds every 10 minutes on the free plan
_props_state = dict(running=False, message="", started=0.0, last_done=0.0)
_usage_mem = dict(t=0.0, data=None)


def _nm(n):
    n = unicodedata.normalize("NFKD", str(n)).encode("ascii", "ignore").decode().lower()
    n = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", n)
    return re.sub(r"[^a-z]", "", n)


def _sgo_key():
    k = os.environ.get("SGO_API_KEY", "").strip()
    if not k:
        try:
            k = open(os.path.join(PROPS_DIR, "sgo_key.txt"), encoding="utf-8").read().strip()
        except Exception:
            pass
    return k


def _load_ledger():
    return _read_json(USAGE_CACHE) or {}


def _save_ledger(d):
    try:
        os.makedirs(os.path.dirname(USAGE_CACHE), exist_ok=True)
        with open(USAGE_CACHE, "w", encoding="utf-8") as f: json.dump(d, f)
    except Exception:
        pass


def props_usage(force=False):
    """Monthly object usage from SportsGameOdds' own counter (cached 3 min; the key never leaves the server)."""
    now = time.time()
    if not force and _usage_mem["data"] is not None and now - _usage_mem["t"] < 180:
        return _usage_mem["data"]
    k = _sgo_key()
    out = dict(ok=False, message="")
    if not k:
        out["message"] = "No SportsGameOdds key (experiments\\props\\sgo_key.txt)."
    else:
        try:
            req = urllib.request.Request("https://api.sportsgameodds.com/v2/account/usage",
                                         headers={"x-api-key": k, "User-Agent": "dfs-props/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                body = json.loads(r.read().decode("utf-8"))
            rl = (body.get("data") or {}).get("rateLimits") or {}
            mo = rl.get("per-month") or {}
            mx, cur = mo.get("max-entities"), mo.get("current-entities")
            out.update(ok=True, tier=(body.get("data") or {}).get("tier"), month_max=mx, month_used=cur,
                       hour_used=(rl.get("per-hour") or {}).get("current-entities"),
                       day_used=(rl.get("per-day") or {}).get("current-entities"))
            if isinstance(mx, (int, float)) and isinstance(cur, (int, float)):
                out["month_left"] = max(0, int(mx) - int(cur))
        except Exception as e:
            out["message"] = f"Could not read usage ({type(e).__name__}: {str(e)[:80]})"
    led = _load_ledger()
    if out.get("ok"):
        led["last_usage"] = dict(out, t=now)
        _save_ledger(led)
    elif led.get("last_usage"):
        out["stale"] = led["last_usage"]
    _usage_mem.update(t=now, data=out)
    return out


def _first_use():
    try:
        fs = [os.path.getmtime(p) for p in glob.glob(os.path.join(PROPS_DIR, "*sgo*"))]
        return min(fs) if fs else None
    except Exception:
        return None


def _latest_consensus():
    fs = sorted(glob.glob(os.path.join(PROPS_DIR, "consensus_sgo_*.csv")))
    return fs[-1] if fs else None


_logs_cache = dict(t=0.0, df=None)


def _other_stats():
    """Typical 3*STL + 3*BLK - TOV per player from the game-log cache (props lines do not cover these)."""
    import pandas as pd
    if _logs_cache["df"] is not None and time.time() - _logs_cache["t"] < 3600:
        return _logs_cache["df"]
    frames = []
    for f in glob.glob(os.path.join(HERE, "nba_cache", "player_logs_*.csv")):
        try:
            frames.append(pd.read_csv(f, usecols=["PLAYER_NAME", "GAME_DATE", "STL", "BLK", "TOV"]))
        except Exception:
            pass
    if not frames:
        _logs_cache.update(t=time.time(), df={}); return {}
    d = pd.concat(frames); d["k"] = d["PLAYER_NAME"].map(_nm)
    d["oth"] = 3 * d["STL"] + 3 * d["BLK"] - d["TOV"]
    d = d.sort_values("GAME_DATE").groupby("k").tail(20)
    res = d.groupby("k")["oth"].mean().to_dict()
    _logs_cache.update(t=time.time(), df=res)
    return res


def _flt(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def props_view(app):
    import pandas as pd
    f = _latest_consensus()
    if not f:
        return dict(ok=False, message="No props snapshot yet. Press Refresh props.", rows=[])
    c = pd.read_csv(f)
    age = _age_min(f)
    pool = (app.results.pool if getattr(app, "results", None) else getattr(app, "preview", None))
    pl = {}
    if pool is not None:
        for p in pool.all_players():
            pl[_nm(p.name)] = p
    oth = _other_stats()
    by = {}
    for r in c.itertuples():
        d = by.setdefault(r.player, dict(player=r.player, game=f"{str(r.away)[-12:]} @ {str(r.home)[-12:]}", start=r.commence, books=0))
        mk = r.market.replace("player_", "")
        fair = _flt(getattr(r, "sgo_fair_line", None)); opn = _flt(getattr(r, "sgo_open_fair_line", None))
        d[mk] = dict(line=_flt(r.line), p=_flt(r.p_over), move=(round(fair - opn, 2) if fair is not None and opn is not None else None))
        d["books"] = max(d["books"], int(r.n_books))
        if mk == "points" and _flt(getattr(r, "fp_core_est", None)) is not None:
            d["fp_core"] = float(r.fp_core_est)
        if mk in ("assists", "rebounds", "points") and _flt(getattr(r, "fp_core_est", None)) is not None:
            d["fp_core"] = float(r.fp_core_est)
    rows, unmatched = [], 0
    for name, d in by.items():
        k = _nm(name); p = pl.get(k)
        row = dict(name=name, game=d["game"], books=d["books"],
                   pts=d.get("points"), reb=d.get("rebounds"), ast=d.get("assists"), tpm=d.get("threes"))
        moves = [abs(m["move"]) for m in (row["pts"], row["reb"], row["ast"]) if m and m.get("move") is not None]
        row["max_move"] = max(moves) if moves else 0.0
        if p is not None:
            row.update(team=p.team, salary=p.salary, proj=round(float(p.projection), 1), own=round(float(p.ownership) * 100, 1))
        else:
            unmatched += 1
        if d.get("fp_core") is not None:
            o = oth.get(k)
            row["props_fp"] = round(d["fp_core"] + (o if o is not None else 0.0), 1)
            row["other_known"] = o is not None
            if "proj" in row:
                row["gap"] = round(row["props_fp"] - row["proj"], 1)
        rows.append(row)
    inpool = [r for r in rows if "proj" in r]
    in_names = {_nm(r["name"]) for r in rows}
    missing = [p.name for k, p in pl.items() if k not in in_names and p.projection >= 15]
    return dict(ok=True, rows=inpool, snapshot=os.path.basename(f), age=_fmt_age(age), age_min=age,
                n_props_players=len(rows), n_matched=len(inpool), n_no_slate=unmatched,
                missing_props=missing[:15], n_pool=len(pl),
                note="Props FP = points + 1.2 reb + 1.5 ast from the market, plus your typical blocks/steals/turnovers. Display only.")


def props_status():
    led = _load_ledger()
    u = props_usage(False)
    left = u.get("month_left") if u.get("ok") else ((u.get("stale") or {}).get("month_left"))
    per = led.get("cost_per_refresh") or 6
    first = _first_use()
    now = time.time()
    cool = max(0, COOLDOWN_SEC - (now - (led.get("last_refresh_t") or 0)))
    out = dict(usage=u, running=_props_state["running"], message=_props_state["message"],
               cooldown_sec=int(cool), cost_per_refresh=per, cost_measured=bool(led.get("cost_per_refresh")),
               refreshes_left=(int(left // per) if left is not None else None),
               last_refresh=(dt.datetime.fromtimestamp(led["last_refresh_t"]).strftime("%I:%M %p").lstrip("0") if led.get("last_refresh_t") else None))
    if first:
        reset = dt.datetime.fromtimestamp(first) + dt.timedelta(days=30)
        days = max(1.0, (reset - dt.datetime.now()).total_seconds() / 86400)
        out["resets_about"] = reset.strftime("%b %d")
        if left is not None:
            out["safe_per_day"] = int(left // days)
    return out


def props_refresh(app):
    """Runs the logger (experiments/props_logger_sgo.py) in a thread. Refuses when it could overspend."""
    if _props_state["running"]:
        return False, "a props refresh is already running"
    script = os.path.join(HERE, "experiments", "props_logger_sgo.py")
    if not os.path.exists(script):
        return False, "experiments\\props_logger_sgo.py is missing"
    led = _load_ledger()
    wait = COOLDOWN_SEC - (time.time() - (led.get("last_refresh_t") or 0))
    if wait > 0:
        return False, f"odds only update every 10 minutes - try again in {int(wait // 60)}m {int(wait % 60):02d}s"
    u = props_usage(True)
    left = u.get("month_left") if u.get("ok") else None
    per = led.get("cost_per_refresh") or 6
    if left is None:
        return False, "could not read your usage counter, so I will not spend objects blind: " + (u.get("message") or "")
    if left < per * 2:
        return False, f"only {left} objects left this month (a refresh costs about {per}). Not refreshing."
    before = u.get("month_used")
    _props_state.update(running=True, message="refreshing...", started=time.time())

    def work():
        try:
            r = subprocess.run([sys.executable, script], cwd=HERE, capture_output=True, text=True, timeout=300)
            tail = (r.stdout or r.stderr or "").strip().splitlines()[-1:] or [""]
            after = props_usage(True).get("month_used")
            led2 = _load_ledger(); led2["last_refresh_t"] = time.time()
            if isinstance(before, (int, float)) and isinstance(after, (int, float)) and after >= before:
                led2["cost_per_refresh"] = max(1, int(after - before))
            _save_ledger(led2)
            _props_state["message"] = ("done: " + tail[0]) if r.returncode == 0 else ("failed: " + tail[0])
        except Exception as e:
            _props_state["message"] = f"failed: {e}"
        finally:
            _props_state.update(running=False, last_done=time.time())
    threading.Thread(target=work, daemon=True).start()
    return True, f"refreshing props (about {per} objects)"
