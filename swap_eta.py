"""swap_eta.py - time estimate for the Swap tab (like the Build tab's).  Learns from your own past swap plans.
The only file it writes is logs/swap_history.json (a tiny list of past plan durations).  Never raises."""
import json
import os
import re
import statistics
import time

HERE = os.path.dirname(os.path.abspath(__file__))
HIST = os.path.join(HERE, "logs", "swap_history.json")
PROG = re.compile(r"planning entry (\d+)/(\d+) \((\d+)s elapsed\)")
DEFAULT_SETUP, DEFAULT_PER_ENTRY, DEFAULT_FIX_SHARE = 150.0, 4.0, 0.4


def _dur(sec):
    sec = max(0, int(round(sec)))
    return f"{sec // 60} min {sec % 60:02d}s" if sec >= 60 else f"{sec}s"


def _load():
    try:
        with open(HIST, "r", encoding="utf-8") as f:
            h = json.load(f)
        return h if isinstance(h, list) else []
    except Exception:
        return []


def record(mode, n_entries, n_need, total_sec, setup_sec):
    try:
        if total_sec < 5:
            return
        h = _load()
        h.append(dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), mode=str(mode), n_entries=int(n_entries), n_need=int(n_need),
                      total=round(float(total_sec), 1), setup=round(float(setup_sec), 1)))
        os.makedirs(os.path.dirname(HIST), exist_ok=True)
        with open(HIST, "w", encoding="utf-8") as f:
            json.dump(h[-40:], f)
    except Exception:
        pass


def _params(mode):
    h = [x for x in _load() if x.get("mode") == mode and x.get("n_need", 0) > 0] or [x for x in _load() if x.get("n_need", 0) > 0]
    if not h:
        return DEFAULT_SETUP, DEFAULT_PER_ENTRY, None, 0
    h = h[-6:]
    setup = statistics.median([x.get("setup", DEFAULT_SETUP) for x in h])
    per = statistics.median([max(x["total"] - x.get("setup", 0), 0.0) / max(x["n_need"], 1) for x in h])
    same = [x for x in h if x.get("mode") == mode and x.get("n_entries")]
    share = statistics.median([x["n_need"] / x["n_entries"] for x in same]) if same else None
    return setup, per, share, len(h)


def estimate(mode, n_entries):
    """Before a plan: expected total time for `mode` ('fix' = OUT players only, 'optimize' = re-optimize) on n_entries entries."""
    try:
        setup, per, share, n = _params(mode)
        if mode == "optimize":
            need = n_entries
        else:
            need = n_entries * (share if share is not None else DEFAULT_FIX_SHARE)
        est = setup + per * need
        basis = (f"based on your last {n} plan(s)" if n else "rough guess - it learns after your first plans")
        return dict(seconds=est, text=_dur(est), range=f"{_dur(est * 0.7)} - {_dur(est * 1.5)}", basis=basis,
                    need=int(round(need)))
    except Exception:
        return None


def progress_from_log(prog, line):
    """Feed every log line of the plan; keeps the latest 'planning entry k/N' position."""
    try:
        m = PROG.search(str(line))
        if m:
            k, n, el = int(m.group(1)), int(m.group(2)), float(m.group(3))
            prog.update(k=k, n=n, elapsed=el, t_log=time.time())
            if prog.get("t_first") is None:
                prog["t_first"] = time.time() - el
    except Exception:
        pass


def live(prog, mode, n_entries):
    """While a plan runs: elapsed + time left."""
    try:
        now = time.time()
        el_total = now - prog["t0"]
        est = estimate(mode, n_entries)
        if not prog.get("k"):
            left = max((est["seconds"] if est else 180.0) - el_total, 15.0)
            return dict(phase="setup", text=f"re-simulating the slate and reading live scores... {_dur(el_total)} elapsed, about {_dur(left)} left")
        k, n, el = prog["k"], prog["n"], prog["elapsed"]
        _s, per_hist, _sh, _n = _params(mode)
        rate = el / (k - 1) if k > 2 else per_hist
        left = max((n - k + 1) * rate - (now - prog["t_log"]), 0.0)
        return dict(phase="planning", text=f"planning entry {k}/{n}... {_dur(el_total)} elapsed, about {_dur(left)} left")
    except Exception:
        return None
