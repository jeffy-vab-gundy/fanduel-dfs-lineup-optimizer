"""field_accuracy.py - READ-ONLY. "How accurate was the simulated field?" for the Field tab (12/1).

For every stored slate with real contest lineups (field_data/pools + field_data/real), draw one 20,000-lineup field with the
engine's field model and compare it with the REAL field:
  - player ownership error (pts): simulated field vs real, next to the pre-lock projected ownership vs real
  - lineup total ownership, salary, unique-lineup share, 3+ team stacks: simulated minus real
Held-out: each slate uses its cross-validation params (field_data/cv_fold_params.json, fit WITHOUT that slate) when they
exist; slates added after the last cross-validation use the saved profile (marked in_sample - optimistic).
The result is cached in field_data/field_accuracy.json and recomputed in the background whenever the corpus changes
(each results import adds slates), so the tab updates itself. Never changes a setting or a build."""
import glob
import json
import os
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "field_data", "field_accuracy.json")
_LOCK = threading.Lock()
_STATE = {"running": False, "error": ""}


def _corpus_key():
    fs = sorted(glob.glob(os.path.join(HERE, "field_data", "real", "*.npy")))
    return [os.path.basename(f)[:-4] for f in fs], max((os.path.getmtime(f) for f in fs), default=0.0)


def compute(F=20000, log=lambda *a: None, profile=None, cv=None):
    """profile / cv: another profile json + its held-out fold params (default = the live ones)."""
    import field_learner as FL
    corpus = FL.load_corpus(HERE, tilt=True)
    try:
        with open(os.path.join(HERE, cv or os.path.join("field_data", "cv_fold_params.json")), encoding="utf-8") as fh:
            cvp = json.load(fh)
    except Exception:
        cvp = {}
    if profile:   # candidate profiles from experiments/field_refit2.py were fit with wider copy bounds - use the same
        FL.PARAMS = dict(FL.PARAMS, zipf_a=(1.0, 0.3, 3.0, 0.15), clone_share=(0.25, 0.0, 0.85, 0.05))
        with open(os.path.join(HERE, profile), encoding="utf-8") as fh:
            prof = {**FL.default_params(), **json.load(fh)["params"]}
    else:
        prof = FL.load_profile(HERE)[0]
    rows = []
    for A in corpus:
        sid = A["slate"]
        if sid == "136166":          # broken projected ownership on that slate
            continue
        prm = cvp.get(sid)
        if isinstance(prm, dict) and "params" in prm:
            prm = prm["params"]
        held = bool(prm)
        syn = FL.generate(A, prm if held else prof, F, np.random.default_rng(int(sid) % 100000))
        real = A["real"]
        npl = len(A["sal"])
        rex = np.bincount(real.ravel(), minlength=npl) / len(real)
        sex = np.bincount(syn.ravel(), minlength=npl) / len(syn)
        proj = A.get("own_raw", A["own"])
        m = (np.maximum(rex, proj) >= 0.01)
        fs, fr = FL.field_stats(A, syn), FL.field_stats(A, real)
        rows.append(dict(
            slate=sid, held_out=held, entries=int(len(real)),
            own_err_sim=round(float(100 * np.abs(sex - rex)[m].mean()), 2),
            own_err_proj=round(float(100 * np.abs(proj - rex)[m].mean()), 2),
            lineup_own=round(float(fs["own_mean"] - fr["own_mean"]), 1),
            salary=round(float(fs["sal_mean"] - fr["sal_mean"]), 0),
            unique=round(float(fs["m1"] - fr["m1"]), 3), unique_real=round(float(fr["m1"]), 3),
            stack3p=round(float((fs["stack3"] + fs["stack4p"]) - (fr["stack3"] + fr["stack4p"])), 3)))
        log(f"field accuracy {sid}: own error sim {rows[-1]['own_err_sim']} vs projected {rows[-1]['own_err_proj']}")
    rows.sort(key=lambda r: int(r["slate"]) if r["slate"].isdigit() else 0, reverse=True)
    def avg(k, rr):
        return round(float(np.mean([r[k] for r in rr])), 3) if rr else None
    keys = ("own_err_sim", "own_err_proj", "lineup_own", "salary", "unique", "stack3p")
    ho = [r for r in rows if r["held_out"]]
    ids, mt = _corpus_key()
    return dict(made=time.strftime("%Y-%m-%d %H:%M"), corpus=ids, corpus_mtime=mt, n=len(rows), n_held=len(ho),
                mean={k: avg(k, rows) for k in keys}, mean_abs={k: round(float(np.mean([abs(r[k]) for r in rows])), 3) for k in keys} if rows else {},
                mean_held={k: avg(k, ho) for k in keys}, rows=rows)


def _bg(log):
    try:
        res = compute(log=log)
        tmp = OUT + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        os.replace(tmp, OUT)
        _STATE["error"] = ""
    except Exception as e:
        _STATE["error"] = f"{type(e).__name__}: {e}"
    finally:
        _STATE["running"] = False


def get(log=lambda *a: None):
    """Cached result; starts a background recompute when the corpus changed since it was made."""
    try:
        with open(OUT, encoding="utf-8") as f:
            d = json.load(f)
    except Exception:
        d = None
    ids, mt = _corpus_key()
    stale = d is None or d.get("corpus") != ids or d.get("corpus_mtime", 0) < mt - 1
    with _LOCK:
        if stale and not _STATE["running"] and ids:
            _STATE["running"] = True
            threading.Thread(target=_bg, args=(log,), daemon=True).start()
    out = dict(d or {}, ok=d is not None, updating=_STATE["running"], stale=stale, error=_STATE["error"])
    out.pop("corpus", None)
    return out


if __name__ == "__main__":
    # python field_accuracy.py [profile.json cv_fold_params.json out.json]   (no args = live profile -> the cache file)
    if len(sys.argv) > 3:
        r = compute(log=print, profile=sys.argv[1], cv=sys.argv[2])
        with open(os.path.join(HERE, sys.argv[3]), "w", encoding="utf-8") as f:
            json.dump(r, f, indent=1)
    else:
        r = compute(log=print)
    print(json.dumps({k: r[k] for k in ("n", "n_held", "mean", "mean_abs", "mean_held")}, indent=1))
