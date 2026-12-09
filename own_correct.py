"""
own_correct.py - optional correction of PROJECTED ownership for players projected under 10%.

Why: on the 23 stored slates, projected ownership for low-owned players runs about 1-1.5 points too high (under 5%)
while the bigger players are left alone. A ridge regression on log((real+.002)/(projected+.002)), fitted on players
projected under 10% on every OTHER slate, cut the average miss from 4.11 to 3.57 points (better on 22 of 23 slates; 3.48 without rescaling the total).

Switch: Settings.own_correct (off by default). When on, the same correction is applied to
  - the pool ownership in a build (after the news boost), fitted on every stored slate except exclude_slate_id,
  - the stored corpus used by the average targets and the Learning tables (each slate corrected by a fit that
    leaves that slate out), so a target of "0.45 under 5% owned" always means what the table behind it measured.
The stored pool files themselves are never changed (they always hold the uncorrected projection).
"""
import glob
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CUT = 0.10
LAM = 10.0
MIN_SLATES = 6
_CACHE = {}


def _feats(sal, proj, team, own):
    sal, proj, own = (np.asarray(v, float) for v in (sal, proj, own))
    z = lambda v: (v - v.mean()) / max(v.std(), 1e-6)
    lo = np.log(own + 0.002)
    val = z(proj / np.maximum(sal / 1000.0, 1e-6))
    rk = np.argsort(np.argsort(-proj)) / len(proj)
    team = np.asarray(team).astype(int)
    tps = np.bincount(team, weights=proj)[team] / max(proj.sum(), 1e-6)
    return np.column_stack([np.ones(len(own)), lo, lo ** 2, z(proj), z(sal), val, val * lo, rk, tps * 10.0])


def _raw_slates(root):
    out = {}
    for f in sorted(glob.glob(os.path.join(root, "field_data", "pools", "*.npz"))):
        try:
            z = np.load(f, allow_pickle=False)
            ro = np.asarray(z["real_own"], float)
            if np.isfinite(ro).sum() < 30:
                continue
            out[os.path.basename(f)[:-4]] = dict(sal=np.asarray(z["sal"], float), proj=np.asarray(z["proj"], float),
                                                 team=np.asarray(z["team"]), own=np.asarray(z["own"], float), ro=ro)
        except Exception:
            continue
    return out


def _fit(slates):
    X, Y = [], []
    for A in slates:
        k = A["own"] < CUT
        ro = np.where(np.isfinite(A["ro"]), A["ro"], 0.0005)
        X.append(_feats(A["sal"], A["proj"], A["team"], A["own"])[k])
        Y.append(np.log((ro + 0.002) / (A["own"] + 0.002))[k])
    X, Y = np.vstack(X), np.concatenate(Y)
    I = np.eye(X.shape[1]); I[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + LAM * I, X.T @ Y)


def _apply(sal, proj, team, own, w):
    b = np.asarray(own, float)
    o = b.copy()
    k = b < CUT
    if k.any():
        pred = (_feats(sal, proj, team, b) @ w)[k]
        o[k] = np.clip((b[k] + 0.002) * np.exp(pred) - 0.002, 1e-4, None)
    return o      # players at 10%+ are left exactly as projected; the total is NOT renormalized (best held-out error)


def corpus_own(root=HERE):
    """{slate_id: corrected ownership}, each slate corrected by a fit that leaves it out. {} when too few slates."""
    files = glob.glob(os.path.join(root, "field_data", "pools", "*.npz"))
    stamp = (len(files), max((os.path.getmtime(f) for f in files), default=0))
    hit = _CACHE.get(root)
    if hit and hit[0] == stamp:
        return hit[1]
    S = _raw_slates(root)
    out = {}
    if len(S) >= MIN_SLATES + 1:
        for sid, A in S.items():
            try:
                w = _fit([B for k, B in S.items() if k != sid])
                out[sid] = _apply(A["sal"], A["proj"], A["team"], A["own"], w)
            except Exception:
                pass
    _CACHE[root] = (stamp, out)
    return out


def live_apply(pool, root=HERE, exclude_id="", log=print):
    """Correct the ownership of a built pool in place. Returns True when applied."""
    S = _raw_slates(root)
    S = [A for k, A in S.items() if k != str(exclude_id or "")]
    if len(S) < MIN_SLATES:
        log(f"Ownership correction skipped: {len(S)} stored slates (needs {MIN_SLATES})")
        return False
    w = _fit(S)
    players = pool.all_players()
    own0 = np.array([p.ownership for p in players], float)
    own1 = _apply(pool.array("salary"), pool.array("projection"), pool.team_idx, own0, w)
    for p, o in zip(players, own1):
        p.ownership = float(o)
    k = own0 < CUT
    log(f"Ownership correction: {int(k.sum())} players under {CUT:.0%} adjusted "
        f"(their total {own0[k].sum() * 100:.0f}% -> {own1[k].sum() * 100:.0f}%), fitted on {len(S)} slates")
    return True
