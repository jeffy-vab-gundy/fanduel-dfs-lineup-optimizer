r"""
field_learner.py - learn what REAL contest fields look like, and keep re-learning as you add results
===================================================================================================

STANDALONE: nothing in the live optimizer imports this yet.  It does three things:

  1. CORPUS   For every slate in slate_archive\<id>\ that has a results.csv it saves (in field_data\):
                 - the slate's player pool exactly as the simulator saw it at build time (salary, projection,
                   projected ownership, team, game, roster-slot eligibility)
                 - every REAL entered lineup in that contest, mapped onto that pool
  2. MODEL    A fast, vectorized synthetic-field generator whose few knobs (chalk temperature, projection pull,
                 team/game-stack mix, how fully salary is spent, clone structure) are FITTED so that the lineups it
                 draws look like the real fields: salary spend, projected points, ownership, team stacks, duplicates.
  3. REFIT    refit(root) rebuilds the corpus for new results, re-fits (warm start from the current profile),
                 checks the new profile on slates it was NOT fitted on, and only replaces the saved profile
                 (field_data\field_profile_v2.json) when it is really better.  import_results_all.py calls this.

    python field_learner.py corpus            build / update the corpus only
    python field_learner.py report            real vs fitted field, slate by slate
    python field_learner.py fit  [--rounds N] fit from scratch (or warm start) and save if better
    python field_learner.py cv                honest check: fit on some slates, test on the others

Needs the project's own modules (new_1, backtest_v2, auto_tune), numpy, pandas.
"""
import argparse
import copy
import datetime as dt
import glob
import hashlib
import importlib
import json
import os
import re
import shutil
import sys
import threading
import time

import numpy as np
import pandas as pd

ID_RE = re.compile(r"\((\d+-\d+)\)")

# ======================================================================================================
# paths
# ======================================================================================================


def paths(root):
    d = os.path.join(root, "field_data")
    return dict(dir=d, pools=os.path.join(d, "pools"), real=os.path.join(d, "real"),
                profile=os.path.join(d, "field_profile_v2.json"), backups=os.path.join(d, "profile_backups"),
                index=os.path.join(d, "corpus_index.json"))


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def archive_runs(root):
    """Same rule the web app uses: the run between 5:45 and 7:00 PM closest to 7:00 PM, else the latest run."""
    out = []
    for d in sorted(glob.glob(os.path.join(root, "slate_archive", "*"))):
        sid = os.path.basename(d)
        res = os.path.join(d, "results.csv")
        if not (os.path.isdir(d) and re.match(r"^\d+$", sid) and os.path.exists(res)):
            continue
        runs = sorted(glob.glob(os.path.join(d, "*/slate.csv")))
        if not runs:
            continue
        try:                                    # never learn from a build made with an incomplete DFF file
            if root not in sys.path:
                sys.path.insert(0, root)
            import dff_guard
            r_name, _skipped = dff_guard.pick_run(d)
            if r_name is None:
                continue
            out.append(dict(slate_id=sid, path=os.path.join(d, r_name, "slate.csv"), results_path=res))
            continue
        except Exception:
            pass
        best, md = runs[-1], float("inf")
        for r in runs:
            try:
                t = dt.datetime.strptime(os.path.basename(os.path.dirname(r)), "%Y%m%d_%H%M%S")
            except ValueError:
                continue
            a, b = t.replace(hour=17, minute=45, second=0, microsecond=0), t.replace(hour=19, minute=0, second=0, microsecond=0)
            if a <= t <= b and (b - t).total_seconds() < md:
                md, best = (b - t).total_seconds(), r
        out.append(dict(slate_id=sid, path=best, results_path=res))
    return out


# ======================================================================================================
# 1. corpus
# ======================================================================================================

class _Shim:
    """The few things backtest_v2.settings_for needs from the web app."""

    def __init__(self, opt, settings, user):
        self.opt, self.settings, self._user = opt, settings, user

        class _UI:
            @staticmethod
            def log(m):
                pass
        self.ui = _UI()

    def _fd_user(self):
        return self._user


class _QuietUI:
    def log(self, m): pass
    def update_progress(self, c, t): pass
    def set_status(self, s): pass
    def post(self, kind, payload=None): pass
    def stats(self, **kw): pass


def _live_settings_dict(root):
    with open(os.path.join(root, "web_prefs.json"), "r", encoding="utf-8") as f:
        d = json.load(f)
    return dict(d["settings"]) if isinstance(d.get("settings"), dict) else dict(d)


def build_slate(root, opt, bt, at, a, cfg, user="icemamba", log=print):
    """Pool arrays (as the simulator saw them) + every real lineup, for one archived slate."""
    pth = paths(root)
    os.makedirs(pth["pools"], exist_ok=True)
    os.makedirs(pth["real"], exist_ok=True)
    sid = a["slate_id"]
    field = bt.load_field(opt, a["results_path"], at)
    s0 = opt.Settings()
    for k, v in cfg.items():
        if hasattr(s0, k):
            setattr(s0, k, copy.deepcopy(v))
    s0.player_limits = {}
    s, info = bt.settings_for(_Shim(opt, s0, user), a, field, 12345, None, True, lambda m: None)
    if s is None:
        raise RuntimeError(f"settings_for refused slate {sid}: {info}")
    # we only need the pool the simulator would have built: keep everything after it as cheap as possible
    s.sims = 100
    s.optimal_sims = 0
    s.own_correct = False          # the stored pools always hold the UNcorrected projection
    s.use_full_contest_field = False
    s.field_size = 200
    s.ownership_groups = 1
    s.field_sharp_share = 0.0
    s.player_limits = {}
    pl = opt.Pipeline(s, _QuietUI(), threading.Event())
    pl.stop_after_field = True
    pl.run()
    pool = pl.context["pool"]
    players = pool.all_players()
    npl = len(players)
    slots = s.slots()
    elig = np.array([[bool(p.position_set & slots[si][1]) for p in players] for si in range(len(slots))], dtype=bool)
    key2idx = {opt.name_key(p.name): i for i, p in enumerate(players)}

    # real lineups -> pool indices
    rdf = field["rdf"]
    pc = {str(c).strip(): c for c in rdf.columns}
    id2key, real_own, act = {}, np.full(npl, np.nan), np.full(npl, np.nan)
    fp = rdf[pc["FPTS"]] if "FPTS" in pc else [None] * len(rdf)
    for nm, dr, fv in zip(rdf[pc["Player"]], rdf[pc["%Drafted"]] if "%Drafted" in pc else [None] * len(rdf), fp):
        if pd.isna(nm):
            continue
        m = ID_RE.search(str(nm))
        if not m:
            continue
        k = opt.name_key(nm)
        id2key[m.group(1)] = k
        if fv is not None and not pd.isna(fv) and k in key2idx:
            try:
                act[key2idx[k]] = float(fv)       # what the player really scored (FanDuel points) - used to judge the TOP of a field
            except ValueError:
                pass
        if dr is not None and not pd.isna(dr) and k in key2idx:
            try:
                real_own[key2idx[k]] = float(str(dr).rstrip("%")) / 100.0
            except ValueError:
                pass
    id2idx = {i: key2idx.get(k, -1) for i, k in id2key.items()}
    lin = rdf[pc["Lineup"]].dropna().astype(str).values
    parsed = [[id2idx.get(i, -1) for i in ID_RE.findall(x)] for x in lin]
    ns = len(slots)
    ok = np.array([len(p) == ns and min(p) >= 0 for p in parsed])
    real_idx = np.array([p for p, g in zip(parsed, ok) if g], dtype=np.int16)

    np.savez_compressed(
        os.path.join(pth["pools"], f"{sid}.npz"),
        sal=pool.array("salary"), proj=pool.array("projection"), own=pool.array("ownership"),
        team=np.asarray(pool.team_idx, dtype=np.int16), game=np.asarray(pool.game_idx, dtype=np.int16),
        elig=elig, cap=float(s.salary_cap), max_per_team=int(s.max_per_team), real_own=real_own, act=act,
        n_entries=int(len(lin)), n_mapped=int(len(real_idx)))
    np.save(os.path.join(pth["real"], f"{sid}.npy"), real_idx)
    log(f"  corpus: slate {sid}: {npl} players, {len(real_idx):,} of {len(lin):,} real lineups mapped ({len(real_idx) / max(len(lin), 1):.0%})")
    return dict(slate=sid, results_md5=file_md5(a["results_path"]), slate_copy=os.path.relpath(a["path"], root),
                built=dt.datetime.now().isoformat(timespec="seconds"), n_entries=int(len(lin)), n_mapped=int(len(real_idx)))


def update_corpus(root, log=print, opt=None, only=None):
    """Build the corpus entry for every archived slate whose results are new or changed. Returns the index."""
    pth = paths(root)
    os.makedirs(pth["dir"], exist_ok=True)
    try:
        with open(pth["index"], "r") as f:
            index = json.load(f)
    except Exception:
        index = {}
    todo = []
    for a in archive_runs(root):
        if only and a["slate_id"] not in only:
            continue
        cur = index.get(a["slate_id"])
        have = os.path.exists(os.path.join(pth["pools"], f"{a['slate_id']}.npz"))
        if have:
            try:
                have = "act" in np.load(os.path.join(pth["pools"], f"{a['slate_id']}.npz")).files     # older entries lack actual scores
            except Exception:
                have = False
        if cur and have and cur.get("results_md5") == file_md5(a["results_path"]):
            continue
        todo.append(a)
    if not todo:
        log("field corpus: up to date")
        return index
    if opt is None:
        sys.path.insert(0, root)
        opt = importlib.import_module("new_1")
    bt = importlib.import_module("backtest_v2")
    at = importlib.import_module("auto_tune")
    cfg = _live_settings_dict(root)
    excluded = {str(x) for x in getattr(at, "EXCLUDED_SLATES", [])}
    for a in todo:
        if a["slate_id"] in excluded:
            log(f"  corpus: slate {a['slate_id']} is on the excluded list - skipped")
            continue
        t0 = time.time()
        try:
            index[a["slate_id"]] = build_slate(root, opt, bt, at, a, cfg, log=log)
            log(f"    ({time.time() - t0:.0f}s)")
        except Exception as e:
            log(f"  corpus: slate {a['slate_id']} FAILED: {type(e).__name__}: {e}")
        with open(pth["index"], "w") as f:
            json.dump(index, f, indent=1)
    return index


def load_corpus(root, tilt=True):
    """The slate corpus. With tilt=True each slate's `own` is replaced by the out-of-sample corrected ownership
    (a model trained on all the OTHER slates; the original stays in `own_raw`) - the same thing a live slate gets."""
    pth = paths(root)
    out = []
    for f in sorted(glob.glob(os.path.join(pth["pools"], "*.npz"))):
        sid = os.path.basename(f)[:-4]
        rp = os.path.join(pth["real"], f"{sid}.npy")
        if not os.path.exists(rp):
            continue
        z = np.load(f, allow_pickle=False)
        A = {k: z[k] for k in z.files}
        A["cap"] = float(A["cap"]); A["max_per_team"] = int(A["max_per_team"])
        A["real"] = np.load(rp).astype(np.int32)
        A["slate"] = sid
        out.append(A)
    if tilt and len(out) >= TILT_MIN_SLATES and OwnTilt.available():
        for i, A in enumerate(out):
            A["own_raw"] = A["own"]
            try:
                m = OwnTilt().fit(out[:i] + out[i + 1:])
                A["own"] = m.apply(A, A["own_raw"])
            except Exception:
                A["own"] = A["own_raw"]
    return out


# ======================================================================================================
# ownership correction: the crowd's FINAL ownership is better informed than the pre-lock ownership forecast
# (late news and role changes, and late swaps for staggered tip-offs): on the archived slates, lineups built from
# the final ownership score about 16 points more at the median than lineups built from the forecast. The forecast is
# corrected with a small model trained on every other slate (R2 about 0.5 on the log ownership ratio, held-out).
# ======================================================================================================

TILT_MIN_SLATES = 6


def _tilt_feats(A):
    own, proj, sal = np.asarray(A["own"], float), np.asarray(A["proj"], float), np.asarray(A["sal"], float)
    z = lambda v: (v - v.mean()) / max(v.std(), 1e-6)
    rk = lambda v: np.argsort(np.argsort(-v)) / len(v)
    lo = np.log(own + 0.002)
    team = np.asarray(A["team"]).astype(int)
    tp = np.bincount(team, weights=proj)[team]
    posn = np.asarray(A["elig"], float).T
    return np.column_stack([lo, z(proj), z(sal), z(proj / (sal / 1000.0)), rk(proj), rk(own), z(proj) * lo,
                            posn.sum(1) / 9.0, tp / max(proj.sum(), 1e-6), np.log(proj + 1.0) - np.log(sal / 1000.0),
                            own * 100.0, posn[:, :5]])


class OwnTilt:
    def __init__(self):
        self.model = None

    @staticmethod
    def available():
        try:
            import sklearn.ensemble   # noqa: F401
            return True
        except Exception:
            return False

    def fit(self, corpus):
        from sklearn.ensemble import GradientBoostingRegressor
        X, Y = [], []
        for A in corpus:
            if "real_own" not in A:
                continue
            base = np.asarray(A["own_raw"] if "own_raw" in A else A["own"], float)
            B = dict(A); B["own"] = base
            ro = np.where(np.isnan(A["real_own"]), 0.0005, A["real_own"])
            X.append(_tilt_feats(B)); Y.append(np.log((ro + 0.002) / (base + 0.002)))
        self.model = GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.04, subsample=0.8,
                                               random_state=0).fit(np.vstack(X), np.concatenate(Y))
        return self

    def apply(self, A, own=None):
        base = np.asarray(A["own"] if own is None else own, float)
        B = dict(A); B["own"] = base
        o = np.clip((base + 0.002) * np.exp(self.model.predict(_tilt_feats(B))) - 0.002, 1e-4, None)
        return o * base.sum() / o.sum()


def tilt_model(root):
    """The correction model for a LIVE slate: trained on every slate in the corpus. None if it cannot be built."""
    try:
        c = load_corpus(root, tilt=False)
        if len(c) >= TILT_MIN_SLATES and OwnTilt.available():
            return OwnTilt().fit(c)
    except Exception:
        pass
    return None


# ======================================================================================================
# 2. the generator (vectorized: a whole batch of lineups is drawn at once)
# ======================================================================================================

FIELD_MAX_PER_TEAM = 4        # FanDuel NBA rule. The REAL field can stack 4 players of a team even when YOUR own lineups are capped lower
STACK_MULTS = np.array([1.0, 2.0, 4.0, 8.0, 16.0])      # teammate weight multiplier chosen per lineup

# name: (start, low, high, step) - the fitted knobs
PARAMS = dict(
    temp_lo=(0.45, 0.2, 1.5, 0.15),            # per-lineup chalk temperature, low end   (<1 = chalkier)
    temp_hi=(2.0, 0.8, 5.0, 0.4),              # ... high end
    proj_exp=(3.5, 0.0, 8.0, 0.75),            # exponent on projection weight (the field leans to high projections)
    stack_l1=(0.0, -4.0, 4.0, 0.6),            # logits of the 5 stack strengths (x1, x2, x4, x8, x16); l0 fixed at 0
    stack_l2=(0.0, -4.0, 4.0, 0.6),
    stack_l3=(-1.0, -5.0, 4.0, 0.6),
    stack_l4=(-2.5, -6.0, 3.0, 0.6),
    game_boost=(1.3, 1.0, 4.0, 0.3),           # multiplier on the opposing team (bring-back / game stacks)
    spend_tol=(300.0, 50.0, 2500.0, 150.0),    # last slot must leave at most this much salary unspent
    loose_share=(0.05, 0.0, 0.4, 0.04),        # share of lineups allowed to leave up to $1,500 unspent
    clone_share=(0.25, 0.0, 0.7, 0.05),        # share of entries that are copies of popular lineups
    clone_pool=(600.0, 50.0, 3000.0, 150.0),   # distinct popular lineups per 20,000 entries
    zipf_a=(1.0, 0.3, 2.0, 0.15),              # how concentrated the copies are on the most popular lineups
    clone_pull=(1.5, 0.0, 4.0, 0.4),           # popular lineups lean to the highest-projected builds
    clone_temp=(0.5, 0.2, 1.2, 0.1),           # popular lineups are chalkier than average
)
PARAM_ORDER = list(PARAMS)


def default_params():
    return {k: v[0] for k, v in PARAMS.items()}


def clip_params(p):
    return {k: float(min(max(p[k], PARAMS[k][1]), PARAMS[k][2])) for k in PARAMS}


def _stack_probs(p):
    z = np.array([0.0, p["stack_l1"], p["stack_l2"], p["stack_l3"], p["stack_l4"]])
    e = np.exp(z - z.max())
    return e / e.sum()


def _draw_batch(A, w0, own, p, B, rng, temp_range, stack_probs, spend_tol, loose_share):
    """Draw B lineups at once. Returns (rows, ok) - rows are player indices per roster slot."""
    sal, team, game, elig = A["sal"], A["team"].astype(np.int64), A["game"].astype(np.int64), A["elig"]
    N, ns = len(sal), elig.shape[0]
    T = int(team.max()) + 1
    cap, mpt = A["cap"], FIELD_MAX_PER_TEAM
    min_sal = sal.min()
    order = np.argsort(elig.sum(1), kind="stable")                     # most constrained slot first
    temp = rng.uniform(temp_range[0], temp_range[1], B)
    w = (own[None, :] ** (1.0 / temp[:, None])) * w0[None, :]           # B x N
    smult = rng.choice(STACK_MULTS, size=B, p=stack_probs)
    gmult = np.where(smult > 1.0, p["game_boost"], 1.0)
    tol = np.where(rng.random(B) < loose_share, 1500.0, spend_tol)
    ar = np.arange(B)
    used = np.zeros((B, N), dtype=bool)
    tcount = np.zeros((B, T), dtype=np.int16)
    rem = np.full(B, cap)
    rows = np.full((B, ns), -1, dtype=np.int32)
    ok = np.ones(B, dtype=bool)
    for k, si in enumerate(order):
        left = ns - k - 1
        m = elig[si][None, :] & ~used & (tcount[:, team] < mpt) & (sal[None, :] <= (rem - left * min_sal)[:, None])
        if left == 0:
            m &= sal[None, :] >= (rem - tol)[:, None]
        ww = np.where(m, w, 0.0)
        tot = ww.sum(1)
        dead = tot <= 0
        ok &= ~dead
        tot[dead] = 1.0
        cs = np.cumsum(ww, axis=1)
        u = rng.random(B) * tot
        pick = np.minimum((cs < u[:, None]).sum(1), N - 1)
        pick[dead] = 0
        rows[:, si] = pick
        used[ar, pick] = True
        pt = team[pick]
        tcount[ar, pt] += 1
        rem = rem - sal[pick]
        same_team = team[None, :] == pt[:, None]
        boost = same_team & (smult > 1.0)[:, None] & (tcount[ar, pt] < mpt)[:, None]
        w = np.where(boost, w * smult[:, None], w)
        opp = (game[None, :] == game[pick][:, None]) & ~same_team
        w = np.where(opp, w * gmult[:, None], w)
    return rows, ok


def _sample(A, w0, own, p, F, rng, temp_range, stack_probs, spend_tol, loose_share, batch=6000):
    out, have, guard = [], 0, 0
    while have < F and guard < 60:
        guard += 1
        B = int(min(max((F - have) * 1.15 + 64, 256), batch))
        rows, ok = _draw_batch(A, w0, own, p, B, rng, temp_range, stack_probs, spend_tol, loose_share)
        rows = rows[ok]
        out.append(rows)
        have += len(rows)
    if not out or have == 0:
        return np.zeros((0, A["elig"].shape[0]), dtype=np.int32)
    return np.concatenate(out)[:F]


def _ipf_weights(A, w0, target, p, rng, trange, sp, steps=3, B=4000, min_acc=0.30):
    """Adjust the per-player draw weights so the accepted lineups deliver the published ownership.
    Every state is measured (exposure error and the share of draws that are legal). On a thin slate with a near-chalk
    player the targets cannot all be met: pushing on makes almost every draw illegal (4% legal on slate 136333, which
    left the field short). So the state with the lowest exposure error among those that keep the legal share healthy wins."""
    N = len(target)
    ow = target.copy()
    best, best_err, base_acc = ow.copy(), None, None
    for it in range(steps + 1):
        rows, ok = _draw_batch(A, w0, ow, p, B, rng, trange, sp, p["spend_tol"], p["loose_share"])
        acc = float(ok.mean())
        rows = rows[ok]
        if len(rows) < 200:
            break
        if base_acc is None:
            base_acc = acc
        got = np.bincount(rows.ravel(), minlength=N) / len(rows)
        err = float((np.abs(got - target) * target).sum() / target.sum())
        if acc >= max(min_acc, 0.5 * base_acc) and (best_err is None or err < best_err):
            best, best_err = ow.copy(), err
        if it == steps:
            break
        ow = np.clip(ow * np.clip(target / np.maximum(got, 1e-4), 0.4, 2.5) ** 0.8, 1e-4, None)
    return best


def generate(A, params, F, rng, own=None, ipf=True):
    """A synthetic field of F lineups for one slate (arrays as saved in the corpus)."""
    p = clip_params({**default_params(), **params})
    if p["temp_lo"] >= p["temp_hi"]:
        p["temp_hi"] = p["temp_lo"] + 0.2
    N = len(A["sal"])
    target = np.maximum(A["own"] if own is None else np.asarray(own, float), 1e-4)
    proj = A["proj"]
    w0 = np.maximum(proj / max(proj.mean(), 1e-6), 0.1) ** p["proj_exp"]
    sp = _stack_probs(p)
    trange = (p["temp_lo"], p["temp_hi"])
    # exposures: nudge the weights so published ownership is delivered (legality and salary bias plain sampling)
    ow = target.copy()
    if ipf:
        ow = _ipf_weights(A, w0, target, p, rng, trange, sp)
    n_clone = int(round(F * p["clone_share"]))
    main = _sample(A, w0, ow, p, F - n_clone, rng, trange, sp, p["spend_tol"], p["loose_share"])
    parts = [main]
    if n_clone > 0:
        M = max(5, int(round(p["clone_pool"] * F / 20000.0)))
        ct = p["clone_temp"]
        cand = _sample(A, w0, ow, p, M * 3, rng, (ct, ct + 0.35), sp, min(p["spend_tol"], 250.0), 0.0)
        if len(cand):
            key = np.sort(cand, axis=1)
            _, first = np.unique(key, axis=0, return_index=True)
            cand = cand[np.sort(first)]
            sc = proj[cand].sum(1)
            z = (sc - sc.mean()) / max(sc.std(), 1e-6)
            pr = np.exp(p["clone_pull"] * z)
            pr /= pr.sum()
            k = min(M, len(cand))
            pick = rng.choice(len(cand), size=k, replace=False, p=pr)
            pick = pick[np.argsort(-z[pick])]
            wts = 1.0 / np.arange(1, k + 1) ** p["zipf_a"]
            wts /= wts.sum()
            reps = rng.multinomial(n_clone, wts)
            parts.append(np.repeat(cand[pick], reps, axis=0))
    out = np.concatenate(parts, axis=0)
    if len(out) < F:                                   # never hand back a short field (callers index by F)
        need = F - len(out)
        extra = _sample(A, w0, ow, p, need, rng, trange, sp, max(p["spend_tol"], 600.0), max(p["loose_share"], 0.2))
        if len(extra) < need:                          # still short: repeat lineups the field already has
            pool = out if len(out) else extra
            if len(pool):
                extra = np.concatenate([extra, pool[rng.integers(0, len(pool), need - len(extra))]]) if len(extra) else pool[rng.integers(0, len(pool), need)]
        if len(extra):
            out = np.concatenate([out, extra], axis=0)
    out = out[:F] if len(out) > F else out
    return out[rng.permutation(len(out))]


# ======================================================================================================
# statistics of a set of lineups, and how far a synthetic field is from a real one
# ======================================================================================================

def field_stats(A, idx):
    sal, own, proj = A["sal"], A["own"], A["proj"]
    team, game = A["team"].astype(np.int64), A["game"].astype(np.int64)
    n, ns = idx.shape
    s = sal[idx].sum(1)
    o = own[idx].sum(1) * 100
    pr = proj[idx].sum(1)
    T, G = int(team.max()) + 1, int(game.max()) + 1
    tc = np.zeros((n, T), dtype=np.int16)
    gc = np.zeros((n, G), dtype=np.int16)
    ar = np.arange(n)
    for k in range(ns):
        np.add.at(tc, (ar, team[idx[:, k]]), 1)
        np.add.at(gc, (ar, game[idx[:, k]]), 1)
    mx, gmx = tc.max(1), gc.max(1)
    _, inv, cnt = np.unique(np.sort(idx, axis=1), axis=0, return_inverse=True, return_counts=True)
    mult = cnt[np.ravel(inv)]
    cap = A["cap"]
    return dict(
        sal_mean=s.mean(), sal_ge=(s >= cap - 200).mean(), sal_lt=(s < cap - 1000).mean(),
        proj_mean=pr.mean(), proj_sd=pr.std(), proj_p90=np.percentile(pr, 90), proj_p99=np.percentile(pr, 99),
        own_mean=o.mean(), own_sd=o.std(),
        stack1=(mx <= 1).mean(), stack2=(mx == 2).mean(), stack3=(mx == 3).mean(), stack4p=(mx >= 4).mean(),
        game5p=(gmx >= 5).mean(), teams=(tc > 0).sum(1).mean(),
        m1=(mult == 1).mean(), m2=(mult == 2).mean(), m3_5=((mult >= 3) & (mult <= 5)).mean(),
        m6_20=((mult >= 6) & (mult <= 20)).mean(), m21p=(mult >= 21).mean(), top_clone=cnt.max() / n)


# (statistic, tolerance): the loss is sum of squared (fitted - real) / tolerance
TOL = dict(sal_mean=250.0, sal_ge=0.06, sal_lt=0.02, proj_mean=2.0, proj_sd=1.0, proj_p90=2.0, proj_p99=2.0,
           own_mean=12.0, own_sd=6.0, stack1=0.02, stack2=0.05, stack3=0.05, stack4p=0.03, game5p=0.03, teams=0.25,
           m1=0.05, m2=0.03, m3_5=0.03, m6_20=0.03, m21p=0.03, top_clone=0.01)


def _soft(v, knee=6.0):
    """Squared z-score, compressed (not flattened) past the knee: a statistic that is far off still has a slope the
    search can follow, but one wild statistic cannot dominate the mean (a hard clip made the 4-stack share unlearnable)."""
    return v if v <= knee else knee + knee * float(np.log(v / knee))


def stat_loss(syn, real, detail=False):
    parts = {k: ((syn[k] - real[k]) / t) ** 2 for k, t in TOL.items()}      # raw squared z-scores
    tot = float(np.mean([_soft(v) for v in parts.values()]))
    return (tot, parts) if detail else tot


def real_subsample(A, F, seed=0):
    rng = np.random.default_rng(seed)
    R = A["real"]
    sub = R[rng.choice(len(R), min(F, len(R)), replace=False)]
    return sub


def _seed(sid, salt=0):
    return int(hashlib.md5(f"{sid}-{salt}".encode()).hexdigest()[:8], 16)


class Target:
    """Real-field statistics for a slate, computed once."""

    def __init__(self, A, F):
        self.A, self.F = A, F
        self.sub = real_subsample(A, F, seed=_seed(A["slate"], 1))
        self.real = field_stats(A, self.sub)


def eval_params(targets, params, salt=0, detail=False):
    losses, parts_all = [], []
    for T in targets:
        rng = np.random.default_rng(_seed(T.A["slate"], salt))
        syn = generate(T.A, params, T.F, rng)
        l, parts = stat_loss(field_stats(T.A, syn), T.real, detail=True)
        losses.append(l)
        parts_all.append(parts)
    if detail:
        return float(np.mean(losses)), losses, parts_all
    return float(np.mean(losses))


# ======================================================================================================
# 3. fitting
# ======================================================================================================

_G = {"targets": None}


def _init_worker(targets):
    _G["targets"] = targets


def _eval_one(args):
    i, params, salt = args
    T = _G["targets"][i]
    rng = np.random.default_rng(_seed(T.A["slate"], salt))
    syn = generate(T.A, params, T.F, rng)
    return stat_loss(field_stats(T.A, syn), T.real, detail=True)


class Evaluator:
    """Mean loss of a parameter set over a list of Targets; spreads the slates over worker processes."""

    def __init__(self, targets, workers=None):
        # the slate corpus keeps every real lineup (millions of rows) - the workers only need the small arrays
        for T in targets:
            T.A = {k: v for k, v in T.A.items() if k != "real"}
        self.targets = targets
        if workers is None:
            workers = max(1, min(5, os.cpu_count() or 1))
        self.pool = None
        _init_worker(targets)
        if workers > 1 and len(targets) > 1:
            try:
                import multiprocessing as mp
                self.pool = mp.Pool(min(workers, len(targets)), initializer=_init_worker, initargs=(targets,))
            except Exception:
                self.pool = None

    def __call__(self, params, salt=0, detail=False):
        jobs = [(i, params, salt) for i in range(len(self.targets))]
        out = self.pool.map(_eval_one, jobs) if self.pool else [_eval_one(j) for j in jobs]
        ls = [o[0] for o in out]
        mean = float(np.mean(ls))
        return (mean, ls, [o[1] for o in out]) if detail else mean

    def close(self):
        if self.pool:
            self.pool.close()
            self.pool.join()
            self.pool = None


def fit_params(ev, start, rounds=2, log=print, deadline=None):
    """Coordinate search with common random numbers; returns (best_params, best_loss). ev: Evaluator."""
    best = clip_params(start)
    best_l = ev(best)
    log(f"  fit: start loss {best_l:.3f} on {len(ev.targets)} slates")
    step = {k: PARAMS[k][3] for k in PARAMS}
    for rd in range(rounds):
        improved = False
        for k in PARAM_ORDER:
            moved = False
            for mult in (1.0, 2.0):
                for sgn in (+1, -1):
                    if deadline and time.time() > deadline:
                        log("  fit: time limit reached")
                        return best, best_l
                    trial = dict(best)
                    trial[k] = best[k] + sgn * mult * step[k]
                    trial = clip_params(trial)
                    if trial[k] == best[k]:
                        continue
                    l = ev(trial)
                    if l < best_l - 1e-6:
                        best, best_l, improved, moved = trial, l, True, True
                        break
                if moved:
                    break
        log(f"  fit: round {rd + 1} loss {best_l:.3f}")
        if not improved:
            step = {k: v * 0.5 for k, v in step.items()}
    return best, best_l


def load_profile(root):
    try:
        with open(paths(root)["profile"], "r") as f:
            d = json.load(f)
        return {**default_params(), **d.get("params", {})}, d.get("meta", {})
    except Exception:
        return default_params(), {}


def save_profile(root, params, meta):
    pth = paths(root)
    os.makedirs(pth["dir"], exist_ok=True)
    if os.path.exists(pth["profile"]):
        os.makedirs(pth["backups"], exist_ok=True)
        shutil.copy2(pth["profile"], os.path.join(pth["backups"], f"field_profile_v2_{dt.datetime.now():%Y%m%d_%H%M%S}.json"))
    with open(pth["profile"], "w") as f:
        json.dump(dict(params=params, meta=meta), f, indent=1)


def cross_validate(corpus, F, folds=4, rounds=2, log=print, start=None, save_to=None, workers=None):
    """Fit on all-but-one fold, score on the held-out fold; compare with the untuned start profile.

    Returns (loss_before, loss_after, fold_params) where fold_params maps every slate to the profile that was fitted
    WITHOUT it (use these when you need an honest, out-of-sample field for a slate)."""
    order = np.argsort([_seed(A["slate"], 9) for A in corpus])
    res, fold_params = [], {}
    for f in range(folds):
        te = [corpus[i] for j, i in enumerate(order) if j % folds == f]
        tr = [corpus[i] for j, i in enumerate(order) if j % folds != f]
        ev_tr = Evaluator([Target(A, F) for A in tr], workers)
        p, l = fit_params(ev_tr, start or default_params(), rounds=rounds, log=lambda *a: None)
        ev_tr.close()
        ev_te = Evaluator([Target(A, F) for A in te], workers)
        l0 = ev_te(start or default_params(), salt=7)
        l1 = ev_te(p, salt=7)
        ev_te.close()
        log(f"  fold {f + 1}/{folds}: held-out slates {[A['slate'] for A in te]} loss start {l0:.3f} -> fitted {l1:.3f} (fitted on {len(tr)} others: {l:.3f})")
        res.append((l0, l1))
        for A in te:
            fold_params[A["slate"]] = p
    a0 = float(np.mean([r[0] for r in res]))
    a1 = float(np.mean([r[1] for r in res]))
    log(f"  cross-validated loss: start {a0:.3f} -> fitted {a1:.3f}")
    if save_to:
        with open(save_to, "w") as fh:
            json.dump(fold_params, fh, indent=1)
    return a0, a1, fold_params


def refit(root, log=print, rounds=2, F=8000, max_minutes=25, workers=None):
    """Called by import_results_all.py: update the corpus, re-fit, adopt only if better on held-out slates."""
    root = os.path.abspath(root)
    t0 = time.time()
    update_corpus(root, log=log)
    corpus = load_corpus(root)
    if len(corpus) < 4:
        return f"only {len(corpus)} slates in the field corpus; need at least 4 before fitting"
    cur, meta = load_profile(root)
    ev = Evaluator([Target(A, F) for A in corpus], workers)
    l_cur = ev(cur)
    log(f"  current profile: loss {l_cur:.3f} on {len(corpus)} slates")
    new, l_new = fit_params(ev, cur, rounds=rounds, log=log, deadline=time.time() + max_minutes * 60)
    ev.close()
    if l_new >= l_cur - 0.01:
        return f"kept the current field profile (re-fit gain {l_cur - l_new:+.3f} is below the 0.01 bar; {len(corpus)} slates)"
    cv0, cv1, _ = cross_validate(corpus, F, folds=4, rounds=1, log=log, start=cur, workers=workers)
    if cv1 > cv0 - 0.005:
        return f"kept the current field profile (fit helped in-sample {l_cur:.3f} -> {l_new:.3f} but not on held-out slates {cv0:.3f} -> {cv1:.3f})"
    save_profile(root, new, dict(slates=[A["slate"] for A in corpus], loss=round(l_new, 4), loss_before=round(l_cur, 4),
                                 cv_before=round(cv0, 4), cv_after=round(cv1, 4), F=F,
                                 fitted=dt.datetime.now().isoformat(timespec="seconds"),
                                 minutes=round((time.time() - t0) / 60, 1)))
    return f"field profile UPDATED: loss {l_cur:.3f} -> {l_new:.3f} (held-out {cv0:.3f} -> {cv1:.3f}) on {len(corpus)} slates"


# ======================================================================================================
# report + CLI
# ======================================================================================================

def report(root, F=20000, log=print):
    corpus = load_corpus(root)
    params, meta = load_profile(root)
    targets = [Target(A, F) for A in corpus]
    l, ls, parts = eval_params(targets, params, detail=True)
    log(f"fitted profile ({'saved' if meta else 'DEFAULT start values, not fitted'}): mean loss {l:.3f} over {len(corpus)} slates at F={F:,}")
    keys = list(TOL)
    real = {k: np.mean([T.real[k] for T in targets]) for k in keys}
    syn = {}
    for T in targets:
        rng = np.random.default_rng(_seed(T.A["slate"], 3))
        st = field_stats(T.A, generate(T.A, params, F, rng))
        for k in keys:
            syn.setdefault(k, []).append(st[k])
    log(f"{'statistic':<10}{'real':>10}{'fitted':>10}{'diff':>10}")
    for k in keys:
        log(f"{k:<10}{real[k]:>10.3f}{np.mean(syn[k]):>10.3f}{np.mean(syn[k]) - real[k]:>+10.3f}")
    return l


def top_report(root, F=20000, log=print):
    """How close is the field's TOP, in what players really scored? Per slate: generated minus real lineup score at the
    50th / 90th / 99th / 99.9th percentile, using each slate's out-of-sample profile (field_data/cv_fold_params.json)."""
    corpus = load_corpus(root)
    try:
        with open(os.path.join(paths(root)["dir"], "cv_fold_params.json")) as fh:
            cvp = json.load(fh)
    except Exception:
        cvp = {}
    qs = (50, 90, 99, 99.9)
    rows = []
    for A in corpus:
        if "act" not in A:
            continue
        sid = A["slate"]
        prm = cvp.get(sid) or load_profile(root)[0]
        act = np.where(np.isnan(A["act"]), A["proj"], A["act"])
        rs = act[real_subsample(A, F, seed=_seed(sid, 1))].sum(1)
        ss = act[generate(A, prm, F, np.random.default_rng(_seed(sid, 0)))].sum(1)
        g = [float(np.percentile(ss, q) - np.percentile(rs, q)) for q in qs]
        rows.append(g)
        log(f"  {sid}: generated minus real at p50/p90/p99/p99.9: " + " ".join(f"{x:+.1f}" for x in g))
    if rows:
        R = np.array(rows)
        log("  MEAN signed: " + " ".join(f"{x:+.1f}" for x in R.mean(0)) + "   MEAN abs: " + " ".join(f"{x:.1f}" for x in np.abs(R).mean(0)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["corpus", "report", "fit", "cv", "top"])
    ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--F", type=int, default=8000)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    os.chdir(root)
    sys.path.insert(0, root)
    if a.cmd == "corpus":
        update_corpus(root, only=set(a.only) if a.only else None)
    elif a.cmd == "report":
        report(root)
    elif a.cmd == "top":
        top_report(root)
    elif a.cmd == "cv":
        cross_validate(load_corpus(root), a.F, rounds=a.rounds, save_to=os.path.join(paths(root)['dir'], 'cv_fold_params.json'))
    else:
        print(refit(root, rounds=a.rounds, F=a.F))


if __name__ == "__main__":
    main()
