"""
field_model.py - a synthetic contest field that behaves like a REAL one
=======================================================================

Fitted against two real FanDuel contests (83k and 95k entries, with every
entry's lineup).  What the real fields do that the old generator did not:

  1. They spend (almost) all the salary: ~76-82% of entries use >= $59,800 and
     only ~2% leave more than $1,000.  The old generator averaged $59,340 with
     27% of lineups under $59,000, i.e. a field that is too WEAK.
  2. Their player exposures equal the published ownership.  The old generator
     under-delivered chalk by 15-30% (e.g. 27% vs 39% for a 39%-owned player)
     because position and salary legality bias sequential sampling.
     -> exposures are now matched by iterative proportional fitting.
  3. Lineup-level ownership is far more spread out (sd 94 / 58 vs 60 / 38):
     many chalky lineups AND many contrarian ones.
  4. ~25% of all entries are CLONES - lineups that appear 100+ times (optimizer
     output shared by thousands of users), and ~40% of entries have a
     duplicate somewhere.  Old generator: ~0%.  Duplicates split top prizes, so
     a lineup that clones a popular build is worth far less than its score
     suggests (see the tie-aware PortfolioSimulator.finish_pct patch).

Parameters live in field_profile.json (next to this file) so that
`python field_calibration.py results1.csv results2.csv --fit`
can re-fit them as you collect more contests, without editing code.
"""

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROFILE_PATH = os.environ.get("FIELD_PROFILE_PATH") or os.path.join(HERE, "field_profile.json")

DEFAULTS = dict(
    spend_tol=300,            # last slot must leave at most this much salary unspent
    temp_lo=0.45, temp_hi=2.0,  # per-lineup chalk temperature range (<1 chalkier)
    clone_share=0.25,         # share of field entries that are clones of popular lineups
    clone_pool=600,           # distinct popular lineups per 20,000 entries
    zipf_a=1.0,               # how concentrated the clones are on the most popular lineups
    clone_temp_lo=0.35, clone_temp_hi=0.70,
    clone_proj_pull=1.5,      # popular lineups lean to the highest-projected builds
    ipf_iters=3, ipf_pilot=1500, ipf_power=0.8,
)


def load_profile():
    p = dict(DEFAULTS)
    try:
        with open(PROFILE_PATH, "r", encoding="utf-8") as f:
            p.update({k: v for k, v in json.load(f).get("params", {}).items() if k in DEFAULTS})
    except Exception:
        pass
    return p


def save_profile(params, meta=None):
    with open(PROFILE_PATH, "w", encoding="utf-8") as f:
        json.dump(dict(params=params, meta=meta or {}), f, indent=1)


def make_generator(Base):
    """Return a FieldGenerator subclass of the optimizer's own class."""

    class RealisticFieldGenerator(Base):

        def __init__(self, params=None):
            super().__init__()
            self.P = dict(load_profile() if params is None else {**DEFAULTS, **params})

        # ---- one pass of the original sampler with temporary class settings
        def _base(self, pool, settings, rng, F, own, tol, temp, stop=None):
            old = (self.SPEND_TOL, self.TEMP_RANGE)
            self.SPEND_TOL, self.TEMP_RANGE = tol, temp
            try:
                return Base.generate(self, pool, settings, rng, F, own=own, log=None, stop=stop)
            finally:
                self.SPEND_TOL, self.TEMP_RANGE = old

        def generate(self, pool, settings, rng, F, own=None, log=None, stop=None):
            P = self.P
            N = len(pool.all_players())
            target = np.maximum(pool.array("ownership") if own is None else np.asarray(own, float), 1e-4)
            tol = float(P["spend_tol"])
            temp = (float(P["temp_lo"]), float(P["temp_hi"]))

            # 1) match exposures to ownership (iterative proportional fitting)
            w = target.copy()
            err0 = err1 = 0.0
            for it in range(int(P["ipf_iters"])):
                pilot = self._base(pool, settings, rng, int(P["ipf_pilot"]), w, tol, temp, stop=stop)
                if len(pilot) == 0:
                    break
                got = np.bincount(pilot.ravel(), minlength=N) / len(pilot)
                if it == 0:
                    err0 = float(np.abs(got - target).sum())
                ratio = np.clip(target / np.maximum(got, 1e-4), 0.4, 2.5) ** float(P["ipf_power"])
                w = np.clip(w * ratio, 1e-4, None)
            n_clone = int(round(F * float(P["clone_share"])))
            n_main = F - n_clone
            main = self._base(pool, settings, rng, n_main, w, tol, temp, stop=stop)
            parts = [main]

            # 2) clones: a small set of popular, chalk-heavy, high-projection lineups
            if n_clone > 0:
                M = max(5, int(round(float(P["clone_pool"]) * F / 20000.0)))
                cand = self._base(pool, settings, rng, M * 3, w, min(tol, 250),
                                  (float(P["clone_temp_lo"]), float(P["clone_temp_hi"])), stop=stop)
                if len(cand) > 0:
                    proj = pool.array("projection")
                    sc = proj[cand].sum(axis=1)
                    z = (sc - sc.mean()) / max(sc.std(), 1e-6)
                    key = np.sort(cand, axis=1)
                    _, first = np.unique(key, axis=0, return_index=True)
                    cand, z = cand[first], z[first]
                    p = np.exp(float(P["clone_proj_pull"]) * z)
                    p /= p.sum()
                    k = min(M, len(cand))
                    pick = rng.choice(len(cand), size=k, replace=False, p=p)
                    pick = pick[np.argsort(-z[pick])]            # most projected first
                    wts = 1.0 / np.arange(1, k + 1) ** float(P["zipf_a"])
                    wts /= wts.sum()
                    reps = rng.multinomial(n_clone, wts)
                    parts.append(np.repeat(cand[pick], reps, axis=0))
            out = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
            out = out[rng.permutation(len(out))]
            if log is not None:
                key = np.sort(out, axis=1)
                _, cnt = np.unique(key, axis=0, return_counts=True)
                got = np.bincount(out.ravel(), minlength=N) / len(out)
                log(f"Field: {len(out):,} lineups | unique {len(cnt) / len(out):.0%}, "
                    f"in duplicated lineups {cnt[cnt >= 2].sum() / len(out):.0%}, "
                    f"top clone {cnt.max() / len(out):.1%} | exposure vs ownership error "
                    f"{err0:.2f} -> {float(np.abs(got - target).sum()):.2f}")
            return out

    return RealisticFieldGenerator
