"""Drop-in contest-field generator for new_1.py, built on field_learner (fitted on real contests).

Used only when Settings.field_engine == "learner" (or the environment variable FIELD_ENGINE=learner). Same call as
FieldGenerator.generate; it returns an (F, slots) array of player indices.  It replaces BOTH the old field model and
the 'sharp clone' injection: the copies of popular lineups are part of the fitted field (clone_share in the profile).

If anything it needs is missing (profile, sklearn, corpus) it raises, and new_1.py falls back to the old generator.
"""
import os
import numpy as np
import field_learner as fl

_CACHE = {}


def _root():
    return os.path.dirname(os.path.abspath(__file__))


def _profile():
    if "profile" not in _CACHE:
        alt = os.environ.get("FIELD_PROFILE")       # nov 29: backtests only - test another fitted profile (unset = live profile)
        if alt:
            import json
            with open(alt if os.path.isabs(alt) else os.path.join(_root(), alt)) as fh:
                d = json.load(fh)
            _CACHE["profile"] = {**fl.default_params(), **d["params"]}
            return _CACHE["profile"]
        params, meta = fl.load_profile(_root())
        if not meta:
            raise RuntimeError("no fitted field profile yet (field_data/field_profile_v2.json); run field_learner.py fit")
        _CACHE["profile"] = params
    return _CACHE["profile"]


def _tilt():
    if "tilt" not in _CACHE:
        _CACHE["tilt"] = fl.tilt_model(_root())      # None when it cannot be built: the raw ownership is used
    return _CACHE["tilt"]


class LearnerFieldGenerator:
    def generate(self, pool, settings, rng, F, own=None, log=None, stop=None):
        players = pool.all_players()
        slots = settings.slots()
        elig = np.array([[bool(p.position_set & slots[si][1]) for p in players] for si in range(len(slots))], dtype=bool)
        A = dict(sal=pool.array("salary"), proj=pool.array("projection"), own=pool.array("ownership"),
                 team=np.asarray(pool.team_idx, dtype=np.int16), game=np.asarray(pool.game_idx, dtype=np.int16),
                 elig=elig, cap=float(settings.salary_cap), max_per_team=4)
        base = np.maximum(A["own"] if own is None else np.asarray(own, float), 1e-4)
        t = _tilt()
        if t is not None:
            try:
                base = t.apply(A, base)
            except Exception as e:
                if log:
                    log(f"(field engine: ownership correction skipped: {e})")
        out = fl.generate(A, _profile(), F, rng, own=base)
        if len(out) != F:
            raise RuntimeError(f"field engine returned {len(out)} of {F} lineups")
        if log:
            log(f"Field engine: fitted field model, {F:,} lineups" + (" (ownership corrected)" if t is not None else ""))
        return out.astype(np.int32)
