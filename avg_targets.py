"""
avg_targets.py - portfolio-level ownership-structure targets: "make my 150 lineups average what the top 1% averaged".

WHAT IT DOES
  The ownership rules (Min 10% / 20% / 30% owned players under / over $7K, Min $9K+ players) are PER-LINEUP floors: every
  lineup must pass them. Winning lineups do not all look alike - on an 8-game slate the average top-1% lineup holds 2.5
  players under $7K at 10%+, but only 62% of them hold 3 or more - so a floor of 3 in every lineup is stricter than the
  winners were. This module works on the PORTFOLIO instead: it looks up how many players of each bucket the top-1%
  lineups held on average on stored slates of the same size (the numbers on the Learning tab's "Ownership by slate
  size" panel), and re-runs the portfolio selection with a gentle tilt until your portfolio's average count per
  lineup sits within a tolerance of those averages. Individual lineups may be above or below the target.

  Targets are made consistent for the pool before the tilt starts. The buckets are nested (30%+ players are also 20%+
  players, which are also 10%+), and a bucket with few players cannot average more than Max Exposure allows, so averages
  taken across different slates can ask for something no portfolio on THIS pool can hold (e.g. 1.8 under-$7K 20%+ players
  per lineup when only two such players exist and each can appear in 70% of lineups, while also asking 0.55 at 30%+).
  feasible_targets() moves the targets to the closest set the pool can hold (least squares, weighted by how many stored
  slates stand behind each target), and the log shows both the stored average and the adjusted target.

  Every limit the normal selection enforces still holds (Max Exposure, Max Overlap, per-lineup rules, objective), because
  the tilt only multiplies each candidate's selection gain; it never edits lineups by hand.

YOUR OWN AVERAGES (avg_target_stars / _mid / _lowown / _lowown10 / _chalk / _cheap; 0 = off, can be used with or without winners mode)
  Type the average you want per lineup for: players $9K+, players priced $6K-8K, players under 5% owned, players under
  10% owned (these include the under-5% players, so e.g. 0.45 under 5% and 2 under 10% means 1.55 players owned 5-10%),
  players among the slate's 5 most-owned, and the cheapest player's salary ($, +/- $100). Where winners mode is also on, your $9K+ number
  replaces the stored one. Unlike a per-lineup minimum, 1.55 here means the portfolio AVERAGES 1.55 - lineups with 1 and
  lineups with 2 are both fine, and no lineup is ever rejected.

SETTINGS (all default OFF; see new_1.Settings)
  avg_target_mode   "off" | "winners"
  avg_target_tier   which lineups to mirror: "Top 1%" (default) | "Top 5%" | "Top 150" | "Field"
  avg_target_games  slate size to take the averages from; 0 = the number of games on this slate
  avg_target_tol    portfolio average may sit within +/- this many players of the target (default 0.25)
  avg_target_side   "both" (match) | "min" (at least the target) | "max" (at most the target)
  avg_target_proj_tol  stop tilting once the portfolio's average projection has fallen this many points (default 3.0)

Source data: field_data/pools/<slate>.npz and field_data/real/<slate>.npy (the same corpus as size_tables.py).
In a backtest the slate being tested is excluded (Settings.exclude_slate_id), so the targets never see its own result.
Nothing here imports new_1; the selection function is passed in.
"""
import glob
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BUCKETS = ("Under $7K, 10%+", "$7K+, 10%+", "Under $7K, 20%+", "$7K+, 20%+",
           "Under $7K, 30%+", "$7K+, 30%+", "$9K+ (any ownership)")
TH = (0.10, 0.20, 0.30)
TIERS = ("Field", "Top 5%", "Top 1%", "Top 150")
BETA_MAX = 6.0
MAX_ITER = 8
MAX_SELECT = 40      # cap on portfolio re-selections per build (each one costs a selection pass)
MAX_ROUNDS = 3       # direction refinements
LAM0 = 0.04          # first tilt strength; doubles each step (selection is very sensitive to weights)
CENTER_EPS = 0.02    # aim at the typed number: inside the band, keep tilting while the average is more than this many players off it
MIN_SLATES = 2      # a target needs at least this many stored slates behind it; nearby sizes are added until it has
CAP_FRAC = 0.97      # a bucket is never asked to average more than this share of what Max Exposure allows
CHAINS = ((0, 2, 4), (1, 3, 5))        # Under $7K / $7K+ : 10%+ , 20%+ , 30%+ (each a subset of the one before)
_NEST = np.array([[1.0, 1.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])   # cumulative counts from the three rings
_CACHE = {}


def bucket_flags(sal, own, split=7000.0, star=9000.0):
    """[N x 7] bool - which ownership buckets each player belongs to (same definitions as the lineup rules:
    projected ownership at or over the threshold, salary under / at-or-over the split; stars by salary alone)."""
    sal = np.asarray(sal, float)
    own = np.asarray(own, float)
    cols = []
    for th in TH:
        hit = own >= th - 1e-9
        cols.append(hit & (sal < split))
        cols.append(hit & (sal >= split))
    cols.append(sal >= star)
    return np.column_stack(cols)


def _tier_cut(tier, n):
    t = str(tier).strip().lower()
    if t.startswith("field"):
        return n
    if t.startswith("top 5"):
        return max(1, int(0.05 * n))
    if t.startswith("top 150"):
        return min(150, n)
    return max(1, int(0.01 * n))


def _corpus(root, fix=False):
    """[(slate_id, n_games, sal, own, real_lineups)] - cached until the corpus changes."""
    pools = os.path.join(root, "field_data", "pools")
    files = sorted(glob.glob(os.path.join(pools, "*.npz")))
    stamp = (len(files), max((os.path.getmtime(f) for f in files), default=0))
    hit = _CACHE.get(("corpus", root, bool(fix)))
    if hit and hit[0] == stamp:
        return hit[1]
    out = []
    _fixed = {}
    if fix:
        try:
            import own_correct
            _fixed = own_correct.corpus_own(root)
        except Exception:
            _fixed = {}
    for f in files:
        sid = os.path.basename(f)[:-4]
        rp = os.path.join(root, "field_data", "real", f"{sid}.npy")
        if not os.path.exists(rp):
            continue
        try:
            z = np.load(f, allow_pickle=False)
            sal, own, game = np.asarray(z["sal"], float), np.asarray(z["own"], float), np.asarray(z["game"])
            real = np.load(rp).astype(int)
        except Exception:
            continue
        if real.ndim != 2 or len(real) < 100:
            continue
        if fix:
            own = _fixed.get(sid, own)
        out.append((sid, int(len(np.unique(game))), sal, own, real))
    _CACHE[("corpus", root, bool(fix))] = (stamp, out)
    return out


def corpus_targets(root, n_games, tier="Top 1%", split=7000.0, star=9000.0, exclude_id="", fix=False):
    """-> (targets {bucket: average count per lineup, or None when no stored slate had such a player}, meta)
    Each stored slate of the chosen size counts once; slates whose pool had no player in a bucket are left out of that
    bucket's average (the panel's asterisk rule). When fewer than MIN_SLATES stored slates have exactly n_games, the
    nearest sizes are added until there are enough."""
    sl = [s for s in _corpus(root, fix) if str(s[0]) != str(exclude_id or "")]
    sizes = sorted({s[1] for s in sl})
    meta = dict(games=None, sizes=[], slates=[], note="", n_by_bucket={})
    if not sizes:
        meta["note"] = "no stored slates in the field corpus"
        return {b: None for b in BUCKETS}, meta
    use, used_sizes = [], []
    for g in sorted(sizes, key=lambda x: (abs(x - n_games), -x)):
        if used_sizes and len(use) >= MIN_SLATES:
            break
        used_sizes.append(g)
        use += [s for s in sl if s[1] == g]
    if used_sizes != [n_games]:
        meta["note"] = (f"only {sum(1 for s in sl if s[1] == n_games)} stored {n_games}-game slate(s); "
                        f"also using {', '.join(str(x) for x in used_sizes if x != n_games)}-game slates")
    meta["games"] = n_games
    meta["sizes"] = used_sizes
    meta["slates"] = [s[0] for s in use]
    vals = {b: [] for b in BUCKETS}
    for sid, _g, sal, own, real in use:
        F = bucket_flags(sal, own, split, star)
        cut = _tier_cut(tier, len(real))
        for j, b in enumerate(BUCKETS):
            if F[:, j].any():
                vals[b].append(float(F[:, j][real[:cut]].sum(1).mean()))
    meta["n_by_bucket"] = {b: len(v) for b, v in vals.items()}
    return {b: (float(np.mean(v)) if v else None) for b, v in vals.items()}, meta


def _fit_rings(t, w, caps, sweeps=300):
    """Closest feasible cumulative averages. Splits each chain (10%+, 20%+, 30%+) into its three rings (10-20%, 20-30%,
    30%+), each of which must lie between 0 and what Max Exposure lets its players supply, and fits the cumulative
    targets t (nan = none) by weighted least squares. Box-constrained, so coordinate descent is exact. -> [3] cumulative."""
    t = np.asarray(t, float)
    have = np.isfinite(t)
    W = np.where(have, np.asarray(w, float), 0.0)
    y = np.where(have, t, 0.0)
    r = np.zeros(3)
    for _ in range(sweeps):
        moved = 0.0
        for k in range(3):
            col = _NEST[:, k]
            den = float((W * col * col).sum())
            if den <= 0.0:
                continue
            e = _NEST @ r - y
            new = float(np.clip(r[k] - (W * col * e).sum() / den, 0.0, caps[k]))
            moved = max(moved, abs(new - r[k]))
            r[k] = new
        if moved < 1e-10:
            break
    return _NEST @ r


def feasible_targets(tg, n_by, flags, max_cnt, n_target, side="both"):
    """-> (T, raw), both [7] in BUCKETS order, nan where there is no target or the pool has no player in the bucket.
    raw is the stored average; T is what the portfolio is asked to hit on this pool. T never exceeds what Max Exposure
    allows. For side 'both' the three buckets of each chain are also made consistent with each other (see the module note);
    for 'min' / 'max' only the exposure limit applies, because one-sided limits on nested buckets cannot conflict."""
    raw = np.array([np.nan if tg.get(b) is None else float(tg[b]) for b in BUCKETS])
    raw[~flags.any(0)] = np.nan
    nt = max(int(n_target), 1)
    cap = CAP_FRAC * (flags * np.asarray(max_cnt, float)[:, None]).sum(0) / nt
    T = np.where(np.isfinite(raw), np.minimum(raw, cap), np.nan)
    if str(side).strip().lower() != "both":
        return T, raw
    for ch in CHAINS:
        idx = list(ch)
        if np.isfinite(raw[idx]).sum() < 2:
            continue                                  # a single target has nothing to be consistent with
        m = flags[:, idx]
        rings = (m[:, 0] & ~m[:, 1], m[:, 1] & ~m[:, 2], m[:, 2])
        caps = np.array([CAP_FRAC * float(np.asarray(max_cnt, float)[r].sum()) / nt for r in rings])
        w = np.array([max(1, int(n_by.get(BUCKETS[i], 1) or 1)) for i in idx], float)
        cum = _fit_rings(raw[idx], w, caps)
        for k, i in enumerate(idx):
            if np.isfinite(raw[i]):
                T[i] = float(cum[k])
    return T, raw


# ---------------------------------------------------------------------------------------------------------------------
# YOUR OWN AVERAGES: typed targets for traits the stored winners showed (0 = off). They work exactly like the stored-
# winner buckets - the portfolio is tilted until its AVERAGE per lineup sits within tolerance; no lineup is ever rejected.
B5_LO = tuple(range(0, 70, 5))       # projected-ownership brackets, 5-point steps: 0-5 ... 65-70 (lower edge inclusive)
B10_LO = tuple(range(0, 70, 10))     # 10-point steps: 0-10 ... 60-70
B5_NAMES = tuple(f"Players owned {x}-{x + 5}%" for x in B5_LO)
B10_NAMES = tuple(f"Players owned {x}-{x + 10}% (10-pt bracket)" for x in B10_LO)
EXTRA = ("Players $6K-8K", "Players under 5% owned", "Players among 5 most-owned", "Players under 10% owned") \
        + B5_NAMES + B10_NAMES + ("Cheapest player salary ($)",)
NAMES = tuple(BUCKETS) + EXTRA      # 12 columns: 0-6 stored-winner buckets, 7-10 count traits, 11 cheapest player's salary
CHEAP = len(NAMES) - 1              # column of the cheapest-player salary (always last; every column before it is a count)
B5_KEYS = tuple(f"avg_target_b5_{x}" for x in B5_LO)
B10_KEYS = tuple(f"avg_target_b10_{x}" for x in B10_LO)
# typed averages for the six salary x ownership buckets (columns 0-5 = BUCKETS order); each replaces that bucket's stored-winner number
OWN_KEYS = ("avg_target_own10_low", "avg_target_own10_high", "avg_target_own20_low", "avg_target_own20_high",
            "avg_target_own30_low", "avg_target_own30_high")
CUSTOM_KEYS = ("avg_target_stars", "avg_target_mid", "avg_target_lowown", "avg_target_chalk", "avg_target_cheap",
               "avg_target_lowown10") + B5_KEYS + B10_KEYS + OWN_KEYS
CUSTOM_COL = (6, 7, 8, 9, CHEAP, 10) + tuple(range(11, 11 + len(B5_LO) + len(B10_LO))) + (0, 1, 2, 3, 4, 5)   # column each setting drives
CHEAP_TOL = 100.0                   # tolerance for the cheapest-player salary, in dollars


def custom_targets(s):
    """{column: typed average} for every custom setting above 0."""
    out = {}
    for key, col in zip(CUSTOM_KEYS, CUSTOM_COL):
        try:
            v = float(getattr(s, key, 0.0) or 0.0)
        except Exception:
            v = 0.0
        if v > 0.0:
            out[col] = v
    return out


def is_on(s):
    """True when stored-winner mirroring is on or any of your own averages is set."""
    return str(getattr(s, "avg_target_mode", "off") or "off").strip().lower() != "off" or bool(custom_targets(s))


def extra_flags(sal, own):
    """[N x 4 + 21 brackets] bool: priced above $6,000 and under $8,000 | under 5% owned | one of the 5 most-owned players on the slate |
    under 10% owned (the exact complement of the "10%+" buckets, so under-10% + 10%+ always makes the whole lineup)."""
    sal = np.asarray(sal, float)
    own = np.asarray(own, float)
    rank = np.argsort(np.argsort(-own, kind="stable"), kind="stable")
    cols = [(sal > 6000.0) & (sal < 8000.0), own < 0.05, rank < 5, own < 0.10 - 1e-9]
    for lo in B5_LO:                      # 5-point brackets, lower edge inclusive
        cols.append((own >= lo / 100.0 - 1e-9) & (own < (lo + 5) / 100.0 - 1e-9))
    for lo in B10_LO:                     # 10-point brackets
        cols.append((own >= lo / 100.0 - 1e-9) & (own < (lo + 10) / 100.0 - 1e-9))
    return np.column_stack(cols)


def apply_targets(chosen, cands, P, member, pool, s, weights, select_fn, log=print, root=HERE):
    """Re-select the portfolio with a growing tilt toward the target averages (stored winners and/or your own numbers).
    Returns a new list of candidate indices, or the base portfolio when nothing is on, the targets are already met, or
    nothing better fits. Never raises."""
    base = list(chosen)
    mode = str(getattr(s, "avg_target_mode", "off") or "off").strip().lower()
    winners = mode != "off"
    mine = custom_targets(s)
    if (not winners and not mine) or len(base) < 2:
        return base
    try:
        players = pool.all_players()
        own = np.array([float(p.ownership or 0.0) for p in players])
        sal = np.array([float(p.salary) for p in players])
        proj_p = np.array([float(p.projection) for p in players])
        split = float(getattr(s, "own_split", 7000) or 7000)
        star = float(getattr(s, "star_salary", 9000) or 9000)
        flags = bucket_flags(sal, own, split, star)
        Fall = np.column_stack([flags, extra_flags(sal, own)])             # players x (NAMES minus the cheapest-salary column) yes/no columns
        nf = len(NAMES)
        side = str(getattr(s, "avg_target_side", "both") or "both").strip().lower()
        tol = max(0.0, float(getattr(s, "avg_target_tol", 0.25)))
        n_target = int(s.lineups)
        max_cnt = np.array([int(math.floor((p.max_exposure if p.max_exposure is not None else s.max_exposure)
                                           * n_target + 1e-9)) for p in players], float)
        keys = [list(c["key"]) for c in cands]
        cheap_c = np.array([sal[k].min() for k in keys])
        T = np.full(nf, np.nan)
        raw = np.full(nf, np.nan)
        meta = dict(games=None, sizes=[], slates=[], note="", n_by_bucket={})
        what = []
        if winners:
            g_set = int(getattr(s, "avg_target_games", 0) or 0)
            n_games = g_set if g_set > 0 else int(len(np.unique(np.asarray(pool.game_idx))))
            tier = str(getattr(s, "avg_target_tier", "Top 1%") or "Top 1%")
            tg, meta = corpus_targets(root, n_games, tier, split, star, getattr(s, "exclude_slate_id", "") or "",
                                      bool(getattr(s, "own_correct", False)))
            T[:7], raw[:7] = feasible_targets(tg, meta["n_by_bucket"], flags, max_cnt, n_target, side)
            srcw = (f"{tier} lineups on {'/'.join(str(x) for x in meta['sizes'])}-game slates "
                    f"({len(meta['slates'])} stored: {', '.join(meta['slates'])})")
            if meta["note"]:
                srcw += f" [{meta['note']}]"
            what.append(f"mirroring {srcw}")
        capf = CAP_FRAC * (Fall * max_cnt[:, None]).sum(0) / max(n_target, 1)   # most a column can average under Max Exposure
        used_mine = []
        for col, v in sorted(mine.items()):
            if col == CHEAP:
                T[col] = float(np.clip(v, cheap_c.min(), cheap_c.max()))
                raw[col] = v
            elif not Fall[:, col].any():
                log(f"  your target for '{NAMES[col]}' is skipped: this pool has no such players.")
                continue
            else:
                T[col] = min(v, float(capf[col]))
                raw[col] = v
            used_mine.append(col)
        if 8 in used_mine and 10 in used_mine and T[10] < T[8] - 1e-9:
            log(f"  your 'under 10% owned' target ({T[10]:.2f}) is below your 'under 5% owned' target ({T[8]:.2f}); every player under 5% "
                f"is also under 10%, so it was raised to {T[8]:.2f}.")
            T[10] = raw[10] = T[8]
        if used_mine:
            what.append("your own averages for " + ", ".join(NAMES[c] for c in used_mine))
        act = np.flatnonzero(np.isfinite(T))
        if act.size == 0:
            log("Average targets: nothing to match (no stored slates, or this pool has no players in the buckets).")
            return base
        tolv = np.array([tol] * CHEAP + [CHEAP_TOL])
        lo = np.where(np.isfinite(T), T - tolv, -np.inf) if side in ("both", "min") else np.full(nf, -np.inf)
        hi = np.where(np.isfinite(T), T + tolv, np.inf) if side in ("both", "max") else np.full(nf, np.inf)
        p_tol = float(getattr(s, "avg_target_proj_tol", 3.0))

        proj_c = np.array([proj_p[k].sum() for k in keys])
        C = np.column_stack([member.astype(np.float32) @ Fall.astype(np.float32),
                             cheap_c.astype(np.float32)])                  # candidate x column values
        sd = C.std(0) + 0.05
        w0 = np.ones(len(cands)) if weights is None else np.asarray(weights, dtype=float)

        def fmt(j, x):
            return f"{x:,.0f}" if j == CHEAP else f"{x:4.2f}"

        def dev(a):
            d = np.maximum(lo - a, 0.0) + np.maximum(a - hi, 0.0)
            d[~np.isfinite(T)] = 0.0
            return d

        ce = np.array([CENTER_EPS] * CHEAP + [CENTER_EPS * 1000.0])   # $20 for the cheapest-player target
        cs = np.array([1.0] * CHEAP + [0.01])                           # cheapest-player gap counted per $100
        up_ok, dn_ok = side in ("both", "min"), side in ("both", "max")

        def gap(a):                                  # how far from the typed number itself (not the band edge)
            g = (np.maximum(T - a - ce, 0.0) if up_ok else 0.0) + (np.maximum(a - T - ce, 0.0) if dn_ok else 0.0)
            g = np.where(np.isfinite(T), g * cs, 0.0)
            return float(g.sum())

        def score(a):                                # outside the band counts 10x; inside it, closer to the number wins
            return 10.0 * float(dev(a).sum()) + gap(a)

        a0 = C[base].mean(0)
        base_proj = float(proj_c[base].mean())
        log(f"Average targets: {'; '.join(what)}; tolerance +/-{tol:.2f} players"
            f"{f' (+/-${CHEAP_TOL:.0f} for the cheapest player)' if CHEAP in used_mine else ''}, side '{side}'.")
        if dev(a0).sum() < 1e-9 and gap(a0) < 1e-9:
            log("  the base portfolio is already on every target; nothing to change.")
            return base

        n_req = max(n_target, len(base))
        results = [(0, base, a0, float(dev(a0).sum()), base_proj)]
        state = {"n": 0}

        def evaluate(b_vec):
            z = C @ b_vec
            w = w0 * np.exp(np.clip(z - z.mean(), -25.0, 25.0))
            sel = list(select_fn(P, member, cands, n_req, s, pool, w))
            state["n"] += 1
            if len(sel) < len(base) or len(set(sel)) != len(sel):
                return None
            a = C[sel].mean(0)
            return sel, a, float(dev(a).sum()), float(proj_c[sel].mean())

        def direction(a):
            err = np.zeros(nf)
            for j in act:
                if (up_ok and a[j] < T[j] - ce[j]) or (dn_ok and a[j] > T[j] + ce[j]):
                    err[j] = T[j] - a[j]
            d = err / sd ** 2
            m = float(np.abs(d).max())
            return d / m if m > 0 else d

        beta_ref = np.zeros(nf)
        a_ref, dv_ref, step_no = a0, score(a0), 0
        for rnd in range(1, MAX_ROUNDS + 1):
            d = direction(a_ref)
            if not d.any() or state["n"] >= MAX_SELECT:
                break
            lam = LAM0
            best = None
            while state["n"] < MAX_SELECT:
                b_try = np.clip(beta_ref + lam * d, -BETA_MAX, BETA_MAX)
                r = evaluate(b_try)
                if r is None:
                    log(f"  round {rnd}, strength {lam:g}: too few unique lineups fit; stopping this round.")
                    break
                sel, a, dv, pj = r
                if pj < base_proj - p_tol - 1e-6:
                    log(f"  round {rnd}, strength {lam:g}: average projection {pj:.1f} ({pj - base_proj:+.1f}) is past "
                        f"the limit ({p_tol:.1f}); stopping this round.")
                    break
                step_no += 1
                results.append((step_no, sel, a, dv, pj))
                sc = score(a)
                log(f"  round {rnd}, strength {lam:g}: miss {dv:.2f} (sum of how far outside tolerance), "
                    f"off-target {gap(a):.2f}, average projection {pj:.1f} ({pj - base_proj:+.1f})")
                if best is None or sc < best[2] - 1e-9:
                    best = (b_try, a, sc)
                elif sc > best[2] + 1e-9:
                    break                                  # got worse: the sweep has passed its best point
                if sc <= 1e-9:
                    break
                lam *= 2.0
            if best is None or best[2] > dv_ref - 1e-6:
                break
            beta_ref, a_ref, dv_ref = best
            if dv_ref <= 1e-9:
                break
        ok = [r for r in results if r[4] >= base_proj - p_tol - 1e-6]
        best = min(ok, key=lambda r: (score(r[2]), r[0])) if ok else results[0]
        fin = best[1]
        lines = []
        for j in act:
            if j in used_mine:
                src = ""
                note = "" if abs(T[j] - raw[j]) < (0.5 if j == CHEAP else 0.005) else \
                    f" (yours {fmt(j, raw[j])}; limited to what this pool allows)"
            else:
                src = f" ({meta['n_by_bucket'].get(NAMES[j], 0)} slates)"
                note = "" if abs(T[j] - raw[j]) < 0.005 else \
                    f" (stored average {raw[j]:4.2f}, adjusted to what this pool can hold)"
            lines.append(f"    {NAMES[j]:<28} target {fmt(j, T[j])}{src}{note}"
                         f" | base {fmt(j, a0[j])} -> final {fmt(j, best[2][j])}"
                         f"{'' if dev(best[2])[j] < 1e-9 else '  (outside tolerance)'}")
        log(f"  using {'the base portfolio' if best[0] == 0 else 'tilt step ' + str(best[0])}: miss {best[3]:.2f} "
            f"(base {results[0][3]:.2f}), off-target {gap(best[2]):.2f} (base {gap(a0):.2f}), average projection {best[4]:.1f} ({best[4] - base_proj:+.1f}). "
            f"Average per lineup:")
        for ln in lines:
            log(ln)
        return list(fin)
    except Exception as e:      # a failed tilt must never break a build
        log(f"Average targets skipped ({type(e).__name__}: {e}); using the normal portfolio.")
        return base


def summary_text(s, pool, lineups, root=HERE):
    """Text block for the Simulation Report: every average setting that is switched on (your own numbers, plus the stored-winner
    buckets when avg_target_mode is on) next to what the finished portfolio actually averages per lineup. Never raises;
    returns "" when nothing is on."""
    try:
        mode = str(getattr(s, "avg_target_mode", "off") or "off").strip().lower()
        winners = mode != "off"
        mine = custom_targets(s)
        if (not winners and not mine) or not lineups:
            return ""
        players = pool.all_players()
        own = np.array([float(p.ownership or 0.0) for p in players])
        sal = np.array([float(p.salary) for p in players])
        split = float(getattr(s, "own_split", 7000) or 7000)
        star = float(getattr(s, "star_salary", 9000) or 9000)
        Fall = np.column_stack([bucket_flags(sal, own, split, star), extra_flags(sal, own)]).astype(float)
        idx = [list(l) for l in lineups]
        built = np.array([Fall[k].sum(0) for k in idx]).mean(0)          # average count per lineup, every column but the cheapest-salary one
        cheap = float(np.mean([sal[k].min() for k in idx]))
        side = str(getattr(s, "avg_target_side", "both") or "both").strip().lower()
        tol = max(0.0, float(getattr(s, "avg_target_tol", 0.25)))
        rows = []                                                         # (column, kind, target)
        head = []
        stored = {}
        if winners:
            g_set = int(getattr(s, "avg_target_games", 0) or 0)
            n_games = g_set if g_set > 0 else int(len(np.unique(np.asarray(pool.game_idx))))
            tier = str(getattr(s, "avg_target_tier", "Top 1%") or "Top 1%")
            tg, meta = corpus_targets(root, n_games, tier, split, star, getattr(s, "exclude_slate_id", "") or "",
                                      bool(getattr(s, "own_correct", False)))
            stored = {j: tg.get(b) for j, b in enumerate(BUCKETS)}
            head.append(f"winners mode: {tier} lineups on {'/'.join(str(x) for x in meta['sizes'])}-game slates "
                        f"({len(meta['slates'])} stored slates)")
        for j in range(len(BUCKETS)):
            if j in mine:
                rows.append((j, "yours", mine[j]))
            elif winners and stored.get(j) is not None and Fall[:, j].any():
                rows.append((j, "winners", stored[j]))
        for col in sorted(mine):
            if col >= len(BUCKETS):
                rows.append((col, "yours", mine[col]))
        if not rows:
            return ""
        out = ["AVERAGE TARGETS - what your lineups averaged (only settings that are on)",
               f"  side '{side}', tolerance +/-{tol:.2f} players" + ("; " + "; ".join(head) if head else "")]
        for col, kind, t in rows:
            if col == CHEAP:
                b, tt, fmtv, tl = cheap, float(t), (lambda x: f"${x:,.0f}"), CHEAP_TOL
            else:
                b, tt, fmtv, tl = float(built[col]), float(t), (lambda x: f"{x:5.2f}"), tol
            if side in ("both", "min") and b < tt - tl - 1e-9:
                flag = f"   short by {tt - b:.2f}" if col != CHEAP else f"   short by ${tt - b:,.0f}"
            elif side in ("both", "max") and b > tt + tl + 1e-9:
                flag = f"   over by {b - tt:.2f}" if col != CHEAP else f"   over by ${b - tt:,.0f}"
            else:
                flag = "   ok"
            out.append(f"  {NAMES[col]:<34}{kind:>8} {fmtv(tt):>7}   built {fmtv(b):>7}{flag}")
        return "\n".join(out)
    except Exception as e:
        return f"(average-target summary unavailable: {type(e).__name__}: {e})"
