"""
calibration_report.py - is the simulation's SPREAD right?  (run before more tuning)
===================================================================================

    python calibration_report.py                      every archived slate that has results
    python calibration_report.py --slates 136005 ...  only these slates
    python calibration_report.py --scale 0.9 1.0 1.1  also test those sigma_e_scale values
    python calibration_report.py --sims 3000 --fast   quicker (default sims 3000)

Why: Auto-Tune scores settings by top-1% hits, which are a handful of events per slate.
This report instead uses EVERY player-game and the contest's real score cutoffs, so it
measures the simulation directly, with far more statistical power.

Each slate is rebuilt the way a backtest is (same availability rule, NBA logs cut at the
slate date, learned models leave-the-slate-out), stopping after the simulation + field.

Three checks
  1. PLAYER SPREAD   where each player's real score fell inside his own simulated
                     distribution (PIT -> z-score).  sd(z) = 1 means the spread is right;
                     > 1 means the sim is too narrow.  Gives a recommended sigma_e_scale.
  2. TEAM CLUSTERING do teammates' results move together as much as the sim says?
                     ratio > 1 = real teams are MORE correlated (stacks are underrated).
  3. CONTEST CUTOFFS real top-1% / top-0.1% score vs the sim's field cutoffs.
                     Mixes simulation tails and the field model, so read it as "does the
                     world the optimizer believes in match the contest it was played in".

Output: printed report, logs/calibration_report.txt, logs/calibration_by_slate.csv.
Nothing in your settings is changed; apply a recommendation yourself (or let Auto-Tune
test it: Settings 'Sim volatility scale' = sigma_e_scale).
"""

import argparse
import copy
import faulthandler
import importlib
import json
import math
import os
import sys
import threading
import time
from statistics import NormalDist

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

MIN_PLAYERS_FOR_TEAM = 4
TIERS = [("$9k+", 9000, 1e9), ("$6.5-9k", 6500, 9000), ("$5-6.5k", 5000, 6500), ("<$5k", 0, 5000)]
_ND = NormalDist()


def _ndtri(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 0.002, 0.998)
    try:
        from scipy.special import ndtri
        return ndtri(p)
    except Exception:
        return np.vectorize(_ND.inv_cdf)(p)


class _UI:
    def __init__(self):
        self.lines = []

    def log(self, m):
        m = str(m)
        if "Shape" in m or "shape" in m:
            self.lines.append(m.strip())

    def update_progress(self, c, t): pass
    def set_status(self, s): pass
    def post(self, kind, payload=None): pass
    def stats(self, **kw): pass


class _App:
    tuning = True
    tune_paused = False
    pause_requested = False

    class ui:
        @staticmethod
        def log(m): print(m)
        @staticmethod
        def set_status(s): pass

    def send_push(self, t, b): pass


# ----------------------------------------------------------------------
def _base_config(profile):
    import auto_tune as at
    if profile and os.path.exists(profile):
        try:
            with open(profile, "r", encoding="utf-8") as f:
                d = json.load(f)
            return dict(d.get("settings", d)), f"profile {os.path.basename(profile)}"
        except Exception as e:
            print(f"(could not read {profile}: {e}; using the Auto-Tune base)")
    cur = os.path.join(HERE, "profiles", "autotune_current.json")
    if os.path.exists(cur):
        try:
            with open(cur, "r", encoding="utf-8") as f:
                return dict(json.load(f)["settings"]), "profiles/autotune_current.json"
        except Exception:
            pass
    return copy.deepcopy(at.DEFAULT_BASE), "Auto-Tune base profile"


def _actual_for(p, by_id, by_name, opt):
    v = by_id.get(str(p.player_id)) if getattr(p, "player_id", None) else None
    if v is None:
        v = by_name.get(opt.name_key(p.name))
    return v


def player_pit(pool, sims, by_id, by_name, opt):
    """DataFrame of active players: salary, pit, z, actual, sim mean."""
    rows = []
    for i, p in enumerate(pool.all_players()):
        a = _actual_for(p, by_id, by_name, opt)
        if a is None or not np.isfinite(a) or a <= 0:
            continue
        s = sims[:, i]
        pit = float((s < a).mean() + 0.5 * (s == a).mean())
        rows.append((p.name, p.team, float(p.salary), float(a), float(s.mean()), pit))
    df = pd.DataFrame(rows, columns=["name", "team", "salary", "actual", "sim_mean", "pit"])
    df["z"] = _ndtri(df["pit"].values) if len(df) else []
    return df


def team_cluster(df, sims, pool, rng, n_draw=400):
    """Realised vs simulated mean of (team average z)^2 over team groups with >=4 players."""
    players = pool.all_players()
    idx_by_team = {}
    for i, p in enumerate(players):
        idx_by_team.setdefault(p.team, []).append(i)
    name_to_i = {p.name: i for i, p in enumerate(players)}
    z_real = {name_to_i[n]: z for n, z in zip(df["name"], df["z"]) if n in name_to_i}

    S = sims.shape[0]
    draw = rng.choice(S, size=min(n_draw, S), replace=False)
    ranks = sims.argsort(axis=0).argsort(axis=0)           # (S, N) rank of each draw
    z_sim_all = _ndtri((ranks + 0.5) / S)
    real, simv, ns = [], [], []
    for t, idx in idx_by_team.items():
        act = [i for i in idx if i in z_real]
        if len(act) < MIN_PLAYERS_FOR_TEAM:
            continue
        zr = np.mean([z_real[i] for i in act])
        real.append(zr * zr)
        zs = z_sim_all[np.ix_(draw, act)].mean(axis=1)
        simv.append(float((zs * zs).mean()))
        ns.append(len(act))
    return real, simv, ns


def cutoff_stats(psim, field_pts_desc, n_field):
    """PIT of the real top-q cutoff inside the simulated distribution of cutoffs."""
    fs = psim.field_sorted                       # (S, F) ascending per simulated slate
    S, F = fs.shape
    out = {}
    for q, name in ((0.01, "top1"), (0.001, "top01")):
        k = max(1, int(math.ceil(q * F)))
        sim_cut = fs[:, F - k].astype(np.float64)
        real = float(field_pts_desc[max(0, min(n_field - 1, int(n_field * q)))])
        pit = float((sim_cut < real).mean() + 0.5 * (sim_cut == real).mean())
        out[name] = dict(real=real, sim_med=float(np.median(sim_cut)),
                         sim_lo=float(np.percentile(sim_cut, 10)),
                         sim_hi=float(np.percentile(sim_cut, 90)), pit=pit,
                         logratio=float(np.log(max(real, 1.0) / max(np.median(sim_cut), 1.0))))
    return out


def real_lineup_cutoffs(pool, sims, real_lineups, field_pts_desc, n_field, opt, rng, by_name=None, s_use=600, tail=(0.01, 0.001)):
    """Score the contest's REAL lineups under the simulated players.

    The normal cutoff test compares the real cutoff with a MODELLED field, so a gap could come
    from the field model or from the player-score tails.  Here the field is the real one, so
    whatever gap remains is the player side.  Returns None when too few lineups map to the pool."""
    if not real_lineups:
        return None
    players = pool.all_players()
    by_pid = {str(p.player_id): i for i, p in enumerate(players) if getattr(p, "player_id", None)}
    by_nk = {}
    for i, p in enumerate(players):
        by_nk.setdefault(opt.name_key(p.name), i)
    N = len(players)
    const_col, const_val = {}, []          # players outside the sim pool -> fixed column at their real score
    idx, const_slots, slots = [], 0, 0
    for lu in real_lineups:
        row = []
        for pid, nk in lu:
            i = by_pid.get(pid, by_nk.get(nk))
            slots += 1
            if i is None:
                # not in the sim pool (low projection, or out): use what he really scored (0 if he did not play)
                if by_name is None or nk not in by_name:
                    row = None
                    break
                if nk not in const_col:
                    const_col[nk] = N + 1 + len(const_val)     # N is the zero column
                    const_val.append(float(by_name.get(nk, 0.0) or 0.0))
                i = const_col[nk]
                const_slots += 1
            row.append(i)
        if row is not None and len(row) == len(lu):
            idx.append(row)
    kept = len(idx) / max(len(real_lineups), 1)
    if len(idx) < 2000 or kept < 0.8:
        return dict(ok=False, kept=kept)
    width = min(len(r) for r in idx)
    idx = np.array([r[:width] for r in idx], dtype=np.int64)
    S = sims.shape[0]
    pick = rng.choice(S, size=min(s_use, S), replace=False)
    extra = np.tile(np.array([0.0] + const_val, dtype=sims.dtype), (len(pick), 1))
    sub = np.concatenate([sims[pick], extra], axis=1)
    tot = np.zeros((len(pick), len(idx)), dtype=np.float32)
    for k in range(idx.shape[1]):
        tot += sub[:, idx[:, k]]
    L = tot.shape[1]
    out = dict(ok=True, kept=kept, n=L, const_share=const_slots / max(slots, 1))
    for q, name in zip(tail, ("top1", "top01")):
        k = max(1, int(math.ceil(q * L)))
        cut = np.partition(tot, L - k, axis=1)[:, L - k].astype(np.float64)
        real = float(field_pts_desc[max(0, min(n_field - 1, int(n_field * q)))])
        pit = float((cut < real).mean() + 0.5 * (cut == real).mean())
        out[name] = dict(real=real, sim_med=float(np.median(cut)), pit=pit,
                         logratio=float(np.log(max(real, 1.0) / max(np.median(cut), 1.0))))
    return out


def run_slate(opt, at, runner, data, cfg, sims_n, fast, scale, seed=7, timeout=600):
    cfg = copy.deepcopy(cfg)
    cfg.update(dict(sims=sims_n, use_full_contest_field=False, field_size=6000,
                    lineups=10, sigma_e_scale=scale))
    if fast:
        cfg["optimal_sims"] = min(int(cfg.get("optimal_sims", 100)), 100)
    s = runner._settings(cfg, data, seed)
    s.sigma_e_scale = scale
    ui = _UI()
    stop = threading.Event()
    done = threading.Event()

    def _watch():                       # a stuck slate can no longer eat the whole night
        if not done.wait(timeout):
            print(f"  !! {data['sid']}: no result after {timeout}s - asking it to stop", flush=True)
            stop.set()

    threading.Thread(target=_watch, daemon=True).start()
    # if the parent process is truly stuck, print exactly where (all threads) to the console
    faulthandler.dump_traceback_later(timeout + 60, repeat=False)
    try:
        pl = opt.Pipeline(s, ui, stop)
        pl.stop_after_field = True
        pl.run()
    finally:
        done.set()
        faulthandler.cancel_dump_traceback_later()
    if stop.is_set():
        return None
    ctx = getattr(pl, "context", None)
    if not ctx:
        return None
    ctx["shape_lines"] = ui.lines
    return ctx


def summarise(frames):
    allp = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return allp


def fmt_pct(x):
    return f"{100 * x:5.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slates", nargs="*", default=None)
    ap.add_argument("--sims", type=int, default=3000)
    ap.add_argument("--scale", nargs="*", type=float, default=None,
                    help="sigma_e_scale values to compare (default: 1.0 only)")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--engine", default="new_1")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--timeout", type=int, default=600, help="seconds allowed per slate before it is skipped")
    a = ap.parse_args()

    opt = importlib.import_module(a.engine)
    import auto_tune as at
    if not hasattr(opt.Settings(), "sigma_e_scale"):
        sys.exit("This new_1.py has no sigma_e_scale setting: install the updated new_1.py first.")

    cfg, cfg_name = _base_config(a.profile)
    scales = a.scale or [1.0]
    app = _App()
    runner = at.Runner(opt, app)

    ids = a.slates or [s for s in at._list_slate_ids() if s not in at.EXCLUDED_SLATES]
    print(f"Calibration report | settings: {cfg_name} | sims {a.sims} | scales {scales}")
    slates = []
    for sid in ids:
        d = at.load_slate_data(sid, opt, lambda m: print(m))
        if d:
            slates.append(d)
    if not slates:
        sys.exit("No usable archived slates with results.")
    print(f"{len(slates)} slates: {[d['sid'] for d in slates]}\n")

    per_scale = {}
    rows_csv = []
    for sc in scales:
        frames, team_real, team_sim, team_n, cut_rows = [], [], [], [], []
        shape_seen = []
        for d in slates:
            t0 = time.time()
            print(f"  scale {sc:g} | {d['sid']}: starting...", flush=True)
            try:
                ctx = run_slate(opt, at, runner, d, cfg, a.sims, a.fast, sc, timeout=a.timeout)
            except Exception as e:
                print(f"  {d['sid']}: FAILED ({type(e).__name__}: {e})")
                continue
            if not ctx:
                print(f"  {d['sid']}: no simulation context")
                continue
            pool, sim, psim = ctx["pool"], ctx["sim"], ctx["psim"]
            shape_seen.extend(ctx.get("shape_lines", [])[-2:])
            df = player_pit(pool, sim.sims, d["by_id"], d["by_name"], opt)
            if len(df) < 15:
                print(f"  {d['sid']}: only {len(df)} matched active players, skipped")
                continue
            df["slate"] = d["sid"]
            frames.append(df)
            rng = np.random.default_rng(1)
            r, sm, n = team_cluster(df, sim.sims, pool, rng)
            team_real += r
            team_sim += sm
            team_n += n
            cs = cutoff_stats(psim, d["field_pts"][::-1], d["n_field"])
            try:
                cs["reallu"] = real_lineup_cutoffs(pool, sim.sims, d.get("real_lineups"), d["field_pts"][::-1],
                                                   d["n_field"], opt, np.random.default_rng(3),
                                                   by_name=d["by_name"])
            except Exception as e:
                cs["reallu"] = None
                print(f"  {d['sid']}: real-lineup test failed ({type(e).__name__}: {e})")
            cut_rows.append((d["sid"], cs))
            zsd = float(df["z"].std())
            print(f"  scale {sc:g} | {d['sid']}: {len(df)} players, z mean {df['z'].mean():+.2f} "
                  f"sd {zsd:.2f} | cutoff top1% real {cs['top1']['real']:.0f} vs sim "
                  f"{cs['top1']['sim_med']:.0f} | {time.time() - t0:.0f}s", flush=True)
            rows_csv.append(dict(scale=sc, slate=d["sid"], n=len(df), z_mean=df["z"].mean(), z_sd=zsd,
                                 top1_real=cs["top1"]["real"], top1_sim=cs["top1"]["sim_med"],
                                 top1_pit=cs["top1"]["pit"], top01_real=cs["top01"]["real"],
                                 top01_sim=cs["top01"]["sim_med"], top01_pit=cs["top01"]["pit"],
                                 top1_reallu=(cs["reallu"] or {}).get("top1", {}).get("sim_med", float("nan")),
                                 top01_reallu=(cs["reallu"] or {}).get("top01", {}).get("sim_med", float("nan"))))
        per_scale[sc] = dict(players=summarise(frames), team=(team_real, team_sim, team_n), cuts=cut_rows,
                             shape=shape_seen)

    lines = ["=" * 66, " SIMULATION CALIBRATION REPORT", "=" * 66,
             f"settings: {cfg_name} | {len(slates)} slates | {a.sims} sims per slate", ""]
    rec = None
    for sc, R in per_scale.items():
        P = R["players"]
        lines.append(f"--- sigma_e_scale = {sc:g} " + "-" * 40)
        sh = R.get("shape") or []
        if any("skipped" in x for x in sh):
            lines.append("   NOTE: shape calibration was SKIPPED in these runs (no boom/bust baselines), so hot_rate and"
                         " bust_rate sat at their defaults.")
        elif sh:
            lines.append("   shape calibration (last slate): " + sh[-1][:150])
        if P.empty:
            lines.append("  no data")
            continue
        n = len(P)
        zsd = float(P["z"].std())
        lines += [
            "1. PLAYER SPREAD (real score vs each player's own simulated distribution)",
            f"   {n} active player-games | mean percentile {P['pit'].mean():.3f} (0.500 ideal)"
            f" | z mean {P['z'].mean():+.3f} sd {zsd:.3f} (1.000 ideal)",
            f"   above p90: {fmt_pct((P['pit'] > .9).mean())} [10%]   above p95: {fmt_pct((P['pit'] > .95).mean())} [5%]"
            f"   below p10: {fmt_pct((P['pit'] < .1).mean())} [10%]   below p5: {fmt_pct((P['pit'] < .05).mean())} [5%]",
            "   by salary tier:       n    z mean   z sd   >p90   <p10   avg actual-sim",
        ]
        for name, lo, hi in TIERS:
            m = P[(P["salary"] >= lo) & (P["salary"] < hi)]
            if len(m) >= 15:
                lines.append(f"     {name:12s} {len(m):6d}   {m['z'].mean():+6.2f}  {m['z'].std():5.2f}  "
                             f"{fmt_pct((m['pit'] > .9).mean())} {fmt_pct((m['pit'] < .1).mean())}   "
                             f"{(m['actual'] - m['sim_mean']).mean():+6.2f}")
        per_slate = P.groupby("slate")["z"].agg(["mean", "std", "size"])
        lines.append("   by slate (z mean = how the whole night ran vs projections):")
        lines.append("     " + "  ".join(f"{i}:{r['mean']:+.2f}/{r['std']:.2f}" for i, r in per_slate.iterrows()))
        slate_sd = float(per_slate["mean"].std())
        exp_sd = float(np.sqrt(1.0 / per_slate["size"].mean()))
        lines.append(f"   night-to-night spread of z mean: {slate_sd:.2f} (independent players would give ~{exp_sd:.2f};"
                     f" larger = shared game-environment effects matter)")

        tr, ts, tn = R["team"]
        if tr:
            real_m, sim_m = float(np.mean(tr)), float(np.mean(ts))
            boot = np.random.default_rng(0)
            rr = np.array(tr)
            bs = [rr[boot.integers(0, len(rr), len(rr))].mean() / sim_m for _ in range(1000)]
            lo, hi = np.percentile(bs, [5, 95])
            lines += ["", "2. TEAM CLUSTERING (teammates moving together)",
                      f"   {len(tr)} team-nights | real {real_m:.2f} vs simulated {sim_m:.2f} "
                      f"(mean squared team-average z) | ratio {real_m / sim_m:.2f}  90% CI [{lo:.2f}, {hi:.2f}]",
                      "   ratio > 1: real teams cluster MORE than the sim (team/game effects too small);"
                      " < 1: the sim over-clusters." ]
        cuts = R["cuts"]
        if cuts:
            lines += ["", "3. CONTEST CUTOFFS (real score needed vs the sim's field)",
                      "   slate      top1% real  sim median [10-90%]  PIT   | top0.1% real  sim median  PIT"]
            for sid, cs in cuts:
                t1, t01 = cs["top1"], cs["top01"]
                lines.append(f"   {sid:9s} {t1['real']:9.1f}  {t1['sim_med']:9.1f} [{t1['sim_lo']:.0f}-{t1['sim_hi']:.0f}]"
                             f"  {t1['pit']:.2f}  | {t01['real']:9.1f}  {t01['sim_med']:9.1f}  {t01['pit']:.2f}")
            lr1 = np.array([c["top1"]["logratio"] for _, c in cuts])
            lr01 = np.array([c["top01"]["logratio"] for _, c in cuts])
            se = lambda x: x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float("nan")
            lines.append(f"   real / sim cutoff: top-1% {100 * (math.exp(lr1.mean()) - 1):+.1f}% (+/-{100 * se(lr1):.1f}), "
                         f"top-0.1% {100 * (math.exp(lr01.mean()) - 1):+.1f}% (+/-{100 * se(lr01):.1f})")
            lines.append("   positive = real contest needed MORE points than the sim's field implies (the believed"
                         " field is too weak or the sim's tails are too thin).")
            ru = [(sid, c) for sid, c in cuts if (c.get("reallu") or {}).get("ok")]
            if ru:
                lines += ["", "3b. WHERE DOES THE CUTOFF GAP COME FROM? (the contest's REAL lineups scored under the simulated players)",
                          "   slate      top1%: real | sim, real lineups | sim, modelled field   top0.1%: real | real lineups | modelled"]
                for sid, c in ru:
                    r = c["reallu"]
                    lines.append(f"   {sid:8s}      {c['top1']['real']:6.1f} | {r['top1']['sim_med']:6.1f} | {c['top1']['sim_med']:6.1f}"
                                 f"                    {c['top01']['real']:6.1f} | {r['top01']['sim_med']:6.1f} | {c['top01']['sim_med']:6.1f}")
                for q, nm in (("top1", "top-1%"), ("top01", "top-0.1%")):
                    tot = np.array([c[q]["logratio"] for _, c in ru])
                    ply = np.array([c["reallu"][q]["logratio"] for _, c in ru])
                    fld = tot - ply
                    lines.append(f"   {nm}: total gap {100 * (math.exp(tot.mean()) - 1):+.1f}% = player-score tails "
                                 f"{100 * (math.exp(ply.mean()) - 1):+.1f}% (+/-{100 * se(ply):.1f}) + field model "
                                 f"{100 * (math.exp(fld.mean()) - 1):+.1f}% (+/-{100 * se(fld):.1f})")
                cs_share = float(np.mean([c["reallu"].get("const_share", 0.0) for _, c in ru]))
                lines.append(f"   ({cs_share:.0%} of real-lineup slots were players outside the sim pool, scored at their actual points;"
                             " that removes a little variance, so treat the player-tail number as slightly optimistic.)")
                lines.append("   player-score tails: real cutoff vs the sim when the field is the REAL one (negative = the sim's"
                             " players produce too many huge scores).")
                lines.append("   field model: how much of the gap is the synthetic field (negative = the modelled field is too"
                             " strong at the top, so refit field_profile.json).")
            elif any((c.get("reallu") or {}).get("ok") is False for _, c in cuts):
                lines.append("   (real-lineup test skipped: too few real lineups matched the pool)")
        lines.append("")
        if sc == scales[0]:
            rec = dict(zsd=zsd, team_ratio=(float(np.mean(tr)) / float(np.mean(ts))) if tr else None,
                       cut1=float(np.mean([c["top1"]["logratio"] for _, c in cuts])) if cuts else None,
                       scale=sc)

    if len(per_scale) > 1:
        lines += ["COMPARISON ACROSS sigma_e_scale", "   scale   z sd   team ratio   cutoff top1% real/sim   cutoff top0.1% real/sim"]
        for sc, R in per_scale.items():
            P = R["players"]
            if P.empty:
                continue
            tr, ts, _ = R["team"]
            c1 = np.mean([c["top1"]["logratio"] for _, c in R["cuts"]]) if R["cuts"] else float("nan")
            c01 = np.mean([c["top01"]["logratio"] for _, c in R["cuts"]]) if R["cuts"] else float("nan")
            lines.append(f"   {sc:5g}  {P['z'].std():5.2f}   {np.mean(tr) / np.mean(ts) if tr else float('nan'):6.2f}"
                         f"        {100 * (math.exp(c1) - 1):+6.1f}%               {100 * (math.exp(c01) - 1):+6.1f}%")
        lines.append("")

    lines.append("WHAT TO DO WITH THIS")
    if rec:
        zsd = rec["zsd"]
        new_scale = float(np.clip(rec["scale"] * zsd, 0.6, 1.6))
        interp = None
        if len(per_scale) >= 2:
            pts_ = [(sc, float(R["players"]["z"].std())) for sc, R in per_scale.items() if not R["players"].empty]
            if len(pts_) >= 2:
                xs, ys = zip(*pts_)
                slope, icpt = np.polyfit(xs, ys, 1)
                if slope < -0.05:
                    interp = float((1.0 - icpt) / slope)
                    new_scale = float(np.clip(interp, 0.6, 1.6))
        if interp is not None:
            lines.append(f"  * Interpolating the scales you tested, player spread reaches sd 1.00 at sigma_e_scale ~ {new_scale:.2f}"
                         + ("" if 0.6 <= interp <= 1.6 else " (outside 0.6-1.6, capped)") + ".")
        elif abs(zsd - 1) < 0.05:
            lines.append(f"  * Player spread is within 5% of ideal (sd {zsd:.2f}); leave sigma_e_scale at {rec['scale']:g}.")
        else:
            lines.append(f"  * Player spread sd {zsd:.2f}: try sigma_e_scale ~ {new_scale:.2f}. The effect is damped (shape "
                         f"calibration pushes back), so rerun with --scale 1.0 {new_scale:.2f} 1.2 to interpolate.")
        zm = float(per_scale[rec['scale']]['players']['z'].mean())
        se_ = 1.0 / math.sqrt(max(len(per_scale[rec['scale']]['players']), 1))
        if abs(zm) > 3 * se_ and abs(zm) > 0.08:
            lines.append(f"  * Real scores run {'above' if zm > 0 else 'below'} the sim's middle (z mean {zm:+.2f}): projections look "
                         f"{'low' if zm > 0 else 'high'} overall; see Projection correction (use_proj_correction).")
        if rec["team_ratio"] is not None:
            tr_ = rec["team_ratio"]
            if tr_ > 1.25:
                lines.append(f"  * Teams cluster more than the sim says (ratio {tr_:.2f}): consider larger team/game"
                             " effects (SimParams team_sd / pace_sd) - this would favour stacks.")
            elif tr_ < 0.8:
                lines.append(f"  * The sim over-clusters teammates (ratio {tr_:.2f}): stacks are being over-rewarded.")
            else:
                lines.append(f"  * Team clustering is close to the sim (ratio {tr_:.2f}).")
        if rec["cut1"] is not None:
            c = 100 * (math.exp(rec["cut1"]) - 1)
            if abs(c) < 3:
                lines.append(f"  * Top-1% cutoff matches within {abs(c):.1f}%.")
            else:
                lines.append(f"  * Real top-1% cutoff is {c:+.1f}% vs the sim's field: "
                             + ("the believed field is weaker than the real one (try a higher field_sharp_share "
                                "or larger sigma)." if c > 0 else
                                "the believed field is stronger than the real one (try a lower field_sharp_share)."))
    lines.append(f"  * {len(slates)} slates is still small: treat a recommendation as 'worth testing in Auto-Tune stage 4',"
                 " not as truth.")

    text = "\n".join(lines)
    print("\n" + text)
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    with open(os.path.join(HERE, "logs", "calibration_report.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    if rows_csv:
        pd.DataFrame(rows_csv).to_csv(os.path.join(HERE, "logs", "calibration_by_slate.csv"), index=False)
    print("\nSaved logs/calibration_report.txt and logs/calibration_by_slate.csv")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
