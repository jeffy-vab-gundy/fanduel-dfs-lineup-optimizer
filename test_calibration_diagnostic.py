"""test_calibration_diagnostic.py — Calibration diagnosis, not score ranking.

Compares Baseline vs PBP against REALITY, not against each other:

  Metric 1: per-player simulated SD vs historical game-to-game SD
            ratio = sim_SD / hist_SD.  1.0 = calibrated.
            >1.15 = overdispersed.  <0.85 = underdispersed.

  Metric 2: team-total simulated SD vs Vegas-implied SD
            implied_SD = TEAM_TOTAL_SD_RATIO * team_total
            Requires Vegas total column in slate.csv.

  Metric 3: engine p99 vs actual top-0.05% threshold
            Pulled from benchmark_results.csv if present.  Reports
            |p99 - threshold| per engine per slate.

Run:
    (.venv-gpu) python test_calibration_diagnostic.py
    (.venv-gpu) python test_calibration_diagnostic.py --slates 136036 136166 136333

Interpretation guide is at the bottom of the VERDICT block.
"""

import os
import sys
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd

import new_1 as opt
from vectorized_pbp_engine import VectorizedPBPEngine


# ============================================================
# CONFIG
# ============================================================
SIMS_PER_ENGINE           = 2000
DEFAULT_N_SLATES          = 3
CALIBRATION_LOW           = 0.85
CALIBRATION_HIGH          = 1.15
MIN_GAMES_FOR_HIST_SD     = 10
HIST_GAMES_WINDOW         = 40
TEAM_TOTAL_SD_RATIO       = 0.13
MIN_PLAYERS_PER_SLATE     = 5
CSV_OUT                   = "calibration_diagnostic_results.csv"

PLAYER_TEAM_ATTRS = (
    "team", "Team", "team_abbr", "TEAM_ABBREVIATION",
    "player_team", "PLAYER_TEAM", "team_abbrev", "TeamAbbrev",
)
VEGAS_TOTAL_ATTRS = (
    "vegas_total", "Vegas_Total", "game_total", "GameTotal",
    "Total", "TeamTotal", "team_total", "total",
)


# ============================================================
# ID NORMALIZATION  (fixes int / float / str player & slate IDs)
# ============================================================
def normalize_id(x):
    """Map int(2544), float(2544.0), '2544', '2544.0' -> '2544'."""
    if x is None or x == "":
        return None
    s = str(x).strip()
    if s.endswith(".0") and s[:-2].lstrip("-").isdigit():
        s = s[:-2]
    return s


# ============================================================
# DEVICE / TENSOR HELPERS
# ============================================================
def setup_device():
    try:
        import torch
        import torch_directml
        device = torch_directml.device()
        probe = torch.zeros(1, dtype=torch.float32, device=device)
        _ = (probe + 1.0).cpu().item()
        del probe, _
        print(f"Device: DirectML ({device})")
        return device
    except Exception as e:
        print(f"Device: CPU (DirectML unavailable: {type(e).__name__}: {e})")
        return "cpu"


def to_numpy_sims(sims):
    """CPU-detach torch tensor to numpy.  No-op for numpy."""
    if hasattr(sims, "detach"):
        sims = sims.detach()
    if hasattr(sims, "cpu"):
        sims = sims.cpu()
    if hasattr(sims, "numpy"):
        sims = sims.numpy()
    return np.asarray(sims)


# ============================================================
# HISTORICAL SD
# ============================================================
def find_fantasy_points(logs_df):
    """Return Series of fantasy points from logs, or None.

    Prefers a direct FP column.  Falls back to composing FANDUEL scoring:
        PTS=1.0, REB=1.2, AST=1.5, STL=3.0, BLK=3.0, TOV=-1.0, 3PM=0.5
    A warning is printed when the fallback fires so the user knows the
    historical SD is reconstructed, not read directly.
    """
    for col in ("FD_PTS", "FD_FPTS", "FANDUEL_PTS", "FantasyPoints", "FPTS", "FP"):
        if col in logs_df.columns:
            return pd.to_numeric(logs_df[col], errors="coerce")

    # FanDuel NBA scoring (NOT DraftKings)
    weights = {"PTS": 1.0, "REB": 1.2, "AST": 1.5,
               "STL": 3.0, "BLK": 3.0, "TOV": -1.0}
    missing = [c for c in weights if c not in logs_df.columns]
    if missing:
        print(f"    WARN: cannot reconstruct FP, missing stat columns: {missing}")
        return None
    fp = sum(w * pd.to_numeric(logs_df[c], errors="coerce").fillna(0)
             for c, w in weights.items())
    for three_col in ("FG3M", "3PM", "FG3MADE"):
        if three_col in logs_df.columns:
            fp = fp + 0.5 * pd.to_numeric(logs_df[three_col], errors="coerce").fillna(0)
            break
    print("    NOTE: no direct FP column found in logs; "
          "reconstructed FanDuel FP from PTS/REB/AST/STL/BLK/TOV/3PM.")
    return fp


def compute_historical_sd(logs, window=HIST_GAMES_WINDOW,
                          min_games=MIN_GAMES_FOR_HIST_SD):
    """player_id_str -> historical SD (ddof=1).  Empty on failure."""
    if logs is None:
        return {}
    if isinstance(logs, dict):
        frames = [df for df in logs.values() if isinstance(df, pd.DataFrame)]
        if not frames:
            return {}
        logs_df = pd.concat(frames, ignore_index=True)
    elif isinstance(logs, list):
        frames = [df for df in logs if isinstance(df, pd.DataFrame)]
        if not frames:
            return {}
        logs_df = pd.concat(frames, ignore_index=True)
    elif isinstance(logs, pd.DataFrame):
        logs_df = logs
    else:
        return {}

    if len(logs_df) == 0:
        return {}

    pid_col = next((c for c in ("PLAYER_ID", "Player_ID", "player_id", "PLAYERID")
                    if c in logs_df.columns), None)
    if pid_col is None:
        print("    WARN: no PLAYER_ID column in logs; per-player SD disabled.")
        return {}

    fp = find_fantasy_points(logs_df)
    if fp is None:
        return {}

    logs_df = logs_df.copy()
    logs_df["_fp"] = fp

    date_col = next((c for c in ("GAME_DATE", "Game_Date", "game_date", "GAME_DATE_EST")
                     if c in logs_df.columns), None)
    if date_col is not None:
        logs_df = logs_df.sort_values(date_col, ascending=False)

    sd = {}
    for pid, grp in logs_df.groupby(pid_col):
        vals = grp["_fp"].head(window).dropna().values
        if len(vals) >= min_games:
            s = float(np.std(vals, ddof=1))
            if np.isfinite(s) and s > 1e-6:
                key = normalize_id(pid)
                if key:
                    sd[key] = s
    return sd


# ============================================================
# TEAM HELPERS
# ============================================================
def get_team(player):
    for attr in PLAYER_TEAM_ATTRS:
        if hasattr(player, attr):
            t = getattr(player, attr)
            if t:
                return str(t).upper()
    return None


def get_vegas_total(player):
    for attr in VEGAS_TOTAL_ATTRS:
        if hasattr(player, attr):
            v = getattr(player, attr)
            try:
                f = float(v)
            except (TypeError, ValueError):
                continue
            if np.isfinite(f) and f > 0:
                return f
    return None


def team_index_map(pool):
    """team -> [player indices]."""
    m = defaultdict(list)
    for i, p in enumerate(pool.all_players()):
        t = get_team(p)
        if t:
            m[t].append(i)
    return m


def compute_team_sim_sd(sims, pool):
    team_idx = team_index_map(pool)
    out = {}
    for team, idxs in team_idx.items():
        if not idxs:
            continue
        totals = sims[:, idxs].sum(axis=1)
        s = float(np.std(totals, ddof=1))
        if np.isfinite(s) and s > 1e-6:
            out[team] = s
    return out


def compute_vegas_implied_team_sd(pool):
    """team -> implied SD from Vegas total.  Empty if no total column."""
    team_idx = team_index_map(pool)
    per_team_totals = defaultdict(list)
    players = pool.all_players()
    for team, idxs in team_idx.items():
        for i in idxs:
            v = get_vegas_total(players[i])
            if v is not None:
                per_team_totals[team].append(v / 2.0)
                break

    out = {}
    for team, totals in per_team_totals.items():
        mean_total = float(np.mean(totals))
        out[team] = TEAM_TOTAL_SD_RATIO * mean_total
    return out


# ============================================================
# RATIO SUMMARY
# ============================================================
def summarize_ratios(ratios, label,
                     low=CALIBRATION_LOW, high=CALIBRATION_HIGH):
    vals = np.asarray([r for r in ratios if np.isfinite(r)], dtype=np.float64)
    if len(vals) == 0:
        print(f"    {label}: NO VALID RATIOS (n=0)")
        return None
    median = float(np.median(vals))
    mean = float(np.mean(vals))
    in_band = int(np.sum((vals >= low) & (vals <= high)))
    pct = 100.0 * in_band / len(vals)
    print(f"    {label}: n={len(vals)} median={median:.3f} mean={mean:.3f} "
          f"in[{low:.2f},{high:.2f}]={pct:.1f}%")
    return {"n": int(len(vals)), "median": median,
            "mean": mean, "pct_in_band": pct}


# ============================================================
# SLATE LOADING
# ============================================================
def pick_latest_run(slate_dir):
    runs = sorted(d for d in os.listdir(slate_dir)
                  if os.path.isdir(os.path.join(slate_dir, d)))
    return os.path.join(slate_dir, runs[-1]) if runs else None


def list_slates_with_results(root="slate_archive"):
    if not os.path.exists(root):
        return []
    return sorted(d for d in os.listdir(root)
                  if d.isdigit() and os.path.exists(os.path.join(root, d, "results.csv")))


# ============================================================
# BENCHMARK P99 LOOKUP
# ============================================================
def load_benchmark_p99(path="benchmark_results.csv"):
    """(slate_str, engine) -> mean p99 across seeds.  None if file missing."""
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    if not {"slate", "engine", "p99"}.issubset(df.columns):
        return None
    # Defensive: CSV round-trips can turn int slate IDs into float. Normalize.
    df["slate"] = df["slate"].astype(str).str.replace(r"\.0$", "", regex=True)
    df["engine"] = df["engine"].astype(str)
    out = {}
    for (slate, engine), grp in df.groupby(["slate", "engine"]):
        out[(str(slate), str(engine))] = float(grp["p99"].mean())
    return out


def threshold_005(results_df):
    pts = pd.to_numeric(results_df["Points"], errors="coerce").dropna().values
    if len(pts) == 0:
        return None
    pts = np.sort(pts)[::-1]
    idx = max(1, int(len(pts) * 0.0005))
    return float(pts[min(idx, len(pts) - 1)])


# ============================================================
# MAIN
# ============================================================
def run_diagnostic(slates, sims_count):
    print("--- CALIBRATION DIAGNOSTIC ---")
    print(f"Slates: {slates}")
    print(f"Sims per engine: {sims_count}\n")

    device = setup_device()
    print()

    s_base = opt.Settings()
    try:
        logs = opt.load_cached_logs(s_base.nba_cache_dir)
    except Exception as e:
        print(f"WARN: could not load cached logs ({type(e).__name__}: {e}); "
              f"per-player historical SD disabled.")
        logs = None

    hist_sd = compute_historical_sd(logs)
    print(f"Historical SDs loaded: {len(hist_sd)} players")
    if not hist_sd:
        print("WARN: per-player calibration will be skipped.  Check that "
              "nba_cache/player_logs_*.csv exist and have PLAYER_ID + stat columns.")
    else:
        sample_ids = list(hist_sd.keys())[:3]
        print(f"  sample keys: {sample_ids}")
        print(f"  sample SDs : {[round(hist_sd[k], 2) for k in sample_ids]}")
    print()

    profiles = {}
    try:
        from pbp_engine import compute_pbp_profiles
        if logs is not None:
            profiles = compute_pbp_profiles(logs)
    except Exception as e:
        print(f"WARN: could not load PBP profiles ({type(e).__name__}: {e}); "
              f"PBP may still run with empty profiles.")

    bench_p99 = load_benchmark_p99()
    if bench_p99 is None:
        print("NOTE: benchmark_results.csv not found — p99 metric will be skipped. "
              "Run test_sim_benchmark.py first to enable it.")
    print()

    results_rows = []
    summary = {
        "player_sd": {"baseline": [], "pbp": []},
        "team_sd":   {"baseline": [], "pbp": []},
        "p99_err":   {"baseline": [], "pbp": []},
    }

    for slate_id in slates:
        slate_dir = os.path.join("slate_archive", str(slate_id))
        if not os.path.isdir(slate_dir):
            print(f"[SKIP] {slate_id}: folder missing")
            continue
        latest = pick_latest_run(slate_dir)
        if latest is None:
            print(f"[SKIP] {slate_id}: no run folder")
            continue
        slate_file = os.path.join(latest, "slate.csv")
        results_file = os.path.join(slate_dir, "results.csv")
        if not os.path.exists(slate_file):
            print(f"[SKIP] {slate_id}: slate.csv missing at {latest}")
            continue
        if not os.path.exists(results_file):
            print(f"[SKIP] {slate_id}: results.csv missing")
            continue

        print(f"=== Slate {slate_id} ===")

        s_base.slate_path = slate_file
        try:
            pool = opt.DataLoader().load_slate(slate_file, s_base, lambda *a: None)
            opt.OwnershipEngine().apply(pool, len(s_base.slots()), log=lambda *a: None)
        except Exception as e:
            print(f"  [SKIP] slate load failed: {type(e).__name__}: {e}")
            continue

        players = pool.all_players()
        print(f"  Players loaded: {len(players)}")

        # --- Baseline ---
        print("  Running baseline...")
        try:
            base_engine = opt.SimulationEngine(pool, np.random.default_rng(42))
            base_sim = base_engine.run(sims_count, log=lambda *a: None)
            base_sims = to_numpy_sims(base_sim.sims)
        except Exception as e:
            print(f"  [SKIP] baseline failed: {type(e).__name__}: {e}")
            continue
        finally:
            try:
                del base_sim
            except Exception:
                pass

        # --- PBP ---
        print("  Running pbp...")
        try:
            pbp_engine = VectorizedPBPEngine(
                pool, np.random.default_rng(42),
                profiles=profiles, device=device,
            )
            pbp_sim = pbp_engine.run(sims_count, log=lambda *a: None)
            pbp_sims = to_numpy_sims(pbp_sim.sims)
        except Exception as e:
            print(f"  [SKIP] PBP failed: {type(e).__name__}: {e}")
            continue
        finally:
            try:
                del pbp_sim
            except Exception:
                pass

        if base_sims.shape != pbp_sims.shape:
            print(f"  [SKIP] sim shape mismatch base={base_sims.shape} "
                  f"pbp={pbp_sims.shape}")
            continue
        if not np.all(np.isfinite(base_sims)):
            print("  WARN: baseline sims contain non-finite values")
        if not np.all(np.isfinite(pbp_sims)):
            print("  WARN: PBP sims contain non-finite values")

        # --- Metric 1: per-player SD ---
        print("  --- Per-player simulated SD / historical SD ---")
        if hist_sd:
            for engine_name, sims in (("baseline", base_sims), ("pbp", pbp_sims)):
                ratios = []
                for j, p in enumerate(players):
                    pid = getattr(p, "player_id", None)
                    key = normalize_id(pid)
                    if not key:
                        continue
                    hist = hist_sd.get(key)
                    if hist is None or hist < 1e-6:
                        continue
                    col = sims[:, j]
                    if not np.all(np.isfinite(col)):
                        continue
                    sim_sd = float(np.std(col, ddof=1))
                    if sim_sd < 1e-6:
                        continue
                    ratios.append(sim_sd / hist)
                summ = summarize_ratios(ratios, engine_name)
                if summ:
                    summary["player_sd"][engine_name].append(summ["median"])
                    results_rows.append({
                        "slate": slate_id, "metric": "player_sd",
                        "engine": engine_name, **summ,
                    })
        else:
            print("    skipped (no historical SD data)")

        # --- Metric 2: team-total SD ---
        print("  --- Team-total simulated SD / Vegas-implied SD ---")
        implied = compute_vegas_implied_team_sd(pool)
        if not implied:
            print("    Vegas-implied team SD unavailable "
                  "(no total column recognized on players).")
        else:
            base_team = compute_team_sim_sd(base_sims, pool)
            pbp_team = compute_team_sim_sd(pbp_sims, pool)
            for engine_name, team_sd in (("baseline", base_team), ("pbp", pbp_team)):
                ratios = []
                for team, sd in team_sd.items():
                    imp = implied.get(team)
                    if imp is None or imp < 1e-6:
                        continue
                    ratios.append(sd / imp)
                summ = summarize_ratios(ratios, engine_name)
                if summ:
                    summary["team_sd"][engine_name].append(summ["median"])
                    results_rows.append({
                        "slate": slate_id, "metric": "team_sd",
                        "engine": engine_name, **summ,
                    })

        # --- Metric 3: p99 vs actual threshold ---
        print("  --- Simulated lineup p99 vs actual top-0.05% ---")
        if bench_p99 is not None:
            try:
                results_df = opt.read_results_csv(results_file)
                thresh = threshold_005(results_df)
            except Exception as e:
                print(f"    results read failed: {e}")
                thresh = None
            if thresh is not None:
                for engine_name in ("baseline", "pbp"):
                    p99 = bench_p99.get((str(slate_id), engine_name))
                    if p99 is None:
                        print(f"    {engine_name}: no benchmark p99 for this slate")
                        continue
                    err = abs(p99 - thresh)
                    print(f"    {engine_name}: p99={p99:.1f} vs thresh={thresh:.1f} "
                          f"abs_err={err:.1f}")
                    summary["p99_err"][engine_name].append(err)
                    results_rows.append({
                        "slate": slate_id, "metric": "p99_err",
                        "engine": engine_name, "n": 1,
                        "median": err, "mean": err, "pct_in_band": np.nan,
                    })
        else:
            print("    skipped (no benchmark_results.csv)")

        print()

    # --- Aggregate ---
    print("=" * 70)
    print("CALIBRATION SUMMARY")
    print("=" * 70)

    for metric in ("player_sd", "team_sd"):
        print(f"\n[{metric}]")
        for engine in ("baseline", "pbp"):
            s = summary[metric][engine]
            if not s:
                print(f"  {engine}: no data")
                continue
            print(f"  {engine}: median_ratio={np.mean(s):.3f} "
                  f"(n_slates={len(s)})")

    print("\n[p99_abs_err]")
    for engine in ("baseline", "pbp"):
        s = summary["p99_err"][engine]
        if not s:
            print(f"  {engine}: no data")
            continue
        print(f"  {engine}: mean_abs_err={np.mean(s):.1f} "
              f"min={np.min(s):.1f} max={np.max(s):.1f}")

    # --- Verdict ---
    print("\n" + "=" * 70)
    print("VERDICT")
    print("=" * 70)

    def _mean(arr):
        return float(np.mean(arr)) if arr else None

    base_p = _mean(summary["player_sd"]["baseline"])
    pbp_p  = _mean(summary["player_sd"]["pbp"])
    base_t = _mean(summary["team_sd"]["baseline"])
    pbp_t  = _mean(summary["team_sd"]["pbp"])
    base_e = _mean(summary["p99_err"]["baseline"])
    pbp_e  = _mean(summary["p99_err"]["pbp"])

    if base_p is None and pbp_p is None:
        print("  Per-player calibration unavailable — cannot draw a conclusion.")
        print("  Check nba_cache/player_logs_*.csv.")
    else:
        for label, b, p in (("per-player SD", base_p, pbp_p),
                            ("team-total SD", base_t, pbp_t)):
            if b is None or p is None:
                print(f"  {label}: insufficient data")
                continue
            base_dist = abs(b - 1.0)
            pbp_dist  = abs(p - 1.0)
            if pbp_dist < base_dist * 0.8:
                print(f"  {label}:  PBP better calibrated "
                      f"(dist_from_1: pbp {pbp_dist:.3f} vs base {base_dist:.3f})")
            elif base_dist < pbp_dist * 0.8:
                print(f"  {label}:  BASELINE better calibrated "
                      f"(dist_from_1: base {base_dist:.3f} vs pbp {pbp_dist:.3f})")
            else:
                print(f"  {label}:  similar (base dist {base_dist:.3f}, "
                      f"pbp dist {pbp_dist:.3f})")

    if base_e is not None and pbp_e is not None:
        if pbp_e < base_e * 0.9:
            print(f"  p99 abs err: PBP better ({pbp_e:.1f} vs {base_e:.1f})")
        elif base_e < pbp_e * 0.9:
            print(f"  p99 abs err: BASELINE better ({base_e:.1f} vs {pbp_e:.1f})")
        else:
            print(f"  p99 abs err: similar ({base_e:.1f} vs {pbp_e:.1f})")

    print()
    print("  INTERPRETATION:")
    print("    If PBP player_sd is closer to 1.0 than baseline:")
    print("      -> Baseline is overdispersed. Its fatter tail is an artifact.")
    print("      -> Change the pass/fail rule to use calibration, ship PBP as selectable.")
    print("    If PBP player_sd << 0.85:")
    print("      -> PBP is underdispersed. Fix PBP's variance model before integration.")
    print("    If both ratios are 0.85-1.15:")
    print("      -> Both are calibrated; the benchmark difference is in portfolio/")
    print("         selection, not the sim. Investigate LineupModel.")

    # --- CSV  (pd is still the pandas module here; the verdict loop no longer shadows it) ---
    if results_rows:
        try:
            pd.DataFrame(results_rows).to_csv(CSV_OUT, index=False)
            print(f"\nWrote {len(results_rows)} rows to {CSV_OUT}")
        except Exception as e:
            print(f"WARN: could not write {CSV_OUT}: {e}")


# ============================================================
# ENTRY POINT
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--slates", nargs="+", default=None,
                        help="Slate IDs. Default: first 3 with results.csv.")
    parser.add_argument("--sims", type=int, default=SIMS_PER_ENGINE,
                        help=f"Sims per engine (default {SIMS_PER_ENGINE}).")
    args = parser.parse_args()

    if args.slates:
        slates = [str(s) for s in args.slates]
    else:
        slates = list_slates_with_results()[:DEFAULT_N_SLATES]

    if not slates:
        print("No slates with results.csv found in slate_archive/.")
        sys.exit(1)

    run_diagnostic(slates, args.sims)