"""test_sim_benchmark.py — Seeded multi-slate engine benchmark.

Compares Baseline (Gaussian Copula) vs VectorizedPBP across ALL archived
slates that have results.csv. Multiple random seeds, many lineups per slate.
Applies the PBP pass/fail rule and exports benchmark_results.csv.

Pass/fail rule (PBP becomes selectable, NOT default):
    P99_agg      >= Baseline P99_agg
    AND Top5Avg_agg >= Baseline Top5Avg_agg
    AND Hits360_agg > Baseline Hits360_agg

Resume:
    If benchmark_results.csv exists, (slate, seed, engine) triples already
    present are skipped. Delete the CSV for a clean run.

Runtime warning:
    Estimated time = n_slates * len(SEEDS) * 2 * LINEUPS_PER_SEED * TIME_LIMIT.
    Defaults (500 lineups, 3 seeds, 0.5s/solve) give ~10 hours on 25 slates.
    For a first pass, set LINEUPS_PER_SEED = 100 (~2 hrs) or SEEDS = [42, 1337].

Usage:
    (.venv-gpu) python test_sim_benchmark.py

EXPECTED TERMINAL OUTPUT (abridged):
    Benchmarking 6 slates: ['136036', '136166', '136227', '136288', '136333', '136401']
    Seeds: [42, 1337, 2027]
    Sims per engine per seed: 500
    Lineups per engine per seed: 500
    Estimated runtime: ~150.0 min at 0.5 s/solve (25 slates, ~10.4 h)
    Device: DirectML
    Resume: 0 rows found in benchmark_results.csv
    [SLATE 136036] entries=95,211  top0.05%=369.6  (12.3s prep)
      seed=42    base[mean=249.1 top5=331.2 p99=345.8 max=351.0 h360=0 h005=0]  pbp[mean=252.6 top5=338.7 p99=353.1 max=372.4 h360=2 h005=0]  (198.4s)
      seed=1337  ...
    [SLATE 136036] DONE in 10.42 min
    ...
    AGGREGATE SUMMARY ...
                  mean  median    p90     p95     p99  top5_avg    max  hits360  hits005  n_lineups
    engine
    baseline    248.71  255.30  311.20  328.90  345.10    331.90  365.20       12        1      25000
    pbp         251.94  258.10  313.05  331.10  351.85    337.40  381.70       27        3      25000

    INTEGRATION PASS/FAIL (PBP becomes selectable, NOT default)
      P99    >= Baseline P99     : True  (351.85 vs 345.10)
      Top5Avg >= Baseline Top5Avg: True  (337.40 vs 331.90)
      Hits360 > Baseline Hits360 : True  (27 vs 12)
      VERDICT: PASS — PBP eligible for sim_engine option
"""

import os
import time
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

import new_1 as opt
from nba_news import name_key  # noqa: F401  (also exposed via opt.name_key)
from vectorized_pbp_engine import VectorizedPBPEngine

# ---------------- CONFIG ----------------
SEEDS = [42, 1337, 2027]
SIMS = 1000
LINEUPS_PER_SEED = 500
TIME_LIMIT_SEC = 1.5
MIP_REL_GAP = 0.05
ARCHIVE_ROOT = "slate_archive"
CSV_PATH = "benchmark_results.csv"
# ----------------------------------------


@dataclass
class EngineMetrics:
    n_lineups: int
    mean_score: float
    median_score: float
    p90: float
    p95: float
    p99: float
    top5_avg: float
    max_score: float
    hits_360: int
    hits_top005: int


def summarize_scores(scores, top_threshold):
    """Compute metrics from raw scores. Drops NaN/inf. Returns zeroed metrics on empty."""
    arr = np.asarray(scores, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return EngineMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0)
    arr.sort()
    top5 = arr[-5:]
    return EngineMetrics(
        n_lineups=int(arr.size),
        mean_score=float(np.mean(arr)),
        median_score=float(np.median(arr)),
        p90=float(np.percentile(arr, 90)),
        p95=float(np.percentile(arr, 95)),
        p99=float(np.percentile(arr, 99)),
        top5_avg=float(np.mean(top5)),
        max_score=float(arr[-1]),
        hits_360=int(np.sum(arr >= 360.0)),
        hits_top005=int(np.sum(arr >= top_threshold)),
    )


def to_numpy_sims(sims):
    """Best-effort conversion of torch tensor (any device) to a plain numpy array."""
    if hasattr(sims, "detach"):
        sims = sims.detach()
    if hasattr(sims, "cpu"):
        sims = sims.cpu()
    if hasattr(sims, "numpy"):
        sims = sims.numpy()
    return sims


def list_slates(root):
    if not os.path.exists(root):
        return []
    out = []
    for d in sorted(os.listdir(root)):
        if not d.isdigit():
            continue
        results = os.path.join(root, d, "results.csv")
        if os.path.exists(results):
            out.append(d)
    return out


def pick_latest_run(slate_dir):
    runs = sorted(d for d in os.listdir(slate_dir)
                  if os.path.isdir(os.path.join(slate_dir, d)))
    return os.path.join(slate_dir, runs[-1]) if runs else None


def load_existing_keys(path):
    """Read CSV and return (set_of_keys, n_rows, list_of_config_rows)."""
    if not os.path.exists(path):
        return set(), 0, []
    try:
        df = pd.read_csv(path)
    except Exception as e:
        print(f"WARN: could not read existing {path} ({e}); starting fresh.")
        return set(), 0, []
    required = {"slate", "seed", "engine"}
    if not required.issubset(df.columns):
        return set(), 0, []
    keys = set()
    for _, r in df.iterrows():
        keys.add((str(r["slate"]), int(r["seed"]), str(r["engine"])))
    return keys, len(df), df.to_dict("records")


def append_rows(path, rows, write_header):
    if not rows:
        return False
    pd.DataFrame(rows).to_csv(
        path, mode="a", header=write_header, index=False
    )
    return True


def setup_device():
    try:
        import torch
        import torch_directml
        device = torch_directml.device()
        _ = torch.zeros(1, device=device)  # sanity probe
        del _
        print(f"Device: DirectML ({device})")
        return device
    except Exception as e:
        print(f"Device: CPU (DirectML unavailable: {e})")
        return "cpu"


def run_benchmark():
    slates = list_slates(ARCHIVE_ROOT)
    if not slates:
        print(f"ERROR: no slates with results.csv found under {ARCHIVE_ROOT}/")
        return

    print(f"Benchmarking {len(slates)} slates: {slates}")
    print(f"Seeds: {SEEDS}")
    print(f"Sims per engine per seed: {SIMS}")
    print(f"Lineups per engine per seed: {LINEUPS_PER_SEED}")

    total_solves = len(slates) * len(SEEDS) * 2 * LINEUPS_PER_SEED
    est_sec = total_solves * TIME_LIMIT_SEC
    print(f"Total lineup solves: {total_solves:,}")
    print(f"Estimated runtime: ~{est_sec/60:.1f} min "
          f"({est_sec/3600:.2f} h) at {TIME_LIMIT_SEC}s/solve")
    print()

    device = setup_device()

    # Base settings once (no learning, no proj correction, no full field).
    s_base = opt.Settings()
    s_base.sims = SIMS
    s_base.use_gb_ownership = False
    s_base.use_proj_correction = False
    s_base.optimal_sims = 0
    s_base.use_full_contest_field = False

    # PBP profiles once.
    try:
        logs = opt.load_cached_logs(s_base.nba_cache_dir)
        from pbp_engine import compute_pbp_profiles
        profiles = compute_pbp_profiles(logs) if logs is not None else {}
    except Exception as e:
        print(f"WARN: could not load PBP profiles ({e}); continuing with empty profiles.")
        profiles = {}

    existing_keys, n_existing, existing_configs = load_existing_keys(CSV_PATH)
    print(f"Resume: {n_existing} rows found in {CSV_PATH}")
    # Warn if existing rows used a different config.
    if existing_configs:
        try:
            sims_seen = {int(r["sims"]) for r in existing_configs if "sims" in r and pd.notna(r["sims"])}
            lup_seen = {int(r["lineups_per_seed"]) for r in existing_configs
                        if "lineups_per_seed" in r and pd.notna(r["lineups_per_seed"])}
            if sims_seen and SIMS not in sims_seen:
                print(f"WARN: existing rows used sims={sorted(sims_seen)}, current SIMS={SIMS}")
            if lup_seen and LINEUPS_PER_SEED not in lup_seen:
                print(f"WARN: existing rows used lineups_per_seed={sorted(lup_seen)}, "
                      f"current LINEUPS_PER_SEED={LINEUPS_PER_SEED}")
        except Exception:
            pass
    print()

    header_written = n_existing > 0
    timing = []
    any_rows = n_existing > 0

    for slate_id in slates:
        slate_t0 = time.time()
        slate_dir = os.path.join(ARCHIVE_ROOT, slate_id)
        latest_run = pick_latest_run(slate_dir)
        if latest_run is None:
            print(f"[SKIP] {slate_id}: no run folders")
            continue
        slate_file = os.path.join(latest_run, "slate.csv")
        if not os.path.exists(slate_file):
            print(f"[SKIP] {slate_id}: slate.csv missing in {latest_run}")
            continue
        results_file = os.path.join(slate_dir, "results.csv")

        # Threshold from true results.
        try:
            results_df = opt.read_results_csv(results_file)
            if "Points" not in results_df.columns:
                print(f"[SKIP] {slate_id}: results.csv missing 'Points'")
                continue
            pts = pd.to_numeric(results_df["Points"], errors="coerce").dropna().values
            pts = np.sort(pts)[::-1]
            n_entries = int(pts.size)
            if n_entries == 0:
                print(f"[SKIP] {slate_id}: no valid points")
                continue
            idx_005 = max(1, int(n_entries * 0.0005))
            thresh_005 = float(pts[min(idx_005, n_entries - 1)])
        except Exception as e:
            print(f"[SKIP] {slate_id}: results parse failed ({e})")
            continue

        # Pool + scorer.
        try:
            s_base.slate_path = slate_file
            pool = opt.DataLoader().load_slate(slate_file, s_base, lambda *a: None)
            opt.OwnershipEngine().apply(pool, len(s_base.slots()), log=lambda *a: None)
            by_id, by_name = opt.results_player_scores(results_df)
        except Exception as e:
            print(f"[SKIP] {slate_id}: slate load failed ({e})")
            continue

        all_players = pool.all_players()

        def score_lineup(lineup):
            total = 0.0
            for i in lineup:
                p = all_players[i]
                v = by_id.get(str(p.player_id)) if p.player_id else None
                if v is None:
                    v = by_name.get(opt.name_key(p.name), 0.0)
                if v is None or not np.isfinite(v):
                    v = 0.0
                total += float(v)
            return total

        s_low = replace(s_base, lineups=LINEUPS_PER_SEED, max_overlap=9, max_exposure=1.0)
        model = opt.LineupModel(pool, s_low)

        print(f"\n[SLATE {slate_id}] entries={n_entries:,}  "
              f"top0.05%={thresh_005:.1f}  ({time.time()-slate_t0:.1f}s prep)")

        slate_rows = []

        for seed in SEEDS:
            seed_t0 = time.time()

            # Baseline sim.
            try:
                base_engine = opt.SimulationEngine(pool, np.random.default_rng(seed))
                base_sim = base_engine.run(SIMS, log=lambda *a: None)
                base_sims_np = to_numpy_sims(base_sim.sims)
            except Exception as e:
                print(f"  seed={seed} BASE SIM FAILED: {e}")
                continue

            # PBP sim.
            try:
                pbp_engine = VectorizedPBPEngine(
                    pool, np.random.default_rng(seed),
                    profiles=profiles, device=device,
                )
                pbp_sim = pbp_engine.run(SIMS, log=lambda *a: None)
                pbp_sims_np = to_numpy_sims(pbp_sim.sims)
            except Exception as e:
                print(f"  seed={seed} PBP SIM FAILED: {e}")
                continue

            if len(base_sims_np) == 0 or len(pbp_sims_np) == 0:
                print(f"  seed={seed} SKIP: empty sims "
                      f"(base={len(base_sims_np)}, pbp={len(pbp_sims_np)})")
                continue

            # Same lineup-sampling seed across engines controls selection randomness.
            base_rng_lu = np.random.default_rng(seed + 1_000_000)
            pbp_rng_lu = np.random.default_rng(seed + 1_000_000)

            def solve_n(sims, rng, n):
                out = []
                for k in range(n):
                    idx = int(rng.integers(0, len(sims)))
                    try:
                        lu = model.solve(sims[idx],
                                         time_limit=TIME_LIMIT_SEC,
                                         mip_rel_gap=MIP_REL_GAP)
                    except Exception as e:
                        print(f"    solve {k} failed: {e}")
                        continue
                    if lu is not None:
                        out.append(score_lineup(lu))
                return out

            base_scores = solve_n(base_sims_np, base_rng_lu, LINEUPS_PER_SEED)
            pbp_scores = solve_n(pbp_sims_np, pbp_rng_lu, LINEUPS_PER_SEED)

            base_m = summarize_scores(base_scores, thresh_005)
            pbp_m = summarize_scores(pbp_scores, thresh_005)

            for engine_name, m in (("baseline", base_m), ("pbp", pbp_m)):
                key = (str(slate_id), int(seed), engine_name)
                if key in existing_keys:
                    continue
                slate_rows.append({
                    "slate": slate_id,
                    "seed": seed,
                    "engine": engine_name,
                    "sims": SIMS,
                    "lineups_per_seed": LINEUPS_PER_SEED,
                    "n_lineups": m.n_lineups,
                    "threshold_005": thresh_005,
                    "mean": m.mean_score,
                    "median": m.median_score,
                    "p90": m.p90,
                    "p95": m.p95,
                    "p99": m.p99,
                    "top5_avg": m.top5_avg,
                    "max": m.max_score,
                    "hits360": m.hits_360,
                    "hits005": m.hits_top005,
                })

            print(
                f"  seed={seed}  "
                f"base[mean={base_m.mean_score:.1f} top5={base_m.top5_avg:.1f} "
                f"p99={base_m.p99:.1f} max={base_m.max_score:.1f} "
                f"h360={base_m.hits_360} h005={base_m.hits_top005} "
                f"n={base_m.n_lineups}]  "
                f"pbp[mean={pbp_m.mean_score:.1f} top5={pbp_m.top5_avg:.1f} "
                f"p99={pbp_m.p99:.1f} max={pbp_m.max_score:.1f} "
                f"h360={pbp_m.hits_360} h005={pbp_m.hits_top005} "
                f"n={pbp_m.n_lineups}]  "
                f"({time.time()-seed_t0:.1f}s)"
            )

        if slate_rows:
            wrote = append_rows(CSV_PATH, slate_rows, write_header=not header_written)
            if wrote:
                header_written = True
                any_rows = True
                print(f"  appended {len(slate_rows)} rows to {CSV_PATH}")

        elapsed = time.time() - slate_t0
        timing.append((slate_id, elapsed))
        print(f"[SLATE {slate_id}] DONE in {elapsed/60:.2f} min")

    if not any_rows:
        print("\nNo results to aggregate.")
        return

    # Aggregate.
    df = pd.read_csv(CSV_PATH)
    print("\n" + "=" * 70)
    print("AGGREGATE SUMMARY (mean across slates and seeds)")
    print("=" * 70)
    agg = df.groupby("engine").agg({
        "mean": "mean",
        "median": "mean",
        "p90": "mean",
        "p95": "mean",
        "p99": "mean",
        "top5_avg": "mean",
        "max": "mean",
        "hits360": "sum",
        "hits005": "sum",
        "n_lineups": "sum",
    }).round(2)
    print(agg.to_string())

    if {"baseline", "pbp"}.issubset(set(agg.index)):
        b = agg.loc["baseline"]
        p = agg.loc["pbp"]
        cond_p99 = bool(p["p99"] >= b["p99"])
        cond_top5 = bool(p["top5_avg"] >= b["top5_avg"])
        cond_h360 = bool(p["hits360"] > b["hits360"])
        print("\n" + "-" * 70)
        print("INTEGRATION PASS/FAIL (PBP becomes selectable, NOT default)")
        print("-" * 70)
        print(f"  P99    >= Baseline P99     : {cond_p99}  "
              f"({p['p99']:.2f} vs {b['p99']:.2f})")
        print(f"  Top5Avg >= Baseline Top5Avg: {cond_top5}  "
              f"({p['top5_avg']:.2f} vs {b['top5_avg']:.2f})")
        print(f"  Hits360 > Baseline Hits360 : {cond_h360}  "
              f"({int(p['hits360'])} vs {int(b['hits360'])})")
        passed = cond_p99 and cond_top5 and cond_h360
        verdict = ("PASS — PBP eligible for sim_engine option"
                   if passed else "FAIL — keep PBP out of production")
        print(f"\n  VERDICT: {verdict}")

    if timing:
        print("\n" + "=" * 70)
        print("PER-SLATE TIMING")
        print("=" * 70)
        for sid, t in timing:
            print(f"  {sid}: {t/60:.2f} min")
        total = sum(t for _, t in timing)
        print(f"  TOTAL: {total/60:.2f} min ({total/3600:.2f} h)")


if __name__ == "__main__":
    run_benchmark()