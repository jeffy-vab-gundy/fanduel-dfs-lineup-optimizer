"""
replay_backtest.py - rebuild historical slates with the V2 engine and measure real ROI
"""
import os
import sys
import glob
import json
import importlib
import threading
from dataclasses import replace

import numpy as np
import pandas as pd

opt = importlib.import_module("new_1")
ARCHIVE = "slate_archive"


class QuietUI(opt.ConsoleUI):
    def log(self, msg): pass
    def set_status(self, s): pass


def find_replayable():
    """Return list of (slate_id, latest_run_dir, slate_csv, results_csv)."""
    out = []
    for slate_dir in sorted(glob.glob(os.path.join(ARCHIVE, "*"))):
        if not os.path.isdir(slate_dir):
            continue
        results = os.path.join(slate_dir, "results.csv")
        if not os.path.exists(results):
            continue
        runs = sorted(glob.glob(os.path.join(slate_dir, "*/slate.csv")))
        if not runs:
            continue
        slate_id = os.path.basename(slate_dir)
        out.append((slate_id, os.path.dirname(runs[-1]), runs[-1], results))
    return out


def load_old_results():
    path = os.path.join(ARCHIVE, "backtest_history.csv")
    if not os.path.exists(path):
        return {}
    h = pd.read_csv(path)
    return {str(r["fd_slate"]): r.to_dict() for _, r in h.iterrows()}


def score_portfolio(res, results_df, prize_table):
    by_id, by_name = opt.results_player_scores(results_df)
    players = res.pool.all_players()
    scores = []
    for lu in res.lineups:
        tot = 0.0
        for i in lu:
            p = players[i]
            v = by_id.get(str(p.player_id)) if p.player_id else None
            if v is None:
                v = by_name.get(opt.name_key(p.name), 0.0)
            tot += v
        scores.append(tot)
    st = opt.contest_rank_stats(results_df, scores) or {}
    out = {"best": max(scores), "avg": float(np.mean(scores)), "n": len(scores), **st}
    if prize_table is not None:
        sa = np.asarray(scores, dtype=float)
        field = np.sort(pd.to_numeric(results_df["Points"], errors="coerce").dropna().values)
        if len(field):
            ranks = 1 + len(field) - np.searchsorted(field, sa, side="right")
            pct = ranks / len(field)
            prizes = prize_table(pct).astype(float) * prize_table.fee
            out["won"] = float(prizes.sum())
            out["spent"] = float(prize_table.fee * len(scores))
            out["roi"] = (out["won"] - out["spent"]) / max(out["spent"], 1e-9)
    return out


ARCHIVE_COPY = [
    "roster_format", "salary_cap", "salary_floor", "max_per_team", "max_exposure",
    "min_stack", "max_overlap", "contest_type", "contest_entries", "entry_fee",
    "payout_tiers_text", "payout_file", "sims", "field_size", "candidate_mult",
    "leverage", "randomness", "min_projection", "ownership_groups",
]


def build_replay_settings(base, archived):
    s = replace(base)
    for k in ARCHIVE_COPY:
        if k in archived:
            setattr(s, k, archived[k])
    # NEW: If the archived settings don't have a prize table (built before
    # we added the Piggy presets), fall back to today's $4K Piggy so the
    # lottery_top05 objective can actually compute a threshold.
    if not getattr(s, "payout_tiers_text", "") and not getattr(s, "payout_file", ""):
        s.contest_entries = 95808
        s.entry_fee = 0.05
        s.payout_tiers_text = """1,1,200
2,2,100
3,3,50
4,4,30
5,5,25
6,6,20
7,7,15
8,8,12
9,10,10
11,12,8
13,15,6
16,20,4
21,25,3
26,30,2
31,40,1.5
41,50,1
51,75,0.75
76,100,0.5
101,150,0.4
151,250,0.35
251,500,0.3
501,1000,0.25
1001,2255,0.2
2256,5000,0.15
5001,10000,0.12
10001,28750,0.1"""
    return s


def replay_one(slate_id, run_dir, slate_csv, results_csv, base, log=print):
    arch = {}
    if os.path.exists(os.path.join(run_dir, "settings.json")):
        with open(os.path.join(run_dir, "settings.json")) as f:
            arch = json.load(f)

    prize_table = None
    if arch.get("payout_tiers_text") and arch.get("contest_entries") and arch.get("entry_fee"):
        try:
            prize_table = opt.PayoutTable(
                arch["payout_tiers_text"],
                int(arch["contest_entries"]),
                float(arch["entry_fee"]),
            )
        except Exception as e:
            log(f"  prize table failed: {e}")

    s = build_replay_settings(base, arch)
    s.slate_path = slate_csv

    log(f"\n[{slate_id}] Rebuilding with V2 engine: GB={s.use_gb_ownership} "
        f"(trust={s.gb_full_trust_slates}), objective={s.contest_objective}, "
        f"portfolio_mode={s.portfolio_mode}, sim_engine={s.sim_engine}")

    res = opt.Pipeline(s, QuietUI(), threading.Event()).run()
    if res is None:
        log(f"  Pipeline returned None")
        return None

    results_df = opt.read_results_csv(results_csv)
    return score_portfolio(res, results_df, prize_table)


def main():
    base = opt.Settings()
    
    # --- V2 SPECIFIC SETTINGS FOR THE REPLAY ---
    base.use_gb_ownership = True
    base.gb_full_trust_slates = 20
    base.use_proj_correction = True
    base.portfolio_mode = "hybrid"       # Enable the 90/60 cash/lottery split
    base.hybrid_cash_share = 0.60
    base.hybrid_lottery_pct = 0.05
    base.contest_objective = "ev"        # Cash half uses ev, lottery uses top05
    base.lineups = 150
    base.optimal_sims = 150              # Lowered to speed up replay
    base.seed = 0
    base.use_news = False                # Cannot replay historical news
    base.sim_engine = "game"             # Fastest for backtesting

    targets = sys.argv[1:]
    slates = find_replayable()
    if targets:
        slates = [s for s in slates if s[0] in targets]
    if not slates:
        sys.exit("No replayable slates found (need a run with slate.csv + results.csv)")

    old_by_slate = load_old_results()

    print(f"Replaying {len(slates)} slate(s) with V2 upgrades")
    print(f"  New config: Hybrid mode, GB ownership (trust=20), Proj correction, GARCH/Copula")
    print(f"  Old config: from archive settings.json + backtest_history.csv\n")

    summary = []
    for sid, run_dir, slate_csv, results_csv in slates:
        try:
            new = replay_one(sid, run_dir, slate_csv, results_csv, base)
            if not new:
                continue
            old = old_by_slate.get(sid)
            print(f"\n  === {sid} ===")
            print(f"  NEW: best={new['best']:.1f}  avg={new['avg']:.1f}  "
                  f"best_pct={new.get('best_pct', float('nan')):.2%}  "
                  f"top1/5/20={new.get('top1', '-')}/{new.get('top5', '-')}/{new.get('top20', '-')}")
            if new.get("roi") is not None:
                print(f"       ROI={new['roi']*100:+.1f}%  "
                      f"(won ${new['won']:.2f} on ${new['spent']:.2f})")
            if old:
                print(f"  OLD: best={old['best']:.1f}  avg={old['avg']:.1f}  "
                      f"best_pct={old['best_pct']:.2%}  "
                      f"top1/5/20={old['top1']}/{old['top5']}/{old['top20']}")
                dp = (new.get("best_pct", 0) - old["best_pct"]) * 100
                print(f"  \u0394 best_pct: {dp:+.2f} pts   "
                      f"\u0394 top1: {new.get('top1', 0) - old['top1']:+d}   "
                      f"\u0394 top20: {new.get('top20', 0) - old['top20']:+d}")
            summary.append((sid, new, old))
        except Exception as e:
            print(f"[{sid}] FAILED: {e}")
            import traceback; traceback.print_exc()

    if summary:
        print("\n=== SUMMARY ===")
        rois = [n["roi"] for _, n, _ in summary if n.get("roi") is not None]
        if rois:
            print(f"  Mean NEW ROI: {np.mean(rois)*100:+.1f}%  "
                  f"({sum(1 for r in rois if r > 0)}/{len(rois)} slates in the money)")
            print(f"  Worst slate: {min(rois)*100:+.1f}%   Best slate: {max(rois)*100:+.1f}%")
        pcts = [n["best_pct"] for _, n, _ in summary if n.get("best_pct") is not None]
        if pcts:
            print(f"  Mean best-lineup finish (NEW): top {np.mean(pcts):.2%}")
        old_pcts = [o["best_pct"] for _, _, o in summary if o]
        if old_pcts:
            print(f"  Mean best-lineup finish (OLD): top {np.mean(old_pcts):.2%}")


if __name__ == "__main__":
    main()