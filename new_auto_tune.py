"""
auto_tune.py - 20-Trial Sequential Experimental Design for DFS GPPs
=====================================================================
This script uses a 5-phase directed search to map the mathematical edges of 
the optimizer. It explicitly separates Jackpot (ceiling) from Grinder (floor) 
profiles and validates top candidates on holdout slates to prevent overfitting.
"""

import os
import sys
import time
import gc
import random
import threading
import datetime
import json

import numpy as np
import pandas as pd
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

# ============================================================
# CONFIGURATION
# ============================================================
TRIAL_COUNT        = 20
SLATES_PER_TRIAL   = 12
HOLDOUT_SLATES     = 4
MAX_TRIAL_SECONDS  = 900
FIXED_SEED         = 42
LINEUPS_PER_TRIAL  = 150
SIMS_PER_TRIAL     = 2000

FIXED_PARAMS = {
    "randomness": 0.10,
    "min_stack": 0,
    "portfolio_mode": "hybrid",
    "use_nba_feed": True,
    "use_pair_corr": True,
    "use_team_profiles": True,
    "use_gb_ownership": True,
    "gb_full_trust_slates": 20,
    "use_proj_correction": True,
    "use_gpu": True,
    "use_news": False,
    "news_reprice": 0.0,
    "news_own_boost": 0.0,
    "sims": SIMS_PER_TRIAL,
    "lineups": LINEUPS_PER_TRIAL,
    "optimal_time_limit": 2.0,
    "optimal_mip_gap": 0.02,
    "candidate_time_limit": 1.0,
    "candidate_mip_gap": 0.05,
}

class SilentUI:
    def log(self, msg): pass
    def update_progress(self, cur, total): pass
    def set_status(self, s): pass
    def post(self, kind, payload=None): pass
    def stats(self, **kw): pass

# ============================================================
# HELPERS
# ============================================================
def get_historical_results(slate_id, opt):
    archive_path = os.path.join("slate_archive", str(slate_id))
    if not os.path.exists(archive_path): return None
    runs = sorted(d for d in os.listdir(archive_path) if os.path.isdir(os.path.join(archive_path, d)))
    if not runs: return None
    latest_run = os.path.join(archive_path, runs[-1])
    results_file = os.path.join(archive_path, "results.csv")
    slate_file = os.path.join(latest_run, "slate.csv")
    template_file = os.path.join(latest_run, "template.csv")
    if not os.path.exists(results_file) or not os.path.exists(slate_file): return None
    
    results_df = opt.read_results_csv(results_file)
    return {
        "slate_path": slate_file,
        "template_path": template_file if os.path.exists(template_file) else "",
        "results_df": results_df,
        "slate_id": slate_id,
    }

def score_portfolio(res_lineups, res_pool, results_df, payout_table, fee, opt):
    """Return (top1_count, best_pct, jackpot_roi, grinder_roi)."""
    players = res_pool.all_players()
    by_id, by_name = opt.results_player_scores(results_df)
    scored = []
    for lu in res_lineups:
        total = 0.0
        for idx in lu:
            p = players[idx]
            v = by_id.get(str(p.player_id)) if p.player_id else None
            if v is None: v = by_name.get(opt.name_key(p.name), 0.0)
            total += v
        scored.append(total)
        
    st = opt.contest_rank_stats(results_df, scored)
    if not st: return 0, 0.0, -100.0, -100.0
        
    jp_won = 0.0
    gr_won = 0.0
    if payout_table and fee > 0:
        field_pts = np.sort(pd.to_numeric(results_df["Points"], errors="coerce").dropna().values)
        n_field = len(field_pts)
        
        for score in scored:
            rank = 1 + n_field - np.searchsorted(field_pts, score, side="right")
            pct = rank / n_field
            prize = float(payout_table(np.array([pct]))[0]) * fee
            
            # Grinder caps prizes at 20x entry fee (e.g., $1.00 max)
            gr_won += min(prize, fee * 20)
            # Jackpot only counts prizes >= 20x entry fee
            if prize >= (fee * 20):
                jp_won += prize
                
    actual_spent = len(scored) * fee
    jp_roi = (jp_won - actual_spent) / max(actual_spent, 1e-9) * 100
    gr_roi = (gr_won - actual_spent) / max(actual_spent, 1e-9) * 100
    
    return st["top1"], st["best_pct"] * 100, jp_roi, gr_roi

def _build_settings(opt, slate_data, trial_cfg):
    s = opt.Settings()
    s.seed = FIXED_SEED
    s.slate_path = slate_data["slate_path"]
    s.template_path = slate_data["template_path"]
    for k, v in FIXED_PARAMS.items():
        setattr(s, k, v)
    for k, v in trial_cfg.items():
        setattr(s, k, v)
    return s

def _run_one(opt, slate_data, trial_cfg, ui, app_instance, trial_stop):
    s = _build_settings(opt, slate_data, trial_cfg)
    try:
        pipe = opt.Pipeline(s, SilentUI(), trial_stop)
        res = pipe.run()
        return res
    finally:
        try: del s
        except: pass

def _start_timeout_thread(stop_event, ui, secs):
    def _waiter():
        try:
            time.sleep(secs)
            if not stop_event.is_set():
                ui.log(f"Trial exceeded {secs}s, requesting stop...")
                stop_event.set()
        except: pass
    t = threading.Thread(target=_waiter, daemon=True)
    t.start()
    return t

# ============================================================
# OBJECTIVE FUNCTION
# ============================================================
def _make_objective(opt, app_instance, training_slates, holdout_slates, payout_table, fee, iterations):
    def objective(trial):
        if not app_instance.tuning:
            raise optuna.TrialPruned()

        cfg = trial.params
        phase = "Training" if trial.number < 14 else "Holdout/Synthesis"
        app_instance.ui.log(f"Trial {trial.number + 1}/{iterations} [{phase}] | {cfg}")

        slate_jp_rois, slate_gr_rois, slate_top1s = [], [], []
        
        # Phase 4 & 5 use holdout slates to test robustness
        if trial.number >= 14:
            sampled = holdout_slates
        else:
            sampled = training_slates[:SLATES_PER_TRIAL]

        for slate_id, data in sampled:
            if not app_instance.tuning:
                raise optuna.TrialPruned()

            trial_stop = threading.Event()
            timer = _start_timeout_thread(trial_stop, app_instance.ui, MAX_TRIAL_SECONDS)

            try:
                res = _run_one(opt, data, cfg, app_instance.ui, app_instance, trial_stop)
                if res and res.lineups:
                    t1, b_pct, jp_roi, gr_roi = score_portfolio(
                        res.lineups, res.pool, data["results_df"], payout_table, fee, opt
                    )
                    slate_top1s.append(t1)
                    slate_jp_rois.append(jp_roi)
                    slate_gr_rois.append(gr_roi)
                else:
                    app_instance.ui.log(f"  {slate_id}: no lineups produced")
            except Exception as e:
                app_instance.ui.log(f"  {slate_id} FAILED: {type(e).__name__}: {e}")
            finally:
                trial_stop.set()
                try: del res
                except: pass
                gc.collect()

        if not slate_jp_rois:
            return -9999.0

        mean_jp = float(np.mean(slate_jp_rois))
        mean_gr = float(np.mean(slate_gr_rois))
        mean_top1 = float(np.mean(slate_top1s))

        trial.set_user_attr("jackpot_score", mean_jp)
        trial.set_user_attr("grinder_score", mean_gr)
        trial.set_user_attr("top1_score", mean_top1)

        app_instance.ui.log(
            f"  -> Jackpot ROI {mean_jp:+.1f}% | Grinder ROI {mean_gr:+.1f}% | Top1/slate {mean_top1:.2f}"
        )
        
        # Optuna maximizes this value. We optimize for Jackpot during Phase 3.
        return mean_jp

    return objective

# ============================================================
# PHASES & TRIAL GENERATION
# ============================================================
def build_trial_sequence():
    """Constructs the 20 trial dicts based on the exact experimental design."""
    base = {
        "hybrid_cash_share": 0.50, "hybrid_lottery_pct": 0.05, "max_exposure": 0.35,
        "max_overlap": 5, "max_per_team": 4, "min_projection": 9.0,
        "gpp_variance_weight": 0.15, "gpp_corr_weight": 0.10, "leverage": 0.10,
        "optimal_sims": 300, "candidate_mult": 8.0
    }
    
    trials = []
    
    # Phase 1: Anchor (1-2)
    t1 = base.copy()
    trials.append(t1) # Trial 1
    
    t2 = base.copy()
    t2.update({"hybrid_cash_share": 0.20, "optimal_sims": 500})
    trials.append(t2) # Trial 2
    
    # Phase 2: Cash Share Stress Test (3-6)
    t3 = base.copy()
    t3.update({"hybrid_cash_share": 0.90, "hybrid_lottery_pct": 0.05, "gpp_variance_weight": 0.10, "optimal_sims": 300})
    trials.append(t3) # Trial 3
    
    t4 = base.copy()
    t4.update({"hybrid_cash_share": 0.05, "hybrid_lottery_pct": 0.01, "gpp_variance_weight": 0.40, "optimal_sims": 500, "candidate_mult": 12})
    trials.append(t4) # Trial 4
    
    t5 = base.copy()
    t5.update({"hybrid_cash_share": 0.80, "hybrid_lottery_pct": 0.01, "gpp_variance_weight": 0.20, "optimal_sims": 500})
    trials.append(t5) # Trial 5
    
    t6 = base.copy()
    t6.update({"hybrid_cash_share": 0.60, "hybrid_lottery_pct": 0.01, "gpp_variance_weight": 0.30, "optimal_sims": 500})
    trials.append(t6) # Trial 6
    
    # Phase 3: Factorial Design (7-14)
    # Jackpot Factorial (7-10)
    jp_base = base.copy()
    jp_base.update({"hybrid_cash_share": 0.10, "hybrid_lottery_pct": 0.001, "max_exposure": 0.50})
    
    t7 = jp_base.copy()
    t7.update({"max_overlap": 3, "max_per_team": 3, "gpp_variance_weight": 0.35, "optimal_sims": 500, "candidate_mult": 10})
    trials.append(t7)
    
    t8 = jp_base.copy()
    t8.update({"max_overlap": 4, "max_per_team": 3, "gpp_variance_weight": 0.50, "optimal_sims": 1000, "candidate_mult": 15})
    trials.append(t8)
    
    t9 = jp_base.copy()
    t9.update({"max_overlap": 5, "max_per_team": 4, "gpp_variance_weight": 0.40, "optimal_sims": 500, "candidate_mult": 12})
    trials.append(t9)
    
    t10 = jp_base.copy()
    t10.update({"max_overlap": 6, "max_per_team": 4, "gpp_variance_weight": 0.60, "optimal_sims": 1000, "candidate_mult": 15})
    trials.append(t10)
    
    # Grinder Factorial (11-14)
    gr_base = base.copy()
    gr_base.update({"hybrid_cash_share": 0.80, "hybrid_lottery_pct": 0.05, "max_exposure": 0.25})
    
    t11 = gr_base.copy()
    t11.update({"max_overlap": 5, "max_per_team": 3, "min_projection": 10.0, "gpp_variance_weight": 0.10})
    trials.append(t11)
    
    t12 = gr_base.copy()
    t12.update({"max_overlap": 6, "max_per_team": 3, "min_projection": 12.0, "gpp_variance_weight": 0.05})
    trials.append(t12)
    
    t13 = gr_base.copy()
    t13.update({"max_overlap": 7, "max_per_team": 4, "min_projection": 14.0, "gpp_variance_weight": 0.08})
    trials.append(t13)
    
    t14 = gr_base.copy()
    t14.update({"max_overlap": 8, "max_per_team": 4, "min_projection": 11.0, "gpp_variance_weight": 0.12})
    trials.append(t14)
    
    # Placeholders for 15-20 (Dynamically injected)
    for _ in range(6):
        trials.append(base.copy())
        
    return trials

# ============================================================
# MAIN EXECUTION
# ============================================================
def run_tuning(opt, app_instance, iterations=20):
    tuning_started = datetime.datetime.now()
    os.makedirs("logs", exist_ok=True)
    os.makedirs("profiles", exist_ok=True)
    study_db = os.path.join("logs", "tuning.db")
    
    try:
        app_instance.ui.log("=" * 60)
        app_instance.ui.log("Auto-Tune v4 (20-Trial Sequential Experimental Design)")
        app_instance.ui.log("=" * 60)
        app_instance.ui.set_status("Auto-Tuning")

        all_slate_ids = sorted(d for d in os.listdir("slate_archive") if d.isdigit())
        loaded = []
        for sid in all_slate_ids:
            data = get_historical_results(sid, opt)
            if data: loaded.append((sid, data))

        if not loaded:
            app_instance.ui.log("Auto-Tune: no archived slates found.")
            return

        if len(loaded) >= HOLDOUT_SLATES + 8:
            holdout_slates = loaded[-HOLDOUT_SLATES:]
            training_slates = loaded[:-HOLDOUT_SLATES]
            app_instance.ui.log(f"Slates: {len(training_slates)} Training | {len(holdout_slates)} Holdout")
        else:
            training_slates = loaded
            holdout_slates = []
            app_instance.ui.log("Warning: Not enough slates for a holdout split. Using training slates for all.")

        # 4K Piggy Payout Table
        payout_text = "1,1,200\n2,2,100\n3,3,50\n4,4,30\n5,5,25\n6,6,20\n7,7,15\n8,8,12\n9,10,10\n11,12,8\n13,15,6\n16,20,4\n21,25,3\n26,30,2\n31,40,1.5\n41,50,1\n51,75,0.75\n76,100,0.5\n101,150,0.4\n151,250,0.35\n251,500,0.3\n501,1000,0.25\n1001,2255,0.2\n2256,5000,0.15\n5001,10000,0.12\n10001,28750,0.1"
        payout_table = opt.PayoutTable(payout_text, 95808, 0.05)
        fee = 0.05

        try:
            study = optuna.create_study(direction="maximize", study_name="directed_20_v4", storage=f"sqlite:///{study_db}", load_if_exists=False)
        except Exception:
            study = optuna.create_study(direction="maximize")

        trials_to_run = build_trial_sequence()
        objective = _make_objective(opt, app_instance, training_slates, holdout_slates, payout_table, fee, 20)

        completed = 0
        while completed < 20:
            if not app_instance.tuning and not getattr(app_instance, "tune_paused", False): break
            
            if getattr(app_instance, "pause_requested", False):
                app_instance.tune_paused = True
                app_instance.pause_requested = False
                app_instance.tuning = False
                app_instance.send_push("Auto-Tune Paused ⏸️", f"{completed} trials done.")
                while app_instance.tune_paused:
                    time.sleep(2)
                    if not app_instance.tune_paused: break
                app_instance.tuning = True
                app_instance.send_push("Auto-Tune Resumed ▶️", "Starting next trial.")

            # DYNAMIC INJECTION: Phase 4 (Trials 15-18)
            if completed == 14:
                app_instance.ui.log("--- PHASE 4: HOLDOUT VALIDATION ---")
                valid_trials = [t for t in study.trials if t.number < 14]
                
                jp_sorted = sorted(valid_trials, key=lambda t: t.user_attrs.get("jackpot_score", -9999), reverse=True)
                gr_sorted = sorted(valid_trials, key=lambda t: t.user_attrs.get("grinder_score", -9999), reverse=True)
                
                if len(jp_sorted) >= 2:
                    trials_to_run[14] = jp_sorted[0].params
                    trials_to_run[15] = jp_sorted[1].params
                if len(gr_sorted) >= 2:
                    trials_to_run[16] = gr_sorted[0].params
                    trials_to_run[17] = gr_sorted[1].params

            # DYNAMIC INJECTION: Phase 5 (Trials 19-20)
            if completed == 18:
                app_instance.ui.log("--- PHASE 5: HYBRID SYNTHESIS ---")
                valid_trials = [t for t in study.trials if t.number < 18]
                
                jp_sorted = sorted(valid_trials, key=lambda t: t.user_attrs.get("jackpot_score", -9999), reverse=True)
                gr_sorted = sorted(valid_trials, key=lambda t: t.user_attrs.get("grinder_score", -9999), reverse=True)
                
                if len(jp_sorted) >= 1 and len(gr_sorted) >= 1:
                    best_jp = jp_sorted[0].params
                    best_gr = gr_sorted[0].params
                    
                    # Synthesis 1: Grinder Floor + Jackpot Ceiling
                    synth1 = best_jp.copy()
                    synth1.update({
                        "hybrid_cash_share": 0.50, 
                        "hybrid_lottery_pct": 0.01,
                        "min_projection": best_gr.get("min_projection", 9.0),
                        "max_overlap": best_gr.get("max_overlap", 6),
                    })
                    trials_to_run[18] = synth1
                    
                    # Synthesis 2: Contrarian Mix
                    synth2 = best_gr.copy()
                    synth2.update({
                        "hybrid_cash_share": 0.50,
                        "hybrid_lottery_pct": 0.01,
                        "gpp_variance_weight": best_jp.get("gpp_variance_weight", 0.40),
                        "optimal_sims": best_jp.get("optimal_sims", 500),
                        "candidate_mult": best_jp.get("candidate_mult", 10),
                    })
                    trials_to_run[19] = synth2

            # Enqueue and execute
            study.enqueue_trial(trials_to_run[completed])
            
            t0 = time.time()
            try:
                study.optimize(objective, n_trials=1)
            except Exception as e:
                app_instance.ui.log(f"Trial error: {e}")

            completed += 1
            app_instance.ui.log(f"Trial {completed}/20 complete ({time.time() - t0:.0f}s)")

        # SAVE PROFILES
        valid_trials = [t for t in study.trials if t.value is not None]
        if valid_trials:
            jp_sorted = sorted(valid_trials, key=lambda t: t.user_attrs.get("jackpot_score", -9999), reverse=True)
            gr_sorted = sorted(valid_trials, key=lambda t: t.user_attrs.get("grinder_score", -9999), reverse=True)

            def save(name, params):
                with open(f"profiles/{name}.json", "w") as f:
                    json.dump(params, f, indent=2)

            if len(jp_sorted) >= 1: save("best_jackpot", jp_sorted[0].params)
            if len(jp_sorted) >= 2: save("second_jackpot", jp_sorted[1].params)
            if len(gr_sorted) >= 1: save("best_grinder", gr_sorted[0].params)
            if len(gr_sorted) >= 2: save("second_grinder", gr_sorted[1].params)

            app_instance.ui.log("Saved best_jackpot, best_grinder, second_jackpot, second_grinder to profiles/")
            app_instance.send_push("Auto-Tune Complete 🏆", "4 profiles saved to the profiles/ folder.")

    except Exception as e:
        app_instance.ui.log(f"Auto-Tune FATAL: {type(e).__name__}: {e}")
    finally:
        app_instance.tuning = False
        app_instance.tune_paused = False
        app_instance.pause_requested = False
        app_instance.ui.set_status("Idle")