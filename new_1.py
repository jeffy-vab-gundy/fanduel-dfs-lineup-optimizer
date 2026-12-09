"""
Optimizer V3 - NBA DFS (FanDuel) GPP portfolio builder
=======================================================

Pipeline
    Data Loader -> Ownership Engine -> Simulation Engine -> Tournament Metrics
    -> Field Generator -> Candidate Optimizer (MILP) -> Portfolio Selection
    -> Validator -> Portfolio Simulator -> Exporter

Requires:  pip install numpy pandas scipy
Optional:  pip install pulp   (only used if scipy's HiGHS MILP solver is missing)

FIXES APPLIED (search for "# FIX:"):
  1. Settings.max_overlap semantics documented (it means max SHARED, not max unique).
  2. Settings.construction_weight defaulted to 0.0 (the Gaussian kernel on
     near-constant features was likely hurting, not helping).
  3. _calibrate() uses the same seed every iteration (was chasing noise).
  4. PortfolioBuilder.select: int8 -> int32 for member masks (overflow safety
     and faster BLAS path).
  5. FieldGenerator.generate: added log param + explicit under-fill warning.
  6. _lineup_stats: correlation computed per-lineup instead of full (N,N).
  7. OptimalLineups.compute: relaxes max_per_team (was distorting Optimal %).
  8. OwnershipEngine.apply: renormalises total after cap/floor loop.
  9. LineupModel.solve: time_limit / mip_rel_gap are now per-call parameters,
     so candidate generation can use a loose solve and final selection a tight one.
 10. calibration_rows: DNPs are included (PIT=0, dnp=1) instead of silently
     dropped, and calibration_report splits active vs DNP.
 11. CandidateGenerator: logs locked-infeasible fallbacks.

REVIEW FIXES (search for "# REVIEW:"):
 12. candidate_mult was computed but never used (generation was hard-coded to
     needed * 5). It is now honoured; default 5.0 keeps the old behaviour.
 13. Parallel sim / field workers used (seed or 42) + i, so a blank seed gave
     the SAME simulations and field on every build. Seeds now come from the
     pipeline rng (random when Settings.seed is None, reproducible otherwise).
 14. Field chunks dropped the remainder (20000 // 11 cores = 19998 lineups).
 15. skip_live_news (backtests) fell through into apply_news with an unbound
     `snap`; it only worked because the error was swallowed. Now explicit.
 16. CandidateGenerator usage penalty divided carried-over usage by this
     round's candidate count, over-penalising players in rounds 2+.
 17. Template players that differ only by punctuation / Jr. / accents are now
     aliased by name_key instead of being silently dropped from the pool, and
     the best dropped players are named in the log.
 18. Share of the field overwritten with optimal-sim lineups is now a setting
     (field_sharp_share, default 0.60 = previous hard-coded value).
 19. Lottery objectives that silently fell back to EV now say so in the log.
 20. member/weights are initialised before the candidate rounds.
 21. Backtests: Settings.asof_date cuts the NBA game logs at the slate's date, so games
     played AFTER the slate can no longer leak into measured volatility/minutes.
 22. Backtest bans no longer depend on importing nba_news, and the log names who was removed.
 23. build_time_availability(): who was actually available when a run was built (archived
     pool.csv), instead of hindsight from the results file.
"""

import csv
import datetime as dt
import heapq
import json
import math
import os
import queue
import re
import threading
import time
import traceback
import unicodedata
import multiprocessing
from multiprocessing import Pool
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from tkinter.scrolledtext import ScrolledText
except ImportError:  # lets the engines run headless (tests, servers)
    tk = ttk = filedialog = messagebox = ScrolledText = None

try:
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import coo_matrix
    HAVE_HIGHS = True
except ImportError:
    HAVE_HIGHS = False

try:
    import pulp
    HAVE_PULP = True
except ImportError:
    HAVE_PULP = False
    
class StopRequested(Exception):
    pass

# ==================================================
# HELPERS
# ==================================================

def normalize_name(name):
    return "".join(
        c for c in unicodedata.normalize("NFKD", str(name))
        if not unicodedata.combining(c)
    ).strip()


POS_ORDER = ["PG", "SG", "SF", "PF", "C"]
VALID_POS = set(POS_ORDER)

POS_EXPAND = {
    "G": {"PG", "SG"},
    "F": {"SF", "PF"},
    "GF": {"PG", "SG", "SF", "PF"},
    "G/F": {"PG", "SG", "SF", "PF"},
    "FC": {"SF", "PF", "C"},
    "F/C": {"SF", "PF", "C"},
}


def parse_positions(*values):
    out = set()
    for v in values:
        if v is None:
            continue
        if isinstance(v, float) and math.isnan(v):
            continue
        s = str(v).upper().strip()
        if s in ("", "NAN", "NONE"):
            continue
        if s in POS_EXPAND:
            out |= POS_EXPAND[s]
            continue
        for tok in s.replace(",", "/").replace(" ", "").split("/"):
            if tok in VALID_POS:
                out.add(tok)
            elif tok in POS_EXPAND:
                out |= POS_EXPAND[tok]
    return sorted(out, key=POS_ORDER.index)


ALL_POS = {"PG", "SG", "SF", "PF", "C"}

ROSTER_FORMATS = {
    "PG/SG/SF/PF/C + G/F + F/C + 2 UTIL": [
        ("PG", {"PG"}),
        ("SG", {"SG"}),
        ("SF", {"SF"}),
        ("PF", {"PF"}),
        ("C", {"C"}),
        ("G/F", {"PG", "SG", "SF", "PF"}),
        ("F/C", {"SF", "PF", "C"}),
        ("UTIL", ALL_POS),
        ("UTIL", ALL_POS),
    ],
    "Classic 2PG/2SG/2SF/2PF/C": [
        ("PG", {"PG"}), ("PG", {"PG"}),
        ("SG", {"SG"}), ("SG", {"SG"}),
        ("SF", {"SF"}), ("SF", {"SF"}),
        ("PF", {"PF"}), ("PF", {"PF"}),
        ("C", {"C"}),
    ],
}

DEFAULT_FORMAT = "PG/SG/SF/PF/C + G/F + F/C + 2 UTIL"


# ==================================================
# SETTINGS
# ==================================================

@dataclass
class Settings:
    roster_format: str = DEFAULT_FORMAT

    salary_cap: int = 60000
    salary_floor: int = 59000

    lineups: int = 150

    # FIX: max_overlap = maximum SHARED players between any two lineups.
    # With a 9-slot roster: max_overlap=6 means at least 3 unique per pair;
    # max_overlap=8 means at least 1 unique. Lower value = more diverse.
    max_overlap: int = 6
    max_per_team: int = 4
    min_stack: int = 0            # min players from ONE team (0 = off)
    max_exposure: float = 0.35    # global default, 0-1

    sims: int = 8000
    field_size: int = 3000
    candidate_mult: float = 5.0   # candidates generated = lineups * this
    leverage: float = 0.10        # penalty on chalk in the optimizer objective
    use_lineup_own_cap: bool = False  # NEW: toggle for the new engine
    max_lineup_ownership: float = 1.00 # NEW: cap on the sum of ownership for all 9 players
    min_lineup_ownership: float = 0.00 # NEW: floor on the sum of ownership
    min_lineup_projection: float = 0.0  # NEW: floor on the lineup's summed projected score (0 = off)
    min_stars: int = 0               # NEW: min players with salary >= star_salary in a lineup (0 = off)
    min_chalk_high: int = 0          # NEW: min chalk players (salary >= chalk_split, own >= chalk_own) (0 = off)
    min_chalk_low: int = 0           # NEW: min chalk players (salary < chalk_split, own >= chalk_own) (0 = off)
    max_teams: int = 0               # NEW: a lineup may use at most this many teams (0 = off)
    min_player_projection: float = 0.0  # NEW: no player in a lineup may project below this (0 = off)
    min_mid_players: int = 0         # NEW (nov 28): min players priced over $6,000 and under $8,000 in a lineup (0 = off)
    max_lowown_players: int = 9      # NEW (nov 28): max players projected under 5% owned in a lineup (9 = off)
    max_punt_players: int = 9        # NEW (dec 1): max "punts" (priced $4,500 or less) in a lineup; 0 = no punts (P0); 9 = off
    min_topvalue_players: int = 0    # NEW (nov 29): min players from the slate's 10 best projected values (pts per $1K, projected 15+) (0 = off)
    min_popgame_players: int = 0     # NEW (nov 29): min players from the slate's most popular game (highest summed projected ownership) (0 = off)
    min_popteam_players: int = 0     # NEW (dec 3): min players from the slate's most popular team (highest summed projected ownership; setup PT2 = 2) (0 = off)
    gap_below_best_min: float = 0.0  # NEW (dec 5, GB24): every lineup projects at least this many pts below tonight's best possible lineup (GB24 = 4)
    gap_below_best_max: float = 0.0  # NEW (dec 5, GB24): ... and at most this many pts below it (GB24 = 24; 0 = off). Late swap keeps it too
    disagree_drop_low: float = 0.0   # NEW (dec 7, GB24+DIS): drop this share of candidate lineups with the LEAST in-house-model-vs-DFF disagreement before the pick (GB24+DIS = 0.333; 0 = off). dis_filter.py
    disagree_signed: bool = False    # NEW (dec 7, GB24+DIS-): rank by model - DFF (drop the lineups DFF likes most) instead of |model - DFF|
    core_players: int = 0            # NEW (dec 6, owner "core 4 + E35 all others"): after the build, its N most-used players keep Max Exposure ... (0 = off)
    core_rest_exposure: float = 0.0  # NEW (dec 6): ... every other player is capped at this (0-1, e.g. 0.35) and the 150 are picked again. Late swap keeps it
    max_highimp_players: int = 9     # NEW (nov 29 lead): max players from teams with an above-average Vegas implied total (9 = off)
    min_blowout_players: int = 0     # NEW (nov 29 lead): min players from games with a Vegas spread of 10+ (0 = off; skipped if none)
    min_own30_players: int = 0       # NEW (nov 29 lead): min players projected 30%+ owned (0 = off)
    star_salary: int = 9000         # NEW: salary that counts as a star for min_stars
    chalk_split: int = 8000          # NEW: salary dividing the two chalk rules
    chalk_own: float = 0.30          # NEW: projected ownership (fraction) that counts as chalk
    min_own10_low: int = 0           # NEW: min players projected 10%+ owned and priced under own_split (0 = off)
    min_own20_low: int = 0           # NEW: min players projected 20%+ owned and priced under own_split (0 = off)
    min_own30_low: int = 0           # NEW: min players projected 30%+ owned and priced under own_split (0 = off)
    min_own10_high: int = 0          # NEW: min players projected 10%+ owned and priced own_split or more (0 = off)
    min_own20_high: int = 0          # NEW: min players projected 20%+ owned and priced own_split or more (0 = off)
    min_own30_high: int = 0          # NEW: min players projected 30%+ owned and priced own_split or more (0 = off)
    own_split: int = 7000            # NEW: salary dividing the six projected-ownership rules above
    own_bump: float = 0.0            # NEW: portfolio chalk nudge (0 = off): target = the built portfolio's average lineup ownership + this
    own_bump_count: int = 100        # NEW: at least this many lineups must reach the bumped target (0 = only the average is enforced)
    own_bump_proj_tol: float = 2.0   # NEW: most the portfolio's average projected score may give up while chalking up (points)
    own_bump_overlap_plus: int = 0   # NEW: the bump step may allow this many more shared players than Max Overlap (0 = strict)
    avg_target_mode: str = "off"     # NEW: "off" | "winners" - tilt the finished portfolio so its AVERAGE players per lineup in each ownership bucket mirror stored winning lineups
    avg_target_tier: str = "Top 1%"  # NEW: which stored lineups to mirror: "Top 1%" | "Top 5%" | "Top 150" | "Field"
    avg_target_games: int = 0        # NEW: mirror slates with this many games (0 = this slate's own game count)
    avg_target_tol: float = 0.25     # NEW: a bucket counts as matched when its portfolio average is within +/- this many players of the target
    avg_target_side: str = "both"    # NEW: "both" | "min" (only raise buckets that are short) | "max" (only lower buckets that are over)
    avg_target_proj_tol: float = 3.0 # NEW: most the portfolio's average projected score may give up while matching the targets (points)
    avg_target_stars: float = 0.0    # NEW: your own portfolio AVERAGE of players $9K+ per lineup (0 = off); works with or without avg_target_mode
    avg_target_own10_low: float = 0.0    # NEW: your own portfolio AVERAGE of players 10%+ owned and priced under $7K per lineup (0 = off); replaces the stored-winner number for that bucket
    avg_target_own10_high: float = 0.0    # NEW: your own portfolio AVERAGE of players 10%+ owned and priced $7K+ per lineup (0 = off); replaces the stored-winner number for that bucket
    avg_target_own20_low: float = 0.0    # NEW: your own portfolio AVERAGE of players 20%+ owned and priced under $7K per lineup (0 = off); replaces the stored-winner number for that bucket
    avg_target_own20_high: float = 0.0    # NEW: your own portfolio AVERAGE of players 20%+ owned and priced $7K+ per lineup (0 = off); replaces the stored-winner number for that bucket
    avg_target_own30_low: float = 0.0    # NEW: your own portfolio AVERAGE of players 30%+ owned and priced under $7K per lineup (0 = off); replaces the stored-winner number for that bucket
    avg_target_own30_high: float = 0.0    # NEW: your own portfolio AVERAGE of players 30%+ owned and priced $7K+ per lineup (0 = off); replaces the stored-winner number for that bucket
    avg_target_mid: float = 0.0      # NEW: your own portfolio average of players priced $6K-8K per lineup (0 = off)
    avg_target_lowown: float = 0.0   # NEW: your own portfolio average of players under 5% owned per lineup (0 = off)
    avg_target_b5_0: float = 0.0   # your avg players per lineup with projected ownership 0-5% (0 = off)
    avg_target_b5_5: float = 0.0   # your avg players per lineup with projected ownership 5-10% (0 = off)
    avg_target_b5_10: float = 0.0   # your avg players per lineup with projected ownership 10-15% (0 = off)
    avg_target_b5_15: float = 0.0   # your avg players per lineup with projected ownership 15-20% (0 = off)
    avg_target_b5_20: float = 0.0   # your avg players per lineup with projected ownership 20-25% (0 = off)
    avg_target_b5_25: float = 0.0   # your avg players per lineup with projected ownership 25-30% (0 = off)
    avg_target_b5_30: float = 0.0   # your avg players per lineup with projected ownership 30-35% (0 = off)
    avg_target_b5_35: float = 0.0   # your avg players per lineup with projected ownership 35-40% (0 = off)
    avg_target_b5_40: float = 0.0   # your avg players per lineup with projected ownership 40-45% (0 = off)
    avg_target_b5_45: float = 0.0   # your avg players per lineup with projected ownership 45-50% (0 = off)
    avg_target_b5_50: float = 0.0   # your avg players per lineup with projected ownership 50-55% (0 = off)
    avg_target_b5_55: float = 0.0   # your avg players per lineup with projected ownership 55-60% (0 = off)
    avg_target_b5_60: float = 0.0   # your avg players per lineup with projected ownership 60-65% (0 = off)
    avg_target_b5_65: float = 0.0   # your avg players per lineup with projected ownership 65-70% (0 = off)
    avg_target_b10_0: float = 0.0   # your avg players per lineup with projected ownership 0-10% (0 = off)
    avg_target_b10_10: float = 0.0   # your avg players per lineup with projected ownership 10-20% (0 = off)
    avg_target_b10_20: float = 0.0   # your avg players per lineup with projected ownership 20-30% (0 = off)
    avg_target_b10_30: float = 0.0   # your avg players per lineup with projected ownership 30-40% (0 = off)
    avg_target_b10_40: float = 0.0   # your avg players per lineup with projected ownership 40-50% (0 = off)
    avg_target_b10_50: float = 0.0   # your avg players per lineup with projected ownership 50-60% (0 = off)
    avg_target_b10_60: float = 0.0   # your avg players per lineup with projected ownership 60-70% (0 = off)
    avg_target_lowown10: float = 0.0 # NEW: your own portfolio average of players under 10% owned per lineup (0 = off; includes the under-5% players)
    avg_target_chalk: float = 0.0    # NEW: your own portfolio average of players among the slate's 5 most-owned per lineup (0 = off)
    avg_target_cheap: float = 0.0    # NEW: your own portfolio average salary ($) of each lineup's cheapest player, +/- $100 (0 = off)
    randomness: float = 0.10      # noise on the optimizer objective
    gpp_variance_weight: float = 0.15  # NEW: boost high-variance (ceiling) players
    gpp_corr_weight: float = 0.10      # NEW: boost players highly correlated with teammates
    use_full_contest_field: bool = True  # NEW: simulate a massive field for exact contest ranks
    # REVIEW: share of the synthetic field that is overwritten with sim-optimal
    # lineups ("sharp clones"). Was hard-coded to 0.60. Real fields are mostly
    # ownership-driven, so test lower values with Backtest before trusting ROI.
    field_sharp_share: float = 0.60
    field_engine: str = "legacy"          # "learner" = fitted field model (field_engine.py) instead of the old field + sharp clones
    min_projection: float = 5.0   # players below this are dropped
    max_under_14_proj: int = 99   # Max players in a lineup projected < 14.0 (99 = off)
    gpp_value_multiple: float = 5.5

    # payout curve (approximation of a top-heavy GPP)
    cash_pct: float = 0.20
    min_cash: float = 1.8
    payout_alpha: float = 0.90
    rake: float = 0.15

    seed: int = None

    use_nba_feed: bool = True
    nba_cache_dir: str = "nba_cache"

    nba_halflife: float = 12.0
    use_pair_corr: bool = True
    use_team_profiles: bool = True
    calibrate_shape: bool = True
    calibrate_corr: bool = False     # NEW (nov 29): raise shared game/team swings (keeping each player's spread) until teammate /
    corr_target_team: float = 0.0    #   opponent correlation match real NBA (0 = use the NBA-feed number, else 0.10)
    corr_target_opp: float = 0.0
    news_weight: float = 0.0
    slate_date: str = ""

    use_news: bool = True
    skip_live_news: bool = False  # NEW: bypass live ESPN feed but still apply overrides
    news_refresh_lines: bool = False
    # REVIEW: backtests set this to the slate's date (YYYY-MM-DD) so NBA game logs from that day
    # or later cannot leak into the sim parameters.  Blank = use everything (live builds).
    asof_date: str = ""
    sigma_e_scale: float = 1.0   # 1.0 = unchanged; <1 narrows player outcome spread, >1 widens it
    sim_upside_trim: float = 0.0  # 0 = off; 0.25-0.5 softly compresses rare huge outcomes (see trim_upside)
    sim_upside_knee: float = 1.5  # outcomes above knee x projection are the ones compressed
    sim_upside_knee_hi: float = 0.0   # >0: use this lower knee for players at/above sim_upside_knee_salary
    sim_upside_knee_salary: float = 5000.0   # salary where the lower knee starts
    exclude_slate_id: str = ""   # non-blank = leave-one-slate-out: learned models ignore the slate being scored
    news_own_boost: float = 0.5
    news_reprice: float = 1.0      # 0-1: how much of a ruled-out player's role his teammates inherit
    payout_file: str = ""          # real prize table (see payouts.py); blank = built-in curve
    payout_tiers_text: str = ""    # paste the comma separated prize table here
    contest_entries: int = 0       # total entries in the contest (needed with a prize table)
    entry_fee: float = 0.0         # entry fee in $ (needed with a prize table)
    news_overrides: dict = field(default_factory=dict)
    sim_engine: str = "game"       # "game" | "pbp" | "blend"
    pbp_blend: float = 0.5
    pbp_calib_sims: int = 300

    contest_type: str = "150-Max"
    contest_objective: str = "ev"   # "ev" | "lottery_top4" | "lottery_top1" | "lottery_top05"
    portfolio_mode: str = "uniform"  # "uniform" | "hybrid"
    hybrid_cash_share: float = 0.60  # 90/150 = 0.60 cash, 0.40 lottery
    hybrid_lottery_pct: float = 0.05  # top 5% target for lottery half

    # FIX: defaulted to 0.0. The historical ConstructionScorer uses a Gaussian
    # kernel on (stud_count, value_count, max_team_stack) which are nearly
    # identical across every slate in the learning DB, so the kernel
    # over-penalises any lineup whose construction differs slightly from the
    # mean. Set this > 0 only after running a backtest that shows it helps.
    construction_weight: float = 0.0

    ownership_error: float = 0.25
    use_proj_correction: bool = False
    proj_corr_min_slates: int = 5
    proj_corr_full_trust: int = 30
    proj_corr_max_pct: float = 0.15
    proj_source2_path: str = ""
    proj_source2_weight: float = 0.0
    use_gb_ownership: bool = False
    portfolio_ev_weight: float = 0.15  # NEW: weight on each lineup's own average payout when picking the portfolio (0.15 = old fixed value; higher = favour individual lineup EV over coverage)
    own_correct: bool = False        # NEW: correct projected ownership of players under 10% (own_correct.py); off = unchanged
    gb_override_file: bool = False
    gb_min_slates: int = 3
    gb_full_trust_slates: int = 25
    ownership_groups: int = 2
    optimal_sims: int = 500
    # MILP tuning knobs: tighten for production quality, loosen for
    # auto_tune speed (auto_tune overrides these explicitly).
    optimal_time_limit: float = 3.5
    optimal_mip_gap: float = 0.0001
    candidate_time_limit: float = 1.5
    candidate_mip_gap: float = 0.02

    slate_path: str = ""
    template_path: str = ""
    output_path: str = "generated/fanduel_upload.csv"

    player_limits: dict = field(default_factory=dict)

    # Players the user put back in the pool although they sit under Min Projection
    # (web app: Games tab -> Put in pool). Applied while the slate loads, before ownership is estimated.
    pool_include: list = field(default_factory=list)

    # GPU acceleration (torch-directml). Requires the Python 3.12 .venv-gpu
    # environment with torch-directml installed. Silently falls back to CPU
    # if the library is missing or the device is unusable.
    use_gpu: bool = False
    gpu_device_id: int = 0

    def slots(self):
        return ROSTER_FORMATS[self.roster_format]


# ==================================================
# PLAYER MODEL
# ==================================================

class Player:

    def __init__(
        self, name, salary, projection, team, opponent, positions,
        minutes=0.0, spread=None, total=None, injury="", player_id=None,
        ownership=None,
    ):
        self.name = name
        self.salary = float(salary)
        self.projection = float(projection)
        self.team = team
        self.opponent = opponent
        if isinstance(positions, (list, tuple, set)):
            self.positions = parse_positions(*positions)
        else:
            self.positions = parse_positions(positions)
        self.position_set = set(self.positions)
        self.minutes = float(minutes or 0)
        self.spread = spread
        self.total = total
        self.injury = injury
        self.player_id = player_id
        self.ownership_given = ownership is not None
        self.ownership = float(ownership) if ownership is not None else 0
        self.ceiling = 0
        self.floor = 0
        self.gpp_probability = 0
        self.win_probability = 0
        self.leverage = 0
        self.simulations = None
        self.min_exposure = 0.0
        self.max_exposure = None
        self.idx = -1
        self.sigma_m = None
        self.sigma_e = None
        self.boom_rel = 1.0
        self.bust_rel = 1.0
        self.hurt_rel = 1.0
        self.nba_team = None
        self.nba_games = 99
        self.recent_fp = None
        self.optimal_pct = 0.0
        self.start_hour = 0  # NEW: for late-swap flex logic
        
    def value_score(self):
        return self.projection / max(1, self.salary / 1000)

    def __repr__(self):
        return f"{self.name} | {self.positions} | ${self.salary}"


# ==================================================
# PLAYER POOL
# ==================================================

class PlayerPool:

    def __init__(self):
        self.players = {}
        self._finalized = False

    def add_player(self, player):
        key = player.name
        if key in self.players:
            key = f"{player.name} ({player.team})"
            player.name = key
        self.players[key] = player
        self._finalized = False

    def get_player(self, name):
        return self.players.get(name)

    def all_players(self):
        return list(self.players.values())

    def names(self):
        return list(self.players.keys())

    def __len__(self):
        return len(self.players)

    def __iter__(self):
        return iter(self.players.values())

    def array(self, attr, dtype=float):
        return np.array([getattr(p, attr) for p in self.players.values()], dtype=dtype)

    def finalize(self):
        players = self.all_players()
        for i, p in enumerate(players):
            p.idx = i

        teams = sorted({p.team for p in players})
        self.team_names = teams
        team_lookup = {t: i for i, t in enumerate(teams)}
        self.team_idx = np.array([team_lookup[p.team] for p in players], dtype=int)

        game_lookup = {}
        game_teams = []
        game_idx = []
        for p in players:
            key = frozenset((p.team, p.opponent))
            if key not in game_lookup:
                game_lookup[key] = len(game_teams)
                members = sorted(key - {""}) or [p.team]
                game_teams.append(members)
            game_idx.append(game_lookup[key])

        self.game_idx = np.array(game_idx, dtype=int)
        self.game_teams = game_teams
        G = len(game_teams)

        self.team_sign = np.ones(len(teams))
        for g, members in enumerate(game_teams):
            if len(members) > 1:
                self.team_sign[team_lookup[members[1]]] = -1

        margin = np.zeros(G)
        total = np.full(G, 225.0)
        for g, members in enumerate(game_teams):
            a = members[0]
            b = members[1] if len(members) > 1 else None
            spread_a = [p.spread for p in players if p.team == a and p.spread is not None]
            spread_b = [p.spread for p in players if b and p.team == b and p.spread is not None]
            if spread_a:
                margin[g] = -float(np.mean(spread_a))
            elif spread_b:
                margin[g] = float(np.mean(spread_b))
            totals = [p.total for p in players
                      if p.total is not None and self.game_idx[p.idx] == g]
            if totals:
                total[g] = float(np.mean(totals))

        self.game_margin = margin
        self.game_total = total
        self._finalized = True
        return self

    def to_dataframe(self):
        rows = []
        for p in self.players.values():
            rows.append({
                "name": p.name,
                "pos": "/".join(p.positions),
                "team": p.team,
                "opp": p.opponent,
                "salary": p.salary,
                "projection": p.projection,
                "ownership": p.ownership,
                "ceiling": p.ceiling,
                "floor": p.floor,
                "gpp_prob": p.gpp_probability,
                "leverage": p.leverage,
            })
        return pd.DataFrame(rows)


# ==================================================
# DATA LOADER
# ==================================================

class DataLoader:

    ALIASES = {
        "name": ["name", "nickname", "player", "player name", "full name"],
        "salary": ["salary", "sal", "fd salary", "fd_salary"],
        "projection": [
            "projection", "proj", "fpts", "fp", "projected points",
            "median", "fantasy points", "projection ppg", "points"
        ],
        "team": ["team", "tm"],
        "opp": ["opp", "opponent", "vs"],
        "position": ["position", "pos", "positions"],
        "position_alt": ["position_alt", "alt position", "pos2"],
        "ownership": [
            "ownership", "own", "own%", "ownership%", "proj own",
            "projected ownership", "ownership proj"
        ],
        "injury": ["injury", "injury indicator", "status"],
        "minutes": ["minutes", "min", "mins", "proj min", "projected minutes"],
        "spread": ["spread"],
        "total": ["total", "game total", "o/u", "ou", "over_under", "over under"],   # nov 29: DFF files that say over_under
        "id": ["id", "player id", "playerid"],
    }

    FALLBACK = {
        "projection": "proj",
        "ownership": "own",
        "injury": "injur",
    }

    def _find(self, columns, key):
        for alias in self.ALIASES[key]:
            if alias in columns:
                return alias
        frag = self.FALLBACK.get(key)
        if frag:
            for c in columns:
                if frag in c:
                    return c
        return None

    def load_slate(self, path, settings, log=print):
        df = pd.read_csv(path)
        df.columns = df.columns.str.lower().str.strip()
        cols = list(df.columns)
        m = {k: self._find(cols, k) for k in self.ALIASES}

        for required in ("name", "salary", "projection", "team"):
            if m[required] is None:
                raise ValueError(
                    f"Slate file is missing a '{required}' column "
                    f"(columns found: {cols})"
                )

        n0 = len(df)
        outs = []
        if m["injury"]:
            bad = (
                df[m["injury"]].fillna("").astype(str).str.upper()
                .isin(["O", "OUT", "D", "DOUBTFUL", "SUSPENDED", "INJ"])
            )
            outs = [normalize_name(x) for x in df.loc[bad, m["name"]]]
            df = df[~bad]

        def num(key, default=np.nan):
            if m[key] is None:
                return pd.Series(default, index=df.index, dtype=float)
            return pd.to_numeric(df[m[key]], errors="coerce")

        salary = num("salary")
        proj = num("projection").fillna(0)
        own = num("ownership")
        if m["ownership"] is not None and own.max() > 1.5:
            own = own / 100.0
        minutes = num("minutes")
        spread = num("spread")
        total = num("total")
        
        # NEW: Extract start time for late swap logic
        game_time_col = next((c for c in cols if "time" in c or "start" in c), None)
        if game_time_col:
            try:
                # DFF usually formats as "7:00 PM ET" or "19:00"
                hours = pd.to_datetime(df[game_time_col], format="%I:%M %p", errors="coerce").dt.hour
                if hours.isna().all():
                    hours = pd.to_datetime(df[game_time_col], errors="coerce").dt.hour
            except Exception:
                hours = pd.Series(0, index=df.index)
        else:
            hours = pd.Series(0, index=df.index)

        pool = PlayerPool()
        pool.slate_date = None
        if "game_date" in df.columns:
            _d = pd.to_datetime(df["game_date"], errors="coerce").dropna()
            if len(_d):
                pool.slate_date = _d.iloc[0].normalize()

        dropped = 0
        try:
            from nba_news import name_key as _inc_key
        except Exception:
            _inc_key = lambda x: normalize_name(x).lower()
        _inc = {_inc_key(n) for n in (getattr(settings, "pool_include", None) or [])}
        _forced = []
        for i, idx in enumerate(df.index):
            r = df.loc[idx]
            if np.isnan(salary[idx]) or salary[idx] <= 0:
                dropped += 1
                continue
            if proj[idx] < settings.min_projection:
                if _inc and _inc_key(r[m["name"]]) in _inc:
                    _forced.append(f"{normalize_name(r[m['name']])} ({proj[idx]:.1f})")
                else:
                    dropped += 1
                    continue
            pos = parse_positions(
                r.get(m["position"]) if m["position"] else None,
                r.get(m["position_alt"]) if m["position_alt"] else None,
            )
            if not pos:
                dropped += 1
                continue
            o = own[idx]
            pl = Player(
                name=normalize_name(r[m["name"]]),
                salary=salary[idx],
                projection=proj[idx],
                team=str(r[m["team"]]).strip().upper(),
                opponent=(
                    str(r[m["opp"]]).strip().upper()
                    if m["opp"] and not pd.isna(r[m["opp"]]) else ""
                ),
                positions=pos,
                minutes=0 if np.isnan(minutes[idx]) else minutes[idx],
                spread=None if np.isnan(spread[idx]) else float(spread[idx]),
                total=None if np.isnan(total[idx]) else float(total[idx]),
                injury=str(r[m["injury"]]) if m["injury"] else "",
                player_id=str(r[m["id"]]) if m["id"] else None,
                ownership=None if (np.isnan(o) or o <= 0) else float(o),
            )
            pl.start_hour = int(hours[idx]) if pd.notna(hours[idx]) else 0
            pl.extra = {
                k: pd.to_numeric(r.get(k), errors="coerce")
                for k in ("l5_dvp_rank", "l5_fppg_avg", "l10_fppg_avg",
                          "szn_fppg_avg", "implied_team_score")
                if k in r.index
            }
            pool.add_player(pl)

        pool.out_names = outs
        pool.finalize()
        if _forced:
            log(f"Put in pool by you although under Min Projection {settings.min_projection:g}: " + ", ".join(_forced))
        log(
            f"Loaded {len(pool)} players "
            f"({n0 - len(df)} injured removed, {dropped} dropped by filters)"
        )
        return pool

    def load_ids(self, path, pool=None):
        df = pd.read_csv(path)
        df.columns = df.columns.str.lower().str.strip()
        cols = list(df.columns)
        name_col = self._find(cols, "name")
        id_col = self._find(cols, "id")
        if name_col is None or id_col is None:
            raise ValueError("Template needs an id column and a nickname/name column")

        pos_col = None
        roster_col = None
        for c in cols:
            lc = c.lower()
            if lc == "position":
                pos_col = c
            if "roster position" in lc:
                roster_col = c

        data = {}
        for _, row in df.iterrows():
            name = normalize_name(row[name_col])
            data[name] = {
                "id": str(row[id_col]),
                "position": str(row[pos_col]).strip().upper()
                if pos_col and not pd.isna(row[pos_col]) else "",
                "roster_position": str(row[roster_col]).strip().upper()
                if roster_col and not pd.isna(row[roster_col]) else "",
            }
        return data


# ==================================================
# OWNERSHIP ENGINE
# ==================================================

class OwnershipEngine:
    """
    Uses ownership from the slate file when present. Otherwise estimates it
    from value, projection, minutes and game environment, then normalizes so
    the slate sums to (number of roster slots) x 100%.
    """

    CAP = 0.65

    def apply(self, pool, n_slots=9, temperature=0.8, log=print,
              gb=None, override=False):

        players = pool.all_players()
        proj = np.array([p.projection for p in players])
        sal = np.array([p.salary for p in players])
        mins = np.array([
            p.minutes if p.minutes > 0 else estimate_minutes(p.projection)
            for p in players
        ])
        tot = pool.game_total[pool.game_idx]

        provided = np.array([p.ownership_given for p in players])
        own = np.array([p.ownership for p in players], dtype=float)

        gb_w = None
        if gb is not None:
            gb_w, gb_total = gb
            n_slots = gb_total
            if override:
                provided = np.zeros(len(players), dtype=bool)
                own = np.zeros(len(players), dtype=float)

        if provided.all():
            log("Ownership: using values from slate file")
            return

        def z(a):
            return (a - a.mean()) / (a.std() + 1e-9)

        value = proj / (sal / 1000)
        raw = (
            1.0 * z(value)
            + 1.0 * z(proj)
            + 0.3 * z(mins)
            + 0.2 * z(tot)
        )
        w = np.exp(raw / temperature)
        if gb_w is not None:
            w = np.asarray(gb_w, dtype=float)

        remaining = max(n_slots - own[provided].sum(), 0.02 * (~provided).sum())
        est = w[~provided]
        own[~provided] = est / est.sum() * remaining

        for _ in range(40):
            over = own > self.CAP
            if not over.any():
                break
            excess = (own[over] - self.CAP).sum()
            own[over] = self.CAP
            free = (~over) & (~provided)
            own[free] += excess * own[free] / own[free].sum()

        own = np.maximum(own, 0.002)

        # FIX: the cap + floor loop can push the total slightly above n_slots
        # (because the 0.002 floor is applied after redistribution). Renormalise
        # so downstream code can safely assume sum(own) == n_slots.
        total = float(own.sum())
        if total > n_slots * 1.01:
            own *= n_slots / total

        for p, o in zip(players, own):
            p.ownership = float(o)

        src = "estimated" if not provided.any() else "partly estimated"
        if gb_w is not None:
            src += " by gradient-boosted model"
        log(f"Ownership: {src} (slate total {own.sum() * 100:.0f}%)")


# ==================================================
# GRADIENT-BOOSTED OWNERSHIP MODEL (optional)
# ==================================================

OWN_DIR = "ownership_data"
OWN_TRAIN_FILE = os.path.join(OWN_DIR, "ownership_training.csv")
OWN_EPS = 0.005

OWN_FEATURES = [
    "salary", "projection", "value", "minutes",
    "game_total", "spread", "implied",
    "sal_pct", "proj_pct", "value_pct", "sal_z", "proj_z", "value_z",
    "proj_over_max", "value_over_max",
    "n_games", "n_players",
    "is_pg", "is_sg", "is_sf", "is_pf", "is_c", "n_pos",
    "pos_proj_pct", "pos_value_pct", "pos_size",
    "dominated_by", "dominates",
    "team_rank", "team_proj_share", "team_pool_size", "team_proj_sum",
    "cheap_flag", "heur_log",
]


def _raw_proj(p):
    r = getattr(p, "raw_projection", None)
    return float(r) if r is not None else float(p.projection)


def heuristic_ownership(pool, n_slots=9, temperature=0.8):
    players = pool.all_players()
    proj = np.array([_raw_proj(p) for p in players], dtype=float)
    sal = np.array([p.salary for p in players], dtype=float)
    mins = np.array([
        p.minutes if p.minutes > 0 else estimate_minutes(_raw_proj(p))
        for p in players
    ])
    tot = pool.game_total[pool.game_idx]

    def z(a):
        return (a - a.mean()) / (a.std() + 1e-9)

    raw = (
        1.0 * z(proj / (sal / 1000)) + 1.0 * z(proj)
        + 0.3 * z(mins) + 0.2 * z(tot)
    )
    w = np.exp(raw / temperature)
    return np.minimum(w / w.sum() * n_slots, 0.65)


def ownership_features(pool, n_slots=9):
    players = pool.all_players()
    n = len(players)
    sal = np.array([p.salary for p in players], dtype=float)
    proj = np.array([_raw_proj(p) for p in players], dtype=float)
    value = proj / np.maximum(sal / 1000, 1.0)
    mins = np.array([
        p.minutes if p.minutes > 0 else estimate_minutes(_raw_proj(p))
        for p in players
    ])
    tot = pool.game_total[pool.game_idx]
    spread = np.array([p.spread if p.spread is not None else 0.0 for p in players])
    implied = tot / 2 - spread / 2

    def pct(a):
        return (pd.Series(a).rank(method="average").values - 1) / max(n - 1, 1)

    def z(a):
        return (a - a.mean()) / (a.std() + 1e-9)

    heur = heuristic_ownership(pool, n_slots)

    A = (sal[None, :] <= sal[:, None]) & (proj[None, :] >= proj[:, None])
    np.fill_diagonal(A, False)
    B = (sal[None, :] >= sal[:, None]) & (proj[None, :] <= proj[:, None])
    np.fill_diagonal(B, False)

    df = pd.DataFrame({
        "team": [p.team for p in players],
        "prim": [p.positions[0] if p.positions else "" for p in players],
        "proj": proj,
        "value": value,
    })

    f = pd.DataFrame(index=range(n))
    f["salary"] = sal
    f["projection"] = proj
    f["value"] = value
    f["minutes"] = mins
    f["game_total"] = tot
    f["spread"] = spread
    f["implied"] = implied
    f["sal_pct"] = pct(sal)
    f["proj_pct"] = pct(proj)
    f["value_pct"] = pct(value)
    f["sal_z"] = z(sal)
    f["proj_z"] = z(proj)
    f["value_z"] = z(value)
    f["proj_over_max"] = proj / max(proj.max(), 1e-9)
    f["value_over_max"] = value / max(value.max(), 1e-9)
    f["n_games"] = len(pool.game_teams)
    f["n_players"] = n

    for pos in ("PG", "SG", "SF", "PF", "C"):
        f[f"is_{pos.lower()}"] = [1 if pos in p.positions else 0 for p in players]

    f["n_pos"] = [len(p.positions) for p in players]

    g = df.groupby("prim")
    f["pos_proj_pct"] = g["proj"].rank(pct=True).values
    f["pos_value_pct"] = g["value"].rank(pct=True).values
    f["pos_size"] = g["proj"].transform("size").values

    f["dominated_by"] = A.sum(axis=1)
    f["dominates"] = B.sum(axis=1)

    gt = df.groupby("team")
    f["team_rank"] = gt["proj"].rank(ascending=False, method="min").values
    f["team_proj_sum"] = gt["proj"].transform("sum").values
    f["team_proj_share"] = proj / np.maximum(f["team_proj_sum"].values, 1e-9)
    f["team_pool_size"] = gt["proj"].transform("size").values
    f["cheap_flag"] = (sal <= 4500).astype(int)
    f["heur_log"] = np.log(heur + OWN_EPS)

    return f[OWN_FEATURES]


def parse_drafted(results_df):
    cols = {str(c).strip().lower(): c for c in results_df.columns}
    if "player" not in cols or "%drafted" not in cols:
        return {}
    out = {}
    for name, val in zip(results_df[cols["player"]], results_df[cols["%drafted"]]):
        if pd.isna(name) or pd.isna(val):
            continue
        v = pd.to_numeric(str(val).replace("%", "").strip(), errors="coerce")
        if pd.notna(v):
            out[name_key(name)] = float(v) / 100.0
    return out


def drop_matching_slates(df, pool_names, log=print, label="model"):
    """REVIEW: leave-one-slate-out.  Drop every training slate that IS the slate being scored,
    recognised by player overlap (training slate_ids are results-file names, so they cannot be
    matched by id).  Returns (filtered_df, [dropped slate_ids])."""
    if df is None or not len(df) or not pool_names:
        return df, []
    pool_keys = {name_key(n) for n in pool_names}
    dropped = []
    for sid, g in df.groupby("slate_id"):
        keys = {name_key(n) for n in g["name"]}
        if not keys:
            continue
        inter = len(keys & pool_keys)
        if inter / len(keys) >= 0.8 and inter / max(1, len(pool_keys)) >= 0.5:
            dropped.append(sid)
    if dropped:
        log(f"  {label}: leave-one-slate-out, ignoring training slate(s) {dropped}")
        df = df[~df["slate_id"].isin(dropped)]
    return df, dropped


class GBOwnershipModel:
    """Gradient-boosted (sklearn HistGradientBoosting) ownership predictor."""

    _cache = {}

    def __init__(self, path=OWN_TRAIN_FILE, min_slates=3, full_trust_slates=25):
        self.path = path
        self.min_slates = int(min_slates)
        self.full_trust = max(1, int(full_trust_slates))
        self.exclude_pool_names = None   # set to leave the scored slate out of training

    def load(self):
        cols = ["slate_id", "name"] + OWN_FEATURES + ["own"]
        if not os.path.exists(self.path):
            return pd.DataFrame(columns=cols)
        return pd.read_csv(self.path)

    def n_slates(self):
        d = self.load()
        return int(d["slate_id"].nunique()) if len(d) else 0

    def save_slate(self, pool, drafted, slate_id, n_slots=9):
        if not drafted:
            return {"saved": 0, "reason": "no %Drafted data in results file"}

        players = pool.all_players()
        keys = [name_key(p.name) for p in players]
        matched = sum(1 for k in keys if k in drafted)
        if matched < max(10, 0.4 * len(players)):
            return {
                "saved": 0,
                "reason": f"only {matched}/{len(players)} pool players matched the results"
            }

        f = ownership_features(pool, n_slots)
        f.insert(0, "name", [p.name for p in players])
        f.insert(0, "slate_id", slate_id)
        f["own"] = [drafted.get(k, 0.0) for k in keys]

        old = self.load()
        if len(old):
            old = old[old["slate_id"] != slate_id]

        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        pd.concat([old, f], ignore_index=True).to_csv(self.path, index=False)
        return {"saved": len(f), "matched": matched, "unmatched": len(f) - matched}

    @staticmethod
    def _regressors():
        try:
            from sklearn.ensemble import HistGradientBoostingRegressor
        except ImportError:
            raise RuntimeError(
                "scikit-learn is required for the gradient-boosted ownership "
                "model:  pip install scikit-learn"
            )
        return [
            HistGradientBoostingRegressor(
                max_depth=d, learning_rate=0.05, max_iter=250,
                min_samples_leaf=leaf, l2_regularization=1.0,
                early_stopping=False, random_state=seed
            )
            for d, leaf, seed in ((3, 20, 1), (4, 25, 2), (5, 30, 3))
        ]

    def _fit(self, df):
        X = df[OWN_FEATURES].astype(float)
        y = np.log(np.clip(df["own"].astype(float).values, 0, None) + OWN_EPS)
        models = self._regressors()
        for m in models:
            m.fit(X, y)
        return models

    @staticmethod
    def _predict_log(models, X):
        return np.mean([m.predict(X.astype(float)) for m in models], axis=0)

    def _get_models(self, df):
        st = os.stat(self.path)
        key = (os.path.abspath(self.path), st.st_mtime, st.st_size,
               tuple(sorted(map(str, df["slate_id"].unique()))))
        if key not in GBOwnershipModel._cache:
            GBOwnershipModel._cache.clear()
            GBOwnershipModel._cache[key] = self._fit(df)
        return GBOwnershipModel._cache[key]

    def predict(self, pool, n_slots=9, log=print):
        df = self.load()
        if self.exclude_pool_names:
            df, _ = drop_matching_slates(df, self.exclude_pool_names, log, "GB ownership")
        n_sl = int(df["slate_id"].nunique()) if len(df) else 0
        if n_sl < self.min_slates:
            log(
                f"GB ownership: only {n_sl} training slate(s) "
                f"(need {self.min_slates}); using default ownership. "
                "Run backtests to build data."
            )
            return None

        models = self._get_models(df)
        X = ownership_features(pool, n_slots)
        gb_log = self._predict_log(models, X)

        w = min(1.0, n_sl / self.full_trust)
        pred_log = w * gb_log + (1 - w) * X["heur_log"].values
        own = np.clip(np.exp(pred_log) - OWN_EPS, 0.002, 0.65)

        # NEW: Bayesian positional shrinkage
        pos_means = {}
        for pos in ("PG", "SG", "SF", "PF", "C"):
            m = df[f"is_{pos.lower()}"] == 1
            if m.any():
                pos_means[pos] = df.loc[m, "own"].mean()
        overall_mean = df["own"].mean()

        k = 5.0 # Shrinkage constant
        w_shrink = n_sl / (n_sl + k)

        for i, p in enumerate(pool.all_players()):
            pos = p.positions[0] if p.positions else "SF"
            pm = pos_means.get(pos, overall_mean)
            own[i] = w_shrink * own[i] + (1 - w_shrink) * pm

        totals = df.groupby("slate_id")["own"].sum()
        total = float(np.clip(totals.mean(), 0.5 * n_slots, n_slots))
        own = own / own.sum() * total # Renormalize after shrinkage

        log(
            f"GB ownership: model trained on {n_sl} slate(s), "
            f"{len(df):,} player rows (model weight {w:.0%}, "
            f"expected pool total {total * 100:.0f}%)"
        )
        return own, total

    def cross_validate(self, max_slates=40):
        df = self.load()
        slates = list(df["slate_id"].unique()) if len(df) else []
        if len(slates) < 2:
            return (
                f"Ownership model: {len(slates)} slate(s) saved. Need at least 2 "
                "to cross-validate (aim for 25+). Run backtests or use "
                "'Add slate + results' to build data."
            )

        rows = []
        for sid in slates[-max_slates:]:
            tr = df[df["slate_id"] != sid]
            te = df[df["slate_id"] == sid]

            models = self._fit(tr)
            pred = np.clip(np.exp(self._predict_log(models, te[OWN_FEATURES])) - OWN_EPS, 0.002, None)
            heur = np.exp(te["heur_log"].values) - OWN_EPS

            true = te["own"].values.astype(float)
            tot = true.sum()
            pred = pred / pred.sum() * tot
            heur = heur / heur.sum() * tot

            hi = true >= 0.15
            rows.append({
                "slate": sid, "n": len(te),
                "gb_mae": np.abs(pred - true).mean() * 100,
                "def_mae": np.abs(heur - true).mean() * 100,
                "gb_hi": np.abs(pred - true)[hi].mean() * 100 if hi.any() else np.nan,
                "def_hi": np.abs(heur - true)[hi].mean() * 100 if hi.any() else np.nan,
                "gb_corr": np.corrcoef(pred, true)[0, 1],
                "def_corr": np.corrcoef(heur, true)[0, 1],
            })

        r = pd.DataFrame(rows)
        lines = [
            "=== OWNERSHIP MODEL: LEAVE-ONE-SLATE-OUT ===",
            f"Slates: {len(slates)}   Player rows: {len(df):,}",
            "",
            "                          GB model   Default",
            f"MAE, all players (pts)    {r.gb_mae.mean():8.2f}   {r.def_mae.mean():7.2f}",
            f"MAE, owned >=15% (pts)    {r.gb_hi.mean():8.2f}   {r.def_hi.mean():7.2f}",
            f"Correlation               {r.gb_corr.mean():8.3f}   {r.def_corr.mean():7.3f}",
            "",
        ]
        better = (r.gb_mae < r.def_mae).sum()
        lines.append(f"GB beats default on {better}/{len(r)} slates.")
        if len(slates) < 15:
            lines.append(
                "Note: under ~15 slates, results are noisy; the optimizer "
                "blends in the default estimate until the model has more data."
            )
        return "\n".join(lines)


# ==================================================
# SIMULATION ENGINE
# ==================================================

def estimate_minutes(projection):
    return float(38 * (1 - np.exp(-np.asarray(projection, dtype=float) / 18)))


@dataclass
class SimResult:
    sims: np.ndarray
    game_factor: np.ndarray
    starters: np.ndarray
    team_scores: np.ndarray
    game_totals: np.ndarray
    game_margins: np.ndarray
    overtime_flags: np.ndarray


def trim_upside(sims, proj, trim, knee=1.5):
    """Softly compress rare huge player outcomes. x = sims/proj; above `knee` the excess is scaled by (1-trim); then each
    player's mean is re-centred on his projection (so projections do not change). trim<=0 returns sims untouched."""
    if trim is None or trim <= 0:
        return sims
    f32 = np.float32
    proj = np.maximum(np.asarray(proj, dtype=f32), f32(1e-6))[None, :]
    x = sims / proj
    k = np.asarray(knee, dtype=f32)
    if k.ndim == 1:
        k = k[None, :]
    x = np.where(x > k, k + (x - k) * f32(1.0 - min(float(trim), 0.9)), x)
    out = x * proj
    out *= (proj / np.maximum(out.mean(0, keepdims=True), f32(1e-6)))
    return out.astype(f32)


@dataclass
class SimParams:
    pace_sd: float = 0.05
    shoot_sd: float = 0.035
    team_sd: float = 0.04
    sigma_e_scale: float = 1.0   # REVIEW: multiplies every player's game-to-game volatility (calibration_report.py recommends a value)
    margin_sd: float = 12.0
    blow_start: float = 9.0
    blow_span: float = 13.0
    starter_loss_win: float = 0.34
    starter_loss_lose: float = 0.28
    bench_gain_rot: float = 0.45
    bench_gain_deep: float = 0.15
    usage_sd: float = 0.06
    hot_rate: float = 0.08
    ot_rate: float = 0.06
    starter_sigma_m: float = 0.07
    bench_sigma_m: float = 0.20
    bust_rate: float = 0.04
    total_sd: float = 18.0
    sigma_m: float = 0.12  # NEW: required by nba_feed.py
    corr_game_mult: float = 1.0   # NEW (nov 29): multiplier on the shared game swing (set by correlation calibration)
    corr_team_mult: float = 1.0   # NEW (nov 29): multiplier on the shared team swing


def _corr_sig_e(P, sig_e, stat_weights, stat_corr, game_sd_player, team_sd):
    """Correlation calibration keeps each player's total log-variance: whatever variance the larger shared game/team swings
    add is taken out of the player's own swing (never below half of it)."""
    cg, ct = float(getattr(P, "corr_game_mult", 1.0)), float(getattr(P, "corr_team_mult", 1.0))
    if cg == 1.0 and ct == 1.0:
        return sig_e
    var_z = np.einsum("nk,kl,nl->n", stat_weights.astype(np.float64), stat_corr, stat_weights.astype(np.float64))
    dv = game_sd_player.astype(np.float64) ** 2 * (cg ** 2 - 1.0) + float(team_sd) ** 2 * (ct ** 2 - 1.0)
    new = np.sqrt(np.maximum(sig_e.astype(np.float64) ** 2 - dv / np.maximum(var_z, 1e-6), (0.5 * sig_e.astype(np.float64)) ** 2))
    return new.astype(sig_e.dtype)


def _run_sim_chunk(args):
    pool, seed, params, S = args
    rng = np.random.default_rng(seed)
    engine = SimulationEngine(pool, rng, params)
    return engine.run(S, log=lambda *a: None)

class SimulationEngine:

    def __init__(self, pool, rng, params=None):
        self.pool = pool
        self.rng = rng
        self.params = params or SimParams()

    def _pair_blocks(self):
        pool = self.pool
        excess = getattr(pool, "pair_excess", None) or {}
        if not excess:
            return []
        by_team = {}
        for (a, b), e in excess.items():
            by_team.setdefault(pool.team_idx[a], []).append((a, b, e))
        blocks = []
        for t, pairs in by_team.items():
            members = sorted({i for a, b, _ in pairs for i in (a, b)})
            pos = {m: k for k, m in enumerate(members)}
            R = np.eye(len(members))
            for a, b, e in pairs:
                R[pos[a], pos[b]] = R[pos[b], pos[a]] = e
            w, v = np.linalg.eigh(R)
            R = (v * np.maximum(w, 0.05)) @ v.T
            d = np.sqrt(np.diag(R))
            R = R / np.outer(d, d)
            blocks.append((np.array(members), np.linalg.cholesky(R)))
        return blocks

    def run(self, S, log=print, stop=None): # Add stop=None
        if stop and stop.is_set(): raise StopRequested()
        pool = self.pool
        rng = self.rng
        P = self.params
        f32 = np.float32

        players = pool.all_players()
        N = len(players)
        G = len(pool.game_teams)
        T = len(pool.team_names)

        proj = pool.array("projection")
        sal = pool.array("salary")
        g_idx = pool.game_idx
        t_idx = pool.team_idx

        base_min = np.array([
            p.minutes if p.minutes > 0 else estimate_minutes(p.projection)
            for p in players
        ])
        fpm = proj / np.maximum(base_min, 1)

        starters = np.zeros(N, dtype=bool)
        for t in range(T):
            members = np.where(t_idx == t)[0]
            top = members[np.argsort(-base_min[members])[:5]]
            starters[top] = True

        total_scale = (pool.game_total / 225.0)[None, :]
        game_mult = getattr(pool, "game_sd_mult", np.ones(G))
        team_blow = getattr(pool, "team_blow", np.ones(T))[t_idx][None, :]
        opp_var = getattr(pool, "opp_var", np.ones(N))

        game_sd = float(np.hypot(P.pace_sd, P.shoot_sd))
        z_game = rng.standard_normal((S, G), dtype=f32)
        game_factor = z_game * (game_sd * game_mult[None, :] * total_scale)
        total_dev = z_game * (P.total_sd * game_mult[None, :])
        team_eff = rng.standard_normal((S, T), dtype=f32) * P.team_sd

        margin_a = (
            pool.game_margin[None, :]
            + P.margin_sd * rng.standard_normal((S, G), dtype=f32)
        )
        blow = np.clip(
            (np.abs(margin_a) - P.blow_start) / P.blow_span, 0, 1
        ).astype(f32)

        ot = (rng.random((S, G)) < P.ot_rate).astype(f32)
        team_margin_by_game = margin_a[:, g_idx] * pool.team_sign[t_idx][None, :]
        winning = team_margin_by_game > 0

        b = blow[:, g_idx]
        starter_loss = np.where(winning, P.starter_loss_win, P.starter_loss_lose) * b * team_blow
        bench_gain = np.where(
            base_min >= 12, P.bench_gain_rot, P.bench_gain_deep
        )[None, :] * b * team_blow

        mult = np.where(starters[None, :], 1 - starter_loss, 1 + bench_gain)
        mult = mult * (1 + 0.10 * ot[:, g_idx])

        sig_m = np.array([
            p.sigma_m if p.sigma_m
            else (P.starter_sigma_m if starters[i] else P.bench_sigma_m)
            for i, p in enumerate(players)
        ], dtype=f32)
        mult = mult * np.exp(sig_m * rng.standard_normal((S, N), dtype=f32) - sig_m ** 2 / 2)

        hurt_p = np.clip(0.012 * np.array([p.hurt_rel for p in players]), 0.002, 0.08)
        hurt = rng.random((S, N)) < hurt_p[None, :]
        mult = mult * np.where(hurt, rng.uniform(0.15, 0.55, (S, N)), 1.0)
        minutes = np.clip(base_min[None, :] * mult, 0, 46)

        tier_e = np.select(
            [sal >= 10000, sal >= 8000, sal >= 6500, sal >= 5000],
            [0.20, 0.23, 0.26, 0.30],
            default=0.34,
        )
        # Use dynamic GARCH volatility if available, fallback to static sigma_e
        # Adjusted from 2.0 to 1.25. Since the NBA feed now provides REAL variance, 
        # 2.0 caused impossible 900+ point optimal lineups. 1.25 keeps the high GPP ceiling 
        # (400+ point lineups) without breaking the field simulation math.
        sig_e = np.array([
            getattr(p, 'dynamic_sigma_e', p.sigma_e) if getattr(p, 'dynamic_sigma_e', None) else (p.sigma_e if p.sigma_e else tier_e[i])
            for i, p in enumerate(players)
        ], dtype=f32) * np.sqrt(opp_var).astype(f32) * 1.25 * f32(getattr(P, 'sigma_e_scale', 1.0))

        # --- NEW: Gaussian Copula for Cross-Stat Correlations ---
        # Base correlation matrix for a generic NBA player (Pts, Reb, Ast, Stl, Blk)
        stat_corr = np.array([
            [1.0, 0.3, 0.2, 0.1, 0.1],  # Pts
            [0.3, 1.0, 0.1, 0.05, 0.05], # Reb
            [0.2, 0.1, 1.0, 0.15, 0.05], # Ast
            [0.1, 0.05, 0.15, 1.0, 0.1], # Stl
            [0.1, 0.05, 0.05, 0.1, 1.0], # Blk
        ])
        L_stat = np.linalg.cholesky(stat_corr)
        
        # Draw independent normals for the 5 stats: shape (S, N, 5)
        z_base = rng.standard_normal((S, N, 5), dtype=f32)
        # Correlate the stats
        z_corr = z_base @ L_stat.T.astype(f32)
        
        # Weight the correlated stats based on typical position shares
        # (PG, SG, SF, PF, C) -> (Pts, Reb, Ast, Stl, Blk)
        from pbp_engine import ARCH_SHARES
        stat_weights = np.array([
            ARCH_SHARES.get(p.positions[0] if p.positions else "SF", (0.55, 0.15, 0.15, 0.075, 0.075))
            for p in players
        ], dtype=f32) # Shape: (N, 5)
        
        # Combine into a single player-level multiplier
        z = np.einsum('snk,nk->sn', z_corr, stat_weights).astype(f32)
        
        # Apply teammate pair correlations as before
        for members, L in self._pair_blocks():
            z[:, members] = z[:, members] @ L.T.astype(f32)

        usage = rng.standard_normal((S, N), dtype=f32) * P.usage_sd
        w = base_min / base_min.sum()
        onehot = np.zeros((N, T), dtype=f32)
        onehot[np.arange(N), t_idx] = 1
        team_w = (w[:, None] * onehot).sum(0)
        team_mean = (usage * w[None, :]) @ onehot / np.maximum(team_w, 1e-9)
        usage = usage - team_mean[:, t_idx]

        hot_p = np.clip(P.hot_rate * np.array([p.boom_rel for p in players]), 0.005, 0.40)
        hot = (rng.random((S, N)) < hot_p[None, :]) * rng.uniform(0.10, 0.35, (S, N))

        bust_p = np.clip(P.bust_rate * np.array([p.bust_rel for p in players]), 0.0, 0.30)
        bust = (rng.random((S, N)) < bust_p[None, :]) * np.log(rng.uniform(0.25, 0.60, (S, N)))

        if float(getattr(P, "corr_game_mult", 1.0)) != 1.0 or float(getattr(P, "corr_team_mult", 1.0)) != 1.0:   # nov 29
            sig_e = _corr_sig_e(P, sig_e, stat_weights, stat_corr, game_sd * game_mult[g_idx] * total_scale[0, g_idx], P.team_sd)
            game_factor = game_factor * f32(getattr(P, "corr_game_mult", 1.0))
            team_eff = team_eff * f32(getattr(P, "corr_team_mult", 1.0))
        log_eff = (
            sig_e * z
            + game_factor[:, g_idx]
            + team_eff[:, t_idx]
            + usage
            + hot
            + bust
        )
        sims = minutes * fpm[None, :] * np.exp(log_eff)
        sims = np.maximum(sims, 0)
        sims *= (proj / np.maximum(sims.mean(0), 1e-6))[None, :]
        sims = sims.astype(f32)

        log(f"Simulated {S:,} slates x {N} players")

        team_scores = np.zeros((S, G, 2), dtype=f32)
        for g in range(G):
            vegas_total = pool.game_total[g] + total_dev[:, g]
            team_a = (vegas_total + margin_a[:, g]) / 2.0
            team_b = (vegas_total - margin_a[:, g]) / 2.0
            team_a += ot[:, g] * rng.uniform(6, 14, S)
            team_b += ot[:, g] * rng.uniform(6, 14, S)
            team_scores[:, g, 0] = team_a
            team_scores[:, g, 1] = team_b

        return SimResult(
            sims=sims.astype(f32),
            game_factor=game_factor.astype(f32),
            starters=starters,
            team_scores=team_scores.astype(f32),
            game_totals=(team_scores[:, :, 0] + team_scores[:, :, 1]).astype(f32),
            game_margins=(team_scores[:, :, 0] - team_scores[:, :, 1]).astype(f32),
            overtime_flags=ot.astype(bool),
        )

    def shape_freq(self, result):
        proj = self.pool.array("projection")[None, :]
        return (
            float((result.sims >= 1.5 * proj).mean()),
            float((result.sims <= 0.55 * proj).mean()),
        )

    def corr_pair(self, result):
        """(top-2 teammate corr, top-1 opponent corr) of the simulated fantasy points - same pairs as diagnostics()."""
        pool, sims = self.pool, result.sims
        t, g, proj = pool.team_idx, pool.game_idx, pool.array("projection")
        top = {}
        for ti in range(len(pool.team_names)):
            m = np.where(t == ti)[0]
            top[ti] = m[np.argsort(-proj[m])[:2]]
        tc = [np.corrcoef(sims[:, i[0]], sims[:, i[1]])[0, 1] for i in top.values() if len(i) == 2]
        oc = []
        for gi in range(len(pool.game_teams)):
            ms = [ti for ti in top if top[ti].size and g[top[ti][0]] == gi]
            if len(ms) == 2:
                oc.append(np.corrcoef(sims[:, top[ms[0]][0]], sims[:, top[ms[1]][0]])[0, 1])
        return (float(np.nanmean(tc)) if tc else np.nan, float(np.nanmean(oc)) if oc else np.nan)

    def diagnostics(self, result, empirical=None):
        pool = self.pool
        sims = result.sims
        t = pool.team_idx
        g = pool.game_idx
        proj = pool.array("projection")

        top_by_team = {}
        for ti in range(len(pool.team_names)):
            members = np.where(t == ti)[0]
            top_by_team[ti] = members[np.argsort(-proj[members])[:2]]

        team_c = []
        for ti, idx in top_by_team.items():
            if len(idx) == 2:
                team_c.append(np.corrcoef(sims[:, idx[0]], sims[:, idx[1]])[0, 1])

        opp_c = []
        for gi in range(len(pool.game_teams)):
            members = [ti for ti in range(len(pool.team_names))
                       if top_by_team[ti].size and g[top_by_team[ti][0]] == gi]
            if len(members) == 2:
                a = top_by_team[members[0]][0]
                b = top_by_team[members[1]][0]
                opp_c.append(np.corrcoef(sims[:, a], sims[:, b])[0, 1])

        cv = sims.std(0) / np.maximum(sims.mean(0), 1e-6)
        sal = pool.array("salary")
        lines = ["SIMULATION DIAGNOSTICS"]

        def row(label, sim_v, emp_v):
            tail = f"   (real NBA: {emp_v:+.3f})" if emp_v is not None and emp_v == emp_v else ""
            return f"  {label:42s} {sim_v:+.3f}{tail}"

        emp = empirical or {}
        lines.append(row("Top-2 teammate correlation", np.mean(team_c), emp.get("corr_team")))
        lines.append(row("Top-1 opponent correlation", np.mean(opp_c), emp.get("corr_opp")))

        boom, bust = self.shape_freq(result)
        lines.append(row("Big-game frequency (>=1.5x proj)", boom, emp.get("boom_league")).replace("+", " "))
        lines.append(row("Dud frequency (<=0.55x proj)", bust, emp.get("bust_league")).replace("+", " "))

        for lo, hi, label in [(9000, 99999, "$9k+"), (6500, 9000, "$6.5-9k"),
                              (5000, 6500, "$5-6.5k"), (0, 5000, "<$5k")]:
            m = (sal >= lo) & (sal < hi)
            if m.any():
                lines.append(f"  Coefficient of variation {label:8s}: {cv[m].mean():.2f}")

        return "\n".join(lines)

    def summarize_games(self, result):
        summaries = []
        for g, teams in enumerate(self.pool.game_teams):
            team_a = teams[0]
            team_b = teams[1] if len(teams) > 1 else "UNKNOWN"

            a_scores = result.team_scores[:, g, 0]
            b_scores = result.team_scores[:, g, 1]

            summaries.append({
                "game": f"{team_a} vs {team_b}",
                "team_a": team_a, "team_b": team_b,
                "avg_a_score": float(a_scores.mean()),
                "avg_b_score": float(b_scores.mean()),
                "avg_total": float((a_scores + b_scores).mean()),
                "avg_margin": float((a_scores - b_scores).mean()),
                "a_win_pct": float((a_scores > b_scores).mean()),
                "b_win_pct": float((b_scores > a_scores).mean()),
                "ot_pct": float(result.overtime_flags[:, g].mean()),
                "simulations": int(len(a_scores)),
            })
        return summaries


def lineup_scores(sims, idx, chunk=200):
    C = idx.shape[0]
    out = np.empty((C, sims.shape[0]), dtype=np.float32)
    for a in range(0, C, chunk):
        out[a:a + chunk] = sims[:, idx[a:a + chunk]].sum(axis=2).T
    return out

def _solve_optimal_single(args):
    model, pts, sal, players = args
    
    by_pos = {
        pos: np.array([i for i, p in enumerate(players) if pos in p.position_set])
        for pos in POS_ORDER
    }
    
    keep = set(np.argsort(-pts)[:30]) | set(np.argsort(-(pts / sal))[:30])
    for e in by_pos.values():
        if len(e):
            keep |= set(e[np.argsort(-pts[e])[:8]]) | set(e[np.argsort(-(pts[e] / sal[e]))[:8]])
    banned = [i for i in range(len(players)) if i not in keep]

    # Reading from model.settings lets auto_tune loosen these knobs to
    # keep its own runtime down without changing production behavior.
    lu = model.solve(
        pts, banned=banned,
        time_limit=model.settings.optimal_time_limit,
        mip_rel_gap=model.settings.optimal_mip_gap,
    )
    if lu is None:
        return None
    return lu, pts[lu].sum()

# ==================================================
# TOURNAMENT METRICS
# ==================================================

class OptimalLineups:
    """
    Optimal Lineup %: in each simulated slate, solve for the best possible
    lineup and count how often each player is in it.

    Also returns the actual lineups solved for (deduped). Each one is by
    construction optimal for one specific game script, which makes them
    extremely valuable as candidates in lottery mode — you get one lineup
    per script instead of 150 variations on the same objective shape.
    """

    def compute(self, pool, sims, settings, rng, n_sims, ui, stop=None):
        from dataclasses import replace

        model = LineupModel(pool, replace(
            settings, salary_floor=0, min_stack=0, max_per_team=len(settings.slots()),
            min_lineup_projection=0.0,
            min_stars=0, min_chalk_high=0, min_chalk_low=0, max_teams=0, min_player_projection=0.0,
            min_mid_players=0, max_lowown_players=9, max_punt_players=9, min_topvalue_players=0, min_popgame_players=0, min_popteam_players=0,
            max_highimp_players=9, min_blowout_players=0, min_own30_players=0, gap_below_best_max=0.0,
            **{_ok: 0 for _ok, _t, _s in _OWN_RULES}
        ))

        S, N = sims.shape
        sal = pool.array("salary")
        players = pool.all_players()

        pick = rng.choice(S, min(n_sims, S), replace=False)
        
        # PARALLEL UPGRADE: Solve optimal lineups simultaneously
        num_cores = max(1, (os.cpu_count() or 4) - 1)
        if num_cores <= 1 or len(pick) < 50:
            # Fallback to sequential if we lack cores or sims
            tasks = [(model, sims[s].astype(float), sal, players) for s in pick]
            results = [_solve_optimal_single(t) for t in tasks]
        else:
            ui.log(f"Computing {len(pick)} optimal lineups across {num_cores} cores...")
            tasks = [(model, sims[s].astype(float), sal, players) for s in pick]
            with Pool(processes=num_cores, initializer=_init_worker, initargs=(model,)) as p:
                # We use a wrapper to pass the specific sim data to the worker
                results = p.map(_solve_optimal_single, tasks)

        counts = np.zeros(N)
        scores = []
        seen_keys = set()
        optimal_lineups = []

        for res in results:
            if res is None:
                continue
            lu, score = res
            counts[lu] += 1
            scores.append(score)
            
            key = tuple(sorted(lu))
            if key not in seen_keys:
                seen_keys.add(key)
                optimal_lineups.append(list(lu))

        n = max(len(scores), 1)
        for i, p in enumerate(players):
            p.optimal_pct = float(counts[i] / n)

        return np.array(scores), optimal_lineups


class TournamentMetrics:

    @staticmethod
    def apply_player_metrics(pool, result, settings):
        sims = result.sims
        S = sims.shape[0]
        sal = pool.array("salary")

        ceil = np.percentile(sims, 95, axis=0)
        flr = np.percentile(sims, 10, axis=0)
        thresh = settings.gpp_value_multiple * sal / 1000
        gpp = (sims >= thresh[None, :]).mean(0)
        win = np.bincount(sims.argmax(1), minlength=sims.shape[1]) / S
        own = pool.array("ownership")

        for i, p in enumerate(pool.all_players()):
            p.ceiling = float(ceil[i])
            p.floor = float(flr[i])
            p.gpp_probability = float(gpp[i])
            p.win_probability = float(win[i])
            p.leverage = float(gpp[i] * 100 / max(own[i] * 100, 0.5))
            p.simulations = sims[:, i]


class PayoutTable:
    """Reads a text block of prize tiers (e.g. '1,1,350\n2,2,250') and maps ranks to payouts."""
    def __init__(self, text, entries, fee):
        self.entries = int(entries)
        self.fee = float(fee)
        if self.entries <= 0 or self.fee <= 0:
            raise ValueError("need the contest's total entries and the entry fee")

        self.rows = []
        for line in str(text).splitlines():
            line = line.strip()
            if not line: continue
            # Accept comma or space separated formats
            parts = line.replace(" ", ",").replace("\t", ",").split(",")
            parts = [p for p in parts if p]
            if len(parts) == 3:
                try:
                    a, b, p = int(parts[0]), int(parts[1]), float(parts[2])
                    self.rows.append((a, max(a, b), p))
                except ValueError:
                    pass
                    
        self.rows = sorted(list(set(self.rows)))
        if not self.rows:
            raise ValueError("No valid payout rows found in the text")

        prev = 0
        for a, b, p in self.rows:
            if a <= prev:
                raise ValueError(f"prize ranges overlap or repeat near rank {a}")
            prev = b

        self.ends = np.array([b for a, b, p in self.rows], dtype=float)
        self.starts = np.array([a for a, b, p in self.rows], dtype=float)
        self.mult = np.array([p / self.fee for a, b, p in self.rows], dtype=np.float32)

    def __call__(self, q):
        q = np.asarray(q, dtype=np.float64)
        rank = np.maximum(np.ceil(q * self.entries), 1.0)
        pos = np.searchsorted(self.ends, rank, side="left")
        out = np.zeros(q.shape, dtype=np.float32)
        ok = pos < len(self.ends)
        within = ok & (rank >= self.starts[np.minimum(pos, len(self.ends) - 1)])
        out[within] = self.mult[pos[within]]
        return out


class PayoutCurve:
    """
    Top-heavy GPP payout as a smooth function of finish percentile q
    (0 = first, 1 = last).

        payout(q) = min_cash * (1 + a * (cash_pct/q - 1)^b)   for q < cash_pct
        payout(q) = 0                                         for q >= cash_pct

    - At q = cash_pct: payout = min_cash (the min-cash cut line)
    - Just above the cut line: payout rises gently (~2.5x at half the cut)
    - In the top 1%: ~10x
    - In the top 0.1%: ~100x
    - Scaled so a random lineup returns (1 - rake).

    This replaces the previous pure power law (which underpaid min cash)
    and the two-piece version (which had a discontinuity cliff).
    """

    def __init__(self, cash_pct, min_cash, alpha, rake, cap=5000.0):
        self.cash_pct = cash_pct
        self.min_cash = min_cash
        self.alpha = alpha
        self.cap = cap

        # a controls how much payout rises in the mid-range; b controls how
        # steeply the tail ramps. alpha=0.9 (default) reproduces the rough
        # shape of a real 150-Max: mostly flat cash, steep tail.
        self.a = 0.40
        self.b = max(0.5, float(alpha))

        grid = (np.arange(200000) + 0.5) / 200000
        self.scale = (1 - rake) / max(self._raw(grid).mean(), 1e-9)

    def _raw(self, q):
        q = np.asarray(q, dtype=np.float64)
        pay = self.min_cash * (
            self.cash_pct / np.maximum(q, 1e-6)
        ) ** self.alpha
        return np.where(q <= self.cash_pct, np.minimum(pay, self.cap), 0.0)

    def __call__(self, q):
        return (self._raw(q) * self.scale).astype(np.float32)


# ==================================================
# FIELD GENERATOR + PORTFOLIO SIMULATOR
# ==================================================

def perturb_ownership(own, team_idx, sd, rng, cap=0.65):
    if sd <= 0:
        return own
    z = rng.standard_normal(len(own)) * sd
    z += rng.standard_normal(int(team_idx.max()) + 1)[team_idx] * sd * 0.5
    o = np.maximum(own * np.exp(z), 1e-4)
    o *= own.sum() / o.sum()
    return np.minimum(o, cap)

def _run_field_chunk(args):
    pool, settings, seed, F, own = args
    rng = np.random.default_rng(seed)
    gen = FieldGenerator()
    return gen.generate(pool, settings, rng, F, own, log=lambda *a: None)

class FieldGenerator:
    """Ownership-weighted synthetic contest field (salary / team legal).

    A real 150-Max field is not one homogeneous ownership distribution: it
    is a mix of construction archetypes. Some lineups are chalky 4-stacks;
    some are balanced 3-stacks around one star; some are contrarian. This
    generator models that by sampling a stack strength and a chalk
    temperature per lineup, then boosting teammate weights after each pick
    so that within a lineup, selections are correlated by team.
    """

    SPEND_TOL = 1500

    # Field archetype mix. Tune these if the simulated field feels too chalky
    # or too contrarian relative to the contests you actually play.
    # NEW: Updated probabilities based on real DFS contest field distributions
    STACK_CHOICES = (1.0, 1.5, 2.0, 2.5, 3.0)   # teammate weight multiplier
    STACK_PROBS   = (0.35, 0.30, 0.20, 0.10, 0.05)
    TEMP_RANGE    = (0.65, 1.55)            # <1 = chalkier, >1 = flatter

    def generate(self, pool, settings, rng, F, own=None, log=None, stop=None):

        players = pool.all_players()

        N = len(players)

        own = np.maximum(pool.array("ownership") if own is None else own, 1e-4)
        
        # NEW: Get projections to build a much stronger, realistic field
        proj = pool.array("projection")
        proj_w = np.maximum(proj / np.mean(proj), 0.1)

        sal = pool.array("salary")

        team = pool.team_idx

        T = len(pool.team_names)

        teammates = [np.where(team == t)[0] for t in range(T)]

        slots = settings.slots()

        ns = len(slots)

        order = sorted(range(ns), key=lambda i: len(slots[i][1]))

        elig = [
            np.array([bool(p.position_set & slots[si][1]) for p in players])
            for si in range(ns)
        ]

        min_sal = sal.min()

        out = np.empty((F, ns), dtype=np.int32)

        f = 0

        tries = 0

        stack_choices = np.array(self.STACK_CHOICES, dtype=float)

        stack_probs = np.array(self.STACK_PROBS, dtype=float)

        stack_hist = Counter()   # for the diagnostic log

        while f < F and tries < F * 30:
            if stop and stop.is_set(): raise StopRequested()

            tries += 1

            used = np.zeros(N, dtype=bool)

            tcount = np.zeros(T, dtype=int)

            remaining = settings.salary_cap

            row = [-1] * ns

            ok = True

            stack_mult = float(rng.choice(stack_choices, p=stack_probs))
            temp = float(rng.uniform(*self.TEMP_RANGE))
            # NEW: Mix ownership and projection so the field isn't completely weak
            # Increased the projection exponent from 2.5 to 3.5 to make the field draft high-ceiling players
            lineup_w = (own ** (1.0 / temp)) * (proj_w ** 3.5)

            for k, si in enumerate(order):

                left = ns - k - 1

                mask = (
                    elig[si] & ~used
                    & (tcount[team] < settings.max_per_team)
                    & (sal <= remaining - left * min_sal)
                )

                if left == 0:
                    mask &= sal >= remaining - self.SPEND_TOL

                if not mask.any():
                    ok = False
                    break

                w = np.where(mask, lineup_w, 0.0)

                i = rng.choice(N, p=w / w.sum())

                row[si] = i

                used[i] = True

                tcount[team[i]] += 1

                remaining -= sal[i]

                if stack_mult > 1.0 and tcount[team[i]] < settings.max_per_team:
                    lineup_w[teammates[team[i]]] *= stack_mult

            if ok:
                out[f] = row
                f += 1
                stack_hist[int(tcount.max())] += 1

        if f < F:
            out = out[:f]

        if log is not None and stack_hist:

            tot = sum(stack_hist.values())

            log(
                f"Field: {tot:,} lineups | stack mix "
                + ", ".join(
                    f"{k}-stack {stack_hist[k] / tot:.0%}"
                    for k in sorted(stack_hist)
                )
            )

        return out


# ---- realistic field model: fitted to real contests (see field_model.py /
# field_calibration.py). Falls back to the generator above if the module is missing.
_ORIGINAL_FIELD_GENERATOR = FieldGenerator

try:
    import field_model as _field_model
    FieldGenerator = _field_model.make_generator(FieldGenerator)
except Exception as _e:
    print(f"(realistic field model not loaded: {_e})")


class PortfolioSimulator:

    def __init__(self, sims, fields, curve):
        if isinstance(fields, np.ndarray):
            fields = [fields]

        K = len(fields)
        S = sims.shape[0]
        self.F = min(len(f) for f in fields)
        self.field_sorted = np.empty((S, self.F), dtype=np.float32)

        for k, f in enumerate(fields):
            if len(f) > self.F:   # 12/4: scenario fields can differ in size (legacy sampler can come back short) - keep F
                f = f[np.linspace(0, len(f) - 1, self.F).round().astype(np.int64)]   # evenly spaced, so the copy below fits
            sub = np.arange(k, S, K)
            # Memory-safe chunking for large fields
            chunk_size = 2000
            for i in range(0, len(f), chunk_size):
                chunk = f[i:i + chunk_size]
                scores = lineup_scores(sims[sub], chunk)
                self.field_sorted[sub, i:i + len(chunk)] = np.sort(scores.T, axis=1)

        self.curve = curve

    def finish_pct(self, cand_scores):
        C, S = cand_scores.shape
        ahead = np.empty((C, S), dtype=np.int32)
        ties = np.empty((C, S), dtype=np.int32)
        # Identical scores TIE: the prize for the tied places is split, so a
        # candidate that equals k field lineups sits k/2 places lower, not first.
        # (Real fields: ~25% of entries are clones of popular lineups.)
        for s in range(S):
            fs = self.field_sorted[s]
            cs = cand_scores[:, s]
            hi = np.searchsorted(fs, cs + 1e-3, side="right")
            lo = np.searchsorted(fs, cs - 1e-3, side="left")
            ahead[:, s] = self.F - hi
            ties[:, s] = hi - lo
        return ((ahead + 0.5 + 0.5 * ties) / (self.F + 1)).astype(np.float32)

    def payouts(self, q):
        return self.curve(q)


# ==================================================
# LINEUP OPTIMIZER (MILP)
# ==================================================

# NEW: the six projected-ownership count rules: (setting, projected-ownership threshold, salary side of own_split).
# The thresholds are cumulative: a player projected 35% owned counts toward the 10%, 20% and 30% rules.
_OWN_RULES = (
    ("min_own10_low", 0.10, "low"), ("min_own20_low", 0.20, "low"), ("min_own30_low", 0.30, "low"),
    ("min_own10_high", 0.10, "high"), ("min_own20_high", 0.20, "high"), ("min_own30_high", 0.30, "high"),
)


def _own_rule_hit(p, thr, side, split):
    """True when a player counts toward an ownership rule (projected ownership at or over thr, on that side of split)."""
    if p.ownership < thr - 1e-9:
        return False
    return p.salary < split if side == "low" else p.salary >= split


_LINEUP_RULE_NAMES = {
    "min_stars": "Min $9K+ Players",
    "min_chalk_high": "Min Chalk Players $8K+",
    "min_chalk_low": "Min Chalk Players under $8K",
    "max_teams": "Max Teams Used",
    "min_player_projection": "Min Player Proj in a Lineup",
    "min_own10_low": "Min 10%+ Owned Players under $7K",
    "min_own20_low": "Min 20%+ Owned Players under $7K",
    "min_own30_low": "Min 30%+ Owned Players under $7K",
    "min_own10_high": "Min 10%+ Owned Players $7K+",
    "min_own20_high": "Min 20%+ Owned Players $7K+",
    "min_own30_high": "Min 30%+ Owned Players $7K+",
    "min_mid_players": "Min $6K-8K Players in a Lineup",
    "max_lowown_players": "Max Players under 5% Owned in a Lineup",
    "max_punt_players": "Max Punts ($4,500 or less) in a Lineup",
    "min_topvalue_players": "Min Top-10 Value Plays in a Lineup",
    "min_popgame_players": "Min Players from the Most Popular Game",
    "min_popteam_players": "Min Players from the Most Popular Team",
    "gap_below_best_max": "Gap Band below the Best Possible Lineup",
    "max_highimp_players": "Max Players from Above-Average Implied Teams",
    "min_blowout_players": "Min Players from 10+ Spread Games",
    "min_own30_players": "Min Players Projected 30%+ Owned",
}
_MAX_RULES = ("max_lowown_players", "max_highimp_players", "max_punt_players")
PUNT_SALARY = 4500.0      # dec 1: a punt = priced $4,500 or less (same as experiments/rules_backtest.py PUNT_MAX)


def _is_punt(p):
    return float(p.salary) <= PUNT_SALARY

TOPVALUE_N = 10            # how many of the slate's best projected values count as "top value plays"
TOPVALUE_MIN_PROJ = 15.0   # only players projected at least this much can be a top value play


def _topvalue_names(players):
    """Names of the slate's TOPVALUE_N best projected values (projected pts per $1,000 of salary) among players
    projected TOPVALUE_MIN_PROJ+. Pre-slate projection only, same definition as experiments/value_shape.py."""
    el = [p for p in players if p.projection >= TOPVALUE_MIN_PROJ and p.salary > 0]
    el.sort(key=lambda p: -(p.projection / (p.salary / 1000.0)))
    return frozenset(p.name for p in el[:TOPVALUE_N])


def _game_key(p):
    """A player's game as the pair of teams (team + opponent); team alone if the opponent is unknown."""
    opp = str(getattr(p, "opponent", "") or "")
    return tuple(sorted((str(p.team), opp))) if opp else (str(p.team),)


def _popgame_names(players):
    """Names of the players in the slate's most popular game = the game with the highest summed PROJECTED ownership
    (pre-slate; same definition as experiments/idea_lift.py / stepwise_lift.py)."""
    tot = {}
    for p in players:
        k = _game_key(p); tot[k] = tot.get(k, 0.0) + float(p.ownership or 0.0)
    if not tot:
        return frozenset()
    best = max(tot, key=tot.get)
    return frozenset(p.name for p in players if _game_key(p) == best)


def _popteam_names(players):
    """Names of the players on the slate's most popular team = the team with the highest summed PROJECTED ownership
    (pre-slate; same definition as experiments/rules_backtest.py 'popteam', setup PT2)."""
    tot = {}
    for p in players:
        tot[p.team] = tot.get(p.team, 0.0) + float(p.ownership or 0.0)
    if not tot:
        return frozenset()
    best = max(tot, key=tot.get)
    return frozenset(p.name for p in players if p.team == best)


def _highimp_names(players):
    """Players on teams whose Vegas implied total ((game total - spread) / 2, pre-slate) is above the slate's team average."""
    tm = {}
    for p in players:
        if getattr(p, "total", None) is not None and getattr(p, "spread", None) is not None:
            tm.setdefault(p.team, []).append((float(p.total) - float(p.spread)) / 2.0)
    if len(tm) < 2:
        return frozenset()
    ti = {t: float(np.mean(v)) for t, v in tm.items()}
    avg = float(np.mean(list(ti.values())))
    return frozenset(p.name for p in players if ti.get(p.team, -1e9) > avg)


def _blowout_names(players):
    """Players in games with a Vegas spread of 10+ points (pre-slate)."""
    return frozenset(p.name for p in players if getattr(p, "spread", None) is not None and abs(float(p.spread)) >= 10.0)


def _is_mid(p):
    """$6K-8K the same way avg_targets counts it: priced over $6,000 and under $8,000."""
    return 6000.0 < p.salary < 8000.0


def _is_lowown(p):
    """Under 5% projected ownership, the same way avg_targets counts it."""
    return p.ownership < 0.05


def _rule_on(R, k):
    """Is lineup rule k active in _active_rules() output R? Max-type rules are off at the roster size (9), not at 0."""
    if k in _MAX_RULES:
        return R[k] < R.get("ns", 9)
    return bool(R[k])


def _best_lineup_projection(players, settings):
    """dec 5 (GB24): tonight's best possible lineup projection - one eligible player per slot, each player once, salary
    cap, Max per team; no salary floor or other rules (same as experiments/rules_backtest._best_projection, the luck
    ladder's OPT). NaN if it cannot be solved."""
    try:
        from scipy.optimize import milp as _milp, LinearConstraint as _LC, Bounds as _Bd
        from scipy.sparse import coo_matrix as _coo
    except Exception:
        return float("nan")
    slots = settings.slots()
    pairs = [(i, si) for i, p in enumerate(players) for si, (_, elig) in enumerate(slots) if p.position_set & elig]
    if not pairs:
        return float("nan")
    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0
    for si in range(len(slots)):                   # each slot exactly one eligible player
        for k, (i, s_) in enumerate(pairs):
            if s_ == si:
                rows.append(r); cols.append(k); vals.append(1.0)
        lo.append(1); hi.append(1); r += 1
    byp, byt = {}, {}
    for k, (i, _) in enumerate(pairs):
        byp.setdefault(i, []).append(k)
        byt.setdefault(players[i].team, []).append(k)
    for ks in byp.values():                         # each player at most once
        for k in ks:
            rows.append(r); cols.append(k); vals.append(1.0)
        lo.append(0); hi.append(1); r += 1
    for k, (i, _) in enumerate(pairs):              # salary cap
        rows.append(r); cols.append(k); vals.append(float(players[i].salary))
    lo.append(0); hi.append(float(getattr(settings, "salary_cap", 60000) or 60000)); r += 1
    mpt = int(getattr(settings, "max_per_team", 4) or 4)
    for ks in byt.values():                         # max per team
        for k in ks:
            rows.append(r); cols.append(k); vals.append(1.0)
        lo.append(0); hi.append(mpt); r += 1
    A = _coo((vals, (rows, cols)), shape=(r, len(pairs))).tocsr()
    c = -np.array([float(players[i].projection) for i, _ in pairs])
    try:
        res = _milp(c, constraints=_LC(A, np.array(lo, float), np.array(hi, float)), integrality=np.ones(len(pairs)),
                    bounds=_Bd(np.zeros(len(pairs)), np.ones(len(pairs))), options={"time_limit": 20.0})
    except Exception:
        return float("nan")
    return float(-res.fun) if (res.success and res.x is not None) else float("nan")


def _active_rules(pool, settings):
    """The optional lineup rules as they apply to THIS slate (cached on the pool). A rule the pool cannot satisfy is
    switched off for the run and listed in ["notes"], so a rule that cannot be met never empties the build."""
    ns = len(settings.slots())
    mpt = max(1, int(getattr(settings, "max_per_team", 4) or 4))
    cfg = {
        "min_stars": int(getattr(settings, "min_stars", 0) or 0),
        "min_chalk_high": int(getattr(settings, "min_chalk_high", 0) or 0),
        "min_chalk_low": int(getattr(settings, "min_chalk_low", 0) or 0),
        "max_teams": int(getattr(settings, "max_teams", 0) or 0),
        "min_player_projection": float(getattr(settings, "min_player_projection", 0.0) or 0.0),
        "star_salary": float(getattr(settings, "star_salary", 9000) or 9000),
        "chalk_own": float(getattr(settings, "chalk_own", 0.30) or 0.30),
        "chalk_split": float(getattr(settings, "chalk_split", 8000) or 8000),
        "min_mid_players": int(getattr(settings, "min_mid_players", 0) or 0),
        "max_lowown_players": int(9 if getattr(settings, "max_lowown_players", 9) is None else getattr(settings, "max_lowown_players", 9)),
        "max_punt_players": int(9 if getattr(settings, "max_punt_players", 9) is None else getattr(settings, "max_punt_players", 9)),
        "min_topvalue_players": int(getattr(settings, "min_topvalue_players", 0) or 0),
        "min_popgame_players": int(getattr(settings, "min_popgame_players", 0) or 0),
        "min_popteam_players": int(getattr(settings, "min_popteam_players", 0) or 0),
        "max_highimp_players": int(9 if getattr(settings, "max_highimp_players", 9) is None else getattr(settings, "max_highimp_players", 9)),
        "min_blowout_players": int(getattr(settings, "min_blowout_players", 0) or 0),
        "min_own30_players": int(getattr(settings, "min_own30_players", 0) or 0),
        "gap_below_best_min": float(getattr(settings, "gap_below_best_min", 0.0) or 0.0),
        "gap_below_best_max": float(getattr(settings, "gap_below_best_max", 0.0) or 0.0),
    }
    for _ok, _t, _s in _OWN_RULES:
        cfg[_ok] = int(getattr(settings, _ok, 0) or 0)
    cfg["own_split"] = float(getattr(settings, "own_split", 7000) or 7000)
    players = pool.all_players()
    key = (tuple(sorted(cfg.items())), len(players), ns, mpt,
           round(sum(p.ownership for p in players), 6), round(sum(p.projection for p in players), 4),
           round(sum(p.salary for p in players), 2))
    cache = getattr(pool, "_lineup_rule_cache", None)
    if cache is None:
        cache = {}
        try:
            pool._lineup_rule_cache = cache
        except Exception:
            pass
    if key in cache:
        return cache[key]
    eff = dict(cfg)
    notes = []
    floor = cfg["min_player_projection"]
    usable = [p for p in players if not (floor > 0.0 and p.projection < floor)]
    if floor > 0.0 and len(usable) < ns:
        notes.append(f"Min Player Proj in a Lineup {floor:.1f} skipped: only {len(usable)} players in this slate project that high")
        eff["min_player_projection"] = 0.0
        usable = list(players)
    n_star = sum(1 for p in usable if p.salary >= cfg["star_salary"])
    n_hi = sum(1 for p in usable if p.salary >= cfg["chalk_split"] and p.ownership >= cfg["chalk_own"])
    n_lo = sum(1 for p in usable if p.salary < cfg["chalk_split"] and p.ownership >= cfg["chalk_own"])
    for k, have, what in (
            ("min_stars", n_star, f"players priced ${cfg['star_salary']:.0f}+"),
            ("min_chalk_high", n_hi, f"players priced ${cfg['chalk_split']:.0f}+ and projected {100 * cfg['chalk_own']:.0f}%+ owned"),
            ("min_chalk_low", n_lo, f"players priced under ${cfg['chalk_split']:.0f} and projected {100 * cfg['chalk_own']:.0f}%+ owned")):
        need = cfg[k]
        if need > 0 and (have < need or need > ns):
            eff[k] = 0
            notes.append(f"{_LINEUP_RULE_NAMES[k]} {need} skipped: this slate has only {have} {what}")
    for _ok, _thr, _side in _OWN_RULES:
        need = cfg[_ok]
        if need > 0:
            have = sum(1 for p in usable if _own_rule_hit(p, _thr, _side, cfg["own_split"]))
            if have < need or need > ns:
                eff[_ok] = 0
                notes.append(f"{_LINEUP_RULE_NAMES[_ok]} {need} skipped: this slate has only {have} players projected "
                             f"{100 * _thr:.0f}%+ owned and priced {'under' if _side == 'low' else 'at or over'} ${cfg['own_split']:.0f}")
    if cfg["max_teams"] > 0:
        fewest = -(-ns // mpt)
        if cfg["max_teams"] < fewest:
            eff["max_teams"] = 0
            notes.append(f"Max Teams Used {cfg['max_teams']} skipped: with Max per team {mpt} a lineup needs at least {fewest} teams")
    need = cfg["min_mid_players"]
    if need > 0:
        have = sum(1 for p in usable if _is_mid(p))
        if have < need or need > ns:
            eff["min_mid_players"] = 0
            notes.append(f"{_LINEUP_RULE_NAMES['min_mid_players']} {need} skipped: this slate has only {have} players priced over $6,000 and under $8,000")
    cap_low = cfg["max_lowown_players"]
    if cap_low < ns:
        other = sum(1 for p in usable if not _is_lowown(p))
        if cap_low < 0 or other < ns - cap_low:
            eff["max_lowown_players"] = ns
            notes.append(f"{_LINEUP_RULE_NAMES['max_lowown_players']} {cap_low} skipped: only {other} players in this slate project 5%+ owned")
    cap_punt = cfg["max_punt_players"]
    if cap_punt < ns:
        other = sum(1 for p in usable if not _is_punt(p))
        if cap_punt < 0 or other < ns - cap_punt:
            eff["max_punt_players"] = ns
            notes.append(f"{_LINEUP_RULE_NAMES['max_punt_players']} {cap_punt} skipped: only {other} players in this slate are priced over $4,500")
    eff["topvalue_names"] = _topvalue_names(players)
    need = cfg["min_topvalue_players"]
    if need > 0:
        have = len(eff["topvalue_names"])
        if have < need or need > ns:
            eff["min_topvalue_players"] = 0
            notes.append(f"{_LINEUP_RULE_NAMES['min_topvalue_players']} {need} skipped: this slate has only {have} players projected {TOPVALUE_MIN_PROJ:.0f}+")
    eff["popgame_names"] = _popgame_names(players)
    need = cfg["min_popgame_players"]
    if need > 0:
        have = sum(1 for p in usable if p.name in eff["popgame_names"])
        if have < need or need > min(ns, 2 * mpt):
            eff["min_popgame_players"] = 0
            notes.append(f"{_LINEUP_RULE_NAMES['min_popgame_players']} {need} skipped: the most popular game has only {have} usable players")
    eff["popteam_names"] = _popteam_names(players)
    need = cfg["min_popteam_players"]
    if need > 0:
        have = sum(1 for p in usable if p.name in eff["popteam_names"])
        if have < need or need > min(ns, mpt):
            eff["min_popteam_players"] = 0
            notes.append(f"{_LINEUP_RULE_NAMES['min_popteam_players']} {need} skipped: the most popular team has only {have} usable players "
                         f"(or Max per team {mpt} is lower)")
    eff["highimp_names"] = _highimp_names(players)
    cap_hi = cfg["max_highimp_players"]
    if cap_hi < ns:
        other = sum(1 for p in usable if p.name not in eff["highimp_names"])
        if not eff["highimp_names"] or cap_hi < 0 or other < ns - cap_hi:
            eff["max_highimp_players"] = ns
            notes.append(f"{_LINEUP_RULE_NAMES['max_highimp_players']} {cap_hi} skipped: no Vegas implied totals in the slate, or too few other players")
    eff["blowout_names"] = _blowout_names(players)
    need = cfg["min_blowout_players"]
    if need > 0:
        have = sum(1 for p in usable if p.name in eff["blowout_names"])
        if have < need:
            eff["min_blowout_players"] = 0
            notes.append(f"{_LINEUP_RULE_NAMES['min_blowout_players']} {need} skipped: no game tonight has a 10+ point spread")
    need = cfg["min_own30_players"]
    if need > 0:
        have = sum(1 for p in usable if p.ownership >= 0.30)
        if have < need or need > ns:
            eff["min_own30_players"] = 0
            notes.append(f"{_LINEUP_RULE_NAMES['min_own30_players']} {need} skipped: only {have} players projected 30%+ owned")
    eff["best_lineup_proj"] = None                     # dec 5 (GB24): gap band vs tonight's best possible lineup
    gmax, gmin = cfg["gap_below_best_max"], cfg["gap_below_best_min"]
    if gmax > 0:
        if gmin < 0 or gmin >= gmax:
            eff["gap_below_best_max"] = 0.0
            notes.append(f"{_LINEUP_RULE_NAMES['gap_below_best_max']} {gmin:g}-{gmax:g} skipped: the minimum must be 0 or more and below the maximum")
        else:
            best = _best_lineup_projection(players, settings)
            if not np.isfinite(best):
                eff["gap_below_best_max"] = 0.0
                notes.append(f"{_LINEUP_RULE_NAMES['gap_below_best_max']} skipped: the best possible lineup could not be solved")
            else:
                eff["best_lineup_proj"] = float(best)
    eff["ns"] = ns
    eff["notes"] = notes
    cache[key] = eff
    return eff


class LineupModel:
    """
    One lineup MILP, built once, re-solved with a new objective each time.
    """

    def __init__(self, pool, settings):
        self.pool = pool
        self.settings = settings
        self.slots = settings.slots()
        print(f"[LineupModel] cap={settings.use_lineup_own_cap} max={settings.max_lineup_ownership} min={settings.min_lineup_ownership}")

        players = pool.all_players()
        N = len(players)
        ns = len(self.slots)

        pairs = [
            (i, si)
            for i, p in enumerate(players)
            for si, (_, elig) in enumerate(self.slots)
            if p.position_set & elig
        ]
        self.pairs = pairs
        n = len(pairs)
        T = len(pool.team_names)
        use_stack = settings.min_stack > 0
        _R = _active_rules(pool, settings)
        use_teams = _R["max_teams"] > 0
        nvars = n + (T if use_stack else 0) + (T if use_teams else 0)

        self.n = n
        self.nvars = nvars
        self.pair_player = np.array([p for p, _ in pairs])
        sal = pool.array("salary")

        rows, cols, vals, lo, hi = [], [], [], [], []
        r = 0

        by_slot = [[] for _ in range(ns)]
        by_player = [[] for _ in range(N)]
        for k, (i, si) in enumerate(pairs):
            by_slot[si].append(k)
            by_player[i].append(k)

        for si in range(ns):
            for k in by_slot[si]:
                rows.append(r); cols.append(k); vals.append(1)
            lo.append(1); hi.append(1); r += 1

        self.player_row0 = r
        for i in range(N):
            for k in by_player[i]:
                rows.append(r); cols.append(k); vals.append(1)
            lo.append(0); hi.append(1); r += 1

        for a in range(ns):
            for b in range(a + 1, ns):
                if self.slots[a][1] == self.slots[b][1]:
                    for k in by_slot[b]:
                        rows.append(r); cols.append(k); vals.append(pairs[k][0] + 1)
                    for k in by_slot[a]:
                        rows.append(r); cols.append(k); vals.append(-(pairs[k][0] + 1))
                    lo.append(1); hi.append(np.inf); r += 1

        for k, (i, _) in enumerate(pairs):
            rows.append(r); cols.append(k); vals.append(sal[i] / 100.0)
        lo.append(settings.salary_floor / 100.0); hi.append(settings.salary_cap / 100.0); r += 1

        team_pairs = [[] for _ in range(T)]
        for k, (i, _) in enumerate(pairs):
            team_pairs[pool.team_idx[i]].append(k)

        for t in range(T):
            for k in team_pairs[t]:
                rows.append(r); cols.append(k); vals.append(1)
            lo.append(0); hi.append(settings.max_per_team); r += 1

        # NEW: Lineup-level ownership constraint (The "New Engine")
        if getattr(settings, "use_lineup_own_cap", False):
            for k, (i, _) in enumerate(pairs):
                rows.append(r); cols.append(k); vals.append(players[i].ownership)
            lo.append(0); hi.append(settings.max_lineup_ownership); r += 1

        # NEW: Minimum Lineup Ownership (Force Chalk)
        min_own = getattr(settings, "min_lineup_ownership", 0.0)
        if min_own > 0.0:
            for k, (i, _) in enumerate(pairs):
                rows.append(r); cols.append(k); vals.append(players[i].ownership)
            lo.append(min_own); hi.append(np.inf); r += 1

        # NEW: Minimum lineup projected score (0 = off): the 9 players' projections must add up to this much
        min_proj = float(getattr(settings, "min_lineup_projection", 0.0) or 0.0)
        if min_proj > 0.0:
            for k, (i, _) in enumerate(pairs):
                rows.append(r); cols.append(k); vals.append(players[i].projection)
            lo.append(min_proj); hi.append(np.inf); r += 1

        # dec 5 (GB24): every lineup's projection between (best possible lineup - max) and (best - min)
        if _R.get("gap_below_best_max", 0) > 0 and _R.get("best_lineup_proj") is not None:
            for k, (i, _) in enumerate(pairs):
                rows.append(r); cols.append(k); vals.append(players[i].projection)
            lo.append(_R["best_lineup_proj"] - _R["gap_below_best_max"]); hi.append(_R["best_lineup_proj"] - _R["gap_below_best_min"]); r += 1

        # NEW: optional lineup rules (all off by default; see _active_rules)
        if _R["min_player_projection"] > 0.0:
            _low = [k for k, (i, _) in enumerate(pairs) if players[i].projection < _R["min_player_projection"]]
            if _low:
                for k in _low:
                    rows.append(r); cols.append(k); vals.append(1)
                lo.append(0); hi.append(0); r += 1
        for _rk, _test in (
                ("min_stars", lambda p: p.salary >= _R["star_salary"]),
                ("min_chalk_high", lambda p: p.salary >= _R["chalk_split"] and p.ownership >= _R["chalk_own"]),
                ("min_chalk_low", lambda p: p.salary < _R["chalk_split"] and p.ownership >= _R["chalk_own"])):
            if _R[_rk] > 0:
                for k, (i, _) in enumerate(pairs):
                    if _test(players[i]):
                        rows.append(r); cols.append(k); vals.append(1)
                lo.append(_R[_rk]); hi.append(np.inf); r += 1
        for _ok, _thr, _side in _OWN_RULES:
            if _R[_ok] > 0:
                for k, (i, _) in enumerate(pairs):
                    if _own_rule_hit(players[i], _thr, _side, _R["own_split"]):
                        rows.append(r); cols.append(k); vals.append(1)
                lo.append(_R[_ok]); hi.append(np.inf); r += 1
        if _R["min_mid_players"] > 0:
            for k, (i, _) in enumerate(pairs):
                if _is_mid(players[i]):
                    rows.append(r); cols.append(k); vals.append(1)
            lo.append(_R["min_mid_players"]); hi.append(np.inf); r += 1
        if _R["min_topvalue_players"] > 0:
            _tvn = _R["topvalue_names"]
            for k, (i, _) in enumerate(pairs):
                if players[i].name in _tvn:
                    rows.append(r); cols.append(k); vals.append(1)
            lo.append(_R["min_topvalue_players"]); hi.append(np.inf); r += 1
        if _R.get("min_popgame_players", 0) > 0:
            _pgn = _R["popgame_names"]
            for k, (i, _) in enumerate(pairs):
                if players[i].name in _pgn:
                    rows.append(r); cols.append(k); vals.append(1)
            lo.append(_R["min_popgame_players"]); hi.append(np.inf); r += 1
        if _R.get("min_popteam_players", 0) > 0:
            _ptn = _R["popteam_names"]
            for k, (i, _) in enumerate(pairs):
                if players[i].name in _ptn:
                    rows.append(r); cols.append(k); vals.append(1)
            lo.append(_R["min_popteam_players"]); hi.append(np.inf); r += 1
        if _R.get("min_blowout_players", 0) > 0:
            for k, (i, _) in enumerate(pairs):
                if players[i].name in _R["blowout_names"]:
                    rows.append(r); cols.append(k); vals.append(1)
            lo.append(_R["min_blowout_players"]); hi.append(np.inf); r += 1
        if _R.get("min_own30_players", 0) > 0:
            for k, (i, _) in enumerate(pairs):
                if players[i].ownership >= 0.30:
                    rows.append(r); cols.append(k); vals.append(1)
            lo.append(_R["min_own30_players"]); hi.append(np.inf); r += 1
        if _R.get("max_highimp_players", ns) < ns:
            _hi = [k for k, (i, _) in enumerate(pairs) if players[i].name in _R["highimp_names"]]
            if _hi:
                for k in _hi:
                    rows.append(r); cols.append(k); vals.append(1)
                lo.append(0); hi.append(_R["max_highimp_players"]); r += 1
        if _R["max_lowown_players"] < ns:
            _lw = [k for k, (i, _) in enumerate(pairs) if _is_lowown(players[i])]
            if _lw:
                for k in _lw:
                    rows.append(r); cols.append(k); vals.append(1)
                lo.append(0); hi.append(_R["max_lowown_players"]); r += 1
        if _R.get("max_punt_players", ns) < ns:                                   # dec 1: punt cap (0 = no punts)
            _pu = [k for k, (i, _) in enumerate(pairs) if _is_punt(players[i])]
            if _pu:
                for k in _pu:
                    rows.append(r); cols.append(k); vals.append(1)
                lo.append(0); hi.append(_R["max_punt_players"]); r += 1

        # NEW: Limit the number of low-projection players
        max_under_14 = getattr(settings, "max_under_14_proj", 99)
        under_14_pairs = [k for k, (i, _) in enumerate(pairs) if players[i].projection < 14.0]
        
        if max_under_14 < ns and under_14_pairs:
            for k in under_14_pairs:
                rows.append(r); cols.append(k); vals.append(1)
            lo.append(0); hi.append(max_under_14); r += 1

        if use_stack:
            for t in range(T):
                for k in team_pairs[t]:
                    rows.append(r); cols.append(k); vals.append(1)
                rows.append(r); cols.append(n + t); vals.append(-settings.min_stack)
                lo.append(0); hi.append(np.inf); r += 1
            for t in range(T):
                rows.append(r); cols.append(n + t); vals.append(1)
            lo.append(1); hi.append(np.inf); r += 1

        if use_teams:
            _tv0 = n + (T if use_stack else 0)
            for t in range(T):
                for k in team_pairs[t]:
                    rows.append(r); cols.append(k); vals.append(1)
                rows.append(r); cols.append(_tv0 + t); vals.append(-float(ns))
                lo.append(-np.inf); hi.append(0); r += 1
            for t in range(T):
                rows.append(r); cols.append(_tv0 + t); vals.append(1)
            lo.append(0); hi.append(_R["max_teams"]); r += 1

        self.A = coo_matrix(
            (vals, (rows, cols)), shape=(r, nvars)
        ).tocsr() if HAVE_HIGHS else _csr_fallback(rows, cols, vals, r, nvars)

        self.lo = np.array(lo, dtype=float)
        self.hi = np.array(hi, dtype=float)

    # FIX: time_limit and mip_rel_gap are now per-call parameters, so
    # CandidateGenerator can use a loose solve (1s, 5% gap) and final portfolio
    # selection a tight one (5s, 1% gap). Without this, a single infeasible
    # candidate could burn the full 5s proving infeasibility.
    def solve(self, obj, banned=(), locked=(),
              time_limit=5.0, mip_rel_gap=0.01):
        lo = self.lo.copy()
        hi = self.hi.copy()

        for i in banned:
            hi[self.player_row0 + i] = 0
        for i in locked:
            lo[self.player_row0 + i] = 1

        c = np.zeros(self.nvars)
        c[:self.n] = -obj[self.pair_player]
        
        # NEW: Late Swap Flexibility
        # Penalize early-game players in FLEX slots (G/F, F/C, UTIL) so they are
        # pushed into strict positional slots (PG, SG, SF, PF, C) instead.
        # This leaves late-game players available for swaps if news breaks.
        for k, (i, si) in enumerate(self.pairs):
            slot_name = self.slots[si][0]
            if slot_name in ("G/F", "F/C", "UTIL"):
                p = self.pool.all_players()[i]
                start_hour = getattr(p, 'start_hour', 0)
                if start_hour > 0:
                    # A player starting at 7pm (hour 19) gets a penalty, 10pm gets none.
                    penalty = max(0.0, (19 - start_hour) / 10.0) * 0.10
                    c[k] += abs(c[k]) * penalty

        x = (
            self._solve_highs(c, lo, hi, time_limit, mip_rel_gap)
            if HAVE_HIGHS else self._solve_pulp(c, lo, hi)
        )
        if x is None:
            return None

        lineup = [-1] * len(self.slots)
        for k in np.where(x[:self.n] > 0.5)[0]:
            i, si = self.pairs[k]
            lineup[si] = i
        return lineup if min(lineup) >= 0 else None

    def _solve_highs(self, c, lo, hi, time_limit, mip_rel_gap):
        res = milp(
            c=c,
            constraints=LinearConstraint(self.A, lo, hi),
            integrality=np.ones(self.nvars),
            bounds=Bounds(0, 1),
            options={"time_limit": time_limit, "mip_rel_gap": mip_rel_gap},
        )
        return res.x if res.x is not None else None

    def _solve_pulp(self, c, lo, hi):
        if not HAVE_PULP:
            raise RuntimeError("Install scipy (preferred) or pulp: pip install scipy")
        prob = pulp.LpProblem("lineup", pulp.LpMinimize)
        xs = [pulp.LpVariable(f"x{k}", cat="Binary") for k in range(self.nvars)]
        prob += pulp.lpSum(c[k] * xs[k] for k in range(self.nvars) if c[k] != 0)

        A = self.A
        for r in range(A.shape[0]):
            sl = slice(A.indptr[r], A.indptr[r + 1])
            expr = pulp.lpSum(
                float(v) * xs[j] for j, v in zip(A.indices[sl], A.data[sl])
            )
            if lo[r] == hi[r]:
                prob += expr == lo[r]
            else:
                if lo[r] > -np.inf:
                    prob += expr >= lo[r]
                if hi[r] < np.inf:
                    prob += expr <= hi[r]

        prob.solve(pulp.PULP_CBC_CMD(msg=False))
        if pulp.LpStatus[prob.status] != "Optimal":
            return None
        return np.array([v.varValue or 0 for v in xs])


def _csr_fallback(rows, cols, vals, r, nvars):
    from collections import namedtuple
    M = namedtuple("M", "indptr indices data shape")
    order = sorted(range(len(rows)), key=lambda k: (rows[k], cols[k]))
    indptr = [0] * (r + 1)
    for k in order:
        indptr[rows[k] + 1] += 1
    for k in range(r):
        indptr[k + 1] += indptr[k]
    return M(
        np.asarray(indptr, dtype=np.int64),
        np.asarray([cols[k] for k in order], dtype=np.int64),
        np.asarray([vals[k] for k in order], dtype=np.float64),
        (r, nvars),
    )

_GLOBAL_MODEL = None
def _init_worker(model):
    global _GLOBAL_MODEL
    _GLOBAL_MODEL = model

def _solve_single_candidate(args):
    obj, banned, locked, time_limit, mip_rel_gap = args
    return _GLOBAL_MODEL.solve(obj, banned, locked, time_limit=time_limit, mip_rel_gap=mip_rel_gap)

class CandidateGenerator:

    def __init__(self, pool, settings, sim, rng, model):
        self.pool = pool
        self.s = settings
        self.sim = sim
        self.rng = rng
        self.model = model
        
        # NEW: Variance & Covariance pre-computation
        N = len(pool)
        # 1. Variance (Ceiling) Bonus
        # We use the coefficient of variation (std dev / mean) to find boom/bust players.
        sim_std = sim.sims.std(axis=0)
        sim_mean = sim.sims.mean(axis=0) + 1e-6
        var_ratio = sim_std / sim_mean
        # Normalize to a 0-1 scale
        self.var_bonus = (var_ratio - var_ratio.min()) / (var_ratio.max() - var_ratio.min() + 1e-6)
        
        # 2. Covariance (Stacking) Bonus
        # We use the pair_excess learned from nba_feed to find players who
        # historically correlate strongly with their teammates.
        self.corr_bonus = np.zeros(N)
        if hasattr(pool, 'pair_excess') and pool.pair_excess:
            for (i, j), excess in pool.pair_excess.items():
                if excess > 0:
                    self.corr_bonus[i] += excess
                    self.corr_bonus[j] += excess
            # Normalize to a 0-1 scale
            if self.corr_bonus.max() > 0:
                self.corr_bonus = self.corr_bonus / self.corr_bonus.max()

    def _scenario_objective(self):
        rng = self.rng
        sims = self.sim.sims
        S, N = sims.shape
        G = self.sim.game_factor.shape[1]
        r = rng.random()

        if r < 0.55:
            g = rng.integers(G)
            gf = self.sim.game_factor[:, g]
            sub = np.where(gf >= np.percentile(gf, 70))[0]
        elif r < 0.85:
            gp = self.pool.array("gpp_probability") + self.pool.array("optimal_pct") + 1e-4
            i = rng.choice(N, p=gp / gp.sum())
            col = sims[:, i]
            sub = np.where(col >= np.percentile(col, 90))[0]
        else:
            sub = np.arange(S)

        if len(sub) > 400:
            sub = rng.choice(sub, 400, replace=False)
        return sims[sub].mean(0)

    def generate(self, n_target, existing_keys, ui, stop, seed_usage=None):
        s = self.s
        rng = self.rng
        players = self.pool.all_players()
        N = len(players)
        own = self.pool.array("ownership")
        chalk = own / own.max()
        
        usage = seed_usage.copy() if seed_usage is not None else np.zeros(N)
        # REVIEW: carried-over usage counts lineups chosen in earlier rounds, so
        # the denominator must include them (it used only this round's cands).
        n_seed_lineups = (float(seed_usage.sum()) / max(len(s.slots()), 1)
                          if seed_usage is not None else 0.0)
        mins = np.array([p.min_exposure for p in players])
        keys = set(existing_keys)
        cands = []
        rejected = 0
        attempts = 0
        locked_infeasible = 0

        # NEW: We start a single worker pool for the entire generation process.
        # This avoids the overhead of starting/stopping the pool on every loop.
        num_cores = max(1, (os.cpu_count() or 4) - 1)
        
        with Pool(processes=num_cores, initializer=_init_worker, initargs=(self.model,)) as pool:
            while len(cands) < n_target and attempts < n_target * 4:
                if stop.is_set():
                    break
                
                # 1. Build a batch of tasks (we do 50 at a time to keep the usage penalty accurate)
                batch_tasks = []
                batch_size = min(50, (n_target - len(cands)) * 2)
                
                for _ in range(batch_size):
                    if attempts >= n_target * 4: break
                    attempts += 1

                    obj = self._scenario_objective()
                    obj = obj * (1 - s.leverage * chalk)
                    
                    upside_mult = 1.0 + (s.gpp_variance_weight * self.var_bonus) + (s.gpp_corr_weight * self.corr_bonus)
                    obj = obj * upside_mult

                    top_k = np.argsort(-obj)[:25]
                    top_noise = np.ones(N)
                    top_noise[top_k] = rng.uniform(0.60, 1.40, len(top_k))
                    obj = obj * top_noise
                    obj = obj * (1 + s.randomness * rng.standard_normal(N))

                    current_pct = usage / max(len(cands) + n_seed_lineups, 1.0)
                    max_pct = np.array([
                        (p.max_exposure if p.max_exposure is not None else s.max_exposure)
                        for p in players
                    ])
                    
                    threshold = max_pct * 0.80
                    over = current_pct > threshold
                    penalty = np.ones(N)
                    penalty[over] = np.maximum(
                        0.01, 
                        1.0 - (current_pct[over] - threshold[over]) / (max_pct[over] - threshold[over] + 1e-4)
                    )
                    obj = obj * penalty

                    banned = set()
                    locked = set(
                        np.where((mins > 0) & (rng.random(N) < mins))[0].tolist()
                    )
                    
                    batch_tasks.append((obj, banned, locked, s.candidate_time_limit, s.candidate_mip_gap))

                if not batch_tasks:
                    break

                # 2. Solve the batch in parallel across all cores
                results = pool.map(_solve_single_candidate, batch_tasks)

                # 3. Process the results and update the usage tracker
                for lineup in results:
                    if lineup is None:
                        rejected += 1
                        continue

                    key = tuple(sorted(lineup))
                    if key in keys:
                        rejected += 1
                        continue

                    keys.add(key)
                    cands.append({"slots": lineup, "key": key})
                    usage[list(key)] += 1

                    if len(cands) % 25 == 0:
                        ui.update_progress(len(cands), n_target)

        return cands, rejected


# ==================================================
# PORTFOLIO SELECTION
# ==================================================

class PortfolioBuilder:

    def select(self, P, member, n, settings, pool, weights=None, log=None):
        C, S = P.shape
        N = member.shape[1]
        players = pool.all_players()

        max_cnt = np.array([
            int(math.floor(
                (p.max_exposure if p.max_exposure is not None
                 else settings.max_exposure) * n + 1e-9
            ))
            for p in players
        ])
        min_cnt = np.array([
            int(math.ceil(p.min_exposure * n - 1e-9)) for p in players
        ])

        counts = np.zeros(N, dtype=int)
        best = np.zeros(S, dtype=np.float32)
        mean_pay = P.mean(1)
        member_int = member.astype(np.int32)

        mode = getattr(settings, "contest_objective", "ev")
        requested_mode = mode
        top05_thresh = None
        top4_thresh = None   
        top1_thresh = None   
        
        if mode in ("lottery_top4", "lottery_top1", "lottery_top05"):
            try:
                entries_f = float(getattr(settings, "contest_entries", 0) or 0)
                if entries_f <= 0:
                    raise ValueError("no contest_entries")
                target_pct = float(getattr(settings, "hybrid_lottery_pct", 0.05))
                target_q = target_pct
                if (getattr(settings, "payout_tiers_text", "")
                        and getattr(settings, "entry_fee", 0.0)):
                    t = PayoutTable(settings.payout_tiers_text, settings.contest_entries, settings.entry_fee)
                    v4 = float(t(np.array([4.0 / entries_f]))[0])
                    v1 = float(t(np.array([1.0 / entries_f]))[0])
                    v05 = float(t(np.array([target_q]))[0])
                    if v4 > 0: top4_thresh = v4
                    if v1 > 0: top1_thresh = v1
                    if v05 > 0: top05_thresh = v05
                elif (getattr(settings, "payout_file", "")
                        and getattr(settings, "entry_fee", 0.0)):
                    from payouts import PayoutTable as ExtPayoutTable
                    t = ExtPayoutTable.from_file(
                        settings.payout_file,
                        settings.contest_entries,
                        settings.entry_fee,
                    )
                    v4 = float(t(np.array([4.0 / entries_f]))[0])
                    v1 = float(t(np.array([1.0 / entries_f]))[0])
                    v05 = float(t(np.array([target_q]))[0])
                    if v4 > 0: top4_thresh = v4
                    if v1 > 0: top1_thresh = v1
                    if v05 > 0: top05_thresh = v05
            except Exception:
                pass
            if top4_thresh is None or top1_thresh is None:
                mode = "ev"
            if mode == "lottery_top05" and top05_thresh is None:
                mode = "ev"
            if mode != requested_mode and log:
                log(f"Objective '{requested_mode}' needs contest entries + entry fee + a prize "
                    f"table; falling back to EV for this selection.")

        if mode == "lottery_top4":
            boost = mean_pay.max() * 0.05 if min_cnt.any() else 0.0
            def gain(c):
                new_cov = (P[c] >= top4_thresh) & (best < top4_thresh)
                g = float(new_cov.mean()) + 0.02 * float(mean_pay[c])
                if boost:
                    g += boost * np.count_nonzero(member[c] & (counts < min_cnt))
                return float(g * (1.0 if weights is None else weights[c]))

        elif mode == "lottery_top1":
            boost = mean_pay.max() * 0.05 if min_cnt.any() else 0.0
            def gain(c):
                new_cov = (P[c] >= top1_thresh) & (best < top1_thresh)
                g = float(new_cov.mean()) + 0.02 * float(mean_pay[c])
                if boost:
                    g += boost * np.count_nonzero(member[c] & (counts < min_cnt))
                return float(g * (1.0 if weights is None else weights[c]))

        elif mode == "lottery_top05":
            boost = mean_pay.max() * 0.05 if min_cnt.any() else 0.0
            def gain(c):
                new_cov = (P[c] >= top05_thresh) & (best < top05_thresh)
                g = float(new_cov.mean()) + 0.02 * float(mean_pay[c])
                if boost:
                    g += boost * np.count_nonzero(member[c] & (counts < min_cnt))
                return float(g * (1.0 if weights is None else weights[c]))

        else:  # "ev" 
            ev_w = max(0.0, float(getattr(settings, "portfolio_ev_weight", 0.15)))
            boost = mean_pay.max() * 0.3 if min_cnt.any() else 0.0
            def gain(c):
                g = np.maximum(P[c] - best, 0).mean() + ev_w * mean_pay[c]
                if boost:
                    g += boost * np.count_nonzero(member[c] & (counts < min_cnt))
                return float(g * (1.0 if weights is None else weights[c]))

        # =====================================================================
        # NEW: Lazy Greedy (CELF) Submodular Selection
        # We store (neg_gain, candidate_index, version). 
        # Gains are submodular (they only decrease as we add lineups). 
        # We only recompute a candidate's gain if it reaches the top of the 
        # heap and its version is stale.
        # =====================================================================
        heap = []
        for c in range(C):
            g = gain(c)
            heap.append((-g, c, 0))
        heapq.heapify(heap)

        sel = []
        sel_member = np.zeros((n, N), dtype=np.int32)
        version = 0

        while heap and len(sel) < n:
            neg_g, c, v = heapq.heappop(heap)
            m = member[c]

            # Check hard constraints immediately so we don't waste time recomputing
            if np.any(counts[m] + 1 > max_cnt[m]):
                continue
            if sel and (sel_member[:len(sel)] @ member_int[c]).max() > settings.max_overlap:
                continue

            if v < version:
                # Gain is stale. Recompute and push back.
                g = gain(c)
                heapq.heappush(heap, (-g, c, version))
                continue

            # If we reach here, v == version. This candidate's gain is up to date
            # and it is the absolute best available candidate that passes constraints.
            sel_member[len(sel)] = member_int[c]
            sel.append(c)
            counts[m] += 1
            best = np.maximum(best, P[c])
            version += 1

        return sel


# ==================================================
# VALIDATOR
# ==================================================

class Validator:

    def validate_lineup(self, pool, slot_idx, settings):
        errors = []
        players = pool.all_players()
        slots = settings.slots()

        if len(slot_idx) != len(slots) or len(set(slot_idx)) != len(slots):
            return ["wrong number of unique players"]

        for (slot, elig), i in zip(slots, slot_idx):
            if not (players[i].position_set & elig):
                errors.append(f"{players[i].name} not eligible for {slot}")

        sal = sum(players[i].salary for i in slot_idx)
        if sal > settings.salary_cap:
            errors.append(f"salary {sal:.0f} over cap")
        if sal < settings.salary_floor:
            errors.append(f"salary {sal:.0f} under floor")

        tc = Counter(players[i].team for i in slot_idx)
        if max(tc.values()) > settings.max_per_team:
            errors.append("too many players from one team")
        if settings.min_stack and max(tc.values()) < settings.min_stack:
            errors.append("minimum stack not met")

        _mp = float(getattr(settings, "min_lineup_projection", 0.0) or 0.0)
        if _mp > 0.0:
            _tot = sum(players[i].projection for i in slot_idx)
            if _tot + 1e-4 < _mp:
                errors.append(f"projected score {_tot:.1f} under the {_mp:.1f} minimum")

        _R = _active_rules(pool, settings)
        _pl = [players[i] for i in slot_idx]
        if _R["min_player_projection"] > 0.0 and min(p.projection for p in _pl) + 1e-4 < _R["min_player_projection"]:
            errors.append(f"a player projects under the {_R['min_player_projection']:.1f} per-player minimum")
        if _R["min_stars"] > 0 and sum(1 for p in _pl if p.salary >= _R["star_salary"]) < _R["min_stars"]:
            errors.append(f"fewer than {_R['min_stars']} players priced ${_R['star_salary']:.0f}+")
        if _R["min_chalk_high"] > 0 and sum(1 for p in _pl if p.salary >= _R["chalk_split"]
                                            and p.ownership >= _R["chalk_own"]) < _R["min_chalk_high"]:
            errors.append(f"fewer than {_R['min_chalk_high']} chalk players priced ${_R['chalk_split']:.0f}+")
        if _R["min_chalk_low"] > 0 and sum(1 for p in _pl if p.salary < _R["chalk_split"]
                                           and p.ownership >= _R["chalk_own"]) < _R["min_chalk_low"]:
            errors.append(f"fewer than {_R['min_chalk_low']} chalk players priced under ${_R['chalk_split']:.0f}")
        for _ok, _thr, _side in _OWN_RULES:
            if _R[_ok] > 0 and sum(1 for p in _pl if _own_rule_hit(p, _thr, _side, _R["own_split"])) < _R[_ok]:
                errors.append(f"fewer than {_R[_ok]} players projected {100 * _thr:.0f}%+ owned and priced "
                              f"{'under' if _side == 'low' else 'at or over'} ${_R['own_split']:.0f}")
        if _R["max_teams"] > 0 and len({p.team for p in _pl}) > _R["max_teams"]:
            errors.append(f"more than {_R['max_teams']} teams used")
        if _R["min_mid_players"] > 0 and sum(1 for p in _pl if _is_mid(p)) < _R["min_mid_players"]:
            errors.append(f"fewer than {_R['min_mid_players']} players priced over $6,000 and under $8,000")
        if _R["max_lowown_players"] < len(_pl) and sum(1 for p in _pl if _is_lowown(p)) > _R["max_lowown_players"]:
            errors.append(f"more than {_R['max_lowown_players']} players projected under 5% owned")
        if _R.get("max_punt_players", 9) < len(_pl) and sum(1 for p in _pl if _is_punt(p)) > _R["max_punt_players"]:
            errors.append(f"more than {_R['max_punt_players']} punts (priced $4,500 or less)")
        if _R["min_topvalue_players"] > 0 and sum(1 for p in _pl if p.name in _R["topvalue_names"]) < _R["min_topvalue_players"]:
            errors.append(f"fewer than {_R['min_topvalue_players']} of the slate's top-{TOPVALUE_N} projected value plays")
        if _R.get("min_popgame_players", 0) > 0 and sum(1 for p in _pl if p.name in _R["popgame_names"]) < _R["min_popgame_players"]:
            errors.append(f"fewer than {_R['min_popgame_players']} players from the most popular game")
        if _R.get("min_popteam_players", 0) > 0 and sum(1 for p in _pl if p.name in _R["popteam_names"]) < _R["min_popteam_players"]:
            errors.append(f"fewer than {_R['min_popteam_players']} players from the most popular team")
        if _R.get("min_blowout_players", 0) > 0 and sum(1 for p in _pl if p.name in _R["blowout_names"]) < _R["min_blowout_players"]:
            errors.append(f"fewer than {_R['min_blowout_players']} players from 10+ spread games")
        if _R.get("min_own30_players", 0) > 0 and sum(1 for p in _pl if p.ownership >= 0.30) < _R["min_own30_players"]:
            errors.append(f"fewer than {_R['min_own30_players']} players projected 30%+ owned")
        if _R.get("gap_below_best_max", 0) > 0 and _R.get("best_lineup_proj") is not None:     # dec 5 (GB24)
            _tp = sum(p.projection for p in _pl)
            _blo, _bhi = _R["best_lineup_proj"] - _R["gap_below_best_max"], _R["best_lineup_proj"] - _R["gap_below_best_min"]
            if _tp < _blo - 1e-4 or _tp > _bhi + 1e-4:
                errors.append(f"projected score {_tp:.1f} outside the gap band {_blo:.1f}-{_bhi:.1f}")
        if _R.get("max_highimp_players", 9) < len(_pl) and sum(1 for p in _pl if p.name in _R["highimp_names"]) > _R["max_highimp_players"]:
            errors.append(f"more than {_R['max_highimp_players']} players from above-average implied teams")

        return errors

    def validate_portfolio(self, pool, lineups, settings, id_map=None):
        report = {"errors": [], "warnings": []}
        players = pool.all_players()
        n = len(lineups)
        seen = set()

        for k, lu in enumerate(lineups):
            for e in self.validate_lineup(pool, lu, settings):
                report["errors"].append(f"Lineup {k + 1}: {e}")
            key = tuple(sorted(lu))
            if key in seen:
                report["errors"].append(f"Lineup {k + 1}: duplicate")
            seen.add(key)

            if id_map is not None:
                for i in lu:
                    if normalize_name(players[i].name) not in id_map \
                            and not players[i].player_id:
                        report["errors"].append(
                            f"Lineup {k + 1}: no FanDuel id for {players[i].name}"
                        )

        sets = [set(lu) for lu in lineups]
        worst = 0
        for a in range(n):
            for b in range(a + 1, n):
                worst = max(worst, len(sets[a] & sets[b]))

        if worst > settings.max_overlap:
            report["errors"].append(
                f"max overlap {worst} exceeds limit {settings.max_overlap}"
            )

        counts = Counter(i for lu in lineups for i in lu)
        for i, c in counts.items():
            p = players[i]
            cap = p.max_exposure if p.max_exposure is not None else settings.max_exposure
            # NEW: 0.5% tolerance for floating-point rounding in hybrid mode
            if n and c / n > cap + 0.01:
                report["errors"].append(
                    f"{p.name} exposure {c / n:.0%} over cap {cap:.0%}"
                )

        for p in players:
            if p.min_exposure > 0 and n and counts.get(p.idx, 0) / n + 1e-9 < p.min_exposure:
                report["warnings"].append(
                    f"{p.name} below min exposure "
                    f"({counts.get(p.idx, 0) / n:.0%} < {p.min_exposure:.0%})"
                )

        report["max_overlap"] = worst

        # NEW: if many errors are "no FanDuel id", collapse them into one
        # actionable hint so the user isn't drowning in 100+ identical messages.
        if report["errors"]:
            id_errors = [e for e in report["errors"] if "no FanDuel id" in e]
            if len(id_errors) > 5:
                other = [e for e in report["errors"] if "no FanDuel id" not in e]
                hint = (
                    f"=== TEMPLATE MISMATCH ({len(id_errors)} lineups affected) === "
                    f"Your template doesn't cover this slate's player pool. "
                    f"Download the current slate's player list from FanDuel and "
                    f"use 'Find Template in PC Downloads' to sync it. "
                    f"Common cause: using a previous day's player list."
                )
                report["errors"] = other + [hint]
        return report


# ==================================================
# CONTEST LEARNING
# ==================================================

class ContestLearningEngine:

    LEGACY_FILE = "contest_learning.csv"

    def __init__(self, contest_type="150-Max"):
        slug = re.sub(r"[^a-z0-9]+", "_", str(contest_type).lower()).strip("_")
        self.DB_FILE = f"contest_learning_{slug}.csv"
        if (
            contest_type == "150-Max"
            and not os.path.exists(self.DB_FILE)
            and os.path.exists(self.LEGACY_FILE)
        ):
            self.DB_FILE = self.LEGACY_FILE

    def save_profile(self, profile):
        exists = os.path.exists(self.DB_FILE)
        with open(self.DB_FILE, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if not exists:
                w.writerow([
                    "slate_id", "salary_used", "ownership_sum",
                    "stud_count", "value_count", "max_team_stack",
                    "avg_game_total", "lineup_score",
                ])
            w.writerow([
                profile.slate_id, profile.salary_used, profile.ownership_sum,
                profile.stud_count, profile.value_count, profile.max_team_stack,
                profile.avg_game_total, profile.lineup_score,
            ])

    def load_profiles(self):
        if not os.path.exists(self.DB_FILE):
            return pd.DataFrame()
        return pd.read_csv(self.DB_FILE)

    def summarize(self):
        df = self.load_profiles()
        if len(df) == 0:
            return None
        return {
            "contests": df["slate_id"].nunique(),
            "avg_salary": df["salary_used"].mean(),
            "salary_std": max(df["salary_used"].std(), 1),
            "avg_ownership": df["ownership_sum"].mean(),
            "ownership_std": max(df["ownership_sum"].std(), 1),
            "avg_studs": df["stud_count"].mean(),
            "avg_values": df["value_count"].mean(),
            "studs_std": max(df["stud_count"].std(), 0.5),
            "avg_stack": df["max_team_stack"].mean(),
            "stack_std": max(df["max_team_stack"].std(), 0.5),
            "avg_game_total": df["avg_game_total"].mean(),
            "game_total_std": max(df["avg_game_total"].std(), 1),
        }

    def remove_slate(self, slate_id):
        if not os.path.exists(self.DB_FILE):
            return
        df = pd.read_csv(self.DB_FILE)
        if "slate_id" not in df.columns:
            return
        df = df[df["slate_id"] != slate_id]
        df.to_csv(self.DB_FILE, index=False)


class ConstructionScorer:

    def __init__(self, contest_type="150-Max"):
        self.hist = ContestLearningEngine(contest_type).summarize()

    def score(self, salary_used, ownership_sum, stud_count,
              max_team_stack, avg_game_total):
        if not self.hist:
            return 50.0

        def z(value, avg, sd):
            return abs(value - avg) / max(sd, 1e-9)

        salary_score = np.exp(-0.5 * z(salary_used, self.hist["avg_salary"], self.hist["salary_std"]))
        ownership_score = np.exp(-0.5 * z(ownership_sum, self.hist["avg_ownership"], self.hist["ownership_std"]))
        stud_score = np.exp(-0.5 * z(stud_count, self.hist["avg_studs"], self.hist["studs_std"]))
        stack_score = np.exp(-0.5 * z(max_team_stack, self.hist["avg_stack"], self.hist["stack_std"]))
        game_score = np.exp(-0.5 * z(avg_game_total, self.hist["avg_game_total"], self.hist["game_total_std"]))

        total = (salary_score + ownership_score + stud_score
                 + stack_score + game_score) / 5
        return round(total * 100, 2)


def construction_features(pool, lu):
    players = pool.all_players()
    teams = Counter(players[i].team for i in lu)
    totals = [players[i].total for i in lu if players[i].total]
    return dict(
        salary_used=float(sum(players[i].salary for i in lu)),
        ownership_sum=float(sum(players[i].ownership for i in lu) * 100),
        stud_count=sum(1 for i in lu if players[i].salary >= 9000),
        max_team_stack=max(teams.values()),
        avg_game_total=float(np.mean(totals)) if totals else 0.0,
    )


# ==================================================
# CALIBRATION (backtest)
# ==================================================

_NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def name_key(name):
    s = re.sub(r"\s*\([^)]*\)\s*$", "", str(name))
    s = "".join(
        c for c in unicodedata.normalize("NFKD", s)
        if not unicodedata.combining(c)
    ).lower()
    s = re.sub(r"[.'’`]", "", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return " ".join(t for t in s.split() if t not in _NAME_SUFFIXES)


class _NewsBypassed(Exception):
    """Raised inside the news block when a backtest bypasses the live feed."""


def alias_template_ids(pool, id_map, log=print):
    """REVIEW: match pool players to template rows whose names differ only by
    punctuation, Jr./III suffixes or accents ("PJ Washington" vs "P.J.
    Washington"). Only unambiguous matches are aliased. Without this those
    players were silently dropped from the pool."""
    by_key = {}
    for nm in id_map:
        by_key.setdefault(name_key(nm), []).append(nm)
    added = []
    for pl in pool:
        nm = normalize_name(pl.name)
        if nm in id_map:
            continue
        cand = by_key.get(name_key(pl.name), [])
        if len(cand) == 1:
            id_map[nm] = id_map[cand[0]]
            added.append(f"{pl.name} -> {cand[0]}")
    if added:
        log(f"Template name aliases ({len(added)}): " + "; ".join(added[:10])
            + (" ..." if len(added) > 10 else ""))
    return added


# FIX: added 'dnp' column so DNPs are not silently dropped. Old CSVs
# without this column are upgraded on load.
CALIBRATION_COLS = [
    "slate_id", "name", "salary", "minutes", "projection", "actual", "pit", "dnp",
]


def calibration_rows(pool, actual_by_name, slate_id):
    """
    For every pool player with a simulated distribution and a real score,
    return the PIT (probability integral transform). DNPs are included with
    PIT=0 and dnp=1 so the report can show the full picture.

    Returns (DataFrame, info dict).
    """
    actual = {}
    for k, v in actual_by_name.items():
        v = pd.to_numeric(v, errors="coerce")
        if pd.notna(k) and pd.notna(v):
            actual[name_key(k)] = float(v)

    rows = []
    no_sim = unmatched = dnp = 0

    for p in pool.all_players():
        if p.simulations is None:
            no_sim += 1
            continue
        a = actual.get(name_key(p.name))
        if a is None:
            unmatched += 1
            continue

        if a <= 0:
            # FIX: DNP / 0-minute game. The sim conditions on the player being
            # active, so a DNP lands below every sim outcome -> PIT = 0.
            # Include it (flagged) so the report can split DNP rate from
            # active-player calibration instead of hiding DNPs entirely.
            dnp += 1
            rows.append({
                "slate_id": slate_id,
                "name": p.name,
                "salary": p.salary,
                "minutes": p.minutes,
                "projection": p.projection,
                "actual": 0.0,
                "pit": 0.0,
                "dnp": 1,
            })
            continue

        s = np.asarray(p.simulations, dtype=np.float64)
        pit = float((s < a).mean() + 0.5 * (s == a).mean())
        rows.append({
            "slate_id": slate_id,
            "name": p.name,
            "salary": p.salary,
            "minutes": p.minutes,
            "projection": p.projection,
            "actual": a,
            "pit": pit,
            "dnp": 0,
        })

    df = pd.DataFrame(rows, columns=CALIBRATION_COLS)
    return df, {
        "matched": len(df),           # total (includes DNP)
        "active": len(df) - dnp,
        "unmatched": unmatched,
        "dnp": dnp,
        "no_sim": no_sim,
    }


class CalibrationLog:

    DB_FILE = "calibration_history.csv"

    def save(self, df, slate_id):
        old = self.load()
        if len(old):
            old = old[old["slate_id"] != slate_id]
        pd.concat([old, df], ignore_index=True).to_csv(self.DB_FILE, index=False)

    def load(self):
        if not os.path.exists(self.DB_FILE):
            return pd.DataFrame(columns=CALIBRATION_COLS)
        df = pd.read_csv(self.DB_FILE)
        # FIX: back-compat with CSVs written before the 'dnp' column existed.
        if "dnp" not in df.columns:
            df["dnp"] = 0
        return df


def empirical_shape_from_history(pool_names=None, exclude=False, min_rows=300, log=print):
    """REVIEW: boom / bust baselines measured from YOUR OWN real results (calibration_history.csv).

    nba_feed.py does not supply 'boom_league' / 'bust_league', so the shape calibration
    (calibrate_shape) was being skipped on every run and hot_rate / bust_rate stayed at their
    hand-set defaults.  This measures the same two quantities the calibration targets, but
    against your projections:  share of active player-games with actual >= 1.5x projection
    (boom) and <= 0.55x projection (bust).  With exclude=True the slate being scored is left
    out (backtests).  Returns {'boom_league','bust_league','n'} or None if too little data."""
    try:
        df = CalibrationLog().load()
        if df is None or not len(df):
            return None
        if "dnp" in df.columns:
            df = df[df["dnp"] == 0]
        df = df[(pd.to_numeric(df["projection"], errors="coerce") > 3) & (pd.to_numeric(df["actual"], errors="coerce") > 0)]
        if exclude and pool_names:
            df, _ = drop_matching_slates(df, pool_names, log, "Shape baselines")
        if len(df) < min_rows:
            return None
        proj = pd.to_numeric(df["projection"]).values
        act = pd.to_numeric(df["actual"]).values
        return {"boom_league": float((act >= 1.5 * proj).mean()),
                "bust_league": float((act <= 0.55 * proj).mean()),
                "n": int(len(df))}
    except Exception as e:
        log(f"Shape baselines from history unavailable ({e})")
        return None


def calibration_report(df, title="SIM CALIBRATION"):
    """Text report: is the realized score landing where the sim said it would?"""

    # FIX: split active players from DNPs. DNPs count as PIT=0 and are
    # reported separately; otherwise they'd contaminate the tail statistics.
    has_dnp = "dnp" in df.columns
    if has_dnp:
        dnp_mask = df["dnp"] == 1
        dnp_df = df[dnp_mask].copy()
        active_df = df[~dnp_mask].copy()
    else:
        dnp_df = pd.DataFrame()
        active_df = df

    n = len(active_df)
    n_dnp = len(dnp_df)

    if n < 10:
        if n_dnp < 5:
            return (
                f"{title}\n"
                f"  Not enough matched players ({n} active + {n_dnp} DNP) "
                "to judge calibration."
            )
        return (
            f"{title}\n"
            f"  Only {n} active-player rows (need 10+ for a PIT distribution).\n"
            f"  DNP / 0-minute games: {n_dnp} of {n + n_dnp} matched "
            f"({n_dnp / (n + n_dnp):.1%})"
        )

    pit = active_df["pit"].values
    n_slates = active_df["slate_id"].nunique() if "slate_id" in active_df else 1

    def share(mask):
        return float(np.mean(mask))

    def flag(obs, exp, count):
        se = math.sqrt(exp * (1 - exp) / max(count, 1))
        return "  <-- off" if abs(obs - exp) > 2.5 * se else ""

    lines = [
        title,
        "-" * 60,
        f"  {n} active player-games from {n_slates} slate(s)",
        f"  Mean percentile of actual score: {pit.mean():.3f}   (0.500 = unbiased)",
        "",
        "  Share of actual scores in the sim's tails (ideal in brackets):",
    ]

    for label, mask, exp in [
        ("above 95th percentile", pit > 0.95, 0.05),
        ("above 90th percentile", pit > 0.90, 0.10),
        ("below 10th percentile", pit < 0.10, 0.10),
        ("below  5th percentile", pit < 0.05, 0.05),
    ]:
        obs = share(mask)
        lines.append(f"    {label:24s} {obs:6.1%}  [{exp:.0%}]{flag(obs, exp, n)}")

    lines += ["", "  Where actual scores landed, by sim decile (ideal 10% each):"]
    hist, _ = np.histogram(pit, bins=10, range=(0, 1))
    for k, c in enumerate(hist):
        frac = c / n
        lines.append(
            f"    {k * 10:3d}-{(k + 1) * 10:3d}%  {frac:6.1%}  "
            + "#" * int(round(frac * 100 / 2))
        )

    def split(label, groups):
        out = ["", f"  By {label}:   (n, mean pct, >p90, <p10, avg actual - proj)"]
        for name, mask in groups:
            m = np.asarray(mask)
            if m.sum() < 8:
                continue
            sub = active_df[m]
            out.append(
                f"    {name:14s} n={int(m.sum()):4d}  {sub['pit'].mean():.3f}  "
                f"{(sub['pit'] > 0.9).mean():5.1%}  {(sub['pit'] < 0.1).mean():5.1%}  "
                f"{(sub['actual'] - sub['projection']).mean():+6.2f}"
            )
        return out if len(out) > 2 else []

    sal = active_df["salary"].values
    lines += split("salary", [
        ("$9k+", sal >= 9000),
        ("$6.5k-9k", (sal >= 6500) & (sal < 9000)),
        ("$5k-6.5k", (sal >= 5000) & (sal < 6500)),
        ("under $5k", sal < 5000),
    ])

    mins = active_df["minutes"].values
    lines += split("role (projected minutes)", [
        ("26+ min", mins >= 26),
        ("under 26 min", (mins > 0) & (mins < 26)),
    ])

    hi, lo = share(pit > 0.90), share(pit < 0.10)
    lines += ["", "  Read:"]

    if hi > 0.10 + 2.5 * math.sqrt(0.09 / n) and lo <= 0.10:
        lines.append("    Ceilings look too low: big games happen more often than the sim says.")
    elif lo > 0.10 + 2.5 * math.sqrt(0.09 / n) and hi <= 0.10:
        lines.append("    Floors look too high or projections inflated: duds happen more than the sim says.")
    elif hi > 0.10 + 2.5 * math.sqrt(0.09 / n) and lo > 0.10 + 2.5 * math.sqrt(0.09 / n):
        lines.append("    Sim is too narrow: outcomes land in both tails more than expected.")
    elif hi < 0.10 - 2.5 * math.sqrt(0.09 / n) and lo < 0.10 - 2.5 * math.sqrt(0.09 / n):
        lines.append("    Sim is too wide: outcomes cluster in the middle more than expected.")
    else:
        lines.append("    No tail miscalibration beyond noise.")

    z_mean = (pit.mean() - 0.5) / math.sqrt(1.0 / 12.0 / n)
    if z_mean < -2.0:
        lines.append(
            f"    Actual scores run below the sim's middle (mean pct {pit.mean():.2f}): "
            "projections look inflated."
        )
    elif z_mean > 2.0:
        lines.append(
            f"    Actual scores run above the sim's middle (mean pct {pit.mean():.2f}): "
            "projections look low."
        )

    # FIX: DNP section
    if n_dnp >= 5:
        n_all = n + n_dnp
        lines += [
            "",
            f"  DNP / 0-minute games: {n_dnp} of {n_all} matched ({n_dnp / n_all:.1%})",
            "  These count as PIT = 0 and are excluded from the active-player distribution above.",
            "  If this rate looks high, your projections are not accounting for injuries / rotations.",
        ]

    if n_slates < 5:
        lines.append(
            f"    Only {n_slates} slate(s) so far; a single night is dominated by "
            "game-environment luck."
        )

    return "\n".join(lines)


# ==================================================
# EXPORTER
# ==================================================

class Exporter:

    def export(self, pool, lineups, settings, id_map, path):
        players = pool.all_players()
        slots = settings.slots()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        written = 0

        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([name for name, _ in slots])
            for lu in lineups:
                row = []
                for i in lu:
                    p = players[i]
                    fd = id_map.get(normalize_name(p.name))
                    pid = p.player_id or (fd["id"] if isinstance(fd, dict) else fd)
                    if not pid:
                        raise KeyError(f"No FanDuel id for {p.name}")
                    row.append(pid)
                w.writerow(row)
                written += 1
        return written


# ==================================================
# RESULTS + PIPELINE
# ==================================================

def _news_capture(snap, rep, pool, s):
    """JSON-friendly copy of what the news feed said while a build ran (archive_run saves it as news_snapshot.json).
    Read-only: it never changes the pool or the build."""
    import datetime as _dt
    import time as _time

    def _tl(x):
        return [list(v) if isinstance(v, (tuple, list)) else v for v in (x or [])]

    state = []
    seen = set()
    for p in list(pool.all_players()):
        pp = getattr(p, "play_prob", 1.0)
        pp = 1.0 if pp is None else float(pp)
        rp = float(getattr(p, "news_reprice", 0.0) or 0.0)
        if pp < 0.999 or rp:
            seen.add(p.name)
            state.append({"name": p.name, "team": getattr(p, "team", ""), "in_pool": True, "play_prob": pp,
                          "injury": getattr(p, "injury", ""), "note": getattr(p, "news_note", ""),
                          "projection": float(getattr(p, "projection", 0.0) or 0.0),
                          "projection_before_news": float(getattr(p, "pre_news_projection", getattr(p, "projection", 0.0)) or 0.0),
                          "reprice_points": rp})
    for nm, p in (getattr(pool, "news_removed", None) or {}).items():
        if nm in seen:
            continue
        pp = getattr(p, "play_prob", 0.0)
        state.append({"name": nm, "team": getattr(p, "team", ""), "in_pool": False,
                      "play_prob": 0.0 if pp is None else float(pp), "injury": getattr(p, "injury", ""),
                      "note": getattr(p, "news_note", ""),
                      "projection": 0.0,
                      "projection_before_news": float(getattr(p, "pre_news_projection", getattr(p, "projection", 0.0)) or 0.0),
                      "reprice_points": 0.0})
    fetched = float(getattr(snap, "fetched_at", 0.0) or 0.0)
    return {
        "captured_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "feed_source": getattr(snap, "source", ""),
        "feed_fetched_at": _dt.datetime.fromtimestamp(fetched).isoformat(timespec="seconds") if fetched > 0 else "",
        "feed_age_minutes": round((_time.time() - fetched) / 60.0, 1) if fetched > 0 else None,
        "settings": {"news_overrides": dict(getattr(s, "news_overrides", {}) or {}),
                     "news_reprice": getattr(s, "news_reprice", None),
                     "news_own_boost": getattr(s, "news_own_boost", None),
                     "news_refresh_lines": getattr(s, "news_refresh_lines", None)},
        "report": {"removed": _tl(rep.removed) if rep else [], "risky": _tl(rep.risky) if rep else [],
                   "resurrected": _tl(rep.resurrected) if rep else [], "line_updates": _tl(rep.line_updates) if rep else [],
                   "vacated": dict(rep.vacated) if rep else {}, "repriced": _tl(rep.repriced) if rep else []},
        "player_state": state,
        "injuries": dict(getattr(snap, "injuries", {}) or {}),
        "games": list(getattr(snap, "games", []) or []),
    }


@dataclass
class Results:
    pool: object = None
    lineups: list = field(default_factory=list)
    lineup_stats: list = field(default_factory=list)
    report: str = ""
    validation: dict = field(default_factory=dict)
    id_map: dict = field(default_factory=dict)


@dataclass
class HistoricalContestProfile:
    slate_id: str
    salary_used: float
    ownership_sum: float
    stud_count: int
    value_count: int
    max_team_stack: int
    avg_game_total: float
    lineup_score: float


class ConsoleUI:

    def log(self, msg): print(msg)
    def update_progress(self, cur, total): pass
    def set_status(self, s): print(f"[{s}]")
    def post(self, kind, payload=None): pass
    def stats(self, **kw): pass


def _own_ceiling(own, member, n, max_cnt, max_ov, T):
    """Rough ceiling: the average lineup ownership of the most chalk-heavy portfolio of n candidates that still
    respects the exposure caps and Max Overlap (greedy, projection ignored), and how many of them reach T.
    Returns (average, count at/above T), or None if n lineups do not fit."""
    Mi = member.astype(np.int32)
    cnt = np.zeros(member.shape[1], dtype=int)
    sel = []
    for c in np.argsort(-own):
        m = member[c]
        if (cnt[m] + 1 > max_cnt[m]).any():
            continue
        if sel and int((Mi[sel] @ Mi[c]).max()) > max_ov:
            continue
        sel.append(int(c))
        cnt[m] += 1
        if len(sel) >= n:
            break
    return (float(own[sel].mean()), int((own[sel] >= T - 1e-9).sum())) if len(sel) >= n else None


def _select_portfolio(P, member, cands, n, s, pool, weights):
    """The same portfolio selection the build uses (one pass of the portfolio builder, or the hybrid
    cash + lottery split merged under Max Overlap and the exposure caps), re-runnable with different
    candidate weights. Used only by the ownership bump."""
    if getattr(s, "portfolio_mode", "uniform") != "hybrid":
        return list(PortfolioBuilder().select(P, member, n, s, pool, weights))
    n_cash = int(round(n * float(getattr(s, "hybrid_cash_share", 0.60))))
    n_lottery = n - n_cash
    from dataclasses import replace as _replace
    cash_settings = _replace(s, contest_objective="ev")
    lottery_settings = _replace(s, contest_objective="lottery_top05")
    cash_chosen = PortfolioBuilder().select(P, member, n_cash, cash_settings, pool, weights)
    cash_keys = {cands[c]["key"] for c in cash_chosen}
    lottery_member = member.copy()
    for i, c in enumerate(cands):
        if c["key"] in cash_keys:
            lottery_member[i, :] = False
    lottery_chosen = PortfolioBuilder().select(P, lottery_member, n_lottery, lottery_settings, pool, weights)
    max_ov = int(s.max_overlap)
    merged = list(cash_chosen)
    key_sets = {c: set(cands[c]["key"]) for c in merged}
    for lc in lottery_chosen:
        ks = set(cands[lc]["key"])
        if all(len(ks & key_sets[m]) <= max_ov for m in merged):
            merged.append(lc)
            key_sets[lc] = ks
    if len(merged) < n:
        from collections import Counter as _Counter
        used = set(merged)
        merged_counts = _Counter(i for c in merged for i in cands[c]["key"])
        max_cnt_refill = np.array([
            int(math.floor((p.max_exposure if p.max_exposure is not None else s.max_exposure) * n + 1e-9))
            for p in pool.all_players()])
        filler = PortfolioBuilder().select(P, member, n, s, pool, weights)
        for c in filler:
            if c in used:
                continue
            if any(merged_counts[i] + 1 > max_cnt_refill[i] for i in cands[c]["key"]):
                continue
            ks = set(cands[c]["key"])
            if all(len(ks & key_sets[m]) <= max_ov for m in merged):
                merged.append(c)
                used.add(c)
                key_sets[c] = ks
                for i in cands[c]["key"]:
                    merged_counts[i] += 1
                if len(merged) >= n:
                    break
    return merged[:n]


def _core_rest_reselect(chosen, cands, P, member, pool, s, weights, n, log=print, info=None):
    """dec 6 (owner: "GB24+PT2+E80_core_4+E35_all_others"). Pass 1 = the finished portfolio (chosen). Its core_players most-used
    players (ties: higher projection) keep Max Exposure; every other player is capped at core_rest_exposure; then the portfolio is
    picked again from the SAME candidates with the same selection, Max Overlap relaxation and average targets as pass 1.
    A player with his own Player Limit keeps it. Pass 2 short of n -> kept short (logged); pass 2 empty -> pass 1 kept.
    Player caps are restored afterwards (the pool is reused by the backtest). Never raises: any error keeps pass 1.
    Used by Pipeline.run and experiments/rules_backtest.py (extra "core") - one code path for both.
    info (dict, optional): gets "core" (player indexes) and "rest" - the app build's top-up uses them when pass 2 is short."""
    k = int(getattr(s, "core_players", 0) or 0)
    rest = float(getattr(s, "core_rest_exposure", 0.0) or 0.0)
    top = float(getattr(s, "max_exposure", 1.0) or 1.0)
    chosen = list(chosen)
    if k <= 0 or not chosen:
        return chosen
    if not (0.0 < rest < top):
        log(f"Core players skipped: 'everyone else' max exposure {100 * rest:.0f}% must be above 0 and below Max Exposure {100 * top:.0f}%.")
        return chosen
    players = pool.all_players()
    old = [p.max_exposure for p in players]
    try:
        from dataclasses import replace as _replace
        mb = np.asarray(member, bool)
        cnt = mb[chosen].sum(0)
        proj = np.array([float(p.projection or 0.0) for p in players])
        core = [int(j) for j in np.lexsort((-proj, -cnt))[:k] if cnt[j] > 0]
        if info is not None:
            info.update(core=list(core), rest=rest)
        for j in core:
            if players[j].max_exposure is None:
                players[j].max_exposure = top
        s2 = _replace(s, max_exposure=rest)
        c2 = list(_select_portfolio(P, member, cands, n, s2, pool, weights))
        if 0 < len(c2) < n:
            for ro in range(int(s2.max_overlap) + 1, len(s2.slots())):
                c3 = list(_select_portfolio(P, member, cands, n, _replace(s2, max_overlap=ro), pool, weights))
                if len(c3) >= n:
                    c2 = c3[:n]
                    log(f"Core players: filled {n} lineups by relaxing Max Overlap to {ro}.")
                    break
                c2 = c3
        import avg_targets as _avt
        if c2 and _avt.is_on(s2):
            try:
                c2 = _avt.apply_targets(c2, cands, P, member, pool, s2, weights, _select_portfolio, log)
            except Exception as _e:
                log(f"Core players: average targets skipped ({type(_e).__name__}: {_e}).")
        if not c2:
            log(f"Core players: no portfolio fits with everyone else at {100 * rest:.0f}% - kept the first pass.")
            return chosen
        cnt2 = mb[c2].sum(0)
        over = int((cnt2 > np.floor(rest * n + 1e-9)).sum()) - sum(int(cnt2[j] > np.floor(rest * n + 1e-9)) for j in core)
        log(f"Core players ({len(core)} most used keep Max Exposure {100 * top:.0f}%; everyone else max {100 * rest:.0f}%): "
            + ", ".join(f"{players[j].name} {100 * cnt[j] / len(chosen):.0f}%->{100 * cnt2[j] / len(c2):.0f}%" for j in core)
            + f" | {len(c2)} of {n} lineups (first pass {len(chosen)})"
            + (f" | {over} other player(s) above {100 * rest:.0f}% (own Player Limits)" if over > 0 else ""))
        if len(c2) < n:
            log(f"NOTE: only {len(c2)} of {n} lineups fit with everyone else capped at {100 * rest:.0f}%. Raise that cap or Max Overlap.")
        return c2
    except Exception as _e:
        log(f"Core players skipped ({type(_e).__name__}: {_e}); using the first pass.")
        return chosen
    finally:
        for p, v in zip(players, old):
            p.max_exposure = v


def _own_bump(chosen, cands, P, member, pool, s, weights=None, log=print):
    """Portfolio-level chalk nudge (settings own_bump > 0), run on the finished portfolio.

    The built portfolio is the base. Target = its average lineup ownership (sum of the 9 players' projected
    ownership, as a fraction) + own_bump. The result must have at least own_bump_count lineups at or above
    the target AND an average at or above the target, while the average projected score gives up no more
    than own_bump_proj_tol points.
      Step 1: re-run the portfolio selection (same objective, Max Exposure, Max Overlap and per-lineup rules)
              with a growing preference for higher-owned lineups, and keep the gentlest preference that
              reaches the goal.
      Step 2: if the goal is still not met, swap the least valuable below-target lineups for the best
              at/above-target candidates that fit every limit (each out/in pair is checked together).
    Returns the new list of candidate indices; never raises, and falls back to the base portfolio."""
    bump = float(getattr(s, "own_bump", 0.0) or 0.0)
    base_sel = list(chosen)
    if bump <= 0.0 or len(base_sel) < 2:
        return base_sel
    try:
        players = pool.all_players()
        own_p = np.array([p.ownership for p in players], dtype=float)
        proj_p = np.array([p.projection for p in players], dtype=float)
        keys = [list(c["key"]) for c in cands]
        own = np.array([own_p[k].sum() for k in keys])
        proj = np.array([proj_p[k].sum() for k in keys])
        n = len(base_sel)
        n_target = int(s.lineups)
        K = min(max(int(getattr(s, "own_bump_count", 100) or 0), 0), n)
        tol = float(getattr(s, "own_bump_proj_tol", 2.0))
        base_avg = float(own[base_sel].mean())
        T = base_avg + bump
        eps = 1e-9
        base_hit = int((own[base_sel] >= T - eps).sum())
        base_proj = float(proj[base_sel].mean())
        S = P.shape[1]
        mean_pay = P.mean(1)
        Mi = member.astype(np.float32)
        max_cnt = np.array([int(math.floor((p.max_exposure if p.max_exposure is not None else s.max_exposure) * n_target + 1e-9))
                            for p in players])
        w0 = np.ones(len(cands)) if weights is None else np.asarray(weights, dtype=float)
        plus = max(int(getattr(s, "own_bump_overlap_plus", 0) or 0), 0)
        from dataclasses import replace as _replace
        s_b = _replace(s, max_overlap=int(s.max_overlap) + plus) if plus > 0 else s
        ov_lim = int(s_b.max_overlap)
        max_ov = float(ov_lim) + 0.5

        def metrics(sel):
            a = np.array(sel)
            return int((own[a] >= T - eps).sum()), float(own[a].mean()), float(proj[a].mean())

        def goal_met(m):
            return (K == 0 or m[0] >= K) and m[1] >= T - eps

        def proj_ok(m):
            return m[2] >= base_proj - tol - 1e-6

        log(f"Ownership bump +{bump:.2f}: base portfolio averages {base_avg:.3f} lineup ownership ({100 * base_avg:.0f}%), "
            f"{base_hit} of {n} lineups are at/above the {T:.3f} target; goal = at least {K} lineups and the average at/above it, "
            f"average projection giving up at most {tol:.1f} pts"
            + (f"; Max Overlap {int(s.max_overlap)} -> {ov_lim} for this step." if plus > 0 else "."))
        m0 = metrics(base_sel)
        if goal_met(m0):
            log("  the base portfolio already meets the goal; nothing to change.")
            return base_sel

        # ---------------- step 1: re-select with a growing chalk preference
        results = []          # (beta, sel, metrics)
        n_req = max(n_target, n)      # ask for the full requested count: the exposure caps are set on it, and a short base may fill up
        def run_beta(b):
            sel = _select_portfolio(P, member, cands, n_req, s_b, pool, w0 * np.exp(b * (own - base_avg)))
            if len(sel) < n or len(set(sel)) != len(sel):
                log(f"  chalk preference {b:g}: only {len(sel)} lineups fit (the base has {n}); skipped.")
                return None
            m = metrics(sel)
            results.append((b, sel, m))
            log(f"  chalk preference {b:g}: {m[0]} of {len(sel)} at/above target, average ownership {m[1]:.3f}, "
                f"average projection {m[2]:.1f} ({m[2] - base_proj:+.1f})")
            return m

        lo, hi = 0.0, None
        for b in (2.0, 4.0, 8.0, 16.0, 32.0):
            m = run_beta(b)
            if m is None:
                continue
            if goal_met(m):
                hi = b
                break
            lo = b
            if not proj_ok(m):
                break
        if hi is not None:
            for _ in range(3):
                mid = 0.5 * (lo + hi)
                m = run_beta(mid)
                if m is not None and goal_met(m) and proj_ok(m):
                    hi = mid
                elif m is not None and goal_met(m):
                    hi = mid          # goal met but projection too low: keep narrowing toward gentler
                else:
                    lo = mid
        good = [r for r in results if goal_met(r[2]) and proj_ok(r[2])]
        if good:
            beta, sel, _m = min(good, key=lambda r: r[0])
            log(f"  using chalk preference {beta:g}.")
        else:
            ok_proj = [r for r in results if proj_ok(r[2])]
            pool_r = ok_proj if ok_proj else []
            if pool_r:
                beta, sel, _m = max(pool_r, key=lambda r: (min(r[2][0], K) if K else 0, r[2][1]))
                if (min(_m[0], K) if K else 0, _m[1]) <= (min(m0[0], K) if K else 0, m0[1]):
                    sel = list(base_sel)
            else:
                sel = list(base_sel)
        sel = list(sel)
        n_cur = len(sel)

        # ---------------- step 2: swap polish for whatever is left
        in_sel = np.zeros(len(cands), dtype=bool)
        in_sel[sel] = True
        counts = member[sel].sum(0).astype(int)
        proj_sum = float(proj[sel].sum())
        floor_sum = base_proj * n_cur - tol * n_cur
        A_all = np.where(own >= T - eps)[0]
        cols = np.arange(S)
        swaps = 0
        funnel = None
        for _ in range(3 * n_cur):
            sel_arr = np.array(sel)
            if goal_met(metrics(sel)):
                break
            below = np.array([i for i, c in enumerate(sel) if own[c] < T - eps], dtype=int)
            adds = A_all[~in_sel[A_all]]
            if below.size == 0 or adds.size == 0:
                funnel = (int(adds.size), 0, 0, 0)
                break
            r_idx = sel_arr[below]
            A = adds.size
            fproj = (proj_sum - proj[r_idx][None, :] + proj[adds][:, None]) >= floor_sum - eps
            capped = counts >= max_cnt
            need = (member[adds] & capped[None, :]).astype(np.float32)
            notr = (~member[r_idx]).astype(np.float32)
            fexp = (need @ notr.T) < 0.5
            ovm = Mi[adds] @ Mi[sel_arr].T
            a1 = ovm.argmax(1)
            top1 = ovm[np.arange(A), a1]
            tmp = ovm.copy()
            tmp[np.arange(A), a1] = -1.0
            top2 = tmp.max(1)
            rest_ov = np.where(a1[:, None] == below[None, :], top2[:, None], top1[:, None])
            feas = fproj & fexp & (rest_ov <= max_ov)
            funnel = (int(A), int(fproj.any(1).sum()), int((fproj & fexp).any(1).sum()), int(feas.any(1).sum()))
            if not feas.any():
                break
            Psel = P[sel_arr]
            arg1 = Psel.argmax(0)
            max1 = Psel[arg1, cols]
            tmp2 = Psel.copy()
            tmp2[arg1, cols] = -np.inf
            max2 = tmp2.max(0)
            base_F = float(max1.mean())
            _evw = max(0.0, float(getattr(s, "portfolio_ev_weight", 0.15)))
            has = np.where(feas.any(0))[0]
            losses = np.array([(base_F - float(np.where(arg1 == int(below[b]), max2, max1).mean())) + _evw * float(mean_pay[r_idx[b]])
                               for b in has])
            best = None
            for b in has[np.argsort(losses)][:12]:
                i = int(below[b])
                fa = np.where(feas[:, b])[0]
                if fa.size > 300:
                    fa = fa[np.argsort(-mean_pay[adds[fa]])[:300]]
                wo = np.where(arg1 == i, max2, max1)
                val = (np.maximum(P[adds[fa]], wo[None, :]).mean(1)
                       + _evw * (mean_pay[adds[fa]] - float(mean_pay[r_idx[b]])))
                k = int(np.argmax(val))
                if best is None or float(val[k]) > best[0]:
                    best = (float(val[k]), i, int(adds[fa[k]]))
            _, i, a = best
            r = sel[i]
            counts = counts - member[r].astype(int) + member[a].astype(int)
            in_sel[r] = False
            in_sel[a] = True
            proj_sum += float(proj[a] - proj[r])
            sel[i] = a
            swaps += 1

        m1 = metrics(sel)
        log(f"  bump result: {m1[0]} of {n_cur} now at/above {T:.3f}; average lineup ownership "
            f"{base_avg:.3f} -> {m1[1]:.3f}; average projection {base_proj:.1f} -> {m1[2]:.1f} ({m1[2] - base_proj:+.1f})"
            + (f"; {swaps} extra swaps" if swaps else "")
            + (f"; {n_cur - n} more lineups than the base, filled under the looser Max Overlap" if n_cur > n else ""))
        if not goal_met(m1):
            _miss = []
            if K > 0 and m1[0] < K:
                _miss.append(f"{m1[0]} of the {K} required lineups are at/above the target")
            if m1[1] < T - eps:
                _miss.append(f"the average is {m1[1]:.3f} vs the {T:.3f} target")
            _ceil = _own_ceiling(own, member, n_cur, max_cnt, ov_lim, T)
            if _ceil is not None:
                _miss.append(f"the most chalk-heavy {n_cur} lineups this candidate pool can form under your Max Exposure and Max Overlap "
                             f"{ov_lim} average about {_ceil[0]:.3f} with about {_ceil[1]} of them at/above the target (ignoring projection)")
            _ceil2 = _own_ceiling(own, member, n_cur, max_cnt, ov_lim + 1, T)
            _hint = ""
            if _ceil2 is not None and _ceil2[1] > (_ceil[1] if _ceil else 0):
                _hint = (f" Max Overlap is the main limit: at Max Overlap {ov_lim + 1} this pool could reach about {_ceil2[1]} lineups "
                         f"at/above the target (set 'Bump may raise Max Overlap by' to {ov_lim + 1 - int(s.max_overlap)} or raise Max Overlap).")
            log("NOTE: ownership bump could not fully reach its goal (" + "; ".join(_miss) + "). The candidate pool had no more "
                "lineups that fit your exposure, overlap, projection-give-up and rule limits: raise Candidate Multiplier, "
                "Max Exposure or the projection give-up, or lower the bump." + _hint
                + (f" (Last swap attempt: {funnel[0]} unused candidates at/above the target; {funnel[1]} fit the projection limit; "
                   f"{funnel[2]} also fit the exposure caps; {funnel[3]} also fit Max Overlap.)" if funnel else ""))
        return sel
    except Exception as _e:
        log(f"(ownership bump skipped: {type(_e).__name__}: {_e})")
        return list(chosen)


class Pipeline:

    def __init__(self, settings, ui, stop_event=None):
        self.s = settings
        self.ui = ui
        self.stop = stop_event or threading.Event()

    def _apply_limits(self, pool):
        for p in pool:
            lim = self.s.player_limits.get(p.name)
            p.min_exposure = 0.0
            p.max_exposure = None
            if lim:
                p.min_exposure = float(lim[0] or 0)
                p.max_exposure = None if lim[1] is None else float(lim[1])
                if p.min_exposure > (
                    p.max_exposure if p.max_exposure is not None
                    else self.s.max_exposure
                ):
                    p.max_exposure = p.min_exposure

    def _try(self, ui, label, fn):
        try:
            return fn()
        except Exception as e:
            ui.log(f"{label} skipped ({e})")

    def _pick_sim_engine(self, pool, rng, params, ui):
        """Choose CPU or GPU SimulationEngine based on settings + availability."""
        s = self.s
        # GPU only affects the "game" sim engine - PBP and blend are CPU-only
        mode = getattr(s, "sim_engine", "game")
        if mode != "game" or not getattr(s, "use_gpu", False):
            return SimulationEngine(pool, rng, params)
        try:
            from gpu_engine import GPUSimulationEngine
        except ImportError as e:
            ui.log(f"GPU requested but gpu_engine.py not importable ({e}); using CPU")
            return SimulationEngine(pool, rng, params)
        try:
            eng = GPUSimulationEngine(pool, rng, params,
                                      device_id=getattr(s, "gpu_device_id", 0))
            if eng._ensure_gpu():
                try:
                    import torch_directml
                    name = torch_directml.device_name(eng.device_id)
                except Exception:
                    name = f"device {eng.device_id}"
                ui.log(f"GPU engine enabled: {name}")
                return eng
            ui.log("GPU requested but DirectML device not usable; using CPU")
            return SimulationEngine(pool, rng, params)
        except Exception as e:
            ui.log(f"GPU engine init failed ({type(e).__name__}: {e}); using CPU")
            return SimulationEngine(pool, rng, params)

    def _simulate(self, engine, pool, rng, logs, params, ui):
        result = self._simulate_raw(engine, pool, rng, logs, params, ui)
        trim = float(getattr(self.s, "sim_upside_trim", 0.0) or 0.0)
        if trim > 0 and result is not None and getattr(result, "sims", None) is not None:
            proj = pool.array("projection")
            knee = float(getattr(self.s, "sim_upside_knee", 1.5))
            khi = float(getattr(self.s, "sim_upside_knee_hi", 0.0) or 0.0)
            if khi > 0:
                knee = np.where(pool.array("salary") >= float(getattr(self.s, "sim_upside_knee_salary", 5000.0)), khi, knee)
            result.sims = trim_upside(result.sims, proj, trim, knee)
            tier = f", {khi:.2f} for salary >= ${float(getattr(self.s, 'sim_upside_knee_salary', 5000.0)):,.0f}" if khi > 0 else ""
            ui.log(f"Upside trim {trim:.2f} applied (knee {float(getattr(self.s, 'sim_upside_knee', 1.5)):.2f} x projection{tier})")
        return result

    def _simulate_raw(self, engine, pool, rng, logs, params, ui):
        s = self.s
        mode = s.sim_engine if s.sim_engine in ("game", "pbp", "blend") else "game"

        # GPU path: run directly (no multiprocessing.Pool, because DirectML
        # tensors can't cross process boundaries).
        if hasattr(engine, "_gpu_ready") and engine._gpu_ready:
            ui.set_status("Monte Carlo simulation (GPU)")
            t0 = time.time()
            result = engine.run(s.sims, ui.log, stop=self.stop)
            ui.log(f"GPU simulation: {s.sims:,} sims in {time.time() - t0:.2f}s")
            return result

        if mode == "game":
            # PARALLEL UPGRADE: Distribute the Monte Carlo sims across all CPU cores
            n_cores = max(1, (os.cpu_count() or 4) - 1)
            if n_cores > 1 and s.sims >= 1000:
                ui.log(f"Running Monte Carlo simulation across {n_cores} cores...")
                
                # FIX: Distribute the remainder evenly so we exactly hit s.sims
                base_size = s.sims // n_cores
                remainder = s.sims % n_cores
                tasks = []
                chunk_seeds = rng.integers(0, 2**31 - 1, size=n_cores)   # REVIEW
                for i in range(n_cores):
                    size = base_size + (1 if i < remainder else 0)
                    tasks.append((pool, int(chunk_seeds[i]), params, size))
                
                with Pool(processes=n_cores) as p:
                    results = p.map(_run_sim_chunk, tasks)
                
                # Merge all the parallel chunks back into one perfectly synced result
                return SimResult(
                    sims=np.concatenate([r.sims for r in results]),
                    game_factor=np.concatenate([r.game_factor for r in results]),
                    starters=results[0].starters,
                    team_scores=np.concatenate([r.team_scores for r in results]),
                    game_totals=np.concatenate([r.game_totals for r in results]),
                    game_margins=np.concatenate([r.game_margins for r in results]),
                    overtime_flags=np.concatenate([r.overtime_flags for r in results]),
                )
            else:
                return engine.run(s.sims, ui.log, stop=self.stop)

        try:
            from pbp_engine import PBPEngine, compute_pbp_profiles
            prof = {}
            if logs is not None:
                prof = compute_pbp_profiles(logs, halflife=s.nba_halflife)
                ui.log(f"PBP: measured shot/stat profiles for {len(prof)} players")

            n_pbp = s.sims if mode == "pbp" else int(round(s.sims * min(max(s.pbp_blend, 0.0), 1.0)))
            n_game = s.sims - n_pbp

            ui.set_status("Play-by-play simulation")
            t0 = time.time()
            raw = PBPEngine(
                pool, rng, prof, calib_sims=s.pbp_calib_sims
            ).run(max(n_pbp, 1), ui.log, stop=self.stop)
            ts = raw["team_scores"]
            pbp = SimResult(
                sims=raw["sims"], game_factor=raw["game_factor"], starters=raw["starters"],
                team_scores=ts, game_totals=ts.sum(axis=2),
                game_margins=ts[:, :, 0] - ts[:, :, 1],
                overtime_flags=raw["overtime_flags"],
            )
            ui.log(f"PBP: {n_pbp:,} possession-level sims in {time.time() - t0:.0f}s")

            if mode == "pbp" or n_game <= 0:
                return pbp

            g = engine.run(n_game, ui.log)
            return SimResult(
                sims=np.concatenate([g.sims, pbp.sims]),
                game_factor=np.concatenate([g.game_factor, pbp.game_factor]),
                starters=g.starters,
                team_scores=np.concatenate([g.team_scores, pbp.team_scores]),
                game_totals=np.concatenate([g.game_totals, pbp.game_totals]),
                game_margins=np.concatenate([g.game_margins, pbp.game_margins]),
                overtime_flags=np.concatenate([g.overtime_flags, pbp.overtime_flags]),
            )
        except StopRequested:
            raise
        except Exception as e:
            ui.log(f"Play-by-play engine failed ({e}); using the original simulation")
            traceback.print_exc()
            return engine.run(s.sims, ui.log, stop=self.stop)

    def _calibrate_corr(self, pool, params, emp, s, ui):
        """Nov 29: raise the shared game / team swings until the sim's top-2 teammate and top-1 opponent correlations match
        real NBA (nba_feed empirical, else 0.10), keeping each player's total spread (see _corr_sig_e)."""
        emp = emp or {}
        tt = float(getattr(s, "corr_target_team", 0.0) or 0.0) or float(emp.get("corr_team", np.nan))
        to_ = float(getattr(s, "corr_target_opp", 0.0) or 0.0) or float(emp.get("corr_opp", np.nan))
        tt = 0.10 if not np.isfinite(tt) else tt
        to_ = 0.10 if not np.isfinite(to_) else to_
        ct = co = np.nan
        for it in range(8):
            eng = SimulationEngine(pool, np.random.default_rng(42), params)
            ct, co = eng.corr_pair(eng.run(2000, log=lambda *a: None, stop=self.stop))
            if not (np.isfinite(ct) and np.isfinite(co)):
                break
            if abs(ct - tt) < 0.01 and abs(co - to_) < 0.01:
                break
            stp_g = np.clip(np.sqrt(max(to_, 0.005) / max(co, 0.005)), 0.6, 1.8)
            stp_t = np.clip(np.sqrt(max(tt - to_, 0.005) / max(ct - co, 0.005)), 0.6, 1.8)
            params.corr_game_mult = float(np.clip(params.corr_game_mult * stp_g, 1.0, 8.0))
            params.corr_team_mult = float(np.clip(params.corr_team_mult * stp_t, 0.5, 10.0))
        ui.log(f"Correlation calibration: game x{params.corr_game_mult:.2f}, team x{params.corr_team_mult:.2f} "
               f"(before last step sim teammates {ct:+.3f} vs real {tt:+.3f}, opponents {co:+.3f} vs real {to_:+.3f})")

    def _calibrate(self, pool, params, emp, ui):
        """Nudge big-game / dud-game rates until the sim's boom and bust
        frequencies match what real NBA player-games show."""
        if "boom_league" not in emp:
            ui.log("Shape calibration skipped (nba_feed lacks boom/bust baselines)")
            return
        boom = bust = 0.0
        for it in range(4):
            # FIX: same seed every iteration. Previously each pass used a
            # different rng, so the multiplicative hot/bust update was
            # chasing sampling noise for the first ~2 passes.
            # FIX #1a: pass stop=self.stop so the Stop button interrupts calibration.
            eng = SimulationEngine(pool, np.random.default_rng(42), params)
            r = eng.run(1500, log=lambda *a: None, stop=self.stop)
            boom, bust = eng.shape_freq(r)
            if boom <= 0 or bust <= 0:
                break
            params.hot_rate = float(np.clip(
                params.hot_rate * (emp["boom_league"] / boom) ** 1.0, 0.005, 0.30))
            params.bust_rate = float(np.clip(
                params.bust_rate * (emp["bust_league"] / bust) ** 1.0, 0.002, 0.25))

        ui.log(
            f"Shape calibration: hot_rate {params.hot_rate:.3f}, bust_rate "
            f"{params.bust_rate:.3f} (before last step sim boom {boom:.3f} vs real "
            f"{emp['boom_league']:.3f}, bust {bust:.3f} vs real {emp['bust_league']:.3f})"
        )

    def _construction_weights(self, pool, cands, s):
        if s.construction_weight <= 0:
            return None
        scorer = ConstructionScorer(s.contest_type)
        if not scorer.hist:
            return None
        sc = np.array([
            scorer.score(**construction_features(pool, c["slots"])) for c in cands
        ])
        f = np.clip(sc / max(np.median(sc), 1e-6), 0.5, 1.5)
        return 1 + s.construction_weight * (f - 1)

    def run(self, pool=None):
        s = self.s
        ui = self.ui
        t0 = time.time()
        rng = np.random.default_rng(s.seed)
        loader = DataLoader()

        try:
            # ---- 1. data
            ui.set_status("Loading data")
            if pool is None:
                pool = loader.load_slate(s.slate_path, s, ui.log)

            id_map = {}
            if s.template_path and os.path.exists(s.template_path):
                id_map = loader.load_ids(s.template_path)
                ui.log(f"Loaded {len(id_map)} FanDuel ids from template")
                alias_template_ids(pool, id_map, ui.log)
                # NEW: catch catastrophic template mismatch BEFORE spending
                # 200s on simulation/field/optimizer. Only fires when the
                # template obviously doesn't match the slate.
                if len(pool) > 0 and len(id_map) > 0:
                    matched = sum(1 for p in pool if normalize_name(p.name) in id_map)
                    miss_pct = 1.0 - matched / len(pool)
                    import re as _re
                    m = _re.search(r"(\d{6})", os.path.basename(s.template_path))
                    tmpl_id = m.group(1) if m else None
                    tmpl_note = f" (slate {tmpl_id})" if tmpl_id else ""
                    if miss_pct > 0.50:
                        raise ValueError(
                            f"TEMPLATE MISMATCH: only {matched}/{len(pool)} pool "
                            f"players match the template{tmpl_note} "
                            f"({miss_pct:.0%} missing). This is almost certainly "
                            f"the wrong slate's player list. Download the current "
                            f"slate's player list from FanDuel and use "
                            f"'Find Template in PC Downloads'."
                        )
                    elif miss_pct > 0.10:
                        ui.log(
                            f"Template warning: {miss_pct:.0%} of pool players "
                            f"({len(pool)-matched}/{len(pool)}) are not in the "
                            f"template{tmpl_note}. Some lineups may fail validation "
                            f"for missing FanDuel IDs. Consider refreshing the template."
                        )

            # DFF GUARD: refuse to build from a short / logged-out DFF file (25-player free tier, or a file that
            # covers too little of the FanDuel player list). Only checks file-based slates; a bug in the guard
            # itself never blocks a build (anything other than its own refusal is ignored).
            if os.environ.get("DFF_GUARD_OFF") != "1" and s.slate_path:
                try:
                    import dff_guard
                    dff_guard.check_before_build(s.slate_path, s.template_path, ui.log)
                except ValueError:
                    raise
                except Exception as _ge:
                    ui.log(f"(DFF guard skipped: {_ge})")

            for p in pool:
                fd = id_map.get(normalize_name(p.name))
                if not fd:
                    continue
                p.player_id = fd["id"]
                if fd["position"]:
                    p.positions = parse_positions(fd["position"])
                    p.position_set = set(p.positions)

            # NEW: drop any pool players who aren't in the FD template.
            # They can't be rostered on FanDuel (no valid ID), so including
            # them just produces validation errors downstream. This is common
            # when DFF projections cover a wider slate (e.g., all-day) than
            # the FD player list you're building against.
            if id_map:  # only filter when we actually have a template
                valid = {normalize_name(n) for n in id_map.keys()}
                keep = {k: p for k, p in pool.players.items()
                        if normalize_name(p.name) in valid}
                dropped = len(pool.players) - len(keep)
                if dropped > 0:
                    lost = sorted((pp for kk, pp in pool.players.items() if kk not in keep),
                                  key=lambda pp: -pp.projection)[:8]
                    if lost:
                        ui.log("Not in template (top by projection): "
                               + ", ".join(f"{pp.name} ({pp.projection:.1f})" for pp in lost))
                    ui.log(
                        f"Pool filtered: dropped {dropped} players not in the "
                        f"FD template ({len(keep)}/{len(pool.players)+dropped} "
                        f"kept). Common cause: DFF projections for a wider "
                        f"slate than the FD player list (e.g., all-day DFF "
                        f"when building the main slate)."
                    )
                    pool.players = keep

            self._apply_limits(pool)
            pool.finalize()
            _mp0 = float(getattr(s, "min_lineup_projection", 0.0) or 0.0)
            if _mp0 > 0.0:
                _top9 = float(np.sort(pool.array("projection"))[-len(s.slots()):].sum())
                if _mp0 > _top9 * 1.15:
                    raise ValueError(f"Min Lineup Proj Score {_mp0:.1f} is far above anything reachable "
                                     f"(the nine highest projections add up to {_top9:.1f}). Check the number.")
            n_slots = len(s.slots())
            if len(pool) < n_slots + 5:
                raise ValueError("Not enough players in the pool")

            # ---- 1b. live news
            nn = None
            news_rep = None
            self._news_capture = None
            if s.use_news:
                ui.set_status("News")
                try:
                    # REVIEW: the backtest branch comes first and does not need nba_news at all
                    if getattr(s, "skip_live_news", False):
                        ui.log("News: backtest mode - the live news feed is NOT used; "
                               "applying historical availability only.")
                        valid_players, removed = {}, []
                        for k, p in pool.players.items():
                            if s.news_overrides.get(p.name, 1.0) > 0.0:
                                valid_players[k] = p
                            else:
                                removed.append(p)
                        pool.players = valid_players
                        pool.finalize()
                        if removed:
                            removed.sort(key=lambda p: -p.projection)
                            ui.log(f"News: removed {len(removed)} unavailable players (highest projected: "
                                   + ", ".join(f"{p.name} {p.projection:.1f}" for p in removed[:6]) + ")")
                        else:
                            ui.log("News: nobody removed (no historical availability data supplied)")
                        news_rep = None
                        raise _NewsBypassed()
                    import nba_news as nn
                    snap = nn.NewsFeed(log=ui.log).get(force=True)
                        
                    news_rep = nn.apply_news(
                        pool, snap, s.news_overrides,
                        update_lines=s.news_refresh_lines, log=ui.log,
                    )
                    if s.news_reprice > 0 and news_rep.removed:
                        logs0 = team_map0 = None
                        if s.use_nba_feed:
                            try:
                                import nba_feed as nf0
                                logs0 = load_cached_logs(s.nba_cache_dir, getattr(s, "asof_date", ""))
                                team_map0 = nf0.build_team_map(pool)
                            except Exception:
                                logs0 = team_map0 = None
                        nn.reprice_for_outs(pool, news_rep, logs0, team_map0, s.news_reprice, ui.log)
                    ui.post("news", (snap, news_rep, pool))
                    try:   # keep what the feed said at build time (saved with the archive; never breaks a build)
                        self._news_capture = _news_capture(snap, news_rep, pool, s)
                    except Exception as _ne:
                        ui.log(f"(news snapshot not captured: {_ne})")
                except _NewsBypassed:
                    nn = None
                except Exception as e:
                    ui.log(f"News skipped ({e})")
                    nn = None

                if len(pool) < n_slots + 5:
                    raise ValueError("Not enough players in the pool after news removals")

            # ---- 2. ownership
            ui.set_status("Ownership")
            gb_pred = None
            if s.use_gb_ownership:
                try:
                    _gb = GBOwnershipModel(
                        min_slates=s.gb_min_slates,
                        full_trust_slates=s.gb_full_trust_slates,
                    )
                    if getattr(s, "exclude_slate_id", ""):
                        _gb.exclude_pool_names = [p.name for p in pool.all_players()]
                    gb_pred = _gb.predict(pool, n_slots, ui.log)
                except Exception as e:
                    ui.log(f"GB ownership unavailable ({e}); using default ownership")

            OwnershipEngine().apply(
                pool, n_slots, log=ui.log,
                gb=gb_pred, override=s.gb_override_file,
            )

            if nn is not None and news_rep is not None and s.news_own_boost > 0:
                self._try(ui, "News ownership", lambda: nn.boost_ownership(
                    pool, news_rep, s.news_own_boost, ui.log))

            if getattr(s, "own_correct", False):
                try:
                    import own_correct as _oc
                    _oc.live_apply(pool, os.path.dirname(os.path.abspath(__file__)),
                                   getattr(s, "exclude_slate_id", "") or "", ui.log)
                except Exception as e:
                    ui.log(f"Ownership correction unavailable ({e}); ownership unchanged")

            # ---- 3. simulation
            ui.set_status("Simulating")
            params = SimParams()
            empirical = None
            logs = None

            if s.use_nba_feed:
                try:
                    from dataclasses import asdict
                    import nba_feed as nf

                    logs = nf.NBAFeed(s.nba_cache_dir, log=ui.log).get_logs()
                    if getattr(s, "asof_date", ""):   # REVIEW: no look-ahead in backtests
                        logs = cut_logs_asof(logs, s.asof_date)
                        ui.log(f"NBA logs cut at {s.asof_date} (no look-ahead): "
                               f"{0 if logs is None else len(logs):,} game rows used")
                    league = nf.compute_league_params(logs, asdict(params))
                    
                    # NEW: Filter out any keys that aren't valid SimParams to prevent crashes
                    from dataclasses import fields
                    valid_keys = {f.name for f in fields(SimParams)}
                    filtered = {k: v for k, v in league.sim_overrides.items() if k in valid_keys}
                    params = SimParams(**filtered)
                    
                    # NEW: Inject sigma_m into league overrides BEFORE calling compute_profiles
                    # This prevents older nba_feed.py versions from throwing a KeyError
                    if 'sigma_m' not in league.sim_overrides:
                        league.sim_overrides['sigma_m'] = 0.12
                    
                    ui.log(league.summary())

                    prof = nf.compute_profiles(logs, league, halflife=s.nba_halflife)
                    
                    # NEW: nba_feed.py outputs 'sd_lm' and 'sd_lfpm', but apply_profiles expects 'sigma_m' and 'sigma_e'
                    if "sigma_m" not in prof.columns:
                        prof["sigma_m"] = prof["sd_lm"]
                    if "sigma_e" not in prof.columns:
                        prof["sigma_e"] = prof["sd_lfpm"]
                            
                    nf.apply_profiles(pool, prof, ui.log)
                    empirical = league.extra
                    team_map = nf.build_team_map(pool)
                except Exception as e:
                    ui.log(f"NBA feed unavailable ({e}) - using default sim parameters")
                    logs = None

            for p in pool:
                if getattr(p, "raw_projection", None) is None:
                    p.raw_projection = p.projection
                else:
                    p.projection = p.raw_projection

            if s.use_proj_correction:
                try:
                    _pm = ProjectionModel(
                        min_slates=s.proj_corr_min_slates,
                        full_trust_slates=s.proj_corr_full_trust,
                        max_pct=s.proj_corr_max_pct,
                    )
                    if getattr(s, "exclude_slate_id", ""):
                        _pm.exclude_pool_names = [p.name for p in pool.all_players()]
                    _pm.apply(
                        pool,
                        logs if logs is not None else load_cached_logs(s.nba_cache_dir, getattr(s, "asof_date", "")),
                        ui.log, n_slots,
                    )
                except Exception as e:
                    ui.log(f"Projection correction unavailable ({e}); projections unchanged")

            if s.proj_source2_weight > 0 and s.proj_source2_path:
                try:
                    blend_projection_source(
                        pool, s.proj_source2_path, s.proj_source2_weight, ui.log
                    )
                except Exception as e:
                    ui.log(f"Projection source 2 failed ({e}); using main projections only")

            if logs is not None:
                if s.use_team_profiles:
                    def _team():
                        tp = nf.compute_team_profiles(logs, league, prof)
                        nf.apply_team_profiles(pool, tp, team_map, ui.log)
                    self._try(ui, "Team profiles", _team)

                if s.use_pair_corr:
                    def _pairs():
                        excess, base = nf.compute_pair_excess(logs, pool, team_map)
                        pool.pair_excess = excess
                        ui.log(
                            f"Pair correlations: {len(excess)} teammate pairs learned "
                            f"(league baseline {base:+.3f})"
                        )
                    self._try(ui, "Pair correlations", _pairs)

                def _lines():
                    hist = nf.LineHistory()
                    saved = hist.record(pool, team_map, s.slate_date or None)
                    st = hist.miss_stats(logs)
                    if st and "total_sd" in st:
                        params.total_sd = st["total_sd"]
                        params.margin_sd = st["margin_sd"]
                        ui.log(
                            f"Vegas miss (from {st['n']} saved games): total sd "
                            f"{st['total_sd']:.1f} (bias {st['total_bias']:+.1f}), "
                            f"margin sd {st['margin_sd']:.1f}"
                        )
                    else:
                        n_have = st["n"] if st else 0
                        ui.log(
                            f"Vegas miss: {saved} games saved to line_history.csv "
                            f"({n_have} matched so far; need 30) - using default total sd "
                            f"{params.total_sd:.0f}"
                        )
                self._try(ui, "Line history", _lines)

                if getattr(pool, "out_names", None):
                    self._try(ui, "Usage shift", lambda: nf.usage_shift_report(
                        pool, logs, pool.out_names, team_map, s.news_weight, ui.log))

                params.sigma_e_scale = float(np.clip(getattr(s, 'sigma_e_scale', 1.0), 0.5, 2.0))
                if s.calibrate_shape and empirical is not None and "boom_league" not in empirical:
                    _h = empirical_shape_from_history(
                        [p.name for p in pool.all_players()],
                        exclude=bool(getattr(s, "exclude_slate_id", "")), log=ui.log)
                    if _h:
                        empirical = dict(empirical, **_h)
                        ui.log(f"Shape baselines from your results ({_h['n']} player-games): "
                               f"boom {_h['boom_league']:.3f}, bust {_h['bust_league']:.3f}")
                if getattr(s, "calibrate_corr", False):
                    self._try(ui, "Correlation calibration", lambda: self._calibrate_corr(pool, params, empirical, s, ui))
                if s.calibrate_shape and empirical:
                    self._try(ui, "Shape calibration", lambda: self._calibrate(pool, params, empirical, ui))

            params.sigma_e_scale = float(np.clip(getattr(s, 'sigma_e_scale', 1.0), 0.5, 2.0))
            engine = self._pick_sim_engine(pool, rng, params, ui)
            sim = self._simulate(engine, pool, rng, logs, params, ui)

            if nn is not None:
                self._try(ui, "Availability", lambda: nn.apply_availability(
                    pool, sim.sims, rng, log=ui.log))

            game_summaries = engine.summarize_games(sim)
            ui.post("game_summary", game_summaries)
            for g in game_summaries:
                ui.log(
                    f"{g['game']} | {g['avg_a_score']:.1f}-{g['avg_b_score']:.1f} | "
                    f"Win% {g['a_win_pct']:.1%}/{g['b_win_pct']:.1%} | "
                    f"OT {g['ot_pct']:.1%} | {g['simulations']} sims"
                )

            TournamentMetrics.apply_player_metrics(pool, sim, s)
            diag = engine.diagnostics(sim, empirical)
            ui.log(diag)


            self.opt_scores = None
            self.optimal_lineups = []
            if s.optimal_sims > 0:
                ui.set_status("Optimal lineup %")
                result = OptimalLineups().compute(
                    pool, sim.sims, s, rng, s.optimal_sims, ui, stop=self.stop
                )
                if isinstance(result, tuple):
                    self.opt_scores, self.optimal_lineups = result
                else:
                    self.opt_scores = result
                for p in pool:
                    p.leverage = p.optimal_pct * 100 / max(p.ownership * 100, 0.5)
                top = sorted(pool, key=lambda p: -p.optimal_pct)[:8]
                ui.log("Optimal lineup %: "
                       + ", ".join(f"{p.name} {p.optimal_pct:.0%}" for p in top))
                if self.optimal_lineups:
                    ui.log(f"Optimal-sim lineups: {len(self.optimal_lineups)} unique "
                           f"from {s.optimal_sims} scripts")

            ui.post("pool", pool)
            if self.stop.is_set():
                raise StopRequested

            # ---- 4. contest field
            ui.set_status("Building contest field")
            
            # NEW: Full Contest Field Evaluation
            # If enabled, we generate a massive 20,000-entry field to calculate exact ROI,
            # instead of the default 3,000-entry approximation.
            actual_field_size = s.field_size
            if getattr(s, "use_full_contest_field", False):
                actual_field_size = 20000   # REVIEW: was min(max(entries, 20000), 20000) == 20000
                ui.log(f"Full Contest Sim: Scaling field to {actual_field_size:,} lineups (from {s.field_size:,}) for exact ROI")

            K = max(1, s.ownership_groups) if s.ownership_error > 0 else 1
            own_base = np.maximum(pool.array("ownership"), 1e-4)
            fields = []
            
            # PARALLEL UPGRADE: Split the massive field generation into chunks
            num_field_cores = max(1, (os.cpu_count() or 4) - 1)
            chunk_size = actual_field_size // num_field_cores
            
            _engine = os.environ.get("FIELD_ENGINE") or getattr(s, "field_engine", "legacy")
            _lgen = None
            if _engine == "learner":
                try:
                    import field_engine as _fe
                    _lgen = _fe.LearnerFieldGenerator()
                except Exception as _e:
                    ui.log(f"(learner field engine unavailable: {_e}; using the old field)")
                    _engine = "legacy"
            for _ in range(K):
                own_k = perturb_ownership(own_base, pool.team_idx, s.ownership_error, rng)
                
                if _lgen is not None:
                    try:
                        fields.append(_lgen.generate(pool, s, rng, actual_field_size, own_k, log=ui.log, stop=self.stop))
                        continue
                    except Exception as _e:
                        ui.log(f"(learner field engine failed: {_e}; using the old field)")
                        _engine = "legacy"
                        _lgen = None
                # If we don't have enough cores or the field is small, run normally
                if num_field_cores <= 1 or actual_field_size < 1000:
                    fields.append(FieldGenerator().generate(
                        pool, s, rng, actual_field_size, own_k, log=ui.log, stop=self.stop
                    ))
                else:
                    ui.log(f"Generating field of {actual_field_size:,} across {num_field_cores} cores...")
                    # REVIEW: seeds come from the pipeline rng (random when
                    # Settings.seed is None) and the remainder is spread out.
                    base_chunk, extra_chunk = divmod(actual_field_size, num_field_cores)
                    chunk_seeds = rng.integers(0, 2**31 - 1, size=num_field_cores)
                    tasks = []
                    for i in range(num_field_cores):
                        size_i = base_chunk + (1 if i < extra_chunk else 0)
                        tasks.append((pool, s, int(chunk_seeds[i]), size_i, own_k))
                    
                    with Pool(processes=num_field_cores) as p:
                        chunk_results = p.map(_run_field_chunk, tasks)
                        
                    # Concatenate the chunks into one massive field
                    fields.append(np.vstack(chunk_results))

            # NEW: Inject optimized clones and candidates to simulate real DFS players
            if _engine != "learner" and getattr(self, "optimal_lineups", None):
                opt_arr = np.array(self.optimal_lineups, dtype=np.int32)
                
                # Check if we have candidates to inject (requires moving the field generation later)
                if getattr(self, "cands", None):
                    cand_arr = np.array([c["slots"] for c in self.cands], dtype=np.int32)
                    sharp_pool = np.vstack([opt_arr, cand_arr])
                else:
                    sharp_pool = opt_arr

                num_clones = int(actual_field_size * min(1.0, max(0.0, float(getattr(s, "field_sharp_share", 0.60)))))
                if num_clones > 0 and len(sharp_pool) > 0:
                    for f in fields:
                        clone_indices = rng.integers(0, len(sharp_pool), size=num_clones)
                        n_slots = len(f)
                        n_inject = min(num_clones, n_slots)
                        if n_inject < num_clones:
                            print(f"WARNING: field only has {n_slots} slots, "
                                  f"injecting {n_inject} clones instead of {num_clones}")
                        f[-n_inject:] = sharp_pool[clone_indices[:n_inject]]
                    ui.log(f"Injected {num_clones:,} optimized/sharp clones into the field.")

            field_idx = fields[0]

            def _default_curve():
                return PayoutCurve(s.cash_pct, s.min_cash, s.payout_alpha, s.rake)
            
            curve = None
            if s.contest_entries > 0 and s.entry_fee > 0 and getattr(s, "payout_tiers_text", ""):
                try:
                    curve = PayoutTable(s.payout_tiers_text, s.contest_entries, s.entry_fee)
                    ui.log(f"Loaded custom payout table ({len(curve.rows)} tiers, {s.contest_entries:,} entries @ ${s.entry_fee:.2f})")
                except Exception as e:
                    ui.log(f"Failed to load custom payout table ({e})")
            
            if curve is None:
                try:
                    from payouts import make_curve
                    curve = make_curve(s, _default_curve, ui.log)
                except ImportError:
                    curve = _default_curve()
            psim = PortfolioSimulator(sim.sims, fields, curve)
            ui.log(
                f"Field: {K} ownership scenario(s) x {len(field_idx):,} synthetic lineups "
                f"(ownership error {s.ownership_error:.2f})"
            )
            self.context = dict(pool=pool, sim=sim, psim=psim, fields=fields, curve=curve,
                                id_map=id_map, rng=rng, logs=logs)
            if getattr(self, "stop_after_field", False):
                return None          # late swap only needs the simulation + field, not a new portfolio

            # ---- 5. candidates + selection
            ui.set_status("Optimizing")
            solver = "HiGHS (scipy)" if HAVE_HIGHS else "CBC (pulp)"
            ui.log(f"MILP solver: {solver}")

            model = LineupModel(pool, s)
            _R = _active_rules(pool, s)
            for _nt in _R["notes"]:
                ui.log("NOTE: " + _nt)
            if _R.get("gap_below_best_max", 0) > 0 and _R.get("best_lineup_proj") is not None:     # dec 5 (GB24)
                ui.log(f"Gap band: every lineup projects {_R['best_lineup_proj'] - _R['gap_below_best_max']:.1f}-"
                       f"{_R['best_lineup_proj'] - _R['gap_below_best_min']:.1f} (best possible lineup {_R['best_lineup_proj']:.1f})")
            _on = [k for k in _LINEUP_RULE_NAMES if _rule_on(_R, k)]
            if _on:
                _pj0 = pool.array("projection")
                _top0 = model.solve(_pj0, time_limit=20.0, mip_rel_gap=0.0)
                if _top0 is not None:
                    ui.log("Lineup rules on: " + ", ".join(_LINEUP_RULE_NAMES[k] for k in _on)
                           + f" - OK, the highest-projected lineup they allow is {float(_pj0[_top0].sum()):.1f}")
                    try:   # log only: how many lineups each ownership rule can fill under the Max Exposure cap
                        _cap_n = int(s.lineups)
                        _xp = float(getattr(s, "max_exposure", 1.0) or 1.0)
                        for _ok, _thr, _side in _OWN_RULES:
                            if _R[_ok] > 0:
                                _have = sum(1 for _p in pool.all_players() if _own_rule_hit(_p, _thr, _side, _R["own_split"]))
                                _room = int(_have * _xp * _cap_n / _R[_ok])
                                if _room < _cap_n:
                                    ui.log(f"NOTE: {_LINEUP_RULE_NAMES[_ok]} {_R[_ok]}: {_have} eligible players at {100 * _xp:.0f}% "
                                           f"Max Exposure can fill about {_room} of {_cap_n} lineups. Lower the minimum or raise Max Exposure.")
                    except Exception:
                        pass
                else:
                    from dataclasses import replace as _rp
                    _lbl = dict(_LINEUP_RULE_NAMES, min_lineup_projection="Min Lineup Proj Score",
                                min_lineup_ownership="Min Lineup Own", min_stack="Min stack")
                    _try = [(k, 0.0 if k == "min_player_projection" else (9 if k in _MAX_RULES else 0)) for k in _on]
                    _try += [(k, 0.0) for k in ("min_lineup_projection", "min_lineup_ownership")
                             if float(getattr(s, k, 0.0) or 0.0) > 0.0]
                    if getattr(s, "min_stack", 0):
                        _try.append(("min_stack", 0))
                    _fixes = []
                    for _k, _v in _try:
                        try:
                            if LineupModel(pool, _rp(s, **{_k: _v})).solve(_pj0, time_limit=20.0, mip_rel_gap=0.0) is not None:
                                _fixes.append(_lbl[_k])
                        except Exception:
                            pass
                    raise ValueError(
                        "No lineup satisfies all of your lineup rules at once (" + ", ".join(_lbl[k] for k, _ in _try) + "). "
                        + (("Switching off just one of these makes it solvable: " + ", ".join(_fixes) + ".") if _fixes
                           else "Switching off any single rule is not enough - loosen two or more."))
            _mp = float(getattr(s, "min_lineup_projection", 0.0) or 0.0)
            if _mp > 0.0:
                _pj = pool.array("projection")
                _top = model.solve(_pj, time_limit=20.0, mip_rel_gap=0.0)
                if _top is not None:
                    ui.log(f"Min lineup projected score {_mp:.1f}: OK - the highest-projected lineup your "
                           f"other settings allow is {float(_pj[_top].sum()):.1f}")
                else:
                    from dataclasses import replace as _replace
                    _free = LineupModel(pool, _replace(s, min_lineup_projection=0.0)).solve(
                        _pj, time_limit=20.0, mip_rel_gap=0.0)
                    _hint = (f" The highest-projected lineup your other settings allow is about "
                             f"{float(_pj[_free].sum()):.1f}." if _free is not None else "")
                    raise ValueError(f"No lineup reaches the Min Lineup Proj Score of {_mp:.1f}." + _hint
                                     + " Lower it, or loosen another setting.")
            gen = CandidateGenerator(pool, s, sim, rng, model)
            n = s.lineups
            cand_mult = max(1.0, float(s.candidate_mult))   # REVIEW: was unused

            cands = []
            total_rejected = 0
            # FIX: Use the actual number of simulations generated (sim.sims.shape[0]) 
            # instead of the requested setting (s.sims) to prevent shape mismatch
            q_all = np.empty((0, sim.sims.shape[0]), dtype=np.float32)
            chosen = []
            member = np.zeros((0, len(pool)), dtype=bool)   # REVIEW: defined even if round 1 yields nothing
            weights = None
            _dis = None      # dec 7 (owner "No build it now"): GB24+DIS - per-player in-house-vs-DFF disagreement (dis_filter.py)
            if float(getattr(s, "disagree_drop_low", 0.0) or 0.0) > 0.0:
                try:
                    import dis_filter as _disf
                    _dis = _disf.player_scores(pool, s, ui.log)      # None -> logged there; the build goes on without the filter
                except Exception as _e:
                    _dis = None
                    ui.log(f"Disagreement filter skipped ({type(_e).__name__}: {_e}); building without it.")

            for rnd in range(10): # Allow up to 10 rounds of generation
                needed = n - len(chosen)
                if needed <= 0:
                    break
                    
                # 1. Calculate current usage from the lineups ALREADY selected
                seed_usage = np.zeros(len(pool))
                if chosen:
                    for c_idx in chosen:
                        seed_usage[list(cands[c_idx]["key"])] += 1
                        
                ui.log(f"Round {rnd+1}: Need {needed} more lineups. Generating candidates...")
                
                # 2. Generate a new batch. We ask for 5x what we need so we have options.
                new, rej = gen.generate(
                    max(1, int(round(needed * cand_mult))),
                    [c["key"] for c in cands], ui, self.stop, seed_usage=seed_usage
                )
                total_rejected += rej
                if self.stop.is_set():
                    break
                # NEW: on round 1 only, inject the optimal-sims lineups as candidates.
                # Each one is by construction the best possible lineup for one
                # specific game script, so they give the portfolio builder direct
                # access to "one perfect lineup per scenario" instead of hoping
                # that the MILP's noisy objective happens to find them.
                if rnd == 0 and self.optimal_lineups:
                    existing = {c["key"] for c in cands} | {c["key"] for c in new}
                    validator = Validator()
                    injected = 0
                    skipped = 0
                    for lu in self.optimal_lineups:
                        key = tuple(sorted(lu))
                        if key in existing:
                            continue
                        # OptimalLineups builds with salary_floor=0 and
                        # max_per_team=len(slots) so its output can violate the
                        # real portfolio's hard constraints. Re-validate against
                        # the actual settings before injecting as candidates.
                        if validator.validate_lineup(pool, lu, s):
                            skipped += 1
                            continue
                        existing.add(key)
                        new.append({"slots": list(lu), "key": key})
                        injected += 1
                    if injected or skipped:
                        ui.log(
                            f"Injected {injected} optimal-sim lineups as candidates "
                            f"({len(self.optimal_lineups) - injected - skipped} already present, "
                            f"{skipped} skipped for failing portfolio constraints)"
                        )
                
                
                if not new:
                    break

                cands += new
                ui.log(f"Candidates: {len(cands)} total (round {rnd + 1})")
                ui.set_status("Scoring candidates vs field")

                # 3. Score the new candidates against the field
                idx_new = np.array([c["slots"] for c in new], dtype=np.int32)
                q_new = psim.finish_pct(lineup_scores(sim.sims, idx_new))
                q_all = np.vstack([q_all, q_new])
                P = psim.payouts(q_all)

                # 4. Rebuild the member matrix for the expanded candidate pool
                member = np.zeros((len(cands), len(pool)), dtype=bool)
                for r, c in enumerate(cands):
                    member[r, list(c["key"])] = True

                # 5. Re-run the portfolio selection
                ui.set_status("Selecting portfolio")
                weights = self._construction_weights(pool, cands, s)
                if _dis is not None:     # dec 7 (GB24+DIS): pick only from the kept candidates; short -> the next round makes more
                    _ix = np.flatnonzero(_disf.keep_rows(member, _dis, float(s.disagree_drop_low)))
                    chosen = [int(_ix[c]) for c in PortfolioBuilder().select(P[_ix], member[_ix], n, s, pool,
                                                                            None if weights is None else weights[_ix], log=ui.log)]
                else:
                    chosen = PortfolioBuilder().select(P, member, n, s, pool, weights, log=ui.log)

                # Update the UI stats
                ui.stats(lineups=len(cands), accepted=len(chosen), rejected=total_rejected)

                if len(chosen) >= n or self.stop.is_set():
                    break
                ui.log(f"Round {rnd+1} selected {len(chosen)}/{n} lineups. Continuing...")

            _dis_full = _dis_ix = None
            if _dis is not None and len(cands):   # dec 7 (GB24+DIS): from here on the build only sees the kept candidates
                _keep = _disf.keep_rows(member, _dis, float(s.disagree_drop_low))
                _ix = np.flatnonzero(_keep)
                _dis_full, _dis_ix = (cands, P, member, q_all, weights), _ix
                _pos = {int(j): r for r, j in enumerate(_ix)}
                cands = [cands[j] for j in _ix]
                P, member, q_all = P[_ix], member[_ix], q_all[_ix]
                weights = None if weights is None else weights[_ix]
                chosen = [_pos[int(c)] for c in chosen if int(c) in _pos]
                ui.log(f"Disagreement filter: kept {len(_ix)} of {len(_keep)} candidates; {len(chosen)} of {n} lineups picked from them.")
            if 0 < len(chosen) < n and not self.stop.is_set():
                ui.log(f"Short by {n - len(chosen)} lineups. Relaxing max_overlap to fill the portfolio...")
                for relax_overlap in range(s.max_overlap + 1, len(s.slots())):
                    from dataclasses import replace
                    relaxed_s = replace(s, max_overlap=relax_overlap)
                    c2 = PortfolioBuilder().select(P, member, n, relaxed_s, pool, weights)
                    if len(c2) >= n:
                        chosen = c2[:n]
                        ui.log(f"Successfully filled {n} lineups (relaxed max overlap to {relax_overlap}).")
                        break
                    chosen = c2  # Keep the best we can get

            if len(chosen) < n:
                ui.log(
                    f"Built {len(chosen)} of {n} lineups under your limits. "
                    "Raise candidate multiplier, max exposure, or max overlap for more."
                )

            if not chosen:
                if self.stop.is_set():
                    raise StopRequested
                raise RuntimeError(
                    "No lineups could be built - check salary floor, exposure "
                    "caps and roster format"
                )

            # ---- HYBRID MODE: split into cash half + lottery half ----
            # When portfolio_mode == "hybrid", we re-run selection twice from the
            # SAME candidate pool: once with the cash objective (ev), once with the
            # lottery objective (lottery_top05). We then merge the two halves,
            # enforcing no-overlap across the whole portfolio.
            if getattr(s, "portfolio_mode", "uniform") == "hybrid":
                n_cash = int(round(n * float(getattr(s, "hybrid_cash_share", 0.60))))
                n_lottery = n - n_cash
                ui.log(
                    f"Hybrid mode: {n_cash} cash-targeted + {n_lottery} lottery-targeted "
                    f"(top {getattr(s, 'hybrid_lottery_pct', 0.05)*100:.0f}% of field)"
                )
                from dataclasses import replace as _replace
                cash_settings = _replace(s, contest_objective="ev")
                lottery_settings = _replace(s, contest_objective="lottery_top05")

                cash_chosen = PortfolioBuilder().select(
                    P, member, n_cash, cash_settings, pool, weights
                )
                ui.log(f"  cash half: selected {len(cash_chosen)}/{n_cash}")

                # Lottery half: ban any candidate that's already in cash half
                cash_keys = {cands[c]["key"] for c in cash_chosen}
                lottery_member = member.copy()
                for i, c in enumerate(cands):
                    if c["key"] in cash_keys:
                        lottery_member[i, :] = False
                lottery_chosen = PortfolioBuilder().select(
                    P, lottery_member, n_lottery, lottery_settings, pool, weights, log=ui.log
                )
                ui.log(f"  lottery half: selected {len(lottery_chosen)}/{n_lottery}")

                # Merge with cross-half overlap enforcement.
                # Iterate lottery picks in order; drop any that violate max_overlap
                # with an already-kept cash pick; then refill from remaining
                # candidates if we're short.
                max_ov = int(s.max_overlap)
                merged = list(cash_chosen)
                cash_keys_final = {cands[c]["key"] for c in merged}

                dropped = 0
                for lc in lottery_chosen:
                    lk = cands[lc]["key"]
                    clash = False
                    for k in cash_keys_final:
                        shared = len(set(lk) & set(k))
                        if shared > max_ov:
                            clash = True
                            break
                    if not clash:
                        # also check against already-added lottery picks
                        for m in merged:
                            if len(set(lk) & set(cands[m]["key"])) > max_ov:
                                clash = True
                                break
                    if not clash:
                        merged.append(lc)
                    else:
                        dropped += 1

                if dropped:
                    ui.log(f"  dropped {dropped} lottery picks that violated max_overlap; refilling")

                # Refill from remaining candidates if short.
                # IMPORTANT: the refill must honor BOTH max_overlap AND the
                # per-player exposure cap. Cash half caps RJ at 40 (0.45*90),
                # lottery half at 27 (0.45*60), so merged pre-refill is fine.
                # Without an exposure check here, the refill can push a single
                # player (e.g. RJ Barrett) from 44.6% to 53%, violating the
                # global cap that Validator enforces.
                if len(merged) < n:
                    used = set(merged)
                    # NEW: track exposure counts on the merged portfolio
                    from collections import Counter as _Counter
                    merged_counts = _Counter(
                        i for c in merged for i in cands[c]["key"]
                    )
                    max_cnt_refill = np.array([
                        int(math.floor(
                            (p.max_exposure if p.max_exposure is not None
                             else s.max_exposure) * n + 1e-9
                        ))
                        for p in pool.all_players()
                    ])
                    filler = PortfolioBuilder().select(
                        P, member, n, s, pool, weights
                    )
                    for c in filler:
                        if c in used:
                            continue
                        # NEW: exposure check — skip any candidate that would
                        # push a player over their global cap
                        would_exceed = any(
                            merged_counts[i] + 1 > max_cnt_refill[i]
                            for i in cands[c]["key"]
                        )
                        if would_exceed:
                            continue
                        # overlap check against everything in merged
                        ok = True
                        for m in merged:
                            if len(set(cands[c]["key"]) & set(cands[m]["key"])) > max_ov:
                                ok = False
                                break
                        if ok:
                            merged.append(c)
                            used.add(c)
                            for i in cands[c]["key"]:
                                merged_counts[i] += 1
                            if len(merged) >= n:
                                break

                chosen = merged[:n]
                ui.log(
                    f"  hybrid merge: {len(chosen)}/{n} lineups "
                    f"(kept cash={len(cash_chosen)}, lottery={len(chosen)-len(cash_chosen)})"
                )

            import avg_targets as _avt0
            _avg_on = _avt0.is_on(s)
            if _avg_on and chosen:
                try:
                    import avg_targets as _avt
                    chosen = _avt.apply_targets(chosen, cands, P, member, pool, s, weights, _select_portfolio, ui.log)
                except Exception as _e:      # never let the optional step break a build
                    ui.log(f"Average targets skipped ({type(_e).__name__}: {_e}); using the normal portfolio.")
                if float(getattr(s, "own_bump", 0.0) or 0.0) > 0.0:
                    ui.log("Ownership bump skipped: the average targets are on and set the portfolio's ownership mix.")
            elif float(getattr(s, "own_bump", 0.0) or 0.0) > 0.0 and chosen:
                chosen = _own_bump(chosen, cands, P, member, pool, s, weights, ui.log)
                _plus = max(int(getattr(s, "own_bump_overlap_plus", 0) or 0), 0)
                if _plus > 0:
                    from dataclasses import replace as _rep_s
                    s = _rep_s(s, max_overlap=int(s.max_overlap) + _plus)
                    ui.log(f"Ownership bump: Max Overlap for the finished portfolio is now {int(s.max_overlap)} (raised by {_plus} for the bump).")
            if int(getattr(s, "core_players", 0) or 0) > 0 and chosen and not self.stop.is_set():   # dec 6: core players + everyone else capped
                ui.set_status("Core players: picking the portfolio again")
                _ci = {}
                chosen = _core_rest_reselect(chosen, cands, P, member, pool, s, weights, n, ui.log, info=_ci)
                if _ci.get("core") is not None and 0 < len(chosen) < n and not self.stop.is_set():
                    # dec 6 TOP-UP (owner: "Yes add the top up"): the re-pick is short -> build NEW candidates under the new caps
                    # (same pool, sims and field; the generator steers away from players near their cap), like a second
                    # build, up to 5 rounds. App only: the backtest cannot generate candidates, so its core setups stay short.
                    _pl_all = pool.all_players()
                    _core_set = set(_ci["core"])
                    _capped = []
                    for _j, _p in enumerate(_pl_all):
                        if _j not in _core_set and _p.max_exposure is None:
                            _p.max_exposure = float(_ci["rest"])
                            _capped.append(_p)
                    _n0, _t0 = len(chosen), time.time()
                    try:
                        for _rnd in range(5):
                            if len(chosen) >= n or self.stop.is_set():
                                break
                            _seed = np.zeros(len(pool))
                            for _c in chosen:
                                _seed[list(cands[_c]["key"])] += 1
                            ui.set_status(f"Core players: top-up round {_rnd + 1}")
                            _new, _rej = gen.generate(max(1, int(round((n - len(chosen)) * cand_mult))),
                                                      [c["key"] for c in cands], ui, self.stop, seed_usage=_seed)
                            total_rejected += _rej
                            if not _new or self.stop.is_set():
                                break
                            cands += _new
                            _idx = np.array([c["slots"] for c in _new], dtype=np.int32)
                            q_all = np.vstack([q_all, psim.finish_pct(lineup_scores(sim.sims, _idx))])
                            P = psim.payouts(q_all)
                            member = np.zeros((len(cands), len(pool)), dtype=bool)
                            for _r, _c in enumerate(cands):
                                member[_r, list(_c["key"])] = True
                            weights = self._construction_weights(pool, cands, s)
                            _c2 = list(_select_portfolio(P, member, cands, n, s, pool, weights))
                            if len(_c2) >= len(chosen):
                                chosen = _c2
                            ui.log(f"Core players top-up round {_rnd + 1}: {len(_new)} new candidates -> {len(chosen)} of {n} lineups")
                        if 0 < len(chosen) < n and not self.stop.is_set():
                            from dataclasses import replace as _rep_t
                            for _ro in range(int(s.max_overlap) + 1, len(s.slots())):
                                _c3 = list(_select_portfolio(P, member, cands, n, _rep_t(s, max_overlap=_ro), pool, weights))
                                if len(_c3) >= n:
                                    chosen = _c3[:n]
                                    ui.log(f"Core players top-up: filled {n} lineups by relaxing Max Overlap to {_ro}.")
                                    break
                        _rest_eff = float(_ci["rest"])
                        if 0 < len(chosen) < n and not self.stop.is_set() and _capped:
                            # dec 6 CAP RAISE (owner "Yes": "raise everyone else's cap 5 pts at a time until 150 fit, app only, logged").
                            # Still short after the top-up -> everyone else's cap +5 pts per step, up to Max Exposure; same candidates;
                            # each step: normal Max Overlap first, then the same relaxation; stop at the first step that fills n.
                            from dataclasses import replace as _rep_r
                            _top_r = float(getattr(s, "max_exposure", 1.0) or 1.0)
                            _r0, _steps, _k = float(_ci["rest"]), [], 1
                            while len(chosen) < n and not self.stop.is_set():
                                _r = min(_top_r, round(_r0 + 0.05 * _k, 4))
                                if _r <= _r0 + 1e-9:
                                    break
                                ui.set_status(f"Core players: everyone else's cap raised to {100 * _r:.0f}%")
                                for _p in _capped:
                                    _p.max_exposure = _r
                                _c4 = list(_select_portfolio(P, member, cands, n, s, pool, weights))
                                _how = ""
                                if len(_c4) < n:
                                    for _ro in range(int(s.max_overlap) + 1, len(s.slots())):
                                        _c5 = list(_select_portfolio(P, member, cands, n, _rep_r(s, max_overlap=_ro), pool, weights))
                                        if len(_c5) >= n:
                                            _c4, _how = _c5[:n], f" (Max Overlap {_ro})"
                                            break
                                _steps.append(f"{100 * _r:.0f}%: {min(len(_c4), n)}{_how}")
                                if len(_c4) > len(chosen):
                                    chosen, _rest_eff = _c4[:n], _r
                                if _r >= _top_r - 1e-9:
                                    break
                                _k += 1
                            for _p in _capped:
                                _p.max_exposure = _rest_eff
                            ui.log(f"Core players cap raise (top-up still short): everyone else {100 * _r0:.0f}% -> " + ", ".join(_steps)
                                   + f" | {'filled' if len(chosen) >= n else 'kept'} {len(chosen)} of {n} lineups with everyone else at "
                                   + f"{100 * _rest_eff:.0f}% (set {100 * _r0:.0f}%).")
                        import avg_targets as _avt_t
                        if chosen and _avt_t.is_on(s) and len(chosen) > _n0:
                            try:
                                chosen = _avt_t.apply_targets(chosen, cands, P, member, pool, s, weights, _select_portfolio, ui.log)
                            except Exception as _e:
                                ui.log(f"Core players top-up: average targets skipped ({type(_e).__name__}: {_e}).")
                        ui.log(f"Core players top-up: {_n0} -> {len(chosen)} of {n} lineups in {time.time() - _t0:.0f}s "
                               f"(everyone else capped at {100 * _rest_eff:.0f}%"
                               + (f", raised from {100 * float(_ci['rest']):.0f}%" if _rest_eff > float(_ci['rest']) + 1e-9 else "") + ").")
                    except Exception as _e:
                        ui.log(f"Core players top-up stopped ({type(_e).__name__}: {_e}); keeping {len(chosen)} lineups.")
                    finally:
                        for _p in _capped:
                            _p.max_exposure = None
            _rl = [nm for nm, on in (
                ("Min Lineup Proj Score", float(getattr(s, "min_lineup_projection", 0.0) or 0.0) > 0.0),
                ("Min Lineup Own", float(getattr(s, "min_lineup_ownership", 0.0) or 0.0) > 0.0)) if on]
            _Rl = _active_rules(pool, s)
            _rl += [_LINEUP_RULE_NAMES[k] for k in _LINEUP_RULE_NAMES if _rule_on(_Rl, k)]
            if len(chosen) < n and _rl:
                ui.log(f"NOTE: only {len(chosen)} of {n} lineups fit under your limits with these lineup rules on: "
                       f"{', '.join(_rl)}. Raise Max Overlap by 1-2, or loosen one of the rules.")
            if _dis_full is not None and 0 < len(chosen) < n and not self.stop.is_set():
                # dec 7 (owner: replace only the missing lineups): keep every GB24+DIS pick, fill ONLY the shortfall from the
                # candidates the filter dropped (Max Exposure and Max Overlap kept; Max Overlap relaxed one step at a time only
                # if still short, as the normal build does)
                if len(cands) != len(_dis_ix):
                    ui.log(f"Disagreement filter: {len(chosen)} of {n} lineups; no fill (the candidate list changed after the filter).")
                else:
                    from dataclasses import replace as _rp_f
                    _fc, _fP, _fm, _fq, _fw = _dis_full
                    _have = [int(_dis_ix[c]) for c in chosen]
                    _hs, _n0 = set(_have), len(_have)
                    _kept = set(int(x) for x in _dis_ix)
                    _drop = np.array([j for j in range(len(_fc)) if j not in _kept], dtype=int)
                    _cnt = np.zeros(len(pool), dtype=int)
                    for _c in _have:
                        _cnt[list(_fc[_c]["key"])] += 1
                    _capx = np.array([int(math.floor((p.max_exposure if p.max_exposure is not None else s.max_exposure) * n + 1e-9))
                                      for p in pool.all_players()])
                    _ov_used = int(s.max_overlap)
                    for _ov in range(int(s.max_overlap), len(s.slots())):
                        if len(_have) >= n or not len(_drop):
                            break
                        _ov_used = _ov
                        _order = [int(_drop[c]) for c in PortfolioBuilder().select(
                            _fP[_drop], _fm[_drop], n, _rp_f(s, max_overlap=_ov), pool, None if _fw is None else _fw[_drop])]
                        for _c in _order:
                            if _c in _hs:
                                continue
                            _k = list(_fc[_c]["key"])
                            if np.any(_cnt[_k] + 1 > _capx[_k]):
                                continue
                            if any(len(set(_k) & set(_fc[_m]["key"])) > _ov for _m in _have):
                                continue
                            _have.append(_c)
                            _hs.add(_c)
                            _cnt[_k] += 1
                            if len(_have) >= n:
                                break
                    cands, P, member, q_all, weights = _fc, _fP, _fm, _fq, _fw
                    chosen = _have
                    ui.log(f"NOTE: Disagreement filter: {_n0} of {n} lineups fit with it; kept all {_n0} and filled {len(_have) - _n0} "
                           f"from the dropped candidates (Max Overlap {_ov_used}) -> {len(_have)} of {n}.")
            lineups = [cands[c]["slots"] for c in chosen]

            # ---- 6. validate
            ui.set_status("Validating")
            validation = Validator().validate_portfolio(
                pool, lineups, s, id_map if id_map else None
            )
            for e in validation["errors"][:20]:
                ui.log(f"VALIDATION ERROR: {e}")
            for w in validation["warnings"][:20]:
                ui.log(f"warning: {w}")
            ui.log(
                "Validation: "
                + ("PASSED" if not validation["errors"]
                   else f"{len(validation['errors'])} problem(s)")
            )

            # ---- 7. portfolio simulation
            ui.set_status("Simulating portfolio")
            q = q_all[chosen]
            pay = psim.payouts(q)
            stats = self._lineup_stats(pool, lineups, q, pay, sim)
            report = self._report(pool, lineups, q, pay, stats, diag, s, time.time() - t0)

            res = Results(pool, lineups, stats, report, validation, id_map)
            res.news_capture = getattr(self, "_news_capture", None)
            ui.post("report", report)
            ui.post("done", res)
            ui.set_status(f"Done - {len(lineups)} lineups in {time.time() - t0:.0f}s")
            return res
        except StopRequested:
            ui.log("Pipeline stopped by user.")
            ui.post("stopped", None)
            return None

    def _lineup_stats(self, pool, lineups, q, pay, sim):
        players = pool.all_players()
        proj = pool.array("projection")
        sal = pool.array("salary")
        own = pool.array("ownership")

        scorer = ConstructionScorer(self.s.contest_type)
        out = []

        for k, lu in enumerate(lineups):
            salary_used = float(sal[lu].sum())
            ownership_sum = float(own[lu].sum() * 100)
            team_counts = Counter(players[i].team for i in lu)
            max_team_stack = max(team_counts.values())
            stud_count = sum(1 for i in lu if players[i].salary >= 9000)
            game_totals = [players[i].total for i in lu if players[i].total]
            avg_game_total = np.mean(game_totals) if game_totals else 0

            construction_score = scorer.score(
                salary_used=salary_used,
                ownership_sum=ownership_sum,
                stud_count=stud_count,
                max_team_stack=max_team_stack,
                avg_game_total=avg_game_total,
            )

            out.append({
                "salary": salary_used,
                "proj": float(proj[lu].sum()),
                "own": ownership_sum,
                "top1": float((q[k] <= 0.01).mean()),
                "roi": float(pay[k].mean() - 1),
                "teams": max_team_stack,
                "construction": construction_score,
            })

        # FIX: compute correlation per-lineup instead of the full (N, N)
        # matrix. The old approach was O(N^2 * S); this is O(lineups * k^2 * S)
        # which is ~10x faster on a normal-size slate and avoids the (N,N)
        # allocation entirely.
        iu = np.triu_indices(len(lineups[0]), 1)
        for k, lu in enumerate(lineups):
            sub_sims = sim.sims[:, lu]
            c = np.corrcoef(sub_sims.T)
            sub = c[iu]
            lineup_sd = float(sub_sims.sum(1).std())
            indep_sd = float(np.sqrt(sub_sims.var(0).sum()))
            out[k]["corr"] = float(sub.mean())
            out[k]["lift"] = lineup_sd / max(indep_sd, 1e-9)

        return out

    def _report(self, pool, lineups, q, pay, stats, diag, s, elapsed):
        n = len(lineups)
        players = pool.all_players()
        port = pay.sum(0) / n
        any1 = (q.min(0) <= 0.01).mean()
        any01 = (q.min(0) <= 0.001).mean()
        counts = Counter(i for lu in lineups for i in lu)
        top = counts.most_common(12)
        stack = Counter(st["teams"] for st in stats)

        actual_f = getattr(self.context.get("psim"), "F", s.field_size) if getattr(self, "context", None) else s.field_size
        lines = [
            "PORTFOLIO SIMULATION",
            "-" * 60,
            f"Lineups:                      {n}",
            f"Sims / field size:            {s.sims:,} / {actual_f:,}",
            f"Expected ROI (model):         {port.mean() - 1:+.1%}",
            f"P(at least one top 1% lineup):   {any1:.1%}",
            f"P(at least one top 0.1% lineup): {any01:.1%}",
            f"Median best finish percentile:   {np.median(q.min(0)):.2%}",
            f"Avg lineup projection:        {np.mean([x['proj'] for x in stats]):.1f}"
            + (f"   (min lineup projection {s.min_lineup_projection:.1f})"
               if float(getattr(s, "min_lineup_projection", 0.0) or 0.0) > 0 else ""),
            f"Next-pass minimum (avg + 3):  {np.mean([x['proj'] for x in stats]) + 3:.1f}",
            f"Avg lineup ownership sum:     {np.mean([x['own'] for x in stats]):.0f}%",
            f"Avg salary used:              ${np.mean([x['salary'] for x in stats]):,.0f}",
            f"Unique players used:          {len(counts)}",
            f"Avg construction score:       {np.mean([x['construction'] for x in stats]):.0f}"
            f"   (weight {s.construction_weight:.2f}, {s.contest_type})",
            f"Avg lineup correlation:       {np.mean([x['corr'] for x in stats]):+.3f}"
            f"   (variance lift x{np.mean([x['lift'] for x in stats]):.2f} vs independent players)",
            "",
            "Max players from one team: "
            + ", ".join(f"{k}: {v}" for k, v in sorted(stack.items())),
            "",
            "TOP EXPOSURES",
        ]

        for i, c in top:
            p = players[i]
            lines.append(
                f"  {p.name:24s} {c / n:5.0%}   own {p.ownership:5.1%}   "
                f"proj {p.projection:5.1f}   ${p.salary:,.0f}"
            )

        opt = getattr(self, "opt_scores", None)
        if opt is not None and len(opt):
            lines += ["", "OPTIMAL LINEUP (best possible each simulated slate)",
                      f"  median {np.median(opt):.0f}   90th pct {np.percentile(opt, 90):.0f}   "
                      f"99th pct {np.percentile(opt, 99):.0f}   ({len(opt)} slates)"]

        lines += ["", diag, "", f"Run time: {elapsed:.0f}s", "",
                  "NOTE: the field and payout curve are models. ROI numbers are for",
                  "ranking strategies against each other, not a promise of results."]
        return "\n".join(lines)


# ==================================================
# PROJECTION ACCURACY: learned correction + source blending (optional)
# ==================================================

PROJ_DIR = "projection_data"
PROJ_TRAIN_FILE = os.path.join(PROJ_DIR, "projection_training.csv")

TEAM_ALIAS = {
    "GS": "GSW", "NO": "NOP", "NY": "NYK", "PHO": "PHX", "SA": "SAS",
    "BRK": "BKN", "CHO": "CHA", "UTH": "UTA", "WSH": "WAS",
}

PROJ_FEATURES = [
    "salary", "projection", "value", "game_total", "spread", "abs_spread",
    "implied", "is_fav", "proj_pct", "n_games",
    "is_pg", "is_sg", "is_sf", "is_pf", "is_c", "n_pos",
    "dvp_rank", "l5", "l10", "szn",
    "proj_minus_l5", "proj_minus_l10", "proj_minus_szn", "proj_over_l10",
    "team_days_since", "team_b2b", "team_games7", "team_pace",
    "opp_days_since", "opp_b2b", "opp_pace", "opp_def",
    "pl_min_l5", "pl_min_l10", "pl_min_szn", "min_trend",
    "pl_fp_l5", "pl_fp_l10", "pl_fp_szn", "pl_fp_sd10", "pl_fppm_l10",
    "pl_games", "proj_minus_pl_l10",
]

_LOG_FEATURES = [
    "team_days_since", "team_b2b", "team_games7", "team_pace",
    "opp_days_since", "opp_b2b", "opp_pace", "opp_def",
    "pl_min_l5", "pl_min_l10", "pl_min_szn", "min_trend",
    "pl_fp_l5", "pl_fp_l10", "pl_fp_szn", "pl_fp_sd10", "pl_fppm_l10",
    "pl_games",
]


def cut_logs_asof(logs, asof):
    """REVIEW: drop game-log rows dated on/after `asof` (YYYY-MM-DD) so an old slate is only
    simulated with what was known before it.  No-op when asof is blank."""
    if logs is None or not asof:
        return logs
    try:
        if "game_date" in logs.columns:
            return logs[logs["game_date"] < pd.Timestamp(asof)]
    except Exception:
        pass
    return logs


def load_cached_logs(cache_dir="nba_cache", asof=""):
    try:
        import glob
        import nba_feed as nf
        paths = sorted(glob.glob(os.path.join(cache_dir, "player_logs_*.csv")))
        if not paths:
            return None
        raw = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
        return cut_logs_asof(nf.prepare_logs(raw), asof)
    except Exception:
        return None


def slate_asof_date(slate_path):
    """REVIEW: the game date (YYYY-MM-DD) of a slate file, or "" when it has none.  Used as the
    `asof_date` for backtests so game logs on/after that day are never used."""
    try:
        sd = pd.read_csv(slate_path)
        col = [c for c in sd.columns if str(c).strip().lower() == "game_date"]
        if col:
            d = pd.to_datetime(sd[col[0]], errors="coerce").dropna()
            if len(d):
                return d.iloc[0].strftime("%Y-%m-%d")
    except Exception:
        pass
    return ""


def build_time_availability(slate_path, log=print):
    """REVIEW: availability exactly as it stood when an archived run was built: no hindsight
    from the results file and no current news.

    Every archived run saves pool.csv, the pool AFTER injury / news / template filters.  A
    player who is in the slate file (and above the min_projection that run used) but missing
    from pool.csv had been ruled out by then.  Returns (overrides, info); overrides maps
    player name -> 0.0 (out) or 1.0, or (None, reason) when the folder has no usable pool.csv."""
    folder = os.path.dirname(slate_path)
    pool_csv = os.path.join(folder, "pool.csv")
    if not os.path.exists(pool_csv):
        return None, "this run folder has no pool.csv (older archive)"
    try:
        built = pd.read_csv(pool_csv)
        col = next((c for c in built.columns if str(c).strip().lower() in ("name", "player", "nickname")), None)
        if col is None:
            return None, "pool.csv has no name column"
        built_keys = {name_key(str(n)) for n in built[col].dropna()}
        orig_min = 0.0
        sj = os.path.join(folder, "settings.json")
        if os.path.exists(sj):
            try:
                with open(sj, "r", encoding="utf-8") as f:
                    orig_min = float(json.load(f).get("min_projection", 0.0) or 0.0)
            except Exception:
                orig_min = 0.0
        s0 = Settings()
        s0.min_projection = 0.0
        s0.use_news = False
        players = DataLoader().load_slate(slate_path, s0, lambda *a: None).all_players()
        overrides, removed = {}, []
        for p in players:
            gone = p.projection >= orig_min - 1e-9 and name_key(p.name) not in built_keys
            overrides[p.name] = 0.0 if gone else 1.0
            if gone:
                removed.append((p.name, float(p.projection)))
        if players and len(removed) > 0.5 * len(players):
            return None, (f"pool.csv is missing {len(removed)} of {len(players)} players; "
                          f"it does not look like the same slate")
        removed.sort(key=lambda t: -t[1])
        return overrides, {"n_removed": len(removed), "n_players": len(players),
                           "orig_min_projection": orig_min, "removed": removed}
    except Exception as e:
        return None, f"could not read the archived pool ({type(e).__name__}: {e})"


def _nba_team(t):
    t = str(t).strip().upper()
    return TEAM_ALIAS.get(t, t)


def logs_context_features(pool, logs, date=None):
    players = pool.all_players()
    out = pd.DataFrame(np.nan, index=range(len(players)), columns=_LOG_FEATURES)
    if logs is None or len(logs) == 0:
        return out
    date = pd.Timestamp(date) if date is not None else pd.Timestamp(dt.date.today())
    L = logs[logs["game_date"] < date]
    if len(L) == 0:
        return out

    tg = (
        L.groupby(["team_abbreviation", "game_id"])
        .agg(gdate=("game_date", "first"), pts=("pts", "sum"), fp=("fp", "sum"))
        .reset_index()
    )
    tg["game_pts"] = tg.groupby("game_id")["pts"].transform("sum")
    tg["game_fp"] = tg.groupby("game_id")["fp"].transform("sum")
    tg["fp_allowed"] = tg["game_fp"] - tg["fp"]
    league_fp = tg["fp"].mean()

    team = {}
    for t, g in tg.sort_values("gdate").groupby("team_abbreviation"):
        last = g["gdate"].iloc[-1]
        since = (date - last).days
        team[t] = {
            "days_since": since,
            "b2b": 1.0 if since == 1 else 0.0,
            "games7": float((g["gdate"] >= date - pd.Timedelta(days=7)).sum()),
            "pace": float(g["game_pts"].tail(10).mean()),
            "def": float(g["fp_allowed"].tail(15).mean() - league_fp),
        }

    keys = {name_key(p.name) for p in players}
    groups = {k: g.sort_values("game_date")
              for k, g in L[L["key"].isin(keys)].groupby("key")}

    for i, p in enumerate(players):
        tm = team.get(_nba_team(p.team))
        op = team.get(_nba_team(p.opponent))
        if tm:
            out.at[i, "team_days_since"] = tm["days_since"]
            out.at[i, "team_b2b"] = tm["b2b"]
            out.at[i, "team_games7"] = tm["games7"]
            out.at[i, "team_pace"] = tm["pace"]
        if op:
            out.at[i, "opp_days_since"] = op["days_since"]
            out.at[i, "opp_b2b"] = op["b2b"]
            out.at[i, "opp_pace"] = op["pace"]
            out.at[i, "opp_def"] = op["def"]

        g = groups.get(name_key(p.name))
        if g is None or len(g) == 0:
            continue
        g = g.tail(40)
        m5 = g["min"].tail(5).mean()
        m10 = g["min"].tail(10).mean()
        msz = g["min"].mean()
        out.at[i, "pl_min_l5"] = m5
        out.at[i, "pl_min_l10"] = m10
        out.at[i, "pl_min_szn"] = msz
        out.at[i, "min_trend"] = m5 - msz
        out.at[i, "pl_fp_l5"] = g["fp"].tail(5).mean()
        out.at[i, "pl_fp_l10"] = g["fp"].tail(10).mean()
        out.at[i, "pl_fp_szn"] = g["fp"].mean()
        out.at[i, "pl_fp_sd10"] = g["fp"].tail(10).std()
        out.at[i, "pl_fppm_l10"] = g["fp"].tail(10).sum() / max(g["min"].tail(10).sum(), 1.0)
        out.at[i, "pl_games"] = len(g)

    return out


def projection_features(pool, logs=None, n_slots=9):
    players = pool.all_players()
    n = len(players)
    sal = np.array([p.salary for p in players], dtype=float)
    proj = np.array([_raw_proj(p) for p in players], dtype=float)
    tot = pool.game_total[pool.game_idx]
    spread = np.array([p.spread if p.spread is not None else 0.0 for p in players])

    def ex(key):
        return np.array([
            (getattr(p, "extra", None) or {}).get(key, np.nan) for p in players
        ], dtype=float)

    l5, l10, szn = ex("l5_fppg_avg"), ex("l10_fppg_avg"), ex("szn_fppg_avg")
    implied = ex("implied_team_score")
    implied = np.where(np.isnan(implied), tot / 2 - spread / 2, implied)

    f = pd.DataFrame(index=range(n))
    f["salary"] = sal
    f["projection"] = proj
    f["value"] = proj / np.maximum(sal / 1000, 1.0)
    f["game_total"] = tot
    f["spread"] = spread
    f["abs_spread"] = np.abs(spread)
    f["implied"] = implied
    f["is_fav"] = (spread < 0).astype(int)
    f["proj_pct"] = (pd.Series(proj).rank().values - 1) / max(n - 1, 1)
    f["n_games"] = len(pool.game_teams)

    for pos in ("PG", "SG", "SF", "PF", "C"):
        f[f"is_{pos.lower()}"] = [1 if pos in p.positions else 0 for p in players]

    f["n_pos"] = [len(p.positions) for p in players]
    f["dvp_rank"] = ex("l5_dvp_rank")
    f["l5"], f["l10"], f["szn"] = l5, l10, szn
    f["proj_minus_l5"] = proj - l5
    f["proj_minus_l10"] = proj - l10
    f["proj_minus_szn"] = proj - szn
    f["proj_over_l10"] = proj / np.where(l10 > 1, l10, np.nan)

    ctx = logs_context_features(pool, logs, getattr(pool, "slate_date", None))
    for c in _LOG_FEATURES:
        f[c] = ctx[c].values
    f["proj_minus_pl_l10"] = proj - f["pl_fp_l10"].values

    return f[PROJ_FEATURES]


def blend_projection_source(pool, path, weight, log=print):
    weight = float(np.clip(weight, 0.0, 1.0))
    if weight <= 0 or not path or not os.path.exists(path):
        return 0

    df = pd.read_csv(path)
    df.columns = df.columns.str.lower().str.strip()
    cols = list(df.columns)
    loader = DataLoader()
    c_name = loader._find(cols, "name")
    c_proj = loader._find(cols, "projection")
    if c_name is None or c_proj is None:
        raise ValueError(f"Projection source 2 needs name + projection columns (found {cols})")

    vals = pd.to_numeric(df[c_proj], errors="coerce")
    other = {
        name_key(n): float(v)
        for n, v in zip(df[c_name], vals) if pd.notna(v) and v > 0
    }

    hit = 0
    for p in pool:
        v = other.get(name_key(p.name))
        if v is not None:
            p.projection = (1 - weight) * p.projection + weight * v
            hit += 1

    log(f"Projection source 2: blended {hit}/{len(pool)} players at weight {weight:.0%}")
    return hit


class ProjectionModel:

    _cache = {}

    def __init__(self, path=PROJ_TRAIN_FILE, min_slates=5, full_trust_slates=30,
                 max_pct=0.15):
        self.path = path
        self.min_slates = int(min_slates)
        self.full_trust = max(1, int(full_trust_slates))
        self.max_pct = float(max_pct)
        self.exclude_pool_names = None   # set to leave the scored slate out of training

    def load(self):
        if not os.path.exists(self.path):
            return pd.DataFrame(columns=["slate_id", "name"] + PROJ_FEATURES + ["actual"])
        return pd.read_csv(self.path)

    def n_slates(self):
        d = self.load()
        return int(d["slate_id"].nunique()) if len(d) else 0

    def save_slate(self, pool, by_id, by_name, slate_id, logs=None, n_slots=9):
        players = pool.all_players()
        actual = []
        for p in players:
            v = by_id.get(str(p.player_id)) if p.player_id else None
            if v is None:
                v = by_name.get(name_key(p.name))
            actual.append(np.nan if v is None else v)
        actual = np.array(actual, dtype=float)
        keep = np.isfinite(actual) & (actual > 0)
        if keep.sum() < 20:
            return {"saved": 0, "reason": f"only {int(keep.sum())} players with known scores"}

        f = projection_features(pool, logs, n_slots)
        f.insert(0, "name", [p.name for p in players])
        f.insert(0, "slate_id", slate_id)
        f["actual"] = actual
        f = f[keep]

        old = self.load()
        if len(old):
            old = old[old["slate_id"] != slate_id]
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        pd.concat([old, f], ignore_index=True).to_csv(self.path, index=False)

        have_logs = int(f["pl_games"].notna().sum())
        return {"saved": len(f), "with_logs": have_logs}

    @staticmethod
    def _regressors():
        try:
            from sklearn.ensemble import HistGradientBoostingRegressor
        except ImportError:
            raise RuntimeError(
                "scikit-learn is required for the projection model: "
                "pip install scikit-learn"
            )
        return [
            HistGradientBoostingRegressor(
                max_depth=d, learning_rate=0.04, max_iter=150,
                min_samples_leaf=leaf, l2_regularization=5.0,
                early_stopping=False, random_state=seed,
            )
            for d, leaf, seed in ((2, 40, 1), (3, 40, 2), (3, 60, 3))
        ]

    def _fit(self, df):
        X = df[PROJ_FEATURES].astype(float)
        y = (df["actual"] - df["projection"]).astype(float).values
        models = self._regressors()
        for m in models:
            m.fit(X, y)
        return models

    @staticmethod
    def _predict(models, X):
        return np.mean([m.predict(X.astype(float)) for m in models], axis=0)

    def cross_validate(self, df):
        slates = list(df["slate_id"].unique())
        oof = np.zeros(len(df))
        for sid in slates:
            te = (df["slate_id"] == sid).values
            models = self._fit(df[~te])
            oof[te] = self._predict(models, df.loc[te, PROJ_FEATURES])

        proj = df["projection"].values.astype(float)
        act = df["actual"].values.astype(float)
        cap = self.max_pct * proj

        def mae(alpha):
            adj = np.clip(alpha * oof, -cap, cap)
            return float(np.abs(act - (proj + adj)).mean())

        grid = [0.0, 0.25, 0.5, 0.75, 1.0]
        scores = {a: mae(a) for a in grid}
        best = min(scores, key=scores.get)
        base = scores[0.0]
        return {
            "alpha": best, "mae_raw": base, "mae_corr": scores[best],
            "improvement": (base - scores[best]) / max(base, 1e-9),
            "scores": scores, "oof": oof, "n_slates": len(slates),
        }

    def _get(self, df):
        st = os.stat(self.path)
        key = (os.path.abspath(self.path), st.st_mtime, st.st_size,
               tuple(sorted(map(str, df["slate_id"].unique()))))
        if key not in ProjectionModel._cache:
            ProjectionModel._cache.clear()
            ProjectionModel._cache[key] = {
                "cv": self.cross_validate(df) if df["slate_id"].nunique() >= 2 else None,
                "models": self._fit(df),
            }
        return ProjectionModel._cache[key]

    def apply(self, pool, logs=None, log=print, n_slots=9):
        df = self.load()
        if self.exclude_pool_names:
            df, _ = drop_matching_slates(df, self.exclude_pool_names, log, "Projection correction")
        n_sl = int(df["slate_id"].nunique()) if len(df) else 0
        if n_sl < self.min_slates:
            log(f"Projection correction: only {n_sl} training slate(s) "
                f"(need {self.min_slates}); projections unchanged.")
            return 0

        got = self._get(df)
        cv = got["cv"]
        if cv is None or cv["alpha"] <= 0 or cv["improvement"] < 0.005:
            log("Projection correction: cross-validation shows no reliable gain "
                f"({n_sl} slates); projections unchanged.")
            return 0

        players = pool.all_players()
        X = projection_features(pool, logs, n_slots)
        pred = self._predict(got["models"], X)
        trust = min(1.0, n_sl / self.full_trust)
        raw = np.array([_raw_proj(p) for p in players], dtype=float)
        adj = np.clip(cv["alpha"] * trust * pred, -self.max_pct * raw, self.max_pct * raw)

        for p, r, a in zip(players, raw, adj):
            p.raw_projection = float(r)
            p.projection = float(max(0.5, r + a))

        order = np.argsort(adj)

        def fmt(i):
            return f"{players[i].name} {raw[i]:.1f}->{players[i].projection:.1f}"

        log(
            f"Projection correction applied ({n_sl} slates, shrink {cv['alpha']:.2f} x "
            f"trust {trust:.0%}; CV MAE {cv['mae_raw']:.2f} -> {cv['mae_corr']:.2f}). "
            f"Mean |adj| {np.abs(adj).mean():.2f} pts."
        )
        log("  Biggest cuts:   " + ", ".join(fmt(i) for i in order[:4]))
        log("  Biggest boosts: " + ", ".join(fmt(i) for i in order[::-1][:4]))
        return len(players)

    def report(self):
        df = self.load()
        n_sl = int(df["slate_id"].nunique()) if len(df) else 0
        if n_sl == 0:
            return ("Projection model: no data yet. Backtests, batch backtests and "
                    "'Add slate + results' save training rows automatically.")

        err = df["actual"] - df["projection"]
        lines = [
            "=== PROJECTION ACCURACY ===",
            f"Slates: {n_sl}   Player rows: {len(df):,}",
            f"Raw projections: mean error {err.mean():+.2f} pts, MAE {err.abs().mean():.2f}",
            "",
            "Bias by salary tier (actual - projection):",
        ]
        tiers = pd.cut(
            df["salary"], [0, 4500, 5500, 6500, 8000, 9500, 99999],
            labels=["<=4.5k", "4.5-5.5k", "5.5-6.5k", "6.5-8k", "8-9.5k", "9.5k+"],
        )
        for t, g in err.groupby(tiers, observed=True):
            lines.append(f"  {t:9s} n={len(g):4d}  mean {g.mean():+6.2f}  MAE {g.abs().mean():5.2f}")

        lines.append("")
        lines.append("Bias by position (players eligible at each):")
        for pos in ("PG", "SG", "SF", "PF", "C"):
            m = df[f"is_{pos.lower()}"] == 1
            if m.any():
                lines.append(f"  {pos:3s} n={int(m.sum()):4d}  mean {err[m].mean():+6.2f}")

        if "team_b2b" in df and df["team_b2b"].notna().any():
            b = df["team_b2b"] == 1
            if b.any():
                lines.append("")
                lines.append(
                    f"Back-to-back teams: n={int(b.sum())}, mean {err[b].mean():+.2f} "
                    f"(rested: {err[~b & df['team_b2b'].notna()].mean():+.2f})"
                )
        lines.append("")

        if n_sl < 2:
            lines.append("Need at least 2 slates to cross-validate the correction model.")
            return "\n".join(lines)

        cv = self.cross_validate(df)
        lines.append(f"Leave-one-slate-out correction model ({n_sl} slates):")
        for a, s in cv["scores"].items():
            lines.append(f"  shrink {a:4.2f}: MAE {s:.3f}"
                         + ("   <- best" if a == cv["alpha"] else ""))
        lines.append(
            f"Improvement vs raw: {cv['improvement']:+.1%}  "
            + ("(will be applied)" if cv["alpha"] > 0 and cv["improvement"] >= 0.005
               and n_sl >= self.min_slates
               else f"(NOT applied: needs >= {self.min_slates} slates and >= 0.5% gain)")
        )
        return "\n".join(lines)


# ==================================================
# SLATE ARCHIVE + BATCH BACKTEST
# ==================================================

ARCHIVE_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "slate_archive")   # fixed location, not "wherever you launched from"
BACKTEST_HISTORY = os.path.join(ARCHIVE_ROOT, "backtest_history.csv")

_PID_RE = re.compile(r"\((\d+-\d+)\)\s*$")


def read_results_csv(path):
    try:
        return pd.read_csv(
            path, encoding="utf-8-sig", engine="python", on_bad_lines="skip"
        )
    except Exception:
        return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)


def results_player_scores(results_df):
    cols = {str(c).strip(): c for c in results_df.columns}
    if "Player" not in cols or "FPTS" not in cols:
        raise ValueError(
            "Results file needs 'Player' and 'FPTS' columns "
            f"(found: {list(results_df.columns)})"
        )
    by_id, by_name = {}, {}
    vals = pd.to_numeric(results_df[cols["FPTS"]], errors="coerce")
    for name, v in zip(results_df[cols["Player"]], vals):
        if pd.isna(name) or pd.isna(v):
            continue
        m = _PID_RE.search(str(name))
        if m:
            by_id[m.group(1)] = float(v)
        by_name[name_key(name)] = float(v)
    return by_id, by_name


def contest_rank_stats(results_df, scores):
    if "Points" not in results_df.columns or not len(scores):
        return None
    pts = np.sort(pd.to_numeric(results_df["Points"], errors="coerce").dropna().values)
    n = len(pts)
    if n == 0:
        return None
    rank = 1 + n - np.searchsorted(pts, np.asarray(scores, dtype=float), side="right")
    pct = rank / n
    return {
        "field": n,
        "top_score": float(pts[-1]),
        "best_rank": int(rank.min()),
        "best_pct": float(pct.min()),
        "top1": int((pct <= 0.01).sum()),
        "top5": int((pct <= 0.05).sum()),
        "top20": int((pct <= 0.20).sum()),
    }

def contest_prize_stats(results_df, scores, payout_table, fee, n_submitted=None):
    """How much a portfolio would have won in this contest."""
    if not len(scores):
        return None
    field_pts = np.sort(pd.to_numeric(results_df["Points"], errors="coerce").dropna().values)
    n = len(field_pts)
    if n == 0:
        return None
    scores = np.asarray(scores, dtype=float)
    ranks = 1 + n - np.searchsorted(field_pts, scores, side="right")
    pct = ranks / n
    prize_dollars = payout_table(pct).astype(float) * fee
    n_entered = int(n_submitted or len(scores))
    total_won = float(prize_dollars.sum())
    total_spent = float(fee * n_entered)
    return dict(
        entries=n, fee=fee, n_submitted=n_entered,
        total_won=total_won, total_spent=total_spent,
        best_prize=float(prize_dollars.max()),
        best_rank=int(ranks.min()),
        cashing=int((prize_dollars > 0).sum()),
        net=total_won - total_spent,
        roi=(total_won - total_spent) / max(total_spent, 1e-9),
    )    


class SlateArchive:

    def __init__(self, root=ARCHIVE_ROOT):
        self.root = root

    @staticmethod
    def fd_slate_id(ids):
        c = Counter(str(i).split("-")[0] for i in ids if "-" in str(i))
        return c.most_common(1)[0][0] if c else None

    def archive_run(self, settings, results, log=print):
        import dataclasses
        import shutil

        players = results.pool.all_players()
        fdid = self.fd_slate_id([p.player_id for p in players if p.player_id])

        date = ""
        try:
            if settings.slate_path and os.path.exists(settings.slate_path):
                sd = pd.read_csv(settings.slate_path, nrows=5)
                col = [c for c in sd.columns if c.strip().lower() == "game_date"]
                if col:
                    date = str(sd[col[0]].dropna().iloc[0])
        except Exception:
            pass

        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        folder = os.path.join(self.root, fdid or f"unknown_{stamp}", stamp)
        os.makedirs(folder, exist_ok=True)

        for src, dst in ((settings.slate_path, "slate.csv"),
                         (settings.template_path, "template.csv")):
            if src and os.path.exists(src):
                shutil.copyfile(src, os.path.join(folder, dst))

        with open(os.path.join(folder, "settings.json"), "w") as f:
            json.dump(dataclasses.asdict(settings), f, indent=2, default=str)
        with open(os.path.join(folder, "meta.json"), "w") as f:
            json.dump({
                "fd_slate_id": fdid, "game_date": date, "created": stamp,
                "n_lineups": len(results.lineups), "n_players": len(players),
            }, f, indent=2)

        rows = []
        for k, lu in enumerate(results.lineups):
            for i in lu:
                p = players[i]
                rows.append({
                    "lineup": k + 1, "player_id": p.player_id, "name": p.name,
                    "team": p.team, "salary": p.salary,
                    "projection": p.projection, "ownership": p.ownership,
                })
        pd.DataFrame(rows).to_csv(os.path.join(folder, "lineups.csv"), index=False)

        pdf = results.pool.to_dataframe()
        pdf["player_id"] = [p.player_id for p in players]
        pdf.to_csv(os.path.join(folder, "pool.csv"), index=False)
        try:   # what the news feed said when this build ran
            cap = getattr(results, "news_capture", None)
            if cap:
                with open(os.path.join(folder, "news_snapshot.json"), "w", encoding="utf-8") as f:
                    json.dump(cap, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        except Exception as _e:
            log(f"(news snapshot not saved: {_e})")
        log(f"Archived run to {folder}")
        return folder

    # --- NEW: persist the "current" run so it survives an app restart ---
    CURRENT_FILE = os.path.join(ARCHIVE_ROOT, "current_run.json")

    @classmethod
    def save_current(cls, folder, log=print):
        """Record which archive folder is the active/current run."""
        try:
            os.makedirs(ARCHIVE_ROOT, exist_ok=True)
            with open(cls.CURRENT_FILE, "w") as f:
                json.dump({
                    "folder": os.path.abspath(folder),
                    "timestamp": dt.datetime.now().isoformat(),
                }, f)
        except Exception as e:
            log(f"Could not record current run: {e}")

    @classmethod
    def get_current_folder(cls):
        """Return the archive folder of the last run, if it still exists."""
        if not os.path.exists(cls.CURRENT_FILE):
            return None
        try:
            with open(cls.CURRENT_FILE) as f:
                data = json.load(f)
            folder = data.get("folder")
            if folder and os.path.isdir(folder) and os.path.exists(
                os.path.join(folder, "lineups.csv")
            ):
                return folder
        except Exception:
            pass
        return None

    @classmethod
    def restore_results(cls, folder, log=print):
        """Rebuild a Results object from an archived folder.
        Used on app startup so lineups survive a restart."""
        lineups_path = os.path.join(folder, "lineups.csv")
        pool_path = os.path.join(folder, "pool.csv")
        if not (os.path.exists(lineups_path) and os.path.exists(pool_path)):
            log(f"Cannot restore {folder}: missing lineups.csv or pool.csv")
            return None
        try:
            # Best-effort settings restore (needed for slot count & fmt)
            settings = Settings()
            settings_path = os.path.join(folder, "settings.json")
            if os.path.exists(settings_path):
                try:
                    with open(settings_path) as f:
                        sd = json.load(f)
                    for k, v in sd.items():
                        if hasattr(settings, k):
                            try:
                                setattr(settings, k, v)
                            except Exception:
                                pass
                except Exception:
                    pass

            # Rebuild pool
            pool_df = pd.read_csv(pool_path)
            pool = PlayerPool()
            for _, row in pool_df.iterrows():
                pos_list = str(row.get("pos", "")).split("/")
                pid = row.get("player_id")
                if pd.isna(pid) or str(pid).strip() in ("", "nan", "None"):
                    pid = None
                else:
                    pid = str(pid)
                own = row.get("ownership")
                if pd.isna(own):
                    own = 0
                p = Player(
                    name=str(row["name"]),
                    salary=float(row["salary"]),
                    projection=float(row["projection"]),
                    team=str(row.get("team", "")).strip().upper(),
                    opponent=str(row.get("opp", "")).strip().upper()
                        if "opp" in row.index else "",
                    positions=pos_list,
                    player_id=pid,
                    ownership=float(own),
                )
                if "ceiling" in row.index and pd.notna(row["ceiling"]):
                    p.ceiling = float(row["ceiling"])
                if "floor" in row.index and pd.notna(row["floor"]):
                    p.floor = float(row["floor"])
                if "gpp_prob" in row.index and pd.notna(row["gpp_prob"]):
                    p.gpp_probability = float(row["gpp_prob"])
                if "leverage" in row.index and pd.notna(row["leverage"]):
                    p.leverage = float(row["leverage"])
                pool.add_player(p)
            pool.finalize()

            # Rebuild lineups + stats
            lu_df = pd.read_csv(lineups_path)
            players = pool.all_players()
            name_to_idx = {p.name: i for i, p in enumerate(players)}
            lineups, lineup_stats = [], []
            for _, group in lu_df.groupby("lineup", sort=True):
                idx_list = []
                for _, row in group.iterrows():
                    idx = name_to_idx.get(row["name"])
                    if idx is not None:
                        idx_list.append(idx)
                if len(idx_list) == len(settings.slots()):
                    lineups.append(idx_list)
                    lineup_stats.append({
                        "salary": float(group["salary"].sum()),
                        "proj": float(group["projection"].sum()),
                        "own": float(group["ownership"].sum() * 100),
                        "top1": 0.0,
                        "roi": 0.0,
                        "corr": 0.0,
                        "lift": 1.0,
                        "construction": 0.0,
                        "teams": 0,
                    })

            # Rebuild id_map (for export)
            id_map = {}
            for p in players:
                if p.player_id:
                    id_map[normalize_name(p.name)] = {"id": p.player_id}

            log(f"Restored {len(lineups)} lineups from {os.path.basename(folder)}")
            return Results(
                pool=pool,
                lineups=lineups,
                lineup_stats=lineup_stats,
                report="(Restored from archive. Run a new build for a fresh report.)",
                validation={"errors": [], "warnings": []},
                id_map=id_map,
            )
        except Exception as e:
            log(f"Restore failed: {e}")
            return None

    def latest_run(self, fdid):
        base = os.path.join(self.root, str(fdid))
        if not fdid or not os.path.isdir(base):
            return None
        runs = sorted(
            d for d in os.listdir(base)
            if os.path.exists(os.path.join(base, d, "lineups.csv"))
        )
        return os.path.join(base, runs[-1]) if runs else None

    def attach_results(self, fdid, results_path):
        import shutil
        base = os.path.join(self.root, str(fdid))
        if fdid and os.path.isdir(base):
            shutil.copyfile(results_path, os.path.join(base, "results.csv"))


def batch_backtest(results_paths, settings, log=print):
    import dataclasses

    arch = SlateArchive()
    lines, rows = [], []
    n_slots = len(settings.slots())

    for path in results_paths:
        name = os.path.basename(path)
        try:
            rdf = read_results_csv(path)
            by_id, by_name = results_player_scores(rdf)
            fdid = SlateArchive.fd_slate_id(by_id.keys())
            run = arch.latest_run(fdid)
            if run is None:
                lines.append(f"- {name}: no archived run for slate {fdid}; skipped")
                continue

            arch.attach_results(fdid, path)

            lu = pd.read_csv(os.path.join(run, "lineups.csv"))
            scores, unknown_lineups = [], 0
            for _, g in lu.groupby("lineup", sort=True):
                tot, miss = 0.0, 0
                for pid, nm in zip(g["player_id"].astype(str), g["name"]):
                    v = by_id.get(pid, by_name.get(name_key(nm)))
                    if v is None:
                        miss += 1
                        v = 0.0
                    tot += v
                scores.append(tot)
                unknown_lineups += miss > 0

            st = contest_rank_stats(rdf, scores) or {}
            own_note = "ownership: no slate copy"
            slate_copy = os.path.join(run, "slate.csv")
            if os.path.exists(slate_copy):
                saved = {}
                try:
                    with open(os.path.join(run, "settings.json")) as f:
                        saved = json.load(f)
                except Exception:
                    pass
                s2 = dataclasses.replace(
                    settings,
                    min_projection=saved.get("min_projection", settings.min_projection),
                )
                pool = DataLoader().load_slate(slate_copy, s2, lambda *a: None)
                info = GBOwnershipModel().save_slate(pool, parse_drafted(rdf), name, n_slots)
                own_note = (
                    f"ownership: saved {info['saved']} players"
                    if info.get("saved") else f"ownership: not saved ({info.get('reason')})"
                )
                try:
                    pi = ProjectionModel().save_slate(
                        pool, by_id, by_name, name,
                        load_cached_logs(settings.nba_cache_dir), n_slots,
                    )
                    own_note += (
                        f"; projections: saved {pi['saved']}"
                        if pi.get("saved") else f"; projections: not saved ({pi.get('reason')})"
                    )
                except Exception as e:
                    own_note += f"; projections: not saved ({e})"

            row = {
                "slate_id": name, "fd_slate": fdid, "run": os.path.basename(run),
                "lineups": len(scores), "best": max(scores),
                "avg": float(np.mean(scores)), "unknown_lineups": unknown_lineups,
                **{k: st.get(k) for k in
                   ("field", "top_score", "best_rank", "best_pct", "top1", "top5", "top20")},
            }
            rows.append(row)
            lines.append(
                f"- {name}: best {row['best']:.1f} / avg {row['avg']:.1f} "
                f"(top entry {st.get('top_score', float('nan')):.1f}); "
                f"best finish {st.get('best_rank', '?')} of {st.get('field', '?')} "
                f"(top {st.get('best_pct', float('nan')):.2%}); "
                f"top1%/5%/20%: {st.get('top1')}/{st.get('top5')}/{st.get('top20')}; "
                f"{own_note}"
                + (f"  [{unknown_lineups} lineups had players missing from results]"
                   if unknown_lineups else "")
            )
        except Exception as e:
            lines.append(f"- {name}: FAILED ({e})")

    if rows:
        os.makedirs(ARCHIVE_ROOT, exist_ok=True)
        new = pd.DataFrame(rows)
        if os.path.exists(BACKTEST_HISTORY):
            old = pd.read_csv(BACKTEST_HISTORY)
            old = old[~old["slate_id"].isin(new["slate_id"])]
            new = pd.concat([old, new], ignore_index=True)
        new.to_csv(BACKTEST_HISTORY, index=False)

    return "\n".join(lines)


def backtest_history_report():
    if not os.path.exists(BACKTEST_HISTORY):
        return "No backtest history yet."
    h = pd.read_csv(BACKTEST_HISTORY)
    if not len(h):
        return "No backtest history yet."
    return "\n".join([
        f"=== BACKTEST HISTORY ({len(h)} slates) ===",
        f"Mean best-lineup finish:   top {h['best_pct'].mean():.2%} "
        f"(median top {h['best_pct'].median():.2%})",
        f"Mean best / avg lineup:    {h['best'].mean():.1f} / {h['avg'].mean():.1f}",
        f"Lineups in top 1% / 5% / 20%:  "
        f"{int(h['top1'].sum())} / {int(h['top5'].sum())} / {int(h['top20'].sum())} "
        f"of {int(h['lineups'].sum())}",
        f"Slates with a top-1% lineup: {(h['top1'] > 0).sum()}/{len(h)}",
    ])


# ==================================================
# GUI
# ==================================================

def make_sortable(tree):
    def sort_by(col, reverse):
        rows = [(tree.set(k, col), k) for k in tree.get_children("")]

        def conv(v):
            return float(str(v).replace("%", "").replace("$", "").replace(",", ""))

        try:
            rows.sort(key=lambda r: conv(r[0]), reverse=reverse)
        except ValueError:
            rows.sort(key=lambda r: str(r[0]).lower(), reverse=reverse)
        for i, (_, k) in enumerate(rows):
            tree.move(k, "", i)
        tree.heading(col, command=lambda: sort_by(col, not reverse))

    for col in tree["columns"]:
        tree.heading(col, command=lambda c=col: sort_by(c, False))


SETTING_FIELDS = [
    ("Lineups", "lineups", int, 1),
    ("Simulations", "sims", int, 1),
    ("Field size", "field_size", int, 1),
    ("Candidate multiplier", "candidate_mult", float, 1),
    ("Ownership scenarios", "ownership_groups", int, 1),
    ("Max overlap", "max_overlap", int, 1),
    ("Max exposure %", "max_exposure", float, 100),
    ("Max per team", "max_per_team", int, 1),
    ("Min stack (0=off)", "min_stack", int, 1),
    ("Salary cap", "salary_cap", int, 1),
    ("Salary floor", "salary_floor", int, 1),
    ("Leverage", "leverage", float, 1),
    ("Use Lineup Own Cap", "use_lineup_own_cap", bool, 1),
    ("Max Lineup Own (e.g. 0.85)", "max_lineup_ownership", float, 1),
    ("Randomness", "randomness", float, 1),
    ("Min projection", "min_projection", float, 1),
    ("Max players <14 Proj", "max_under_14_proj", int, 1),
    ("Min $9K+ players (0=off)", "min_stars", int, 1),
    ("Min chalk players $8K+ (0=off)", "min_chalk_high", int, 1),
    ("Min chalk players under $8K (0=off)", "min_chalk_low", int, 1),
    ("Max teams used (0=off)", "max_teams", int, 1),
    ("Min player proj in lineup (0=off)", "min_player_projection", float, 1),
    ("Min $6K-8K players in lineup (0=off)", "min_mid_players", int, 1),
    ("Max under-5% owned players in lineup (9=off)", "max_lowown_players", int, 1),
    ("Max punts ($4.5K or less) in lineup (0=no punts, 9=off)", "max_punt_players", int, 1),
    ("Min top-10 value plays in lineup (0=off)", "min_topvalue_players", int, 1),
    ("Min players from most popular game (0=off)", "min_popgame_players", int, 1),
    ("Min players from most popular team (0=off)", "min_popteam_players", int, 1),
    ("Gap band: min pts below best lineup (GB24 = 4)", "gap_below_best_min", float, 1),
    ("Gap band: max pts below best lineup (GB24 = 24; 0=off)", "gap_below_best_max", float, 1),
    ("Core players: the N most-used keep Max Exposure (0=off)", "core_players", int, 1),
    ("Core: everyone else max exposure % (e.g. 35)", "core_rest_exposure", float, 100),
    ("Max players from above-avg implied teams (9=off)", "max_highimp_players", int, 1),
    ("Min players from 10+ spread games (0=off)", "min_blowout_players", int, 1),
    ("Min players projected 30%+ owned (0=off)", "min_own30_players", int, 1),
    ("Corr target teammates (0=NBA feed)", "corr_target_team", float, 1),
    ("Corr target opponents (0=NBA feed)", "corr_target_opp", float, 1),
    ("Star salary ($)", "star_salary", int, 1),
    ("Chalk salary split ($)", "chalk_split", int, 1),
    ("Chalk ownership (0-1)", "chalk_own", float, 1),
    ("Min 10%+ owned players under $7K (0=off)", "min_own10_low", int, 1),
    ("Min 20%+ owned players under $7K (0=off)", "min_own20_low", int, 1),
    ("Min 30%+ owned players under $7K (0=off)", "min_own30_low", int, 1),
    ("Min 10%+ owned players $7K+ (0=off)", "min_own10_high", int, 1),
    ("Min 20%+ owned players $7K+ (0=off)", "min_own20_high", int, 1),
    ("Min 30%+ owned players $7K+ (0=off)", "min_own30_high", int, 1),
    ("Salary split for the 10/20/30% rules ($)", "own_split", int, 1),
    ("Ownership bump over base avg (0=off)", "own_bump", float, 1),
    ("Min lineups at/above the bumped average", "own_bump_count", int, 1),
    ("Max avg projection give-up (pts)", "own_bump_proj_tol", float, 1),
    ("Bump may raise Max Overlap by", "own_bump_overlap_plus", int, 1),
    ("Seed (blank=random)", "seed", int, 1),
    ("Construction weight", "construction_weight", float, 1),
    ("Ownership error (log sd)", "ownership_error", float, 1),
    ("Optimal-lineup sims", "optimal_sims", int, 1),
    ("Optimal MILP time limit (s)", "optimal_time_limit", float, 1),
    ("NBA half-life (games)", "nba_halflife", float, 1),
    ("News weight (0-1)", "news_weight", float, 1),
    ("News ownership boost (0-1)", "news_own_boost", float, 1),
    ("News teammate reprice (0-1)", "news_reprice", float, 1),
    ("Contest entries (prize table)", "contest_entries", int, 1),
    ("Entry fee $ (prize table)", "entry_fee", float, 1),
    ("PBP share in blend (0-1)", "pbp_blend", float, 1),
    ("Proj source 2 weight", "proj_source2_weight", float, 1),
    ("GB full trust slates", "gb_full_trust_slates", int, 1),
    ("Hybrid cash %", "hybrid_cash_share", float, 100),
    ("Hybrid lottery pct %", "hybrid_lottery_pct", float, 100),
    ("GPP Variance Weight", "gpp_variance_weight", float, 1),
    ("GPP Correlation Weight", "gpp_corr_weight", float, 1),
    ("Field sharp-clone share %", "field_sharp_share", float, 100),
    ("Sim volatility scale", "sigma_e_scale", float, 1),
    ("Sim upside trim (0-0.6)", "sim_upside_trim", float, 1),
    ("Sim upside knee for $5k+ players (0 = same as 1.5)", "sim_upside_knee_hi", float, 1),
    ("Portfolio: weight on each lineup's own EV (0.15)", "portfolio_ev_weight", float, 1),
]


class OptimizerGUI:

    def __init__(self):
        if tk is None:
            raise RuntimeError("tkinter is not available in this Python install")

        self.root = tk.Tk()
        self.root.title("Optimizer V4")
        self.root.geometry("1400x900")

        self.settings = Settings()
        self.pool = None
        self.results = None
        self.q = queue.Queue()
        self.stop_event = threading.Event()
        self.worker = None

        self.build_ui()
        self.root.after(100, self.poll_queue)
        
    def refresh_dff_projections(self):
        """Downloads DFF projections via Playwright in a background thread."""
        def work():
            try:
                from playwright.sync_api import sync_playwright
                import datetime
                
                os.makedirs("uploads", exist_ok=True)
                timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M')
                raw_path = os.path.join("uploads", f"DFF_raw_{timestamp}.csv")
                final_path = os.path.join("uploads", f"DFF_Projections_{timestamp}.csv")

                self.post("log", "Launching browser to download DFF projections...")
                
                with sync_playwright() as p:
                    browser = p.chromium.launch(headless=True)
                    page = browser.new_page()
                    page.goto("https://www.dailyfantasyfuel.com/nba/projections/fanduel/", timeout=30000)
                    page.wait_for_load_state("networkidle")
                    
                    with page.expect_download(timeout=20000) as download_info:
                        page.click("text=Download CSV")
                    
                    download = download_info.value
                    download.save_as(raw_path)
                    browser.close()

                if not os.path.exists(raw_path):
                    self.post("log", "DFF Refresh failed: Download file not found.")
                    return

                # Process CSV
                df = pd.read_csv(raw_path)
                df = df.dropna(how='all')
                
                # 1. Create Name column
                if "first_name" in df.columns and "last_name" in df.columns:
                    df.insert(1, "Name", df["first_name"].astype(str) + " " + df["last_name"].astype(str))
                else:
                    cols_lower = {str(c).strip().lower(): c for c in df.columns}
                    name_col = cols_lower.get("name") or cols_lower.get("player")
                    if name_col and name_col != "Name":
                        df = df.rename(columns=rename_map)

                # 2. Map column names
                rename_map = {
                    "ppg_projection": "projection",
                    "ownership_projection": "ownership",
                    "over_under": "total",
                    "injury_status": "injury"
                }
                # FIX: pandas 3.x deprecates inplace=True on rename()
                df = df.rename(columns=rename_map)

                # Save cleaned CSV
                df.to_csv(final_path, index=False)
                
                # Send success signal back to main thread
                self.post("dff_loaded", final_path)
                self.log(f"Successfully loaded {len(df)} players from DFF.")
                
            except Exception as e:
                self.log(f"DFF Refresh failed: {e}")

        # Run in background so the UI doesn't freeze
        threading.Thread(target=work, daemon=True).start()
        
    def build_ui(self):
        self.build_header()
        self.build_tabs()

    def build_header(self):
        header = ttk.Frame(self.root)
        header.pack(fill="x", padx=10, pady=10)

        self.load_button = ttk.Button(header, text="Load Slate", command=self.on_load_slate)
        self.load_button.pack(side="left", padx=5)

        self.template_button = ttk.Button(header, text="Load FD Template", command=self.on_load_template)
        self.template_button.pack(side="left", padx=5)

        self.start_button = ttk.Button(header, text="Generate Portfolio", command=self.on_generate)
        self.start_button.pack(side="left", padx=5)

        self.stop_button = ttk.Button(header, text="Stop", command=self.stop_event.set, state="disabled")
        self.stop_button.pack(side="left", padx=5)

        self.export_button = ttk.Button(header, text="Export FanDuel File", command=self.on_export, state="disabled")
        self.export_button.pack(side="left", padx=5)

        self.progress = ttk.Progressbar(header, mode="determinate", length=400)
        self.progress.pack(side="right")

    def build_backtest_tab(self):
        self.backtest_tab = ttk.Frame(self.tabs)
        self.tabs.add(self.backtest_tab, text="Backtest Evaluation")

        self.btn_load_results = ttk.Button(
            self.backtest_tab,
            text="Select FanDuel Contest Results CSV",
            command=self.run_historical_backtest,
        )
        self.btn_load_results.pack(pady=10, padx=10)

        own_bar = ttk.Frame(self.backtest_tab)
        own_bar.pack(fill="x", padx=10)

        ttk.Button(own_bar, text="Add slate + results to ownership data",
                   command=self.add_ownership_slate).pack(side="left", padx=5)
        ttk.Button(own_bar, text="Auto-add results (finds the slate)",
                   command=self.auto_add_results).pack(side="left", padx=5)
        ttk.Button(own_bar, text="Batch backtest (select results files)",
                   command=self.run_batch_backtest).pack(side="left", padx=5)
        self.dry_run_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            own_bar, text="Dry Run (Don't save to learning data)", 
            variable=self.dry_run_var
        ).pack(side="left", padx=10)
        ttk.Button(own_bar, text="Evaluate projection model",
                   command=self.evaluate_projection_model).pack(side="left", padx=5)
        ttk.Button(own_bar, text="Backtest history",
                   command=self.show_backtest_history).pack(side="left", padx=5)
        ttk.Button(own_bar, text="Evaluate ownership model",
                   command=self.evaluate_ownership_model).pack(side="left", padx=5)

        self.backtest_output = tk.Text(self.backtest_tab, wrap="word", height=25)
        self.backtest_output.pack(fill="both", expand=True, padx=10, pady=10)

    def build_tabs(self):
        self.alert_banner = tk.Label(
            self.root, text="", bg="#c62828", fg="white",
            font=("Segoe UI", 11, "bold"), anchor="w", padx=10, pady=6, cursor="hand2",
        )
        self.alert_banner.bind("<Button-1>", lambda e: self.alert_banner.pack_forget())

        self.tabs = ttk.Notebook(self.root)
        self.tabs.pack(fill="both", expand=True)

        self.build_dashboard_tab()
        self.build_exposure_tab()
        self.build_player_pool_tab()
        self.build_portfolio_tab()
        self.build_backtest_tab()
        self.build_game_results_tab()
        self.build_learning_tab()
        self.build_simulation_tab()
        self.build_news_tab()
        self.build_log_tab()

    def build_dashboard_tab(self):
        self.dashboard_tab = ttk.Frame(self.tabs)
        self.tabs.add(self.dashboard_tab, text="Dashboard")

        stats = ttk.LabelFrame(self.dashboard_tab, text="Build Statistics")
        stats.pack(fill="x", padx=10, pady=10)

        self.lineups_label = ttk.Label(stats, text="Candidates: 0")
        self.lineups_label.grid(row=0, column=0, padx=10, pady=5)
        self.accepted_label = ttk.Label(stats, text="Selected: 0")
        self.accepted_label.grid(row=0, column=1, padx=10)
        self.rejected_label = ttk.Label(stats, text="Rejected: 0")
        self.rejected_label.grid(row=0, column=2, padx=10)
        self.status_label = ttk.Label(stats, text="Idle")
        self.status_label.grid(row=0, column=3, padx=10)

        files = ttk.LabelFrame(self.dashboard_tab, text="Files")
        files.pack(fill="x", padx=10, pady=5)

        self.slate_var = tk.StringVar()
        self.template_var = tk.StringVar()
        self.proj2_var = tk.StringVar()
        self.output_var = tk.StringVar(value=self.settings.output_path)

        for r, (label, var, cmd) in enumerate([
            ("Slate CSV", self.slate_var, self.on_load_slate),
            ("FD template CSV", self.template_var, self.on_load_template),
            ("Proj source 2 CSV", self.proj2_var, self.on_pick_proj2),
            ("Output CSV", self.output_var, self.on_pick_output),
        ]):
            # Add the DFF Refresh button
            ttk.Button(
                files, text="⚡ Auto-Download DFF Projections", 
                command=self.refresh_dff_projections
            ).grid(row=4, column=1, sticky="w", padx=5, pady=8)            
            ttk.Label(files, text=label, width=16).grid(row=r, column=0, sticky="w", padx=5, pady=2)
            ttk.Entry(files, textvariable=var, width=90).grid(row=r, column=1, padx=5)
            ttk.Button(files, text="Browse", command=cmd).grid(row=r, column=2, padx=5)

        sf = ttk.LabelFrame(self.dashboard_tab, text="Settings")
        sf.pack(fill="x", padx=10, pady=5)

        self.setting_vars = {}
        for k, (label, attr, typ, scale) in enumerate(SETTING_FIELDS):
            r, c = divmod(k, 4)
            ttk.Label(sf, text=label).grid(row=r, column=c * 2, sticky="w", padx=8, pady=3)
            val = getattr(self.settings, attr)
            var = tk.StringVar(
                value="" if val is None else
                (f"{val * scale:g}" if typ is float else str(val))
            )
            self.setting_vars[attr] = var
            ttk.Entry(sf, textvariable=var, width=10).grid(row=r, column=c * 2 + 1, padx=4)

        r = len(SETTING_FIELDS) // 4 + 1

        ttk.Label(sf, text="Roster format").grid(row=r, column=0, sticky="w", padx=8, pady=3)
        self.format_var = tk.StringVar(value=self.settings.roster_format)
        ttk.Combobox(
            sf, textvariable=self.format_var, values=list(ROSTER_FORMATS),
            state="readonly", width=44,
        ).grid(row=r, column=1, columnspan=7, sticky="w", padx=4)

        self.feed_var = tk.BooleanVar(value=self.settings.use_nba_feed)
        ttk.Checkbutton(
            sf, text="Measure sim parameters from NBA stats (nba_api)",
            variable=self.feed_var,
        ).grid(row=r + 1, column=0, columnspan=8, sticky="w", padx=8, pady=3)

        # --- Row r+2: Contest settings & Buttons ---
        ttk.Label(sf, text="Contest type").grid(row=r + 2, column=0, sticky="w", padx=8, pady=3)
        self.contest_var = tk.StringVar(value=self.settings.contest_type)
        ttk.Combobox(
            sf, textvariable=self.contest_var,
            values=["Single Entry", "3-Max", "150-Max"],
            state="readonly", width=16,
        ).grid(row=r + 2, column=1, sticky="w", padx=4)

        ttk.Label(sf, text="Contest objective").grid(row=r + 2, column=2, sticky="w", padx=8, pady=3)
        self.objective_var = tk.StringVar(value=self.settings.contest_objective)
        ttk.Combobox(
            sf, textvariable=self.objective_var,
            values=["ev", "lottery_top05", "lottery_top4", "lottery_top1"],
            state="readonly", width=16,
        ).grid(row=r + 2, column=3, sticky="w", padx=4)

        ttk.Button(sf, text="Tune recency half-life",
                   command=self.on_tune_halflife).grid(row=r + 2, column=4, columnspan=2, sticky="w", padx=8)
        ttk.Button(sf, text="Refresh NBA data",
                   command=self.on_refresh_nba).grid(row=r + 2, column=6, columnspan=2, sticky="w", padx=8)

        # --- Row r+3: Ownership and Field Checkbuttons ---
        self.gb_var = tk.BooleanVar(value=self.settings.use_gb_ownership)
        self.gb_override_var = tk.BooleanVar(value=self.settings.gb_override_file)
        self.proj_corr_var = tk.BooleanVar(value=self.settings.use_proj_correction)
        self.full_contest_var = tk.BooleanVar(value=self.settings.use_full_contest_field)
        # GPU var: only create when torch-directml is importable
        try:
            import torch_directml as _  # noqa: F401
            self.gpu_var = tk.BooleanVar(value=getattr(self.settings, "use_gpu", False))
        except ImportError:
            self.gpu_var = None

        ttk.Checkbutton(
            sf, text="Gradient-boosted ownership model",
            variable=self.gb_var,
        ).grid(row=r + 3, column=0, columnspan=2, sticky="w", padx=8, pady=3)

        ttk.Checkbutton(
            sf, text="Also override ownership from slate file",
            variable=self.gb_override_var,
        ).grid(row=r + 3, column=2, columnspan=2, sticky="w", padx=8, pady=3)

        # FIX: Moved here to prevent overlapping with the Refresh button
        ttk.Checkbutton(
            sf, text="Simulate full contest field (slower, more accurate ROI)",
            variable=self.full_contest_var,
        ).grid(row=r + 3, column=4, columnspan=4, sticky="w", padx=8, pady=3)

        # --- Row r+4: Projection Correction + GPU toggle ---
        ttk.Checkbutton(
            sf, text="Learned projection correction (off = projections as given)",
            variable=self.proj_corr_var,
        ).grid(row=r + 4, column=0, columnspan=4, sticky="w", padx=8, pady=3)

        if self.gpu_var is not None:
            ttk.Checkbutton(
                sf, text="AMD GPU acceleration (DirectML)",
                variable=self.gpu_var,
            ).grid(row=r + 4, column=4, columnspan=4, sticky="w", padx=8, pady=3)

        # --- Row r+5: News Settings ---
        self.news_var = tk.BooleanVar(value=self.settings.use_news)
        self.news_lines_var = tk.BooleanVar(value=self.settings.news_refresh_lines)

        ttk.Checkbutton(
            sf, text="Live injury news + Vegas lines (free ESPN feed)",
            variable=self.news_var,
        ).grid(row=r + 5, column=0, columnspan=4, sticky="w", padx=8, pady=3)

        ttk.Checkbutton(
            sf, text="Use live lines instead of slate-file spread/total",
            variable=self.news_lines_var,
        ).grid(row=r + 5, column=4, columnspan=4, sticky="w", padx=8, pady=3)

        # --- Row r+6: Engine Settings ---
        ttk.Label(sf, text="Simulation engine").grid(row=r + 6, column=0, sticky="w", padx=8, pady=3)
        _engine_names = {"game": "Original game sim", "pbp": "Play-by-play", "blend": "Blend (both)"}
        self.engine_var = tk.StringVar(value=_engine_names.get(self.settings.sim_engine, "Original game sim"))
        ttk.Combobox(
            sf, textvariable=self.engine_var, values=list(_engine_names.values()),
            state="readonly", width=20,
        ).grid(row=r + 6, column=1, columnspan=2, sticky="w", padx=4)

        ttk.Label(sf, text="Portfolio mode").grid(row=r + 6, column=3, sticky="w", padx=8, pady=3)
        self.portfolio_mode_var = tk.StringVar(value=self.settings.portfolio_mode)
        ttk.Combobox(
            sf, textvariable=self.portfolio_mode_var,
            values=["uniform", "hybrid"],
            state="readonly", width=16,
        ).grid(row=r + 6, column=4, columnspan=2, sticky="w", padx=4)

        self.nba_status_label = ttk.Label(sf, text="")
        self.nba_status_label.grid(row=r + 7, column=0, columnspan=8, sticky="w", padx=8, pady=3)
        try:
            import nba_feed as _nf
            self.nba_status_label.config(text=_nf.data_status(self.settings.nba_cache_dir)["text"])
        except Exception:
            self.nba_status_label.config(text="NBA data: nba_feed.py not found")

        # --- Payout Buttons ---
        ttk.Button(
            sf, text="Load $12K Piggy Payout", command=self.load_piggy_payout
        ).grid(row=r + 8, column=0, columnspan=4, sticky="w", padx=8, pady=3)
        
        ttk.Button(
            sf, text="Load $4K Piggy Payout", command=self.load_4k_payout
        ).grid(row=r + 9, column=0, columnspan=4, sticky="w", padx=8, pady=3)  
        
        ttk.Button(
            sf, text="Load $3.5K Piggy Payout", command=self.load_3_5k_payout
        ).grid(row=r + 10, column=0, columnspan=4, sticky="w", padx=8, pady=3)
        
    def load_piggy_payout(self):
        self.settings.contest_entries = 207792
        self.settings.entry_fee = 0.05
        self.settings.payout_tiers_text = """1,1,350
2,2,250
3,3,150
4,4,125
5,5,100
6,6,75
7,8,50
9,10,30
11,12,20
13,15,15
16,20,10
21,30,7.5
31,50,5
51,75,3
76,100,2
101,250,1
251,500,0.75
501,1000,0.50
1001,2000,0.30
2001,5000,0.20
5001,10000,0.15
10001,30000,0.12
30001,87175,0.10"""
        self.setting_vars["contest_entries"].set("207792")
        self.setting_vars["entry_fee"].set("0.05")
        messagebox.showinfo("Payout Loaded", "Successfully loaded the $12K Piggy Bank Shot payout structure!\nEntries: 207,792\nFee: $0.05")

    def load_4k_payout(self):
        self.settings.contest_entries = 95808
        self.settings.entry_fee = 0.05
        self.settings.payout_tiers_text = """1,1,200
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
        self.setting_vars["contest_entries"].set("95808")
        self.setting_vars["entry_fee"].set("0.05")
        messagebox.showinfo("Payout Loaded", "Successfully loaded the $4K Piggy Bank Shot payout!\nEntries: 95,808\nFee: $0.05")

    def load_3_5k_payout(self):
        self.settings.contest_entries = 83832
        self.settings.entry_fee = 0.05
        self.settings.payout_tiers_text = """1,1,150
2,2,100
3,3,70
4,4,50
5,5,30
6,6,20
7,7,15
8,8,10
9,10,7.5
11,12,5
13,15,4
16,20,3
21,25,2.5
26,30,2
31,40,1.5
41,60,1.25
61,100,1
101,150,0.75
151,250,0.5
251,500,0.3
501,1000,0.25
1001,3000,0.2
3001,7500,0.15
7501,22880,0.1"""
        self.setting_vars["contest_entries"].set("83832")
        self.setting_vars["entry_fee"].set("0.05")
        messagebox.showinfo("Payout Loaded", "Successfully loaded the $3.5K Piggy Bank Shot payout!\nEntries: 83,832\nFee: $0.05")

    def build_exposure_tab(self):
        tab = ttk.Frame(self.tabs)
        self.tabs.add(tab, text="Exposure")

        bar = ttk.Frame(tab)
        bar.pack(fill="x", padx=5, pady=5)
        ttk.Label(
            bar,
            text="Double-click Min % / Max % to edit.  "
                 "Min 100 = lock, Max 0 = ban, blank Max = global default.",
        ).pack(side="left")
        ttk.Button(bar, text="Reset limits", command=self.reset_limits).pack(side="right")

        columns = ("player", "team", "projection", "ownership", "min", "max", "exposure")
        self.exposure_tree = ttk.Treeview(tab, columns=columns, show="headings")
        for c in columns:
            self.exposure_tree.heading(
                c, text={"min": "Min %", "max": "Max %",
                         "exposure": "Portfolio %"}.get(c, c.title())
            )
            self.exposure_tree.column(c, width=120, anchor="center")
        self.exposure_tree.column("player", width=220, anchor="w")
        make_sortable(self.exposure_tree)
        self.exposure_tree.bind("<Double-1>", self.edit_limit_cell)
        self.exposure_tree.pack(fill="both", expand=True)

    def build_player_pool_tab(self):
        tab = ttk.Frame(self.tabs)
        self.tabs.add(tab, text="Player Pool")

        cols = ("name", "pos", "team", "salary", "projection",
                "own", "opt", "ceiling", "floor", "gpp", "value", "leverage")
        self.player_tree = ttk.Treeview(tab, columns=cols, show="headings")
        for c in cols:
            self.player_tree.heading(c, text=c.upper())
            self.player_tree.column(c, width=90, anchor="center")
        self.player_tree.column("name", width=220, anchor="w")
        make_sortable(self.player_tree)
        self.player_tree.pack(fill="both", expand=True)

    def build_portfolio_tab(self):
        tab = ttk.Frame(self.tabs)
        self.tabs.add(tab, text="Portfolio")

        names = []
        seen = Counter()
        for slot, _ in self.settings.slots():
            seen[slot] += 1
            names.append(slot if seen[slot] == 1 else f"{slot}{seen[slot]}")

        self.portfolio_cols = ["#"] + names + ["Salary", "Proj", "Own%", "Top1%", "ROI", "Build", "Corr"]
        self.portfolio_tree = ttk.Treeview(tab, columns=self.portfolio_cols, show="headings")
        for c in self.portfolio_cols:
            self.portfolio_tree.heading(c, text=c)
            self.portfolio_tree.column(
                c,
                width=45 if c == "#" else (70 if c in ("Salary", "Proj", "Own%", "Top1%", "ROI") else 130),
                anchor="center",
            )
        make_sortable(self.portfolio_tree)
        self.portfolio_tree.pack(fill="both", expand=True)

    def add_ownership_slate(self):
        slate_path = filedialog.askopenfilename(
            title="1) Select the slate CSV (projections/salaries, pre-lock)",
            filetypes=[("CSV Files", "*.csv")],
        )
        if not slate_path:
            return

        res_path = filedialog.askopenfilename(
            title="2) Select the FanDuel contest results CSV (has %Drafted)",
            filetypes=[("CSV Files", "*.csv")],
        )
        if not res_path:
            return

        try:
            self.read_settings()
            n_slots = len(self.settings.slots())
            pool = DataLoader().load_slate(slate_path, self.settings, lambda *a: None)
            res = pd.read_csv(res_path, encoding="utf-8-sig",
                              engine="python", on_bad_lines="skip")
            info = GBOwnershipModel().save_slate(
                pool, parse_drafted(res), os.path.basename(res_path), n_slots,
            )
            by_id, by_name = results_player_scores(res)
            pinfo = ProjectionModel().save_slate(
                pool, by_id, by_name, os.path.basename(res_path),
                load_cached_logs(self.settings.nba_cache_dir), n_slots,
            )
            model = GBOwnershipModel()
            self.backtest_output.delete("1.0", "end")
            self.backtest_output.insert(
                "end",
                f"Ownership data: {info}\n"
                f"Projection data: {pinfo}\n"
                f"Total saved slates: {model.n_slates()}\n",
            )
        except Exception as e:
            self.backtest_output.insert("end", f"Failed to add slate: {e}\n")

    def auto_add_results(self):
        paths = filedialog.askopenfilenames(
            title="Select FanDuel contest results CSV(s) - the slate is found automatically",
            filetypes=[("CSV Files", "*.csv")],
        )
        if not paths:
            return
        self.backtest_output.delete("1.0", "end")
        self.backtest_output.insert("end", "Importing...\n")
        self.root.update_idletasks()
        try:
            import sys as _sys
            from results_import import import_results
            self.read_settings()
            me = _sys.modules[__name__]
            text = "\n\n".join(import_results(me, p, self.settings) for p in paths)
        except Exception as e:
            text = f"Auto-add failed: {e}"
        self.backtest_output.delete("1.0", "end")
        self.backtest_output.insert("end", text + "\n")

    def run_batch_backtest(self):
        paths = filedialog.askopenfilenames(
            title="Select one or more FanDuel contest results CSVs",
            filetypes=[("CSV Files", "*.csv")],
        )
        if not paths:
            return

        self.backtest_output.delete("1.0", "end")
        self.backtest_output.insert("end", f"Backtesting {len(paths)} file(s)...\n")
        self.root.update_idletasks()

        try:
            self.read_settings()
            text = batch_backtest(list(paths), self.settings)
        except Exception as e:
            text = f"Batch backtest failed: {e}"

        self.backtest_output.delete("1.0", "end")
        self.backtest_output.insert("end", text + "\n\n" + backtest_history_report() + "\n")

    def show_backtest_history(self):
        self.backtest_output.delete("1.0", "end")
        self.backtest_output.insert("end", backtest_history_report() + "\n")

    def evaluate_projection_model(self):
        self.backtest_output.delete("1.0", "end")
        self.backtest_output.insert("end", "Cross-validating...\n")
        self.root.update_idletasks()
        try:
            text = ProjectionModel().report()
        except Exception as e:
            text = f"Evaluation failed: {e}"
        self.backtest_output.delete("1.0", "end")
        self.backtest_output.insert("end", text + "\n")

    def evaluate_ownership_model(self):
        self.backtest_output.delete("1.0", "end")
        self.backtest_output.insert("end", "Cross-validating...\n")
        self.root.update_idletasks()
        try:
            text = GBOwnershipModel().cross_validate()
        except Exception as e:
            text = f"Evaluation failed: {e}"
        self.backtest_output.delete("1.0", "end")
        self.backtest_output.insert("end", text + "\n")

    def run_historical_backtest(self):
        file_path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
        if not file_path:
            return

        try:
            results_df = read_results_csv(file_path)
            results_df.columns = [str(c).strip() for c in results_df.columns]
            if 'Player' not in results_df.columns or 'FPTS' not in results_df.columns:
                raise ValueError(
                    "Results file needs 'Player' and 'FPTS' columns "
                    f"(found: {list(results_df.columns)})"
                )

            player_df = results_df[['Player', 'FPTS']].dropna()
            player_lookup = {
                name_key(k): float(v)
                for k, v in zip(player_df['Player'], pd.to_numeric(player_df['FPTS'], errors='coerce'))
                if pd.notna(v)
            }

            self.backtest_output.delete("1.0", "end")

            # 1. Parse actual lineups from the CSV
            user_df = results_df[results_df['EntryName'].astype(str).str.contains('icemamba', case=False, na=False)] if 'EntryName' in results_df.columns else results_df
            if len(user_df) == 0 or len(user_df) == len(results_df):
                if len(results_df) < 500:
                    user_df = results_df
                else:
                    self.backtest_output.insert("end", "Error: Could not find your entries (icemamba) in this results file.\n")
                    return

            id_to_name = {}
            contest_own = {}
            for _, r in results_df.drop_duplicates(subset=['Player']).iterrows():
                p_str = str(r['Player'])
                m = re.search(r'(.*?)\s*\((\d+-\d+)\)', p_str)
                if m:
                    pid = m.group(2)
                    id_to_name[pid] = m.group(1).strip()
                    try:
                        own_str = str(r.get('%Drafted', '0')).replace('%','')
                        contest_own[pid] = float(own_str)
                    except:
                        contest_own[pid] = 0.0

            parsed_lineups_pids = []
            scored_lineups = []
            for _, row in user_df.iterrows():
                lineup_str = str(row['Lineup'])
                pids = re.findall(r"\((\d+-\d+)\)", lineup_str)
                parsed_lineups_pids.append(pids)
                score = sum(player_lookup.get(name_key(id_to_name.get(pid, "")), 0.0) for pid in pids)
                scored_lineups.append(score)

            # 2. Calculate Field Ranks & Payouts
            entry_df = results_df.drop_duplicates(subset=['Rank']).sort_values('Rank') if 'Rank' in results_df.columns else results_df.drop_duplicates(subset=['Points']).sort_values('Points', ascending=False)
            field_pts_asc = np.sort(pd.to_numeric(entry_df['Points'], errors='coerce').dropna().values)
            n_field = len(field_pts_asc)
            
            def parse_payout(x):
                try: return float(str(x).replace('$','').replace(',',''))
                except: return 0.0
                
            field_won_col = next((c for c in ['Won', 'Winnings', 'Prize', 'Payout', 'Amount Won'] if c in entry_df.columns), None)
            payouts_by_rank = entry_df[field_won_col].apply(parse_payout).values if field_won_col else np.zeros(n_field)

            # 3. Find the pool.csv directly from the selected results.csv folder
            base_dir = os.path.dirname(file_path)
            pool_csv = None
            if os.path.isdir(base_dir):
                runs = sorted([d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))])
                if runs:
                    pool_csv = os.path.join(base_dir, runs[-1], "pool.csv")

            proj_own_map = {}
            if pool_csv and os.path.exists(pool_csv):
                df_pool = pd.read_csv(pool_csv)
                if 'name' in df_pool.columns and 'ownership' in df_pool.columns:
                    proj_own_map = dict(zip(df_pool['name'], df_pool['ownership'] * 100))

            # 4. Calculate Ownership Tiers for ACTUAL and PROJECTED
            actual_tier_owns = {"won": [], "top1": [], "top5": [], "cashed": [], "missed": []}
            proj_your_tier_owns = {"won": [], "top1": [], "top5": [], "cashed": [], "missed": []}
            
            for pids, score in zip(parsed_lineups_pids, scored_lineups):
                total_own = sum(contest_own.get(pid, 0.0) for pid in pids)
                y_proj_own = sum(proj_own_map.get(id_to_name.get(pid, ""), 0.0) for pid in pids)
                
                idx = np.searchsorted(field_pts_asc, score, side='right')
                rank = n_field - idx + 1
                pct = rank / n_field
                is_cashed = payouts_by_rank[rank - 1] > 0 if rank <= len(payouts_by_rank) else False

                if rank == 1: 
                    actual_tier_owns["won"].append(total_own)
                    proj_your_tier_owns["won"].append(y_proj_own)
                if pct <= 0.01: 
                    actual_tier_owns["top1"].append(total_own)
                    proj_your_tier_owns["top1"].append(y_proj_own)
                if pct <= 0.05: 
                    actual_tier_owns["top5"].append(total_own)
                    proj_your_tier_owns["top5"].append(y_proj_own)
                if is_cashed: 
                    actual_tier_owns["cashed"].append(total_own)
                    proj_your_tier_owns["cashed"].append(y_proj_own)
                else: 
                    actual_tier_owns["missed"].append(total_own)
                    proj_your_tier_owns["missed"].append(y_proj_own)

            # 5. Calculate Ownership Tiers for the FIELD
            field_tier_owns = {"won": [], "top1": [], "top5": [], "cashed": [], "missed": []}
            proj_field_tier_owns = {"won": [], "top1": [], "top5": [], "cashed": [], "missed": []}
            
            field_df = results_df.drop_duplicates(subset=['Lineup']) if 'Lineup' in results_df.columns else pd.DataFrame()
            for _, f_row in field_df.iterrows():
                f_lineup_str = str(f_row['Lineup'])
                f_pids = re.findall(r"\((\d+-\d+)\)", f_lineup_str)
                if not f_pids: continue
                
                f_score = pd.to_numeric(f_row.get('Points'), errors='coerce')
                if pd.isna(f_score): continue
                
                f_total_own = sum(contest_own.get(pid, 0.0) for pid in f_pids)
                f_proj_own = sum(proj_own_map.get(id_to_name.get(pid, ""), 0.0) for pid in f_pids)
                
                f_idx = np.searchsorted(field_pts_asc, f_score, side='right')
                f_rank = n_field - f_idx + 1
                f_pct = f_rank / n_field
                f_cashed = payouts_by_rank[f_rank - 1] > 0 if f_rank <= len(payouts_by_rank) else False

                if f_rank == 1:
                    field_tier_owns["won"].append(f_total_own)
                    proj_field_tier_owns["won"].append(f_proj_own)
                if f_pct <= 0.01:
                    field_tier_owns["top1"].append(f_total_own)
                    proj_field_tier_owns["top1"].append(f_proj_own)
                if f_pct <= 0.05:
                    field_tier_owns["top5"].append(f_total_own)
                    proj_field_tier_owns["top5"].append(f_proj_own)
                if f_cashed:
                    field_tier_owns["cashed"].append(f_total_own)
                    proj_field_tier_owns["cashed"].append(f_proj_own)
                else:
                    field_tier_owns["missed"].append(f_total_own)
                    proj_field_tier_owns["missed"].append(f_proj_own)

            def avg_own(lst): return sum(lst)/len(lst) if lst else 0.0
            
            self.backtest_output.insert("end", "=== HISTORICAL PERFORMANCE DASHBOARD ===\n\n")
            self.backtest_output.insert("end", f"Top Entry Score in This Contest: {results_df['Points'].max() if 'Points' in results_df.columns else 'n/a'} pts\n")
            self.backtest_output.insert("end", f"Your Best Lineup Realized Score: {round(max(scored_lineups), 2)} pts\n")
            self.backtest_output.insert("end", f"Your Average Lineup Score: {round(sum(scored_lineups)/len(scored_lineups), 2)} pts\n\n")

            self.backtest_output.insert("end", (
                f"\n=== ACTUAL OWNERSHIP: FIELD VS YOU ===\n"
                f"Tier       | Field Avg Own  |  Your Avg Own\n"
                f"-------------------------------------------\n"
                f"1st Place  | {avg_own(field_tier_owns['won']):>8.1f}%      | {avg_own(actual_tier_owns['won']):>8.1f}%\n"
                f"Top 1%     | {avg_own(field_tier_owns['top1']):>8.1f}%      | {avg_own(actual_tier_owns['top1']):>8.1f}%\n"
                f"Top 5%     | {avg_own(field_tier_owns['top5']):>8.1f}%      | {avg_own(actual_tier_owns['top5']):>8.1f}%\n"
                f"Cashed     | {avg_own(field_tier_owns['cashed']):>8.1f}%      | {avg_own(actual_tier_owns['cashed']):>8.1f}%\n"
                f"Missed     | {avg_own(field_tier_owns['missed']):>8.1f}%      | {avg_own(actual_tier_owns['missed']):>8.1f}%\n"
            ))

            if proj_own_map:
                self.backtest_output.insert("end", (
                    f"\n=== PROJECTED OWNERSHIP: FIELD VS YOU ===\n"
                    f"Tier       | Field Avg Own  |  Your Avg Own\n"
                    f"-------------------------------------------\n"
                    f"1st Place  | {avg_own(proj_field_tier_owns['won']):>8.1f}%      | {avg_own(proj_your_tier_owns['won']):>8.1f}%\n"
                    f"Top 1%     | {avg_own(proj_field_tier_owns['top1']):>8.1f}%      | {avg_own(proj_your_tier_owns['top1']):>8.1f}%\n"
                    f"Top 5%     | {avg_own(proj_field_tier_owns['top5']):>8.1f}%      | {avg_own(proj_your_tier_owns['top5']):>8.1f}%\n"
                    f"Cashed     | {avg_own(proj_field_tier_owns['cashed']):>8.1f}%      | {avg_own(proj_your_tier_owns['cashed']):>8.1f}%\n"
                    f"Missed     | {avg_own(proj_field_tier_owns['missed']):>8.1f}%      | {avg_own(proj_your_tier_owns['missed']):>8.1f}%\n"
                ))
            else:
                self.backtest_output.insert("end", "\n(Projected ownership analysis skipped: could not load pool.csv)\n")

            # 6. Prize Simulation
            try:
                fee = float(self.settings.entry_fee or 0)
                payout_path = self.settings.payout_file or ""
                prizes = None
                
                if getattr(self.settings, "payout_tiers_text", "") and fee > 0:
                    entries = n_field
                    t = PayoutTable(self.settings.payout_tiers_text, entries, fee)
                    prizes = contest_prize_stats(results_df, scored_lineups, t, fee)
                elif payout_path and os.path.exists(payout_path) and fee > 0:
                    from payouts import PayoutTable as ExtTable
                    entries = n_field
                    t = ExtTable.from_file(payout_path, entries, fee)
                    prizes = contest_prize_stats(results_df, scored_lineups, t, fee)
                    
                if prizes:
                    self.backtest_output.insert(
                        "end",
                        f"\n=== PRIZE SIMULATION ===\n"
                        f"Contest: {prizes['entries']:,} entries @ ${prizes['fee']:.2f} = "
                        f"${prizes['entries']*prizes['fee']:,.0f} prize pool\n"
                        f"You submitted {prizes['n_submitted']} entries = ${prizes['total_spent']:,.2f}\n"
                        f"Total won: ${prizes['total_won']:,.2f} "
                        f"(best single lineup: ${prizes['best_prize']:,.2f} at rank {prizes['best_rank']})\n"
                        f"Cashed: {prizes['cashing']}/{prizes['n_submitted']}\n"
                        f"Net: {prizes['net']:+,.2f}   |   ROI: {prizes['roi']*100:+.1f}%\n"
                    )
            except Exception as e:
                self.backtest_output.insert("end", f"\nPrize simulation failed: {e}\n")

            # 7. Safe ML Saving (Only if results were generated in the app)
            if self.results is not None:
                try:
                    own_info = GBOwnershipModel().save_slate(
                        self.results.pool, parse_drafted(results_df),
                        os.path.basename(file_path), len(self.settings.slots()),
                    )
                    _by_id, _by_name = results_player_scores(results_df)
                    _pi = ProjectionModel().save_slate(
                        self.results.pool, _by_id, _by_name, os.path.basename(file_path),
                        load_cached_logs(self.settings.nba_cache_dir),
                        len(self.settings.slots()),
                    )
                    self.backtest_output.insert("end", "\n(ML training data successfully updated)\n")
                except Exception as e:
                    self.backtest_output.insert("end", f"\n(ML saving skipped: {e})\n")

        except Exception as e:
            self.backtest_output.insert("end", f"Failed to parse backtest: {str(e)}\n{traceback.format_exc()}")

    def build_game_results_tab(self):
        tab = ttk.Frame(self.tabs)
        self.tabs.add(tab, text="Game Results")

        cols = ("game", "avg_score", "avg_total", "avg_margin",
                "win_pct", "ot_pct", "sims")
        self.game_tree = ttk.Treeview(tab, columns=cols, show="headings")
        headings = {
            "game": "Game", "avg_score": "Avg Score", "avg_total": "Avg Total",
            "avg_margin": "Avg Margin", "win_pct": "Win %",
            "ot_pct": "OT %", "sims": "Sims",
        }
        for col in cols:
            self.game_tree.heading(col, text=headings[col])
            self.game_tree.column(col, width=120, anchor="center")
        self.game_tree.column("game", width=240, anchor="w")
        make_sortable(self.game_tree)
        self.game_tree.pack(fill="both", expand=True)

    def build_learning_tab(self):
        tab = ttk.Frame(self.tabs)
        self.tabs.add(tab, text="Contest Learning")

        cols = ("metric", "value")
        self.learning_tree = ttk.Treeview(tab, columns=cols, show="headings")
        self.learning_tree.heading("metric", text="Metric")
        self.learning_tree.heading("value", text="Historical Average")
        self.learning_tree.column("metric", width=300, anchor="w")
        self.learning_tree.column("value", width=200, anchor="center")
        self.learning_tree.pack(fill="both", expand=True)

    def build_simulation_tab(self):
        tab = ttk.Frame(self.tabs)
        self.tabs.add(tab, text="Simulation")
        self.sim_text = ScrolledText(tab, font=("Courier New", 10))
        self.sim_text.pack(fill="both", expand=True)

    def build_news_tab(self):
        tab = ttk.Frame(self.tabs)
        self.tabs.add(tab, text="News")
        self.news_tab = tab
        self.news_pool = None
        self.news_snap = None

        bar = ttk.Frame(tab)
        bar.pack(fill="x", padx=5, pady=5)
        ttk.Button(bar, text="Fetch news now", command=self.on_fetch_news).pack(side="left")
        ttk.Label(bar, text="   Play % override (0-100):").pack(side="left")
        self.news_ovr_var = tk.StringVar(value="")
        ttk.Entry(bar, textvariable=self.news_ovr_var, width=6).pack(side="left", padx=4)
        ttk.Button(bar, text="Set on selected", command=self.on_news_override).pack(side="left", padx=2)
        ttk.Button(bar, text="Clear override", command=self.on_news_clear).pack(side="left", padx=2)
        self.news_info = ttk.Label(bar, text="")
        self.news_info.pack(side="right")

        from news_monitor import MonitorController
        self.monitor_ctl = MonitorController(
            self.settings, self._slate_names, self._lineup_counts, self.post, self.log,
        )
        prefs = self._load_monitor_prefs()

        mon = ttk.LabelFrame(tab, text="Late-news watch (alerts + phone access)")
        mon.pack(fill="x", padx=5, pady=3)

        r1 = ttk.Frame(mon)
        r1.pack(fill="x", padx=4, pady=2)
        ttk.Label(r1, text="Check every (sec):").pack(side="left")
        self.mon_interval_var = tk.StringVar(value=str(prefs.get("interval", 90)))
        ttk.Entry(r1, textvariable=self.mon_interval_var, width=5).pack(side="left", padx=4)
        ttk.Label(r1, text="  Phone push topic (ntfy.sh):").pack(side="left")
        self.mon_topic_var = tk.StringVar(value=prefs.get("topic", ""))
        ttk.Entry(r1, textvariable=self.mon_topic_var, width=24).pack(side="left", padx=4)
        self.mon_phone_var = tk.BooleanVar(value=prefs.get("phone", True))
        ttk.Checkbutton(r1, text="Phone page, port", variable=self.mon_phone_var).pack(side="left", padx=6)
        self.mon_port_var = tk.StringVar(value=str(prefs.get("port", 8766)))
        ttk.Entry(r1, textvariable=self.mon_port_var, width=6).pack(side="left")
        self.mon_button = ttk.Button(r1, text="Start watching", command=self.on_toggle_monitor)
        self.mon_button.pack(side="left", padx=10)
        self.mon_status = ttk.Label(r1, text="monitor off")
        self.mon_status.pack(side="left")

        r2 = ttk.Frame(mon)
        r2.pack(fill="x", padx=4, pady=2)
        ttk.Label(r2, text="Open on your phone:").pack(side="left")
        self.mon_url_var = tk.StringVar(value="")
        ttk.Entry(r2, textvariable=self.mon_url_var, width=58, state="readonly").pack(side="left", padx=4)

        r3 = ttk.Frame(mon)
        r3.pack(fill="x", padx=4, pady=2)
        ttk.Label(r3, text="Quick update (e.g. tatum out; brown 50):").pack(side="left")
        self.manual_var = tk.StringVar(value="")
        e = ttk.Entry(r3, textvariable=self.manual_var, width=44)
        e.pack(side="left", padx=4)
        e.bind("<Return>", lambda ev: self.on_manual_update())
        ttk.Button(r3, text="Apply", command=self.on_manual_update).pack(side="left", padx=2)
        ttk.Button(r3, text="Rebuild lineups now", command=self.on_remote_rebuild).pack(side="left", padx=10)

        self.manual_msg = ttk.Label(mon, text="")
        self.manual_msg.pack(anchor="w", padx=6)

        acols = ("time", "player", "change", "lineups", "note")
        self.alert_tree = ttk.Treeview(mon, columns=acols, show="headings", height=4)
        for c, w, t in [("time", 70, "Time"), ("player", 160, "Player"), ("change", 220, "Change"),
                        ("lineups", 140, "Your lineups"), ("note", 520, "Note")]:
            self.alert_tree.heading(c, text=t)
            self.alert_tree.column(c, width=w, anchor="w")
        self.alert_tree.pack(fill="x", padx=4, pady=3)

        ttk.Label(
            tab,
            text="Overrides beat the feed. 0 = out (removed from the pool), 100 = plays. "
                 "In-between values are simulated as a chance of sitting, with teammates absorbing his usage "
                 "in exactly those sims.",
        ).pack(anchor="w", padx=8)

        cols = ("player", "team", "status", "play", "override", "slate", "note")
        self.news_tree = ttk.Treeview(tab, columns=cols, show="headings", height=22)
        for c, w, t in [("player", 170, "Player"), ("team", 150, "Team"), ("status", 100, "Status"),
                        ("play", 70, "Play %"), ("override", 80, "Override"),
                        ("slate", 55, "On slate"), ("note", 520, "Latest note")]:
            self.news_tree.heading(c, text=t)
            self.news_tree.column(c, width=w, anchor="w")
        self.news_tree.pack(fill="both", expand=True, padx=5, pady=5)
        make_sortable(self.news_tree)

    def refresh_news_tree(self, snap):
        import nba_news as nn
        self.news_snap = snap
        slate = set()
        if self.news_pool is not None:
            slate = {nn.name_key(p.name) for p in self.news_pool}
        ovr = {nn.name_key(k): v for k, v in self.settings.news_overrides.items()}
        self.news_tree.delete(*self.news_tree.get_children())
        rows = sorted(snap.injuries.items(), key=lambda kv: (kv[0] not in slate, kv[1]["prob"]))
        for k, i in rows:
            o = ovr.get(k)
            self.news_tree.insert("", "end", iid=k, values=(
                i["name"], i["team"], i["status"], f"{i['prob'] * 100:.0f}",
                "" if o is None else f"{o * 100:.0f}",
                "Y" if k in slate else "", i["comment"][:200]))
        age = int((time.time() - snap.fetched_at) / 60) if snap.fetched_at else 0
        self.news_info.config(
            text=f"{snap.source} | {len(snap.injuries)} players | {len(snap.games)} games | {age} min old")

    def on_fetch_news(self):
        def work():
            try:
                import nba_news as nn
                snap = nn.NewsFeed(log=self.log).get(force=True)
                self.post("news_rows", snap)
            except Exception as e:
                self.log(f"News fetch failed ({e})")
        threading.Thread(target=work, daemon=True).start()

    def on_news_override(self):
        try:
            v = float(self.news_ovr_var.get()) / 100.0
        except ValueError:
            messagebox.showerror("News", "Enter a number from 0 to 100")
            return
        v = min(max(v, 0.0), 1.0)
        for iid in self.news_tree.selection():
            name = self.news_tree.item(iid, "values")[0]
            self.settings.news_overrides[name] = v
        if getattr(self, "news_snap", None):
            self.refresh_news_tree(self.news_snap)

    def on_news_clear(self):
        for iid in self.news_tree.selection():
            name = self.news_tree.item(iid, "values")[0]
            self.settings.news_overrides.pop(name, None)
        if getattr(self, "news_snap", None):
            self.refresh_news_tree(self.news_snap)

    def _monitor_prefs_path(self):
        return os.path.join(os.path.dirname(os.path.abspath(__file__)), "monitor_prefs.json")

    def _load_monitor_prefs(self):
        try:
            with open(self._monitor_prefs_path(), "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def _save_monitor_prefs(self, **kw):
        try:
            with open(self._monitor_prefs_path(), "w", encoding="utf-8") as f:
                json.dump(kw, f)
        except Exception:
            pass

    def _slate_names(self):
        from nba_news import name_key as _nk
        out = {}
        pools = [getattr(self, "pool", None), getattr(self, "news_pool", None),
                 getattr(self.results, "pool", None) if self.results else None]
        for pool in pools:
            if pool is None:
                continue
            try:
                for p in pool.all_players():
                    out[_nk(p.name)] = p.name
                for n in list(getattr(pool, "news_removed", {}) or {}):
                    out[_nk(n)] = n
            except Exception:
                pass
        return out

    def _lineup_counts(self):
        from nba_news import name_key as _nk
        res = self.results
        if not res or not res.lineups:
            return {}, 0
        try:
            pl = res.pool.all_players()
            counts = {}
            for lu in res.lineups:
                for i in lu:
                    k = _nk(pl[i].name)
                    counts[k] = counts.get(k, 0) + 1
            return counts, len(res.lineups)
        except Exception:
            return {}, 0

    def on_toggle_monitor(self):
        ctl = self.monitor_ctl
        if ctl.monitor is not None:
            ctl.stop()
            self.mon_button.config(text="Start watching")
            self.mon_url_var.set("")
            self.mon_status.config(text="monitor off")
            return

        try:
            interval = float(self.mon_interval_var.get())
        except ValueError:
            interval = 90.0
        try:
            port = int(self.mon_port_var.get())
        except ValueError:
            port = 8766

        topic = self.mon_topic_var.get().strip()
        phone = bool(self.mon_phone_var.get())
        url = ctl.start(interval, topic, phone, port)
        self._save_monitor_prefs(interval=interval, topic=topic, phone=phone, port=port)
        self.mon_url_var.set(url)
        self.mon_button.config(text="Stop watching")
        bits = [f"watching every {int(max(interval, 30))}s"]
        if topic:
            bits.append(f"push to ntfy topic '{topic}'")
        self.mon_status.config(text=" | ".join(bits))
        if self.news_snap is not None:
            ctl.set_baseline(self.news_snap, self.settings.news_overrides)

    def on_manual_update(self):
        text = self.manual_var.get().strip()
        if not text:
            return
        if self.news_snap is not None:
            self.monitor_ctl.known.update({k: i["name"] for k, i in self.news_snap.injuries.items()})
        msg = self.monitor_ctl.apply_manual_text(text)
        self.manual_msg.config(text=msg + "   -> press 'Rebuild lineups now' to apply")
        self.manual_var.set("")

    def on_remote_rebuild(self):
        if str(self.start_button["state"]) == "disabled":
            self.log("Rebuild requested but a run is already in progress")
            return
        self.log("Rebuilding lineups with the latest news / overrides")
        self.on_generate()

    def on_alerts(self, fresh):
        for c in fresh:
            n = self._lineup_counts()[0].get(c["key"], 0)
            from news_monitor import label_for
            self.alert_tree.insert("", 0, values=(
                time.strftime("%H:%M:%S", time.localtime(c["t"])), c["name"],
                f"{label_for(c['old'])} -> {label_for(c['new'])}",
                f"{n} lineups" if n else "-", c.get("comment", "")[:160]))
        names = ", ".join(f"{c['name']} ({c['kind'].lower()})" for c in fresh[:4])
        self.alert_banner.config(text=f"LATE NEWS: {names} - open the News tab, then rebuild (click to dismiss)")
        self.alert_banner.pack(fill="x", before=self.tabs)
        try:
            self.tabs.select(self.news_tab)
        except Exception:
            pass

    def build_log_tab(self):
        tab = ttk.Frame(self.tabs)
        self.tabs.add(tab, text="Log")
        self.log_text = ScrolledText(tab)
        self.log_text.pack(fill="both", expand=True)

    def log(self, msg): self.q.put(("log", str(msg)))
    def update_progress(self, current, total): self.q.put(("progress", (current, total)))
    def set_status(self, status): self.q.put(("status", status))
    def stats(self, **kw): self.q.put(("stats", kw))
    def post(self, kind, payload=None): self.q.put((kind, payload))

    def poll_queue(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "log":
                    self.log_text.insert(tk.END, payload + "\n")
                    self.log_text.see(tk.END)
                elif kind == "progress":
                    cur, total = payload
                    self.progress["value"] = cur / max(total, 1) * 100
                elif kind == "status":
                    self.status_label.config(text=payload)
                elif kind == "stopped":
                    self.set_running(False)
                    self.status_label.config(text="Stopped by user")
                elif kind == "nba_status":
                    self.nba_status_label.config(text=payload)
                elif kind == "stats":
                    self.lineups_label.config(text=f"Candidates: {payload['lineups']}")
                    self.accepted_label.config(text=f"Selected: {payload['accepted']}")
                    self.rejected_label.config(text=f"Rejected: {payload['rejected']}")
                elif kind == "news":
                    snap, rep_, pool_ = payload
                    self.news_pool = pool_
                    self.refresh_news_tree(snap)
                    self.monitor_ctl.set_baseline(snap, self.settings.news_overrides)
                elif kind == "alert":
                    self.on_alerts(payload)
                elif kind == "override_changed":
                    if self.news_snap is not None:
                        self.refresh_news_tree(self.news_snap)
                elif kind == "rebuild":
                    self.on_remote_rebuild()
                elif kind == "news_rows":
                    self.refresh_news_tree(payload)
                elif kind == "pool":
                    self.refresh_player_tree(payload)
                    self.refresh_exposure_tree(payload)
                elif kind == "game_summary":
                    self.refresh_game_results(payload)
                elif kind == "report":
                    self.sim_text.delete("1.0", tk.END)
                    self.sim_text.insert(tk.END, payload)
                elif kind == "done":
                    self.on_done(payload)
                elif kind == "dff_loaded":
                    new_path = payload
                    self.slate_var.set(new_path)
                    self.log(f"DFF file saved to: {new_path}")
                    # Trigger the normal load slate flow
                    self.on_load_slate_from_path(new_path)
                elif kind == "error":
                    self.log_text.insert(tk.END, payload + "\n")
                    self.status_label.config(text="Error - see Log tab")
                    self.set_running(False)
        except queue.Empty:
            pass
        self.root.after(100, self.poll_queue)

    def set_running(self, running):
        self.start_button.config(state="disabled" if running else "normal")
        self.load_button.config(state="disabled" if running else "normal")
        self.stop_button.config(state="normal" if running else "disabled")

    def read_settings(self):
        """Copy every settings widget into self.settings (header was missing: the body sat
        inside set_running, so Auto-add / Batch / Evaluate raised 'no attribute read_settings')."""
        s = self.settings
        for label, attr, typ, scale in SETTING_FIELDS:
            text = self.setting_vars[attr].get().strip()
            if text == "":
                if attr == "seed":
                    s.seed = None
                    continue
                raise ValueError(f"{label} is empty")
                
            # NEW: Handle booleans before trying to convert to float
            if typ is bool:
                setattr(s, attr, text.lower() in ("true", "1", "yes"))
                continue
                
            val = float(text) / scale
            setattr(s, attr, int(round(val)) if typ is int else val)

        s.roster_format = self.format_var.get()
        s.use_nba_feed = bool(self.feed_var.get())
        s.use_news = bool(self.news_var.get())
        s.news_refresh_lines = bool(self.news_lines_var.get())
        s.sim_engine = {"Original game sim": "game", "Play-by-play": "pbp",
                        "Blend (both)": "blend"}.get(self.engine_var.get(), "game")
        s.use_gb_ownership = bool(self.gb_var.get())
        s.use_full_contest_field = bool(self.full_contest_var.get())  # NEW
        s.use_proj_correction = bool(self.proj_corr_var.get())
        if self.gpu_var is not None:
            s.use_gpu = bool(self.gpu_var.get())
        s.proj_source2_path = self.proj2_var.get().strip()
        s.gb_override_file = bool(self.gb_override_var.get())
        s.contest_type = self.contest_var.get()
        s.contest_objective = self.objective_var.get()
        s.portfolio_mode = self.portfolio_mode_var.get()
        s.slate_path = self.slate_var.get()
        s.template_path = self.template_var.get()
        s.output_path = self.output_var.get()

        if s.salary_floor > s.salary_cap:
            raise ValueError("Salary floor is above the cap")

    def on_load_slate(self):
        path = filedialog.askopenfilename(
            title="Slate CSV", filetypes=[("CSV", "*.csv"), ("All", "*.*")],
        )
        if not path:
            return
        self.slate_var.set(path)
        try:
            self.read_settings()
            pool = DataLoader().load_slate(path, self.settings, self.log)
            OwnershipEngine().apply(pool, len(self.settings.slots()), log=self.log)
            self.pool = pool
            self.refresh_player_tree(pool)
            self.refresh_exposure_tree(pool)
        except Exception as e:
            messagebox.showerror("Load failed", str(e))
            
    def on_load_slate_from_path(self, path):
        if not path:
            return
        try:
            self.read_settings()
            pool = DataLoader().load_slate(path, self.settings, self.log)
            OwnershipEngine().apply(pool, len(self.settings.slots()), log=self.log)
            self.pool = pool
            self.refresh_player_tree(pool)
            self.refresh_exposure_tree(pool)
        except Exception as e:
            messagebox.showerror("Load failed", str(e))
            
    def on_refresh_nba(self):
        def work():
            try:
                import nba_feed as nf
                self.log("Refreshing NBA game logs...")
                nf.refresh(self.settings.nba_cache_dir, log=self.log)
                self.post("nba_status", nf.data_status(self.settings.nba_cache_dir)["text"])
            except Exception as e:
                self.log(f"NBA refresh failed: {e}")
        threading.Thread(target=work, daemon=True).start()

    def on_tune_halflife(self):
        def work():
            try:
                from nba_feed import NBAFeed, tune_halflife
                self.log("Tuning recency half-life (walk-forward on game logs)...")
                lg = NBAFeed(self.settings.nba_cache_dir, log=self.log).get_logs()
                table, best = tune_halflife(lg)
                self.log("\n" + table.to_string(index=False))
                self.log(f"Lowest fantasy-point error at half-life {best} games - "
                         "set 'NBA half-life' to try it.")
            except Exception as e:
                self.log(f"Half-life tuning failed: {e}")
        threading.Thread(target=work, daemon=True).start()

    def on_load_template(self):
        path = filedialog.askopenfilename(
            title="FanDuel template / player list CSV",
            filetypes=[("CSV", "*.csv"), ("All", "*.*")],
        )
        if path:
            self.template_var.set(path)

    def on_pick_proj2(self):
        path = filedialog.askopenfilename(
            title="Second projection source (optional)",
            filetypes=[("CSV", "*.csv"), ("All", "*.*")],
        )
        if path:
            self.proj2_var.set(path)

    def on_pick_output(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".csv", filetypes=[("CSV", "*.csv")],
        )
        if path:
            self.output_var.set(path)

    def on_generate(self):
        try:
            self.read_settings()
        except ValueError as e:
            messagebox.showerror("Settings", str(e))
            return

        if not self.settings.slate_path:
            messagebox.showinfo("Slate", "Load a slate CSV first")
            return

        self.stop_event.clear()
        self.set_running(True)
        self.export_button.config(state="disabled")
        pool = self.pool

        def work():
            try:
                Pipeline(self.settings, self, self.stop_event).run(pool)
            except Exception:
                self.post("error", traceback.format_exc())

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def on_done(self, res):
        self.results = res
        try:
            SlateArchive().archive_run(self.settings, res, self.log)
        except Exception as e:
            self.log(f"Slate archive failed: {e}")

        self.pool = res.pool
        self.set_running(False)
        self.export_button.config(state="normal")

        tree = self.portfolio_tree
        tree.delete(*tree.get_children())
        players = res.pool.all_players()
        for k, (lu, st) in enumerate(zip(res.lineups, res.lineup_stats)):
            tree.insert("", "end", values=(
                [k + 1]
                + [players[i].name for i in lu]
                + [f"${st['salary']:,.0f}", f"{st['proj']:.1f}",
                   f"{st['own']:.0f}", f"{st['top1']:.1%}", f"{st['roi']:+.0%}",
                   f"{st['construction']:.0f}", f"{st['corr']:+.2f}"]
            ))

        self.refresh_exposure_tree(res.pool, res.lineups)
        self.tabs.select(3)

    def on_export(self):
        if not self.results:
            return
        try:
            self.settings.output_path = self.output_var.get()
            n = Exporter().export(
                self.results.pool, self.results.lineups, self.settings,
                self.results.id_map, self.settings.output_path,
            )
            self.log(f"Exported {n} lineups to {self.settings.output_path}")
            messagebox.showinfo("Export", f"Saved {n} lineups to\n{self.settings.output_path}")
        except Exception as e:
            messagebox.showerror("Export failed", str(e))

    def refresh_player_tree(self, pool):
        tree = self.player_tree
        tree.delete(*tree.get_children())
        for p in pool:
            tree.insert("", "end", values=(
                p.name, "/".join(p.positions), p.team, f"${p.salary:,.0f}",
                f"{p.projection:.1f}", f"{p.ownership:.1%}",
                f"{p.optimal_pct:.1%}" if p.optimal_pct else "",
                f"{p.ceiling:.1f}" if p.ceiling else "",
                f"{p.floor:.1f}" if p.floor else "",
                f"{p.gpp_probability:.1%}" if p.gpp_probability else "",
                f"{p.value_score():.2f}",
                f"{p.leverage:.2f}" if p.leverage else "",
            ))

    def refresh_game_results(self, summaries):
        tree = self.game_tree
        tree.delete(*tree.get_children())
        for g in summaries:
            score = f"{g['avg_a_score']:.1f}-{g['avg_b_score']:.1f}"
            win = f"{g['a_win_pct']:.1%}/{g['b_win_pct']:.1%}"
            tree.insert("", "end", values=(
                g["game"], score, f"{g['avg_total']:.1f}", f"{g['avg_margin']:+.1f}",
                win, f"{g['ot_pct']:.1%}", g["simulations"],
            ))

    def refresh_learning_tab(self):
        tree = self.learning_tree
        tree.delete(*tree.get_children())
        summary = ContestLearningEngine(self.settings.contest_type).summarize()
        if not summary:
            return
        rows = [
            ("Historical Contests", summary["contests"]),
            ("Average Salary Used", f"${summary['avg_salary']:,.0f}"),
            ("Average Ownership Sum", f"{summary['avg_ownership']:.1f}%"),
            ("Average Stud Count", f"{summary['avg_studs']:.2f}"),
            ("Average Value Count", f"{summary['avg_values']:.2f}"),
            ("Average Largest Team Stack", f"{summary['avg_stack']:.2f}"),
            ("Average Game Total", f"{summary['avg_game_total']:.1f}"),
        ]
        for metric, value in rows:
            tree.insert("", "end", values=(metric, value))

    def refresh_exposure_tree(self, pool, lineups=None):
        tree = self.exposure_tree
        tree.delete(*tree.get_children())
        counts = Counter(i for lu in (lineups or []) for i in lu)
        n = len(lineups) if lineups else 0
        players = pool.all_players()
        for p in sorted(players, key=lambda p: -p.ownership):
            lim = self.settings.player_limits.get(p.name, [0, None])
            tree.insert("", "end", values=(
                p.name, p.team, f"{p.projection:.1f}", f"{p.ownership:.1%}",
                f"{(lim[0] or 0) * 100:g}",
                "" if lim[1] is None else f"{lim[1] * 100:g}",
                f"{counts.get(p.idx, 0) / n:.0%}" if n else "",
            ))

    def edit_limit_cell(self, event):
        tree = self.exposure_tree
        if tree.identify("region", event.x, event.y) != "cell":
            return
        col = tree.identify_column(event.x)
        name = tree["columns"][int(col[1:]) - 1]
        if name not in ("min", "max"):
            return
        item = tree.identify_row(event.y)
        x, y, w, h = tree.bbox(item, col)
        entry = ttk.Entry(tree)
        entry.place(x=x, y=y, width=w, height=h)
        entry.insert(0, tree.set(item, name))
        entry.focus()
        done = {"v": False}

        def commit(_=None):
            if done["v"]:
                return
            done["v"] = True
            text = entry.get().strip()
            entry.destroy()
            try:
                val = float(text) / 100 if text else None
            except ValueError:
                return
            player = tree.set(item, "player")
            lim = self.settings.player_limits.setdefault(player, [0.0, None])
            if name == "min":
                lim[0] = val or 0.0
            else:
                lim[1] = val
            tree.set(item, name, "" if val is None and name == "max" else f"{(val or 0) * 100:g}")

        def cancel(_=None):
            done["v"] = True
            entry.destroy()

        entry.bind("<Return>", commit)
        entry.bind("<FocusOut>", commit)
        entry.bind("<Escape>", cancel)

    def reset_limits(self):
        self.settings.player_limits.clear()
        if self.pool:
            self.refresh_exposure_tree(self.pool)

    def run(self):
        self.root.mainloop()


# ----------------------------------------------------
# MAIN
# ----------------------------------------------------

if __name__ == "__main__":
    gui = OptimizerGUI()
    gui.run()
