import os
import sys
import numpy as np
import time
import new_1 as opt
from vectorized_pbp_engine import VectorizedPBPEngine

def create_mock_pool():
    pool = opt.PlayerPool()
    for i in range(20):
        if i < 10:
            team, opp = ("T0", "T1") if i < 5 else ("T1", "T0")
        else:
            team, opp = ("T2", "T3") if i < 15 else ("T3", "T2")
            
        p = opt.Player(
            name=f"Player {i}", salary=5000 + (i*100), projection=20.0 + (i%5),
            team=team, opponent=opp, positions=["PG"], player_id=f"{i}-{i}"
        )
        pool.add_player(p)
    pool.finalize()
    return pool

def test_ultimate_engine():
    print("--- TEST 1: Ultimate PBP Execution ---")
    pool = create_mock_pool()
    rng = np.random.default_rng(42)
    
    profiles = {}
    from nba_news import name_key
    for i, p in enumerate(pool.all_players()):
        profiles[name_key(p.name)] = {
            "usg": 0.30 if i < 5 else 0.15,
            "oreb_rate": 0.10 if i < 5 else 0.02,
            "dreb_rate": 0.15 if i < 5 else 0.05,
            "ast_rate": 0.25 if i < 5 else 0.10,
        }

    try:
        import torch_directml
        device = torch_directml.device()
        print("DirectML GPU detected.")
    except ImportError:
        device = "cpu"
        print("DirectML not found, falling back to CPU.")

    engine = VectorizedPBPEngine(pool, rng, profiles=profiles, device=device)
    
    # Check starter identification
    assert engine.starter_mask.sum().item() == 20, "Should have 20 starters in mock data"
    
    t0 = time.time()
    res = engine.run(5000)
    t1 = time.time()
    
    assert res.sims.shape == (5000, 20), "Sims shape mismatch"
    assert not np.isnan(res.sims).any(), "NaNs found in sims"
    
    # Verify Team Scores were simulated
    assert res.team_scores.max() > 50, "Team scores are not being simulated!"
    
    print(f"PASS: Ran 5000 sims in {t1-t0:.2f}s")

if __name__ == "__main__":
    print("Starting Ultimate PBP Tests...\n")
    test_ultimate_engine()
    print("\nALL TESTS COMPLETE.")