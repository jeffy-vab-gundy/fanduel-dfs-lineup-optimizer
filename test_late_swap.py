import os
import sys
import numpy as np
import pandas as pd
from collections import Counter
import datetime

import new_1 as opt
import late_swap
import nba_news

def create_mock_slate():
    players = []
    for i in range(30):
        p = opt.Player(
            name=f"Player {i}",
            salary=5000 + (i * 100),
            projection=20.0 + i,
            team="T1" if i < 15 else "T2",
            opponent="T2" if i < 15 else "T1",
            # Assign positions cycling PG, SG, SF, PF, C
            positions=["PG"] if i % 5 == 0 else (["SG"] if i % 5 == 1 else (["SF"] if i % 5 == 2 else (["PF"] if i % 5 == 3 else ["C"]))),
            player_id=f"{i}-{i}"
        )
        players.append(p)
    
    pool = opt.PlayerPool()
    for p in players: pool.add_player(p)
    pool.finalize()
    
    sim = opt.SimResult(
        sims=np.random.normal(20, 5, (1000, 30)).astype(np.float32),
        game_factor=np.zeros((1000, 2)),
        starters=np.zeros(30, dtype=bool),
        team_scores=np.zeros((1000, 2, 2)),
        game_totals=np.zeros((1000, 2)),
        game_margins=np.zeros((1000, 2)),
        overtime_flags=np.zeros((1000, 2), dtype=bool)
    )
    
    class MockPSim:
        F = 20000
        def finish_pct(self, scores): return np.random.uniform(0, 1, scores.shape)
        def payouts(self, q): return np.ones_like(q)
    
    return dict(pool=pool, sim=sim, psim=MockPSim(), rng=np.random.default_rng(42))

def run_tests():
    print("Setting up 10 Late Swap Tests...")
    ctx = create_mock_slate()
    settings = opt.Settings()
    settings.lineups = 10
    
    slots = [n for n, _ in settings.slots()]
    header = ["EntryId"] + slots
    rows = [header]
    
    # Create 10 lineups. 4 players from T1, 5 players from T2.
    # Slot 0: PG (Player 0 - T1)
    # Slot 1: SG (Player 1 - T1)
    # Slot 2: SF (Player 2 - T1)
    # Slot 3: PF (Player 3 - T1)
    # Slot 4: C (Player 19 - T2)
    # Slot 5: G/F (Player 16 - T2)
    # Slot 6: F/C (Player 17 - T2)
    # Slot 7: UTIL (Player 18 - T2)
    # Slot 8: UTIL (Player 14 - T1) -> Wait, player 14 is T1. Let's use a T2 player. Player 15.
    
    for e in range(10):
        lineup = [0, 1, 2, 3, 19, 16, 17, 18, 15]
        row = [f"entry-{e}"] + [f"{i}-{i}" for i in lineup]
        rows.append(row)
        
    import io, csv
    buf = io.StringIO()
    csv.writer(buf).writerows(rows)
    text = buf.getvalue()
    
    entries = late_swap.parse_entries(text, slots)
    
    # Mock ESPN Data: Only T1 players have live scores
    nba_news.fetch_live_scores = lambda games, log: {nba_news.name_key(f"Player {i}"): float(i * 2) for i in range(15)}
    
    # Mock Games:
    # Game 1 (T1): Started at 2026-11-10 00:00:00
    # Game 2 (T2): Starts at 2026-11-11 00:00:00
    games = [
        {"home": "T1", "away": "T3", "start": "2026-11-10T00:00:00Z", "id": "123"},
        {"home": "T2", "away": "T4", "start": "2026-11-11T00:00:00Z", "id": "124"}
    ]
    
    # Set 'now' to Nov 10 at 12:00 PM (T1 is locked, T2 is not)
    now = datetime.datetime(2026, 11, 10, 12, 0, 0, tzinfo=datetime.timezone.utc).timestamp()
    
    print("\n--- RUNNING 10 LATE SWAP ITERATIONS ---")
    for i in range(10):
        try:
            res = late_swap.plan_swaps(ctx, settings, entries, games=games, now=now, mode="optimize", log=lambda *a: None)
            if not res['plan']:
                print(f"Test {i+1}: FAILED -> Plan is empty!")
                break
            
            # Check that the live score was calculated
            # T1 players in lineup: 0, 1, 2, 3. Scores = 0, 2, 4, 6 = 12.0
            score = res['plan'][0]['current_score']
            if score != 12.0:
                print(f"Test {i+1}: FAILED -> Incorrect score. Expected 12.0, got {score}")
                break
                
            print(f"Test {i+1}: PASSED | Plan entries: {len(res['plan'])} | Score calculated: {score}")
        except Exception as e:
            print(f"Test {i+1}: FAILED -> {e}")
            import traceback
            traceback.print_exc()
            break

if __name__ == "__main__":
    run_tests()