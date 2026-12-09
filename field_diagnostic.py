"""
field_diagnostic.py - measure field model accuracy vs real %Drafted

Run: python field_diagnostic.py <slate.csv> <results.csv> [more pairs...]
"""
import sys
import numpy as np
import pandas as pd
import importlib

opt = importlib.import_module("new_1")

def diagnose(slate_path, results_path):
    s = opt.Settings()
    s.slate_path = slate_path
    s.use_news = False       # don't let live news change the slate
    s.use_nba_feed = False

    # Load slate and set ownership
    pool = opt.DataLoader().load_slate(slate_path, s, lambda *a: None)
    opt.OwnershipEngine().apply(pool, len(s.slots()), log=lambda *a: None)

    # Generate the field with the user's settings
    s.field_size = 6000
    s.ownership_groups = 2
    s.ownership_error = 0.25
    rng = np.random.default_rng(0)
    fields = []
    for k in range(s.ownership_groups):
        own_k = opt.perturb_ownership(pool.array("ownership"), pool.team_idx, s.ownership_error, rng)
        f = opt.FieldGenerator().generate(pool, s, rng, s.field_size, own_k, log=lambda *a: None)
        fields.append(f)
    combined = np.vstack(fields)

    # Field exposure
    N = len(pool)
    field_exp = np.bincount(combined.ravel(), minlength=N) / len(combined)

    # Actual %Drafted
    df = pd.read_csv(results_path, encoding="utf-8-sig", engine="python", on_bad_lines="skip")
    actual = {}
    for name, drafted in zip(df["Player"], df["%Drafted"]):
        if pd.isna(name) or pd.isna(drafted):
            continue
        k = opt.name_key(str(name))
        try:
            actual[k] = float(str(drafted).rstrip("%")) / 100.0
        except ValueError:
            pass

    # Per-player comparison
    rows = []
    for i, p in enumerate(pool):
        a = actual.get(opt.name_key(p.name))
        if a is None:
            continue
        rows.append({
            "name": p.name,
            "salary": p.salary,
            "target_own": p.ownership * 100,
            "field_exp": field_exp[i] * 100,
            "actual_drafted": a * 100,
            "field_minus_actual": (field_exp[i] - a) * 100,
            "target_minus_actual": (p.ownership - a) * 100,
        })
    df2 = pd.DataFrame(rows).sort_values("actual_drafted", ascending=False)

    print(f"\n=== {slate_path.split('/')[-1]} ===")
    print(f"Players matched: {len(df2)}")
    print(f"Field exposure vs actual %Drafted: MAE {df2['field_minus_actual'].abs().mean():.2f} pts  "
          f"bias {df2['field_minus_actual'].mean():+.2f} pts")
    print(f"Target ownership vs actual %Drafted: MAE {df2['target_minus_actual'].abs().mean():.2f} pts  "
          f"bias {df2['target_minus_actual'].mean():+.2f} pts")
    print(f"Correlation (field_exp vs actual_drafted): "
          f"{df2['field_exp'].corr(df2['actual_drafted']):.3f}")
    print("\nTop 15 players by actual ownership (target vs field vs reality):")
    print(df2.head(15).to_string(index=False, float_format=lambda x: f"{x:+.2f}"))

if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) < 2 or len(args) % 2 != 0:
        sys.exit(__doc__)
    for slate, results in zip(args[0::2], args[1::2]):
        diagnose(slate, results)