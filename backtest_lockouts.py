"""Backtest helper: drop players the crowd already knew were out at lock.

A backtest rebuilds a slate from the pull that was saved at build time.  Anything announced AFTER that pull but BEFORE lock
(Deni Avdija ruled out at 10:00 after a 9:20 pull, say) is invisible to it, so the rebuilt lineups carry dead players that a
build made at lock would never have used.  A player who scored 0 FanDuel points AND was on under 2% of the contest's lineups
was out by lock: the crowd had already dropped him.  Players who simply busted (they played, so FPTS > 0) or who were still
widely owned (a real late scratch) are NOT touched, so the rule removes only players a lock-time build would also have removed.

Used by the web app's Backtest only.  Nothing here touches the live Build pipeline."""
import pandas as pd


def lock_time_outs(results_path, name_key, max_own=0.02):
    """-> {name_key: (drafted_fraction, fpts)} for every player with FPTS <= 0.5 and %Drafted < max_own in the results file."""
    df = pd.read_csv(results_path, encoding="utf-8-sig", on_bad_lines="skip", low_memory=False)
    cols = {str(c).strip(): c for c in df.columns}
    if not all(k in cols for k in ("Player", "%Drafted", "FPTS")):
        return {}
    out = {}
    for nm, dr, fp in zip(df[cols["Player"]], df[cols["%Drafted"]], df[cols["FPTS"]]):
        if pd.isna(nm) or pd.isna(dr) or pd.isna(fp):
            continue
        try:
            f = float(fp)
            d = float(str(dr).strip().rstrip("%")) / 100.0
        except ValueError:
            continue
        if f <= 0.5 and d < max_own:
            out[name_key(str(nm))] = (d, f)
    return out


def apply_lock_outs(overrides, results_path, name_key, log=print, max_own=0.02):
    """Set overrides[name] = 0.0 (out) for lock-time outs. Returns the list of names changed."""
    outs = lock_time_outs(results_path, name_key, max_own)
    changed = [nm for nm in list(overrides) if overrides[nm] > 0 and name_key(nm) in outs]
    for nm in changed:
        overrides[nm] = 0.0
    if changed:
        log(f"Backtest: removed {len(changed)} players who were already out at lock (scored 0 and on under {max_own:.0%} of contest lineups): "
            + ", ".join(changed[:8]) + (" ..." if len(changed) > 8 else ""))
    else:
        log("Backtest: no extra lock-time outs to remove.")
    return changed
