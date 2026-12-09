"""
late_swap.py - fix lineups you have ALREADY entered when news breaks
====================================================================

Input : your entries file (the CSV you uploaded to FanDuel - the app's own export works,
        and so does FanDuel's "entries" download: leading columns such as entry id /
        contest id are kept untouched).
Output: the same file with only the necessary swaps made, plus a plain-English report.

Rules it follows (FanDuel late swap):
  * a player whose game has started is LOCKED: he stays in his slot and nobody can be
    swapped in from a started game
  * every slot keeps its position eligibility; salary cap / floor and your max-per-team
    still hold, counting the locked players
What it changes:
  mode "fix"      only slots holding players who are OUT or now below `risk_prob` to play
  mode "optimize" any unlocked slot (re-optimises the whole unlocked part of each entry)
How it picks replacements:
  many candidate completions per entry (MILP, randomised objectives mixing projection,
  ceiling and low-ownership leverage) -> each full lineup is scored by the SAME simulation +
  contest field + payout table the portfolio builder uses -> best expected ROI wins, subject
  to your max-exposure cap across the whole portfolio and no duplicate lineups.
"""

import csv
import io
import re
import time
from collections import Counter
from datetime import datetime, timezone

import numpy as np

ID_RE = re.compile(r"\d+-\d+")


# ==================================================
# FILE I/O
# ==================================================

def parse_entries(text, slot_labels):
    """-> dict(rows=[list of cells], header=list, slot_cols=[...], with_name=bool)."""
    rows = list(csv.reader(io.StringIO(text.lstrip("\ufeff"))))
    rows = [r for r in rows if any(c.strip() for c in r)]
    if len(rows) < 2:
        raise ValueError("entries file has no lineups")
    header = [h.strip() for h in rows[0]]
    n = len(slot_labels)
    labels = set(slot_labels)
    cols = [i for i, h in enumerate(header) if h in labels]
    if len(cols) >= n:
        cols = cols[-n:]
    else:
        cols = list(range(len(header) - n, len(header)))
    if cols[0] < 0:
        raise ValueError("entries file has fewer columns than the roster format needs")
    sample = next((r[cols[0]] for r in rows[1:] if len(r) > cols[0] and r[cols[0]].strip()), "")
    with_name = ":" in sample or not re.fullmatch(r"\s*\d+-\d+\s*", sample)
    return dict(rows=rows, header=header, slot_cols=cols, with_name=with_name)


def cell_id(cell):
    m = ID_RE.search(cell or "")
    return m.group(0) if m else None


def entry_count(entries):
    """Number of real lineups in the entries file. FanDuel's template also carries ~100 extra rows after the entries that
    hold only the player list in the far-right columns; those are not entries and must not be counted."""
    return sum(1 for row in entries["rows"][1:]
               if any(len(row) > c and cell_id(row[c]) for c in entries["slot_cols"]))


def write_entries(entries, new_ids, names_by_id):
    """new_ids: {row_index: [id per slot]} for changed rows only."""
    out = [entries["rows"][0]]
    for r, row in enumerate(entries["rows"][1:], start=0):
        row = list(row)
        if r in new_ids:
            for c, pid in zip(entries["slot_cols"], new_ids[r]):
                row[c] = f"{pid}:{names_by_id.get(pid, '')}" if entries["with_name"] else pid
        out.append(row)
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(out)
    return buf.getvalue()


# ==================================================
# LOCKS
# ==================================================

def schedule_games(games, log=print, canon=lambda t: str(t).upper()):
    """The news feed's game list keeps only games with betting odds, and ESPN drops the odds once a game starts - so started games
    vanished from it and nothing was locked.  Re-read the scoreboard for every game (odds or not) and merge it in, so a game
    that has tipped is locked and its live box score is fetched.  Returns the combined list; never raises."""
    out = {str(g.get("id") or f"{g.get('home')}-{g.get('away')}"): dict(g) for g in (games or [])}
    try:
        import nba_news as nn
        data = nn._get_json(nn.SCOREBOARD_URL)
        n_new = 0
        for ev in (data or {}).get("events", []) or []:
            try:
                comp = ev["competitions"][0]
                teams = {c.get("homeAway"): nn.canon_team((c.get("team") or {}).get("abbreviation"))
                         for c in comp.get("competitors", [])}
                if not teams.get("home") or not teams.get("away"):
                    continue
                key = str(ev.get("id") or f"{teams['home']}-{teams['away']}")
                st = ((ev.get("status") or comp.get("status") or {}).get("type") or {})
                g = out.get(key) or dict(id=str(ev.get("id") or ""), home=teams["home"], away=teams["away"])
                if key not in out:
                    n_new += 1
                g["start"] = str(ev.get("date") or comp.get("date") or g.get("start") or "")
                g["started"] = st.get("state") in ("in", "post") or bool(st.get("completed"))
                out[key] = g
            except Exception:
                continue
        started = [f"{g.get('away')}@{g.get('home')}" for g in out.values() if g.get("started")]
        log(f"Schedule: {len(out)} games ({n_new} added from the scoreboard); started: {', '.join(started) or 'none'}")
    except Exception as e:
        log(f"Schedule refresh failed ({type(e).__name__}: {e}); using the news feed's game list only.")
    return list(out.values())


def locked_teams(games, now=None, manual=(), canon=lambda t: str(t).upper()):
    """Teams whose game has started (from the schedule feed) plus any you add by hand."""
    now = now or time.time()
    out = {canon(t) for t in manual if str(t).strip()}
    for g in games or []:
        if g.get("started"):
            out.add(canon(g.get("home")))
            out.add(canon(g.get("away")))
            continue
        s = g.get("start")
        if not s:
            continue
        try:
            t = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
            if t.tzinfo is None:
                t = t.replace(tzinfo=timezone.utc)
            if t.timestamp() <= now:
                out.add(canon(g.get("home")))
                out.add(canon(g.get("away")))
        except Exception:
            continue
    return out


# ==================================================
# MILP: complete one entry
# ==================================================

def _solve_completions(objs, pairs, slot_free, sal, team, fixed_sal, fixed_team_ct, cap, floor, max_team, n_players, extra=None):
    """pairs: list of (player index, slot index). Returns a list of assignments {slot: player}.
    extra (optional) carries the build's lineup rules: {"lin": [(weights per player, lo, hi), ...], "min_stack": k, "max_teams": k}
    where each lo / hi is already net of the locked players' contribution."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import coo_matrix

    extra = extra or {}
    P = len(pairs)
    rows, cols, vals = [], [], []
    lb, ub = [], []
    r = 0
    for s in slot_free:                                  # each free slot exactly one player
        for k, (i, ss) in enumerate(pairs):
            if ss == s:
                rows.append(r); cols.append(k); vals.append(1.0)
        lb.append(1); ub.append(1); r += 1
    by_player = {}
    for k, (i, s) in enumerate(pairs):
        by_player.setdefault(i, []).append(k)
    for i, ks in by_player.items():                      # a player at most once
        for k in ks:
            rows.append(r); cols.append(k); vals.append(1.0)
        lb.append(0); ub.append(1); r += 1
    for k, (i, s) in enumerate(pairs):                   # salary
        rows.append(r); cols.append(k); vals.append(float(sal[i]))
    lb.append(floor - fixed_sal); ub.append(cap - fixed_sal); r += 1
    by_team = {}
    for k, (i, s) in enumerate(pairs):
        by_team.setdefault(team[i], []).append(k)
    for t, ks in by_team.items():                        # max players per team
        for k in ks:
            rows.append(r); cols.append(k); vals.append(1.0)
        lb.append(0); ub.append(max_team - fixed_team_ct.get(t, 0)); r += 1

    nv = P
    vlb, vub = [0.0] * P, [1.0] * P
    for w, lo_, hi_ in extra.get("lin", ()):             # linear lineup rules (stars, chalk, ownership buckets, projection...)
        for k, (i, s) in enumerate(pairs):
            wi = float(w[i])
            if wi:
                rows.append(r); cols.append(k); vals.append(wi)
        lb.append(float(lo_)); ub.append(float(hi_)); r += 1
    teams_all = set(by_team) | set(fixed_team_ct)
    ms = int(extra.get("min_stack", 0) or 0)
    if ms > 0:                                           # some team supplies at least ms players (locked ones count)
        ys = {}
        for t in teams_all:
            ys[t] = nv; nv += 1; vlb.append(0.0); vub.append(1.0)
        for t, yv in ys.items():
            for k in by_team.get(t, ()):
                rows.append(r); cols.append(k); vals.append(1.0)
            rows.append(r); cols.append(yv); vals.append(-float(ms))
            lb.append(-float(fixed_team_ct.get(t, 0))); ub.append(np.inf); r += 1
        for yv in ys.values():
            rows.append(r); cols.append(yv); vals.append(1.0)
        lb.append(1.0); ub.append(np.inf); r += 1
    mt = int(extra.get("max_teams", 0) or 0)
    if mt > 0:                                           # at most mt teams in the lineup (locked players' teams count)
        nfree = float(len(slot_free))
        zs = {}
        for t in teams_all:
            zs[t] = nv; nv += 1
            vlb.append(1.0 if fixed_team_ct.get(t, 0) > 0 else 0.0); vub.append(1.0)
        for t, zv in zs.items():
            for k in by_team.get(t, ()):
                rows.append(r); cols.append(k); vals.append(1.0)
            rows.append(r); cols.append(zv); vals.append(-nfree)
            lb.append(-np.inf); ub.append(0.0); r += 1
        for zv in zs.values():
            rows.append(r); cols.append(zv); vals.append(1.0)
        lb.append(0.0); ub.append(float(mt)); r += 1

    A = coo_matrix((vals, (rows, cols)), shape=(r, nv)).tocsr()
    con = LinearConstraint(A, np.array(lb, float), np.array(ub, float))
    out = []
    for c in objs:
        res = milp(
            c=-np.array([c[i] for i, _ in pairs] + [0.0] * (nv - P), float),
            constraints=con,
            integrality=np.ones(nv),
            bounds=Bounds(np.array(vlb, float), np.array(vub, float)),
            options={"time_limit": 1.0, "mip_rel_gap": 0.01}
        )
        if res.status == 0 and res.x is not None:
            x = np.round(res.x).astype(int)
            out.append({pairs[k][1]: pairs[k][0] for k in range(P) if x[k] == 1})
    return out


# ==================================================
# PLANNER
# ==================================================

def make_roi_fn(ctx):
    """REVIEW: plan_swaps called roi_of() but it was never defined (NameError the first time any
    entry needed a swap).  Expected payout multiple of each candidate lineup (list of pool
    indices) under the SAME simulation, field and payout curve the portfolio builder uses."""
    sim, psim = ctx["sim"], ctx["psim"]

    def roi_of(idx_lists):
        idx = np.asarray(idx_lists, dtype=np.int64)
        scores = sim.sims[:, idx].sum(axis=2).T.astype(np.float32)      # (C, S)
        q = psim.finish_pct(scores)
        return np.asarray(psim.payouts(q), dtype=np.float64).mean(axis=1)

    return roi_of


def build_objectives(mu, ceil, own, n_cand, rng):
    """Candidate objectives for the completion MILP.  #0 = pure projection, #1 = pure ceiling, the rest mix projection,
    ceiling and a penalty on owned players (leverage), each with a little noise so the candidates really differ."""
    N = len(mu)
    scale = float(np.mean(mu)) if N else 1.0
    objs = []
    for k in range(max(1, n_cand)):
        noise = 1 + 0.06 * rng.standard_normal(N)
        if k == 0:
            a, b = 0.0, 0.0
        elif k == 1:
            a, b = 1.0, 0.0
        else:
            a, b = float(rng.uniform(0.0, 1.0)), float(rng.uniform(0.0, 1.0))
        objs.append(mu * noise + a * (ceil - mu) - b * 0.3 * scale * own)
    return objs


def choose_candidate(order, keys_new, adds_new, old_key, keys_used, use, cap_cnt, baseline_pos=None,
                     ok=None, caps=None, overlap_ok=None, mins=None, min_exempt=()):
    """Pick the best acceptable candidate.  order: candidate positions best-first.  keys_new[c]: frozenset of the candidate's
    player ids; adds_new[c]: ids it newly brings in.  ok[c]: the candidate breaks none of your lineup rules (beyond what the
    entry already broke); caps: {player id: max entries} from your per-player limits (cap_cnt for everyone else);
    overlap_ok[c]: it shares no more than Max Overlap players with another entry.
    Tiers, best first: (1) everything holds, (2) lineup rules relaxed, (3) overlap relaxed, (4) exposure caps relaxed, (5) both relaxed, (6) duplicates allowed.
    The unchanged current lineup (baseline_pos) is always acceptable.  Returns (position, note)."""
    caps = caps or {}
    mins = mins or {}

    def over(c):                     # an exposure limit broken: a max (adds) or, 11/30, a player minimum (removes)
        if any(use.get(p, 0) + 1 > caps.get(p, cap_cnt) for p in adds_new[c]):
            return True
        return bool(mins) and any(p in mins and p not in min_exempt and use.get(p, 0) - 1 < mins[p]
                                  for p in old_key - keys_new[c])

    def bad_ov(c):
        return overlap_ok is not None and not overlap_ok[c]

    def good(c):
        return ok is None or ok[c]

    tiers = ((1, ""), (2, "lineup rules relaxed"), (3, "overlap limit relaxed"), (4, "exposure cap relaxed"),
             (5, "overlap and exposure limits relaxed"), (6, "duplicate/exposure limits relaxed"))
    for tier, note in tiers:
        for c in order:
            if c == baseline_pos:
                return c, ""
            dup = keys_used.get(keys_new[c], 0) > 0 and keys_new[c] != old_key
            if dup and tier < 6:
                continue
            if tier == 1 and (over(c) or bad_ov(c) or not good(c)):
                continue
            if tier == 2 and (over(c) or bad_ov(c)):
                continue
            if tier == 3 and over(c):
                continue
            if tier == 4 and bad_ov(c):
                continue
            return c, note
    return order[0], "duplicate/exposure limits relaxed"


def parse_live_ownership(text):
    """FanDuel contest results/standings file -> {name_key: ownership fraction} from its Player / %Drafted columns.
    (Only useful if FanDuel gives you that file while the slate is still running.)"""
    import pandas as pd
    from nba_news import name_key
    raw = pd.read_csv(io.StringIO(text.lstrip("\ufeff")), low_memory=False)
    if "Player" not in raw.columns or "%Drafted" not in raw.columns:
        return {}
    out = {}
    for p, d in zip(raw["Player"], raw["%Drafted"]):
        if isinstance(p, str) and isinstance(d, str) and d.strip().endswith("%"):
            nm = re.sub(r"\s*\(.*\)\s*$", "", p).strip()
            try:
                out[name_key(nm)] = float(d.strip().rstrip("%")) / 100.0
            except ValueError:
                continue
    return out


class LineupRules:
    """The build's per-lineup rules (min stack, max teams, stars, chalk, ownership buckets, projection floors, lineup
    ownership / projection limits) so late-swap replacements follow them too.  R is new_1._active_rules(pool, settings): the
    rules as they apply to this slate, with any rule the slate cannot satisfy already switched off."""

    LABELS = {"min_stack": "Min stack", "max_teams": "Max Teams Used", "min_player_projection": "Min Player Proj in a Lineup",
              "max_under_14_proj": "Max players projected under 14", "min_lineup_projection": "Min Lineup Proj Score",
              "lineup_own_cap": "Max Lineup Own", "min_lineup_ownership": "Min Lineup Own",
              "gap_band": "Gap Band below the Best Possible Lineup"}

    def __init__(self, players, settings, R=None, rules_mod=None):
        self.ns = len(settings.slots())
        g = (lambda k, d=0: (R.get(k, d) if R is not None else getattr(settings, k, d)))
        self.proj = np.array([float(p.projection) for p in players], float)
        self.own = np.array([float(getattr(p, "ownership", 0.0) or 0.0) for p in players], float)
        self.sal = np.array([float(p.salary) for p in players], float)
        self.team = np.array([p.team for p in players])
        self.min_stack = int(getattr(settings, "min_stack", 0) or 0)
        self.max_teams = int(g("max_teams", 0) or 0)
        self.min_pp = float(g("min_player_projection", 0.0) or 0.0)
        u14 = getattr(settings, "max_under_14_proj", 99)
        self.max_u14 = 99 if u14 is None else int(u14)
        self.min_proj = float(getattr(settings, "min_lineup_projection", 0.0) or 0.0)
        self.own_cap = float(settings.max_lineup_ownership) if getattr(settings, "use_lineup_own_cap", False) else None
        mo = float(getattr(settings, "min_lineup_ownership", 0.0) or 0.0)
        self.own_min = mo if mo > 0 else None
        star = float(g("star_salary", 9000) or 9000)
        chalk_own = float(g("chalk_own", 0.30) or 0.30)
        split = float(g("chalk_split", 8000) or 8000)
        own_split = float(g("own_split", 7000) or 7000)
        names = getattr(rules_mod, "_LINEUP_RULE_NAMES", {}) if rules_mod is not None else {}
        self.ind = []                                    # (key, label, 0/1 per player, minimum count)

        def add(k, mask):
            need = int(g(k, 0) or 0)
            if need > 0:
                self.ind.append((k, names.get(k, k), np.asarray(mask, float), need))
        add("min_stars", self.sal >= star)
        add("min_chalk_high", (self.sal >= split) & (self.own >= chalk_own))
        add("min_chalk_low", (self.sal < split) & (self.own >= chalk_own))
        for k, thr, side in (getattr(rules_mod, "_OWN_RULES", ()) if rules_mod is not None else ()):
            m = self.own >= thr - 1e-9
            m = m & ((self.sal < own_split) if side == "low" else (self.sal >= own_split))
            add(k, m)
        add("min_mid_players", (self.sal > 6000.0) & (self.sal < 8000.0))   # nov 28: same $6K-8K as avg_targets
        if int(g("min_topvalue_players", 0) or 0) > 0:                       # nov 29: slate's top-10 projected values
            tvn = (R.get("topvalue_names") if R is not None else None)
            if tvn is None and rules_mod is not None and hasattr(rules_mod, "_topvalue_names"):
                tvn = rules_mod._topvalue_names(players)
            add("min_topvalue_players", np.array([p.name in (tvn or ()) for p in players], bool))
        if int(g("min_popgame_players", 0) or 0) > 0:                        # nov 29: slate's most popular game (projected own)
            pgn = (R.get("popgame_names") if R is not None else None)
            if pgn is None and rules_mod is not None and hasattr(rules_mod, "_popgame_names"):
                pgn = rules_mod._popgame_names(players)
            add("min_popgame_players", np.array([p.name in (pgn or ()) for p in players], bool))
        if int(g("min_popteam_players", 0) or 0) > 0:                        # dec 3: slate's most popular team (projected own; PT2)
            ptn = (R.get("popteam_names") if R is not None else None)
            if ptn is None and rules_mod is not None and hasattr(rules_mod, "_popteam_names"):
                ptn = rules_mod._popteam_names(players)
            add("min_popteam_players", np.array([p.name in (ptn or ()) for p in players], bool))
        if int(g("min_blowout_players", 0) or 0) > 0:                        # nov 29 leads
            bln = (R.get("blowout_names") if R is not None else None)
            if bln is None and rules_mod is not None and hasattr(rules_mod, "_blowout_names"):
                bln = rules_mod._blowout_names(players)
            add("min_blowout_players", np.array([p.name in (bln or ()) for p in players], bool))
        add("min_own30_players", self.own >= 0.30 - 1e-9)
        self.caps = []                                   # (key, label, 0/1 per player, maximum count)  nov 28
        ml = g("max_lowown_players", 9)
        ml = 9 if ml is None else int(ml)
        if 0 <= ml < self.ns:
            self.caps.append(("max_lowown_players", names.get("max_lowown_players", "max_lowown_players"),
                              (self.own < 0.05).astype(float), ml))
        mpu = g("max_punt_players", 9)                                     # dec 1: punt cap (0 = no punts)
        mpu = 9 if mpu is None else int(mpu)
        if 0 <= mpu < self.ns:
            self.caps.append(("max_punt_players", names.get("max_punt_players", "max_punt_players"),
                              np.array([float(p.salary) <= 4500.0 for p in players], float), mpu))
        mh = g("max_highimp_players", 9)
        mh = 9 if mh is None else int(mh)
        if 0 <= mh < self.ns:                                                 # nov 29 lead
            hin = (R.get("highimp_names") if R is not None else None)
            if hin is None and rules_mod is not None and hasattr(rules_mod, "_highimp_names"):
                hin = rules_mod._highimp_names(players)
            if hin:
                self.caps.append(("max_highimp_players", names.get("max_highimp_players", "max_highimp_players"),
                                  np.array([p.name in hin for p in players], float), mh))
        self.pair_ok = (self.proj >= self.min_pp - 1e-9) if self.min_pp > 0 else np.ones(len(players), bool)
        self.band = None                                 # dec 5 (GB24): (lo, hi, best) lineup projection range
        if R is not None and float(R.get("gap_below_best_max", 0) or 0) > 0 and R.get("best_lineup_proj") is not None:
            b = float(R["best_lineup_proj"])
            self.band = (b - float(R["gap_below_best_max"]), b - float(R.get("gap_below_best_min", 0) or 0), b)

    def active(self):
        return bool(self.min_stack or self.max_teams or self.min_pp > 0 or self.max_u14 < self.ns or self.min_proj > 0
                    or self.own_cap is not None or self.own_min or self.ind or self.caps or self.band is not None)

    def describe(self):
        out = [(k, l, f"at least {need}") for k, l, _m, need in self.ind]
        out += [(k, l, f"at most {mx}") for k, l, _m, mx in self.caps]
        if self.min_stack: out.append(("min_stack", self.LABELS["min_stack"], f"{self.min_stack}+ from one team"))
        if self.max_teams: out.append(("max_teams", self.LABELS["max_teams"], f"at most {self.max_teams}"))
        if self.min_pp > 0: out.append(("min_player_projection", self.LABELS["min_player_projection"], f"{self.min_pp:.1f}"))
        if self.max_u14 < self.ns: out.append(("max_under_14_proj", self.LABELS["max_under_14_proj"], f"at most {self.max_u14}"))
        if self.min_proj > 0: out.append(("min_lineup_projection", self.LABELS["min_lineup_projection"], f"{self.min_proj:.1f}"))
        if self.own_cap is not None: out.append(("lineup_own_cap", self.LABELS["lineup_own_cap"], f"{100 * self.own_cap:.0f}%"))
        if self.own_min: out.append(("min_lineup_ownership", self.LABELS["min_lineup_ownership"], f"{100 * self.own_min:.0f}%"))
        if self.band is not None:
            out.append(("gap_band", self.LABELS["gap_band"], f"{self.band[0]:.1f}-{self.band[1]:.1f} projected (best lineup {self.band[2]:.1f})"))
        return out

    def label(self, key):
        for k, l, _ in self.describe():
            if k == key:
                return l
        return key

    def extra_for(self, fixed_idx, band=True, widen=0.0):
        """Constraint data for _solve_completions, net of the locked players already in the entry.
        dec 5: band=False leaves the gap band out; widen loosens it by that many points each way (fallback passes)."""
        fi = np.asarray(list(fixed_idx), dtype=int)

        def cnt(w):
            return float(w[fi].sum()) if fi.size else 0.0
        lin = [(m, need - cnt(m), np.inf) for _k, _l, m, need in self.ind]
        lin += [(m, -np.inf, max(0.0, mx - cnt(m))) for _k, _l, m, mx in self.caps]   # locked over the cap: add no more
        if self.max_u14 < self.ns:
            m = (self.proj < 14.0).astype(float)
            if m.any():
                lin.append((m, -np.inf, self.max_u14 - cnt(m)))
        if self.min_proj > 0:
            lin.append((self.proj, self.min_proj - cnt(self.proj), np.inf))
        if self.own_cap is not None:
            lin.append((self.own, -np.inf, self.own_cap - cnt(self.own)))
        if self.own_min:
            lin.append((self.own, self.own_min - cnt(self.own), np.inf))
        if band and self.band is not None:
            lin.append((self.proj, self.band[0] - widen - cnt(self.proj), self.band[1] + widen - cnt(self.proj)))
        return dict(lin=lin, min_stack=self.min_stack, max_teams=self.max_teams)

    def violations(self, idxs):
        """Set of rule keys this full lineup (pool indices) breaks."""
        v = set()
        ix = np.asarray(list(idxs), dtype=int)
        if ix.size == 0:
            return v
        tc = Counter(self.team[ix].tolist())
        if self.min_stack and max(tc.values()) < self.min_stack: v.add("min_stack")
        if self.max_teams and len(tc) > self.max_teams: v.add("max_teams")
        if self.min_pp > 0 and (self.proj[ix] < self.min_pp - 1e-9).any(): v.add("min_player_projection")
        for k, _l, m, need in self.ind:
            if m[ix].sum() < need - 1e-9: v.add(k)
        for k, _l, m, mx in self.caps:
            if m[ix].sum() > mx + 1e-9: v.add(k)
        if self.max_u14 < self.ns and (self.proj[ix] < 14.0).sum() > self.max_u14: v.add("max_under_14_proj")
        tp = float(self.proj[ix].sum())
        if self.min_proj > 0 and tp < self.min_proj - 1e-9: v.add("min_lineup_projection")
        to = float(self.own[ix].sum())
        if self.own_cap is not None and to > self.own_cap + 1e-9: v.add("lineup_own_cap")
        if self.own_min and to < self.own_min - 1e-9: v.add("min_lineup_ownership")
        if self.band is not None and (tp < self.band[0] - 1e-6 or tp > self.band[1] + 1e-6): v.add("gap_band")
        return v


def _max_shared(sets_by_row, groups, rows=None):
    """Largest number of shared players between two entries of the same contest, and how many pairs share more than lim."""
    best, pairs = 0, []
    for rs in groups.values():
        rs = [r for r in rs if sets_by_row[r]]
        for a in range(len(rs)):
            sa = sets_by_row[rs[a]]
            for b in range(a + 1, len(rs)):
                pairs.append(len(sa & sets_by_row[rs[b]]))
    return (max(pairs) if pairs else 0), np.asarray(pairs, int)


def build_rules_report(players, pool, settings, rules, before, after, groups_before, groups_after, groups, pcap, cap_cnt,
                       max_ov, plan, n_entries, mode, risk_prob, rule_notes):
    """Plain-text 'Swap rule check', laid out like the Simulation Report: your build rules, before vs after the swaps."""
    L = []
    nl = max(1, len(after))
    changed = sum(1 for p in plan if p["changes"])
    relaxed = Counter()
    for p in plan:
        st = str(p["status"])
        if "(" in st and st.startswith("swapped"):
            relaxed[st[st.index("(") + 1:-1]] += 1
    L.append("SWAP RULE CHECK - your build rules, before vs after the swaps")
    L.append(f"  mode '{mode}' (OUT below {100 * risk_prob:.0f}% to play); {changed} entries changed of {n_entries}; "
             f"{len(after)} full lineups checked")
    if relaxed:
        L.append("  relaxed to find a replacement: " + "; ".join(f"{n} entries - {k}" for k, n in relaxed.most_common()))
    else:
        L.append("  every swap kept all of your rules and limits")
    for n in rule_notes:
        L.append("  note: " + str(n))
    L.append("")
    L.append("Lineup rules (lineups breaking each rule, of the full lineups checked)")
    desc = rules.describe() if rules is not None else []
    vb = Counter(); va = Counter()
    if rules is not None:
        for l in before: vb.update(rules.violations(l))
        for l in after: va.update(rules.violations(l))
    L.append(f"  {'Max per team':<34}{int(getattr(settings, 'max_per_team', 0)):>14}   "
             f"before {sum(1 for l in before if max(Counter(rules.team[l].tolist()).values()) > settings.max_per_team) if rules else 0:>3} -> after "
             f"{sum(1 for l in after if max(Counter(rules.team[l].tolist()).values()) > settings.max_per_team) if rules else 0:>3}")
    if not desc:
        L.append("  no other lineup rules are switched on")
    for k, lab, lim in desc:
        L.append(f"  {lab:<34}{lim:>14}   before {vb[k]:>3} -> after {va[k]:>3}")
    L.append("")
    L.append("Exposure (share of lineups holding the player)")
    cb, ca = Counter(), Counter()
    for l in before: cb.update(set(l))
    for l in after: ca.update(set(l))
    glob = f"{100 * getattr(settings, 'max_exposure', 1.0):.0f}%"
    L.append(f"  global max exposure {glob}")
    shown = set()

    def _flag(i):                                         # over its cap now; "went over" when the swaps pushed it there
        c = pcap.get(players[i].player_id, cap_cnt)
        if ca[i] <= c:
            return ""
        return "   OVER (swaps raised it)" if ca[i] > cb[i] else "   over its cap (locked players, unchanged)"
    lims = getattr(settings, "player_limits", {}) or {}
    name_idx = {p.name: i for i, p in enumerate(players)}
    for nm, lim in lims.items():
        mn = float(lim[0] or 0) if lim else 0.0
        if nm in name_idx and lim and (lim[1] is not None or mn > 0):
            i = name_idx[nm]; shown.add(i)
            lim_txt = (f"   min {100 * mn:.0f}%" if mn > 0 else "") + (f"   limit {100 * float(lim[1]):.0f}%" if lim[1] is not None else "")
            under = "   UNDER MIN" if mn > 0 and ca[i] / nl + 1e-9 < mn else ""
            L.append(f"  {nm[:22]:<24} before {100 * cb[i] / nl:4.0f}% -> after {100 * ca[i] / nl:4.0f}%{lim_txt}" + _flag(i) + under)
    top = [i for i, _ in ca.most_common(8) if i not in shown][:6]
    for i in top:
        L.append(f"  {players[i].name[:22]:<24} before {100 * cb[i] / nl:4.0f}% -> after {100 * ca[i] / nl:4.0f}%"
                 + _flag(i))
    L.append("")
    if max_ov:
        mb, pb = _max_shared(groups_before, groups)
        ma, pa = _max_shared(groups_after, groups)
        L.append("Overlap (players shared between two lineups of the same contest)")
        L.append(f"  Max Overlap {max_ov}: most shared before {mb} -> after {ma}; "
                 f"pairs over the limit before {int((pb > max_ov).sum())} -> after {int((pa > max_ov).sum())}")
        L.append("")
    if before and after:
        pj_b = float(np.mean([rules.proj[l].sum() for l in before])) if rules else 0.0
        pj_a = float(np.mean([rules.proj[l].sum() for l in after])) if rules else 0.0
        ow_b = float(np.mean([rules.own[l].sum() for l in before])) if rules else 0.0
        ow_a = float(np.mean([rules.own[l].sum() for l in after])) if rules else 0.0
        L.append("Portfolio averages")
        L.append(f"  average lineup projection   before {pj_b:6.1f} -> after {pj_a:6.1f}")
        L.append(f"  average lineup ownership    before {100 * ow_b:5.0f}% -> after {100 * ow_a:5.0f}%")
        try:
            import avg_targets
            tb = avg_targets.summary_text(settings, pool, before)
            ta = avg_targets.summary_text(settings, pool, after)
            if ta:
                L.append("")
                L.append("BEFORE SWAPS")
                L.append(tb)
                L.append("")
                L.append("AFTER SWAPS")
                L.append(ta)
        except Exception as e:
            L.append(f"  (average targets unavailable: {type(e).__name__}: {e})")
    return "\n".join(L)


class _AvgTargets:
    """Your typed average targets (5 most-owned, $9K+, $6K-8K, the ownership brackets ...) kept in force while swapping.
    The build tilts the whole portfolio toward them; a swap works one entry at a time, so here every entry's candidates are (a) generated
    with extra objectives that favour players in buckets that are short and avoid players in buckets that are over, and (b) re-ranked:
    among the candidates whose ROI is within SWAP_ROI_GIVE of the best, the one that leaves the portfolio's averages closest to your
    targets wins.  The portfolio counted is every entry in the file (locked players included).  Nothing is ever rejected for missing a
    target - it only changes which acceptable candidate is picked.  The mirror-winners mode is not applied here, only typed averages."""
    SWAP_ROI_GIVE = 0.10
    KAPPAS = (2.0, 6.0)                 # strength of the two extra steering objectives, in projection points per unit of pull

    def __init__(self, players, settings, n_entries, log=print):
        import avg_targets as at
        self.at = at
        self.on = False
        self.give = float(getattr(settings, "swap_target_roi_give", self.SWAP_ROI_GIVE) or self.SWAP_ROI_GIVE)
        if str(getattr(settings, "avg_target_mode", "off") or "off").strip().lower() != "off":
            log("Average targets: the mirror-winners mode is not applied to swaps; only your own typed averages are.")
        mine = {c: v for c, v in at.custom_targets(settings).items() if c != at.CHEAP}
        if not mine:
            return
        own = np.array([float(getattr(p, "ownership", 0.0) or 0.0) for p in players], float)
        sal = np.array([float(p.salary) for p in players], float)
        split = float(getattr(settings, "own_split", 7000) or 7000)
        star = float(getattr(settings, "star_salary", 9000) or 9000)
        F = np.column_stack([at.bucket_flags(sal, own, split, star), at.extra_flags(sal, own)]).astype(float)
        side = str(getattr(settings, "avg_target_side", "both") or "both").strip().lower()
        tol = max(0.0, float(getattr(settings, "avg_target_tol", 0.25)))
        max_cnt = np.array([int(np.floor((p.max_exposure if getattr(p, "max_exposure", None) is not None
                                          else (getattr(settings, "max_exposure", 1.0) or 1.0)) * n_entries + 1e-9)) for p in players], float)
        capf = at.CAP_FRAC * (F * max_cnt[:, None]).sum(0) / max(n_entries, 1)
        T = np.full(F.shape[1], np.nan)
        for col, v in sorted(mine.items()):
            if col < F.shape[1] and F[:, col].any():
                T[col] = min(float(v), float(capf[col]))
        self.act = np.flatnonzero(np.isfinite(T))
        if self.act.size == 0:
            return
        self.F, self.T, self.tol = F, T, tol
        self.up_ok, self.dn_ok = side in ("both", "min"), side in ("both", "max")
        self.eps = getattr(at, "CENTER_EPS", 0.02)
        self.lo = np.where(np.isfinite(T), T - tol, -np.inf) if side in ("both", "min") else np.full(len(T), -np.inf)
        self.hi = np.where(np.isfinite(T), T + tol, np.inf) if side in ("both", "max") else np.full(len(T), np.inf)
        self.S = np.zeros(F.shape[1])
        self.n = 0
        self.on = True

    def vec(self, idxs):
        return self.F[list(idxs)].sum(0)

    def add(self, idxs):
        self.S += self.vec(idxs)
        self.n += 1

    def avg(self):
        return self.S / max(self.n, 1)

    def dev(self, a):
        d = np.maximum(self.lo - a, 0.0) + np.maximum(a - self.hi, 0.0)
        return float(d[self.act].sum())

    def gap(self, a):
        """How far the averages sit from the typed numbers themselves, so swaps aim at the number, not the band edge."""
        g = (np.maximum(self.T - a - self.eps, 0.0) if self.up_ok else 0.0) + \
            (np.maximum(a - self.T - self.eps, 0.0) if self.dn_ok else 0.0)
        return float(np.asarray(g)[self.act].sum())

    def steer(self):
        """Per-player pull from where the portfolio stands now: + for players in buckets that are short, - for buckets that are over."""
        a = self.avg()
        coef = np.zeros(len(a))
        for j in self.act:
            if self.up_ok and a[j] < self.T[j] - self.eps:
                coef[j] = min(1.0, (self.T[j] - a[j]) / max(self.tol, 0.25))
            elif self.dn_ok and a[j] > self.T[j] + self.eps:
                coef[j] = -min(1.0, (a[j] - self.T[j]) / max(self.tol, 0.25))
        w = self.F @ coef
        return w if np.any(w) else None

    def reorder(self, order, rois, cands, old_vec, n_slots):
        """-> (new order, steered?).  Candidates within `give` of the best ROI come first, closest-to-target first."""
        if old_vec is None or not order:
            return order, False
        best = float(rois[order[0]])
        floor = best * (1.0 - self.give)
        ok = [c for c in order if float(rois[c]) >= floor - 1e-12]
        dev, gp = {}, {}
        for c in ok:
            idxs = cands[c][1]
            if len(idxs) == n_slots:
                a_new = (self.S - old_vec + self.vec(idxs)) / max(self.n, 1)
                dev[c], gp[c] = self.dev(a_new), self.gap(a_new)
            else:
                dev[c], gp[c] = 1e9, 1e9
        ok_sorted = sorted(ok, key=lambda c: (round(dev[c], 6), round(gp[c], 6), -float(rois[c])))
        rest = [c for c in order if c not in set(ok)]
        new = ok_sorted + rest
        return new, bool(new and new[0] != order[0])

    def line(self, a):
        return ", ".join(f"{self.at.NAMES[j]} {a[j]:.2f} (target {self.T[j]:.2f})" for j in self.act)


def plan_swaps(ctx, settings, entries, games=None, now=None, manual_locks=(), mode="fix",
               risk_prob=0.6, n_cand=10, log=print, canon=lambda t: str(t).upper(), stop=None, actual_own=None,
               rules_mod=None):
    from nba_news import fetch_live_scores, name_key

    pool, sim, psim = ctx["pool"], ctx["sim"], ctx["psim"]
    roi_of = make_roi_fn(ctx)
    rng = ctx.get("rng") or np.random.default_rng(0)
    players = pool.all_players()
    N = len(players)
    slots = settings.slots()
    labels = [n for n, _ in slots]
    allowed = [a for _, a in slots]
    sal = pool.array("salary")
    team = np.array([p.team for p in players])
    mu = sim.sims.mean(axis=0).astype(float)
    ceil = np.array([p.ceiling if getattr(p, "ceiling", 0) else mu[i] for i, p in enumerate(players)], float)
    own = np.array([float(getattr(p, "ownership", 0.0) or 0.0) for p in players], float)
    if actual_own:                                   # real ownership from a live contest file, where given
        n_hit = 0
        for i, p in enumerate(players):
            k = name_key(p.name)
            if k in actual_own:
                own[i] = actual_own[k]; n_hit += 1
        log(f"Actual ownership applied to {n_hit} players (the simulated field still uses projected ownership).")
    play = np.array([getattr(p, "play_prob", 1.0) for p in players])
    id_to_idx = {p.player_id: i for i, p in enumerate(players) if getattr(p, "player_id", None)}
    names_by_id = {pid: players[i].name for pid, i in id_to_idx.items()}

    games = schedule_games(games, log=log, canon=canon)
    locked_t = locked_teams(games, now, manual_locks, canon)
    team_locked = np.array([canon(t) in locked_t for t in team])
    elig = [np.array([bool(p.position_set & a) for p in players]) for a in allowed]

    # LIVE SCORES (ESPN box scores).  A finished game is fixed at its final score; a game in progress keeps the part of the
    # simulation that is still to be played: live points + (1 - share of the game played) x the simulated score.
    log("Fetching live ESPN box scores...")
    progress = {}
    try:
        live_scores = fetch_live_scores(games, log=log, progress=progress)
    except TypeError:                                # an older / replaced fetcher without the progress option
        live_scores = fetch_live_scores(games, log=log)
    live_idx_scores = {}
    for i, p in enumerate(players):
        k = name_key(p.name)
        if k in live_scores:
            live_idx_scores[i] = live_scores[k]
            frac = float(progress.get(k, 1.0))
            frac = min(max(frac, 0.0), 1.0)
            sim.sims[:, i] = live_scores[k] + (1.0 - frac) * sim.sims[:, i]

    extra_locked = {canon(team[i]) for i in live_idx_scores}
    if extra_locked - locked_t:                       # a team with a live box score has tipped, whatever the schedule said
        locked_t = set(locked_t) | extra_locked
        team_locked = np.array([canon(t) in locked_t for t in team])
    log(f"Locked teams: {', '.join(sorted(locked_t)) or 'none'}; {len(live_idx_scores)} players have live scores.")

    n_entries = entry_count(entries)
    all_ids = [[cell_id(row[c]) if len(row) > c else None for c in entries["slot_cols"]] for row in entries["rows"][1:]]
    max_exp = float(getattr(settings, "max_exposure", 1.0) or 1.0)
    cap_cnt = max(1, int(np.floor(max_exp * n_entries + 1e-9)))
    use, keys_used = Counter(), Counter()
    for ids in all_ids:
        for pid in set(x for x in ids if x):
            use[pid] += 1
        keys_used[frozenset(x for x in ids if x)] += 1

    # ---- your build rules, applied to the replacements ---------------------------------------------------------------
    R, rule_notes, rules = None, [], None
    try:
        _m = rules_mod
        if _m is None:
            import new_1 as _m
        try:
            R = _m._active_rules(pool, settings)
            rule_notes = list(R.get("notes", []))
        except Exception as e:
            log(f"Lineup rules: could not check them against this slate ({type(e).__name__}: {e}); using them as typed.")
        rules = LineupRules(players, settings, R, _m)
    except Exception as e:
        log(f"Lineup rules unavailable ({type(e).__name__}: {e}); swaps use salary, team and exposure limits only.")
    rules_on = rules is not None and rules.active()
    # per-player exposure limits (the build's Player Limits), counted against all entries in the file
    pcap = {}
    for nm, lim in (getattr(settings, "player_limits", {}) or {}).items():
        if lim and len(lim) > 1 and lim[1] is not None:
            for p in players:
                if p.name == nm and getattr(p, "player_id", None):
                    pcap[p.player_id] = max(0, int(np.floor(float(lim[1]) * n_entries + 1e-9)))
    # 11/30: per-player MINIMUMS (Player Limits min, e.g. Top Lineups L25 + S35): a swap may not take a player out of an
    # entry if that drops him below his minimum - unless he is the one being replaced for injury risk (below risk %).
    pmin = {}
    for nm, lim in (getattr(settings, "player_limits", {}) or {}).items():
        if lim and float(lim[0] or 0) > 0:
            for p in players:
                if p.name == nm and getattr(p, "player_id", None):
                    pmin[p.player_id] = int(np.ceil(float(lim[0]) * n_entries - 1e-9))
    min_exempt = {p.player_id for p in players if getattr(p, "player_id", None) in pmin
                  and float(getattr(p, "play_prob", 1.0) if getattr(p, "play_prob", None) is not None else 1.0) < risk_prob}
    # max overlap between two entries of the same contest
    ns_all = len(labels)
    max_ov = int(getattr(settings, "max_overlap", 0) or 0)
    if max_ov >= ns_all:
        max_ov = 0
    hdr = [str(h).strip().lower() for h in entries["header"]]
    ci = hdr.index("contest_id") if "contest_id" in hdr else None
    contest_of = [((row[ci].strip() if ci is not None and len(row) > ci else "")) for row in entries["rows"][1:]]
    cur_sets = [frozenset(x for x in ids if x) for ids in all_ids]
    groups = {}
    for r_, cs_ in enumerate(cur_sets):
        if cs_:
            groups.setdefault(contest_of[r_], []).append(r_)
    log("Rules applied to swaps: salary cap/floor, max per team, exposure"
        + (f", {len(pcap)} player limit(s)" if pcap else "")
        + (f", {len(pmin)} player minimum(s) protected" if pmin else "")
        + (f", max overlap {max_ov}" if max_ov else "")
        + (", " + ", ".join(l for _k, l, _t in rules.describe()) if rules_on else "") + ".")
    # 12/6: Core players (settings core_players / core_rest_exposure, same as the build): the N players in the most entries of this
    # file (before any swap; ties: higher projection; a player ruled OUT or not in the pool cannot be core) keep Max Exposure;
    # every other player without his own Player Limit may be added only up to core_rest_exposure of the entries. Players already
    # above it are never forced out. Like every exposure cap here, it is relaxed only when no candidate fits (see choose_candidate).
    _core_n = int(getattr(settings, "core_players", 0) or 0)
    _core_rest = float(getattr(settings, "core_rest_exposure", 0.0) or 0.0)
    if _core_n > 0 and 0.0 < _core_rest < max_exp:
        _pj = {getattr(p, "player_id", None): float(getattr(p, "projection", 0.0) or 0.0) for p in players}
        _alive = [pid for pid in use if pid in id_to_idx and play[id_to_idx[pid]] > 0.0]
        _core = sorted(_alive, key=lambda pid: (-use[pid], -_pj.get(pid, 0.0)))[:_core_n]
        _rest_cnt = max(0, int(np.floor(_core_rest * n_entries + 1e-9)))
        for p in players:
            pid = getattr(p, "player_id", None)
            if pid and pid not in _core and pid not in pcap:
                pcap[pid] = _rest_cnt
        _nm = {getattr(p, "player_id", None): p.name for p in players}
        log(f"Core players: {', '.join(f'{_nm.get(pid, pid)} ({use[pid]})' for pid in _core)} keep Max Exposure "
            f"{100 * max_exp:.0f}%; everyone else may be added up to {100 * _core_rest:.0f}% ({_rest_cnt} of {n_entries} entries).")
    sets_before = list(cur_sets)

    # ---- your average targets, kept in force across the whole file ------------------------------------------------------
    tgt, tgt_before, n_steered = None, None, 0
    try:
        tgt = _AvgTargets(players, settings, n_entries, log)
        if tgt.on:
            for ids in all_ids:
                if len(ids) == len(labels) and all(x in id_to_idx for x in ids):
                    tgt.add([id_to_idx[x] for x in ids])
            tgt_before = tgt.avg().copy()
            log(f"Average targets kept in force while swapping (within {tgt.give:.0%} of the best ROI): " + tgt.line(tgt_before).replace("target", "goal"))
        else:
            tgt = None
    except Exception as e:
        log(f"Average targets unavailable for swaps ({type(e).__name__}: {e}); swaps ignore them.")
        tgt = None

    # 12/4 fix: a player the news step ruled OUT is no longer in the pool. Before, his slot was kept and (optimize mode)
    # the other slots were re-solved without his salary -> over-cap lineups FanDuel refuses (Jaquez, 11/30 entry 25).
    # Now: OUT + game not started -> his slot is swapped; OUT + game started -> kept, his salary/team still counted;
    # any other id missing from the pool -> the entry is left as it is and reported.
    gone = {p.player_id: p for p in (getattr(pool, "news_removed", None) or {}).values() if getattr(p, "player_id", None)}
    for _pid, _p in gone.items():
        names_by_id.setdefault(_pid, _p.name)
    held_gone, unknown_kept = {}, []
    plan, new_ids = [], {}
    work = []
    for r, ids in enumerate(all_ids):
        free, fixed, why = [], {}, {}
        current_lineup_score = 0.0
        unknown = []
        for s, pid in enumerate(ids):
            if pid not in id_to_idx and pid in gone:
                g = gone[pid]
                if canon(g.team) not in locked_t:
                    free.append(s); why[s] = "OUT (news)"
                else:
                    fixed[s] = None
                    hs, ht = held_gone.get(r, (0.0, []))
                    held_gone[r] = (hs + float(g.salary or 0), ht + [g.team])
                continue
            if pid not in id_to_idx and pid:
                unknown.append(pid)
            if pid in id_to_idx:
                i = id_to_idx[pid]
                if i in live_idx_scores:
                    current_lineup_score += live_idx_scores[i]
                    fixed[s] = i
                elif team_locked[i]:
                    fixed[s] = i
                elif mode == "optimize":
                    free.append(s)
                elif play[i] < risk_prob:
                    free.append(s); why[s] = f"{play[i]:.0%} to play"
                else:
                    fixed[s] = i
            else:
                fixed[s] = None
        if free and unknown:
            unknown_kept.append(r + 1)
            plan.append(dict(entry=r + 1, current_score=current_lineup_score,
                             status="kept as is: holds a player not in today's pool (" + ", ".join(str(u) for u in unknown)
                             + ") - check this entry by hand", changes=[]))
            continue
        if free:
            work.append((r, current_lineup_score, free, fixed, why, ids))
    if unknown_kept:
        log(f"{len(unknown_kept)} entr{'y' if len(unknown_kept) == 1 else 'ies'} left as is: a player in them is not in "
            f"today's pool (not a news OUT either), so a swap could break the cap. Entries: "
            + ", ".join(map(str, unknown_kept[:20])) + (" ..." if len(unknown_kept) > 20 else ""))
    _n_out = sum(1 for _r, _c, _f, _fx, _w, _ids in work if any(v == "OUT (news)" for v in _w.values()))
    if gone:
        log(f"News OUT, not in the pool: {', '.join(sorted(p.name for p in gone.values()))}; "
            f"{_n_out} entr{'y' if _n_out == 1 else 'ies'} hold one whose game has not started (those slots are swapped).")

    _t_plan, _k_plan = time.time(), 0
    for r, current_score, free, fixed, why, old_ids in work:
        if stop and stop.is_set():
            raise RuntimeError("Swap stopped by user")
        _k_plan += 1
        if _k_plan == 1 or _k_plan % 10 == 0:            # progress line so a long plan does not look stuck
            log(f"  planning entry {_k_plan}/{len(work)} ({time.time() - _t_plan:.0f}s elapsed)")
        fixed_idx = [i for i in fixed.values() if i is not None]
        fixed_sal = float(sal[fixed_idx].sum()) if fixed_idx else 0.0
        fct = Counter(team[i] for i in fixed_idx)
        if r in held_gone:                               # an OUT player whose game started stays; count his salary/team
            fixed_sal += held_gone[r][0]
            fct.update(held_gone[r][1])
        used = set(fixed_idx)
        old_key = frozenset(x for x in old_ids if x)

        def _room(i):                                    # a player already at his cap cannot be added to another entry
            pid = players[i].player_id
            return pid in old_key or use.get(pid, 0) + 1 <= pcap.get(pid, cap_cnt)

        base_pairs = [(i, s) for s in free for i in range(N)
                      if elig[s][i] and not team_locked[i] and i not in used and play[i] >= 0.5]
        if not base_pairs:
            plan.append(dict(entry=r + 1, current_score=current_score, status="no legal replacement found", changes=[]))
            continue
        pairs = [(i, s) for (i, s) in base_pairs if _room(i)]
        entry_rules = rules_on and all(v is not None for v in fixed.values())

        objs = build_objectives(mu, ceil, own, n_cand, rng)
        if tgt is not None:
            _w = tgt.steer()
            if _w is not None:
                for _kap in tgt.KAPPAS:
                    objs.append(mu * (1 + 0.03 * rng.standard_normal(N)) + _kap * _w)

        def _solve(pr, ex):
            out = _solve_completions(objs, pr, free, sal, team, fixed_sal, fct, settings.salary_cap, settings.salary_floor,
                                     settings.max_per_team, N, ex)
            if not out:
                out = _solve_completions(objs, pr, free, sal, team, fixed_sal, fct, settings.salary_cap, 0.0,
                                         settings.max_per_team, N, ex)
            return out

        passes = []
        if entry_rules:
            rp = [(i, s) for (i, s) in pairs if rules.pair_ok[i]]
            if rp:
                passes.append((rp, rules.extra_for(fixed_idx)))
                if rules.band is not None:                   # dec 5 (GB24): closest legal swap when the range cannot be met
                    passes.append((rp, rules.extra_for(fixed_idx, widen=10.0)))
                    passes.append((rp, rules.extra_for(fixed_idx, band=False)))
        passes.append((pairs, None))
        passes.append((base_pairs, None))
        sols = []
        for pr, ex in passes:
            if not pr:
                continue
            try:
                sols = _solve(pr, ex)
            except Exception as e:
                if ex is not None:
                    log(f"  entry {r + 1}: rule-aware solve failed ({type(e).__name__}: {e}); trying without lineup rules")
                    continue
                raise
            if sols:
                break

        cands, seen = [], set()
        for sol in sols:
            full = dict(fixed); full.update(sol)
            lineup = [full[s] for s in range(len(labels))]
            idxs = [i for i in lineup if i is not None]
            kk = tuple(sorted(idxs))
            if kk in seen:
                continue
            seen.add(kk)
            cands.append((lineup, idxs))

        # the lineup as it stands competes too (optimize mode): a swap must beat doing nothing
        baseline_pos = None
        if mode == "optimize":
            cur = [id_to_idx.get(pid) for pid in old_ids]
            if all(i is not None for i in cur) and all(play[cur[s]] >= risk_prob for s in free):
                kk = tuple(sorted(cur))
                if kk in seen:
                    baseline_pos = [tuple(sorted(c[1])) for c in cands].index(kk)
                else:
                    cands.append((cur, list(cur))); baseline_pos = len(cands) - 1

        if not cands:
            plan.append(dict(entry=r + 1, current_score=current_score, status="no legal replacement found", changes=[]))
            continue

        rois = roi_of([c[1] for c in cands])
        order = list(np.argsort(-rois))
        keys_new = [frozenset(players[i].player_id for i in c[1]) for c in cands]
        adds_new = [[p for p in kn if p not in old_key] for kn in keys_new]

        ok = None
        if entry_rules:                                  # no rule broken that the entry was not already breaking
            old_idx = [id_to_idx[x] for x in old_ids if x in id_to_idx]
            old_viol = rules.violations(old_idx) if len(old_idx) == len(labels) else set()
            ok = [not (rules.violations(c[1]) - old_viol) if len(c[1]) == len(labels) else True for c in cands]
        overlap_ok = None
        if max_ov:
            others = [cur_sets[q] for q in groups.get(contest_of[r], []) if q != r]
            if others:
                def _ov(ks):
                    return max(len(ks & S) for S in others)
                allow = max(max_ov, _ov(old_key))        # never worse than the entry already was
                overlap_ok = [_ov(kn) <= allow for kn in keys_new]
        old_vec = None
        if tgt is not None:
            _oi = [id_to_idx[x] for x in old_ids if x in id_to_idx]
            old_vec = tgt.vec(_oi) if len(_oi) == len(labels) else None
            order, _st = tgt.reorder(order, rois, cands, old_vec, len(labels))
            n_steered += 1 if _st else 0
        pick, note = choose_candidate(order, keys_new, adds_new, old_key, keys_used, use, cap_cnt, baseline_pos,
                                      ok=ok, caps=pcap, overlap_ok=overlap_ok, mins=pmin, min_exempt=min_exempt)
        if baseline_pos is not None and pick == baseline_pos:
            plan.append(dict(entry=r + 1, current_score=current_score, status="kept: current lineup is already the best option", changes=[]))
            continue
        lineup, idxs = cands[pick]
        if tgt is not None and old_vec is not None and len(idxs) == len(labels):
            tgt.S += tgt.vec(idxs) - old_vec
        elif tgt is not None and old_vec is None and len(idxs) == len(labels):
            tgt.add(idxs)                                # 12/4: an entry that held an OUT player now counts toward the averages

        changes = []
        for s in free:
            old_pid = old_ids[s]
            new_i = lineup[s]
            if new_i is None:
                continue
            new_pid = players[new_i].player_id
            if new_pid != old_pid:
                changes.append((labels[s], names_by_id.get(old_pid, old_pid), players[new_i].name, why.get(s, "")))
        new_lineup_ids = [players[i].player_id if i is not None else old_ids[s] for s, i in enumerate(lineup)]
        for pid in set(x for x in old_ids if x):
            use[pid] -= 1
        keys_used[old_key] -= 1
        for pid in set(x for x in new_lineup_ids if x):
            use[pid] += 1
        keys_used[frozenset(x for x in new_lineup_ids if x)] += 1
        cur_sets[r] = frozenset(x for x in new_lineup_ids if x)
        new_ids[r] = new_lineup_ids
        plan.append(dict(entry=r + 1, current_score=current_score, status="swapped" + (f" ({note})" if note else ""), changes=changes))

    if tgt is not None:
        log(f"Average targets after swaps ({n_steered} of {len(work)} picks steered toward them): " + tgt.line(tgt.avg()).replace("target", "goal"))
    summary = f"{n_entries} entries | {len(work)} need a swap | locked teams: {', '.join(sorted(locked_t)) or 'none'}"
    res = dict(plan=plan, new_ids=new_ids, names_by_id=names_by_id, summary=summary, n_entries=n_entries, n_need=len(work),
               locked=sorted(locked_t), rules_report="")
    try:                                                  # the Swap tab's rule check (like the Lineups tab report)
        def _full(ids):
            return [id_to_idx[x] for x in ids] if len(ids) == len(labels) and all(x in id_to_idx for x in ids) else None
        before, after = [], []
        for r_, ids in enumerate(all_ids):
            b = _full(ids)
            if b is None:
                continue
            before.append(b)
            a = _full(new_ids[r_]) if r_ in new_ids else b
            after.append(a if a is not None else b)
        res["rules_report"] = build_rules_report(players, pool, settings, rules if rules is not None else _NoRules(players),
                                                 before, after, sets_before, cur_sets, groups, pcap, cap_cnt, max_ov, plan,
                                                 n_entries, mode, risk_prob, rule_notes)
    except Exception as e:
        res["rules_report"] = f"(swap rule check unavailable: {type(e).__name__}: {e})"
    return res


class _NoRules:
    """Stand-in when the build rules could not be loaded: only the team / projection / ownership columns the report needs."""
    def __init__(self, players):
        self.team = np.array([p.team for p in players])
        self.proj = np.array([float(p.projection) for p in players], float)
        self.own = np.array([float(getattr(p, "ownership", 0.0) or 0.0) for p in players], float)

    def describe(self): return []
    def violations(self, idxs): return set()


def report_text(res, limit=150):
    lines = [res["summary"], ""]
    for p in res["plan"][:limit]:
        if not p["changes"]:
            lines.append(f"Entry {p['entry']} (Live Score: {p['current_score']:.1f}): {p['status']}")
            continue
        ch = "; ".join(f"{slot}: {o} -> {n}" for slot, o, n, w in p["changes"])
        lines.append(f"Entry {p['entry']} (Live Score: {p['current_score']:.1f}): {ch}")
    return "\n".join(lines)
