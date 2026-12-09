"""
payouts.py - use the contest's REAL prize table instead of a made-up payout curve
=================================================================================

ROI estimates (and therefore which lineups the optimizer keeps) depend heavily on how
steep the top of the prize table is.  Give it the real table for the contest you play.

How to get it: on the FanDuel contest page open the "Prizes" / "Payouts" list and
copy it into a text file, or type a small CSV.  Any of these work:

    1st  $250,000            1,250,000
    2nd  $100,000     or     rank_from,rank_to,prize
    3rd  $50,000             1,1,250000
    4-5  $25,000             2,2,100000
    6 - 10: $10,000          ...
    11-20  $1,000

and plain "rank,prize" pairs.  You also need two numbers: the contest's total entries
and the entry fee.  Everything is expressed as a multiple of the entry fee, exactly as
the optimizer's built-in curve is.
"""

import csv
import io
import os
import re

import numpy as np

_RANGE = re.compile(
    r"(?P<a>\d[\d,]*)\s*(?:st|nd|rd|th)?\s*(?:[-\u2013\u2014]|to)\s*(?P<b>\d[\d,]*)\s*(?:st|nd|rd|th)?"
    r"[\s:|,=\-\u2013\u2014]*\$?\s*(?P<p>\d[\d,]*(?:\.\d+)?)")
_SINGLE = re.compile(
    r"^\s*(?P<a>\d[\d,]*)\s*(?:st|nd|rd|th)?[\s:|,=\-\u2013\u2014]*\$?\s*(?P<p>\d[\d,]*(?:\.\d+)?)\s*$")


def _num(x):
    return float(str(x).replace(",", "").replace("$", "").strip())


def parse_prize_text(text):
    """-> sorted list of (rank_from, rank_to, prize_dollars). Raises ValueError if nothing parses."""
    rows = []
    text = str(text or "")
    # CSV with a header like rank_from,rank_to,prize
    try:
        rd = list(csv.reader(io.StringIO(text)))
        if rd and any("prize" in c.lower() for c in rd[0]):
            h = [c.strip().lower() for c in rd[0]]
            ia = next((i for i, c in enumerate(h) if "from" in c or "start" in c or c in ("rank", "place")), 0)
            ib = next((i for i, c in enumerate(h) if "to" in c.split("_") or "end" in c), None)
            ip = next(i for i, c in enumerate(h) if "prize" in c)
            for r in rd[1:]:
                if len(r) <= ip or not r[ip].strip():
                    continue
                a = int(_num(r[ia]))
                b = int(_num(r[ib])) if ib is not None and len(r) > ib and r[ib].strip() else a
                rows.append((a, b, _num(r[ip])))
    except Exception:
        rows = []
    if not rows:
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            m = _RANGE.search(line)
            if m:
                rows.append((int(_num(m["a"])), int(_num(m["b"])), _num(m["p"])))
                continue
            m = _SINGLE.match(line)
            if m:
                a = int(_num(m["a"]))
                rows.append((a, a, _num(m["p"])))
    if not rows:
        raise ValueError("could not read any prize rows (expected lines like '1st $250,000' or '11-20 $1,000')")
    rows = sorted({(a, max(a, b), p) for a, b, p in rows})
    prev = 0
    for a, b, p in rows:
        if a <= prev:
            raise ValueError(f"prize ranges overlap or repeat near rank {a}")
        prev = b
    return rows


class PayoutTable:
    """Callable like PayoutCurve: finish percentile (0-1, smaller is better) -> multiple of entry fee."""

    def __init__(self, rows, entries, fee):
        if entries <= 0 or fee <= 0:
            raise ValueError("need the contest's total entries and the entry fee")
        self.entries = int(entries)
        self.fee = float(fee)
        self.rows = rows
        self.ends = np.array([b for _, b, _ in rows], dtype=float)
        self.starts = np.array([a for a, _, _ in rows], dtype=float)
        self.mult = np.array([p / fee for _, _, p in rows], dtype=np.float32)
        self.paid = int(self.ends[-1])
        self.cash_pct = self.paid / self.entries
        self.total_prizes = float(sum((b - a + 1) * p for a, b, p in rows))
        self.implied_rake = 1.0 - self.total_prizes / (self.entries * self.fee)
        self.min_cash = float(self.mult[-1])

    @classmethod
    def from_file(cls, path, entries, fee):
        with open(path, "r", encoding="utf-8-sig") as f:
            return cls(parse_prize_text(f.read()), entries, fee)

    def __call__(self, q):
        q = np.asarray(q, dtype=np.float64)
        rank = np.maximum(np.ceil(q * self.entries), 1.0)
        pos = np.searchsorted(self.ends, rank, side="left")
        out = np.zeros(q.shape, dtype=np.float32)
        ok = pos < len(self.ends)
        within = ok & (rank >= self.starts[np.minimum(pos, len(self.ends) - 1)])
        out[within] = self.mult[pos[within]]
        return out

    def summary(self):
        top = self.rows[0]
        return (f"Prize table: {len(self.rows)} bands, {self.paid:,} paid of {self.entries:,} entries "
                f"({self.cash_pct:.1%}), 1st = {top[2] / self.fee:,.0f}x fee, min cash {self.min_cash:.2f}x, "
                f"implied rake {self.implied_rake:.1%}")


def make_curve(settings, fallback, log=print):
    """Real prize table when configured, otherwise the built-in smooth curve."""
    path = getattr(settings, "payout_file", "") or ""
    if not path:
        return fallback()
    try:
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        t = PayoutTable.from_file(path, getattr(settings, "contest_entries", 0), getattr(settings, "entry_fee", 0.0))
        log(t.summary())
        if abs(t.implied_rake) > 0.35:
            log(f"warning: the table implies a {t.implied_rake:.0%} rake - check entries / entry fee / prize rows")
        return t
    except Exception as e:
        log(f"Prize table not used ({e}); using the built-in payout curve")
        return fallback()
