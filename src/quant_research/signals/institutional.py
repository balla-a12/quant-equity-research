"""Institutional accumulation signal (SEC 13F position changes).

Hypothesis: when many institutions add to a name in the same quarter, and some open new
positions, that breadth of accumulation reflects research conviction and supports demand
for the stock. The evidence here is mixed and slow: 13F filings arrive about 45 days after
quarter end, so the information is stale by construction, and crowded positions can unwind
sharply. The signal measures breadth rather than size, because a single large fund
rebalancing tells far less than thirty funds leaning the same way.

Features (each normalized across the cross-section, then weighted):
  net_breadth   - funds adding minus funds cutting, the core breadth measure
  new_positions - funds opening a position for the first time
  net_shares    - net shares added across all funds, scaled by shares held (a % change)

Keyed on the filing date, the first day the quarter's holdings are public.
"""
from datetime import date
import pandas as pd

from .base import BaseSignal

DEFAULT_WEIGHTS = {"net_breadth": 0.45, "new_positions": 0.30, "net_shares": 0.25}


class InstitutionalSignal(BaseSignal):
    name = "inst_13f"
    description = "Breadth of institutional accumulation in the latest 13F filings."

    def __init__(self, client, lookback_days=120, weights=None):
        self.client = client
        self.lookback_days = lookback_days    # covers one filing season
        self.weights = weights or dict(DEFAULT_WEIGHTS)

    def compute(self, as_of=None, changes=None):
        as_of = pd.Timestamp(as_of or date.today())
        start = as_of - pd.Timedelta(days=self.lookback_days)
        df = self.client.inst_13f_changes() if changes is None else changes
        win = df[(df.file_date > start) & (df.file_date <= as_of)].copy()
        if win.empty:
            return pd.DataFrame(columns=["score"])

        win["adding"] = (win.change > 0).astype(int)
        win["cutting"] = (win.change < 0).astype(int)
        win["is_new"] = ((win.change > 0) & (win.shares <= win.change)).astype(int)
        g = win.groupby("ticker")
        held = g.shares.sum().where(g.shares.sum() > 0, 1.0)
        feat = pd.DataFrame({
            "n_funds": g.fund.nunique(),
            "net_breadth": g.adding.sum() - g.cutting.sum(),
            "new_positions": g.is_new.sum(),
            "net_shares": (g.change.sum() / held).clip(-1, 1),
        })
        return self._blend(feat)
