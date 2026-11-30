"""Innovation momentum signal (patent grants).

Hypothesis: firms whose patenting is accelerating are building intangible capital the
market prices slowly, consistent with evidence that innovative efficiency predicts returns
(Hirshleifer, Hsu and Li 2013). It moves on a scale of months, so it adds a long-horizon
axis to a composite otherwise driven by weeks-scale event signals.

Features:
  momentum_level  - the latest patent-momentum reading as of the date
  momentum_change - change in that reading over roughly the prior quarter
"""
from datetime import date
import pandas as pd

from .base import BaseSignal

DEFAULT_WEIGHTS = {"momentum_level": 0.7, "momentum_change": 0.3}


class PatentSignal(BaseSignal):
    name = "patents"
    description = "Level and recent change in patent momentum."

    def __init__(self, client, change_days=90, stale_days=120, weights=None):
        self.client = client
        self.change_days = change_days
        self.stale_days = stale_days          # ignore readings older than this
        self.weights = weights or dict(DEFAULT_WEIGHTS)

    def compute(self, as_of=None, momentum=None):
        as_of = pd.Timestamp(as_of or date.today())
        df = self.client.patent_momentum() if momentum is None else momentum
        hist = df[df.date <= as_of].sort_values("date")
        latest = hist.groupby("ticker").tail(1).set_index("ticker")
        latest = latest[latest.date > as_of - pd.Timedelta(days=self.stale_days)]
        if latest.empty:
            return pd.DataFrame(columns=["score"])
        cutoff = as_of - pd.Timedelta(days=self.change_days)
        prior = hist[hist.date <= cutoff].groupby("ticker").tail(1).set_index("ticker").momentum
        feat = pd.DataFrame({
            "momentum_level": latest.momentum,
            "momentum_change": latest.momentum - prior.reindex(latest.index).fillna(latest.momentum),
        })
        return self._blend(feat)
