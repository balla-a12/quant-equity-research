"""Retail attention signal (WallStreetBets mentions).

Hypothesis, stated with its caveat: a surge in retail attention brings short-term buying
pressure. The literature is clear that attention-driven buying tends to *reverse* over
weeks (Barber and Odean 2008; Da, Engelberg and Gao 2011), so this score is best read as
a measure of crowding, and its sign in the composite is something the backtest has to
earn rather than assume. It carries a small default weight for that reason.

Features:
  attention_surge - log ratio of mentions in the last 7 days to the prior 30-day daily rate
  attention_level - log of recent mentions, so a surge from near-zero is not over-read

Daily counts are complete only after the day closes, so the window ends the day before
``as_of``.
"""
from datetime import date
import numpy as np
import pandas as pd

from .base import BaseSignal

DEFAULT_WEIGHTS = {"attention_surge": 0.6, "attention_level": 0.4}


class WSBAttentionSignal(BaseSignal):
    name = "wsb"
    description = "Surge in WallStreetBets mentions relative to each name's own baseline."

    def __init__(self, client, recent_days=7, base_days=30, min_mentions=5, weights=None):
        self.client = client
        self.recent_days = recent_days
        self.base_days = base_days
        self.min_mentions = min_mentions
        self.weights = weights or dict(DEFAULT_WEIGHTS)

    def compute(self, as_of=None, mentions=None):
        as_of = pd.Timestamp(as_of or date.today())
        end = as_of - pd.Timedelta(days=1)
        r0 = end - pd.Timedelta(days=self.recent_days)
        b0 = r0 - pd.Timedelta(days=self.base_days)
        df = self.client.wsb_mentions() if mentions is None else mentions
        recent = df[(df.date > r0) & (df.date <= end)].groupby("ticker").mentions.sum()
        base = df[(df.date > b0) & (df.date <= r0)].groupby("ticker").mentions.sum()
        recent = recent[recent >= self.min_mentions]
        if recent.empty:
            return pd.DataFrame(columns=["score"])
        base_rate = base.reindex(recent.index).fillna(0) / self.base_days
        recent_rate = recent / self.recent_days
        feat = pd.DataFrame({
            "recent_mentions": recent,
            "attention_surge": np.log((recent_rate + 1) / (base_rate + 1)),
            "attention_level": np.log1p(recent),
        })
        return self._blend(feat)
