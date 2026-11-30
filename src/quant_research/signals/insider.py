"""Corporate insider purchase signal (SEC Form 4).

Hypothesis: when the people running a company buy its stock in the open market, they are
signalling information or conviction the market has not fully priced. Sales are left out
on purpose, because insiders sell for many reasons unrelated to the outlook (taxes,
diversification, scheduled 10b5-1 plans, option exercises); purchases have essentially
one reason. That asymmetry is the best-documented finding in the insider-trading
literature (Seyhun 1986; Lakonishok and Lee 2001; Cohen, Malloy and Pomorski 2012).

Features (each normalized across the cross-section, then weighted):
  cluster      - distinct insiders buying the same name; several insiders buying together
                 is far stronger evidence than one
  officer_buys - purchases weighted by role: C-suite 1.0, other officers 0.7, directors
                 0.5, others 0.25; operating executives see the most information
  conviction   - shares bought as a fraction of the stake held afterwards, summed; a buy
                 that doubles an insider's position says more than a token top-up
  dollar_value - log of total purchase dollars, a size control

Insiders must file within two business days, against the 45 days Congress is allowed, so
the signal keys on the filing date and still sees the information while it is fresh.
"""
from datetime import date
import numpy as np
import pandas as pd

from .base import BaseSignal

DEFAULT_WEIGHTS = {"cluster": 0.35, "officer_buys": 0.25, "conviction": 0.25,
                   "dollar_value": 0.15}
_CSUITE = ("CEO", "CHIEF EXECUTIVE", "CFO", "CHIEF FINANCIAL", "PRESIDENT", "COO",
           "CHIEF OPERATING", "CHAIRMAN")


def role_weight(title, is_officer, is_director):
    t = str(title or "").upper()
    if any(k in t for k in _CSUITE):
        return 1.0
    if is_officer:
        return 0.7
    if is_director:
        return 0.5
    return 0.25


class InsiderSignal(BaseSignal):
    name = "insider"
    description = "Clustered open-market insider purchases, weighted by role and conviction."

    def __init__(self, client, lookback_days=60, weights=None, min_value=10_000):
        self.client = client
        self.lookback_days = lookback_days
        self.min_value = min_value            # ignore token purchases below this size
        self.weights = weights or dict(DEFAULT_WEIGHTS)

    def compute(self, as_of=None, insiders=None):
        as_of = pd.Timestamp(as_of or date.today())
        start = as_of - pd.Timedelta(days=self.lookback_days)
        df = self.client.insider_trades() if insiders is None else insiders
        buys = df[(df.code == "P") & (df.file_date > start) & (df.file_date <= as_of)
                  & (df.value >= self.min_value)].copy()
        if buys.empty:
            return pd.DataFrame(columns=["score"])

        buys["role_w"] = [role_weight(t, o, d) for t, o, d
                          in zip(buys.title, buys.is_officer, buys.is_director)]
        held_after = buys.shares_owned_after.where(buys.shares_owned_after > 0, buys.shares)
        buys["stake_frac"] = (buys.shares / held_after).clip(0, 1)

        g = buys.groupby("ticker")
        feat = pd.DataFrame({
            "n_buys": g.size(),
            "cluster": g.insider_name.nunique(),
            "officer_buys": g.role_w.sum(),
            "conviction": g.stake_frac.sum(),
            "dollar_value": np.log1p(g.value.sum()),
            "total_value": g.value.sum(),
        })
        return self._blend(feat)
