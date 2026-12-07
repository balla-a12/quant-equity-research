"""Classic price and earnings signals, used as benchmarks for the alternative data.

These are the yardsticks a Quiver signal has to beat, or add to. They need only public
data (daily prices from yfinance and earnings dates), so anyone can rerun them.

Each builder returns a ``score_fn(as_of) -> Series`` indexed by ticker, the interface the
event-study engine and :func:`quant_research.backtest.harness.ic_table` take. Every score
uses only prices on or before ``as_of``.

* :func:`momentum_fn` — 12-month return skipping the most recent month ("12-1"), the
  standard momentum definition (Jegadeesh and Titman, *Journal of Finance*, 1993). The
  skipped month avoids the short-term reversal effect (Jegadeesh, 1990).
* :func:`relative_strength_fn` — return over a window minus SPY's, the form swing-desk
  and tally use (3 and 6 months).
* :func:`earnings_reaction_fn` — the stock's return minus SPY's on the first session that
  could react to an earnings report, kept as a score for a few sessions after it. Strong
  reactions tend to keep drifting (Chan, Jegadeesh and Lakonishok, *Journal of Finance*,
  1996; Brandt et al., "Earnings announcement returns", 2008). swing-desk graded the long
  side of this B on the S&P 500.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd


def _known(prices: pd.DataFrame, as_of) -> pd.DataFrame:
    return prices.loc[prices.index <= pd.Timestamp(as_of)]


def momentum_fn(prices: pd.DataFrame, lookback: int = 252, skip: int = 21, min_names: int = 5):
    """12-1 momentum: P(t - skip) / P(t - lookback) - 1, in trading days."""
    def fn(as_of):
        px = _known(prices, as_of)
        if len(px) <= lookback:
            return None
        s = px.iloc[-1 - skip] / px.iloc[-1 - lookback] - 1
        s = s.replace([np.inf, -np.inf], np.nan).dropna()
        return s if len(s) >= min_names else None
    return fn


def relative_strength_fn(prices: pd.DataFrame, window: int = 63, benchmark: str = "SPY",
                         min_names: int = 5):
    """Return over ``window`` trading days minus the benchmark's return."""
    def fn(as_of):
        px = _known(prices, as_of)
        if len(px) <= window or benchmark not in px:
            return None
        r = px.iloc[-1] / px.iloc[-1 - window] - 1
        s = (r - r[benchmark]).drop(benchmark, errors="ignore")
        s = s.replace([np.inf, -np.inf], np.nan).dropna()
        return s if len(s) >= min_names else None
    return fn


def reaction_sessions(earnings: Mapping[str, Sequence], index: pd.DatetimeIndex) -> pd.DataFrame:
    """The first trading session that could react to each report.

    ``earnings`` maps ticker -> report timestamps (timezone-aware or naive New York time).
    A report at or after 16:00, or with no time (midnight), reacts on the next session; a
    report before the 09:30 open reacts that same session; a report during the session is
    treated like an after-close report, which errs late rather than early.
    """
    rows = []
    for t, stamps in earnings.items():
        for ts in stamps:
            ts = pd.Timestamp(ts)
            if ts.tzinfo is not None:
                ts = ts.tz_convert("America/New_York").tz_localize(None)
            day = ts.normalize()
            minutes = ts.hour * 60 + ts.minute
            before_open = 0 < minutes < 9 * 60 + 30
            pos = index.searchsorted(day, side="left" if before_open else "right")
            if pos < len(index):
                rows.append({"ticker": t, "report": ts, "reaction_day": index[pos]})
    return pd.DataFrame(rows, columns=["ticker", "report", "reaction_day"])


def earnings_reaction_fn(prices: pd.DataFrame, earnings: Mapping[str, Sequence],
                         benchmark: str = "SPY", hold_sessions: int = 5, min_names: int = 5):
    """Reaction-day return minus the benchmark's, for reports in the last few sessions.

    On ``as_of`` a ticker is scored if its reaction day is one of the last
    ``hold_sessions`` sessions up to and including ``as_of``; the score is that day's
    close-to-close return minus SPY's. Other tickers get no score, so the IC compares
    recent reporters with each other.
    """
    idx = prices.index
    rx = reaction_sessions(earnings, idx)
    daily = prices.pct_change()
    excess = daily.sub(daily[benchmark], axis=0) if benchmark in daily else daily

    def fn(as_of):
        as_of = pd.Timestamp(as_of)
        pos = idx.searchsorted(as_of, side="right") - 1
        if pos < 1:
            return None
        window = idx[max(0, pos - hold_sessions + 1): pos + 1]
        recent = rx[rx.reaction_day.isin(window)].sort_values("reaction_day").groupby("ticker").tail(1)
        vals = {r.ticker: excess.at[r.reaction_day, r.ticker]
                for r in recent.itertuples() if r.ticker in excess.columns}
        s = pd.Series(vals, dtype=float).dropna()
        return s if len(s) >= min_names else None
    return fn


def earnings_dates_yf(tickers: Sequence[str], limit: int = 60) -> dict[str, list]:  # pragma: no cover - network
    """Past and scheduled report timestamps from yfinance (Colab or a local machine)."""
    import yfinance as yf

    out = {}
    for t in tickers:
        try:
            df = yf.Ticker(t.replace(".", "-")).get_earnings_dates(limit=limit)
        except Exception:
            continue
        if df is not None and len(df):
            out[t] = list(df.index)
    return out
