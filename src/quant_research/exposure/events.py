"""Event study on the exposure table: what happens to a stock after an event is public?

Abnormal return
---------------
For an event on ticker $i$ that became public on date $k$, entry is the close of the
first trading day **after** $k$ (so an event published after the close is never traded
on its own day). Over a horizon of $h$ trading days:

$$ AR_{i,h} = \\frac{P_{i,\\,s+h}}{P_{i,\\,s}} - \\frac{P_{b,\\,s+h}}{P_{b,\\,s}} $$

with $s$ the entry day and $b$ the benchmark (SPY by default). This is the market-adjusted
model of MacKinlay, "Event Studies in Economics and Finance", Journal of Economic
Literature 35(1), 1997; it skips beta estimation, which matters little at horizons of a
month or less.

Signed return
-------------
For directional events, $S = d \\cdot AR$: a correct call earns a positive number whether
it was a buy or a sell signal. ``summarize`` reports the mean of $S$.

Clustering
----------
Events on the same day share market news, so they are not independent. ``summarize``
first averages within each known date and then takes the t-statistic across dates,
which is the simplest fix for cross-sectional correlation (a calendar-time portfolio
view). Same-day events for one ticker in one dataset are collapsed first by ``collapse``
so a 13F quarter with 40 funds counts once.

Direction-0 events (lobbying, bill links without a label, attention spikes) cannot be
signed. For those the useful question is whether the stock moves *more than usual*:
``summarize`` reports mean $|AR|$ against the same tickers' unconditional mean $|AR|$
(``abs_ratio``; above 1 means bigger moves after the event).
"""
import numpy as np
import pandas as pd


def collapse(events):
    """One row per (dataset, ticker, known_time): direction is the sign of the summed
    signed weight, magnitude and confidence are summed/averaged, ``n_raw`` counts rows."""
    if events.empty:
        return events.assign(n_raw=pd.Series(dtype=int))
    ev = events.assign(w=events.direction * events.confidence * events.magnitude)
    g = ev.groupby(["dataset", "ticker", "known_time"], as_index=False)
    out = g.agg(direction=("w", "sum"), magnitude=("magnitude", "sum"),
                confidence=("confidence", "mean"), event_type=("event_type", "first"),
                event_time=("event_time", "min"), n_raw=("event_id", "size"))
    out["direction"] = np.sign(out.direction)
    return out


def event_returns(events, prices, benchmark="SPY", horizons=(1, 5, 21)):
    """Market-adjusted forward returns for each event, one column ``ar_<h>`` per horizon.

    ``prices`` is a wide adjusted-close frame (index trading days, columns tickers) that
    includes ``benchmark``. Events on tickers without prices, or too close to the end of
    the sample for a horizon, get NaN for that horizon.
    """
    if benchmark not in prices.columns:
        raise ValueError(f"benchmark {benchmark} missing from prices")
    idx = prices.index
    out = events.copy().reset_index(drop=True)
    entry = idx.searchsorted(pd.to_datetime(out.known_time).values, side="right")
    col = prices.columns.get_indexer(out.ticker)
    px = prices.to_numpy(dtype=float)
    bpx = prices[benchmark].to_numpy(dtype=float)
    n = len(idx)
    out["entry_date"] = [idx[e] if e < n else pd.NaT for e in entry]
    for h in horizons:
        ar = np.full(len(out), np.nan)
        ok = (col >= 0) & (entry + h < n)
        e, c = entry[ok], col[ok]
        r = px[e + h, c] / px[e, c] - 1.0
        rb = bpx[e + h] / bpx[e] - 1.0
        ar[ok] = r - rb
        out[f"ar_{h}"] = ar
    return out


def baseline_abs(prices, tickers, horizon, benchmark="SPY", step=5):
    """Unconditional mean |AR| over ``horizon`` days for ``tickers``, starting every
    ``step``-th trading day: the yardstick for direction-0 events."""
    cols = [t for t in dict.fromkeys(tickers) if t in prices.columns and t != benchmark]
    if not cols:
        return np.nan
    p = prices[cols]
    b = prices[benchmark]
    ar = (p.shift(-horizon) / p - 1.0).sub(b.shift(-horizon) / b - 1.0, axis=0).iloc[::step]
    return float(np.nanmean(np.abs(ar.to_numpy())))


def ticker_drift(prices, horizon, benchmark="SPY", step=5):
    """Each ticker's average AR over ``horizon`` days across the whole sample.

    Subtracting it gives mean-adjusted abnormal returns (MacKinlay 1997, section 4): a
    name that beat SPY all period is not credited to the events on it. It uses the full
    sample, so it is a benchmark choice for reading results, not a tradable signal.
    """
    b = prices[benchmark]
    p = prices.drop(columns=benchmark)
    ar = (p.shift(-horizon) / p - 1.0).sub(b.shift(-horizon) / b - 1.0, axis=0).iloc[::step]
    return ar.mean()


def _t_by_date(values, dates):
    """Mean and t-statistic of per-date averages (dates with one or more events)."""
    s = pd.Series(values).groupby(pd.Series(dates).values).mean().dropna()
    if len(s) < 2 or s.std(ddof=1) == 0:
        return (float(s.mean()) if len(s) else np.nan), np.nan, len(s)
    return float(s.mean()), float(s.mean() / (s.std(ddof=1) / np.sqrt(len(s)))), len(s)


def summarize(returns, horizon, by=("dataset",), prices=None, benchmark="SPY", drift=None):
    """Per-group results at one horizon.

    Columns: ``n`` events, ``n_dates``; for directional events ``signed_mean``
    (mean of $d \\cdot AR$ over dates), ``signed_t``, ``hit_rate`` (share with $S > 0$);
    for all events ``abs_mean`` and, when ``prices`` is given, ``abs_ratio`` against
    ``baseline_abs``; when ``drift`` (``ticker_drift`` output) is given, also
    ``adj_mean`` and ``adj_t``: the signed result after removing each ticker's drift.
    """
    col = f"ar_{horizon}"
    df = returns.dropna(subset=[col])
    if drift is not None:
        df = df.assign(adj=df[col] - df.ticker.map(drift).fillna(0.0).values)
    rows = []
    for key, g in df.groupby(list(by)):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key))
        row["n"] = len(g)
        d = g[g.direction != 0]
        signed = d.direction * d[col]
        m, t, nd = _t_by_date(signed.values, d.known_time.values) if len(d) else (np.nan, np.nan, 0)
        row.update(n_directional=len(d), n_dates=nd, signed_mean=m, signed_t=t,
                   hit_rate=float((signed > 0).mean()) if len(d) else np.nan,
                   abs_mean=float(g[col].abs().mean()))
        if drift is not None:
            am, at, _ = (_t_by_date((d.direction * d["adj"]).values, d.known_time.values)
                         if len(d) else (np.nan, np.nan, 0))
            row.update(adj_mean=am, adj_t=at)
        if prices is not None:
            base = baseline_abs(prices, g.ticker.unique(), horizon, benchmark)
            row["abs_ratio"] = row["abs_mean"] / base if base and base > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index(list(by)) if rows else pd.DataFrame()


def grade(t):
    """Notebook 10's shared scale: A t>=3, B t>=1, C t>0, D otherwise."""
    if t is None or pd.isna(t):
        return "n/a"
    return "A" if t >= 3 else "B" if t >= 1 else "C" if t > 0 else "D"
