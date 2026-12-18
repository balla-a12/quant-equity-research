"""Turn the exposure table into per-ticker scores, company cards and sector rollups.

Net exposure
------------
For ticker $i$ on date $t$, using only rows with ``known_time`` $\\le t$ and within the
lookback window:

$$ E_{i,t} = \\sum_{e \\in i} d_e \\, c_e \\, m_e \\, 2^{-(t - k_e)/h} $$

where $d_e$ is direction (+1/0/-1), $c_e$ confidence (0..1), $m_e$ magnitude (log10
scale), $k_e$ the known date and $h$ the half-life in days. Direction-0 rows add nothing
to $E$ but count toward ``gross`` (the same sum without $d_e$, a measure of how much is
happening to the name regardless of sign) and ``n_events``.

Balancing datasets
------------------
Datasets differ in volume by orders of magnitude (13F changes run to millions of rows, bill
stages to thousands), so the raw sum is dominated by whichever feed is busiest. With
``balance=True`` (the default) each dataset's sum is first divided by its cross-sectional
standard deviation across tickers on that date, and the balanced score is the sum of
those standardized parts:

$$ E^{bal}_{i,t} = \sum_{d} \frac{E_{i,t}^{(d)}}{\sigma_t\big(E^{(d)}\big)} $$

so each dataset contributes on the same scale. ``net_raw`` keeps the unbalanced sum.

This mirrors the dashboard's "positive vs negative bills" card across every dataset, with
recency and size weighting added. The half-life is a choice, not an estimate: 30 days by
default because most Quiver signals in notebooks 06-10 were tested at 21-day horizons.
"""
from datetime import date

import numpy as np
import pandas as pd

from ..signals.base import BaseSignal
from .schema import known_as_of


def _weights(events, as_of, half_life_days):
    age = (pd.Timestamp(as_of) - events.known_time).dt.days.clip(lower=0)
    decay = np.power(0.5, age / float(half_life_days))
    unsigned = events.confidence * events.magnitude * decay
    return unsigned * events.direction, unsigned


def window(events, as_of, lookback_days=180, datasets=None):
    """Rows known by ``as_of`` and no older than ``lookback_days``."""
    ev = known_as_of(events, as_of)
    ev = ev[ev.known_time > pd.Timestamp(as_of) - pd.Timedelta(days=lookback_days)]
    if datasets is not None:
        ev = ev[ev.dataset.isin(list(datasets))]
    return ev


def net_exposure(events, as_of, half_life_days=30, lookback_days=180, datasets=None,
                 balance=True):
    """Per-ticker net and gross exposure as of a date.

    Returns a frame indexed by ticker with ``net`` (balanced across datasets when
    ``balance``), ``net_raw``, ``gross``, ``n_events``, ``n_pos``, ``n_neg`` and
    ``n_datasets``, sorted by ``net`` descending.
    """
    ev = window(events, as_of, lookback_days, datasets)
    cols = ["net", "net_raw", "gross", "n_events", "n_pos", "n_neg", "n_datasets"]
    if ev.empty:
        return pd.DataFrame(columns=cols)
    signed, unsigned = _weights(ev, as_of, half_life_days)
    ev = ev.assign(signed=signed, unsigned=unsigned,
                   pos=(ev.direction > 0).astype(int), neg=(ev.direction < 0).astype(int))
    g = ev.groupby("ticker")
    out = pd.DataFrame({
        "net_raw": g.signed.sum(), "gross": g.unsigned.sum(), "n_events": g.size(),
        "n_pos": g.pos.sum(), "n_neg": g.neg.sum(), "n_datasets": g.dataset.nunique(),
    })
    if balance:
        per = ev.pivot_table(index="ticker", columns="dataset", values="signed",
                             aggfunc="sum", fill_value=0.0)
        sd = per.std(ddof=0).replace(0, np.nan)
        out["net"] = (per / sd).fillna(0.0).sum(axis=1).reindex(out.index).fillna(0.0)
    else:
        out["net"] = out["net_raw"]
    return out[cols].sort_values("net", ascending=False)


def company_card(events, ticker, as_of, lookback_days=365, half_life_days=30, top=10,
                 per_dataset=2):
    """Everything the table knows about one ticker: a per-dataset split of positive,
    negative and neutral events, and up to ``top`` events with their rationale, taking at
    most ``per_dataset`` from each dataset (by weight) so one busy feed cannot fill the card."""
    ev = window(events[events.ticker == ticker.upper()], as_of, lookback_days)
    if ev.empty:
        return {"ticker": ticker.upper(), "by_dataset": pd.DataFrame(), "top_events": ev}
    signed, unsigned = _weights(ev, as_of, half_life_days)
    ev = ev.assign(weight=signed, abs_weight=unsigned)
    by = ev.groupby("dataset").agg(
        positive=("direction", lambda s: int((s > 0).sum())),
        negative=("direction", lambda s: int((s < 0).sum())),
        neutral=("direction", lambda s: int((s == 0).sum())),
        net=("weight", "sum"))
    cols = ["known_time", "dataset", "event_type", "direction", "confidence", "weight",
            "rationale", "source_url"]
    ranked = ev.sort_values("abs_weight", ascending=False)
    top_ev = (ranked.groupby("dataset", sort=False).head(per_dataset)
              .sort_values("abs_weight", ascending=False).head(top)[cols])
    return {"ticker": ticker.upper(), "by_dataset": by, "top_events": top_ev}


def sector_rollup(exposure, sector_map):
    """Average net exposure and positive/negative counts by sector.

    ``exposure`` is ``net_exposure``'s output; ``sector_map`` maps ticker -> sector.
    Unmapped names fall under "Unmapped".
    """
    if exposure.empty:
        return pd.DataFrame()
    df = exposure.copy()
    df["sector"] = [sector_map.get(t, "Unmapped") for t in df.index]
    return (df.groupby("sector")
            .agg(names=("net", "size"), mean_net=("net", "mean"),
                 positive_names=("net", lambda s: int((s > 0).sum())),
                 negative_names=("net", lambda s: int((s < 0).sum())))
            .sort_values("mean_net", ascending=False))


class ExposureSignal(BaseSignal):
    """Net exposure as a cross-sectional signal for the event-study harness.

    ``score`` is net exposure min-max scaled to 0-100 across names with any event, so it
    plugs into ``backtest.harness.score_fn_for`` like every other signal.
    """
    name = "exposure"
    description = "Recency-weighted net direction across every Quiver dataset."

    def __init__(self, events, half_life_days=30, lookback_days=180, datasets=None):
        self.events = events
        self.half_life_days = half_life_days
        self.lookback_days = lookback_days
        self.datasets = datasets

    def compute(self, as_of=None, events=None):
        as_of = pd.Timestamp(as_of or date.today())
        ev = self.events if events is None else events
        out = net_exposure(ev, as_of, self.half_life_days, self.lookback_days, self.datasets)
        if out.empty:
            return pd.DataFrame(columns=["score"])
        out["score"] = self._scale_0_100(out["net"]).round(1)
        return out.sort_values("score", ascending=False)
