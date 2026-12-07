"""Helpers for testing many signals side by side and turning the evidence into weights.

The event-study engine scores one ``score_fn`` at a time. With eight datasets, the
bookkeeping around it (building a score function per signal, collecting IC tables across
horizons, and deciding weights) is worth keeping in tested code rather than notebook cells.

Two details matter for honesty:

* Overlap. Weekly rebalances with a 21-day hold produce overlapping windows, so the raw
  period count overstates the evidence. ``ic_table`` reports a t-statistic on an effective
  sample of ``n * step / horizon`` independent observations.
* Overfitting. ``evidence_weights`` fits weights on one half of the sample and shrinks them
  toward the prior, and ``split_dates`` makes the out-of-sample half easy to hold back.
"""
import numpy as np
import pandas as pd

from .engine import event_study


def score_fn_for(signal, data_kwarg=None, data=None):
    """Wrap a signal's ``compute`` into the engine's ``score_fn(as_of) -> Series``."""
    def _fn(as_of):
        kw = {data_kwarg: data} if data_kwarg else {}
        res = signal.compute(as_of, **kw)
        return res["score"] if len(res) else None
    return _fn


def ic_table(score_fns, prices, rebalance_dates, horizons=(21,), step_days=5):
    """Event-study summary for every signal at every horizon.

    ``step_days`` is the spacing between rebalance dates in trading days (5 for weekly),
    used to size the effective sample when windows overlap.
    """
    rows = []
    for name, fn in score_fns.items():
        for h in horizons:
            res = event_study(fn, prices, rebalance_dates, horizon=h)
            s, ic = res["summary"], res["ic"]
            n = int(s["n_periods"])
            n_eff = max(1.0, n * min(1.0, step_days / h))
            sd = float(ic["ic"].std(ddof=1)) if len(ic) > 1 else np.nan
            t = s["mean_ic"] / sd * np.sqrt(n_eff) if sd and sd > 0 else np.nan
            rows.append({"signal": name, "horizon": h, "periods": n,
                         "effective_n": round(n_eff, 1), "mean_ic": s["mean_ic"],
                         "ic_t_overlap_adj": t, "ic_pos_share": s["ic_positive_share"],
                         "long_short": s["mean_long_short"]})
    return pd.DataFrame(rows).set_index(["signal", "horizon"])


def split_dates(dates, frac=0.5):
    """Split a date list into an in-sample head and an out-of-sample tail."""
    dates = list(dates)
    k = int(len(dates) * frac)
    return dates[:k], dates[k:]


def evidence_weights(ic, prior, shrink=0.5, t=None, min_t=1.0):
    """Blend prior weights with weights proportional to positive in-sample IC.

    ``final = shrink * prior + (1 - shrink) * evidence``, both normalized over the same
    signals. Only a signal whose IC is positive *and* whose overlap-adjusted t-statistic
    reaches ``min_t`` earns evidence weight; when none do, the evidence is the prior.
    Without that gate, evidence shares are scale-free, so a 0.011 IC with t of 0.4 could
    claim most of the blend (the first live run of notebook 09 handed WSB 38% that way).
    A signal with no evidence keeps only its shrunk prior; cutting it to zero or flipping
    its sign on one half-sample would be fitting noise, the trap notebook 06 named.
    """
    keys = [k for k in prior if k in ic.index]
    p = pd.Series({k: prior[k] for k in keys}, dtype=float)
    p = p / p.sum()
    pos = ic.reindex(keys).clip(lower=0).fillna(0)
    if t is not None:
        pos = pos.where(t.reindex(keys).fillna(0) >= min_t, 0.0)
    e = pos / pos.sum() if pos.sum() > 0 else p
    w = shrink * p + (1 - shrink) * e
    return (w / w.sum()).round(4).to_dict()


def residual_score_fn(target_fn, control_fns, min_names=10):
    """The part of a signal its controls don't explain, as a new ``score_fn``.

    On each date the target's cross-sectional ranks are regressed on the controls' ranks
    (names a control doesn't cover get that control's middle rank), and the residual is the
    new score. Its IC answers: does this signal rank forward returns beyond what the
    controls already do? A Quiver signal whose residual IC survives adds information to
    momentum and earnings reactions; one whose IC vanishes was repackaging them.
    """
    def fn(as_of):
        y = target_fn(as_of)
        if y is None or len(y) < min_names:
            return None
        ry = y.rank(pct=True)
        cols = []
        for cf in control_fns:
            c = cf(as_of)
            cols.append((c.rank(pct=True).reindex(ry.index).fillna(0.5)
                         if c is not None and len(c) else pd.Series(0.5, index=ry.index)))
        X = np.column_stack([np.ones(len(ry))] + [c.to_numpy() for c in cols])
        beta, *_ = np.linalg.lstsq(X, ry.to_numpy(), rcond=None)
        return pd.Series(ry.to_numpy() - X @ beta, index=ry.index)
    return fn


def top_fraction_periods(score_fn, prices, rebalance_dates, horizon=21, top_frac=0.2):
    """Non-overlapping long-only holding periods with their dates.

    Same schedule as ``engine.long_top_curve``, but each period keeps its entry and exit
    dates, so factor returns can be compounded over exactly the same windows. Entry is
    the close of the first trading day on or after the signal date (``forward_returns``'
    convention); exit is ``horizon`` trading days later.
    """
    from .prices import forward_returns

    idx = prices.index
    rows, last_pos = [], -horizon
    for d in rebalance_dates:
        pos = idx.searchsorted(pd.Timestamp(d))
        if pos - last_pos < horizon or pos + horizon >= len(idx):
            continue
        scores = score_fn(d)
        if scores is None or len(scores) == 0:
            continue
        df = pd.concat([scores.rename("score"), forward_returns(prices, d, horizon).rename("fwd")],
                       axis=1).dropna()
        if df.empty:
            continue
        k = max(1, int(round(len(df) * top_frac)))
        rows.append({"entry": idx[pos], "exit": idx[pos + horizon],
                     "ret": df.nlargest(k, "score")["fwd"].mean(), "n": k})
        last_pos = pos
    return pd.DataFrame(rows, columns=["entry", "exit", "ret", "n"])
