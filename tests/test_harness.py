import numpy as np
import pandas as pd

from quant_research.backtest.harness import evidence_weights, ic_table, split_dates, score_fn_for


def _prices(n_days=400, n=30, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-01-02", periods=n_days)
    cols = [f"T{i}" for i in range(n)]
    return pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n_days, n)), 0)),
                        index=idx, columns=cols)


def test_evidence_weights_shrink_and_normalize():
    prior = {"a": 0.5, "b": 0.3, "c": 0.2}
    ic = pd.Series({"a": 0.02, "b": -0.05, "c": 0.06})
    w = evidence_weights(ic, prior, shrink=0.5)
    # evidence share: a .25, b 0 (negative IC), c .75; blended 50/50 with the prior
    assert w == {"a": 0.375, "b": 0.15, "c": 0.475}


def test_ic_table_detects_edge_and_adjusts_for_overlap():
    px = _prices()
    rebal = pd.bdate_range("2023-02-01", "2024-03-01", freq="W-FRI")
    H = 21

    def edge(d):
        pos = px.index.searchsorted(pd.Timestamp(d))
        if pos + H >= len(px):
            return None
        return px.iloc[pos + H] / px.iloc[pos] - 1

    rng = np.random.default_rng(1)
    noise = lambda d: pd.Series(rng.normal(size=px.shape[1]), index=px.columns)
    t = ic_table({"edge": edge, "noise": noise}, px, rebal, horizons=(H,))
    assert t.loc[("edge", H), "mean_ic"] > 0.5
    assert abs(t.loc[("noise", H), "mean_ic"]) < 0.15
    assert t.loc[("edge", H), "effective_n"] < t.loc[("edge", H), "periods"]


def test_split_and_score_fn():
    a, b = split_dates(range(10))
    assert a == list(range(5)) and b == list(range(5, 10))

    class S:
        def compute(self, as_of, data=None):
            return pd.DataFrame({"score": pd.Series({"X": 1.0})}) if data else pd.DataFrame()
    assert score_fn_for(S(), "data", True)("2024-01-01").iloc[0] == 1.0
    assert score_fn_for(S(), "data", None)("2024-01-01") is None


def test_evidence_weights_ignore_insignificant_ic():
    import pandas as pd
    from quant_research.backtest.harness import evidence_weights
    prior = {"a": 0.5, "b": 0.5}
    ic = pd.Series({"a": 0.01, "b": 0.0})
    t = pd.Series({"a": 0.4, "b": 0.0})
    assert evidence_weights(ic, prior, t=t, min_t=1.0) == {"a": 0.5, "b": 0.5}
    t2 = pd.Series({"a": 2.0, "b": 0.0})
    assert evidence_weights(ic, prior, t=t2, min_t=1.0) == {"a": 0.75, "b": 0.25}
