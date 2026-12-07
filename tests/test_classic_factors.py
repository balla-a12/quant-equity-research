import numpy as np
import pandas as pd
import pytest

from quant_research.backtest.factors import compound_to_periods, factor_alpha, parse_french_csv
from quant_research.backtest.harness import residual_score_fn
from quant_research.signals.classic import (earnings_reaction_fn, momentum_fn, reaction_sessions,
                                             relative_strength_fn)


@pytest.fixture
def prices():
    idx = pd.bdate_range("2024-01-01", periods=300)
    rng = np.random.default_rng(1)
    cols = ["SPY"] + [f"S{i}" for i in range(9)]
    r = rng.normal(0.0003, 0.01, (300, 10))
    return pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=idx, columns=cols)


def test_momentum_skips_last_month_and_is_point_in_time(prices):
    d = prices.index[280]
    s = momentum_fn(prices)(d)
    px = prices.loc[:d]
    assert s["S0"] == pytest.approx(px["S0"].iloc[-22] / px["S0"].iloc[-253] - 1)
    future = prices.copy()
    future.loc[future.index > d] *= 3
    pd.testing.assert_series_equal(s, momentum_fn(future)(d))


def test_relative_strength_subtracts_benchmark(prices):
    d = prices.index[200]
    s = relative_strength_fn(prices, window=63)(d)
    r = prices.loc[:d].iloc[-1] / prices.loc[:d].iloc[-64] - 1
    assert "SPY" not in s and s["S3"] == pytest.approx(r["S3"] - r["SPY"])


def test_reaction_session_timing():
    idx = pd.bdate_range("2026-01-05", periods=10)
    rx = reaction_sessions({"A": [pd.Timestamp("2026-01-06 07:00"),     # before the open
                                  pd.Timestamp("2026-01-07 16:05"),     # after the close
                                  pd.Timestamp("2026-01-08")]}, idx)    # no time given
    assert list(rx.reaction_day.dt.day) == [6, 8, 9]


def test_earnings_reaction_scores_recent_reporters_only(prices):
    idx = prices.index
    earn = {f"S{i}": [idx[100] + pd.Timedelta(hours=7)] for i in range(6)}
    earn["S8"] = [idx[50] + pd.Timedelta(hours=7)]
    fn = earnings_reaction_fn(prices, earn, hold_sessions=5)
    s = fn(idx[102])
    assert set(s.index) == {f"S{i}" for i in range(6)}
    daily = prices.pct_change()
    assert s["S2"] == pytest.approx(daily.at[idx[100], "S2"] - daily.at[idx[100], "SPY"])
    assert fn(idx[110]) is None                       # window passed


def test_parse_french_csv():
    text = ("This file was created by CMPT_ME_BEME\n\n,Mkt-RF,SMB,HML,RMW,CMA,RF\n"
            "20240102,  -0.71,  0.20, 0.10, 0.05, 0.01, 0.021\n"
            "20240103,   0.50, -0.10, 0.00, 0.00, 0.02, 0.021\n\nCopyright 2024\n")
    df = parse_french_csv(text)
    assert list(df.columns) == ["MKT", "SMB", "HML", "RMW", "CMA", "RF"]
    assert df.loc["2024-01-02", "MKT"] == pytest.approx(-0.0071)


def test_factor_alpha_recovers_planted_alpha():
    rng = np.random.default_rng(0)
    n = 400
    f = pd.DataFrame(rng.normal(0, 0.02, (n, 6)), columns=["MKT", "SMB", "HML", "RMW", "CMA", "MOM"])
    f["RF"] = 0.0
    r = 0.004 + 1.2 * f["MKT"] + 0.5 * f["SMB"] + rng.normal(0, 0.005, n)
    out = factor_alpha(r, f, periods_per_year=12)
    assert out["alpha_annual"] == pytest.approx(0.048, abs=0.01)
    assert out["beta_MKT"] == pytest.approx(1.2, abs=0.05) and out["alpha_t"] > 5


def test_compound_to_periods():
    d = pd.DataFrame({"MKT": [0.01, 0.02, -0.01]}, index=pd.bdate_range("2024-01-01", periods=3))
    out = compound_to_periods(d, pd.DatetimeIndex([d.index[0], d.index[2]]))
    assert out["MKT"].iloc[0] == pytest.approx(1.02 * 0.99 - 1)


def test_residual_removes_what_the_control_explains():
    names = [f"S{i}" for i in range(30)]
    rng = np.random.default_rng(2)
    base = pd.Series(rng.normal(size=30), index=names)
    other = pd.Series(rng.normal(size=30), index=names)
    copy = residual_score_fn(lambda d: base, [lambda d: base])(None)
    assert copy.abs().max() < 1e-9                    # a signal that only repeats its control
    fresh = residual_score_fn(lambda d: other, [lambda d: base])(None)
    assert fresh.corr(other.rank(pct=True)) > 0.9     # an unrelated signal keeps its ranking


def test_top_fraction_periods_and_factor_windows(prices):
    from quant_research.backtest.factors import compound_between
    from quant_research.backtest.harness import top_fraction_periods
    fn = relative_strength_fn(prices, window=63)
    per = top_fraction_periods(fn, prices, prices.index[70:], horizon=21)
    assert len(per) > 5 and (per.exit > per.entry).all()
    assert ((per.entry.shift(-1) - per.exit).dropna() >= pd.Timedelta(0)).all()   # no overlap
    daily = prices.pct_change().rename(columns={"SPY": "MKT"})[["MKT"]]
    f = compound_between(daily, per.entry, per.exit)
    first = prices["SPY"].loc[per.exit[0]] / prices["SPY"].loc[per.entry[0]] - 1
    assert f["MKT"].iloc[0] == pytest.approx(first)
