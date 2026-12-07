"""Factor adjustment: does a strategy earn more than its exposure to known factors?

A long-only stock strategy can look good simply by holding small, cheap or high-momentum
stocks in a rising market. Regressing its returns on the Fama-French five factors plus
momentum separates that exposure from what is left over (alpha):

    r_strategy - rf = alpha + b_mkt MKT + b_smb SMB + b_hml HML + b_rmw RMW + b_cma CMA + b_mom MOM + e

Standard errors are Newey-West (Bartlett kernel), because returns from overlapping or
autocorrelated holding periods understate the noise under plain OLS.

Data: Kenneth French's data library (free), loaded by :func:`load_ff_daily`. References:
Fama and French, *Journal of Financial Economics* 2015 (five factors); Carhart,
*Journal of Finance* 1997 (momentum); Newey and West, *Econometrica* 1987.
"""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd

FF5_URL = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
           "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip")
MOM_URL = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
           "F-F_Momentum_Factor_daily_CSV.zip")


def parse_french_csv(text: str) -> pd.DataFrame:
    """Parse one of French's daily CSVs: header lines, then YYYYMMDD rows in percent."""
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip()[:8].isdigit())
    header = lines[start - 1]
    body = []
    for l in lines[start:]:
        if not l.strip()[:8].isdigit():
            break
        body.append(l)
    df = pd.read_csv(io.StringIO("\n".join([header] + body)), index_col=0)
    df.index = pd.to_datetime(df.index.astype(str).str.strip(), format="%Y%m%d")
    df.columns = [c.strip().replace("Mkt-RF", "MKT").replace("Mom", "MOM") for c in df.columns]
    return df.astype(float) / 100.0


def load_ff_daily() -> pd.DataFrame:  # pragma: no cover - network
    """Daily FF5 factors + momentum + risk-free rate, as decimals."""
    import requests

    frames = []
    for url in (FF5_URL, MOM_URL):
        raw = requests.get(url, timeout=60).content
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            frames.append(parse_french_csv(z.read(z.namelist()[0]).decode("latin-1")))
    return frames[0].join(frames[1], how="inner")


def compound_to_periods(daily: pd.DataFrame, period_ends: pd.DatetimeIndex) -> pd.DataFrame:
    """Compound daily factor returns into the strategy's holding periods.

    Period i runs from just after ``period_ends[i-1]`` through ``period_ends[i]``.
    """
    out = []
    for a, b in zip(period_ends[:-1], period_ends[1:]):
        chunk = daily[(daily.index > a) & (daily.index <= b)]
        out.append((1 + chunk).prod() - 1)
    return pd.DataFrame(out, index=period_ends[1:])


def compound_between(daily: pd.DataFrame, entries, exits) -> pd.DataFrame:
    """Compound daily factor returns over each (entry, exit] window, one row per window."""
    out = [(1 + daily[(daily.index > a) & (daily.index <= b)]).prod() - 1
           for a, b in zip(pd.DatetimeIndex(entries), pd.DatetimeIndex(exits))]
    return pd.DataFrame(out, index=pd.DatetimeIndex(exits))


def newey_west_ols(y: np.ndarray, X: np.ndarray, lags: int) -> tuple[np.ndarray, np.ndarray]:
    """OLS coefficients and Newey-West standard errors (X includes the constant)."""
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    u = y - X @ beta
    Xu = X * u[:, None]
    S = Xu.T @ Xu
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        G = Xu[l:].T @ Xu[:-l]
        S += w * (G + G.T)
    cov = XtX_inv @ S @ XtX_inv
    return beta, np.sqrt(np.diag(cov))


def factor_alpha(strategy: pd.Series, factors: pd.DataFrame, periods_per_year: float,
                 lags: int | None = None,
                 cols: tuple[str, ...] = ("MKT", "SMB", "HML", "RMW", "CMA", "MOM")) -> dict:
    """Regress per-period strategy returns (in excess of RF) on the factor returns.

    ``strategy`` and ``factors`` must be on the same periods (see
    :func:`compound_to_periods`). Returns annualized alpha, its Newey-West t-statistic,
    the factor loadings and R squared.
    """
    df = pd.concat([strategy.rename("r"), factors], axis=1, join="inner").dropna()
    cols = [c for c in cols if c in df]
    if len(df) < len(cols) + 5:
        return {"n": len(df), "alpha_annual": np.nan, "alpha_t": np.nan}
    y = (df["r"] - df.get("RF", 0.0)).to_numpy()
    X = np.column_stack([np.ones(len(df))] + [df[c].to_numpy() for c in cols])
    lags = lags if lags is not None else int(np.floor(4 * (len(df) / 100) ** (2 / 9)))
    beta, se = newey_west_ols(y, X, lags)
    resid = y - X @ beta
    r2 = 1 - resid.var() / y.var() if y.var() > 0 else np.nan
    out = {"n": len(df), "alpha_annual": beta[0] * periods_per_year,
           "alpha_t": beta[0] / se[0] if se[0] > 0 else np.nan, "r2": r2}
    out.update({f"beta_{c}": b for c, b in zip(cols, beta[1:])})
    return out
