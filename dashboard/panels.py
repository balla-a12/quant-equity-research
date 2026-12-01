"""Data layer for the dashboard, kept free of Streamlit so it can be tested directly.

Every function returns plain pandas objects or dicts; the Streamlit app in ``app.py``
renders them. The adopted configuration from notebook 07 drives the numbers: a
score-ranked universe, the dynamic member-skill weighting for the member leaderboard, and
the beta/alpha framing for the backtest-evidence panel.
"""
import numpy as np
import pandas as pd

from quant_research.ingestion.client import QuiverClient
from quant_research.signals.congress import CongressSignal
from quant_research.signals.govcontracts import GovContractsSignal
from quant_research.signals.lobbying import LobbyingSignal
from quant_research.signals.offexchange import OffExchangeSignal
from quant_research.signals.composite import CompositeSignal, TRADER_WEIGHTS
from quant_research.signals.insider import InsiderSignal
from quant_research.signals.institutional import InstitutionalSignal
from quant_research.signals.wsb import WSBAttentionSignal
from quant_research.signals.patents import PatentSignal
from quant_research.signals.member_skill import precompute_buy_returns, member_skill
import json
import os

PARTS = {"congress": 0.40, "gov_contracts": 0.30, "lobbying": 0.20, "off_exchange": 0.10}
WEIGHTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config",
                            "composite_weights.json")
CONTEXT_ONLY = ["gov_contracts"]   # anti-predictive in notebook 06; shown, never blended


def load_config(path=WEIGHTS_PATH):
    """Weights fitted out of sample by notebook 09, falling back to the literature prior."""
    try:
        with open(path) as f:
            cfg = json.load(f)
        cfg["weights"] = {k: float(v) for k, v in cfg["weights"].items()}
        return cfg
    except (OSError, ValueError, KeyError):
        return {"weights": dict(TRADER_WEIGHTS), "method": "coverage_adjusted", "source": "prior"}


def build_client(use_live, token=None, mock_history_days=600):
    return (QuiverClient(token=token, mock_history_days=mock_history_days) if use_live
            else QuiverClient(mock=True, mock_history_days=mock_history_days))


def load_signals(client, trader=True):
    out = {"congress": CongressSignal(client),
           "gov_contracts": GovContractsSignal(client),
           "lobbying": LobbyingSignal(client),
           "off_exchange": OffExchangeSignal(client)}
    if trader:
        out.update({"insider": InsiderSignal(client),
                    "inst_13f": InstitutionalSignal(client),
                    "wsb": WSBAttentionSignal(client),
                    "patents": PatentSignal(client)})
    return out


def composite_ranking(client, config=None):
    """Today's coverage-adjusted conviction ranking, weighted by the notebook 09 config.

    Government contracts stay out of the blend and appear as a context column.
    """
    cfg = config or load_config()
    signals = load_signals(client)
    blend = {k: v for k, v in signals.items() if k in cfg["weights"] and k not in CONTEXT_ONLY}
    ranked = CompositeSignal(blend, cfg["weights"], method=cfg.get("method", "coverage_adjusted")
                             ).compute()
    gov = signals["gov_contracts"].compute()
    if len(gov):
        ranked["gov_contracts (context)"] = gov["score"].reindex(ranked.index)
    return ranked


def wsb_last_date(client):
    """Latest day in the WallStreetBets feed; Quiver's history ended in Feb 2025."""
    try:
        d = client.wsb_mentions().date.max()
        return None if pd.isna(d) else d
    except Exception:
        return None


def wsb_surges(client, n=12):
    """Names whose WallStreetBets mentions jumped this week, for the short-horizon view."""
    r = WSBAttentionSignal(client).compute()
    if not len(r):
        return r
    keep = [c for c in ["recent_mentions", "attention_surge", "attention_level", "score"] if c in r]
    return r[keep].head(n).round(2)


def trending_by_signal(client, n=8):
    """Top names in each dataset on its own scale, for the monitoring view."""
    signals = load_signals(client)
    out = {}
    for name, sig in signals.items():
        r = sig.compute()
        if len(r):
            out[name] = r[["score"]].head(n).round(1)
    return out


def _synthetic_prices(universe, ranks, start="2022-01-01", seed=7):
    days = pd.bdate_range(pd.Timestamp(start), pd.Timestamp.today())
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {t: 100 * np.exp(np.cumsum(rng.normal(
            sum(0.0012 * (ranks.get(nm, pd.Series()).get(t, 0.5) - 0.5) for nm in ranks),
            0.010, len(days)))) for t in universe}, index=days)


def member_leaderboard(client, use_live=False, price_n=250, horizon=21, top=8):
    """Walk-forward member-skill multipliers as of today, top and bottom members.

    Needs a price panel to score matured buys. Live mode pulls real prices; mock mode
    generates a synthetic panel tied to the signals so the estimate is well defined.
    """
    signals = load_signals(client)
    trades = client.congress_trades(historical=True)
    ranked = CompositeSignal({k: signals[k] for k in ["congress", "gov_contracts", "lobbying"]}
                             ).compute()
    universe = ranked.head(price_n).index.tolist()

    if use_live:
        from quant_research.backtest.prices import price_history
        prices = price_history(universe, pd.Timestamp("2022-01-01"),
                               pd.Timestamp.today().normalize())
    else:
        KW = {"congress": "trades", "gov_contracts": "contracts", "lobbying": "filings"}
        pf = {"congress": trades, "gov_contracts": client.gov_contracts(),
              "lobbying": client.lobbying()}
        ranks = {nm: signals[nm].compute(**{KW[nm]: pf[nm]})["score"].rank(pct=True)
                 for nm in KW}
        prices = _synthetic_prices(universe, ranks)

    br = precompute_buy_returns(trades, prices, horizon=horizon)
    mult = member_skill(br, pd.Timestamp.today(), prior_strength=20.0)
    if not len(mult):
        return None, 0, 0
    mult = mult.sort_values(ascending=False)
    board = pd.concat([mult.head(top), mult.tail(top)]).round(2).to_frame("skill multiplier")
    return board, len(mult), len(br)


def signal_evidence(config=None):
    """Per-signal IC table and WSB short-horizon ICs from notebook 09, if it has run."""
    cfg = config or load_config()
    ic = pd.DataFrame(cfg.get("signal_ic_21d", {})).T
    wsb = pd.DataFrame(cfg.get("wsb_short_horizon", {})).T
    if len(wsb):
        wsb.index = [f"{h}d hold" for h in wsb.index]
    return ic, wsb, cfg


def backtest_evidence():
    """Validated figures from notebook 07, shown as documented results with caveats."""
    variants = pd.DataFrame([
        {"congress variant": "base", "IC (21d)": 0.014, "positive %": 57, "long-short %/mo": 0.260},
        {"congress variant": "high-conviction", "IC (21d)": 0.014, "positive %": 57, "long-short %/mo": 0.238},
        {"congress variant": "dynamic member-skill", "IC (21d)": 0.017, "positive %": 59, "long-short %/mo": 0.369},
    ]).set_index("congress variant")
    decomposition = {"long_only_cagr": 0.108, "beta": 0.91, "alpha_annual": -0.002, "r_squared": 0.80}
    caveats = [
        "Signals are keyed on the disclosure date, so the edge is measured on information "
        "already public — no look-ahead, and much of the short-horizon timing decays by then.",
        "The long-only CAGR is roughly 0.91-beta market exposure; the selection alpha is near zero.",
        "Event-study periods overlap, so the effective independent sample is far below the raw count.",
        "This is a monitoring and idea-generation view, calibrated to the evidence, rather than a buy list.",
    ]
    return variants, decomposition, caveats
