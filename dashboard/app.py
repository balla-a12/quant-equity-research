"""Alternative-data conviction dashboard.

A monitoring and idea-generation view over congressional trades, insider purchases,
13F changes, lobbying, off-exchange volume, WallStreetBets attention, and patent momentum
(government contracts shown as context), with the backtest evidence attached so every number
carries its own calibration. Runs on mock data with no key; set a Quiver token to go live.

    streamlit run dashboard/app.py
"""
import os, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)                              # dashboard/ for panels
sys.path.insert(0, os.path.join(_HERE, "..", "src"))   # repo src for quant_research

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import panels

st.set_page_config(page_title="Alt-Data Conviction", layout="wide")


def _token():
    try:
        return st.secrets.get("QUIVER_API_KEY", os.environ.get("QUIVER_API_KEY"))
    except Exception:
        return os.environ.get("QUIVER_API_KEY")


@st.cache_data(show_spinner="Loading signals...")
def get_ranking(use_live):
    return panels.composite_ranking(panels.build_client(use_live, _token()))


@st.cache_data(show_spinner="Reading WallStreetBets attention...")
def get_wsb(use_live):
    return panels.wsb_surges(panels.build_client(use_live, _token()))


@st.cache_data(show_spinner="Scanning datasets...")
def get_trending(use_live):
    return panels.trending_by_signal(panels.build_client(use_live, _token()))


@st.cache_data(show_spinner="Scoring member skill...")
def get_board(use_live):
    return panels.member_leaderboard(panels.build_client(use_live, _token()), use_live=use_live)


# ---- sidebar ----------------------------------------------------------------
st.sidebar.title("Alt-Data Conviction")
live = st.sidebar.toggle("Use live Quiver data", value=False,
                         help="Off uses bundled mock data. On requires a Quiver token in "
                              "Streamlit secrets or the QUIVER_API_KEY environment variable.")
if live and not _token():
    st.sidebar.warning("No token found; staying on mock data.")
    live = False
st.sidebar.caption("Mode: " + ("live" if live else "mock"))
st.sidebar.markdown("---")
cfg = panels.load_config()
st.sidebar.caption("Blend weights " + ("fitted out of sample in notebook 09"
                   if cfg.get("source") == "evidence" else "from the literature prior")
                   + f" ({cfg.get('method', 'coverage_adjusted').replace('_', ' ')}):")
st.sidebar.dataframe(pd.Series(cfg["weights"], name="weight").sort_values(ascending=False)
                     .round(3).to_frame(), width='stretch')
st.sidebar.caption("Insider purchases file within 2 days; congressional trades disclose "
                   "up to 45 days late. Government contracts are context only.")

# ---- header -----------------------------------------------------------------
st.title("Alternative-Data Conviction Dashboard")
st.markdown(
    "A research and idea-generation view over seven alternative-data signals. Scores rank "
    "names by corroborated activity, and the backtest evidence below states how much weight "
    "each ranking has earned. Read it as a calibrated watchlist that surfaces where to look, "
    "with the honest measurement kept in view.")

ranking = get_ranking(live)
wsb = get_wsb(live)
trending = get_trending(live)
sig_ic, wsb_ic, _ = panels.signal_evidence(cfg)
board, n_members, n_buys = get_board(live)
variants, decomp, caveats = panels.backtest_evidence()

# ---- composite ranking ------------------------------------------------------
st.header("Composite conviction ranking")
left, right = st.columns([3, 2])
with left:
    cols = [c for c in ["insider", "congress", "inst_13f", "lobbying", "off_exchange", "wsb",
                        "patents", "coverage", "score", "gov_contracts (context)"] if c in ranking]
    st.dataframe(ranking[cols].head(15).round(2), width='stretch')
with right:
    top = ranking.head(12).iloc[::-1]
    fig = go.Figure()
    for name, w in sorted(cfg["weights"].items(), key=lambda kv: -kv[1]):
        if name in top:
            fig.add_bar(y=top.index, x=top[name].fillna(0) * w, name=name, orientation="h")
    fig.update_layout(barmode="stack", height=420, margin=dict(l=0, r=0, t=10, b=0),
                      xaxis_title="weighted contribution", legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, width='stretch')
st.caption("A tall bar built from several colors is a name corroborated across datasets. "
           "The score averages over the signals that cover each name, then applies a modest "
           "bonus for coverage, so a strong reading in one dataset isn't diluted by the others.")

# ---- WSB short-horizon ------------------------------------------------------
st.header("WallStreetBets attention surges")
st.markdown("Tested in notebook 09 as a separate 1–21 day strategy. Through Feb 2025, when "
            "Quiver's feed stopped, it showed no edge at any holding period (top-decile CAGR −2% "
            "with beta 1.3), so it is shown for monitoring only and carries no weight in the blend.")
a, b = st.columns([3, 2])
with a:
    if len(wsb):
        st.dataframe(wsb, width='stretch')
    else:
        st.info("No names cleared the minimum mention count this week.")
with b:
    if len(wsb_ic):
        st.caption("Notebook 09 IC by holding period (daily rebalances)")
        st.dataframe(wsb_ic.round(4), width='stretch')
    else:
        st.caption("Run notebook 09 to attach the short-horizon backtest here.")
st.caption("Surge = log ratio of this week's daily mention rate to the prior month's. "
           "Turnover is high, so spreads and commissions weigh heavily on this strategy.")

# ---- trending ---------------------------------------------------------------
st.header("Trending by dataset")
cc = st.columns(len(trending))
for col, (name, tbl) in zip(cc, trending.items()):
    col.subheader(name.replace("_", " "))
    col.dataframe(tbl, width='stretch')

# ---- member skill -----------------------------------------------------------
st.header("Member-skill leaderboard")
if board is not None:
    st.caption(f"Walk-forward empirical-Bayes estimate over {n_members} members and "
               f"{n_buys:,} matured buys. A multiplier above one up-weights that member's "
               "trades; the estimate uses only buys whose window closed as of today.")
    st.dataframe(board, width='stretch')
else:
    st.info("Not enough matured trades to score members in this mode.")

# ---- backtest evidence ------------------------------------------------------
st.header("Backtest evidence")
if len(sig_ic):
    st.subheader("Per-signal 21-day IC (notebook 09)")
    st.dataframe(sig_ic.round(4), width='stretch')
    st.caption("t-statistics are overlap-adjusted for weekly rebalances with a 21-day hold. "
               "Below 1 reads as noise; around 2 is worth taking seriously.")
st.subheader("Congress variants and the beta decomposition (notebook 07)")
st.markdown("Validated on the score-ranked universe over 2022 onward, weekly rebalances, "
            "walk-forward. The dynamic member-skill variant is the adopted configuration.")
st.dataframe(variants, width='stretch')

m1, m2, m3 = st.columns(3)
m1.metric("Long-only CAGR", f"{decomp['long_only_cagr']*100:+.1f}%")
m2.metric("Market beta", f"{decomp['beta']:.2f}", help="Fraction of the return that is market exposure")
m3.metric("Annualized alpha", f"{decomp['alpha_annual']*100:+.1f}%",
          help=f"Residual after beta; R^2 {decomp['r_squared']:.2f}")
st.markdown("The long-only headline compounds mainly through market beta near one; the "
            "selection alpha after removing it is close to zero. That is the honest reading "
            "of the double-digit CAGR that vendor trackers advertise.")

with st.expander("Caveats worth keeping in view"):
    for c in caveats:
        st.markdown("- " + c)

st.markdown("---")
st.caption("Built on the quant-equity-research package. Signals are keyed on disclosure "
           "dates to stay free of look-ahead. Not investment advice.")
