# Quant Equity Research: Alternative-Data Conviction Signals

A research pipeline that builds equity-conviction signals from congressional trades, insider purchases, 13F institutional changes, lobbying activity, off-exchange volume, WallStreetBets attention, and patent momentum, measures their edge with a look-ahead-free backtest, and surfaces the results in a deployable dashboard.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://quant-equity-research-n3yujymrsmhf5cuiu2dark.streamlit.app/)
[![tests](https://github.com/balla-a12/quant-equity-research/actions/workflows/tests.yml/badge.svg)](https://github.com/balla-a12/quant-equity-research/actions/workflows/tests.yml)

**[Live dashboard](https://quant-equity-research-n3yujymrsmhf5cuiu2dark.streamlit.app/)** — opens on bundled mock data, so a reviewer can explore it with no setup or key.

**Stack:** Python · pandas · numpy · scipy · plotly · yfinance · quiverquant · Streamlit

---

## Key Findings

This project tests whether the alternative-data signals behind popular congressional-tracking strategies hold up once market exposure and disclosure timing are accounted for.

- The long-only conviction portfolio's $+10.8\%$ CAGR decomposes to $\beta = 0.91$ ($R^2 = 0.80$) with annualized $\alpha \approx -0.2\%$, attributing the headline return to market exposure while selection $\alpha$ lands near zero.
- A walk-forward, empirical-Bayes member-skill weighting lifts the congressional signal's information coefficient from $0.014$ to $0.017$ (positive in $59\%$ of periods), isolating a small real effect in specific members' trades.
- The government-contracts component measured anti-predictive over the window ($\text{IC} = -0.21$), a result the pipeline surfaces and reweights around.
- Every signal keys on the public disclosure date, keeping the backtest free of look-ahead; the $45$-day disclosure lag caps the achievable short-horizon edge.

- Adding Quiver's Trader-tier datasets (notebook `09`) did not beat congress alone. On the congress universe, insider purchases ($\text{IC} = -0.007$ at 21 days) and 13F changes ($-0.006$) ran slightly negative, the coverage-adjusted blend of everything scored $\text{IC} = -0.019$ ($t = -1.26$), and the WallStreetBets surge strategy showed no edge at 1–21 day holds before its feed stopped in February 2025. The live blend stays congress-led until a Trader-tier weighting beats it out of sample with $t \geq 1$.

- Notebook `10` puts every alternative-data signal on one scorecard beside classic public signals (12-1 momentum, relative strength vs SPY, earnings-day reactions) on the same 517 stocks and 360 weekly rebalances from 2020. Congress grades C: its top fifth earns a Fama-French five-factor plus momentum $\alpha$ of $5.2\%$ a year ($t = 1.98$), but its 21-day IC of $0.011$ ($t = 0.94$) shrinks to $t = 0.44$ once momentum, relative strength and earnings reactions are controlled for, so most of what it knows the classic signals already know. Insider purchases grade D ($\text{IC} = -0.007$, $t = -0.33$). Among the classic signals, 12-1 momentum has the strongest factor-adjusted $\alpha$ ($7.2\%$, $t = 2.93$) and grades C. Results are in `config/scorecard.json`; all figures are before costs.

- On their own universe of 200 small names insiders actually bought in 2022, Form 4 purchases still show a flat rank IC ($t = 0.15$ to $0.29$ at 5 to 63 days). Clusters of two or more buyers and C-suite buyers average higher 21-day returns ($+3.1\%$ vs $+1.3\%$), in line with the literature, but those windows overlap and carry no t-statistic, so they stand as hypotheses. The top-decile backtest's $47.6\%$ CAGR is not credible: 71 of the 200 names could not be priced, so it sees survivors only.

- Notebook `11` writes every dataset into one event-to-stock table (4.8 million events on 521 names, 2021 to December 2026), in the spirit of Quiver's bill-exposure dashboard. After removing each name's own drift against SPY, no dataset's direction clears $t = 3$ at 21 days. Congress purchases come closest ($+0.25\%$, $t = 1.29$); insider purchases, 13F changes, off-exchange extremes and contract awards are flat. Stocks did not move more than usual when a bill they lobbied on advanced (absolute-move ratio $0.83$ at 21 days). A dataset-balanced net exposure score ranks stocks weakly (IC $t = 1.06$ at 5 days, $0.82$ at 21).

**Takeaway:** the signals are marginal as standalone alpha, so the repository's value is a rigorous, look-ahead-free testbed paired with a monitoring dashboard that presents each ranking alongside the evidence that earned it.

---

## What this project answers

Vendors and copytrading products advertise congressional-tracking strategies with headline CAGRs above $30\%$. This repository asks a sharper question: once market exposure and disclosure timing are handled honestly, how much of that return is selection skill? The pipeline ingests four [Quiver Quantitative](https://www.quiverquant.com/) datasets, scores each into a $0$–$100$ conviction measure, blends them, and evaluates the blend on a walk-forward basis.

## Headline findings

- The long-only conviction portfolio returned $+10.8\%$ CAGR over 2022 onward. A regression on the benchmark attributes it to $\beta = 0.91$ (with $R^2 = 0.80$) and an annualized $\alpha \approx -0.2\%$, so the double-digit return reflects market exposure with selection alpha near zero.
- The congressional signal carries a modest, real cross-sectional edge. A dynamic, walk-forward member-skill weighting raises its information coefficient from $0.014$ to $0.017$, positive in $59\%$ of periods.
- Every signal is keyed on the public disclosure date, so the backtest stays free of look-ahead. Congressional trades surface up to $45$ days after execution, which caps the achievable short-horizon edge and shows up directly in the results.
- The government-contracts signal ran anti-predictive over the test window ($\text{IC} = -0.21$). The repository surfaces that finding and reweights around it rather than burying it.

## How it works

### Signals

Each dataset becomes a cross-sectional $0$–$100$ score.

- **Congressional trades** — clustered member purchases, weighted by trade size relative to the member's net worth and by committee-sector alignment.
- **Government contracts** — award value, acceleration, and agency breadth.
- **Lobbying** — spend, acceleration, and issue breadth.
- **Off-exchange volume** — dark-pool short ratio and footprint, used as a present-day confirming signal.

Quiver's Trader tier adds four more (notebook `09`):

- **Insider purchases (Form 4)** — open-market buys only, keyed on the filing date: cluster breadth (distinct insiders), role (C-suite above director), conviction (shares bought relative to the stake held after), and dollar value. Insider selling is ignored, since it is mostly diversification and tax driven.
- **13F changes** — breadth of funds adding against trimming, new positions, and net shares, keyed on the filing date.
- **WallStreetBets attention** — the jump in this week's mention rate against the prior month's, plus the level. Scored both as a small composite input and as its own 1–5 day strategy.
- **Patent momentum** — innovation-intensity level and its 90-day change.

The v1 composite (notebooks `06`–`08`) is a weighted sum where an absent signal scores zero, which `06` showed dilutes selective signals. The Trader-tier composite is **coverage-adjusted**: a weighted mean over the signals that cover each name, times $c^{1/2}$ for covered weight $c$, so breadth still earns a bonus without drowning a strong single reading. Government contracts stay out of the blend after their negative IC and appear as context.

### Backtest

The engine measures a signal three complementary ways.

- An **event study** reporting the information coefficient and quintile spreads across overlapping weekly rebalances.
- A **market-neutral long-short** curve that isolates $\alpha$ by stripping market $\beta$.
- A **long-only top-quintile** curve with a $\beta / \alpha$ decomposition against an equal-weight benchmark.

Forward returns key on disclosure dates, and the equity curves use non-overlapping holds so the tradeable numbers reflect capital that could actually be deployed.

### Weighting the blend out of sample

Notebook `09` measures each signal's IC with an overlap-adjusted t-statistic (effective sample $n \times 5/h$ for weekly rebalances and an $h$-day hold), fits evidence weights on the first half of the sample with 50/50 shrinkage toward a literature prior, and compares both weightings on the untouched second half. The winner is written to `config/composite_weights.json`, which the dashboard reads; with no file it falls back to the prior.

### Dynamic member-skill weighting

Each member's realized edge is estimated from the excess forward return of their matured buys, then shrunk toward zero with an empirical-Bayes weight $n / (n + k)$ so a thin record earns little influence. The estimate is re-fit at every rebalance date using only trades whose holding window has already closed, which keeps the walk-forward evaluation honest.

## Repository layout

```
src/quant_research/     installable package: ingestion, enrichment, signals (Quiver + classic benchmarks), backtest (engine, IC harness, factor adjustment), member_skill
config/                 composite_weights.json (09), scorecard.json (10), exposure_scorecard.json (11)
data/bills/labels.csv   direction labels for bill/ticker pairs (our own; Quiver's raw text is not committed)
.github/workflows/      tests on every push and pull request, mock data only
dashboard/              Streamlit app: app.py, panels.py, requirements.txt
reference_data/         member net-worth reference table
tests/                  unit tests for ingestion, signals, the backtest engine and harness, and the dashboard data layer
01-11 notebooks         the research narrative, from signal construction to the exposure table
docs/exposure.md        the event-to-stock exposure table: schema, bill links, math, failure modes
```

| Notebook | Focus |
| --- | --- |
| `01` | Signal construction and the enrichment layer |
| `02` | Backtest engine and the congressional signal |
| `03`-`05` | Government-contract, lobbying, and off-exchange signals |
| `06` | Composite scorer and the honest backtest |
| `07` | Optimizations: score-ranked universe, $\beta/\alpha$ split, high-conviction and dynamic member-skill congress |
| `08` | Conviction dashboard |
| `09` | Trader-tier signals: per-signal IC, WSB short-horizon strategy, coverage-adjusted blend, out-of-sample weights |
| `10` | One scorecard: alternative data against classic signals, information beyond them, and factor-adjusted alphas |
| `11` | Event-to-stock exposure: every dataset in one event table, signed event study by dataset, bill stage changes for lobbying companies, net exposure IC, company card |

## Dashboard

A Streamlit app that shows today's coverage-adjusted composite ranking with its per-signal breakdown, a WallStreetBets surge panel for the short-horizon strategy, the trending names in each dataset, the member-skill leaderboard, and the validated backtest evidence with its caveats attached. It runs on bundled mock data with no key, and a Quiver token switches it to live.

```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

To deploy on Streamlit Community Cloud, point a new app at this repository with `dashboard/app.py` as the entry point, then add `QUIVER_API_KEY` under Secrets for live data.

## Getting started

```bash
git clone https://github.com/<user>/quant-equity-research.git
cd quant-equity-research
pip install -e .
```

The package runs in mock mode with no credentials, so every notebook and the dashboard work out of the box. For live data, store a Quiver token and reference it through Colab Secrets or the `QUIVER_API_KEY` environment variable.

## Data source

[Quiver Quantitative](https://www.quiverquant.com/) alternative-data API. The Hobbyist tier covers congressional trading, government contracts, lobbying, and off-exchange short volume; the Trader tier adds Form 4 insider filings, 13F changes, WallStreetBets mentions, and patent momentum. The live Form 4 feed contains some transaction dates years after their filing dates, so the client drops rows whose filing lag is negative or above a year, and notebook `09` reports how many.

Classic benchmarks use free public data: daily prices and earnings dates from yfinance, and factor returns from [Kenneth French's data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). Raw Quiver data is not committed to this repository; the notebooks pull it with the reader's own key and publish only derived statistics.

## Limitations and honest framing

As standalone systematic alpha, the signals are marginal: information coefficients near $0.01$–$0.02$, positive just over half the time, with a long-short Sharpe below $1$ before costs. The value here is a transparent monitoring and idea-generation tool with the evidence attached, backed by a research process that measured weak and negative signals honestly — including one component that ran backwards — and reweighted on the evidence. The dashboard is best read as a calibrated watchlist that shows where to look.

## Future work

- Retest the insider-native universe with delisted names priced from a survivorship-free source, and put t-statistics on the cluster and C-suite splits.
- Cost-adjust the WSB surge strategy with realistic spreads for small, volatile names.
- Extend the dynamic member-skill model with a characteristic-based learner for members with thin records.
- Condition the event study on political and market regimes.

---

*Built as a portfolio project for the WorldQuant University MScFE program. Not investment advice.*
