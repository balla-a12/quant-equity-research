# Event-to-stock exposure

Code: `src/quant_research/exposure/` · Notebook: `11_event_exposure.ipynb` · Tests: `tests/test_exposure.py`

## Why

Quiver's Political Exposure dashboard (launched December 2026) reads each bill in Congress,
lists the companies it could affect, rates the effect positive, negative or mixed, and shows
a card per company. That view is useful well beyond bills. A congress purchase, an insider
sale, a defense award and a 13F cut can all be read the same way: something happened that
points a stock up or down, and it became public on a known date. This module writes every
Quiver dataset into one table of that shape, so one scorer, one event study and one company
card cover all of them.

## What the Quiver API offers for bills (checked 2026-12-18)

| Source | Gives | Missing |
|---|---|---|
| Connector `get_congress_legislation` | Bill tickers, a one-line reason per ticker in the full HTML summary, latest stage, a date | The dashboard's direction and confidence; stage history; some dates are blank |
| REST `live/legislation` | About 9,900 bills with the tickers that lobbied on them and the dollars | Rows stop at 2025-12-18 although marked uploaded today; link date unknown |
| REST `live/bill_summaries` | CRS summaries with each bill's latest stage and its date, about 10,000 bills since October 2022 | Tickers; earlier stages |
| REST `historical/lobbying`, `live/lobbying` | Each filing's `Specific_Issue` text, which names bills ("H.R. 8800 - NDAA ...") in about a third of filings since 2023 | Direction |

The connector signs in as the user, so plain Python cannot call it. A Claude session that
has the connector saves rows to `data/bills/connector_snapshot.json`, and the pipeline reads
the file. That file holds Quiver's own text, so it is git-ignored (this repository is
public); the copy lives in the owner's private project files and is placed there before a
run. Without it the tagged-bill rows are simply absent. Ticker tags need checking: in S. 4949 Quiver tags `LEA` as Lennar (LEA is Lear) and
`VWS` as Veolia (VWS is Vestas, Copenhagen).

## The table

One row per (event, ticker). Columns and rules are in `schema.py`; the ones that matter:

| column | meaning |
|---|---|
| `direction` $d$ | +1 tailwind, -1 headwind, 0 unknown or no sign |
| `magnitude` $m$ | $\log_{10}(1 + x)$ of the natural unit $x$ (dollars, shares, mentions) |
| `confidence` $c$ | 0..1: a prior per dataset, or label confidence × odds of enactment for bills |
| `event_time`, `known_time` | when it happened, and the first date a trader could know it; `known_time >= event_time` is enforced |

How each dataset fills $d$, $m$ and $c$ is tabled in `adapters.py`. The confidence priors are
starting values, not estimates; notebook 11 measures what each dataset's direction is worth.

### Bills

Bills reach the table through three links:

1. **Named in a lobbying filing** (`bill_stages`). If a company's filing named the bill in the
   365 days before a stage date, the company gets an event on that date. The link is public
   before the event. Congress number is inferred from the filing date minus 30 days, because
   a January filing reports on the previous quarter.
2. **REST bill feed** (`bill_lobbying`). The `live/legislation` lobbyist list, dated at the
   bill's latest action. The link's own date is unknown, which is a mild look-ahead risk.
3. **Quiver AI tags** (`bill_tagged`). Tickers and reasons from the connector, with direction
   labels in `data/bills/labels.csv`.

Each bill row is weighted by the rough odds that a bill at that stage becomes law
(`bills.STAGE_ODDS`): introduced 3%, committee action 8%, reported 20%, passed one chamber
35%, passed both 90%, law 100%. These are rounded from GovTrack's historical statistics
(https://www.govtrack.us/congress/bills/statistics) and should be refit from stored stage
histories once there are enough.

### Labeling bill directions

For each (bill, ticker) pair, read Quiver's one-line reason and the bill summary, then write
a row to `data/bills/labels.csv`:

- `direction`: +1 if the bill as written helps the company's earnings or market position,
  -1 if it hurts, 0 if mixed or unclear.
- `confidence`: 0.8 when the company is named or directly targeted, 0.4-0.6 when it sells
  into the affected market, 0.2 or less for indirect links. A wrong tag gets direction 0,
  confidence 0 and a note saying why.
- `labeled_by`: the person, or the model id and "seed"/prompt version.

The seed file has 16 labels on three bills. It is too small to test; it exists so the format,
the parser and the company card can be checked end to end.

## Scores

Net exposure of ticker $i$ on date $t$, over rows with $k_e \le t$ in the last 180 days:

$$ E_{i,t} = \sum_{e} d_e\, c_e\, m_e\, 2^{-(t - k_e)/h}, \qquad h = 30 \text{ days} $$

**Worked example.** On 2026-12-18, LMT has (a) a $10M Defense award posted 2026-12-17
($d=1$, $c=0.5$, $m=\log_{10}(10^7+1)\approx 7.0$, age 1 day) and (b) a congress sale of
$15,001-$50,000 disclosed 2026-11-18 ($d=-1$, $c=0.5$, $m=\log_{10}(32{,}501)\approx 4.51$,
age 30 days):

$$ E = 1(0.5)(7.0)(2^{-1/30}) - 1(0.5)(4.51)(2^{-30/30}) = 3.42 - 1.13 = 2.29 $$

**Balancing.** 13F changes run to millions of rows and bill stages to thousands, so the raw
sum is dominated by the busiest feed. By default each dataset's sum is divided by its
cross-sectional standard deviation on that date before the datasets are added
(`net`); `net_raw` keeps the plain sum.

`company_card` gives the per-dataset positive/negative/neutral split and the top events with
their rationale; `sector_rollup` averages net exposure by sector.

## Event study

For each event, entry is the close of the first trading day after `known_time`, and the
market-adjusted return over $h$ days is

$$ AR_{i,h} = \frac{P_{i,s+h}}{P_{i,s}} - \frac{P_{SPY,s+h}}{P_{SPY,s}} $$

(MacKinlay, "Event Studies in Economics and Finance", *Journal of Economic Literature*,
1997). Directional events are scored as $d \cdot AR$. Same-day rows for one ticker and
dataset are collapsed, then results are averaged per event date and the t-statistic is taken
across dates, since events on one day share news. Because a name that beat SPY all period would make every buy look right and every sell look
wrong, results are also shown after subtracting each ticker's average AR over the sample
(`adj_mean`, `adj_t`; mean-adjusted returns in MacKinlay's terms), and grades use the
adjusted t. Direction-0 events are compared on size:
mean $|AR|$ after the event divided by the same names' usual mean $|AR|$ (`abs_ratio`).

## First results (notebook 11, run 2026-12-18)

Universe: today's S&P 500 plus the 150 names Congress bought most (521). Sample from 2021
(contracts from October 2022, bill summaries from November 2022). Grades on drift-adjusted t
at 21 days, notebook 10's scale.

| Dataset / event | Events | Event dates | Signed AR, 21d | Drift-adj. | Adj. t | Grade |
|---|---|---|---|---|---|---|
| Congress purchase | 10,873 | 917 | +0.50% | +0.25% | 1.29 | B |
| Congress sale | 11,048 | 952 | -0.12% | -0.01% | -0.06 | D |
| Insider purchase | 3,344 | 1,350 | +0.51% | -0.03% | -0.11 | D |
| Insider sale | 30,073 | 1,543 | -0.50% | +0.10% | 0.76 | C |
| 13F added / cut | 95,990 / 87,141 | ~1,100 | +0.06% / +0.06% | -0.03% / +0.03% | -0.31 / 0.21 | D / C |
| Off-exchange DPI high / low | 22,041 / 26,153 | 1,244 | +0.13% / -0.12% | -0.03% / +0.04% | -0.36 / 0.47 | D / C |
| Contract award | 11,713 | 595 | -0.03% | -0.06% | -0.40 | D |

The raw signed numbers looked better (insider sales -0.50%, t -3.75; congress buys +0.50%,
t 2.61). Most of that was names that beat or lagged SPY all period, which the drift
adjustment removes.

Bills: after a stage change, stocks whose lobbying filings named the bill moved *less* than
their usual 21-day amount (ratio 0.83 overall; 0.83 for passed one chamber, 0.99 for law,
1.27 for passed both on only 13 events). Lobbying filings themselves (1.13) and WallStreetBets
spikes (1.21) come before somewhat bigger moves, with no direction.

Net exposure (weekly IC, 273 dates): all datasets t 1.06 at 5 days, 0.82 at 21, -0.29 at 63;
without congress and insider t 1.27 / 1.39 / -0.07; congress and insider alone negative.

Reading: as with notebooks 06-10, the alternative data is marginal as standalone alpha. The
table's value is the dashboard-style view (what touched this stock, with reasons) and a single
harness for testing any new event feed, including bill labels once there are enough.

## Known failure modes

- **Tags made after the fact.** Quiver's AI tags and our labels are written today about bills
  from months ago. The label step reads bill text and Quiver's reason only, never prices, but
  the choice of which bills Quiver tagged could still reflect later news.
- **Latest stage only.** `live/bill_summaries` keeps one row per bill, so a bill that was
  reported and later passed appears only as passed. Stage histories need congress.gov's API
  (free key; the cloud environment blocks `api.congress.gov` today, Colab does not).
- **Lobbying text parsing.** "S. 12" style references are matched by pattern, and the Congress
  is inferred from the date. A filing that names an old bill number from a prior Congress
  links to the wrong bill.
- **Stale REST bill feed.** `live/legislation` stopped at 2025-12-18.
- **Contract dates.** `historical/govcontractsall` carries `Date` (when Quiver posted the
  action) and `action_date` (often the parent award's start, years earlier). The table keys
  on `Date`.
- **Shell bills.** The Senate sometimes passes a House bill number with entirely new text.
  H.R. 6703 was lobbied on as the "Lower Health Care Premiums for All Americans Act" and
  passed the Senate in December 2026 as the "America the Beautiful Act". A lobbying link made
  on the old text then points at an unrelated stage event.
- **Dead or broken feeds.** `live/patentmomentum` returns only zeros and stops at
  2022-01-01, so the patents adapter produces no events. One 13F row shows a fund cutting
  82.9 billion shares; the log scale limits the damage but the row is wrong. WallStreetBets
  stops in February 2025, as notebook 09 found.
- **Survivorship.** The universe is today's S&P 500 plus congress names.

## Design choices

| Date | Choice | Alternatives | Why |
|---|---|---|---|
| 2026-12-18 | One long table for all datasets, not one wide panel per date | Extend the per-dataset signals in `signals/` | Event studies and company cards need per-event rows with dates and reasons; the signals stay as they are and the table sits beside them |
| 2026-12-18 | Magnitude on a log10 scale | Raw dollars; cross-sectional ranks | Dollars span 10^3 to 10^10; ranks lose meaning across datasets |
| 2026-12-18 | Our own direction labels for bills | Wait for Quiver to expose its ratings | The ratings are not in the API; own labels can be audited and redone |
| 2026-12-18 | Link bills to companies through lobbying filings that name them | Only Quiver's AI tags | Lobbying links are dated before the event and reachable from plain Python |
| 2026-12-18 | Entry the trading day after `known_time` | Same-day close | Disclosures often post after the close |
| 2026-12-18 | Balance datasets by cross-sectional scale before summing | Raw sum; fixed weights per dataset | 13F volume swamped every other feed in the first run; fixed weights would need evidence we do not have yet |
| 2026-12-18 | Grade on drift-adjusted t | Raw signed t | The first run credited insider and congress buys partly to names that beat SPY all period |
