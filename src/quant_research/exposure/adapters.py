"""One adapter per Quiver dataset, each mapping a normalized frame onto the exposure schema.

Inputs are the frames ``QuiverClient`` already returns (``congress_trades``,
``insider_trades``, ``gov_contracts``, ``lobbying``, ``inst_13f_changes``,
``off_exchange``, ``patent_momentum``, ``wsb_mentions``), plus the raw bill frames
(``legislation``, ``bill_summaries``) and saved connector records for tagged bills.

Direction, magnitude and confidence per dataset
-----------------------------------------------
=================  ==========================  ======================  ===================
dataset            direction                   magnitude               confidence prior
=================  ==========================  ======================  ===================
congress           +1 purchase, -1 sale        log10(1 + midpoint $)   0.5
insider            +1 open-market P, -1 S      log10(1 + $ value)      role weight x 0.8
                                                                        (P), x 0.4 (S)
gov_contracts      +1 award                    log10(1 + $ obligated)  0.5
lobbying           0 (spend has no sign)       log10(1 + $ reported)   0.2
inst_13f           sign(share change)          log10(1 + |change|)     0.3
off_exchange       sign(DPI z-score) when      |z|                     0.2
                   |z| >= 2 vs trailing 20 d
patents            sign(momentum change)       log10(1 + |change|)     0.2
wsb                0 (attention spike)         log10(1 + mentions)     0.1
bill_lobbying      0 (lobbying has no side)    log10(1 + $ lobbied)    odds of enactment
                   (two links: bills named in
                   lobbying filings, and the
                   REST bill feed)
bill_tagged        label (+1 / 0 / -1)         1 per tag               label conf x odds
=================  ==========================  ======================  ===================

The priors are starting values, not estimates. The event study in notebook 11 measures
how much each dataset's direction is actually worth, and those results should replace
them.

Point in time
-------------
``known_time`` is the public date: disclosure for congress trades, filing for Form 4
and 13F, filing for lobbying, the award date Quiver posts for contracts, the day after the
trading day for daily feeds (off-exchange, WSB), and the day after a bill action (congress.gov
posts actions with a short lag). ``KNOWN_LAG_DAYS`` holds those lags so they can be
changed in one place.

Insider role weights follow ``signals.insider.role_weight`` (C-suite 1.0, other officer
0.7, director 0.5, other 0.25). Purchases are trusted more than sales because sales are
often for liquidity or diversification (Lakonishok and Lee, "Are Insider Trades
Informative?", Review of Financial Studies, 2001).
"""
import numpy as np
import pandas as pd

from . import bills as B
from .schema import coerce, empty, event_id, log_magnitude, validate
from ..signals.insider import role_weight

KNOWN_LAG_DAYS = {"off_exchange": 1, "wsb": 1, "bill_lobbying": 1, "bill_tagged": 1}

PRIORS = {"congress": 0.5, "gov_contracts": 0.5, "lobbying": 0.2, "inst_13f": 0.3,
          "off_exchange": 0.2, "patents": 0.2, "wsb": 0.1}


def _frame(dataset, df, *, event_type, direction, magnitude, confidence, rationale,
           event_time, known_time, id_parts, source_url=""):
    """Assemble schema rows; clip event_time to known_time where a feed reports a later
    trade date than its disclosure (a data error that would otherwise fail validation)."""
    if df.empty:
        return empty()
    et = pd.to_datetime(event_time, errors="coerce")
    kt = pd.to_datetime(known_time, errors="coerce")
    et = et.where(et.isna() | kt.isna() | (et <= kt), kt)
    out = pd.DataFrame({
        "event_id": [event_id(dataset, *p) for p in zip(*id_parts)],
        "dataset": dataset, "event_type": event_type, "ticker": df["ticker"].values,
        "direction": direction, "magnitude": magnitude, "confidence": confidence,
        "rationale": rationale, "event_time": et.values, "known_time": kt.values,
        "source_url": source_url,
    })
    out = coerce(out).dropna(subset=["event_time", "known_time"])
    out = out[out.ticker.str.match(r"^[A-Z][A-Z0-9\.]{0,6}$")]
    return out.drop_duplicates("event_id").reset_index(drop=True)


def congress(trades):
    df = trades[trades.transaction_type.str.startswith(("Purchase", "Sale"))].copy()
    sign = np.where(df.transaction_type.str.startswith("Purchase"), 1.0, -1.0)
    mid = (df.amount_min.astype(float) + df.amount_max.astype(float)) / 2
    kt = df.report_date.fillna(df.transaction_date)
    return _frame("congress", df,
                  event_type=np.where(sign > 0, "purchase", "sale"), direction=sign,
                  magnitude=log_magnitude(mid).values, confidence=PRIORS["congress"],
                  rationale=(df.representative.astype(str) + " " + df.transaction_type.str.lower()
                             + " $" + df.amount_min.astype(int).astype(str) + "-"
                             + df.amount_max.astype(int).astype(str)).values,
                  event_time=df.transaction_date.values, known_time=kt.values,
                  id_parts=[df.ticker, df.representative, df.transaction_date, df.report_date,
                            df.transaction_type, df.amount_min])


def insider(insiders):
    df = insiders[insiders.code.isin(["P", "S"])].copy()
    sign = np.where(df.code == "P", 1.0, -1.0)
    role = np.array([role_weight(t, o, d) for t, o, d in
                     zip(df.title, df.is_officer, df.is_director)], dtype=float)
    conf = np.where(sign > 0, role * 0.8, role * 0.4)
    return _frame("insider", df,
                  event_type=np.where(sign > 0, "purchase", "sale"), direction=sign,
                  magnitude=log_magnitude(df.value).values, confidence=conf,
                  rationale=(df.insider_name.astype(str) + " (" + df.title.fillna("").astype(str)
                             + ") " + np.where(sign > 0, "bought", "sold") + " $"
                             + df.value.round(0).astype(int).astype(str)).values,
                  event_time=df.transaction_date.values, known_time=df.file_date.values,
                  id_parts=[df.ticker, df.insider_name, df.transaction_date, df.code,
                            df.shares, df.price_per_share])


def gov_contracts(contracts):
    df = contracts.copy()
    return _frame("gov_contracts", df, event_type="award", direction=1.0,
                  magnitude=log_magnitude(df.amount).values, confidence=PRIORS["gov_contracts"],
                  rationale=(df.agency.astype(str) + " award $"
                             + df.amount.round(0).astype(int).astype(str)).values,
                  event_time=df.award_date.values, known_time=df.award_date.values,
                  id_parts=[df.ticker, df.award_date, df.amount, df.agency])


def lobbying(filings):
    df = filings.copy()
    return _frame("lobbying", df, event_type="filing", direction=0.0,
                  magnitude=log_magnitude(df.amount).values, confidence=PRIORS["lobbying"],
                  rationale=("Lobbying $" + df.amount.round(0).astype(int).astype(str) + ": "
                             + df.issue.astype(str).str.replace(r"\s+", " ", regex=True)
                             .str.slice(0, 120)).values,
                  event_time=df.filing_date.values, known_time=df.filing_date.values,
                  id_parts=[df.ticker, df.filing_date, df.amount, df.client])


def inst_13f(changes):
    df = changes[changes.change != 0].copy()
    sign = np.sign(df.change.astype(float))
    return _frame("inst_13f", df, event_type=np.where(sign > 0, "added", "cut"),
                  direction=sign.values, magnitude=log_magnitude(df.change).values,
                  confidence=PRIORS["inst_13f"],
                  rationale=(df.fund.astype(str) + np.where(sign > 0, " added ", " cut ")
                             + df.change.abs().round(0).astype(int).astype(str) + " sh").values,
                  event_time=df.report_period.fillna(df.file_date).values,
                  known_time=df.file_date.values,
                  id_parts=[df.ticker, df.fund, df.report_period, df.file_date, df.change])


def _zscore_events(df, value, window, threshold, min_periods=10):
    """Rows where ``value`` sits ``threshold`` trailing standard deviations from its
    trailing mean (both over the previous ``window`` observations, excluding today)."""
    df = df.sort_values(["ticker", "date"]).copy()
    g = df.groupby("ticker")[value]
    mu = g.transform(lambda s: s.shift(1).rolling(window, min_periods=min_periods).mean())
    sd = g.transform(lambda s: s.shift(1).rolling(window, min_periods=min_periods).std())
    df["z"] = (df[value] - mu) / sd.replace(0, np.nan)
    return df[df.z.abs() >= threshold]


def off_exchange(oe, window=20, threshold=2.0):
    """DPI extremes. Quiver reads a high off-exchange short ratio (DPI) as buying
    pressure, because market makers sell short to fill client buys; so +z is +1."""
    df = _zscore_events(oe.dropna(subset=["dpi"]), "dpi", window, threshold)
    sign = np.sign(df.z)
    kt = df.date + pd.Timedelta(days=KNOWN_LAG_DAYS["off_exchange"])
    return _frame("off_exchange", df, event_type=np.where(sign > 0, "dpi_high", "dpi_low"),
                  direction=sign.values, magnitude=df.z.abs().values,
                  confidence=PRIORS["off_exchange"],
                  rationale=("DPI " + df.dpi.round(3).astype(str) + " (z "
                             + df.z.round(1).astype(str) + ")").values,
                  event_time=df.date.values, known_time=kt.values,
                  id_parts=[df.ticker, df.date])


def patents(momentum):
    df = momentum.sort_values(["ticker", "date"]).copy()
    df["chg"] = df.groupby("ticker").momentum.diff()
    df = df[df.chg.fillna(0) != 0]
    sign = np.sign(df.chg)
    return _frame("patents", df, event_type=np.where(sign > 0, "momentum_up", "momentum_down"),
                  direction=sign.values, magnitude=log_magnitude(df.chg).values,
                  confidence=PRIORS["patents"],
                  rationale=("Patent momentum " + df.momentum.round(2).astype(str) + " ("
                             + df.chg.round(2).astype(str) + ")").values,
                  event_time=df.date.values, known_time=df.date.values,
                  id_parts=[df.ticker, df.date])


def wsb(mentions, window=30, ratio=3.0, min_mentions=10):
    """Attention spikes: mentions at least ``ratio`` times the trailing mean."""
    df = mentions.sort_values(["ticker", "date"]).copy()
    base = df.groupby("ticker").mentions.transform(
        lambda s: s.shift(1).rolling(window, min_periods=5).mean())
    df = df[(df.mentions >= min_mentions) & (df.mentions >= ratio * base)]
    kt = df.date + pd.Timedelta(days=KNOWN_LAG_DAYS["wsb"])
    return _frame("wsb", df, event_type="attention_spike", direction=0.0,
                  magnitude=log_magnitude(df.mentions).values, confidence=PRIORS["wsb"],
                  rationale=("WSB mentions " + df.mentions.astype(int).astype(str)).values,
                  event_time=df.date.values, known_time=kt.values,
                  id_parts=[df.ticker, df.date])


def _latest_stage(links, stages):
    """Attach each bill's latest known stage: the bill summary's when it is newer than the
    lobbying feed's action, else the lobbying feed's."""
    if stages is None or stages.empty:
        return links.rename(columns={"action_date": "stage_date"})
    m = links.merge(stages[["bill_key", "stage", "stage_date", "action"]], on="bill_key",
                    how="left", suffixes=("", "_s"))
    newer = m.stage_date.notna() & (m.action_date.isna() | (m.stage_date > m.action_date))
    m["stage"] = np.where(newer, m.stage_s, m.stage)
    m["action"] = np.where(newer, m.action_s, m.action)
    m["stage_date"] = np.where(newer, m.stage_date, m.action_date)
    m["stage_date"] = pd.to_datetime(m.stage_date)
    return m.drop(columns=["stage_s", "action_s", "action_date"])


def bill_lobbying(legislation, summaries=None):
    """Bills linked to the companies that lobbied on them; one row per bill and ticker,
    dated at the bill's latest stage."""
    links = B.lobbying_links(legislation)
    if links.empty:
        return empty()
    stages = B.summary_stages(summaries) if summaries is not None else None
    df = _latest_stage(links, stages).dropna(subset=["stage_date"])
    odds = df.stage.map(B.STAGE_ODDS).fillna(B.STAGE_ODDS["other"])
    kt = df.stage_date + pd.Timedelta(days=KNOWN_LAG_DAYS["bill_lobbying"])
    return _frame("bill_lobbying", df, event_type=df.stage.values, direction=0.0,
                  magnitude=log_magnitude(df.lobbying_amount).values, confidence=odds.values,
                  rationale=(df.bill_id.astype(str) + " " + df.title.astype(str).str.slice(0, 80)
                             + " [" + df.stage + "]; lobbied $"
                             + df.lobbying_amount.round(0).astype(int).astype(str)).values,
                  event_time=df.stage_date.values, known_time=kt.values,
                  id_parts=[df.bill_key, df.ticker, df.stage, df.stage_date, ["rest"] * len(df)],
                  source_url=df.page_link.values)


def bill_stages(lobbying_filings, summaries, window_days=365, min_stage="introduced"):
    """Bill stage events for the companies that lobbied on the bill beforehand.

    A company is linked to a bill when one of its lobbying filings names the bill in its
    specific-issue text (``bills.lobbying_text_links``) and that filing was made within
    ``window_days`` before the stage date. The link is therefore public before the event,
    unlike the REST ``live/legislation`` link whose own date is unknown. Each bill
    contributes one event per linked ticker, dated at the stage in its latest CRS summary.
    """
    links = B.lobbying_text_links(lobbying_filings)
    stages = B.summary_stages(summaries) if summaries is not None else pd.DataFrame()
    if links.empty or stages.empty:
        return empty()
    order = list(B.STAGES)
    stages = stages[stages.stage.map(order.index) >= order.index(min_stage)]
    m = links.merge(stages[["bill_key", "stage", "stage_date", "title", "action"]], on="bill_key")
    m = m[(m.filing_date <= m.stage_date)
          & (m.filing_date > m.stage_date - pd.Timedelta(days=window_days))]
    if m.empty:
        return empty()
    m = (m.groupby(["bill_key", "ticker", "stage", "stage_date", "title"], as_index=False)
         .agg(amount=("amount", "sum"), n_filings=("filing_date", "size")))
    odds = m.stage.map(B.STAGE_ODDS).fillna(B.STAGE_ODDS["other"])
    kt = m.stage_date + pd.Timedelta(days=KNOWN_LAG_DAYS["bill_lobbying"])
    return _frame("bill_lobbying", m, event_type=m.stage.values, direction=0.0,
                  magnitude=log_magnitude(m.amount).values, confidence=odds.values,
                  rationale=(m.bill_key + " " + m.title.astype(str).str.slice(0, 80) + " ["
                             + m.stage + "]; named in " + m.n_filings.astype(str)
                             + " lobbying filing(s) in the prior year").values,
                  event_time=m.stage_date.values, known_time=kt.values,
                  id_parts=[m.bill_key, m.ticker, m.stage, m.stage_date, ["text"] * len(m)])


def bill_tagged(connector_rows, labels=None, summaries=None):
    """Quiver's AI-tagged bill/ticker pairs with this project's direction labels.

    Unlabeled pairs get direction 0. Pairs whose bill has no stage date (the connector
    leaves some blank and no summary fills it) are dropped, and the count is kept in
    ``attrs["dropped_undated"]``.
    """
    tags = B.tagged_links(connector_rows)
    if tags.empty:
        return empty()
    if summaries is not None and not summaries.empty:
        st = B.summary_stages(summaries)
        tags = tags.merge(st[["bill_key", "stage", "stage_date"]], on="bill_key", how="left",
                          suffixes=("", "_s"))
        newer = tags.stage_date_s.notna() & (tags.stage_date.isna()
                                            | (tags.stage_date_s > tags.stage_date))
        tags["stage"] = np.where(newer, tags.stage_s, tags.stage)
        tags["stage_date"] = pd.to_datetime(np.where(newer, tags.stage_date_s, tags.stage_date))
    undated = int(tags.stage_date.isna().sum())
    tags = tags.dropna(subset=["stage_date"])
    lab = labels if labels is not None else pd.DataFrame(columns=B.LABEL_COLUMNS)
    tags = tags.merge(lab[["bill_key", "ticker", "direction", "confidence", "rationale"]],
                      on=["bill_key", "ticker"], how="left")
    odds = tags.stage.map(B.STAGE_ODDS).fillna(B.STAGE_ODDS["other"])
    conf = tags.confidence.fillna(0.0).astype(float).clip(0, 1) * odds
    why = tags.rationale.where(tags.rationale.notna() & (tags.rationale != ""), tags.reason)
    kt = tags.stage_date + pd.Timedelta(days=KNOWN_LAG_DAYS["bill_tagged"])
    out = _frame("bill_tagged", tags, event_type=tags.stage.values,
                 direction=tags.direction.fillna(0.0).astype(float).values,
                 magnitude=1.0, confidence=conf.values,
                 rationale=(tags.title.astype(str).str.slice(0, 80) + " [" + tags.stage + "]: "
                            + why.fillna("").astype(str)).values,
                 event_time=tags.stage_date.values, known_time=kt.values,
                 id_parts=[tags.bill_key, tags.ticker, tags.stage, tags.stage_date])
    out.attrs["dropped_undated"] = undated
    return out


ADAPTERS = {"congress": congress, "insider": insider, "gov_contracts": gov_contracts,
            "lobbying": lobbying, "inst_13f": inst_13f, "off_exchange": off_exchange,
            "patents": patents, "wsb": wsb}


def build(frames, legislation=None, summaries=None, connector_rows=None, labels=None):
    """Run every adapter whose input is present and return one validated exposure table.

    ``frames`` maps dataset name (keys of ``ADAPTERS``) to the normalized client frame.
    Missing datasets are skipped, so a partial pull still builds.
    """
    parts = [ADAPTERS[k](v) for k, v in frames.items() if k in ADAPTERS and v is not None]
    if legislation is not None:
        parts.append(bill_lobbying(legislation, summaries))
    if summaries is not None and frames.get("lobbying") is not None:
        parts.append(bill_stages(frames["lobbying"], summaries))
    if connector_rows:
        parts.append(bill_tagged(connector_rows, labels, summaries))
    parts = [p for p in parts if len(p)]
    if not parts:
        return empty()
    return validate(pd.concat(parts, ignore_index=True))
