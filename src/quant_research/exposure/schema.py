"""The shared event-to-ticker exposure schema.

Every Quiver dataset says something different (a member bought, an insider sold, a bill
advanced, an agency paid), but each one can be written as the same sentence: *on this
date, this event touched this ticker, in this direction, by this much, and we trust the
reading this much.* Putting every dataset into that one shape lets a single scorer, a
single event study and a single "company card" work across all of them, the way Quiver's
Political Exposure dashboard does for bills.

Columns
-------
event_id     str    stable id: dataset + source key, so re-ingesting never duplicates
dataset      str    source dataset, one of ``DATASETS``
event_type   str    what happened, e.g. ``purchase``, ``award``, ``passed``
ticker       str    upper-case symbol, dotted share classes (BRK.B)
direction    float  +1 expected tailwind, -1 headwind, 0 neutral or unknown
magnitude    float  size on a log10 scale of the natural unit (dollars, shares, mentions),
                    so a $10M award is 1 unit bigger than a $1M award; >= 0
confidence   float  0..1, how much the direction should be trusted (a prior per dataset,
                    or a label's own confidence for bills)
rationale    str    one line explaining the link, for the company card
event_time   Timestamp  when the underlying thing happened (UTC-naive dates)
known_time   Timestamp  earliest date a trader could have known it; always >= event_time
source_url   str    link back to the source record where one exists

Point-in-time rule: any study or score may read a row only once ``known_time`` has
passed (``known_time <= as_of``). ``validate`` enforces ``known_time >= event_time``.
"""
import hashlib

import numpy as np
import pandas as pd

COLUMNS = ["event_id", "dataset", "event_type", "ticker", "direction", "magnitude",
           "confidence", "rationale", "event_time", "known_time", "source_url"]

DATASETS = ("congress", "insider", "gov_contracts", "lobbying", "inst_13f",
            "off_exchange", "patents", "wsb", "bill_lobbying", "bill_tagged")


def event_id(dataset, *parts):
    """Deterministic id from the dataset name and the fields that identify a record."""
    raw = "|".join([dataset, *(str(p) for p in parts)])
    return dataset + ":" + hashlib.md5(raw.encode()).hexdigest()[:16]


def log_magnitude(x):
    """``log10(1 + |x|)``: compresses dollar and share counts onto a comparable scale.

    >>> float(log_magnitude(999_999))
    6.0
    """
    return np.log10(1.0 + np.abs(pd.to_numeric(x, errors="coerce").fillna(0.0)))


def empty():
    """An empty frame with the schema's columns and dtypes."""
    return coerce(pd.DataFrame(columns=COLUMNS))


def coerce(df):
    """Cast a frame to the schema's dtypes and column order."""
    out = df.reindex(columns=COLUMNS).copy()
    for c in ("direction", "magnitude", "confidence"):
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    for c in ("event_time", "known_time"):
        # Day resolution: Form 4 and 13F carry filing times, other feeds only dates. A
        # same-day timestamp changes nothing downstream (entry is the next trading day),
        # and one resolution keeps grouping by date honest.
        out[c] = pd.to_datetime(out[c], errors="coerce").dt.normalize()
    for c in ("event_id", "dataset", "event_type", "ticker", "rationale", "source_url"):
        out[c] = out[c].fillna("").astype(str)
    out["ticker"] = out["ticker"].str.upper().str.strip()
    return out


def validate(df):
    """Check a frame against the schema and return it coerced; raise on violations.

    Rules: required columns present; non-empty ticker; direction in {-1, 0, 1};
    magnitude >= 0; confidence in [0, 1]; both dates present; known_time >= event_time;
    event_id unique.
    """
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"exposure frame missing columns: {missing}")
    out = coerce(df)
    problems = []
    if (out.ticker == "").any():
        problems.append(f"{int((out.ticker == '').sum())} rows without a ticker")
    if not out.direction.isin([-1.0, 0.0, 1.0]).all():
        problems.append("direction outside {-1, 0, 1}")
    if (out.magnitude < 0).any() or out.magnitude.isna().any():
        problems.append("magnitude negative or missing")
    if ((out.confidence < 0) | (out.confidence > 1) | out.confidence.isna()).any():
        problems.append("confidence outside [0, 1]")
    if out.event_time.isna().any() or out.known_time.isna().any():
        problems.append("missing event_time or known_time")
    if (out.known_time < out.event_time).any():
        problems.append(f"{int((out.known_time < out.event_time).sum())} rows known before they happened")
    if out.event_id.duplicated().any():
        problems.append(f"{int(out.event_id.duplicated().sum())} duplicate event_ids")
    if problems:
        raise ValueError("invalid exposure frame: " + "; ".join(problems))
    return out


def known_as_of(df, as_of):
    """Rows a trader could have seen on ``as_of`` (``known_time <= as_of``)."""
    return df[df.known_time <= pd.Timestamp(as_of)]
