"""Bills: ids, stages, enactment odds, and the two ways a bill links to a ticker.

Two sources link a bill to companies:

1. **Lobbying disclosures** (REST ``live/legislation``). A company whose lobbying report
   names the bill is linked to it, with the dollars it reported. This link is objective
   but carries no direction: a company lobbies both for and against bills.
2. **Quiver's AI tags** (the Quiver connector's ``get_congress_legislation``). Each bill
   lists the companies it could affect, with a one-line reason per company in the
   summary's "Relevant Companies" section. Quiver's dashboard adds a positive/negative/
   mixed rating and a confidence; the API does not, so this project labels direction
   itself (see ``load_labels``) and keeps the labeler's name and date on every label.

Stages and enactment odds
-------------------------
Most bills die in committee, so a bill's effect on a stock should be scaled by how likely
it is to become law at its current stage. ``STAGE_ODDS`` holds rough conditional odds of
enactment by stage. They are assumptions taken from GovTrack's historical statistics
(about 2-4% of introduced bills are enacted in recent Congresses; bills that pass one
chamber fare far better), rounded, and meant to be recalibrated from the project's own
data once stage histories are stored. Reference: GovTrack, "Statistics and Historical
Comparison", https://www.govtrack.us/congress/bills/statistics
"""
import html
import re

import pandas as pd

STAGES = ("introduced", "committee_action", "reported", "passed_one", "passed_both",
          "law", "other")

# P(becomes law | latest stage). Assumptions; see module docstring.
STAGE_ODDS = {
    "introduced": 0.03,
    "committee_action": 0.08,   # hearings held, forwarded by subcommittee
    "reported": 0.20,
    "passed_one": 0.35,
    "passed_both": 0.90,        # passed both chambers or enrolled / presented
    "law": 1.00,
    "other": 0.03,
}

_TYPE_RE = re.compile(r"^\s*([A-Za-z\.\s]+?)\s*\.?\s*(\d+)\s*$")


def bill_key(congress, bill_type, number):
    """Canonical bill id ``"<congress>-<type>-<number>"``, e.g. ``119-hr-4776``.

    >>> bill_key("119", "H.R.", "4776"), bill_key(119, "S", 12)
    ('119-hr-4776', '119-s-12')
    """
    t = re.sub(r"[^a-z]", "", str(bill_type).lower())
    return f"{int(congress)}-{t}-{int(number)}"


def split_bill_id(bill_id):
    """``"H.R.6319"`` -> ``("hr", 6319)``; ``"S.J.Res.4"`` -> ``("sjres", 4)``."""
    m = _TYPE_RE.match(str(bill_id))
    if not m:
        raise ValueError(f"unrecognized bill id: {bill_id!r}")
    return re.sub(r"[^a-z]", "", m.group(1).lower()), int(m.group(2))


def parse_pg_array(text):
    """Parse a Postgres-style array literal as Quiver returns it.

    ``"{AEP,AMZN}"`` -> ``["AEP", "AMZN"]``; quoted elements keep their commas;
    ``"{}"`` or blank -> ``[]``.
    """
    s = str(text or "").strip()
    if not s or s in ("{}", "nan", "None"):
        return []
    s = s.strip("{}")
    out, cur, quoted = [], [], False
    for ch in s:
        if ch == '"':
            quoted = not quoted
        elif ch == "," and not quoted:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur).strip())
    return [x for x in out if x]


def classify_stage(action):
    """Map an action or summary-version string to one of ``STAGES``.

    Handles both congress.gov action text ("Became Public Law No: 119-21.",
    "Passed Senate with an amendment by Voice Vote.") and CRS summary versions
    ("Reported to House", "Passed House", "Public Law").
    """
    a = str(action or "").lower()
    if "public law" in a or "signed by president" in a:
        return "law"
    if "presented to president" in a or "enrolled" in a or "agreed to senate amendment" in a \
            or "agreed to house amendment" in a or "cleared for white house" in a:
        return "passed_both"
    if a.startswith("passed") or "passed house" in a or "passed senate" in a \
            or "on passage passed" in a or "passed/agreed to" in a \
            or "received in the senate" in a or "received in the house" in a:
        return "passed_one"           # "received" means the other chamber already passed it
    if "reported" in a or ("placed on" in a and "calendar" in a):
        return "reported"
    if "hearings held" in a or "forwarded by subcommittee" in a or "markup" in a:
        return "committee_action"
    if "referred" in a or "introduced" in a or "read twice" in a:
        return "introduced"
    return "other"


def lobbying_links(legislation):
    """Explode ``live/legislation`` into one row per (bill, lobbying ticker).

    Returns columns: bill_key, bill_id, title, ticker, lobbying_amount, action,
    action_date, stage, page_link. Bills no company lobbied on are dropped.
    """
    rows = []
    for rec in legislation.to_dict("records"):
        tickers = parse_pg_array(rec.get("lobbyists"))
        if not tickers:
            continue
        amounts = parse_pg_array(rec.get("lobbyingAmounts"))
        amounts = [float(a) if a.replace(".", "", 1).isdigit() else 0.0 for a in amounts]
        amounts += [0.0] * (len(tickers) - len(amounts))
        kind, num = split_bill_id(rec["billID"])
        for t, amt in zip(tickers, amounts):
            rows.append({
                "bill_key": bill_key(rec.get("congress", 119), kind, num),
                "bill_id": rec["billID"], "title": rec.get("bill", ""),
                "ticker": t.upper(), "lobbying_amount": amt,
                "action": rec.get("update", ""),
                "action_date": pd.to_datetime(rec.get("actionDate"), errors="coerce"),
                "stage": classify_stage(rec.get("update", "")),
                "page_link": rec.get("pageLink", ""),
            })
    cols = ["bill_key", "bill_id", "title", "ticker", "lobbying_amount", "action",
            "action_date", "stage", "page_link"]
    return pd.DataFrame(rows, columns=cols)


def summary_stages(summaries):
    """One row per bill from ``live/bill_summaries``: bill_key, stage, stage_date, title."""
    if summaries.empty:
        return pd.DataFrame(columns=["bill_key", "stage", "stage_date", "title", "action"])
    out = pd.DataFrame({
        "bill_key": [bill_key(c, t, n) for c, t, n in
                     zip(summaries["congress"], summaries["billType"], summaries["number"])],
        "action": summaries["lastAction"].astype(str),
        "stage_date": pd.to_datetime(summaries["lastActionDate"], errors="coerce"),
        "title": summaries.get("title", ""),
    })
    out["stage"] = out["action"].map(classify_stage)
    return out.drop_duplicates("bill_key").reset_index(drop=True)


_LI_RE = re.compile(r"<li[^>]*>(.*?)</li>", re.IGNORECASE | re.DOTALL)
_TICKER_LINK_RE = re.compile(r"/stock/([A-Z0-9\.\-]+)/?", re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")


def parse_relevant_companies(summary_html):
    """Pull ``[(ticker, reason)]`` from a Quiver bill summary's "Relevant Companies" list.

    The section is the last ``<h3>`` of the full HTML summary (pass
    ``include_full_summary=true`` to the connector). Each ``<li>`` links the ticker to
    ``/stock/<TICKER>/`` and follows it with a dash and a one-line reason. "None found"
    yields ``[]``.
    """
    text = str(summary_html or "")
    idx = text.lower().rfind("relevant companies")
    if idx < 0:
        return []
    out = []
    for li in _LI_RE.findall(text[idx:]):
        m = _TICKER_LINK_RE.search(li)
        if not m:
            continue
        plain = html.unescape(_TAG_RE.sub("", li)).strip()
        reason = re.sub(r"^\s*" + re.escape(m.group(1)) + r"\s*[\u2014\u2013\-:]+\s*", "",
                        plain, flags=re.IGNORECASE)
        out.append((m.group(1).upper(), reason.strip()))
    return out


def tagged_links(connector_rows):
    """Turn saved ``get_congress_legislation`` records into one row per (bill, ticker).

    ``connector_rows`` is a list of dicts as the connector returns them (saved to JSON by
    a Claude session that has the Quiver connector). Uses the reason text when the full
    summary is present, otherwise the bare ``tickers`` list with an empty reason.
    """
    rows = []
    for rec in connector_rows:
        reasons = dict(parse_relevant_companies(rec.get("summary", "")))
        tickers = list(dict.fromkeys([t.upper() for t in rec.get("tickers") or []] + list(reasons)))
        for t in tickers:
            rows.append({
                "bill_key": bill_key(rec["congress"], rec["type"], rec["number"]),
                "title": rec.get("clean_title", ""), "ticker": t,
                "reason": reasons.get(t, ""), "action": rec.get("stage", ""),
                "stage": classify_stage(str(rec.get("stage", "")).replace("-", " ")),
                "stage_date": pd.to_datetime(rec.get("date"), errors="coerce"),
            })
    cols = ["bill_key", "title", "ticker", "reason", "action", "stage", "stage_date"]
    return pd.DataFrame(rows, columns=cols)


LABEL_COLUMNS = ["bill_key", "ticker", "direction", "confidence", "rationale",
                 "labeled_by", "labeled_at"]


def load_labels(path):
    """Direction labels for (bill, ticker) pairs, or an empty frame if the file is absent.

    CSV columns: ``LABEL_COLUMNS``. ``direction`` is +1 (positive for the company),
    -1 (negative) or 0 (mixed or unclear); ``confidence`` is 0..1. ``labeled_by`` names
    the labeler (a person, or a model id and prompt version), so labels can be audited
    and redone.
    """
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        return pd.DataFrame(columns=LABEL_COLUMNS)
    missing = [c for c in LABEL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing label columns {missing}")
    df["ticker"] = df["ticker"].str.upper()
    return df[LABEL_COLUMNS]


def load_connector_snapshot(path):
    """Connector records saved as ``{"rows": [...]}`` (or a bare list); [] if absent.

    The Quiver connector is not reachable from plain Python (it signs in as the user),
    so a Claude session with the connector saves its ``get_congress_legislation`` rows
    to this file and the pipeline reads them from here. See docs/exposure.md.
    """
    import json
    try:
        with open(path) as f:
            data = json.load(f)
    except FileNotFoundError:
        return []
    return data["rows"] if isinstance(data, dict) else list(data)


_BILL_REF_RE = re.compile(
    r"\b(H\.?\s?J\.?\s?Res|S\.?\s?J\.?\s?Res|H\.?\s?Con\.?\s?Res|S\.?\s?Con\.?\s?Res"
    r"|H\.?\s?Res|S\.?\s?Res|H\.?\s?R|S)\.?\s?(\d{1,5})\b", re.IGNORECASE)


def congress_for(date):
    """Number of the Congress in session on ``date`` (the 1st began in 1789; each lasts
    two years starting in odd years). Approximate at the January 3 boundary.

    >>> congress_for(pd.Timestamp("2026-06-01")), congress_for(pd.Timestamp("2024-06-01"))
    (119, 118)
    """
    return (pd.Timestamp(date).year - 1789) // 2 + 1


def find_bill_refs(text):
    """Bill references in free text as ``[(type, number)]``, e.g. ``[("hr", 8800)]``."""
    out = []
    for kind, num in _BILL_REF_RE.findall(str(text or "")):
        n = int(num)
        if 0 < n < 15000:
            out.append((re.sub(r"[^a-z]", "", kind.lower()), n))
    return list(dict.fromkeys(out))


def lobbying_text_links(lobbying, lag_days=30):
    """Bills named in lobbying filings' specific-issue text, one row per (filing, bill).

    The Congress is inferred from the filing date minus ``lag_days``, because a filing
    covers the quarter before it (a January filing about Q4 refers to the old Congress).
    Columns: bill_key, ticker, filing_date, amount.
    """
    cols = ["bill_key", "ticker", "filing_date", "amount"]
    if lobbying.empty or "specific_issue" not in lobbying.columns:
        return pd.DataFrame(columns=cols)
    rows = []
    for rec in lobbying[lobbying.specific_issue.astype(str).str.len() > 0].itertuples():
        refs = find_bill_refs(rec.specific_issue)
        if not refs:
            continue
        cong = congress_for(pd.Timestamp(rec.filing_date) - pd.Timedelta(days=lag_days))
        for kind, num in refs:
            rows.append((bill_key(cong, kind, num), rec.ticker, rec.filing_date, rec.amount))
    return pd.DataFrame(rows, columns=cols).drop_duplicates()
