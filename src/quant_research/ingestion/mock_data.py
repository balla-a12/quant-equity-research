"""Synthetic data shaped like the Quiver Quantitative API responses.

Column names and value formats mirror the live `quiverquant` package so the same
normalization works on mock and real data. A few tickers carry heavy, purchase-
skewed activity, and some buys are routed to representatives whose committee aligns
with the traded sector, so the signal's features have structure to detect. Member
names are real, so the live enrichment layer resolves them directly.
"""
import numpy as np
import pandas as pd
from datetime import date, timedelta

from ..enrichment import mock as menr

_UNIVERSE = ["PLTR", "LMT", "RTX", "AXON", "NOC", "CELH", "MELI", "CAVA",
             "NVDA", "AAPL", "MSFT", "GE", "BA", "CAT", "JPM"]
_HOT = ["PLTR", "LMT", "AXON"]
_RANGES = ["$1,001 - $15,000", "$15,001 - $50,000", "$50,001 - $100,000",
           "$100,001 - $250,000", "$250,001 - $500,000", "$500,001 - $1,000,000"]
_REPS = list(menr.REP_COMMITTEE.keys())
_TITLES = ["CEO", "CFO", "Director", "President", "EVP", "VP Finance", "COO"]
_AGENCIES = ["Department of Defense", "Department of Energy", "NASA",
             "Department of Homeland Security", "Department of Health"]
_ISSUES = ["Defense", "Healthcare", "Taxation", "Energy", "Technology", "Trade"]


def _recent(rng, max_days_ago, min_days_ago=0):
    return date.today() - timedelta(days=int(rng.integers(min_days_ago, max_days_ago)))


def mock_congress_trading(seed=42, n=180, history_days=40):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        if rng.random() < 0.45:
            ticker = rng.choice(_HOT)
            txn = rng.choice(["Purchase", "Sale"], p=[0.85, 0.15])
        else:
            ticker = rng.choice(_UNIVERSE)
            txn = rng.choice(["Purchase", "Sale"], p=[0.55, 0.45])

        sector = menr.TICKER_SECTOR.get(ticker)
        aligned = menr.SECTOR_REPS.get(sector, [])
        rep = rng.choice(aligned) if (aligned and rng.random() < 0.5) else rng.choice(_REPS)

        report = _recent(rng, history_days)
        transaction = report - timedelta(days=int(rng.integers(10, 45)))
        rows.append({
            "Representative": rep,
            "Party": "D" if _REPS.index(rep) % 2 == 0 else "R",
            "House": rng.choice(["Representatives", "Senate"], p=[0.75, 0.25]),
            "Ticker": ticker, "Transaction": txn, "Range": rng.choice(_RANGES),
            "TransactionDate": transaction, "ReportDate": report,
        })
    return pd.DataFrame(rows)


def mock_insiders(seed=43, n=None, history_days=120):
    """Form 4 transactions shaped like Quiver's ``live/insiders`` response.

    Purchases skew toward the hot tickers and toward officers, so cluster and officer
    features have structure to detect. A handful of rows carry the impossible future
    transaction dates seen in the live feed, which the normalizer must drop.
    """
    rng = np.random.default_rng(seed)
    n = n or max(120, history_days * 2)
    rows = []
    for _ in range(n):
        hot = rng.random() < 0.45
        ticker = rng.choice(_HOT) if hot else rng.choice(_UNIVERSE)
        code = rng.choice(["P", "S", "M", "A"], p=[0.55, 0.30, 0.10, 0.05] if hot
                          else [0.30, 0.45, 0.15, 0.10])
        is_officer = bool(rng.random() < (0.7 if hot else 0.45))
        title = rng.choice(["CEO", "CFO", "President", "COO", "EVP"]) if is_officer else None
        filed = _recent(rng, history_days)
        traded = filed - timedelta(days=int(rng.integers(0, 3)))
        owned = int(rng.integers(5_000, 2_000_000))
        rows.append({
            "Ticker": ticker, "Date": traded.isoformat(), "fileDate": filed.isoformat(),
            "Name": f"Insider {rng.integers(1000, 9999)}",
            "AcquiredDisposedCode": "A" if code in ("P", "A", "M") else "D",
            "TransactionCode": code, "Shares": int(rng.integers(500, 60_000)),
            "PricePerShare": round(float(rng.uniform(15, 400)), 2),
            "SharesOwnedFollowing": owned, "officerTitle": title,
            "isDirector": bool(rng.random() < 0.4), "isOfficer": is_officer,
        })
    for i in range(3):                       # corrupt dates, as observed in the live feed
        rows[i]["Date"] = (date.today() + timedelta(days=400 * (i + 1))).isoformat()
    return pd.DataFrame(rows)


def mock_gov_contracts(seed=44, n=80, history_days=120):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        ticker = rng.choice(_HOT) if rng.random() < 0.5 else rng.choice(_UNIVERSE)
        rows.append({
            "Ticker": ticker, "Date": _recent(rng, history_days),
            "Amount": int(rng.integers(50_000, 500_000_000)),
            "Agency": rng.choice(_AGENCIES), "Description": "Procurement contract award",
        })
    return pd.DataFrame(rows)


def mock_lobbying(seed=45, n=140, history_days=360):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        ticker = rng.choice(_UNIVERSE)
        rows.append({
            "Ticker": ticker, "Date": _recent(rng, history_days),
            "Amount": int(rng.integers(10_000, 5_000_000)),
            "Client": f"{ticker} Inc.", "Issue": rng.choice(_ISSUES),
            "Specific_Issue": (f"{bill[0]} - {bill[1]}" if (bill := next(
                (b for b in _BILLS if ticker in b[2]), None)) and rng.random() < 0.5
                else "General issues"),
        })
    return pd.DataFrame(rows)


def mock_offexchange(seed=46, history_days=90):
    """Synthetic off-exchange data matching Quiver's live schema.

    Columns: Ticker, Date, OTC_Short, OTC_Total, DPI (= OTC_Short / OTC_Total).
    The live feed is a single daily snapshot per ticker; the mock spans several dates so
    backtests have history to step through. Hot tickers carry a higher DPI (read as more
    off-exchange buying pressure) and heavier off-exchange volume.
    """
    rng = np.random.default_rng(seed)
    rows = []
    steps = max(history_days // 3, 1)
    for ticker in _UNIVERSE:
        base_dpi = 0.50 + (0.07 if ticker in _HOT else 0.0) + rng.uniform(-0.02, 0.02)
        base_vol = int(rng.integers(5_000_000, 60_000_000))
        for k in range(steps):
            d = date.today() - timedelta(days=k * 3)
            dpi = min(0.78, max(0.30, base_dpi + rng.normal(0, 0.02)))
            otc_total = int(base_vol * rng.uniform(0.7, 1.3))
            otc_short = int(otc_total * dpi)
            rows.append({"Ticker": ticker, "Date": d, "OTC_Short": otc_short,
                         "OTC_Total": otc_total, "DPI": round(dpi, 6)})
    return pd.DataFrame(rows)


def mock_13f_changes(seed=47, history_days=400, n_funds=40):
    """Quarterly 13F position changes shaped like ``live/sec13fchanges``.

    Each fund files ~45 days after quarter end. Hot tickers see more adds than cuts.
    """
    rng = np.random.default_rng(seed)
    funds = [f"Fund {chr(65 + i % 26)}{i}" for i in range(n_funds)]
    today = pd.Timestamp(date.today())
    quarters = pd.date_range(end=today, periods=max(2, history_days // 91 + 1), freq="QE")
    rows = []
    for qend in quarters:
        for fund in funds:
            for ticker in rng.choice(_UNIVERSE, size=int(rng.integers(3, 8)), replace=False):
                tilt = 0.25 if ticker in _HOT else 0.0
                change = int(rng.normal(tilt, 1.0) * 50_000)
                held = int(abs(rng.normal(400_000, 200_000)))
                new = rng.random() < (0.12 + tilt / 3)
                filed = qend + pd.Timedelta(days=int(rng.integers(20, 46)))
                if filed > today:
                    continue
                rows.append({"Ticker": ticker, "Fund": fund,
                             "ReportPeriod": qend.date().isoformat(),
                             "Date": filed.date().isoformat(),
                             "Shares": held if not new else abs(change),
                             "Change": abs(change) if new else change,
                             "Value": float(held * rng.uniform(20, 400))})
    return pd.DataFrame(rows)


def mock_wsb(seed=48, history_days=200):
    """Daily WallStreetBets mention counts shaped like ``historical/wallstreetbets``."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(end=pd.Timestamp(date.today()), periods=history_days)
    rows = []
    for t in _UNIVERSE:
        base = rng.uniform(2, 40) * (2.5 if t in ("NVDA", "PLTR") else 1)
        lam = base * np.ones(len(days))
        for _ in range(int(rng.integers(1, 4))):          # attention spikes
            k = int(rng.integers(0, len(days) - 10))
            lam[k:k + int(rng.integers(3, 10))] *= rng.uniform(3, 8)
        for d, m in zip(days, rng.poisson(lam)):
            rows.append({"Ticker": t, "Date": d.date().isoformat(), "Mentions": int(m)})
    return pd.DataFrame(rows)


def mock_patent_momentum(seed=49, history_days=400):
    """Monthly patent-momentum readings shaped like ``live/patentmomentum``."""
    rng = np.random.default_rng(seed)
    months = pd.date_range(end=pd.Timestamp(date.today()), periods=max(2, history_days // 30),
                           freq="MS")
    rows = []
    for t in _UNIVERSE:
        level = rng.normal(0, 1) + (0.8 if t in ("NVDA", "GE", "BA", "LMT") else 0)
        for m in months:
            level = 0.85 * level + rng.normal(0, 0.4)
            rows.append({"Ticker": t, "Date": m.date().isoformat(),
                         "Momentum": round(float(level), 4)})
    return pd.DataFrame(rows)


_BILLS = [
    ("H.R.101", "Defense Readiness Act", ["LMT", "RTX", "NOC"]),
    ("H.R.102", "Grid Modernization Act", ["GE", "CAT"]),
    ("S.201", "AI Accountability Act", ["NVDA", "MSFT", "AAPL", "PLTR"]),
    ("S.202", "Community Banking Relief Act", ["JPM"]),
    ("H.R.103", "Aviation Safety Act", ["BA", "GE"]),
    ("H.R.104", "Public Safety Technology Act", ["AXON", "PLTR"]),
]
_UPDATES = ["Referred to the House Committee on Energy and Commerce.",
            "Reported by the Committee on Armed Services.",
            "Passed House by recorded vote.",
            "Became Public Law No: 119-12."]
_SUMMARY_STAGES = ["Introduced in House", "Reported to House", "Passed House",
                   "Passed Senate", "Public Law"]


def mock_legislation(seed=50, history_days=300):
    """Bills shaped like Quiver's ``live/legislation`` response, with lobbying links."""
    rng = np.random.default_rng(seed)
    rows = []
    for bill_id, title, tickers in _BILLS:
        action = _recent(rng, history_days, 5)
        amounts = [float(rng.integers(50_000, 5_000_000)) for _ in tickers]
        rows.append({
            "billID": bill_id, "bill": title, "congress": "119",
            "chamber": "House" if bill_id.startswith("H") else "Senate",
            "actionDate": action.isoformat(), "updateDate": action.isoformat(),
            "update": rng.choice(_UPDATES),
            "lobbyists": "{" + ",".join(tickers) + "}",
            "lobbyingAmounts": "{" + ",".join(str(a) for a in amounts) + "}",
            "lobbyingCounts": str(len(tickers)),
            "pageLink": "https://www.congress.gov/", "uploaded": date.today().isoformat(),
        })
    return pd.DataFrame(rows)


def mock_bill_summaries(seed=51, history_days=300):
    """CRS summaries shaped like Quiver's ``live/bill_summaries`` response."""
    rng = np.random.default_rng(seed)
    rows = []
    for bill_id, title, _ in _BILLS:
        kind, number = bill_id.replace(".", " ").rsplit(" ", 1)
        rows.append({
            "congress": 119, "billType": kind.replace(" ", ""), "number": number,
            "title": title, "originChamber": "House" if kind.startswith("H") else "Senate",
            "currentChamber": "Senate", "summary": f"<p>{title} summary.</p>",
            "lastAction": rng.choice(_SUMMARY_STAGES),
            "lastActionDate": _recent(rng, history_days, 5).isoformat(),
            "url": "https://api.congress.gov/",
        })
    return pd.DataFrame(rows)
