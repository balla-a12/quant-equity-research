"""A unified client for Quiver Quantitative data.

The QuiverClient exposes one method per dataset. Each method fetches raw data
(from the live API when a token is supplied, otherwise from the mock generator)
and returns it normalized into a consistent internal schema. The rest of the
project depends only on that internal schema, so nothing downstream needs to
know or care whether the data came from the live API or the mock source.
"""
import logging
import re
import pandas as pd

from . import mock_data

logger = logging.getLogger(__name__)

# Quiver answers a burst of requests with a JSON object instead of rows, e.g.
# {"detail": "Request was throttled. Expected available in 31 seconds."}
# (Django REST framework's throttle message). The wait it names is parsed so the
# client sleeps exactly that long instead of losing the page.
_THROTTLE_RE = re.compile(r"throttled.*?available in (\d+) second", re.IGNORECASE | re.DOTALL)
THROTTLE_MAX_WAITS = 8          # per request; at ~30 s each this caps a stall near 4-5 minutes
THROTTLE_PAD_SECONDS = 2        # added to Quiver's estimate, which is rounded down


def _throttle_wait(message):
    """Seconds Quiver asks us to wait, parsed from a throttle reply, else ``None``.

    >>> _throttle_wait("Request was throttled. Expected available in 31 seconds.")
    31
    >>> _throttle_wait("Invalid token") is None
    True
    """
    m = _THROTTLE_RE.search(str(message))
    return int(m.group(1)) if m else None


class QuiverThrottled(RuntimeError):
    """Raised when Quiver keeps throttling after ``THROTTLE_MAX_WAITS`` waits."""


def _parse_range(text):
    """Turn a Quiver amount range like '$15,001 - $50,000' into (low, high)."""
    nums = re.findall(r"[\d,]+", str(text))
    vals = [int(n.replace(",", "")) for n in nums if n.replace(",", "").isdigit()]
    if len(vals) >= 2:
        return vals[0], vals[1]
    if len(vals) == 1:
        return vals[0], vals[0]
    return 0, 0


class QuiverClient:
    def __init__(self, token=None, mock=False, mock_history_days=40, sleep=None):
        self.mock_history_days = mock_history_days
        # Injectable so tests can check throttle handling without real waiting.
        import time
        self._sleep = sleep or time.sleep
        # Counters for the data-quality report: throttle waits taken, and pages that
        # still failed and were left out of a multi-page pull.
        self.throttle_waits = 0
        self.failed_pages = []
        # No token means we cannot reach the live API, so we fall back to mock.
        self.mock = mock or token is None
        self._api = None
        if not self.mock:
            import quiverquant            # imported lazily; unused in mock mode
            self._api = quiverquant.quiver(token)

    def _fetch_live(self, fetch, label, retries=3, backoff=2.0):
        """Call a live quiverquant endpoint defensively.

        The library builds its frame with ``pd.DataFrame(json.loads(response))``, so a
        non-tabular reply — most often a rate-limit or auth string — surfaces as an opaque
        "DataFrame constructor not properly called!". This retries transient failures and
        then raises a clear, actionable error instead.
        """
        last = None
        for attempt in range(retries):
            try:
                df = fetch()
                if isinstance(df, pd.DataFrame) and len(df):
                    return df
                last = ValueError("empty response")
            except QuiverThrottled:
                raise                            # _get already waited; don't retry blindly
            except Exception as e:               # includes the library's DataFrame error
                last = e
                wait = _throttle_wait(e)
                if wait is not None:             # throttled through the quiverquant library
                    self.throttle_waits += 1
                    self._sleep(wait + THROTTLE_PAD_SECONDS)
                    continue
            if attempt < retries - 1:
                self._sleep(backoff * (attempt + 1))
        raise RuntimeError(
            f"live {label} fetch failed after {retries} tries ({type(last).__name__}: {last}). "
            "A non-tabular reply usually means the endpoint is rate-limited — wait a minute "
            "and retry.")

    # ---- Congressional trades -------------------------------------------
    def congress_trades(self, historical=False):
        if self.mock:
            raw = mock_data.mock_congress_trading(
                history_days=self.mock_history_days,
                n=max(180, self.mock_history_days * 4))
        else:
            try:
                raw = self._fetch_live(
                    lambda: self._api.congress_trading(recent=not historical), "congress")
            except RuntimeError:
                if not historical:
                    raise
                import warnings
                warnings.warn("bulk congress endpoint unavailable; using the recent endpoint, "
                              "which returns less history.")
                raw = self._fetch_live(
                    lambda: self._api.congress_trading(recent=True), "congress")
        return self._normalize_congress(raw)

    @staticmethod
    def _col(df, *names, default=""):
        """First present column among `names`, else a default-filled Series.

        The recent and bulk Quiver endpoints differ in their column names, so
        every field is looked up tolerantly rather than assumed.
        """
        for n in names:
            if n in df.columns:
                return df[n]
        return pd.Series([default] * len(df), index=df.index)

    def _normalize_congress(self, df):
        df = df.copy()
        if "Range" in df.columns:
            lows, highs = zip(*df["Range"].map(_parse_range)) if len(df) else ([], [])
            amount_min, amount_max = list(lows), list(highs)
        else:
            amt = (self._col(df, "Amount", "Trade_Size_USD", "amount", default=0)
                   .astype(str).str.replace(r"[$,]", "", regex=True))
            amt = pd.to_numeric(amt, errors="coerce").fillna(0)
            amount_min, amount_max = amt.tolist(), amt.tolist()
        out = pd.DataFrame({
            "ticker": self._col(df, "Ticker").astype(str).str.upper(),
            "transaction_date": pd.to_datetime(self._col(df, "TransactionDate", "Traded"),
                                               errors="coerce"),
            "report_date": pd.to_datetime(self._col(df, "ReportDate", "Filed"),
                                          errors="coerce"),
            "representative": self._col(df, "Representative", "Name"),
            "party": self._col(df, "Party"),
            "chamber": self._col(df, "House", "Chamber"),
            "transaction_type": self._col(df, "Transaction").astype(str).str.strip().str.title(),
            "amount_min": amount_min,
            "amount_max": amount_max,
        })
        return out

    # ---- Live REST helper (endpoints the quiverquant package does not wrap) ----
    _BASE = "https://api.quiverquant.com/beta/"

    def _get(self, slug, params=None):
        """GET a Quiver endpoint directly and return a DataFrame.

        A reply that is a string rather than a list of records (an auth, tier, or
        rate-limit message) raises with that message, so a missing subscription reads
        plainly instead of failing deep inside pandas.

        A throttle reply is not an error: the client sleeps for the time Quiver names
        (plus a small pad) and asks again, up to ``THROTTLE_MAX_WAITS`` times, then raises
        ``QuiverThrottled``. Before this, a throttled page raised like any other bad reply,
        and the multi-page pulls logged it and moved on, so a fast run could lose pages
        without failing.
        """
        import requests
        for _ in range(THROTTLE_MAX_WAITS + 1):
            r = requests.get(self._BASE + slug, headers=self._api.headers,
                             params=params or {}, timeout=60)
            data = r.json()
            if isinstance(data, list):
                return pd.DataFrame(data)
            wait = _throttle_wait(data)
            if wait is None:
                raise RuntimeError(f"{slug}: non-tabular reply ({str(data)[:160]})")
            self.throttle_waits += 1
            logger.info("%s throttled; waiting %ss", slug, wait + THROTTLE_PAD_SECONDS)
            self._sleep(wait + THROTTLE_PAD_SECONDS)
        raise QuiverThrottled(f"{slug}: still throttled after {THROTTLE_MAX_WAITS} waits")

    def _per_ticker(self, slug_fmt, tickers, label):
        """Concatenate a per-ticker historical endpoint across a list of tickers."""
        frames = []
        for t in tickers:
            try:
                df = self._fetch_live(lambda t=t: self._get(slug_fmt.format(t=t)), label,
                                      retries=2, backoff=1.0)
                if "Ticker" not in df.columns:
                    df["Ticker"] = t
                frames.append(df)
            except QuiverThrottled:
                raise                          # a gap from throttling would bias the panel
            except RuntimeError:
                continue                       # names with no history are skipped
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def _paged_since(self, slug, since, date_col="Date", page_size=20000, max_pages=80):
        """Page a market-wide ``live/`` endpoint (newest first) back to ``since``.

        ``live/lobbying`` and ``live/govcontractsall`` return newest rows first and accept
        ``page`` / ``page_size``; paging stops at the first page whose oldest row is
        before ``since`` or at a short page. Rows before ``since`` are dropped.
        """
        since = pd.Timestamp(since)
        frames = []
        for page in range(1, max_pages + 1):
            got = self._get(slug, {"page": page, "page_size": page_size})
            if got.empty:
                break
            frames.append(got)
            oldest = pd.to_datetime(got[date_col], errors="coerce").min()
            if len(got) < page_size or (pd.notna(oldest) and oldest < since):
                break
        raw = pd.concat(frames, ignore_index=True).drop_duplicates() if frames else pd.DataFrame()
        if raw.empty:
            return raw
        return raw[pd.to_datetime(raw[date_col], errors="coerce") >= since].reset_index(drop=True)

    # ---- Insider transactions (Form 4) ------------------------------------
    def insider_trades(self, tickers=None):
        """Form 4 transactions. Pass ``tickers`` for per-name history (backtests);
        omit for the live market-wide feed."""
        if self.mock:
            raw = mock_data.mock_insiders(history_days=max(self.mock_history_days, 120))
        elif tickers:
            raw = self._per_ticker("live/insiders?ticker={t}", tickers, "insiders")
        else:
            raw = self._fetch_live(lambda: self._get("live/insiders"), "insiders")
        return self._normalize_insiders(raw)

    def insider_trades_by_date(self, dates, page_size=1000, max_pages=5):
        """Market-wide Form 4 filings for each date in ``dates``.

        Used to pick an insider-native universe from a window that precedes the backtest,
        so the selection itself can't see the returns it is tested on.
        """
        if self.mock:
            df = mock_data.mock_insiders(history_days=max(self.mock_history_days, 120))
            return self._normalize_insiders(df)
        frames = []
        for d in pd.DatetimeIndex(dates):
            for page in range(1, max_pages + 1):
                try:
                    got = self._get("live/insiders", {"date": d.strftime("%Y%m%d"),
                                                      "page": page, "page_size": page_size})
                except QuiverThrottled:
                    raise
                except Exception as e:
                    logger.warning("insiders %s page %s failed: %s", d.date(), page, e)
                    self.failed_pages.append(("insiders", str(d.date()), page))
                    break
                frames.append(got)
                if len(got) < page_size:
                    break
        raw = pd.concat(frames, ignore_index=True).drop_duplicates() if frames else pd.DataFrame()
        out = self._normalize_insiders(raw)
        out.attrs["failed_pages"] = sum(1 for f in self.failed_pages if f[0] == "insiders")
        return out

    def _normalize_insiders(self, df):
        """Map the Form 4 feed onto the internal schema and drop impossible dates.

        The live feed carries some transaction dates years in the future while the
        filing date is plausible, so the signal keys on ``file_date``, which is also the
        date the trade became public and therefore the look-ahead-safe choice. Rows whose
        transaction date falls after the filing date or more than a year before it are
        dropped as corrupt; the count is kept in ``attrs`` for the data-quality report.
        """
        df = df.copy()
        code = self._col(df, "TransactionCode", "transaction_type", "Code").astype(str).str.upper()
        out = pd.DataFrame({
            "ticker": self._col(df, "Ticker", "ticker").astype(str).str.upper(),
            "transaction_date": pd.to_datetime(self._col(df, "Date", "date", "TransactionDate"),
                                               errors="coerce"),
            "file_date": pd.to_datetime(self._col(df, "fileDate", "file_date", "FileDate",
                                                  "uploaded", "Uploaded"), errors="coerce"),
            "insider_name": self._col(df, "Name", "owner", "Owner"),
            "title": self._col(df, "officerTitle", "officer_title", "Title", default=None),
            "is_officer": self._col(df, "isOfficer", "is_officer", default=False).fillna(False).astype(bool),
            "is_director": self._col(df, "isDirector", "is_director", default=False).fillna(False).astype(bool),
            "code": code,
            "shares": pd.to_numeric(self._col(df, "Shares", "shares", default=0), errors="coerce").fillna(0),
            "price_per_share": pd.to_numeric(self._col(df, "PricePerShare", "price", default=0),
                                             errors="coerce").fillna(0),
            "shares_owned_after": pd.to_numeric(self._col(df, "SharesOwnedFollowing",
                                                          "shares_owned_after", default=0),
                                                errors="coerce").fillna(0),
        })
        out["file_date"] = out["file_date"].fillna(out["transaction_date"])
        out["transaction_type"] = out["code"].map({"P": "Purchase", "S": "Sale"}).fillna("Other")
        out["value"] = (out["shares"] * out["price_per_share"]).round(2)
        lag = (out["file_date"] - out["transaction_date"]).dt.days
        bad = out["file_date"].isna() | (lag < 0) | (lag > 365)
        clean = out[~bad].reset_index(drop=True)
        clean.attrs["dropped_bad_dates"] = int(bad.sum())
        return clean

    # ---- 13F position changes ----------------------------------------------
    def inst_13f_changes(self, tickers=None):
        """Quarterly institutional position changes from 13F filings."""
        if self.mock:
            raw = mock_data.mock_13f_changes(history_days=max(self.mock_history_days, 400))
        elif tickers:
            raw = self._per_ticker("live/sec13fchanges?ticker={t}", tickers, "13F changes")
        else:
            raw = self._fetch_live(lambda: self._get("live/sec13fchanges"), "13F changes")
        return self._normalize_13f(raw)

    def _normalize_13f(self, df):
        """Keys on the filing date, since a quarter's holdings are public only once
        filed (~45 days after quarter end). If the feed lacks an explicit change column,
        the change is rebuilt as the quarter-over-quarter difference per fund and ticker."""
        df = df.copy()
        out = pd.DataFrame({
            "ticker": self._col(df, "Ticker", "ticker", "Symbol", "symbol").astype(str).str.upper(),
            "fund": self._col(df, "Fund", "Owner", "owner", "Filer", "Name"),
            "report_period": pd.to_datetime(self._col(df, "ReportPeriod", "report_period",
                                                      "Period", "period"), errors="coerce"),
            "file_date": pd.to_datetime(self._col(df, "Date", "date", "FilingDate", "filer_date",
                                                  "Filed"), errors="coerce"),
            "shares": pd.to_numeric(self._col(df, "Shares", "shares", default=0), errors="coerce").fillna(0),
            "value": pd.to_numeric(self._col(df, "Value", "value", default=0), errors="coerce").fillna(0),
        })
        chg = None
        for name in ("Change", "ChangeInShares", "SharesChange", "change", "Delta"):
            if name in df.columns:
                chg = pd.to_numeric(df[name], errors="coerce").fillna(0)
                break
        if chg is None:
            out = out.sort_values(["fund", "ticker", "report_period"])
            chg = out.groupby(["fund", "ticker"]).shares.diff().fillna(out.shares)
        out["change"] = chg.values if hasattr(chg, "values") else chg
        out["file_date"] = out["file_date"].fillna(out["report_period"] + pd.Timedelta(days=45))
        return out.dropna(subset=["file_date"]).reset_index(drop=True)

    # ---- WallStreetBets attention ------------------------------------------
    def wsb_mentions(self, tickers=None):
        """Daily WallStreetBets mention counts per ticker."""
        if self.mock:
            raw = mock_data.mock_wsb(history_days=max(self.mock_history_days, 200))
        else:
            # The historical endpoint stopped updating in Feb 2025 on the first live run;
            # the live endpoint carries recent days, so both are pulled and de-duplicated.
            hist = (self._per_ticker("historical/wallstreetbets/{t}", tickers, "WSB") if tickers
                    else self._fetch_live(lambda: self._get("historical/wallstreetbets"), "WSB"))
            try:
                recent = self._get("live/wallstreetbets")
                if tickers and len(recent):
                    recent = recent[self._col(recent, "Ticker", "ticker").astype(str).str.upper()
                                    .isin([t.upper() for t in tickers])]
            except Exception as e:
                logger.warning("live WSB pull failed (%s); historical only", e)
                recent = pd.DataFrame()
            raw = pd.concat([hist, recent], ignore_index=True)
        df = raw.copy()
        out = pd.DataFrame({
            "ticker": self._col(df, "Ticker", "ticker").astype(str).str.upper(),
            "date": pd.to_datetime(self._col(df, "Date", "date", "Time"), errors="coerce"),
            "mentions": pd.to_numeric(self._col(df, "Mentions", "Count", "mentions", default=0),
                                      errors="coerce").fillna(0),
        }).dropna(subset=["date"])
        out["date"] = out["date"].dt.normalize()
        return (out.groupby(["ticker", "date"], as_index=False).mentions.max()
                .sort_values(["ticker", "date"]).reset_index(drop=True))

    # ---- Patent momentum ----------------------------------------------------
    def patent_momentum(self, date_from="20200101"):
        """Patent-momentum readings for all tickers since ``date_from`` (YYYYMMDD)."""
        if self.mock:
            raw = mock_data.mock_patent_momentum(history_days=max(self.mock_history_days, 400))
        else:
            raw = self._fetch_live(lambda: self._get(
                "live/patentmomentum",
                {"date_from": date_from, "date_to": pd.Timestamp.today().strftime("%Y%m%d")}),
                "patents")
            dates = pd.to_datetime(self._col(raw, "Date", "date"), errors="coerce")
            if dates.nunique() <= 1:
                # The first live run returned a single snapshot at date_from, so build the
                # history from one call per month-start instead.
                frames = []
                for d in pd.date_range(pd.Timestamp(date_from), pd.Timestamp.today(), freq="MS"):
                    try:
                        frames.append(self._get("live/patentmomentum",
                                                {"date_from": d.strftime("%Y%m%d"),
                                                 "date_to": d.strftime("%Y%m%d")}))
                    except QuiverThrottled:
                        raise
                    except Exception as e:
                        logger.warning("patent momentum %s failed: %s", d.date(), e)
                        self.failed_pages.append(("patents", str(d.date()), 1))
                raw = pd.concat(frames, ignore_index=True) if frames else raw
        df = raw.copy()
        mom = None
        for name in ("Momentum", "PatentMomentum", "momentum", "Value", "Score"):
            if name in df.columns:
                mom = pd.to_numeric(df[name], errors="coerce")
                break
        if mom is None:                         # fall back to the first numeric column
            num = df.select_dtypes("number")
            mom = num.iloc[:, 0] if num.shape[1] else pd.Series(0.0, index=df.index)
        return pd.DataFrame({
            "ticker": self._col(df, "Ticker", "ticker").astype(str).str.upper(),
            "date": pd.to_datetime(self._col(df, "Date", "date"), errors="coerce"),
            "momentum": mom,
        }).dropna(subset=["date", "momentum"]).reset_index(drop=True)

    # ---- Government contracts --------------------------------------------
    def gov_contracts(self, tickers=None, since=None):
        """Contract awards. Pass ``tickers`` for full per-name history
        (``historical/govcontractsall/<t>``), ``since`` for every name back to a date
        (paged ``live/govcontractsall``), or neither for the recent market-wide feed."""
        if self.mock:
            days = max(self.mock_history_days, 120)
            raw = mock_data.mock_gov_contracts(history_days=days, n=max(80, days * 2))
        elif since is not None:
            raw = self._paged_since("live/govcontractsall", since)
        elif tickers:
            raw = self._per_ticker("historical/govcontractsall/{t}", tickers, "gov_contracts")
        else:
            raw = self._fetch_live(self._api.gov_contracts, "gov_contracts")
        return self._normalize_gov(raw)

    def _normalize_gov(self, df):
        df = df.copy()
        out = pd.DataFrame({
            "ticker": df["Ticker"].str.upper(),
            "award_date": pd.to_datetime(df["Date"]),
            "amount": df["Amount"].astype(float),
            "agency": df["Agency"],
        })
        return out

    # ---- Lobbying --------------------------------------------------------
    def lobbying(self, tickers=None, since=None):
        """Lobbying filings. Pass ``tickers`` for per-name history back to 1999
        (``historical/lobbying/<t>``), ``since`` for every name back to a date (paged
        ``live/lobbying``), or neither for the recent market-wide feed."""
        if self.mock:
            days = max(self.mock_history_days, 360)
            raw = mock_data.mock_lobbying(history_days=days, n=max(140, days))
        elif since is not None:
            raw = self._paged_since("live/lobbying", since)
        elif tickers:
            raw = self._per_ticker("historical/lobbying/{t}", tickers, "lobbying")
        else:
            raw = self._fetch_live(self._api.lobbying, "lobbying")
        return self._normalize_lobbying(raw)

    def _normalize_lobbying(self, df):
        df = df.copy()
        out = pd.DataFrame({
            "ticker": df["Ticker"].str.upper(),
            "filing_date": pd.to_datetime(df["Date"]),
            "amount": df["Amount"].astype(float),
            "client": df["Client"],
            "issue": df["Issue"],
            # Free-text detail of the filing; names bills ("H.R. 8800 - NDAA ...") about a
            # third of the time since 2023, which links bills to companies with a date.
            "specific_issue": self._col(df, "Specific_Issue", default="").fillna(""),
        })
        return out

    # ---- Legislation ------------------------------------------------------
    def legislation(self):
        """Bills with the companies that lobbied on them (``live/legislation``).

        One row per bill with its latest action. ``lobbyists`` and ``lobbyingAmounts``
        are Postgres-style arrays ("{AEP,AMZN}", "{3309000.0,17820000.0}") listing the
        tickers whose lobbying disclosures name the bill and the dollars reported, in the
        same order. Returned raw; ``quant_research.exposure.bills`` parses it.
        """
        if self.mock:
            return mock_data.mock_legislation()
        return self._fetch_live(lambda: self._get("live/legislation"), "legislation")

    def bill_summaries(self, page_size=1000, max_pages=50):
        """Congressional Research Service summaries with each bill's latest stage.

        ``live/bill_summaries`` returns one row per bill, newest ``lastActionDate`` first,
        where ``lastAction`` names the stage the summary was written for ("Introduced in
        House", "Passed Senate", "Public Law" ...). Paged until a short page comes back.
        """
        if self.mock:
            return mock_data.mock_bill_summaries()
        frames = []
        for page in range(1, max_pages + 1):
            got = self._get("live/bill_summaries", {"page": page, "page_size": page_size})
            frames.append(got)
            if len(got) < page_size:
                break
        raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        keys = [c for c in ("congress", "billType", "number") if c in raw.columns]
        return raw.drop_duplicates(subset=keys or None).reset_index(drop=True)

    # ---- Off-exchange (dark pool) volume ---------------------------------
    def off_exchange(self, tickers=None):
        """Daily off-exchange short volume. Pass ``tickers`` for per-name history
        (``historical/offexchange/<t>``); omit for the latest market-wide day."""
        if self.mock:
            days = max(self.mock_history_days, 90)
            raw = mock_data.mock_offexchange(history_days=days)
        elif tickers:
            raw = self._per_ticker("historical/offexchange/{t}", tickers, "off_exchange")
        else:
            raw = self._fetch_live(self._api.offexchange, "off_exchange")
        return self._normalize_offexchange(raw)

    def _normalize_offexchange(self, df):
        df = df.copy()
        oe_vol = pd.to_numeric(self._col(df, "OTC_Total", "OffExchange", default=0), errors="coerce")
        oe_short = pd.to_numeric(self._col(df, "OTC_Short", "Short", default=0), errors="coerce")
        out = pd.DataFrame({
            "ticker": self._col(df, "Ticker").astype(str).str.upper(),
            "date": pd.to_datetime(self._col(df, "Date"), errors="coerce"),
            "oe_volume": oe_vol,
            "oe_short": oe_short,
        })
        if "DPI" in df.columns:
            out["dpi"] = pd.to_numeric(df["DPI"], errors="coerce")
        else:                                            # DPI = off-exchange short ratio
            out["dpi"] = (out.oe_short / out.oe_volume.replace(0, pd.NA)).clip(0, 1)
        return out
