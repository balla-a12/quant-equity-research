"""Quiver throttle handling: a throttled page is waited out, never silently dropped."""
from types import SimpleNamespace

import pandas as pd
import pytest

from quant_research.ingestion import client as client_mod
from quant_research.ingestion.client import QuiverClient, QuiverThrottled, _throttle_wait

THROTTLED = {"detail": "Request was throttled. Expected available in 31 seconds."}
ROWS = [{"Ticker": "AAPL", "Date": "2026-12-01"}]


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def json(self):
        return self._payload


def live_client(monkeypatch, replies):
    """A client whose HTTP calls return ``replies`` in order and whose sleeps are recorded."""
    sleeps = []
    c = QuiverClient(mock=True, sleep=sleeps.append)
    c._api = SimpleNamespace(headers={})            # _get only needs the auth headers
    queue = list(replies)
    monkeypatch.setattr("requests.get", lambda *a, **k: FakeResponse(queue.pop(0)))
    return c, sleeps


def test_throttle_wait_parses_seconds():
    assert _throttle_wait(THROTTLED) == 31
    assert _throttle_wait("live/insiders: non-tabular reply ({'detail': "
                          "'Request was throttled. Expected available in 5 seconds.'})") == 5
    assert _throttle_wait({"detail": "Invalid token."}) is None


def test_get_waits_out_throttle_then_returns_rows(monkeypatch):
    c, sleeps = live_client(monkeypatch, [THROTTLED, THROTTLED, ROWS])
    df = c._get("live/insiders")
    assert len(df) == 1
    assert sleeps == [31 + client_mod.THROTTLE_PAD_SECONDS] * 2
    assert c.throttle_waits == 2


def test_get_gives_up_with_clear_error(monkeypatch):
    c, _ = live_client(monkeypatch, [THROTTLED] * (client_mod.THROTTLE_MAX_WAITS + 1))
    with pytest.raises(QuiverThrottled):
        c._get("live/insiders")


def test_other_non_tabular_reply_still_raises(monkeypatch):
    c, sleeps = live_client(monkeypatch, [{"detail": "Invalid token."}])
    with pytest.raises(RuntimeError, match="non-tabular"):
        c._get("live/insiders")
    assert sleeps == []


def test_paged_pull_keeps_throttled_page(monkeypatch):
    """The bug this fixes: a throttled page used to end that date's pull with no error."""
    page = [{"Ticker": "XYZ", "Name": "A", "Date": "2022-01-03", "fileDate": "2022-01-04",
             "TransactionCode": "P", "Shares": 100, "PricePerShare": 10.0,
             "SharesOwnedFollowing": 1000}]
    c, _ = live_client(monkeypatch, [THROTTLED, page])
    c.mock = False
    out = c.insider_trades_by_date(pd.DatetimeIndex(["2022-01-04"]), page_size=1000)
    assert len(out) == 1
    assert out.attrs["failed_pages"] == 0
