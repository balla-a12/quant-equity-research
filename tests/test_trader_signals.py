"""Tests for the Trader-tier datasets: the Form 4 normalizer's data-quality rules and the
four new signals' contracts and feature logic."""
import numpy as np
import pandas as pd
import pytest

from quant_research.ingestion.client import QuiverClient
from quant_research.signals.insider import InsiderSignal, role_weight
from quant_research.signals.institutional import InstitutionalSignal
from quant_research.signals.wsb import WSBAttentionSignal
from quant_research.signals.patents import PatentSignal

CLIENT = QuiverClient(mock=True, mock_history_days=200)


def _raw_insider(**kw):
    row = {"Ticker": "abc", "Date": "2026-01-05", "fileDate": "2026-01-06", "Name": "A",
           "TransactionCode": "P", "Shares": 1000, "PricePerShare": 50.0,
           "SharesOwnedFollowing": 2000, "officerTitle": "CEO", "isOfficer": True,
           "isDirector": False}
    row.update(kw)
    return row


def test_normalizer_drops_impossible_dates():
    raw = pd.DataFrame([_raw_insider(),
                        _raw_insider(Date="2033-11-18", fileDate="2022-11-18"),   # future
                        _raw_insider(Date="2020-01-01", fileDate="2026-01-06")])  # stale
    out = CLIENT._normalize_insiders(raw)
    assert len(out) == 1 and out.attrs["dropped_bad_dates"] == 2
    assert out.ticker.iloc[0] == "ABC" and out.value.iloc[0] == 50_000


def test_normalizer_accepts_snake_case_schema():
    raw = pd.DataFrame([{"ticker": "XYZ", "date": "2026-02-01", "file_date": "2026-02-02",
                         "owner": "B", "transaction_type": "P", "shares": 10, "price": 5,
                         "shares_owned_after": 100, "officer_title": None,
                         "is_director": True, "is_officer": False}])
    out = CLIENT._normalize_insiders(raw)
    assert out.code.iloc[0] == "P" and bool(out.is_director.iloc[0])


def test_role_weights_rank_csuite_first():
    assert role_weight("Chief Executive Officer", True, False) == 1.0
    assert role_weight(None, True, False) > role_weight(None, False, True) > role_weight(None, False, False)


def test_insider_signal_uses_purchases_and_file_date():
    ins = CLIENT.insider_trades()
    as_of = ins.file_date.max()
    res = InsiderSignal(CLIENT).compute(as_of, insiders=ins)
    assert res.score.between(0, 100).all() and res.score.max() == 100
    # a cluster of three insiders beats a lone buyer of the same size
    rows = [_raw_insider(Ticker="CLU", Name=n) for n in "ABC"] + [_raw_insider(Ticker="ONE", Shares=3000)]
    toy = CLIENT._normalize_insiders(pd.DataFrame(rows))
    r = InsiderSignal(CLIENT).compute("2026-01-10", insiders=toy)
    assert r.loc["CLU", "score"] > r.loc["ONE", "score"]


def test_insider_signal_ignores_sales():
    toy = CLIENT._normalize_insiders(pd.DataFrame([_raw_insider(TransactionCode="S")]))
    assert InsiderSignal(CLIENT).compute("2026-01-10", insiders=toy).empty


@pytest.mark.parametrize("cls,kw,fn", [
    (InstitutionalSignal, "changes", "inst_13f_changes"),
    (WSBAttentionSignal, "mentions", "wsb_mentions"),
    (PatentSignal, "momentum", "patent_momentum"),
])
def test_signal_contract(cls, kw, fn):
    data = getattr(CLIENT, fn)()
    res = cls(CLIENT).compute(pd.Timestamp.today(), **{kw: data})
    assert len(res) > 0 and res.score.between(0, 100).all()
    assert any(c.endswith("_n") for c in res.columns)


def test_13f_rebuilds_change_when_missing():
    raw = pd.DataFrame({"Ticker": ["A", "A"], "Fund": ["F", "F"],
                        "ReportPeriod": ["2026-03-31", "2026-06-30"],
                        "Date": ["2026-05-10", "2026-08-10"], "Shares": [100, 160]})
    out = CLIENT._normalize_13f(raw)
    assert out.change.tolist() == [100, 60]


def test_wsb_surge_beats_steady_attention():
    days = pd.bdate_range(end=pd.Timestamp("2026-06-30"), periods=60)
    rows = [{"ticker": "STEADY", "date": d, "mentions": 50} for d in days]
    rows += [{"ticker": "SPIKE", "date": d, "mentions": 300 if i >= 55 else 10}
             for i, d in enumerate(days)]
    res = WSBAttentionSignal(CLIENT).compute("2026-07-01", mentions=pd.DataFrame(rows))
    assert res.loc["SPIKE", "attention_surge"] > res.loc["STEADY", "attention_surge"]
    assert res.index[0] == "SPIKE"


def test_wsb_window_excludes_as_of_day():
    df = pd.DataFrame([{"ticker": "X", "date": pd.Timestamp("2026-07-01"), "mentions": 999}])
    assert WSBAttentionSignal(CLIENT).compute("2026-07-01", mentions=df).empty


def test_composite_coverage_adjusted_removes_dilution():
    from quant_research.signals.composite import CompositeSignal, TRADER_WEIGHTS

    class Fixed:
        def __init__(self, scores): self.scores = scores
        def compute(self, as_of=None, **kw):
            return pd.DataFrame({"score": pd.Series(self.scores, dtype=float)})

    sigs = {"insider": Fixed({"A": 100}), "congress": Fixed({"B": 100}),
            "wsb": Fixed({"A": 100, "C": 100})}
    w = {k: TRADER_WEIGHTS[k] for k in sigs}
    ws = CompositeSignal(sigs, weights=w).compute("2026-01-01")
    ca = CompositeSignal(sigs, weights=w, method="coverage_adjusted").compute("2026-01-01")
    # weighted_sum: C (one small-weight signal) is buried; coverage_adjusted lifts it
    assert ca.loc["C", "score"] > ws.loc["C", "score"]
    # breadth still pays: A (two signals at 100) outranks B (one signal at 100)
    assert ca.loc["A", "score"] > ca.loc["B", "score"]
    assert ca.score.between(0, 100).all()


def test_v1_default_weights_unchanged():
    from quant_research.signals.composite import DEFAULT_WEIGHTS
    assert DEFAULT_WEIGHTS == {"congress": 0.40, "gov_contracts": 0.30,
                               "lobbying": 0.20, "off_exchange": 0.10}
