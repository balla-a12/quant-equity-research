"""Tests for the event-to-ticker exposure table: schema rules, bill parsing, every adapter
on mock data, point-in-time scoring, and the event-study arithmetic."""
import numpy as np
import pandas as pd
import pytest

from quant_research.ingestion.client import QuiverClient
from quant_research.exposure import adapters as A
from quant_research.exposure import bills as B
from quant_research.exposure.events import collapse, event_returns, summarize, grade
from quant_research.exposure.schema import COLUMNS, event_id, validate
from quant_research.exposure.score import ExposureSignal, company_card, net_exposure

CLIENT = QuiverClient(mock=True, mock_history_days=400)

S4949_HTML = (
    "<p>Body.</p><h3>Relevant Companies</h3><ul>"
    "<li><a href=\"https://www.quiverquant.com/stock/AWK/\">AWK</a> \u2014 American Water Works "
    "gains from utility upgrade funding.</li>"
    "<li><a href=\"https://www.quiverquant.com/stock/XYL/\">XYL</a> \u2014 Xylem, indirect.</li></ul>")


def _row(**kw):
    row = {"event_id": "x:1", "dataset": "congress", "event_type": "purchase", "ticker": "AAA",
           "direction": 1.0, "magnitude": 4.0, "confidence": 0.5, "rationale": "",
           "event_time": "2026-01-02", "known_time": "2026-01-05", "source_url": ""}
    row.update(kw)
    return row


# ---- schema -----------------------------------------------------------------
def test_validate_accepts_a_good_row_and_orders_columns():
    out = validate(pd.DataFrame([_row()]))
    assert list(out.columns) == COLUMNS and out.known_time.iloc[0] == pd.Timestamp("2026-01-05")


@pytest.mark.parametrize("bad", [
    {"known_time": "2026-01-01"},          # known before it happened
    {"direction": 2.0},
    {"confidence": 1.5},
    {"magnitude": -1.0},
    {"ticker": ""},
])
def test_validate_rejects_rule_breaks(bad):
    with pytest.raises(ValueError):
        validate(pd.DataFrame([_row(**bad)]))


def test_validate_rejects_duplicate_ids():
    with pytest.raises(ValueError, match="duplicate"):
        validate(pd.DataFrame([_row(), _row()]))


def test_event_id_is_stable_and_dataset_scoped():
    assert event_id("congress", "A", 1) == event_id("congress", "A", 1)
    assert event_id("congress", "A", 1) != event_id("insider", "A", 1)


# ---- bills ------------------------------------------------------------------
def test_bill_ids_normalize_across_sources():
    assert B.split_bill_id("H.R.6319") == ("hr", 6319)
    assert B.split_bill_id("S.J.Res.4") == ("sjres", 4)
    assert B.bill_key("119", *B.split_bill_id("H.R.6319")) == B.bill_key(119, "HR", "6319")


def test_pg_array_handles_quotes_and_empties():
    assert B.parse_pg_array("{AEP,AMZN}") == ["AEP", "AMZN"]
    assert B.parse_pg_array('{"Smith, John",Doe}') == ["Smith, John", "Doe"]
    assert B.parse_pg_array("{}") == [] and B.parse_pg_array(None) == []


@pytest.mark.parametrize("text,stage", [
    ("Referred to the House Committee on Energy and Commerce.", "introduced"),
    ("Read twice and referred to the Committee on Finance.", "introduced"),
    ("Subcommittee Hearings Held", "committee_action"),
    ("Reported to House", "reported"),
    ("Ordered to be Reported in the Nature of a Substitute.", "reported"),
    ("Passed Senate", "passed_one"),
    ("Received in the Senate and Read twice and referred to the Committee.", "passed_one"),
    ("Presented to President.", "passed_both"),
    ("Became Public Law No: 119-21.", "law"),
    ("Public Law", "law"),
])
def test_classify_stage(text, stage):
    assert B.classify_stage(text) == stage


def test_stage_odds_rise_with_stage():
    order = ["introduced", "committee_action", "reported", "passed_one", "passed_both", "law"]
    odds = [B.STAGE_ODDS[s] for s in order]
    assert odds == sorted(odds) and odds[-1] == 1.0


def test_parse_relevant_companies():
    pairs = B.parse_relevant_companies(S4949_HTML)
    assert [t for t, _ in pairs] == ["AWK", "XYL"]
    assert pairs[0][1].startswith("American Water Works")
    assert B.parse_relevant_companies("<h3>Relevant Companies</h3><p>None found</p>") == []


def test_lobbying_links_pair_tickers_with_amounts():
    leg = pd.DataFrame([{"billID": "H.R.4776", "bill": "SPEED Act", "congress": "119",
                         "lobbyists": "{AEP,AMZN}", "lobbyingAmounts": "{100.0,250.5}",
                         "update": "Passed House", "actionDate": "2025-12-18",
                         "pageLink": "u"},
                        {"billID": "S.1", "bill": "None", "congress": "119", "lobbyists": "{}",
                         "lobbyingAmounts": "{}", "update": "", "actionDate": "2025-01-01",
                         "pageLink": ""}])
    links = B.lobbying_links(leg)
    assert links.ticker.tolist() == ["AEP", "AMZN"]
    assert links.lobbying_amount.tolist() == [100.0, 250.5]
    assert (links.stage == "passed_one").all() and (links.bill_key == "119-hr-4776").all()


def test_bill_tagged_uses_labels_and_stage_odds():
    rows = [{"congress": "119", "number": "4949", "type": "s", "clean_title": "WRDA",
             "stage": "Reported-in-Senate", "date": "2026-07-13", "tickers": ["AWK", "XYL"],
             "summary": S4949_HTML},
            {"congress": "119", "number": "9", "type": "hr", "clean_title": "Undated",
             "stage": "Engrossed-in-House", "date": None, "tickers": ["LMT"], "summary": ""}]
    labels = pd.DataFrame([{"bill_key": "119-s-4949", "ticker": "AWK", "direction": 1,
                            "confidence": 0.8, "rationale": "funds utility capex",
                            "labeled_by": "test", "labeled_at": "2026-12-18"}])
    ev = A.bill_tagged(rows, labels)
    assert ev.attrs["dropped_undated"] == 1
    awk = ev.set_index("ticker").loc["AWK"]
    assert awk.direction == 1.0 and awk.confidence == pytest.approx(0.8 * B.STAGE_ODDS["reported"])
    assert ev.set_index("ticker").loc["XYL"].direction == 0.0       # unlabeled
    assert (ev.known_time > ev.event_time).all()


# ---- adapters on mock data ------------------------------------------------------
def _mock_events():
    frames = {"congress": CLIENT.congress_trades(), "insider": CLIENT.insider_trades(),
              "gov_contracts": CLIENT.gov_contracts(), "lobbying": CLIENT.lobbying(),
              "inst_13f": CLIENT.inst_13f_changes(), "off_exchange": CLIENT.off_exchange(),
              "patents": CLIENT.patent_momentum(), "wsb": CLIENT.wsb_mentions()}
    return A.build(frames, legislation=CLIENT.legislation(), summaries=CLIENT.bill_summaries())


def test_build_covers_every_rest_dataset_and_validates():
    ev = _mock_events()
    expected = set(A.ADAPTERS) | {"bill_lobbying"}
    assert expected <= set(ev.dataset)
    assert (ev.known_time >= ev.event_time).all()
    assert ev.event_id.is_unique


def test_adapter_signs():
    ev = _mock_events()
    cong = ev[ev.dataset == "congress"]
    assert set(cong.direction) == {1.0, -1.0}
    assert (cong[cong.event_type == "purchase"].direction == 1).all()
    assert (ev[ev.dataset.isin(["lobbying", "wsb", "bill_lobbying"])].direction == 0).all()
    assert (ev[ev.dataset == "gov_contracts"].direction == 1).all()


def test_build_is_idempotent():
    a, b = _mock_events(), _mock_events()
    assert set(a.event_id) == set(b.event_id)


def test_off_exchange_zscore_ignores_the_current_day():
    days = pd.bdate_range("2026-01-01", periods=30)
    dpi = [0.5] * 29 + [0.9]
    noise = np.linspace(-0.01, 0.01, 29).tolist() + [0]
    oe = pd.DataFrame({"ticker": "AAA", "date": days,
                       "dpi": np.array(dpi) + np.array(noise)})
    ev = A.off_exchange(oe)
    assert len(ev) == 1 and ev.direction.iloc[0] == 1.0
    assert ev.known_time.iloc[0] == days[-1] + pd.Timedelta(days=1)


# ---- scoring --------------------------------------------------------------------
def test_net_exposure_is_point_in_time():
    ev = validate(pd.DataFrame([
        _row(event_id="a"),
        _row(event_id="b", ticker="BBB", direction=-1.0, known_time="2026-03-01",
             event_time="2026-02-01")]))
    early = net_exposure(ev, "2026-01-10")
    assert list(early.index) == ["AAA"]
    late = net_exposure(ev, "2026-03-02")
    assert late.loc["BBB", "net"] < 0 < late.loc["AAA", "net"]


def test_decay_halves_weight_each_half_life():
    ev = validate(pd.DataFrame([_row()]))
    w0 = net_exposure(ev, "2026-01-05", half_life_days=30).net.iloc[0]
    w30 = net_exposure(ev, "2026-02-04", half_life_days=30).net.iloc[0]
    assert w30 == pytest.approx(w0 / 2)


def test_company_card_and_signal():
    ev = _mock_events()
    card = company_card(ev, "lmt", pd.Timestamp.today())
    assert card["ticker"] == "LMT" and not card["by_dataset"].empty
    sig = ExposureSignal(ev).compute(pd.Timestamp.today())
    assert sig.score.between(0, 100).all()


# ---- event study ------------------------------------------------------------------
def _prices():
    idx = pd.bdate_range("2026-01-01", periods=40)
    up = 100 * np.cumprod([1.0] + [1.01] * 39)
    down = 100 * np.cumprod([1.0] + [0.99] * 39)
    return pd.DataFrame({"UP": up, "DOWN": down, "SPY": 100.0}, index=idx)


def test_event_returns_enter_the_day_after_known_time():
    p = _prices()
    ev = validate(pd.DataFrame([_row(ticker="UP", known_time=p.index[5], event_time=p.index[5])]))
    r = event_returns(ev, p, horizons=(5,))
    assert r.entry_date.iloc[0] == p.index[6]
    assert r.ar_5.iloc[0] == pytest.approx(1.01 ** 5 - 1)


def test_event_returns_nan_for_unpriced_or_late_events():
    p = _prices()
    ev = validate(pd.DataFrame([
        _row(event_id="a", ticker="ZZZ", known_time=p.index[2], event_time=p.index[2]),
        _row(event_id="b", ticker="UP", known_time=p.index[-2], event_time=p.index[-2])]))
    r = event_returns(ev, p, horizons=(5,))
    assert r.ar_5.isna().all()


def test_signed_returns_reward_correct_calls_both_ways():
    p = _prices()
    rows = []
    for i, d in enumerate(p.index[2:20:3]):
        rows.append(_row(event_id=f"u{i}", ticker="UP", direction=1.0, known_time=d, event_time=d))
        rows.append(_row(event_id=f"d{i}", ticker="DOWN", direction=-1.0, known_time=d, event_time=d))
    r = event_returns(validate(pd.DataFrame(rows)), p, horizons=(5,))
    s = summarize(r, 5, prices=p)
    assert s.loc["congress", "signed_mean"] > 0 and s.loc["congress", "hit_rate"] == 1.0


def test_collapse_merges_same_day_rows():
    ev = validate(pd.DataFrame([_row(event_id="a"), _row(event_id="b", direction=-1.0, magnitude=1.0)]))
    c = collapse(ev)
    assert len(c) == 1 and c.n_raw.iloc[0] == 2 and c.direction.iloc[0] == 1.0


def test_grade_scale_matches_notebook_10():
    assert [grade(t) for t in (3.2, 1.5, 0.2, -0.1, np.nan)] == ["A", "B", "C", "D", "n/a"]


# ---- bills named in lobbying filings ----------------------------------------------
def test_find_bill_refs_and_congress_inference():
    refs = B.find_bill_refs("H.R. 8800 - NDAA; S. 4784; HR 1968, P.L. 119-4; S Con Res 7; items 12")
    assert refs == [("hr", 8800), ("s", 4784), ("hr", 1968), ("sconres", 7)]
    assert B.congress_for("2025-02-01") == 119 and B.congress_for("2024-12-31") == 118


def test_lobbying_text_links_use_the_quarter_before_the_filing():
    lob = pd.DataFrame({"ticker": ["LMT"], "filing_date": [pd.Timestamp("2025-01-15")],
                        "amount": [1e6], "client": ["x"], "issue": ["Defense"],
                        "specific_issue": ["H.R. 8070 - NDAA FY2025"]})
    links = B.lobbying_text_links(lob)
    assert links.bill_key.tolist() == ["118-hr-8070"]       # Q4 2024 filing, 118th Congress


def test_bill_stages_link_only_on_prior_filings():
    lob = pd.DataFrame({"ticker": ["LMT", "RTX"],
                        "filing_date": pd.to_datetime(["2026-03-01", "2026-09-01"]),
                        "amount": [1e6, 2e6], "client": ["a", "b"], "issue": ["", ""],
                        "specific_issue": ["H.R. 101 - Defense Readiness Act"] * 2})
    summ = pd.DataFrame([{"congress": 119, "billType": "HR", "number": "101", "title": "DRA",
                          "lastAction": "Passed House", "lastActionDate": "2026-06-01"}])
    ev = A.bill_stages(lob, summ)
    assert ev.ticker.tolist() == ["LMT"]                    # RTX filed after the vote
    assert ev.event_type.iloc[0] == "passed_one" and ev.direction.iloc[0] == 0
    assert ev.confidence.iloc[0] == B.STAGE_ODDS["passed_one"]


def test_baseline_abs_uses_the_requested_horizon():
    from quant_research.exposure.events import baseline_abs
    p = _prices()
    one = baseline_abs(p, ["UP"], 1)
    five = baseline_abs(p, ["UP"], 5)
    assert one == pytest.approx(0.01) and five == pytest.approx(1.01 ** 5 - 1)


def test_known_time_is_day_resolution():
    out = validate(pd.DataFrame([_row(known_time="2026-01-05 22:21:20")]))
    assert out.known_time.iloc[0] == pd.Timestamp("2026-01-05")


def test_balancing_stops_a_busy_dataset_from_dominating():
    rows = [_row(event_id=f"f{i}", dataset="inst_13f", ticker="BUSY", magnitude=6.0) for i in range(50)]
    rows += [_row(event_id="q1", dataset="inst_13f", ticker="QUIET", magnitude=6.0)]
    rows += [_row(event_id="c1", dataset="congress", ticker="QUIET", magnitude=6.0),
             _row(event_id="c2", dataset="congress", ticker="BUSY", direction=-1.0, magnitude=6.0)]
    ev = validate(pd.DataFrame(rows))
    raw = net_exposure(ev, "2026-01-05", balance=False)
    bal = net_exposure(ev, "2026-01-05")
    assert raw.net.idxmax() == "BUSY"
    # balanced: each dataset adds at most a couple of units, so congress's split matters
    assert bal.loc["BUSY", "net"] - bal.loc["QUIET", "net"] < raw.loc["BUSY", "net"] - raw.loc["QUIET", "net"]


def test_drift_adjustment_removes_a_names_steady_outperformance():
    from quant_research.exposure.events import ticker_drift
    p = _prices()
    rows = [_row(event_id=f"u{i}", ticker="UP", direction=1.0, known_time=d, event_time=d)
            for i, d in enumerate(p.index[2:20:3])]
    r = event_returns(validate(pd.DataFrame(rows)), p, horizons=(5,))
    s = summarize(r, 5, drift=ticker_drift(p, 5, step=1))
    assert s.loc["congress", "signed_mean"] > 0.04
    assert abs(s.loc["congress", "adj_mean"]) < 0.01
