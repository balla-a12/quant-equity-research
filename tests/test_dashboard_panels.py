import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "dashboard"))
import panels


def test_config_falls_back_to_prior(tmp_path):
    cfg = panels.load_config(str(tmp_path / "missing.json"))
    assert cfg["source"] == "prior" and "gov_contracts" not in cfg["weights"]


def test_config_reads_fitted_weights(tmp_path):
    p = tmp_path / "w.json"
    p.write_text(json.dumps({"weights": {"insider": 0.6, "congress": 0.4},
                             "method": "coverage_adjusted", "source": "evidence"}))
    assert panels.load_config(str(p))["weights"] == {"insider": 0.6, "congress": 0.4}


def test_ranking_keeps_gov_contracts_as_context():
    r = panels.composite_ranking(panels.build_client(False))
    assert "gov_contracts (context)" in r and "gov_contracts" not in r
    assert r.score.between(0, 100).all()
