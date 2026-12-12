import pandas as pd
import run_exclude as rx


def _df(close):
    idx = pd.to_datetime(["2026-12-10", "2026-12-11"])
    return pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close}, index=idx)


def test_yahoo_cap_known_unchanged():
    assert rx.mcap_decide("A", 50e6, _df([1, 1]), {}) == (True, None)
    assert rx.mcap_decide("A", 200e6, _df([1, 1]), {}) == (False, None)


def test_unknown_shares_x_close():
    ex, row = rx.mcap_decide("X", None, _df([9.0, 10.0]), {"X": 20e6})
    assert ex is False and row["mcap"] == 200e6 and row["source"] == "shares_x_close"
    ex, row = rx.mcap_decide("Y", None, _df([9.0, 4.0]), {"Y": 20e6})
    assert ex is True and row["reason"] == "shares_x_close<100M"
    assert row["bar_date"] == "2026-12-11"


def test_unknown_no_shares_excluded():
    ex, row = rx.mcap_decide("Z", None, _df([5.0, 5.0]), {})
    assert ex is True and row["reason"] == "no_shares"
    ex, row = rx.mcap_decide("W", None, None, {"W": 1e9})
    assert ex is True and row["reason"] == "no_close"


def test_reference_file_loads():
    sh = rx.load_shares()
    assert len(sh) > 8000 and sh["AA"] > 0 and "AAAA" not in sh


def test_audit_files(tmp_path):
    rows = [rx.mcap_decide("Z", None, None, {})[1], rx.mcap_decide("X", None, _df([1.0, 10.0]), {"X": 20e6})[1]]
    rx.write_mcap_audit(rows, tmp_path)
    assert (tmp_path / "mcap_unknown_excluded.csv").read_text().splitlines() == ["symbol,reason", "Z,no_shares"]
    assert len((tmp_path / "mcap_audit_unknown.csv").read_text().splitlines()) == 3
