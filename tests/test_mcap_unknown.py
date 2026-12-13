import pandas as pd
import run_exclude as rx


def _df(close):
    idx = pd.to_datetime(["2026-12-10", "2026-12-11"])
    return pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close}, index=idx)


def test_shares_x_close_pass_and_fail():
    ex, row = rx.mcap_decide("X", _df([9.0, 10.0]), {"X": 20e6})
    assert ex is False and row["mcap"] == 200e6 and row["source"] == "shares_x_close"
    ex, row = rx.mcap_decide("Y", _df([9.0, 4.0]), {"Y": 20e6})
    assert ex is True and row["reason"] == "shares_x_close<=100M" and row["bar_date"] == "2026-12-11"


def test_floor_is_strictly_greater_than_100m():
    assert rx.mcap_decide("E", _df([10.0, 10.0]), {"E": 10e6})[0] is True    # == 100M excluded
    assert rx.mcap_decide("E", _df([10.0, 10.01]), {"E": 10e6})[0] is False


def test_no_shares_or_no_close_excluded():
    ex, row = rx.mcap_decide("Z", _df([5.0, 5.0]), {})
    assert ex is True and row["reason"] == "no_shares"
    ex, row = rx.mcap_decide("W", None, {"W": 1e9})
    assert ex is True and row["reason"] == "no_close"


def test_reference_file_loads():
    sh = rx.load_shares()
    assert len(sh) > 9000 and sh["AA"] > 0 and "AAAA" not in sh


def test_audit_files(tmp_path):
    rows = [rx.mcap_decide("Z", _df([1.0, 1.0]), {})[1], rx.mcap_decide("X", _df([1.0, 10.0]), {"X": 20e6})[1]]
    rx.write_mcap_audit(rows, tmp_path)
    assert (tmp_path / "mcap_unknown_excluded.csv").read_text().splitlines() == ["symbol,reason", "Z,no_shares"]
    assert len((tmp_path / "mcap_audit.csv").read_text().splitlines()) == 3
