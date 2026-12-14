import pandas as pd
import run_exclude as rx


def _df(close):
    idx = pd.to_datetime(["2026-12-10", "2026-12-11"])
    return pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close}, index=idx)


def _ref(mcap=None, shares=None):
    return {"mcap": mcap, "shares": shares}


def test_market_cap_usd_wins_over_shares_x_close():
    # shares x close would be 1e6 (<=100M) but reference market cap says 4B -> pass (dual-class case)
    ex, row = rx.mcap_decide("MANU", _df([1.0, 1.0]), {"MANU": _ref(4e9, 1e6)})
    assert ex is False and row["source"] == "market_cap_usd" and row["mcap"] == 4e9
    # reverse: reference market cap small, shares x close large -> excluded (reference cap decides)
    ex, row = rx.mcap_decide("S", _df([100.0, 100.0]), {"S": _ref(5e7, 1e8)})
    assert ex is True and row["reason"] == "market_cap_usd<=100M"


def test_market_cap_usd_needs_no_close():
    ex, row = rx.mcap_decide("X", None, {"X": _ref(5e8, None)})
    assert ex is False and row["source"] == "market_cap_usd"


def test_fallback_shares_x_close():
    ex, row = rx.mcap_decide("X", _df([9.0, 10.0]), {"X": _ref(None, 20e6)})
    assert ex is False and row["mcap"] == 200e6 and row["source"] == "shares_x_close"
    ex, row = rx.mcap_decide("Y", _df([9.0, 4.0]), {"Y": _ref(None, 20e6)})
    assert ex is True and row["reason"] == "shares_x_close<=100M" and row["bar_date"] == "2026-12-11"


def test_floor_is_strictly_greater_than_100m():
    assert rx.mcap_decide("E", _df([10.0, 10.0]), {"E": _ref(None, 10e6)})[0] is True
    assert rx.mcap_decide("E", _df([10.0, 10.01]), {"E": _ref(None, 10e6)})[0] is False
    assert rx.mcap_decide("E", None, {"E": _ref(1e8, None)})[0] is True
    assert rx.mcap_decide("E", None, {"E": _ref(1e8 + 1, None)})[0] is False


def test_neither_or_no_close_excluded():
    ex, row = rx.mcap_decide("Z", _df([5.0, 5.0]), {})
    assert ex is True and row["reason"] == "no_mcap_no_shares" and row["source"] == "none"
    ex, row = rx.mcap_decide("W", None, {"W": _ref(None, 1e9)})
    assert ex is True and row["reason"] == "no_close"


def test_reference_file_loads():
    ref = rx.load_reference()
    assert len(ref) > 9000 and "AAAA" not in ref
    assert ref["AA"]["mcap"] > 0 and ref["AA"]["shares"] > 0
    assert ref["UHAL-B"]["mcap"] > 1e9          # "." -> "-"
    assert sum(1 for v in ref.values() if v["mcap"]) > 5000
    assert len(rx.load_shares()) > 9000


def test_audit_files(tmp_path):
    rows = [rx.mcap_decide("Z", _df([1.0, 1.0]), {})[1], rx.mcap_decide("X", _df([1.0, 10.0]), {"X": _ref(None, 20e6)})[1],
            rx.mcap_decide("M", None, {"M": _ref(2e9, None)})[1]]
    rx.write_mcap_audit(rows, tmp_path)
    assert (tmp_path / "mcap_unknown_excluded.csv").read_text().splitlines() == ["symbol,reason", "Z,no_mcap_no_shares"]
    lines = (tmp_path / "mcap_audit.csv").read_text().splitlines()
    assert len(lines) == 4 and any(",market_cap_usd," in l for l in lines)
