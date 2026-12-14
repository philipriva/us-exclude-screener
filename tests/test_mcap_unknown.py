import pandas as pd
import pytest
import run_exclude as rx


def _df(close):
    idx = pd.to_datetime(["2026-12-10", "2026-12-11"])
    return pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close}, index=idx)


def _ref(mcap=None, shares=None):
    return {"mcap": mcap, "shares": shares}


def test_market_cap_usd_wins_when_ratio_in_band():
    # shares x close = 1e8*... ; ratio = (4e9/4e7)/100 = 1.0 -> market_cap
    ex, row = rx.mcap_decide("MANU", _df([100.0, 100.0]), {"MANU": _ref(4e9, 4e7)})
    assert ex is False and row["source"] == "market_cap_usd" and row["basis"] == "market_cap"
    assert row["ratio"] == pytest.approx(1.0)


def test_market_cap_usd_needs_no_close_or_shares():
    ex, row = rx.mcap_decide("X", None, {"X": _ref(5e8, None)})
    assert ex is False and row["source"] == "market_cap_usd" and row["ratio"] is None
    ex, row = rx.mcap_decide("X", _df([1.0, 1.0]), {"X": _ref(5e7, None)})
    assert ex is True and row["reason"] == "market_cap_usd<=100M"


def test_fallback_shares_x_close():
    ex, row = rx.mcap_decide("X", _df([9.0, 10.0]), {"X": _ref(None, 20e6)})
    assert ex is False and row["mcap"] == 200e6 and row["source"] == "shares_x_close" and row["basis"] == "shares_x_close"
    ex, row = rx.mcap_decide("Y", _df([9.0, 4.0]), {"Y": _ref(None, 20e6)})
    assert ex is True and row["reason"] == "shares_x_close<=100M" and row["bar_date"] == "2026-12-11"


def test_floor_is_strictly_greater_than_100m():
    assert rx.mcap_decide("E", _df([10.0, 10.0]), {"E": _ref(None, 10e6)})[0] is True
    assert rx.mcap_decide("E", _df([10.0, 10.01]), {"E": _ref(None, 10e6)})[0] is False
    assert rx.mcap_decide("E", None, {"E": _ref(1e8, None)})[0] is True
    assert rx.mcap_decide("E", None, {"E": _ref(1e8 + 1, None)})[0] is False


def test_neither_or_no_close_excluded():
    ex, row = rx.mcap_decide("Z", _df([5.0, 5.0]), {})
    assert ex is True and row["reason"] == "no_mcap_no_shares" and row["basis"] == "neither"
    ex, row = rx.mcap_decide("W", None, {"W": _ref(None, 1e9)})
    assert ex is True and row["reason"] == "no_close"


# ---- ratio bands: ratio = (market_cap_usd / shares) / close ------------------------------
def _band(ratio, shares=1e6, close=100.0):
    cap = ratio * close * shares
    return rx.mcap_decide("B", _df([close, close]), {"B": _ref(cap, shares)}), cap


def test_ratio_below_half_uses_shares_x_close():
    # MXE-like: ref cap 54.7M, shares x close 215M -> ratio 0.254 -> shares x close -> passes
    ex, row = rx.mcap_decide("MXE", _df([12.43, 12.43]), {"MXE": _ref(54679197, 17311121)})
    assert row["ratio"] == pytest.approx(0.2541, abs=1e-3)
    assert row["basis"] == "anomaly<0.5" and row["source"] == "shares_x_close" and ex is False
    # anomalous and shares x close also small -> excluded
    ex, row = rx.mcap_decide("S", _df([1.0, 1.0]), {"S": _ref(1e6, 5e7)})
    assert row["basis"] == "anomaly<0.5" and ex is True
    # FULC-like: ref 9.9M, shares x close 297M -> passes
    ex, row = rx.mcap_decide("FULC", _df([3.89, 3.89]), {"FULC": _ref(9904189, 76381948)})
    assert ex is False and row["basis"] == "anomaly<0.5"


def test_ratio_boundaries_inclusive_band():
    (ex, row), _ = _band(0.5)
    assert row["ratio"] == pytest.approx(0.5) and row["basis"] == "market_cap"       # 0.5 is in band
    (ex, row), _ = _band(0.4999)
    assert row["basis"] == "anomaly<0.5"
    (ex, row), _ = _band(2.0)
    assert row["ratio"] == pytest.approx(2.0) and row["basis"] == "market_cap"       # 2 is in band
    (ex, row), _ = _band(2.0001)
    assert row["basis"] == "market_cap" and row["source"] == "market_cap_usd"        # >2 keeps market cap


def test_ratio_above_two_keeps_market_cap_even_if_shares_x_close_small():
    # dual-class like: ref cap 4B, listed-class shares x close only 40M (ratio 100)
    ex, row = rx.mcap_decide("UHAL", _df([4.0, 4.0]), {"UHAL": _ref(4e9, 1e7)})
    assert ex is False and row["source"] == "market_cap_usd" and row["ratio"] == pytest.approx(100.0)


def test_pcf_like_in_band_stays_excluded():
    ex, row = rx.mcap_decide("PCF", _df([5.04, 5.04]), {"PCF": _ref(94330908, 26081799)})
    assert 0.5 <= row["ratio"] <= 2 and row["basis"] == "market_cap" and ex is True


# ---- warrant / unit / right ----------------------------------------------------------------
@pytest.mark.parametrize("sym,name,kind", [
    ("DJTWW", "Trump Media & Technology Group Corp. - Warrants", "warrant"),
    ("MOBBW", "Mobilicom Limited - Warrants", "warrant"),
    ("RGTIW", "Rigetti Computing, Inc.  - Redeemable warrants, each whole warrant exercisable", "warrant"),
    ("ALFUU", "Centurion Acquisition Corp. - Unit", "unit"),
    ("BLUWU", "Blue Water Acquisition Corp. III - Unit.", "unit"),
    ("AACPR", "Apogee Acquisition Corp - Rights", "right"),
    ("GENVR", "Gen Digital Inc. - Contingent Value Rights", "right"),
    ("HCICR", "Hennessy Capital Investment Corp. VIII - Share Rights", "right"),
    ("VSECU", "VSE Corporation - Tangible Equity Units", "unit"),
    ("PPLC", "PPL Corporation Corporate Units", "unit"),
    ("ESBA", "Empire State Realty OP, L.P. Series ES Operating Partnership Units Representing Limited Partnership Interests", "unit"),
    ("FISK", "Empire State Realty OP, L.P. Series 250 Operating Partnership Units Representing Limited Partnership Interests", "unit"),
    ("OGCP", "Empire State Realty OP, L.P. Series 60 Operating Partnership Units Representing Limited Partnership Interests", "unit"),
])
def test_classify_wur_positive(sym, name, kind):
    assert rx.classify_wur(sym, name) == kind


@pytest.mark.parametrize("sym,name", [
    ("ET", "Energy Transfer LP Common Units"),
    ("MPLX", "MPLX LP Common Units Representing Limited Partner Interests"),
    ("AB", "AllianceBernstein Holding L.P.  Units"),
    ("CEF", "Sprott Physical Gold and Silver Trust Units"),
    ("AMX", "America Movil, S.A.B. de C.V. American Depositary Shares (each representing the right to receive twenty (20) Series B Shares"),
    ("BSBR", "Banco Santander Brasil SA American Depositary Shares, each representing one unit"),
    ("NEN", "New England Realty Associates Limited Partnership Class A Depositary Receipts Evidencing Units of Limited Partnership"),
    ("AAPL", "Apple Inc. - Common Stock"),
])
def test_classify_wur_negative(sym, name):
    assert rx.classify_wur(sym, name) is None


def test_classify_wur_symbol_suffix_fallback():
    assert rx.classify_wur("WENC-R", "") == "right" and rx.classify_wur("UAC-W", "") == "warrant"
    assert rx.classify_wur("SOUL-U", "") == "unit" and rx.classify_wur("BRK-B", "") is None


def test_wur_excluded_and_never_uses_market_cap():
    # parent's market cap (5B) must not be used for a warrant
    ex, row = rx.mcap_decide("DJTWW", _df([1.485, 1.485]), {"DJTWW": _ref(5e9, 14375000)}, "warrant")
    assert ex is True and row["basis"] == "warrant-unit-right" and row["source"] == "none" and row["mcap"] is None
    ex, row = rx.mcap_decide("ESBA", _df([4.83, 4.83]), {"ESBA": _ref(1.3e9, 1.5e7)}, "unit")
    assert ex is True and row["reason"] == "wur_unit"


def test_reference_file_loads():
    ref = rx.load_reference()
    assert len(ref) > 9000 and "AAAA" not in ref
    assert ref["AA"]["mcap"] > 0 and ref["AA"]["shares"] > 0
    assert ref["UHAL-B"]["mcap"] > 1e9          # "." -> "-"
    assert sum(1 for v in ref.values() if v["mcap"]) > 5000
    assert len(rx.load_shares()) > 9000


def test_audit_files(tmp_path):
    rows = [rx.mcap_decide("Z", _df([1.0, 1.0]), {})[1],
            rx.mcap_decide("X", _df([1.0, 10.0]), {"X": _ref(None, 20e6)})[1],
            rx.mcap_decide("M", None, {"M": _ref(2e9, None)})[1],
            rx.mcap_decide("WW", _df([1.0, 1.0]), {"WW": _ref(2e9, 1e6)}, "warrant")[1]]
    rx.write_mcap_audit(rows, tmp_path)
    assert (tmp_path / "mcap_unknown_excluded.csv").read_text().splitlines() == ["symbol,reason", "Z,no_mcap_no_shares"]
    lines = (tmp_path / "mcap_audit.csv").read_text().splitlines()
    assert len(lines) == 5 and lines[0].endswith("basis,ratio,sec_type,market_cap_usd")
    assert any(",market_cap_usd," in l and ",market_cap," in l for l in lines)
    assert (tmp_path / "mcap_wur_excluded.csv").read_text().splitlines()[1].startswith("WW,warrant")
