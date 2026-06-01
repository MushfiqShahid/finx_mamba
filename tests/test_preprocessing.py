"""CSV parsing and winsorization."""
import numpy as np
import pandas as pd
from utils.preprocessing import parse_nasdaq_csv, winsorize_train, apply_winsorize_bounds


def test_parse_nasdaq_csv(tmp_path):
    csv = tmp_path / "x.csv"
    csv.write_text(
        "Date,Close/Last,Volume,Open,High,Low\n"
        "05/18/2026,$200.00,1000000,$199,$201,$198\n"
        "05/17/2026,$198.50,1200000,$197,$199,$196\n"
        "05/16/2026,$197.00,900000,$196,$198,$195\n"
    )
    df = parse_nasdaq_csv(str(csv))
    # dates must be ascending after parsing
    assert list(df.index) == sorted(df.index)
    assert df["close"].iloc[0] == 197.0          # oldest first
    assert np.issubdtype(df["close"].dtype, np.number)
    assert (df["volume"] > 0).all()


def test_winsorize_bounds_clip():
    df = pd.DataFrame({"close": [1, 2, 3, 4, 1000.0]})
    wdf, bounds = winsorize_train(df, 0.0, 0.8, cols=["close"])
    assert "close" in bounds
    out = apply_winsorize_bounds(df.copy(), bounds)
    assert out["close"].max() <= df["close"].max()
