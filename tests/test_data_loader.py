import pandas as pd
import pytest

from src.data_loader import validate_market_data


def make_valid_df():
    """建立三筆正常的 OHLCV 測試資料。"""

    return pd.DataFrame({
        "datetime": pd.to_datetime([
            "2026-12-07 09:00:00",
            "2026-12-07 09:01:00",
            "2026-12-07 09:02:00",
        ]),
        "open": [100, 102, 101],
        "high": [105, 106, 104],
        "low": [95, 99, 98],
        "close": [102, 101, 103],
        "volume": [100, 120, 110],
    })


def test_valid_data_passes():
    """正常資料應該通過檢查。"""

    df = make_valid_df()

    result = validate_market_data(df)

    assert len(result) == 3


def test_missing_required_column():
    """缺少必要欄位應該停止分析。"""

    df = make_valid_df()
    df = df.drop(columns=["volume"])

    with pytest.raises(ValueError, match="缺少必要欄位"):
        validate_market_data(df)


def test_invalid_datetime():
    """日期時間無法解析應該停止分析。"""

    df = make_valid_df()

    df["datetime"] = df["datetime"].astype(str)
    df.loc[0, "datetime"] = "invalid_datetime"

    with pytest.raises(ValueError, match="日期時間無法解析"):
        validate_market_data(df)


def test_missing_value():
    """數值欄位有缺失值應該停止分析。"""

    df = make_valid_df()
    df.loc[0, "close"] = None

    with pytest.raises(ValueError, match="資料存在缺失值"):
        validate_market_data(df)


def test_duplicate_datetime():
    """出現重複時間應該停止分析。"""

    df = make_valid_df()
    df.loc[1, "datetime"] = df.loc[0, "datetime"]

    with pytest.raises(ValueError, match="重複時間資料"):
        validate_market_data(df)


def test_invalid_ohlc():
    """High 低於 Open 應該停止分析。"""

    df = make_valid_df()
    df.loc[0, "high"] = 99

    with pytest.raises(ValueError, match="OHLC 價格邏輯異常"):
        validate_market_data(df)


def test_non_positive_price():
    """台指期價格小於或等於 0 應該停止分析。"""

    df = make_valid_df()
    df.loc[0, "open"] = 0

    with pytest.raises(ValueError, match="價格小於或等於 0"):
        validate_market_data(df)


def test_negative_volume():
    """負成交量應該停止分析。"""

    df = make_valid_df()
    df.loc[0, "volume"] = -1

    with pytest.raises(ValueError, match="負成交量資料"):
        validate_market_data(df)


def test_unsorted_datetime():
    """時間沒有升冪排序應該停止分析。"""

    df = make_valid_df()

    df.loc[1, "datetime"] = pd.Timestamp("2026-12-07 09:02:00")
    df.loc[2, "datetime"] = pd.Timestamp("2026-12-07 09:01:00")

    with pytest.raises(ValueError, match="未依照升冪排序"):
        validate_market_data(df)


def test_intraday_gap_only_warns(capsys):
    """同一天有時間缺口，只警告，不停止分析。"""

    df = make_valid_df()

    df.loc[1, "datetime"] = pd.Timestamp("2026-12-07 09:03:00")
    df.loc[2, "datetime"] = pd.Timestamp("2026-12-07 09:04:00")

    result = validate_market_data(df)

    captured = capsys.readouterr()

    assert len(result) == 3
    assert "同交易日超過 1 分鐘的間隔： 1" in captured.out
    assert "資料品質檢查通過！" in captured.out
