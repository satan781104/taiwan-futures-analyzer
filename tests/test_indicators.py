import pandas as pd

from src.indicators import calculate_indicators


def create_test_data(days=1, rows_per_day=50):
    records = []

    for day in range(days):
        start = pd.Timestamp("2026-12-07") + pd.Timedelta(days=day)

        for i in range(rows_per_day):
            records.append({
                "datetime": start + pd.Timedelta(
                    hours=8,
                    minutes=45 + i
                ),
                "close": 40000 + day * 100 + i * 2,
            })

    return pd.DataFrame(records)


def test_indicator_valid_counts():
    """確認指標有效筆數符合暖機規則。"""

    df = create_test_data()

    result = calculate_indicators(df)

    assert result["bb_middle"].count() == 31
    assert result["bb_width"].count() == 31
    assert result["macd_line"].count() == 25
    assert result["macd_signal"].count() == 17
    assert result["macd_histogram"].count() == 17


def test_indicators_do_not_use_future_data():
    """增加未來資料，不應改變先前已計算的指標。"""

    df = create_test_data(rows_per_day=50)

    original = calculate_indicators(df)

    # 只取前 40 根重新計算
    shortened = calculate_indicators(
        df.iloc[:40].copy()
    )

    columns = [
        "bb_middle",
        "bb_upper",
        "bb_lower",
        "bb_width",
        "macd_line",
        "macd_signal",
        "macd_histogram",
    ]

    for col in columns:
        pd.testing.assert_series_equal(
            original.loc[:39, col].reset_index(drop=True),
            shortened[col].reset_index(drop=True),
            check_names=False,
        )


def test_indicators_reset_each_day():
    """確認每天都會重新暖機。"""

    df = create_test_data(
        days=2,
        rows_per_day=50,
    )

    result = calculate_indicators(df)

    daily_counts = result.groupby(
        result["datetime"].dt.date
    )["bb_middle"].count()

    assert daily_counts.tolist() == [31, 31]
