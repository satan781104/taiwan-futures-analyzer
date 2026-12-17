import pandas as pd

from src.pattern import classify_patterns


def test_all_eight_patterns():
    """確認八種二進位條件能正確轉換成 0~7。"""

    records = [{
        "datetime": pd.Timestamp("2026-12-07 09:00"),
        "close": 99,
        "bb_middle": 100,
        "bb_width": 0.3,
        "macd_histogram": -1,
    }]

    previous_width = 0.3

    for pattern_id in range(8):
        a = (pattern_id >> 2) & 1
        b = (pattern_id >> 1) & 1
        c = pattern_id & 1

        current_width = (
            previous_width + 0.1
            if c == 1
            else previous_width - 0.1
        )

        records.append({
            "datetime": pd.Timestamp("2026-12-07 09:00")
                        + pd.Timedelta(minutes=pattern_id + 1),
            "close": 101 if a else 99,
            "bb_middle": 100,
            "bb_width": current_width,
            "macd_histogram": 1 if b else -1,
        })

        previous_width = current_width

    df = pd.DataFrame(records)

    result = classify_patterns(df)

    assert pd.isna(result.loc[0, "pattern"])

    assert result.loc[1:, "pattern"].tolist() == list(range(8))



def test_pattern_does_not_cross_day():
    """確認每天第一根不會使用前一天的 BB Width。"""

    df = pd.DataFrame({
        "datetime": [
            "2026-12-07 13:43:00",
            "2026-12-07 13:44:00",
            "2026-12-08 08:45:00",
        ],
        "close": [101, 101, 101],
        "bb_middle": [100, 100, 100],
        "bb_width": [0.1, 0.2, 0.3],
        "macd_histogram": [1, 1, 1],
    })

    result = classify_patterns(df)

    assert pd.isna(result.loc[0, "pattern"])
    assert result.loc[1, "pattern"] == 7
    assert pd.isna(result.loc[2, "pattern"])