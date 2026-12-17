import pandas as pd

from src.transition import calculate_transition_matrix


def test_transition_counts():
    """確認轉移矩陣的方向與計數正確。"""

    df = pd.DataFrame({
        "datetime": pd.date_range(
            "2026-12-07 09:00",
            periods=4,
            freq="min",
        ),
        "pattern": [0, 0, 1, 7],
    })

    count, probability, summary = (
        calculate_transition_matrix(df)
    )

    # 0 -> 0
    assert count.loc[0, 0] == 1

    # 0 -> 1
    assert count.loc[0, 1] == 1

    # 1 -> 7
    assert count.loc[1, 7] == 1

    # 總共三次轉移
    assert count.to_numpy().sum() == 3

    # 型態 0 的轉移機率
    assert probability.loc[0, 0] == 0.5
    assert probability.loc[0, 1] == 0.5

    assert summary["實際轉移次數"] == 3


def test_transition_excludes_cross_day():
    """確認不計算跨交易日的轉移。"""

    df = pd.DataFrame({
        "datetime": [
            "2026-12-07 13:43:00",
            "2026-12-07 13:44:00",
            "2026-12-08 08:45:00",
            "2026-12-08 08:46:00",
        ],
        "pattern": [0, 1, 2, 3],
    })

    count, probability, summary = (
        calculate_transition_matrix(df)
    )

    # 只有 0 -> 1 和 2 -> 3
    assert count.loc[0, 1] == 1
    assert count.loc[2, 3] == 1

    assert count.to_numpy().sum() == 2
    assert summary["跨交易日排除數"] == 1
    assert summary["實際轉移次數"] == 2


def test_transition_excludes_time_gap():
    """確認不把非一分鐘間隔當成相鄰 K 棒。"""

    df = pd.DataFrame({
        "datetime": [
            "2026-12-07 09:00:00",
            "2026-12-07 09:01:00",
            "2026-12-07 09:03:00",
        ],
        "pattern": [0, 1, 2],
    })

    count, probability, summary = (
        calculate_transition_matrix(df)
    )

    # 只有 09:00 -> 09:01 可以計算
    assert count.loc[0, 1] == 1

    assert count.to_numpy().sum() == 1
    assert summary["非一分鐘間隔排除數"] == 1