import numpy as np
import pandas as pd


PATTERN_IDS = list(range(8))


def calculate_transition_matrix(df: pd.DataFrame):
    """
    建立 8x8 型態轉移矩陣。

    矩陣方向：
    row    = 目前型態 (t)
    column = 下一根型態 (t+1)

    只計算符合以下條件的轉移：
    1. 兩筆資料屬於同一交易日。
    2. 兩筆資料時間差恰好為 1 分鐘。
    3. 兩筆資料都有有效 Pattern。
    """

    required_columns = [
        "datetime",
        "pattern",
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"缺少必要欄位：{missing_columns}"
        )

    result = df.copy().reset_index(drop=True)

    # 1. 檢查日期時間
    result["datetime"] = pd.to_datetime(
        result["datetime"],
        errors="coerce"
    )

    if result["datetime"].isna().any():
        raise ValueError("datetime 存在無效資料")

    if not result["datetime"].is_monotonic_increasing:
        raise ValueError("資料必須依 datetime 升冪排序")

    if result["datetime"].duplicated().any():
        raise ValueError("datetime 存在重複時間")

    # 2. 檢查 Pattern
    pattern_numeric = pd.to_numeric(
        result["pattern"],
        errors="coerce"
    )

    valid_pattern_values = (
        pattern_numeric.dropna().between(0, 7)
        & (pattern_numeric.dropna() % 1 == 0)
    )

    if not valid_pattern_values.all():
        raise ValueError(
            "Pattern 必須是 0 到 7 之間的整數"
        )

    result["pattern"] = pattern_numeric.astype("Int64")

    # 3. 建立相鄰資料配對
    current = result.iloc[:-1].reset_index(drop=True)
    next_row = result.iloc[1:].reset_index(drop=True)

    if len(current) == 0:
        raise ValueError("資料不足，無法計算轉移矩陣")

    current_time = current["datetime"]
    next_time = next_row["datetime"]

    # 是否為同一交易日
    same_day = (
        current_time.dt.date == next_time.dt.date
    )

    # 時間差是否恰好為 1 分鐘
    one_minute = (
        (next_time - current_time)
        == pd.Timedelta(minutes=1)
    )

    # 目前與下一根是否都有有效 Pattern
    both_patterns_valid = (
        current["pattern"].notna()
        & next_row["pattern"].notna()
    )

    # 4. 篩選符合條件的轉移
    valid_transitions = (
        same_day
        & one_minute
        & both_patterns_valid
    )

    current_patterns = (
        current.loc[valid_transitions, "pattern"]
        .astype(int)
        .to_numpy()
    )

    next_patterns = (
        next_row.loc[valid_transitions, "pattern"]
        .astype(int)
        .to_numpy()
    )

    # 5. 建立 8x8 次數矩陣
    count_array = np.zeros(
        (8, 8),
        dtype=int
    )

    np.add.at(
        count_array,
        (current_patterns, next_patterns),
        1
    )

    count_matrix = pd.DataFrame(
        count_array,
        index=PATTERN_IDS,
        columns=PATTERN_IDS,
    )

    count_matrix.index.name = "目前型態"
    count_matrix.columns.name = "下一根型態"

    # 6. 計算每一列的轉移機率
    #把每一列（同一種「目前型態 t」）加總，代表從這個型態出發總共發生過幾次有效轉移
    row_totals = count_matrix.sum(axis=1)
    #axis=0（最容易混淆的參數）：• 在這裡，axis=0 的意思是「將 row_totals 沿著垂直方向（Index / 列索引）對齊」。
    # 簡單來說，就是讓 count_matrix 的第 0 列除以 row_totals 的第 0 個值，第 1 列除以 row_totals 的第 1 個值，依此類推。
    probability_matrix = count_matrix.div(
        row_totals.replace(0, np.nan),
        axis=0
    )

    # 7. 統計被排除的資料配對
    total_pairs = len(current)

    cross_day_pairs = (~same_day).sum()

    same_day_non_1min_pairs = (
        same_day & ~one_minute
    ).sum()

    invalid_pattern_pairs = (
        same_day
        & one_minute
        & ~both_patterns_valid
    ).sum()

    used_transitions = valid_transitions.sum()

    summary = {
        "相鄰資料配對總數": int(total_pairs),
        "跨交易日排除數": int(cross_day_pairs),
        "非一分鐘間隔排除數": int(
            same_day_non_1min_pairs
        ),
        "無效型態排除數": int(
            invalid_pattern_pairs
        ),
        "實際轉移次數": int(used_transitions),
    }

    return (
        count_matrix,
        probability_matrix,
        summary,
    )


# ------------------------------------------------------
# 單獨執行測試
# ------------------------------------------------------

if __name__ == "__main__":

    from .data_loader import (
        load_market_data,
        validate_market_data,
    )

    from .indicators import calculate_indicators

    from .pattern import classify_patterns

    file_path = (
        "data/input/"
        "TXFR1_1m_day_20261207-0845_20261211-1345.csv"
    )

    # 1. 讀取資料
    df = load_market_data(file_path)

    # 2. 檢查資料
    df = validate_market_data(df)

    # 3. 計算指標
    df = calculate_indicators(df)

    # 4. 分類型態
    df = classify_patterns(df)

    # 5. 計算轉移矩陣
    (
        count_matrix,
        probability_matrix,
        summary,
    ) = calculate_transition_matrix(df)

    # 6. 顯示轉移統計
    print("\n========== 轉移資料檢查 ==========")

    for key, value in summary.items():
        print(f"{key}：{value}")

    print("\n========== 8x8 轉移次數矩陣 ==========")

    print(count_matrix)

    print("\n========== 8x8 轉移機率矩陣 ==========")

    print(
        probability_matrix
        .round(4)
        .fillna(0)
    )

    # 7. 驗證矩陣總數
    print("\n========== 矩陣驗證 ==========")

    print(
        "矩陣總轉移次數：",
        int(count_matrix.to_numpy().sum())
    )

    print(
        "實際轉移次數：",
        summary["實際轉移次數"]
    )

    print(
        "每種型態的轉移次數："
    )

    print(count_matrix.sum(axis=1))

    print("\n轉移矩陣計算完成。")
