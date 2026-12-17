import numpy as np
import pandas as pd


PATTERN_NAMES = {
    0: "價格下方_動能非正_波動未擴張",
    1: "價格下方_動能非正_波動擴張",
    2: "價格下方_動能正向_波動未擴張",
    3: "價格下方_動能正向_波動擴張",
    4: "價格上方_動能非正_波動未擴張",
    5: "價格上方_動能非正_波動擴張",
    6: "價格上方_動能正向_波動未擴張",
    7: "價格上方_動能正向_波動擴張",
}


def classify_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """
    根據三個條件，將每根 K 棒分類成 000~111 八種型態。

    A: Close > BB Middle
    B: MACD Histogram > 0
    C: Current BB Width > Previous BB Width

    Pattern = A * 4 + B * 2 + C

    每個交易日獨立比較 BB Width。
    指標尚未有效時，Pattern 保留為 NaN。
    - A 觀察價格相對於近期平均位置，是價格位置資訊。
    - B 觀察 MACD Line 相對於 Signal 的強弱，是動能資訊。
    - C 觀察布林通道寬度的變化，是波動狀態資訊。
    """

    required_columns = [
        "datetime",
        "close",
        "bb_middle",
        "bb_width",
        "macd_histogram",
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

    result["datetime"] = pd.to_datetime(
        result["datetime"],
        errors="coerce"
    )

    if result["datetime"].isna().any():
        raise ValueError("datetime 存在無效資料")

    if not result["datetime"].is_monotonic_increasing:
        raise ValueError("資料必須依 datetime 升冪排序")

    # 確保計算欄位為數值
    numeric_columns = [
        "close",
        "bb_middle",
        "bb_width",
        "macd_histogram",
    ]

    for col in numeric_columns:
        result[col] = pd.to_numeric(
            result[col],
            errors="coerce"
        )

    # 建立每日分組
    daily_groups = result.groupby(
        result["datetime"].dt.date,
        sort=False
    )

    # 取得同一交易日的前一根 BB Width
    result["previous_bb_width"] = (
        daily_groups["bb_width"].shift(1)
    )

    # --------------------------------------------------
    # 條件 A：收盤價是否高於布林中軌
    # --------------------------------------------------

    result["condition_a"] = pd.Series(
        pd.NA,
        index=result.index,
        dtype="boolean"
    )

    valid_a = (
        result["close"].notna()
        & result["bb_middle"].notna()
    )

    result.loc[valid_a, "condition_a"] = (
        result.loc[valid_a, "close"]
        > result.loc[valid_a, "bb_middle"]
    )

    # --------------------------------------------------
    # 條件 B：MACD Histogram 是否大於 0
    # --------------------------------------------------

    result["condition_b"] = pd.Series(
        pd.NA,
        index=result.index,
        dtype="boolean"
    )

    valid_b = result["macd_histogram"].notna()

    result.loc[valid_b, "condition_b"] = (
        result.loc[valid_b, "macd_histogram"] > 0
    )

    # --------------------------------------------------
    # 條件 C：BB Width 是否比前一根擴大
    # --------------------------------------------------

    result["condition_c"] = pd.Series(
        pd.NA,
        index=result.index,
        dtype="boolean"
    )

    valid_c = (
        result["bb_width"].notna()
        & result["previous_bb_width"].notna()
    )

    result.loc[valid_c, "condition_c"] = (
        result.loc[valid_c, "bb_width"]
        > result.loc[valid_c, "previous_bb_width"]
    )

    # --------------------------------------------------
    # 組合三個條件，產生 Pattern
    # --------------------------------------------------

    valid_pattern = (
        valid_a
        & valid_b
        & valid_c
    )

    result["pattern"] = pd.Series(
        pd.NA,
        index=result.index,
        dtype="Int64"
    )

    a = result.loc[
        valid_pattern, "condition_a"
    ].astype(int)

    b = result.loc[
        valid_pattern, "condition_b"
    ].astype(int)

    c = result.loc[
        valid_pattern, "condition_c"
    ].astype(int)

    result.loc[valid_pattern, "pattern"] = (
        a * 4 + b * 2 + c
    )

    # 型態名稱
    result["pattern_name"] = result["pattern"].map(
        PATTERN_NAMES
    )

    return result


# ------------------------------------------------------
# 單獨執行測試
# ------------------------------------------------------

if __name__ == "__main__":

    from .data_loader import (
        load_market_data,
        validate_market_data,
    )

    from .indicators import calculate_indicators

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

    # 4. 分類八種型態
    result = classify_patterns(df)

    # 5. 顯示結果
    display_columns = [
        "datetime",
        "close",
        "bb_middle",
        "macd_histogram",
        "bb_width",
        "previous_bb_width",
        "condition_a",
        "condition_b",
        "condition_c",
        "pattern",
        "pattern_name",
    ]

    print("\n========== 八種型態分類結果 ==========")

    print(
        result[display_columns]
        .iloc[25:45]
        .to_string(index=False)
    )

    # 6. 統計八種型態數量
    print("\n========== 八種型態統計 ==========")

    pattern_counts = (
        result["pattern"]
        .value_counts()
        .reindex(range(8), fill_value=0)
        .sort_index()
    )

    print(pattern_counts)

    # 7. 統計每日有效型態數量
    print("\n========== 每日有效型態數量 ==========")

    daily_counts = result.groupby(
        result["datetime"].dt.date
    )["pattern"].count()

    print(daily_counts)

    print("\n型態分類完成。")
