import numpy as np
import pandas as pd


def calculate_indicators(
    df: pd.DataFrame,
    bb_window: int = 20,
    bb_num_std: float = 2.0,
    macd_fast: int = 12,
    macd_slow: int = 26,
    macd_signal: int = 9,
) -> pd.DataFrame:
    """
    計算每日獨立的 Bollinger Bands 與 MACD。

    設計原則：
    1. 每個交易日獨立計算，不延續前一交易日的 EMA。
    2. 所有指標只使用當前及過去的收盤價。
    3. 資料不足時保留 NaN，不使用 0 填補。
    4. 要求輸入資料依 datetime 升冪排列。
    """

    # --------------------------------------------------
    # 1. 檢查輸入資料
    # --------------------------------------------------

    required_columns = [
        "datetime",
        "close",
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"缺少必要欄位：{missing_columns}"
        )

    if bb_window <= 0:
        raise ValueError("bb_window 必須大於 0")

    if bb_num_std <= 0:
        raise ValueError("bb_num_std 必須大於 0")

    if not (
        0 < macd_fast < macd_slow
        and macd_signal > 0
    ):
        raise ValueError(
            "MACD 參數必須符合："
            "0 < macd_fast < macd_slow，"
            "且 macd_signal > 0"
        )

    result = df.copy().reset_index(drop=True)

    # 確保 datetime 是日期時間格式
    result["datetime"] = pd.to_datetime(
        result["datetime"],
        errors="coerce"
    )

    if result["datetime"].isna().any():
        raise ValueError("datetime 存在無法解析的資料")

    # 確保 close 是數值
    result["close"] = pd.to_numeric(
        result["close"],
        errors="coerce"
    )

    if result["close"].isna().any():
        raise ValueError("close 存在缺失或非數值資料")

    if not result["datetime"].is_monotonic_increasing:
        raise ValueError("資料必須依 datetime 升冪排序")

    if result["datetime"].duplicated().any():
        raise ValueError("datetime 存在重複時間")

    # --------------------------------------------------
    # 2. 建立指標欄位
    # --------------------------------------------------

    indicator_columns = [
        "bb_middle",
        "bb_upper",
        "bb_lower",
        "bb_width",
        "macd_line",  # 台灣看盤軟體常叫DIF 
        "macd_signal", # MACD 或 DEM
        "macd_histogram",  # OSC 或 柱狀圖
    ]

    for col in indicator_columns:
        result[col] = np.nan

    # --------------------------------------------------
    # 3. 按交易日期分組
    # --------------------------------------------------

    grouped = result.groupby(
        result["datetime"].dt.date,
        sort=False
    )

    for trading_date, group in grouped:

        close = group["close"]

        # ----------------------------------------------
        # 4. 計算 Bollinger Bands
        # ----------------------------------------------

        middle = close.rolling(
            window=bb_window,
            min_periods=bb_window
        ).mean()

        std = close.rolling(
            window=bb_window,
            min_periods=bb_window
        ).std(ddof=0) #母體標準差（Population Standard Deviation，分母為 N）

        upper = middle + bb_num_std * std

        lower = middle - bb_num_std * std

        # BB Width = (Upper - Lower) / Middle
        width = (
            (upper - lower)
            / middle.where(middle != 0)
        )

        # ----------------------------------------------
        # 5. 計算 MACD
        # ----------------------------------------------

        # EMA12
        # ewm 用來建立指數加權移動窗口（Exponentially Weighted Moving）
        # span	時間跨度（天數/期數)
        # adjust 設為 False 時會採用標準遞迴公式計算。確保算出來的 EMA 與券商看盤軟體一致，實際數值仍可能因不同看盤軟體的初始化方式而有差異。
        ema_fast = close.ewm(
            span=macd_fast,
            adjust=False
        ).mean()

        # EMA26
        ema_slow = close.ewm(
            span=macd_slow,
            adjust=False
        ).mean()

        # MACD Line = EMA12 - EMA26
        macd_raw = ema_fast - ema_slow

        # 前 macd_slow - 1 根不輸出 MACD
        macd_line = macd_raw.copy()
        # 當 macd_slow = 26 時，macd_slow - 1 是 25。在 Python 切片裡，:25 代表索引 0 到 24（共 25 根 K 線）
        # Signal EMA 從第一個有效 MACD 開始計算
        macd_line.iloc[:macd_slow - 1] = np.nan
        # 25: 代表從索引 25（第 26 根 K 線）一路到最後一筆。
        valid_macd = macd_raw.iloc[macd_slow - 1:]
        # Signal Line = MACD Line 的 EMA9。
        signal_line = valid_macd.ewm(
            span=macd_signal,
            adjust=False
        ).mean()

        # Signal 至少需要 macd_signal 個 MACD 值
        signal_line.iloc[:macd_signal - 1] = np.nan

        # Histogram = MACD Line - Signal Line
        # 因為 signal_line 前面有一段是 NaN，在 pandas 裡「數值減 NaN」結果還是 NaN；所以只有當 macd_line 與 signal_line 都有有效值時，histogram 才會有數值。
        histogram = macd_line - signal_line

        # ----------------------------------------------
        # 6. 將結果寫回 DataFrame
        # ----------------------------------------------

        result.loc[group.index, "bb_middle"] = middle

        result.loc[group.index, "bb_upper"] = upper

        result.loc[group.index, "bb_lower"] = lower

        result.loc[group.index, "bb_width"] = width

        result.loc[group.index, "macd_line"] = macd_line

        result.loc[group.index, "macd_signal"] = signal_line

        result.loc[group.index, "macd_histogram"] = histogram

    return result


# ------------------------------------------------------
# 7. 單獨執行時的測試程式
# ------------------------------------------------------

if __name__ == "__main__":

    from .data_loader import (
        load_market_data,
        validate_market_data,
    )

    file_path = (
        "data/input/"
        "TXFR1_1m_day_20261207-0845_20261211-1345.csv"
    )

    # 讀取資料
    df = load_market_data(file_path)

    # 資料品質檢查
    df = validate_market_data(df)

    # 計算指標
    result = calculate_indicators(df)

    # 顯示部分計算結果
    display_columns = [
        "datetime",
        "close",
        "bb_middle",
        "bb_upper",
        "bb_lower",
        "bb_width",
        "macd_line",
        "macd_signal",
        "macd_histogram",
    ]

    print("\n========== 指標計算結果 ==========")

    print(result[display_columns].head(40).to_string(index=False))

    # 統計每日有效指標數量
    print("\n========== 每日指標有效筆數 ==========")

    daily_counts = result.groupby(
        result["datetime"].dt.date
    )[
        [
            "bb_middle",
            "bb_width",
            "macd_line",
            "macd_signal",
            "macd_histogram",
        ]
    ].count()

    print(daily_counts)

    print("\n指標計算完成。")
