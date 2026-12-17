import pandas as pd


REQUIRED_COLUMNS = [
    "datetime",
    "open",
    "high",
    "low",
    "close",
    "volume",
]


def load_market_data(file_path: str) -> pd.DataFrame:
    """讀取台指期 OHLCV 歷史資料。"""

    if file_path.lower().endswith(".csv"):
        df = pd.read_csv(file_path)

    elif file_path.lower().endswith(".xlsx"):
        df = pd.read_excel(file_path, engine="openpyxl")

    elif file_path.lower().endswith(".xls"):
        df = pd.read_excel(file_path, engine="xlrd")

    else:
        raise ValueError("不支援的檔案格式")

    print("資料讀取成功，筆數：", len(df))

    return df


def validate_market_data(df: pd.DataFrame) -> pd.DataFrame:
    """檢查並標準化 OHLCV 資料，不自動刪除或修改異常資料。"""

    df = df.copy()

    # 1. 檢查必要欄位
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"缺少必要欄位：{missing_columns}"
        )

    df = df[REQUIRED_COLUMNS].copy()

    # 2. 日期時間轉換
    df["datetime"] = pd.to_datetime(
        df["datetime"],
        errors="coerce"
    )

    invalid_datetime = df["datetime"].isna()

    # 3. 數值欄位轉換
    numeric_columns = [
        "open", "high", "low", "close", "volume"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # 4. 缺失值檢查
    missing_values = df.isna().sum()
    missing_columns_count = missing_values[
        missing_values > 0
    ].to_dict()

    # 5. 重複時間檢查
    #keep=False 代表「第一筆和後續重複的那幾筆」全都算，不會漏掉原本那筆
    duplicate_time = df["datetime"].duplicated(
        keep=False
    ) & df["datetime"].notna()

    # 6. OHLC 完整資料檢查
    ohlc_columns = [
        "open", "high", "low", "close"
    ]

    complete_ohlc = df[ohlc_columns].notna().all(axis=1)

    invalid_ohlc = complete_ohlc & (
        (df["high"] < df[["open", "close"]].max(axis=1))
        | (df["low"] > df[["open", "close"]].min(axis=1))
        | (df["high"] < df["low"])
    )

    # 7. 台指期價格正值檢查
    invalid_price = complete_ohlc & (
        df[ohlc_columns].le(0).any(axis=1)
    )

    # 8. 成交量檢查
    invalid_volume = df["volume"] < 0

    # 9. 時間排序檢查
    is_sorted = df["datetime"].is_monotonic_increasing

    # 10. 時間間隔檢查
    sorted_df = df.dropna(
        subset=["datetime"]
    ).sort_values("datetime")

    time_diff = sorted_df["datetime"].diff()

    date_changed = (
        sorted_df["datetime"].dt.normalize()
        != sorted_df["datetime"].dt.normalize().shift(1)
    )

    long_interval = time_diff > pd.Timedelta(minutes=1)

    #session_gaps 同時符合「間隔大於 1 分鐘」且「日期有變動」。通常對應到跨日、跨交易時段或休市後重新接續的間隔。
    #intraday_gaps 同一天之內、但相鄰兩筆卻隔了超過 1 分鐘
    session_gaps = long_interval & date_changed
    intraday_gaps = long_interval & ~date_changed

    session_gap_count = int(session_gaps.sum())
    intraday_gap_count = int(intraday_gaps.sum())

    # 11. 建立必須停止分析的問題清單
    errors = []

    if invalid_datetime.any():
        errors.append(
            f"日期時間無法解析：{int(invalid_datetime.sum())} 筆"
        )

    if missing_values.sum() > 0:
        errors.append(
            f"資料存在缺失值：{missing_columns_count}"
        )

    if duplicate_time.any():
        errors.append(
            f"重複時間資料：{int(duplicate_time.sum())} 筆"
        )

    if invalid_ohlc.any():
        errors.append(
            f"OHLC 價格邏輯異常：{int(invalid_ohlc.sum())} 筆"
        )

    if invalid_price.any():
        errors.append(
            f"台指期價格小於或等於 0：{int(invalid_price.sum())} 筆"
        )

    if invalid_volume.any():
        errors.append(
            f"負成交量資料：{int(invalid_volume.sum())} 筆"
        )

    if not is_sorted:
        errors.append("資料時間未依照升冪排序")

    # 12. 輸出資料品質檢查結果
    print("\n========== 資料品質檢查 ==========")
    print("總筆數：", len(df))

    print("\n缺失值：")
    print(missing_values)

    print("\n日期時間轉換失敗：", int(invalid_datetime.sum()))
    print("重複時間資料：", int(duplicate_time.sum()))
    print("OHLC 邏輯異常：", int(invalid_ohlc.sum()))
    print("非正價格資料：", int(invalid_price.sum()))
    print("負成交量資料：", int(invalid_volume.sum()))
    print("原始時間是否已排序：", is_sorted)

    print("\n跨交易日時間間隔：", session_gap_count)
    print("同交易日超過 1 分鐘的間隔：", intraday_gap_count)

    print("\n最早時間：", df["datetime"].min())
    print("最晚時間：", df["datetime"].max())

    # 13. 顯示警告，但不因時間間隔而停止
    if session_gap_count > 0:
        print(
            f"\n[警告] 發現 {session_gap_count} 個跨交易日時間間隔。"
        )

    if intraday_gap_count > 0:
        print(
            f"[警告] 發現 {intraday_gap_count} 個同交易日時間缺口。"
        )

    # 14. 如果有重大資料問題，停止後續分析
    if errors:
        error_message = "\n".join(
            f"- {error}" for error in errors
        )

        raise ValueError(
            f"資料品質檢查失敗，停止後續分析：\n{error_message}"
        )

    print("\n資料品質檢查通過！")

    return df


if __name__ == "__main__":
    file_path = (
        "data/input/"
        "TXFR1_1m_day_20261207-0845_20261211-1345.csv"
    )

    df = load_market_data(file_path)
    df = validate_market_data(df)
