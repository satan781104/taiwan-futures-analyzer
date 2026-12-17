from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from .data_loader import (
    load_market_data,
    validate_market_data,
)
from .indicators import calculate_indicators
from .pattern import classify_patterns
from .transition import calculate_transition_matrix


# --------------------------------------------------
# 1. 建立 FastAPI 應用程式
# --------------------------------------------------

app = FastAPI(
    title="Taiwan Futures Analyzer API",
    description="台指期 1 分鐘歷史資料分析 API",
    version="1.0.0",
)


# --------------------------------------------------
# 2. 設定資料檔案路徑
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    BASE_DIR
    / "data"
    / "input"
    / "TXFR1_1m_day_20261207-0845_20261211-1345.csv"
)


# --------------------------------------------------
# 3. 資料品質摘要
# --------------------------------------------------

def get_data_quality_summary(df: pd.DataFrame) -> dict:
    """整理資料品質檢查結果，供 API 回傳。"""

    ohlc_columns = ["open", "high", "low", "close"]

    complete_ohlc = df[ohlc_columns].notna().all(axis=1)

    invalid_ohlc = complete_ohlc & (
        (df["high"] < df[["open", "close"]].max(axis=1))
        | (df["low"] > df[["open", "close"]].min(axis=1))
        | (df["high"] < df["low"])
    )

    invalid_price = complete_ohlc & (
        df[ohlc_columns].le(0).any(axis=1)
    )

    sorted_df = df.sort_values("datetime")

    time_diff = sorted_df["datetime"].diff()

    date_changed = (
        sorted_df["datetime"].dt.normalize()
        != sorted_df["datetime"].dt.normalize().shift(1)
    )

    long_interval = time_diff > pd.Timedelta(minutes=1)

    session_gaps = long_interval & date_changed
    intraday_gaps = long_interval & ~date_changed

    return {
        "total_rows": int(len(df)),

        "missing_values": {
            col: int(value)
            for col, value in df.isna().sum().items()
        },

        "duplicate_datetime": int(
            df["datetime"].duplicated(keep=False).sum()
        ),

        "invalid_ohlc": int(invalid_ohlc.sum()),

        "non_positive_price": int(invalid_price.sum()),

        "negative_volume": int(
            (df["volume"] < 0).sum()
        ),

        "datetime_sorted": bool(
            df["datetime"].is_monotonic_increasing
        ),

        "cross_day_gaps": int(session_gaps.sum()),

        "intraday_gaps": int(intraday_gaps.sum()),

        "start_datetime": str(df["datetime"].min()),

        "end_datetime": str(df["datetime"].max()),
    }



# --------------------------------------------------
# 4. 將 DataFrame 矩陣轉換成 JSON 可用格式
# --------------------------------------------------

def matrix_to_dict(matrix: pd.DataFrame) -> dict:
    """將矩陣轉換成字典，並將 NaN 轉成 None。"""

    clean_matrix = matrix.astype(object).where(
        pd.notna(matrix),
        None,
    )

    return clean_matrix.to_dict(orient="index")


# --------------------------------------------------
# 5. 首頁 API
# --------------------------------------------------

@app.get("/")
def read_root():
    return {
        "message": "Taiwan Futures Analyzer API",
        "status": "running",
    }


# --------------------------------------------------
# 6. 健康檢查 API
# --------------------------------------------------

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
    }


# --------------------------------------------------
# 7. 完整資料分析 API
# --------------------------------------------------

@app.get("/analyze")
def analyze_market_data():

    try:
        # Step 1：讀取資料
        df = load_market_data(str(DATA_FILE))

        # Step 2：資料品質檢查
        df = validate_market_data(df)

        data_quality = get_data_quality_summary(df)

        # Step 3：計算技術指標
        df = calculate_indicators(df)

        # Step 4：分類八種型態
        df = classify_patterns(df)

        # Step 5：計算型態轉移矩陣
        (
            count_matrix,
            probability_matrix,
            transition_summary,
        ) = calculate_transition_matrix(df)

        # Step 6：統計八種型態數量
        pattern_counts = (
            df["pattern"]
            .value_counts()
            .reindex(range(8), fill_value=0)
            .sort_index()
        )

        pattern_counts = {
            str(pattern_id): int(count)
            for pattern_id, count in pattern_counts.items()
        }

        # Step 7：統計每日有效型態數量
        daily_counts = (
            df.groupby(df["datetime"].dt.date)["pattern"]
            .count()
        )

        daily_pattern_counts = {
            str(date): int(count)
            for date, count in daily_counts.items()
        }

        # Step 8：整理 API 回傳結果
        return {
            "status": "success",

            "data_quality": data_quality,

            "pattern_statistics": {
                "total_valid_patterns": int(
                    df["pattern"].count()
                ),
                "pattern_counts": pattern_counts,
                "daily_pattern_counts": daily_pattern_counts,
            },

            "transition_summary": transition_summary,

            "transition_count_matrix": matrix_to_dict(
                count_matrix
            ),

            "transition_probability_matrix": matrix_to_dict(
                probability_matrix
            ),
        }

    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="找不到指定的歷史資料檔案",
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

# --------------------------------------------------
# 8. 指標 API
# --------------------------------------------------

@app.get("/indicators")
def get_indicators(
    limit: int = Query(default=20, ge=1, le=1000)
):
    """
    回傳最近 N 筆有效的 Bollinger Bands 與 MACD 指標資料。
    """

    try:
        # 1. 讀取原始資料
        df = load_market_data(str(DATA_FILE))

        # 2. 檢查資料品質
        df = validate_market_data(df)

        # 3. 計算技術指標
        df = calculate_indicators(df)

        # 4. 指定要回傳的欄位
        columns = [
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

        # 5. 只保留所有指標都有效的資料
        valid_df = df.dropna(subset=columns).copy()

        # 6. 依照時間排序，取最後 limit 筆
        valid_df = valid_df.sort_values("datetime")
        result_df = valid_df.tail(limit)

        # 7. 將資料轉換成 JSON 可以使用的格式
        records = []

        for _, row in result_df.iterrows():
            record = {
                "datetime": row["datetime"].strftime("%Y-%m-%d %H:%M:%S"),
                "close": float(row["close"]),
                "bb_middle": float(row["bb_middle"]),
                "bb_upper": float(row["bb_upper"]),
                "bb_lower": float(row["bb_lower"]),
                "bb_width": float(row["bb_width"]),
                "macd_line": float(row["macd_line"]),
                "macd_signal": float(row["macd_signal"]),
                "macd_histogram": float(row["macd_histogram"]),
            }

            records.append(record)

        # 8. 回傳 API 結果
        return {
            "status": "success",
            "requested_limit": limit,
            "returned_rows": len(records),
            "data": records,
        }

    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="找不到指定的歷史資料檔案",
        )

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )