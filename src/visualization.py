import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


PATTERN_VECTOR = {
    0: "000",
    1: "001",
    2: "010",
    3: "011",
    4: "100",
    5: "101",
    6: "110",
    7: "111",
}

def create_market_chart(df: pd.DataFrame, output_file: str = "market_chart.html"):
    """
    建立台指期五日行情與布林八種型態互動式圖表。

    Parameters
    ----------
    df : pd.DataFrame
        已完成指標計算及型態分類的行情資料。
    output_file : str
        輸出的 HTML 圖表路徑。
    """

    required_columns = [
        "datetime",
        "open",
        "high",
        "low",
        "close",
        "bb_upper",
        "bb_middle",
        "bb_lower",
        "pattern",
    ]

    # 檢查必要欄位是否存在
    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"缺少繪圖所需欄位：{missing_columns}"
        )

    # 複製資料，避免修改原始 DataFrame
    chart_df = df.copy()

    # 確保日期時間格式正確
    chart_df["datetime"] = pd.to_datetime(
        chart_df["datetime"],
        errors="coerce",
    )

    # 移除無法辨識日期時間的資料
    chart_df = chart_df.dropna(subset=["datetime"])

    # 依照時間排序
    chart_df = chart_df.sort_values("datetime").reset_index(drop=True)

    if chart_df.empty:
        raise ValueError("沒有可供繪圖的有效資料。")

    # 建立連續數字索引，避免跨交易日產生時間空白
    chart_df["chart_index"] = range(len(chart_df))

    # 建立等距交易時間軸標籤
    chart_df["chart_time"] = (
        chart_df["datetime"].dt.strftime("%Y-%m-%d %H:%M")
    )

    # 確認至少有一筆有效的 OHLC 資料
    if chart_df[["open", "high", "low", "close"]].isna().any().any():
        raise ValueError("OHLC 資料存在缺失值，無法繪製 K 線圖。")

    # 檢查 Pattern 是否為合法的八種型態
    valid_patterns = chart_df["pattern"].dropna()

    invalid_patterns = valid_patterns[
        ~valid_patterns.isin(PATTERN_VECTOR.keys())
    ]

    if not invalid_patterns.empty:
        raise ValueError(
            f"發現不合法的 Pattern：{invalid_patterns.unique().tolist()}"
        )

    # 將有效 Pattern 轉換為三位元 Vector
    chart_df["pattern_vector"] = (
        chart_df["pattern"].map(PATTERN_VECTOR)
    )

    # 依照交易日期分組
    chart_df["trading_date"] = chart_df["datetime"].dt.date

    # 找出每天最低價所在的資料列
    daily_low_indices = (
        chart_df.groupby("trading_date")["low"].idxmin()
    )

    # 取得每日最低點資料
    daily_lows = chart_df.loc[daily_low_indices].copy()

    # 建立單一 K 線圖表區域
    fig = make_subplots(
        rows=1,
        cols=1,
        subplot_titles=("Taiwan Futures - 5 Trading Days",),
    )

    # 加入台指期 K 線圖
    fig.add_trace(
        go.Candlestick(
            x=chart_df["chart_index"],
            open=chart_df["open"],
            high=chart_df["high"],
            low=chart_df["low"],
            close=chart_df["close"],
            customdata=chart_df[
                ["chart_time", "pattern", "pattern_vector"]
            ],
            hovertemplate=(
                "Time: %{customdata[0]}<br>"
                "Open: %{open:,.0f}<br>"
                "High: %{high:,.0f}<br>"
                "Low: %{low:,.0f}<br>"
                "Close: %{close:,.0f}<br>"
                "Pattern: %{customdata[1]}<br>"
                "Vector: %{customdata[2]}"
                "<extra></extra>"
            ),
            name="TX Futures",
            increasing_line_color="red",
            decreasing_line_color="green",
        ),
        row=1,
        col=1,
    )

    # 布林通道上軌
    fig.add_trace(
        go.Scatter(
            x=chart_df["chart_index"],
            y=chart_df["bb_upper"],
            mode="lines",
            name="BB Upper",
            line=dict(color="rgba(100, 149, 237, 0.7)", width=1),
        ),
        row=1,
        col=1,
    )

    # 布林通道中軌
    fig.add_trace(
        go.Scatter(
            x=chart_df["chart_index"],
            y=chart_df["bb_middle"],
            mode="lines",
            name="BB Middle",
            line=dict(color="orange", width=1.5),
        ),
        row=1,
        col=1,
    )

    # 布林通道下軌
    fig.add_trace(
        go.Scatter(
            x=chart_df["chart_index"],
            y=chart_df["bb_lower"],
            mode="lines",
            name="BB Lower",
            line=dict(color="rgba(100, 149, 237, 0.7)", width=1),
        ),
        row=1,
        col=1,
    )

    # 標示每日最低點
    fig.add_trace(
        go.Scatter(
            x=daily_lows["chart_index"],
            y=daily_lows["low"],
            mode="markers+text",
            name="Daily Low",
            text=[
                f"Low: {price:,.0f}"
                for price in daily_lows["low"]
            ],
            textposition="bottom center",
            marker=dict(
                color="blue",
                size=11,
                symbol="triangle-down",
            ),
            customdata=daily_lows[["chart_time"]],
            hovertemplate=(
                "Date: %{customdata[0]}<br>"
                "Daily Low: %{y:,.0f}"
                "<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )


    # 統計每個交易日的 X 軸起點與終點
    trading_days = (
        chart_df.groupby("trading_date")["chart_index"]
        .agg(["min", "max"])
        .reset_index()
    )

    # 計算每天的中心位置，作為日期標籤
    trading_days["center"] = (
        trading_days["min"] + trading_days["max"]
    ) / 2

    # 設定圖表外觀
    fig.update_layout(
        title={
            "text": "Taiwan Futures - 5 Trading Days Analysis",
            "x": 0.5,
            "xanchor": "center",
        },
        height=900,
        autosize=True,
        template="plotly_white",
        hovermode="x unified",
        dragmode="pan",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        margin=dict(
            l=80,
            r=40,
            t=100,
            b=80,
        ),
    )

    # 開放價格軸縮放
    fig.update_yaxes(
        fixedrange=False,
        autorange=True,
        row=1,
        col=1,
    )

    # 設定 X 軸日期標籤
    fig.update_xaxes(
        tickmode="array",
        tickvals=trading_days["center"].tolist(),
        ticktext=[
            day.strftime("%Y-%m-%d")
            for day in trading_days["trading_date"]
        ],
        tickangle=0,
        title_text="Trading Date",
        rangeslider=dict(
            visible=True,
            thickness=0.08,
        ),
        fixedrange=False,
        row=1,
        col=1,
    )

    # 標示交易日之間的分隔線
    for i in range(len(trading_days) - 1):
        separator_x = (
            trading_days.iloc[i]["max"]
            + trading_days.iloc[i + 1]["min"]
        ) / 2

        fig.add_vline(
            x=separator_x,
            line_dash="dash",
            line_color="gray",
            opacity=0.35,
            row=1,
            col=1,
        )

    # 輸出互動式 HTML
    fig.write_html(
        output_file,
        include_plotlyjs=True,
        config={
            "responsive": True,
            "scrollZoom": True,
            "displaylogo": False,
        },
    )

    print(f"圖表已輸出：{output_file}")

    return fig

if __name__ == "__main__":
    from pathlib import Path

    from .data_loader import load_market_data, validate_market_data
    from .indicators import calculate_indicators
    from .pattern import classify_patterns

    # 專案根目錄
    BASE_DIR = Path(__file__).resolve().parent.parent

    # 原始行情資料
    DATA_FILE = (
        BASE_DIR
        / "data"
        / "input"
        / "TXFR1_1m_day_20261207-0845_20261211-1345.csv"
    )

    # 輸出圖表路徑
    OUTPUT_FILE = BASE_DIR / "market_chart.html"

    # 讀取及驗證資料
    df = load_market_data(str(DATA_FILE))
    validate_market_data(df)

    # 計算技術指標
    df = calculate_indicators(df)

    # 分類八種型態
    df = classify_patterns(df)

    # 建立互動式圖表
    create_market_chart(
        df,
        output_file=str(OUTPUT_FILE),
    )