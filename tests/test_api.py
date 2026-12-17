import pandas as pd
import pytest

from fastapi.testclient import TestClient

from src import main


client = TestClient(main.app)


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_analyze_endpoint():
    response = client.get("/analyze")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "success"

    # 確認原始資料筆數
    assert data["data_quality"]["total_rows"] == 1500

    # 確認有效型態總數
    assert data["pattern_statistics"]["total_valid_patterns"] == 1335

    # 確認八種型態數量
    expected_counts = {
        "0": 230,
        "1": 326,
        "2": 159,
        "3": 20,
        "4": 81,
        "5": 20,
        "6": 235,
        "7": 264,
    }

    assert data["pattern_statistics"]["pattern_counts"] == expected_counts

    # 確認轉移次數
    assert data["transition_summary"]["實際轉移次數"] == 1330

    # 確認矩陣總數
    total_transitions = sum(
        sum(row.values())
        for row in data["transition_count_matrix"].values()
    )

    assert total_transitions == 1330
def test_indicators_endpoint_default_limit():
    """確認預設回傳 20 筆有效指標資料。"""

    response = client.get("/indicators")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "success"
    assert data["requested_limit"] == 20
    assert data["returned_rows"] == 20
    assert len(data["data"]) == 20


def test_indicators_endpoint_custom_limit():
    """確認可以自行指定回傳筆數。"""

    response = client.get("/indicators?limit=50")

    assert response.status_code == 200

    data = response.json()

    assert data["requested_limit"] == 50
    assert data["returned_rows"] == 50
    assert len(data["data"]) == 50

    # 確認資料按照時間由舊到新排列
    timestamps = [
        row["datetime"]
        for row in data["data"]
    ]

    assert timestamps == sorted(timestamps)


def test_indicators_endpoint_invalid_limit():
    """確認不合法的 limit 會被拒絕。"""

    response = client.get("/indicators?limit=0")

    assert response.status_code == 422


@pytest.mark.parametrize(
    "endpoint",
    ["/analyze", "/indicators"],
)
def test_api_file_not_found(endpoint, tmp_path, monkeypatch):
    """確認資料檔不存在時，API 回傳 HTTP 404。"""

    missing_file = tmp_path / "missing.csv"

    monkeypatch.setattr(
        main,
        "DATA_FILE",
        missing_file,
    )

    response = client.get(endpoint)

    assert response.status_code == 404
    assert "找不到" in response.json()["detail"]


@pytest.mark.parametrize(
    "endpoint",
    ["/analyze", "/indicators"],
)
def test_api_invalid_data(endpoint, tmp_path, monkeypatch):
    """確認資料品質不合格時，API 回傳 HTTP 400。"""

    invalid_file = tmp_path / "invalid.csv"

    # 故意建立缺少 volume 欄位的 CSV
    invalid_df = pd.DataFrame({
        "datetime": ["2026-12-07 08:45:00"],
        "open": [28000],
        "high": [28010],
        "low": [27990],
        "close": [28005],
    })

    invalid_df.to_csv(
        invalid_file,
        index=False,
    )

    monkeypatch.setattr(
        main,
        "DATA_FILE",
        invalid_file,
    )

    response = client.get(endpoint)

    assert response.status_code == 400
    assert response.json()["detail"]


def test_api_invalid_data_returns_error_detail(tmp_path, monkeypatch):
    """確認 API 回傳的錯誤訊息能指出缺少的欄位。"""

    invalid_file = tmp_path / "invalid.csv"

    invalid_df = pd.DataFrame({
        "datetime": ["2026-12-07 08:45:00"],
        "open": [28000],
        "high": [28010],
        "low": [27990],
        "close": [28005],
    })

    invalid_df.to_csv(
        invalid_file,
        index=False,
    )

    monkeypatch.setattr(
        main,
        "DATA_FILE",
        invalid_file,
    )

    response = client.get("/analyze")

    assert response.status_code == 400
    assert "volume" in response.json()["detail"]
