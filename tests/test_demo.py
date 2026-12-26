"""Public historical demo surface, without modifying the trained API contract."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

ROOT = Path(__file__).resolve().parents[1]
client = TestClient(app)


def test_demo_home_and_local_assets():
    response = client.get("/")
    assert response.status_code == 200
    assert "Historical model, not a live AQI service." in response.text
    assert "PM2.5 AQI sub-index" in response.text
    assert 'src="/demo-assets/demo.js"' in response.text
    assert 'href="/demo-assets/demo.css"' in response.text
    assert response.headers["x-content-type-options"] == "nosniff"
    assert "default-src 'self'" in response.headers["content-security-policy"]
    for asset in ("demo.css", "demo.js", "mark.svg"):
        assert client.get(f"/demo-assets/{asset}").status_code == 200


def test_demo_config_matches_recorded_example_and_model_metadata():
    response = client.get("/demo-config")
    assert response.status_code == 200
    result = response.json()
    example = json.loads((ROOT / "reports" / "api_example.json").read_text())
    metadata = json.loads((ROOT / "models" / "metadata.json").read_text())
    assert result["sample"] == example["request"]
    assert result["sample_actual_pm25"] == example["actual_pm25"]
    assert result["cities"] == metadata["cities"]
    assert result["model"]["comparison"] == metadata["comparison"]
    forecast = client.post("/predict", json=result["sample"])
    assert forecast.status_code == 200
    assert forecast.json() == example["response"]
    # Public API schema remains unchanged and excludes the demo internals.
    paths = client.get("/openapi.json").json()["paths"]
    assert set(paths) == {"/health", "/predict"}
