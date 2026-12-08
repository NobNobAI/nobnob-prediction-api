import hashlib
import json

import pytest
from httpx import ASGITransport, AsyncClient

from app import app
from app_sidequest import app as sidequest_app

BASE = {"durasi_detik": 30, "jam_upload": 19, "hari_upload": 5}
RATES = {"historical_like_rate": 0.08, "historical_comment_rate": 0.01, "historical_share_rate": 0.006}
CAPTION = "Nasi krawu enak #nasikrawu #kuliner"
VIDEOS = [
    {"views": 1000, "likes": 100, "comments": 10, "shares": 5},
    {"views": 3000, "likes": 200, "comments": 20, "shares": 25},
    {"views": 1000, "likes": 100, "comments": 10, "shares": 10},
]
KEY = "test-prediction-key"
pytestmark = pytest.mark.anyio


@pytest.fixture(scope="module")
def anyio_backend():
    return "asyncio"


@pytest.fixture(scope="module")
async def client():
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            yield client


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("AI_PREDICTION_API_KEY", KEY)


@pytest.fixture
def headers():
    return {"Authorization": f"Bearer {KEY}"}


async def test_health_is_public(client):
    response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}
    assert sidequest_app is app


@pytest.mark.parametrize(("method", "path", "payload"), [
    ("GET", "/feature-importance", None),
    ("POST", "/predict-views", {**BASE, **RATES, "jumlah_hashtag": 2}),
    ("POST", "/predict-views-enriched", {**BASE, **RATES}),
    ("GET", "/high-views-model-info", None),
    ("POST", "/predict-high-views", BASE),
])
async def test_protected_routes(client, monkeypatch, method, path, payload):
    for headers in ({}, {"Authorization": "Bearer salah"}):
        response = await client.request(method, path, headers=headers, json=payload)
        assert response.status_code == 401
        assert response.headers["WWW-Authenticate"] == "Bearer"
    monkeypatch.delenv("AI_PREDICTION_API_KEY")
    assert (await client.request(method, path, json=payload)).status_code == 503


@pytest.mark.parametrize("caption", [{}, {"caption": CAPTION}])
async def test_basic_contract(client, headers, caption):
    response = await client.post("/predict-views", headers=headers, json={**BASE, **RATES, "jumlah_hashtag": 2, **caption})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"status", "estimasi_views", "mae_margin"}
    assert isinstance(body["estimasi_views"], int) and body["estimasi_views"] >= 0


async def test_enriched_existing_client_contract(client, headers):
    payload = {**BASE, **RATES, "caption": CAPTION, "jumlah_hashtag": None}
    response = await client.post("/predict-views-enriched", headers=headers, json=payload)
    assert response.status_code == 200
    body = response.json()
    assert set(body) >= {
        "status", "estimasi_views", "mae_margin", "rentang_estimasi", "features_used", "factors",
        "caption_safety", "warnings", "llm_context", "model_version", "input_hash",
    }
    assert body["input_hash"] == hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    assert body["caption_safety"]["brand_safe"]
    assert body["features_used"] == {**BASE, **RATES, "jumlah_hashtag": 2}
    assert body["history"]["sumber"] == "manual_dari_pengguna"
    assert body["potensi_relatif"] in {"rendah", "sedang", "tinggi"}
    assert body["rentang_estimasi"]["min"] <= body["estimasi_views"] <= body["rentang_estimasi"]["max"]


@pytest.mark.parametrize("path", ["/predict-views-enriched", "/predict-high-views"])
async def test_history_resolution(client, headers, path):
    body = (await client.post(path, headers=headers, json={**BASE, "caption": CAPTION, "riwayat_video": VIDEOS})).json()
    assert body["history"]["sumber"] == "dihitung_dari_riwayat_video"
    assert body["history"]["historical_like_rate"] == pytest.approx(400 / 5000)
    assert body["jumlah_hashtag_dipakai"] == 2
    body = (await client.post(path, headers=headers, json=BASE)).json()
    assert body["history"]["sumber"] == "default_global"
    assert body["warnings"]
    assert (await client.post(path, headers=headers, json={**BASE, "historical_like_rate": 0.05})).status_code == 422
    assert (await client.post(path, headers=headers, json={**BASE, "durasi_detik": 5})).status_code == 422


async def test_model_information_and_classifier(client, headers):
    importance = (await client.get("/feature-importance", headers=headers)).json()
    assert set(importance) >= {"status", "feature_importance_pct", "grouped_feature_importance_pct"}
    assert importance["grouped_permutation_importance"]

    info = (await client.get("/high-views-model-info", headers=headers)).json()
    assert info["status"] == "success"
    assert info["definisi_views_tinggi"]["views_minimum"] > 0
    assert "PR_AUC" in info["metrik_test"]

    body = (await client.post("/predict-high-views", headers=headers, json={**BASE, **RATES, "caption": CAPTION})).json()
    assert 0 <= body["probabilitas_views_tinggi"] <= 1
    assert body["kelas_prediksi"] in {"tinggi", "tidak_tinggi"}
    assert body["history"]["sumber"] == "manual_dari_pengguna"


async def test_classifier_uses_five_latest_positive_view_counts(client, headers):
    values = [0, 820000, 1250000, 2400000, 970000, 1800000, 9000000]
    videos = [{"views": views, "likes": 0, "comments": 0, "shares": 0} for views in values]
    response = await client.post(
        "/predict-high-views",
        headers=headers,
        json={**BASE, **RATES, "riwayat_video": videos},
    )
    assert response.status_code == 200
    history = response.json()["history"]
    assert history["sumber"] == "manual_dari_pengguna"
    assert history["historical_median_views"] == 1250000
    assert history["historical_median_views_used"] is True
