"""FastAPI Backend untuk Model Prediksi Views TikTok (Hugging Face Spaces).

Jalankan lokal:
    uvicorn app:app --host 0.0.0.0 --port 7860
"""
import hashlib
import json
import os
from contextlib import asynccontextmanager
from hmac import compare_digest
from math import expm1
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from fastapi import Body, Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from high_views import load_high_views, router as high_views_router
from prediction_inputs import FEATURE_COLS, HistoryInput, history_response, resolve_history
from safety import CaptionSafetyAnalyzer

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ["MODEL_PATH"]) if os.getenv("MODEL_PATH") else APP_DIR / "model_prediksi_views.pkl"
META_PATH = Path(os.environ["META_PATH"]) if os.getenv("META_PATH") else APP_DIR / "model_metadata.json"

FEATURE_LABELS_ID = {
    "durasi_detik": "durasi video",
    "jam_upload": "jam upload (WIB)",
    "hari_upload": "hari upload",
    "jumlah_hashtag": "jumlah hashtag",
    "historical_like_rate": "rasio like historis",
    "historical_comment_rate": "rasio komentar historis",
    "historical_share_rate": "rasio share historis",
}

STATE = {"model": None, "metadata": {}, "safety": None}

LIMITATIONS = [
    "Estimasi dipengaruhi keterbatasan fitur model. Algoritma dan tren TikTok juga memengaruhi views.",
    "Rentang estimasi berasal dari galat pada data uji. Hasil satu video dapat berada di luar rentang.",
    "Label potensi bersifat relatif terhadap sebaran prediksi pada data uji.",
    "Dataset tidak memiliki creator_id. Histori akun pada training memakai proksi dari nama sound.",
]

PREDICTION_FEATURE_EXAMPLE = {
    "durasi_detik": 30,
    "jam_upload": 18,
    "hari_upload": 4,
    "jumlah_hashtag": 2,
    "historical_like_rate": 0.04,
    "historical_comment_rate": 0.005,
    "historical_share_rate": 0.002,
}
PREDICTION_REQUEST_EXAMPLE = {
    **PREDICTION_FEATURE_EXAMPLE,
    "caption": "Nasi krawu enak untuk makan siang #kuliner #umkm",
}

PREDICTION_ERRORS = {
    401: {"description": "API key hilang atau salah."},
    503: {"description": "API key server belum dikonfigurasi atau model belum dimuat."},
}


class PredictViewsRequest(BaseModel):
    durasi_detik: int = Field(..., ge=10, le=180, description="Durasi video dalam detik (10-180)")
    jam_upload: int = Field(..., ge=0, le=23, description="Jam upload lokal WIB (0-23)")
    hari_upload: int = Field(..., ge=0, le=6, description="Hari upload (0=Senin .. 6=Minggu)")
    jumlah_hashtag: int = Field(..., ge=0, le=15, description="Jumlah hashtag pada caption (0-15)")
    historical_like_rate: float = Field(..., ge=0.0, le=1.0, description="Rasio Likes / Views terdahulu (0.00-1.00)")
    historical_comment_rate: float = Field(..., ge=0.0, le=1.0, description="Rasio Comments / Views terdahulu (0.00-1.00)")
    historical_share_rate: float = Field(..., ge=0.0, le=1.0, description="Rasio Shares / Views terdahulu (0.00-1.00)")
    caption: Optional[str] = Field(default=None, max_length=4000, description="Teks untuk fitur caption model")


class PredictViewsResponse(BaseModel):
    status: str
    estimasi_views: int
    mae_margin: str


class PredictViewsEnrichedRequest(HistoryInput):
    caption: Optional[str] = Field(default=None, max_length=4000, description="Teks opsional untuk prediksi, penghitungan hashtag, dan pemeriksaan caption")
    durasi_detik: int = Field(..., ge=10, le=180)
    jam_upload: int = Field(..., ge=0, le=23)
    hari_upload: int = Field(..., ge=0, le=6)
    jumlah_hashtag: Optional[int] = Field(default=None, ge=0, le=15, description="Otomatis dihitung dari caption jika kosong")


def _predict_raw(model, features: dict, caption: str | None) -> float:
    if isinstance(model, dict):
        row = pd.DataFrame([{**features, "caption": caption or ""}], columns=[*FEATURE_COLS, "caption"])
        return float(model["pipeline"].predict(row)[0])
    row = pd.DataFrame([features], columns=FEATURE_COLS)
    return float(model.predict(row)[0])


def _view_count(raw: float, log_target: bool) -> float:
    return max(0.0, expm1(raw) if log_target else raw)


def _estimate_range(raw: float, estimate: int, mae: int, metadata: dict, log_target: bool) -> dict:
    q10, q90 = metadata.get("residual_log_q10"), metadata.get("residual_log_q90")
    if log_target and q10 is not None and q90 is not None:
        bounds = sorted(round(_view_count(raw + quantile, True)) for quantile in (q10, q90))
        return {
            "min": bounds[0],
            "max": bounds[1],
            "keterangan": "Rentang empiris 10%–90% dari galat data uji pada skala log.",
        }
    return {"min": max(0, estimate - mae), "max": estimate + mae}


def _relative_potential(views: float, metadata: dict) -> str | None:
    cuts = metadata.get("pred_tercile_cuts")
    if not cuts:
        return None
    if views < cuts[0]:
        return "rendah"
    return "sedang" if views < cuts[1] else "tinggi"


def _compute_local_factors(feature_dict: dict, metadata: dict, top: int = 3) -> dict:
    """Menghitung kontribusi relatif fitur per video dari parameter surrogate linear explainer."""
    expl = metadata.get("local_explainer")
    if not expl:
        return {"meningkatkan_views": [], "menurunkan_views": []}

    effects = []
    for feat, mean_v, std_v, coef in zip(expl["features"], expl["means"], expl["stds"], expl["coefs"]):
        z = (float(feature_dict[feat]) - mean_v) / max(std_v, 1e-9)
        effects.append((FEATURE_LABELS_ID.get(feat, feat), z * coef))

    # Tambahkan efek hari upload terhadap rata-rata global
    day_key = str(int(feature_dict["hari_upload"]))
    day_avg = expl.get("weekday_avg_views", {}).get(day_key)
    global_avg = expl.get("global_avg_views")
    if day_avg is not None and global_avg is not None:
        effects.append((FEATURE_LABELS_ID["hari_upload"], float(day_avg - global_avg)))

    up = [name for name, eff in sorted(effects, key=lambda x: x[1], reverse=True) if eff > 1.0][:top]
    down = [name for name, eff in sorted(effects, key=lambda x: x[1]) if eff < -1.0][:top]
    return {"meningkatkan_views": up, "menurunkan_views": down}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        STATE["model"] = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
        STATE["metadata"] = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {}
        STATE["safety"] = CaptionSafetyAnalyzer()
        load_high_views(app)
        yield
    finally:
        STATE.update(model=None, metadata={}, safety=None)
        app.state.high_views_bundle = None
        app.state.high_views_metadata = {}


app = FastAPI(
    title="API Prediksi Views TikTok - Tim A26-CS172",
    version="2.0.0",
    description=(
        "API server-to-server untuk memperkirakan tayangan video TikTok dari rencana unggah "
        "dan rasio interaksi historis. NobNob menggunakan **POST /predict-views-enriched**.\n\n"
        "### Coba di Swagger\n"
        "1. Klik **Authorize** dan masukkan nilai API key. Swagger menambahkan awalan Bearer.\n"
        "2. Buka **POST /predict-views-enriched**, klik **Try it out**, lalu **Execute**.\n"
        "3. Periksa `estimasi_views` dan `rentang_estimasi`. Angka contoh bersifat ilustratif.\n\n"
        "Untuk integrasi server, kirim header `Authorization: Bearer <key>`. "
        "Endpoint `/health` dapat dipanggil tanpa key."
    ),
    openapi_tags=[
        {"name": "Prediksi", "description": "Inferensi dasar dan inferensi dengan analisis tambahan."},
        {"name": "Model", "description": "Pemeriksaan pemuatan model dan bobot fitur."},
        {"name": "Potensi views tinggi", "description": "Probabilitas views tinggi dan informasi model klasifikasi."},
    ],
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


prediction_bearer = HTTPBearer(auto_error=False, scheme_name="Prediction API key")


def require_prediction_key(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(prediction_bearer),
):
    expected = os.getenv("AI_PREDICTION_API_KEY", "").strip()
    if not expected:
        raise HTTPException(status_code=503, detail="Akses API prediksi belum dikonfigurasi.")
    if not credentials or not compare_digest(credentials.credentials.encode(), expected.encode()):
        raise HTTPException(
            status_code=401,
            detail="API key prediksi tidak valid.",
            headers={"WWW-Authenticate": "Bearer"},
        )

app.include_router(
    high_views_router,
    dependencies=[Depends(require_prediction_key)],
    responses=PREDICTION_ERRORS,
)

@app.get("/health", tags=["Model"], summary="Periksa apakah model sudah dimuat")
def health():
    return {
        "status": "ok" if STATE["model"] is not None else "model_missing",
        "model_loaded": STATE["model"] is not None,
    }

@app.get(
    "/feature-importance",
    tags=["Model"],
    summary="Lihat bobot fitur model",
    dependencies=[Depends(require_prediction_key)],
    responses=PREDICTION_ERRORS,
)
def feature_importance():
    """Mengembalikan bobot variabel global untuk disuntikkan ke sistem LLM Gen AI."""
    meta = STATE["metadata"]
    return {
        "status": "success",
        "feature_importance_pct": meta.get("feature_importance_pct", {}),
        "grouped_feature_importance_pct": meta.get("grouped_feature_importance_pct", {}),
        "grouped_permutation_importance": meta.get("grouped_permutation_importance", []),
    }


@app.post(
    "/predict-views",
    tags=["Prediksi"],
    summary="Hitung estimasi tayangan dasar",
    response_model=PredictViewsResponse,
    dependencies=[Depends(require_prediction_key)],
    responses=PREDICTION_ERRORS,
)
def predict_views(payload: PredictViewsRequest = Body(openapi_examples={
    "konten_kuliner": {"summary": "Rencana unggah video kuliner", "value": PREDICTION_REQUEST_EXAMPLE},
})):
    """Kembalikan estimasi tayangan dan margin galat rata-rata absolut (MAE)."""
    model = STATE["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="Model belum dimuat di server.")

    pred = _predict_raw(model, payload.model_dump(exclude={"caption"}), payload.caption)
    estimasi = round(_view_count(pred, isinstance(model, dict)))
    mae_margin_int = STATE["metadata"].get("mae_margin_int", 0)

    return PredictViewsResponse(
        status="success",
        estimasi_views=estimasi,
        mae_margin=f"±{mae_margin_int}",
    )


@app.post(
    "/predict-views-enriched",
    tags=["Prediksi"],
    summary="Hitung estimasi dan analisis konten",
    dependencies=[Depends(require_prediction_key)],
    responses={
        **PREDICTION_ERRORS,
        200: {
            "description": "Estimasi tayangan, rentang galat model, fitur yang digunakan, dan analisis konten.",
            "content": {"application/json": {"example": {
                "status": "success",
                "estimasi_views": 290,
                "mae_margin": "±147",
                "rentang_estimasi": {"min": 143, "max": 437},
                "features_used": PREDICTION_FEATURE_EXAMPLE,
                "factors": {"meningkatkan_views": [], "menurunkan_views": []},
                "caption_safety": None,
                "warnings": [],
                "llm_context": {
                    "global_feature_importance_pct": {},
                    "local_factors": {"meningkatkan_views": [], "menurunkan_views": []},
                    "brand_safe": None,
                },
                "model_version": "2.0.0",
                "input_hash": "0123456789abcdef",
            }}},
        },
    },
)
def predict_views_enriched(payload: PredictViewsEnrichedRequest = Body(openapi_examples={
    "konten_kuliner": {"summary": "Rencana unggah video kuliner", "value": PREDICTION_REQUEST_EXAMPLE},
})):
    """Endpoint yang digunakan NobNob. Caption opsional dipakai untuk prediksi dan pemeriksaan teks.

    Jam menggunakan WIB. Hari menggunakan kode 0 untuk Senin sampai 6 untuk Minggu.
    Untuk rasio historis, masukkan desimal seperti 0.04 untuk 4%.
    """
    model = STATE["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="Model belum dimuat di server.")

    raw_dict = payload.model_dump(exclude={"riwayat_video"} if payload.riwayat_video is None else None)
    input_hash = hashlib.sha256(
        json.dumps(raw_dict, sort_keys=True, default=str).encode()
    ).hexdigest()[:16]

    caption = raw_dict.get("caption")
    n_hashtags = raw_dict["jumlah_hashtag"]
    if n_hashtags is None:
        n_hashtags = min(caption.count("#"), 15) if isinstance(caption, str) else 0

    meta = STATE["metadata"]
    warnings = []
    rates, source = resolve_history(payload, meta, warnings)
    features = {
        "durasi_detik": raw_dict["durasi_detik"],
        "jam_upload": raw_dict["jam_upload"],
        "hari_upload": raw_dict["hari_upload"],
        "jumlah_hashtag": n_hashtags,
        **rates,
    }

    raw_prediction = _predict_raw(model, features, caption)
    log_target = isinstance(model, dict)
    views = _view_count(raw_prediction, log_target)
    estimasi = round(views)
    mae_margin_int = meta.get("mae_margin_int", 0)
    interval = _estimate_range(raw_prediction, estimasi, mae_margin_int, meta, log_target)
    potential = _relative_potential(views, meta)
    history = history_response(rates, source)

    if not meta.get("model_reliable_vs_baseline", meta.get("model_reliable", True)):
        warnings.append("Model belum mengalahkan baseline median pada evaluasi terakhir; anggap estimasi sebagai petunjuk kasar.")

    safety_res = None
    if caption is not None:
        if caption.strip() == "":
            warnings.append("Caption kosong. Menambahkan deskripsi singkat & 3-5 hashtag relevan dapat membantu distribusi konten.")
        elif STATE["safety"] is not None:
            safety_res = STATE["safety"].analyze(caption)
            if safety_res["has_profanity"]:
                kata = ", ".join(safety_res["flagged_words"])
                warnings.append(
                    f"Caption mengandung kata kasar/tidak pantas ({kata}). Berisiko merusak citra brand atau terkena pembatasan TikTok."
                )
            elif not safety_res["brand_safe"]:
                warnings.append(
                    "Caption terdeteksi bernada sangat negatif. Pertimbangkan merevisi kalimat agar lebih ramah untuk promosi UMKM."
                )

    if features["jumlah_hashtag"] == 0:
        warnings.append("Belum ada hashtag pada draf konten.")

    factors = _compute_local_factors(features, meta)

    return {
        "status": "success",
        "estimasi_views": estimasi,
        "mae_margin": f"±{mae_margin_int}",
        "rentang_estimasi": interval,
        "features_used": features,
        "factors": factors,
        "caption_safety": safety_res,
        "potensi_relatif": potential,
        "jumlah_hashtag_dipakai": n_hashtags,
        "history": history,
        "warnings": warnings,
        "llm_context": {
            "global_feature_importance_pct": meta.get("grouped_feature_importance_pct", {}),
            "local_factors": factors,
            "brand_safe": safety_res["brand_safe"] if safety_res else None,
            "ringkasan_input": {
                **{key: features[key] for key in FEATURE_COLS[:4]},
                "caption": caption or "",
                "histori": history,
            },
            "hasil_model": {
                "estimasi_views": estimasi,
                "rentang_estimasi": interval,
                "potensi_relatif": potential,
            },
            "kontribusi_kelompok_fitur": meta.get("grouped_permutation_importance", []),
            "metrik_model_test": meta.get("metrics_test"),
            "batasan": LIMITATIONS if log_target else [],
        },
        "model_version": meta.get("version"),
        "input_hash": input_hash,
    }
