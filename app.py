"""FastAPI Backend untuk Model Prediksi Views TikTok (Hugging Face Spaces).

Jalankan lokal:
    uvicorn app:app --host 0.0.0.0 --port 7860
"""
import hashlib
import json
import os
from contextlib import asynccontextmanager
from hmac import compare_digest
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from fastapi import Body, Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from safety import CaptionSafetyAnalyzer

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ["MODEL_PATH"]) if os.getenv("MODEL_PATH") else APP_DIR / "model_prediksi_views.pkl"
META_PATH = Path(os.environ["META_PATH"]) if os.getenv("META_PATH") else APP_DIR / "model_metadata.json"

FEATURE_COLS = [
    "durasi_detik",
    "jam_upload",
    "hari_upload",
    "jumlah_hashtag",
    "historical_like_rate",
    "historical_comment_rate",
    "historical_share_rate",
]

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


PREDICTION_EXAMPLE = {
    "durasi_detik": 30,
    "jam_upload": 18,
    "hari_upload": 4,
    "jumlah_hashtag": 2,
    "historical_like_rate": 0.04,
    "historical_comment_rate": 0.005,
    "historical_share_rate": 0.002,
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


class PredictViewsResponse(BaseModel):
    status: str
    estimasi_views: int
    mae_margin: str


class PredictViewsEnrichedRequest(BaseModel):
    caption: Optional[str] = Field(default=None, max_length=4000, description="Opsional: teks caption untuk ekstraksi # & cek brand safety")
    durasi_detik: int = Field(..., ge=10, le=180)
    jam_upload: int = Field(..., ge=0, le=23)
    hari_upload: int = Field(..., ge=0, le=6)
    jumlah_hashtag: Optional[int] = Field(default=None, ge=0, le=15, description="Otomatis dihitung dari caption jika kosong")
    historical_like_rate: float = Field(..., ge=0.0, le=1.0)
    historical_comment_rate: float = Field(..., ge=0.0, le=1.0)
    historical_share_rate: float = Field(..., ge=0.0, le=1.0)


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
    STATE["model"] = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
    STATE["metadata"] = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {}
    STATE["safety"] = CaptionSafetyAnalyzer()
    yield
    STATE["model"] = None
    STATE["metadata"] = {}
    STATE["safety"] = None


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
    "konten_kuliner": {"summary": "Rencana unggah video kuliner", "value": PREDICTION_EXAMPLE},
})):
    """Kembalikan estimasi tayangan dan margin galat rata-rata absolut (MAE)."""
    model = STATE["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="Model belum dimuat di server.")

    input_df = pd.DataFrame([payload.model_dump()], columns=FEATURE_COLS)
    pred = float(model.predict(input_df)[0])
    estimasi = max(0, int(round(pred)))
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
            "description": "Estimasi tayangan, rentang berbasis MAE, fitur yang digunakan, dan analisis konten.",
            "content": {"application/json": {"example": {
                "status": "success",
                "estimasi_views": 290,
                "mae_margin": "±147",
                "rentang_estimasi": {"min": 143, "max": 437},
                "features_used": PREDICTION_EXAMPLE,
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
    "konten_kuliner": {"summary": "Rencana unggah video kuliner", "value": PREDICTION_EXAMPLE},
})):
    """Endpoint yang digunakan NobNob. Tambahkan caption untuk pemeriksaan teks.

    Jam menggunakan WIB. Hari menggunakan kode 0 untuk Senin sampai 6 untuk Minggu.
    Untuk rasio historis, masukkan desimal seperti 0.04 untuk 4%.
    """
    model = STATE["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="Model belum dimuat di server.")

    raw_dict = payload.model_dump()
    input_hash = hashlib.sha256(
        json.dumps(raw_dict, sort_keys=True, default=str).encode()
    ).hexdigest()[:16]

    caption = raw_dict.get("caption")
    n_hashtags = raw_dict["jumlah_hashtag"]
    if n_hashtags is None:
        n_hashtags = min(caption.count("#"), 15) if isinstance(caption, str) else 0

    features = {
        "durasi_detik": raw_dict["durasi_detik"],
        "jam_upload": raw_dict["jam_upload"],
        "hari_upload": raw_dict["hari_upload"],
        "jumlah_hashtag": n_hashtags,
        "historical_like_rate": raw_dict["historical_like_rate"],
        "historical_comment_rate": raw_dict["historical_comment_rate"],
        "historical_share_rate": raw_dict["historical_share_rate"],
    }

    input_df = pd.DataFrame([features], columns=FEATURE_COLS)
    estimasi = max(0, int(round(float(model.predict(input_df)[0]))))
    meta = STATE["metadata"]
    mae_margin_int = meta.get("mae_margin_int", 0)

    warnings = []
    if not meta.get("model_reliable", True):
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
        "rentang_estimasi": {
            "min": max(0, estimasi - mae_margin_int),
            "max": estimasi + mae_margin_int,
        },
        "features_used": features,
        "factors": factors,
        "caption_safety": safety_res,
        "warnings": warnings,
        "llm_context": {
            "global_feature_importance_pct": meta.get("grouped_feature_importance_pct", {}),
            "local_factors": factors,
            "brand_safe": safety_res["brand_safe"] if safety_res else None,
        },
        "model_version": meta.get("version"),
        "input_hash": input_hash,
    }
