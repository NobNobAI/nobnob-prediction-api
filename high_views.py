import json
import os
from pathlib import Path
from statistics import median

import joblib
import pandas as pd
from fastapi import APIRouter, FastAPI, HTTPException, Request
from pydantic import Field

from prediction_inputs import FEATURE_COLS, HistoryInput, PreviousVideo, history_response, resolve_history

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("HIGH_MODEL_PATH") or APP_DIR / "model_potensi_views_tinggi.pkl")
META_PATH = Path(os.getenv("HIGH_META_PATH") or APP_DIR / "model_potensi_metadata.json")

VIEWS_FEATURE = "historical_median_views"
MAX_HISTORY_VIDEOS = 5

NOTES = [
    "Probabilitas dihitung dari data historis dan tidak menjamin hasil video tertentu.",
    "Definisi views tinggi memakai ambang yang diturunkan dari persentil data training.",
    "Dataset tidak memiliki creator_id. Histori akun pada training memakai proksi dari nama sound.",
]


class HighViewsRequest(HistoryInput):
    riwayat_video: list[PreviousVideo] | None = Field(
        default=None, max_length=500, description="Urutkan video dari terbaru ke terlama."
    )
    durasi_detik: int = Field(ge=10, le=180)
    jam_upload: int = Field(ge=0, le=23)
    hari_upload: int = Field(ge=0, le=6)
    caption: str = Field(default="", max_length=2200)
    jumlah_hashtag: int | None = Field(default=None, ge=0, le=15)


router = APIRouter(tags=["Potensi views tinggi"])


def load_high_views(app: FastAPI):
    app.state.high_views_bundle = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
    app.state.high_views_metadata = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {}


@router.get("/high-views-model-info", summary="Lihat informasi model potensi views tinggi")
def high_views_model_info(request: Request):
    state = request.app.state
    metadata = state.high_views_metadata
    return {
        "status": "success" if state.high_views_bundle is not None else "model_missing",
        "model_name": metadata.get("model_name"),
        "definisi_views_tinggi": metadata.get("high_views_definition"),
        "ambang_keputusan": metadata.get("decision_threshold"),
        "penanganan_ketidakseimbangan": metadata.get("class_imbalance_handling"),
        "keseimbangan_kelas": metadata.get("class_balance"),
        "metrik_test": metadata.get("metrics_test"),
        "fitur": metadata.get("features"),
        "fitur_views_historis": metadata.get("historical_views_feature"),
        "version": metadata.get("version"),
    }


@router.post("/predict-high-views", summary="Prediksi probabilitas views tinggi")
def predict_high_views(payload: HighViewsRequest, request: Request):
    state = request.app.state
    bundle = state.high_views_bundle
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model klasifikasi belum tersedia.")

    warnings = []
    hashtag = payload.jumlah_hashtag
    if hashtag is None:
        hashtag = min(15, payload.caption.count("#"))
        if not payload.caption.strip():
            warnings.append("Caption kosong; jumlah_hashtag dianggap 0.")

    metadata = state.high_views_metadata
    rates, source = resolve_history(payload, metadata, warnings)
    feature_cols = bundle.get("feature_cols", [*FEATURE_COLS, "caption"])
    uses_history_views = VIEWS_FEATURE in feature_cols
    positive_views = [video.views for video in (payload.riwayat_video or []) if video.views > 0]
    history_views = median(positive_views[:MAX_HISTORY_VIDEOS]) if positive_views else None
    if uses_history_views and history_views is None:
        warnings.append("Views historis tidak tersedia; fitur diisi oleh pipeline dari data pelatihan.")

    row = pd.DataFrame([{
        "durasi_detik": payload.durasi_detik,
        "jam_upload": payload.jam_upload,
        "hari_upload": payload.hari_upload,
        "jumlah_hashtag": hashtag,
        **rates,
        "caption": payload.caption,
        VIEWS_FEATURE: history_views if history_views is not None else float("nan"),
    }], columns=feature_cols)
    probability = float(bundle["pipeline"].predict_proba(row)[0, 1])
    threshold = float(bundle["threshold"])
    return {
        "status": "success",
        "probabilitas_views_tinggi": round(probability, 4),
        "kelas_prediksi": "tinggi" if probability >= threshold else "tidak_tinggi",
        "ambang_keputusan": round(threshold, 4),
        "definisi_views_tinggi": metadata.get("high_views_definition"),
        "jumlah_hashtag_dipakai": hashtag,
        "history": {
            **history_response(rates, source),
            VIEWS_FEATURE: history_views,
            "historical_median_views_used": uses_history_views,
        },
        "warnings": warnings,
        "catatan": NOTES,
    }
