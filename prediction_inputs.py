from fastapi import HTTPException
from pydantic import BaseModel, Field

FEATURE_COLS = [
    "durasi_detik",
    "jam_upload",
    "hari_upload",
    "jumlah_hashtag",
    "historical_like_rate",
    "historical_comment_rate",
    "historical_share_rate",
]
RATE_KEYS = ("historical_like_rate", "historical_comment_rate", "historical_share_rate")


class PreviousVideo(BaseModel):
    views: int = Field(ge=0)
    likes: int = Field(ge=0)
    comments: int = Field(ge=0)
    shares: int = Field(ge=0)


class HistoryInput(BaseModel):
    historical_like_rate: float | None = Field(default=None, ge=0, le=1)
    historical_comment_rate: float | None = Field(default=None, ge=0, le=1)
    historical_share_rate: float | None = Field(default=None, ge=0, le=1)
    riwayat_video: list[PreviousVideo] | None = Field(default=None, max_length=500)


def resolve_history(payload: HistoryInput, metadata: dict, warnings: list[str]) -> tuple[dict, str]:
    explicit = [getattr(payload, key) for key in RATE_KEYS]
    if all(rate is not None for rate in explicit):
        return dict(zip(RATE_KEYS, explicit)), "manual_dari_pengguna"
    if any(rate is not None for rate in explicit):
        raise HTTPException(status_code=422, detail="Isi ketiga historical_*_rate sekaligus, atau kosongkan semuanya.")

    videos = payload.riwayat_video or []
    total_views = sum(video.views for video in videos)
    if total_views > 0:
        if len(videos) < 3:
            warnings.append("Riwayat video kurang dari 3; histori kurang stabil.")
        rates = [
            min(1.0, sum(getattr(video, field) for video in videos) / total_views)
            for field in ("likes", "comments", "shares")
        ]
        return dict(zip(RATE_KEYS, rates)), "dihitung_dari_riwayat_video"

    warnings.append("Histori akun tidak diberikan; memakai rata-rata global dari data training sehingga akurasi lebih rendah.")
    defaults = metadata.get("default_historical_rates") or {}
    rates = [float(defaults.get(field, 0.0)) for field in ("like", "comment", "share")]
    return dict(zip(RATE_KEYS, rates)), "default_global"


def history_response(rates: dict, source: str) -> dict:
    return {"sumber": source, **{key: round(rate, 6) for key, rate in rates.items()}}
