"""Layer Brand Safety & Sentimen Caption UMKM (diadaptasi dari notebook sebelumnya).

Mode default: ringan & instan di CPU (regex profanity + leksikon sentimen Indonesia).
Opsional    : aktifkan RoBERTa Sentiment via use_roberta=True atau env ENABLE_ROBERTA_SENTIMENT=true.
"""
import os
import re

SENTIMENT_MODEL = "w11wo/indonesian-roberta-base-sentiment-classifier"

PROFANITY_WORDS = {
    "tai", "taik", "anjing", "anjir", "anjay", "anjg", "babi", "bangsat",
    "bgst", "bajingan", "brengsek", "goblok", "tolol", "bodoh", "bego",
    "kampret", "kontol", "memek", "ngentot", "jancok", "jancuk", "cuk",
    "asu", "bangke", "keparat", "sampah", "bacot", "bacod", "setan",
    "iblis", "sialan", "pecundang",
}

NEGATIVE_WORDS = {
    "jelek", "buruk", "parah", "kecewa", "menyesal", "nyesel", "zonk", "bau",
    "basi", "busuk", "pahit", "hambar", "mahal", "penipu", "tipu", "scam",
    "bohong", "palsu", "rusak", "kotor", "jijik", "kapok", "payah", "gagal",
    "rugi", "lambat", "lelet", "kasar", "judes", "mengecewakan",
}

NEGATIVE_PHRASES = (
    "kagak enak", "gak enak", "ga enak", "tidak enak", "nggak enak",
    "jangan beli", "tidak recommended", "gak recommended", "tidak layak",
)

POSITIVE_WORDS = {
    "enak", "lezat", "mantap", "mantul", "nagih", "murah", "promo", "diskon",
    "ramah", "cepat", "recommended", "rekomen", "bagus", "keren", "juara",
    "segar", "fresh", "terbaik", "favorit", "laris", "berkah", "spesial",
}

PROFANITY_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in sorted(PROFANITY_WORDS)) + r")\b",
    flags=re.IGNORECASE,
)


def clean_caption(text: str) -> str:
    """Pembersihan ringan caption sambil mempertahankan kata di dalam hashtag."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = text.replace("#", " ")
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_for_sentiment(text: str) -> str:
    """Hapus URL, mention, dan hashtag agar sentimen murni menilai isi kalimat."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[@#]\w+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class CaptionSafetyAnalyzer:
    def __init__(self, use_roberta: bool | None = None, model_name: str = SENTIMENT_MODEL, max_length: int = 128):
        if use_roberta is None:
            use_roberta = os.getenv("ENABLE_ROBERTA_SENTIMENT", "true").lower() == "true"
        self.use_roberta = use_roberta
        self.model_name = model_name
        self.max_length = max_length
        self.backend = "lexicon"
        self.tokenizer = None
        self.model = None
        self.device = "cpu"

        if self.use_roberta:
            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                self.device = "cuda" if torch.cuda.is_available() else "cpu"
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name).to(self.device)
                self.model.eval()
                self.backend = "roberta"
            except Exception:
                self.use_roberta = False
                self.backend = "lexicon"

    def _lexicon_sentiment(self, text: str) -> tuple[str, float]:
        low = text.lower()
        tokens = re.findall(r"[a-z]+", low)
        neg_hits = sum(1 for t in tokens if t in NEGATIVE_WORDS)
        neg_hits += sum(2 for p in NEGATIVE_PHRASES if p in low)
        pos_hits = sum(1 for t in tokens if t in POSITIVE_WORDS)

        if neg_hits == 0 and pos_hits == 0:
            return "neutral", 0.50
        if neg_hits > pos_hits:
            score = min(0.99, 0.65 + 0.15 * (neg_hits - pos_hits))
            return "negative", round(score, 4)
        if pos_hits > neg_hits:
            score = min(0.99, 0.65 + 0.15 * (pos_hits - neg_hits))
            return "positive", round(score, 4)
        return "neutral", 0.50

    def analyze(self, caption: str, neg_threshold: float = 0.70) -> dict:
        text_for_profanity = clean_caption(caption or "")
        text = clean_for_sentiment(caption or "")

        flagged = sorted({m.group(0).lower() for m in PROFANITY_PATTERN.finditer(text_for_profanity)})
        has_profanity = len(flagged) > 0

        if not text:
            return {
                "sentiment": "neutral",
                "sentiment_score": None,
                "has_profanity": has_profanity,
                "flagged_words": flagged,
                "brand_safe": not has_profanity,
                "backend": self.backend,
            }

        if self.backend == "roberta" and self.model is not None:
            import torch

            encoded = self.tokenizer(
                text, truncation=True, max_length=self.max_length, return_tensors="pt"
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**encoded).logits
                probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
            best_idx = int(probs.argmax())
            label = str(self.model.config.id2label[best_idx]).lower()
            score = round(float(probs[best_idx]), 4)
            label_map = {"label_0": "positive", "label_1": "neutral", "label_2": "negative"}
            sentiment = label_map.get(label, label)
        else:
            sentiment, score = self._lexicon_sentiment(text)

        is_strong_negative = (sentiment == "negative" and score >= neg_threshold)
        brand_safe = not (has_profanity or is_strong_negative)

        return {
            "sentiment": sentiment,
            "sentiment_score": score,
            "has_profanity": has_profanity,
            "flagged_words": flagged,
            "brand_safe": brand_safe,
            "backend": self.backend,
        }
