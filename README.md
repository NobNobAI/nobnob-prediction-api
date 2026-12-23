# NobNob Prediction API

NobNob membantu pengelola UMKM Masakan Khas Madura Mbak Ana meninjau rencana video TikTok sebelum unggah. Sebelumnya, pemilihan durasi, jadwal, caption, dan tagar mengandalkan pengalaman serta hasil video yang sudah terbit. Layanan FastAPI menyediakan dua masukan untuk keputusan tersebut. Regresi dipakai untuk meninjau satu draf. Klasifikasi dipakai di AI Studio untuk mengurutkan beberapa kandidat ide.

- [Swagger Prediction API](https://nobnob-prediction-api.vercel.app/docs) dan [OpenAPI](https://nobnob-prediction-api.vercel.app/openapi.json)
- [Aplikasi NobNob](https://nobnob.vercel.app/) dan [dokumentasi AI Studio](https://github.com/NobNobAI/nobnob-ai/blob/040596547f0f9a9d5ff2f590d8d0e15ea660946a/docs/features/ai-studio-agents.md)

## Model yang disertakan di repositori

| Quest | Artefak | Versi | Peran di NobNob | Bukti versi dan metrik |
| --- | --- | --- | --- | --- |
| Main Quest | Random Forest F2, regresi `log1p(views)` | `20261205-1441` | Skor satu draf dibandingkan dengan skor model untuk video historis akun. | [Metadata regresi](https://github.com/NobNobAI/nobnob-prediction-api/blob/HEAD/model_metadata.json) |
| Side Quest | XGBoost hasil tuning tanpa bobot kelas, klasifikasi biner | `20261208-1621` | Mengurutkan ide yang dinilai pada kondisi akun dan jadwal yang sama. | [Metadata classifier](https://github.com/NobNobAI/nobnob-prediction-api/blob/HEAD/model_potensi_metadata.json) |

Bagian [Evaluasi artefak terkini](#evaluasi-artefak-terkini) menggunakan metadata kedua versi tersebut. Bagian [Eksperimen pemilihan model](#eksperimen-pemilihan-model) menyimpan tabel eksperimen pendukung yang memakai sampel atau konfigurasi berbeda.

## Data, prapemrosesan, dan sumber

Tim memakai subset Indonesia periode 2025–2026 dari [TikTok Videos SEA](https://huggingface.co/datasets/khursanirevo/tiktok-videos-sea). Kartu dataset mencantumkan lisensi `research-use`. Dalam tahapan filtering yang didokumentasikan tim, 280.839 dari 366.496 baris masukan memenuhi kriteria. Tim Data Science menyiapkan turunan `ID_filtered_2025_2026.parquet`. Dataset publik ini belum menggambarkan audiens operasional Mbak Ana.

1. Normalisasi waktu unggah ke Asia/Jakarta. Pilih video organik dengan waktu valid, durasi 10–180 detik, dan tayangan positif. Deduplikasi `content_id`, lalu periksa kemungkinan unggahan ulang dari kombinasi caption dan durasi.
2. Bentuk histori dari video yang terbit lebih awal. Dataset tidak memiliki `creator_id` terverifikasi, sehingga histori pelatihan memakai proksi nama pada `original sound - <nama>`. Gunakan histori global sebagai cadangan jika histori proksi akun tidak tersedia.
3. Bentuk fitur durasi, jam dan hari unggah, jumlah hashtag, rasio suka, komentar dan bagikan per tayangan, serta caption. F2 memakai TF-IDF dan TruncatedSVD 64 dimensi. Classifier terkini menambahkan median views historis dari maksimal lima video sebelumnya dengan views positif.
4. Bagi data secara kronologis. Artefak regresi terkini mencatat 30.000 sampel dengan proporsi 64%/16%/20%. Classifier terkini memakai 19.200 data latih, 4.800 validasi, dan 6.000 uji. Eksperimen regresi dalam lampiran Rizky memakai 50.000 sampel, yaitu 31.976 latih, 8.007 validasi, dan 10.017 uji.

Rujukan proses tersedia di [Notebook Filtering Data](https://colab.research.google.com/drive/1lJAC5Bs7RApeO0P5_l1EY1uxZITcE03L#scrollTo=42adb36a), [Notebook Main Quest](https://colab.research.google.com/drive/1X3dhTL7vc2hdYOG7PxRVrhP4okmTBrhb#scrollTo=f5283cf7), dan [Notebook Side Quest](https://colab.research.google.com/drive/1_SE2CIh955EIbsHjHlUhnVf50S8KNKvm).

| Kebutuhan | Pustaka atau layanan |
| --- | --- |
| Pengolahan dan visualisasi | [DuckDB](https://pypi.org/project/duckdb/), [PyArrow](https://pypi.org/project/pyarrow/), [pandas](https://pypi.org/project/pandas/), [NumPy](https://pypi.org/project/numpy/), [Matplotlib](https://pypi.org/project/matplotlib/), [tzdata](https://pypi.org/project/tzdata/) |
| Pemodelan dan penyimpanan artefak | [scikit-learn](https://pypi.org/project/scikit-learn/), [XGBoost](https://pypi.org/project/xgboost/), [SciPy](https://pypi.org/project/scipy/), [joblib](https://pypi.org/project/joblib/) |
| API dan pengujian | [FastAPI](https://pypi.org/project/fastapi/), [Pydantic](https://pypi.org/project/pydantic/), [Uvicorn](https://pypi.org/project/uvicorn/), [HTTPX](https://pypi.org/project/httpx/), [pytest](https://pypi.org/project/pytest/) |
| Runtime notebook | [Google Colab](https://colab.research.google.com/) dan [IPython](https://ipython.readthedocs.io/) |
| Integrasi NobNob | [TikTok Display API](https://developers.tiktok.com/docs/en/display-api-overview) untuk data akun yang diotorisasi. AI Studio memakai penyedia model OpenAI-compatible yang dikonfigurasi pengguna; [Google Trends Indonesia](https://trends.google.com/trending?geo=ID) dan Google News RSS dipakai sebagai [sumber riset](https://github.com/NobNobAI/nobnob-ai/blob/040596547f0f9a9d5ff2f590d8d0e15ea660946a/docs/features/ai-studio-agents.md). |

## Evaluasi artefak terkini

### Main Quest — Random Forest F2 `20261205-1441`

Pemilihan konfigurasi mengikuti `MAE_log` terendah pada validasi. Model final dilatih ulang dengan gabungan data latih dan validasi. `MAE_log` mengukur galat pada skala `log1p`, sedangkan MAE dan RMSE mengukur selisih pada skala tayangan. Berikut hasil uji yang tercatat pada [metadata artefak regresi](https://github.com/NobNobAI/nobnob-prediction-api/blob/HEAD/model_metadata.json).

| Kandidat | MAE_log ↓ | Spearman ↑ | AUC views tinggi ↑ | MAE views ↓ | RMSE views ↓ | R² ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest F2 | **1,0136** | 0,3424 | **0,7024** | **5.590,92** | **106.937,32** | **−0,0024** |
| Baseline median | 1,0585 | — | 0,5000 | 5.608,33 | 106.950,04 | −0,0026 |

Caption memberi kenaikan `MAE_log` terbesar saat diacak (0,0643), diikuti durasi dan hashtag (0,0201). Temuan ini merangkum ketergantungan model pada kelompok fitur dalam evaluasi tersebut. R² yang sedikit negatif dan galat pada skala asli membatasi penggunaan angka tayangan sebagai perkiraan presisi. Dalam NobNob, label relatif dipakai untuk meninjau rencana konten.

### Side Quest — XGBoost `20261208-1621`

Model tambahan memprioritaskan ide yang berpotensi masuk kelompok tayangan tinggi. Dataset berisi jumlah komentar, sehingga tidak menyediakan teks yang dibutuhkan untuk melatih model sentimen komentar. Pada classifier terkini, target positif berarti **minimal 536 views**, persentil ke-75 data latih. Ambang keputusan **0,3097** diterapkan pada skor probabilitas dan dipilih untuk memaksimalkan F1 validasi.

| Split kronologis | Video | Kelas tinggi | Kelas tidak tinggi | Proporsi tinggi |
| --- | ---: | ---: | ---: | ---: |
| Latih | 19.200 | 4.807 | 14.393 | 25,04% |
| Validasi | 4.800 | 1.156 | 3.644 | 24,08% |
| Uji | 6.000 | 1.567 | 4.433 | 26,12% |

| Average precision (PR-AUC di metadata) | ROC-AUC | F1 | Precision | Recall | Precision@10% | Lift@10% |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0,5856 | 0,7553 | 0,5317 | 0,5049 | 0,5616 | 0,7633 | 2,92× |

Precision@10% berarti **76,33%** dari 10% video dengan skor tertinggi memang masuk kelas tinggi pada data uji ini. Lift membandingkan angka itu dengan prevalensi kelas tinggi pada data uji. Angka **536** menjelaskan definisi label pada dataset pelatihan dan tidak dipakai sebagai target tayangan akun pengguna di AI Studio. Metadata menyimpan hasil, fitur, dan parameter terpilih. [Metadata artefak classifier](https://github.com/NobNobAI/nobnob-prediction-api/blob/HEAD/model_potensi_metadata.json)

## Eksperimen pemilihan model

### Main Quest — pembandingan tiga algoritma pada eksperimen 50.000 sampel

Eksperimen Rizky membandingkan Ridge, Random Forest, dan XGBoost pada tiga set fitur. F0 memakai fitur numerik dan histori global. F1 menambahkan histori proksi akun. F2 menambahkan representasi caption pada F1. Random Forest F2 dipilih karena `MAE_log` validasi **0,9912**, dibanding XGBoost F2 **0,9938** dan baseline median **1,0262**. Pada test eksperimen ini, Random Forest F2 memperoleh **0,9981**. XGBoost F2 memperoleh **0,9977**. Pemilihan tetap mengikuti validasi. Metrik eksperimen ini berbeda dari metadata regresi `20261205-1441` di atas.

#### Validasi

| Fitur | Algoritma | MAE_log | Spearman | AUC_views_tinggi | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F2 F1 + caption (TF-IDF/SVD) | RandomForest | 0.9912 | 0.3108 | 0.7150 | 4,725.5 | 70,944.2 | -0.0036 |
| F2 F1 + caption (TF-IDF/SVD) | XGBoost | 0.9938 | 0.3286 | 0.7146 | 4,729.6 | 70,939.0 | -0.0034 |
| F2 F1 + caption (TF-IDF/SVD) | Ridge | 1.0101 | 0.2275 | 0.6774 | 4,736.7 | 70,961.3 | -0.0041 |
| F1 numerik + histori proksi akun | Ridge | 1.0226 | 0.1685 | 0.6504 | 4,740.9 | 70,963.2 | -0.0041 |
| F1 numerik + histori proksi akun | XGBoost | 1.0245 | 0.2492 | 0.6803 | 4,745.7 | 70,944.5 | -0.0036 |
| — | Baseline median | 1.0262 | — | 0.5000 | 4,741.0 | 70,967.3 | -0.0042 |
| F1 numerik + histori proksi akun | RandomForest | 1.0343 | 0.2252 | 0.6721 | 4,746.6 | 70,943.6 | -0.0036 |
| F0 numerik + histori global | Ridge | 1.0349 | 0.1654 | 0.6466 | 4,745.0 | 70,962.3 | -0.0041 |
| F0 numerik + histori global | XGBoost | 1.0675 | 0.1632 | 0.6474 | 4,763.3 | 70,954.2 | -0.0039 |
| F0 numerik + histori global | RandomForest | 1.0810 | 0.1652 | 0.6428 | 4,764.8 | 70,956.5 | -0.0039 |

#### Test setelah pelatihan ulang pada train + validasi

| Fitur | Algoritma | MAE_log | Spearman | AUC_views_tinggi | MAE | RMSE | R2 | Dipilih |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F2 F1 + caption (TF-IDF/SVD) | XGBoost | 0.9977 | 0.3625 | 0.7151 | 7,123.8 | 151,984.1 | -0.0019 | — |
| F2 F1 + caption (TF-IDF/SVD) | RandomForest | 0.9981 | 0.3538 | 0.7127 | 7,121.8 | 151,987.2 | -0.0020 | ya |
| F1 numerik + histori proksi akun | XGBoost | 1.0276 | 0.2662 | 0.6738 | 7,134.6 | 151,986.7 | -0.0020 | — |
| F1 numerik + histori proksi akun | RandomForest | 1.0301 | 0.2648 | 0.6743 | 7,137.8 | 151,989.4 | -0.0020 | — |
| F2 F1 + caption (TF-IDF/SVD) | Ridge | 1.0318 | 0.2668 | 0.6778 | 7,140.8 | 151,995.1 | -0.0021 | — |
| F0 numerik + histori global | Ridge | 1.0443 | 0.1821 | 0.6353 | 7,144.5 | 151,999.1 | -0.0021 | — |
| F0 numerik + histori global | RandomForest | 1.0477 | 0.1721 | 0.6210 | 7,145.6 | 151,998.4 | -0.0021 | — |
| F0 numerik + histori global | XGBoost | 1.0480 | 0.1546 | 0.6186 | 7,145.2 | 151,999.2 | -0.0021 | — |
| F1 numerik + histori proksi akun | Ridge | 1.0481 | 0.1818 | 0.6397 | 7,145.7 | 151,997.6 | -0.0021 | — |
| — | Baseline median | 1.0561 | — | 0.5000 | 7,147.7 | 152,000.9 | -0.0021 | — |

Pada eksperimen yang sama, pengacakan caption menaikkan `MAE_log` sebesar 0,0682. Durasi dan hashtag menyusul sebesar 0,0248. Detail kontribusi fitur tersedia di [Notebook Main Quest, bagian Analisis Model](https://colab.research.google.com/drive/1X3dhTL7vc2hdYOG7PxRVrhP4okmTBrhb#scrollTo=f5283cf7).

### Side Quest — eksperimen awal penyeimbangan kelas dan tuning

Eksperimen pada README Side Quest lampiran memakai definisi kelas awal **514 views** dan ambang final **0,2549**. Tim membandingkan Logistic Regression, Random Forest, dan XGBoost dengan dan tanpa bobot kelas. Untuk XGBoost, pembobotan meningkatkan F1 pada ambang 0,5 dari 0,3400 ke 0,4857 pada test konfigurasi awal. Setelah ambang disetel, XGBoost tanpa bobot mencapai F1 0,4917 dan PR-AUC 0,4850, dibanding PR-AUC 0,4761 untuk XGBoost berbobot.

Pencarian acak menguji 25 kombinasi melalui tiga lipatan `TimeSeriesSplit`. Pada eksperimen tersebut, preprocessing untuk pencarian telah dipelajari dari seluruh bagian latih sebelum lipatan validasi silang. Holdout validasi dan test tetap berada di luar pencarian. PR-AUC validasi naik dari 0,4601 ke 0,4604. Pada test, PR-AUC turun dari 0,4850 ke 0,4820 sementara F1 dan precision@10% sedikit naik. Eksperimen regresi XGBoost pada Side Quest juga menunjukkan `MAE_log` validasi naik dari 0,9925 ke 0,9964 setelah tuning; kandidat itu tidak diekspor sebagai model Main Quest.

| Split | Versi | PR_AUC | ROC_AUC | F1 | Precision | Recall | F1@0.5 | P@10% | Lift@10% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Validation | Bawaan | 0.4601 | 0.7027 | 0.4866 | 0.3825 | 0.6686 | 0.3375 | 0.5896 | 2.3456 |
| Validation | Hasil tuning | 0.4604 | 0.7079 | 0.4876 | 0.3758 | 0.6943 | 0.3106 | 0.5813 | 2.3125 |
| Test | Bawaan | 0.4850 | 0.6936 | 0.4917 | 0.4108 | 0.6125 | 0.3400 | 0.6017 | 2.1840 |
| Test | Hasil tuning | 0.4820 | 0.6963 | 0.4921 | 0.3989 | 0.6421 | 0.3289 | 0.6117 | 2.2203 |

Model yang disertakan sekarang memakai tambahan median views historis dan evaluasi pada tabel [artefak terkini](#evaluasi-artefak-terkini). Gunakan angka 514 dan 0,4820 hanya saat merujuk eksperimen awal.

## Cara menggunakan hasil Data Science

[Kamus data dan kontrak API](docs/kamus-data-dan-kontrak-api.md) mendokumentasikan kolom Parquet, fitur kedua artefak, validasi payload, serta contoh respons yang diuji lokal.

**Untuk tim AI Engineer:** buka [Notebook Filtering Data](https://colab.research.google.com/drive/1lJAC5Bs7RApeO0P5_l1EY1uxZITcE03L#scrollTo=42adb36a), jalankan dengan akses ke dataset sumber, lalu ekspor `ID_filtered_2025_2026.parquet`. Pasang path Parquet pada bagian pemuatan dataset di [Notebook Main Quest](https://colab.research.google.com/drive/1X3dhTL7vc2hdYOG7PxRVrhP4okmTBrhb#scrollTo=f5283cf7) atau [Notebook Side Quest](https://colab.research.google.com/drive/1_SE2CIh955EIbsHjHlUhnVf50S8KNKvm).

**Untuk tim Full-Stack:** buka [Swagger](https://nobnob-prediction-api.vercel.app/docs), pilih **Authorize**, masukkan API key dari kanal tim, lalu pilih **Try it out** pada endpoint yang diperlukan. Swagger menambahkan skema Bearer secara otomatis. Contoh di bawah memakai data sintetis.

| Input | Aturan |
| --- | --- |
| `durasi_detik`, `jam_upload`, `hari_upload` | Wajib. Durasi 10–180 detik; jam 0–23 dalam WIB; indeks hari 0–6, Senin = 0. |
| `caption` | Opsional. Maksimum 4.000 karakter pada `/predict-views-enriched` dan 2.200 pada `/predict-high-views`, sesuai OpenAPI yang diperiksa. |
| `jumlah_hashtag` | Opsional pada endpoint enriched dan classifier, 0–15. Server dapat menghitung dari caption ketika tidak dikirim. |
| `riwayat_video` | Opsional, hingga 500 item. Setiap item memuat `views`, `likes`, `comments`, dan `shares` berupa bilangan bulat nonnegatif. Untuk classifier, urutkan video dari terbaru ke terlama. |
| Tiga rasio histori | Isi `historical_like_rate`, `historical_comment_rate`, dan `historical_share_rate` sekaligus pada skala 0–1 jika memasukkannya manual. Untuk menghitung median views historis, classifier memakai daftar video. Jika tidak tersedia, pipeline mengimputasi nilai tersebut dari data pelatihan. |

### Main Quest — meninjau satu draf

Kirim `POST /predict-views-enriched`. API mengembalikan estimasi dan, sesuai artefak, ringkasan seperti `rentang_estimasi`, `potensi_relatif`, `history`, dan `warnings`. `potensi_relatif` dari API mengacu pada pengelompokan estimasi model. Label yang ditampilkan NobNob berbasis perbandingan lain. Backend membandingkan skor draf dengan median skor model dari **10 video terbaru akun yang memenuhi syarat**. Di bawah 90% median hasilnya **Berpotensi Turun**, pada 90–110% **Berpotensi Stabil**, dan di atas 110% **Berpotensi Naik**.

Contoh request dari pengujian TestClient di Colab:

```json
{
  "durasi_detik": 25,
  "jam_upload": 19,
  "hari_upload": 5,
  "caption": "Nasi krawu Madura enak banget pokoknya #nasikrawu #kulinersurabaya #umkm #fyp #makananenak #kulinerenak",
  "riwayat_video": [
    {"views": 900, "likes": 70, "comments": 6, "shares": 4},
    {"views": 1500, "likes": 120, "comments": 9, "shares": 8},
    {"views": 700, "likes": 50, "comments": 3, "shares": 2}
  ]
}
```

Ringkasan respons yang tercatat di Colab:

```json
{
  "estimasi_views": 311,
  "rentang_estimasi": {"min": 70, "max": 1374},
  "potensi_relatif": "sedang",
  "history": {"sumber": "dihitung_dari_riwayat_video"},
  "warnings": []
}
```

[Request dan output Main Quest](https://colab.research.google.com/drive/1X3dhTL7vc2hdYOG7PxRVrhP4okmTBrhb#scrollTo=f5283cf7#scrollTo=e72928e3)

Tiga video pada contoh cukup untuk memperlihatkan respons API pada notebook. Jika aplikasi memiliki kurang dari 10 video yang memenuhi syarat, UI menjelaskan bahwa histori belum cukup untuk label relatif. Pengguna tetap bisa menyimpan atau menjadwalkan draf.

### Side Quest — membandingkan beberapa ide

Kirim `POST /predict-high-views` untuk tiap kandidat. Jaga konteks pembanding tetap sama, termasuk akun, histori, dan jadwal yang diasumsikan. Urutkan `probabilitas_views_tinggi` dari terbesar ke terkecil. `kelas_prediksi` mengikuti ambang model; AI Studio menggunakan skor sebagai sinyal perbandingan internal. Jika histori tidak tersedia, classifier memakai acuan data pelatihan. Periksa `history` dan `warnings` saat menafsirkan hasil.

```json
{
  "durasi_detik": 25,
  "jam_upload": 19,
  "hari_upload": 5,
  "caption": "Nasi krawu Madura enak banget #nasikrawu #umkm #fyp",
  "historical_like_rate": 0.06,
  "historical_comment_rate": 0.004,
  "historical_share_rate": 0.008
}
```

Contoh tersebut mengisi tiga rasio manual. Untuk menguji median views historis, tambahkan `riwayat_video` dengan video terbaru lebih dahulu, lalu periksa `history.historical_median_views_used`. Lihat versi, ambang, dan metrik melalui `GET /high-views-model-info`. [Contoh skrip uji Side Quest](https://colab.research.google.com/drive/1_SE2CIh955EIbsHjHlUhnVf50S8KNKvm#scrollTo=7c8c1b9c)

## Menjalankan layanan dan menghubungkan NobNob

Dari root repositori Prediction API, jalankan dengan Python 3.13 dan dependensi repositori:

```powershell
$env:AI_PREDICTION_API_KEY = "<key-lokal>"
uv run --no-project --python 3.13 --with-requirements requirements.txt uvicorn app:app --host 127.0.0.1 --port 8000
```

Isi environment **server web** dengan origin FastAPI dan key yang sama:

```dotenv
AI_PREDICTION_BASE_URL=http://127.0.0.1:8000
AI_PREDICTION_API_KEY=<key-lokal-yang-sama>
```

Deployment web dan Prediction API berjalan pada proyek terpisah. Sertakan artefak serta metadata keduanya pada deployment model. `GET /health` tersedia untuk memeriksa layanan. Endpoint prediksi dan informasi model yang dilindungi membutuhkan `Authorization: Bearer <key>`. Simpan key di environment server dan salurkan ke penguji melalui kanal tim.

AI Studio adalah fitur generatif dalam aplikasi web. Pengguna menyiapkan penyedia model, endpoint, model, dan API key melalui **Settings → AI Studio**, lalu memilih **Tes Koneksi**. Asisten memakai profil usaha untuk menyusun ide dan revisi. Integrasi prediksi mendukung penilaian kandidat. Usulan perubahan Post dijalankan setelah disetujui pengguna. [Aplikasi NobNob](https://nobnob.vercel.app/dashboard/ai-studio) dan [implementasi alat prediksi](https://github.com/NobNobAI/nobnob-ai/blob/040596547f0f9a9d5ff2f590d8d0e15ea660946a/src/features/ai/agentPrediction.js)

## Bukti pengujian dan batas penggunaan

| Bukti | Hasil atau cakupan |
| --- | --- |
| [TestClient Main Quest di Colab](https://colab.research.google.com/drive/1X3dhTL7vc2hdYOG7PxRVrhP4okmTBrhb#scrollTo=f5283cf7#scrollTo=c481c42d) | Output notebook mencatat 9 tes lulus pada run tersebut. Contoh respons Main Quest di atas berasal dari notebook. |
| [Skrip uji Side Quest](https://colab.research.google.com/drive/1_SE2CIh955EIbsHjHlUhnVf50S8KNKvm#scrollTo=7c8c1b9c) | Menguji rentang probabilitas, sumber histori manual, penghitungan hashtag, dan fallback histori. README lampiran mencatat 6 lulus dan 1 dilewati pada eksperimen lama; uji gabungan dilewati karena modul Main Quest belum tersedia di folder uji saat itu. |
| [OpenAPI produksi](https://nobnob-prediction-api.vercel.app/openapi.json) | Skema publik memuat kedua endpoint. Contoh request dalam README ini dapat dipakai untuk pemeriksaan berautentikasi, tetapi angka respons notebook tidak dijadikan bukti hasil deployment. |
| [Integrasi web NobNob](https://github.com/NobNobAI/nobnob-ai/blob/040596547f0f9a9d5ff2f590d8d0e15ea660946a/docs/features/ai-studio-agents.md) | Menjelaskan penggunaan prediksi dan persetujuan usulan Post. Pengujian menyeluruh dengan akun UMKM dan versi artefak yang aktif perlu didokumentasikan tersendiri. |

Untuk mengulang tes suite repo:

```powershell
uv run --no-project --python 3.13 --with-requirements requirements.txt --with pytest --with httpx python -m pytest
```

Hasil kedua model merupakan bahan pertimbangan. Prediksi memakai data publik dan fitur yang tersedia sebelum unggah. Histori pelatihan dibangun dengan proksi akun, sementara rasio dan median pada aplikasi dapat diperoleh dari histori akun yang masing-masing pengguna hubungkan. Ketepatan model pada akun TikTok Mbak Ana belum disimpulkan dari evaluasi publik.
