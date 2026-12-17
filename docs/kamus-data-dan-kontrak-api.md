# Kamus Data dan Kontrak API Prediksi NobNob

Dokumen ini dipakai untuk serah terima Data Science ke AI Engineer dan Full-Stack. Cakupannya meliputi Parquet masukan, kolom data model, target pelatihan, serta request dan response dari dua endpoint yang dipakai NobNob.

| Tahap | Artefak dan cakupan | Cara memeriksa |
| --- | --- | --- |
| Sumber dan prapemrosesan | Data publik TikTok Videos SEA untuk Indonesia periode 2025–2026. Salinan Parquet yang diperiksa memiliki 366.496 baris dan 16 kolom. Dokumentasi filtering mencatat 280.839 baris yang memenuhi kriteria pada tahapan tersebut. | [Notebook Filtering Data](https://colab.research.google.com/drive/1lJAC5Bs7RApeO0P5_l1EY1uxZITcE03L#scrollTo=42adb36a) dan [README, sumber serta prapemrosesan](../README.md#data-prapemrosesan-dan-sumber). |
| Dataset model regresi | Random Forest F2 `20261205-1441` memakai 30.000 sampel dengan pembagian kronologis sekitar 64%/16%/20%. Eksperimen pembanding 50.000 sampel dilaporkan terpisah. | [Metadata regresi](../model_metadata.json) dan [Notebook Main Quest](https://colab.research.google.com/drive/1smflvUi_gjWZrKN4WRc9vKvmxUTT0PNX). |
| Dataset model klasifikasi | XGBoost `20261208-1621` memakai 30.000 sampel dengan 19.200 latih, 4.800 validasi, dan 6.000 uji. | [Metadata classifier](../model_potensi_metadata.json) dan [Notebook Side Quest](https://colab.research.google.com/drive/1_SE2CIh955EIbsHjHlUhnVf50S8KNKvm). |

## Kolom Parquet masukan

Tipe fisik di bawah diperiksa melalui `DESCRIBE` pada salinan Parquet 366.496 baris. Kolom turunan yang digunakan untuk pelatihan dijelaskan pada bagian berikutnya.

| Kolom | Arti dan tipe fisik | Transformasi dan penanganan kosong |
| --- | --- | --- |
| `content_id` | ID konten TikTok, `UBIGINT` | Dinormalisasi sebagai teks untuk pengenal dan deduplikasi. Notebook membuat pengenal baris jika kolom ini tidak tersedia pada sumber alternatif. |
| `create_time` | Waktu unggah, `TIMESTAMP WITH TIME ZONE` | Dinormalisasi ke UTC untuk urutan histori. Jam dan hari dihitung dalam Asia/Jakarta. Waktu kosong atau gagal diparse dikeluarkan. |
| `desc` | Caption sumber, `VARCHAR` | Dinormalisasi menjadi `caption`. Nilai kosong menjadi string kosong. Notebook dapat membaca kolom bernama `caption` jika `desc` tidak tersedia. |
| `mentions` | Daftar ID akun yang disebut, `UBIGINT[]` | Disimpan di sumber. Tidak diteruskan sebagai fitur tersendiri, sehingga nilai kosong tidak diimputasi untuk model. |
| `duration` | Durasi video dalam detik, `USMALLINT` | Dibulatkan ke detik. Hanya durasi 10–180 detik yang masuk data model. Durasi kosong atau tidak valid dikeluarkan. |
| `is_video` | Penanda konten video, `UTINYINT` | Filter organik mempertahankan nilai 1 bila kolom tersedia. Nilai kosong tidak lolos filter tersebut. |
| `music_id` | ID audio TikTok, `UBIGINT` | Metadata sumber. Artefak akhir membentuk proksi kreator dari pola judul audio. ID audio tidak masuk daftar fitur artefak. |
| `music_title` | Judul audio, `VARCHAR` | Nama diekstrak dari pola `original sound - <nama>`. Judul kosong atau tanpa pola dianggap tanpa proksi kreator. |
| `views` | Jumlah tayangan, `UBIGINT` | Dari video target menjadi `target_views`. Dari video terdahulu menjadi penyebut rasio dan bahan median histori. Baris dengan nilai kosong, tidak valid, atau nol dikeluarkan dari pembentukan dataset model. |
| `likes` | Jumlah suka, `UBIGINT` | Dijumlahkan pada jendela histori. Agregat SQL mengabaikan nilai kosong. Rasio yang tidak dapat dihitung memakai cadangan global lalu 0 jika belum tersedia. |
| `comments` | Jumlah komentar, `UBIGINT` | Perlakuan agregasi sama seperti suka. Kolom menyimpan jumlah komentar. |
| `shares` | Jumlah bagikan, `UBIGINT` | Perlakuan agregasi sama seperti suka. |
| `saves` | Jumlah simpan, `UBIGINT` | Metadata sumber. Tidak termasuk fitur artefak, sehingga tidak ada imputasi untuk model. |
| `country` | Kode negara, `VARCHAR` | Menentukan cakupan Indonesia pada tahap pemilihan subset. Tidak dipakai sebagai fitur artefak maupun diisi oleh pipeline model. |
| `language` | Label bahasa dari sumber, `VARCHAR` | Metadata sumber. Tidak diteruskan sebagai fitur atau diimputasi untuk model. |
| `is_ad` | Penanda iklan, `UTINYINT` | Filter organik mempertahankan nilai 0 bila kolom tersedia. Nilai kosong tidak lolos filter tersebut. |

## Kolom dataset model dan target

Rasio historis dibuat dari baris dengan waktu unggah **lebih awal**. Fitur model akhir memakai riwayat kelompok proksi. Jika proksi tidak memiliki histori atau penyebutnya kosong, pipeline memakai rasio global dari masa lalu. Dataset tidak memuat `creator_id` terverifikasi. Saat inferensi, riwayat yang dikirim web berasal dari akun TikTok pengguna yang terhubung.

| Kolom | Tipe dan satuan | Sumber, transformasi, dan penanganan kosong | Pemakaian |
| --- | --- | --- | --- |
| `content_id` | Teks | ID sumber yang disimpan untuk deduplikasi dan pengurutan stabil ketika waktu sama. | Metadata, dikeluarkan dari fitur. |
| `created_utc` | Timestamp berzona, UTC | Hasil normalisasi `create_time`. Baris waktu tidak valid dikeluarkan. | Metadata untuk batas split dan jendela histori. |
| `author_group` | Teks | Ekstraksi nama dari judul *original sound*. Tanpa proksi valid, pengelompokan memakai ID baris tersendiri. | Metadata pembentuk histori. |
| `n_video_sebelumnya_akun` | Bilangan bulat, video | Jumlah video terdahulu dalam grup proksi. Tanpa histori diisi 0. | Diagnostik, dikeluarkan dari fitur. |
| `durasi_detik` | Bilangan bulat, detik | Pembulatan `duration`. Baris yang hasilnya di luar 10–180 dikeluarkan. | Kedua model. |
| `jam_upload` | Bilangan bulat 0–23, WIB | Diekstrak dari waktu unggah yang telah dikonversi ke Asia/Jakarta. | Kedua model. |
| `hari_upload` | Bilangan bulat 0–6, WIB | Senin = 0 hingga Minggu = 6. Pipeline melakukan one-hot encoding. | Kedua model. |
| `jumlah_hashtag` | Bilangan bulat 0–15 | Jumlah karakter `#` pada caption, dibatasi 15. Caption kosong menghasilkan 0. | Kedua model. |
| `global_like_rate`, `global_comment_rate`, `global_share_rate` | Rasio desimal 0–1 | Jumlah masing-masing interaksi dibagi jumlah views pada semua video terdahulu. Rasio dibatasi 0–1. Cadangan 0 jika rasio tidak tersedia. | Basis cadangan dan fitur pada eksperimen F0. |
| `proxy_like_rate`, `proxy_comment_rate`, `proxy_share_rate` | Rasio desimal 0–1 | Rumus yang sama pada grup proksi, lalu jatuh ke rasio global jika tidak tersedia. | Kolom antara yang dipetakan ke tiga fitur `historical_*_rate`. |
| `historical_like_rate` | Rasio desimal 0–1 | `proxy_like_rate` setelah pemetaan frame model. | Kedua model. |
| `historical_comment_rate` | Rasio desimal 0–1 | `proxy_comment_rate` setelah pemetaan frame model. | Kedua model. |
| `historical_share_rate` | Rasio desimal 0–1 | `proxy_share_rate` setelah pemetaan frame model. | Kedua model. |
| `caption` | Teks | Berasal dari `desc` atau kolom caption alternatif. Nilai kosong menjadi string kosong. TF-IDF dan TruncatedSVD membentuk representasi teks di pipeline. | Regresi F2 dan classifier. |
| `historical_median_views` | Desimal, tayangan | Median hingga lima video positif terakhir dari grup proksi sebelum video target. Jika tidak tersedia, pipeline classifier mengimputasi median data pelatihan. | Hanya classifier. |
| `target_views` | Numerik, tayangan | Views aktual video target, positif dan valid. Regresi melatih target `log1p(target_views)` dan mengembalikan estimasi pada skala tayangan. | Target regresi dan bahan label classifier. |
| `y_high` | Label biner 0 atau 1 | Untuk artefak classifier ini, 1 jika `target_views >= 536` dan 0 jika di bawahnya. Angka 536 berasal dari persentil ke-75 data latih. | Target classifier. |

Dalam notebook yang membentuk fitur histori ketat, jendela rasio berakhir satu mikrodetik sebelum timestamp video target. Median views memasangkan timestamp terdahulu melalui kondisi waktu yang lebih kecil. Data model dibagi secara kronologis untuk latih, validasi, dan uji. Kolom target dan metadata diagnostik tidak dipakai sebagai prediktor. Detail fitur yang masuk setiap artefak dapat dicocokkan dengan daftar `features` di kedua metadata.

## Kontrak input API

Kirim JSON ke `POST /predict-views-enriched` atau `POST /predict-high-views` dengan header `Authorization: Bearer <API_KEY>`. Gunakan key dari kanal tim. Skema dapat diperiksa pada [Swagger](https://nobnob-prediction-api.vercel.app/docs) dan [OpenAPI produksi](https://nobnob-prediction-api.vercel.app/openapi.json). Implementasi tersedia pada [skema histori](../prediction_inputs.py), [route regresi](../app.py), dan [route classifier](../high_views.py).

| Field | Tipe dan validasi | Jika kosong |
| --- | --- | --- |
| `durasi_detik` | Bilangan bulat 10–180 detik | Wajib. |
| `jam_upload` | Bilangan bulat 0–23 dalam WIB | Wajib. |
| `hari_upload` | Bilangan bulat 0–6. Senin = 0. | Wajib. |
| `caption` | Teks hingga 4.000 karakter pada regresi enriched dan 2.200 pada classifier. | Enriched menerima field kosong atau `null`. Classifier memakai string kosong jika field dihilangkan. |
| `jumlah_hashtag` | Bilangan bulat 0–15 | Server menghitung karakter `#` pada caption, dibatasi 15. |
| `riwayat_video` | Daftar maksimal 500 video. Setiap item memerlukan `views`, `likes`, `comments`, dan `shares` berupa bilangan bulat nonnegatif. Urutkan terbaru ke terlama untuk classifier. | Tanpa rasio manual dan tanpa total views positif, API menggunakan rasio default dari metadata dan menambahkan peringatan. |
| `historical_like_rate`, `historical_comment_rate`, `historical_share_rate` | Desimal 0–1. Isi ketiganya sekaligus jika memilih rasio manual. Sebagian field saja menghasilkan HTTP 422. | Jika ketiganya kosong, server menghitung rasio dari jumlah interaksi dibagi jumlah views pada riwayat yang dikirim, atau memakai default global jika histori tidak dapat digunakan. |

Classifier mengambil median dari sampai lima `views` positif pertama sesuai urutan payload. Rasio manual dapat dipadukan dengan `riwayat_video`; pada kondisi itu rasio memakai nilai manual dan median classifier tetap dihitung dari daftar video. `historical_median_views` tidak perlu dikirim sebagai field input tersendiri.

## Contoh request dan respons terverifikasi

Payload sintetis berikut sama untuk kedua route. Contoh respons merupakan cuplikan dari uji lokal ASGI pada artefak repo. Angka di bawah berasal dari model lokal yang diuji.

```json
{
  "durasi_detik": 30,
  "jam_upload": 19,
  "hari_upload": 5,
  "caption": "Nasi krawu enak #nasikrawu #kuliner",
  "riwayat_video": [
    {"views": 1000, "likes": 100, "comments": 10, "shares": 5},
    {"views": 3000, "likes": 200, "comments": 20, "shares": 25},
    {"views": 1000, "likes": 100, "comments": 10, "shares": 10}
  ]
}
```

### Respons regresi `/predict-views-enriched`

```json
{
  "status": "success",
  "estimasi_views": 248,
  "rentang_estimasi": {"min": 46, "max": 1074},
  "potensi_relatif": "sedang",
  "jumlah_hashtag_dipakai": 2,
  "history": {
    "sumber": "dihitung_dari_riwayat_video",
    "historical_like_rate": 0.08,
    "historical_comment_rate": 0.008,
    "historical_share_rate": 0.008
  },
  "model_version": "20261205-1441",
  "warnings": []
}
```

`rentang_estimasi` adalah rentang empiris berbasis galat data uji. `potensi_relatif` adalah kelompok skor dari metadata regresi. Label relatif di web dihitung terpisah dengan median skor model dari 10 video akun yang memenuhi syarat. [Cara NobNob memakai skor regresi](../README.md#main-quest--meninjau-satu-draf).

### Respons classifier `/predict-high-views`

```json
{
  "status": "success",
  "probabilitas_views_tinggi": 0.5693,
  "kelas_prediksi": "tinggi",
  "ambang_keputusan": 0.3097,
  "definisi_views_tinggi": {
    "persentil": 75,
    "views_minimum": 536,
    "referensi": "data training"
  },
  "jumlah_hashtag_dipakai": 2,
  "history": {
    "sumber": "dihitung_dari_riwayat_video",
    "historical_like_rate": 0.08,
    "historical_comment_rate": 0.008,
    "historical_share_rate": 0.008,
    "historical_median_views": 1000,
    "historical_median_views_used": true
  },
  "warnings": []
}
```

`ambang_keputusan` mengubah skor probabilitas menjadi kelas. `views_minimum` menjelaskan definisi label di data latih. AI Studio mengurutkan kandidat berdasarkan skor classifier dengan histori dan konteks pembanding yang sama. Kedua endpoint menolak payload yang hanya mengisi satu rasio manual dengan HTTP 422 pada uji lokal. [Tes kontrak API](../test_api.py).
