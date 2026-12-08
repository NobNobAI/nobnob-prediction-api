# NobNob Prediction API

Layanan FastAPI untuk prediksi tayangan TikTok yang dipakai NobNob. Model regresi memperkirakan jumlah tayangan. Model klasifikasi memperkirakan probabilitas sebuah video masuk kelas views tinggi.

Model yang disertakan adalah regresi `20261205-1441` dan klasifikasi `20261208-1621`. Notebook di repo mendokumentasikan pelatihan regresi versi sebelumnya.

## Tujuan model dan data pelatihan

Model memperkirakan tayangan video TikTok sebelum publikasi. Pengelola media sosial dapat memakai hasilnya untuk meninjau rencana konten. Sebelum ada model, peninjauan dapat mengandalkan perkiraan manual dan perbandingan dengan unggahan sebelumnya.

[Notebook pelatihan](prediksi_views_tiktok_sesuai_spesifikasi_v2%20%281%29.ipynb) menerima `ID_filtered_2025_2026.parquet` sebagai input. File dataset disiapkan terpisah dari repo API. Notebook mencatat 34.768 baris input, 32.230 baris setelah filter konten organik, dan 23.738 baris setelah pembersihan serta penyiapan fitur. Targetnya adalah tayangan. Fitur mencakup durasi, jam dan hari unggah dalam WIB, jumlah hashtag, serta rasio suka, komentar, dan bagikan terhadap tayangan dari video sebelumnya.

## Evaluasi model

Ringkasan berikut mendokumentasikan regresi versi sebelumnya (20261125-1439). Semua kandidat dievaluasi pada bagian uji yang sama, dengan 18.990 baris latih dan 4.748 baris uji. Random Forest dan XGBoost disetel melalui `GridSearchCV` dengan tiga lipatan pada data latih. Angka berikut berasal dari tabel evaluasi di notebook. MAE, median galat absolut, dan RMSE memakai satuan tayangan.

| Kandidat | MAE ↓ | Median galat absolut ↓ | RMSE ↓ | R² ↑ |
| --- | ---: | ---: | ---: | ---: |
| **Random Forest Regressor** | **147,45** | 115,23 | **195,57** | **0,0990** |
| XGBoost Regressor | 148,78 | 116,85 | 197,51 | 0,0811 |
| Dummy Regressor (baseline median) | 150,81 | **102,00** | 214,58 | −0,0847 |
| Multiple Linear Regression | 153,50 | 121,85 | 202,59 | 0,0331 |

Random Forest dipilih berdasarkan MAE terendah. Konfigurasi terpilih memakai 200 pohon dan kedalaman maksimum 10. Pada evaluasi utama, MAE turun 2,23% dibanding baseline median. Kandidat XGBoost terpilih memakai `learning_rate=0.1` dan `max_depth=3`. Hasil evaluasi versi tersebut dapat ditelusuri di notebook pelatihan.

Pada uji diagnostik terpisah yang memakai video setelah 23 Maret 2026 dari akun yang belum terlihat saat pelatihan, Random Forest memperoleh MAE 154,61, RMSE 203,99, dan R² 0,0090. Baseline median memperoleh MAE 152,42 pada sampel uji yang sama. NobNob menggunakan prediksi sebagai bahan pertimbangan sebelum unggah. Hasilnya dapat berbeda dari tayangan aktual, terutama untuk akun baru.

## Menjalankan secara lokal

Pasang uv, lalu jalankan perintah berikut dari root repo ini. uv menyiapkan Python dan dependensi dari requirements.txt.

~~~powershell
$env:AI_PREDICTION_API_KEY = "<key-local>"
uv run --no-project --python 3.13 --with-requirements requirements.txt uvicorn app:app --host 127.0.0.1 --port 8000
~~~

Periksa layanan pada http://127.0.0.1:8000/health. Gunakan http://127.0.0.1:8000/docs dan klik **Authorize**. Isi key saja karena Swagger menambahkan awalan Bearer.

## Dokumentasi API

Buka `/docs` pada domain layanan model untuk melihat Swagger dan mencoba request. Klik **Authorize** lalu buka `POST /predict-views-enriched` dan pilih **Try it out**. Spesifikasi yang dapat diimpor ke alat lain tersedia di `/openapi.json`.

## Menghubungkan NobNob

Isi variabel berikut di .env.local pada repo web NobNob. Jalankan npm run dev di repo web pada terminal terpisah.

~~~dotenv
AI_PREDICTION_BASE_URL=http://127.0.0.1:8000
AI_PREDICTION_API_KEY=<key-local-yang-sama>
~~~

Adapter NobNob memanggil `POST /predict-views-enriched`. Request lama dengan tiga rasio historis tetap berlaku. Endpoint ini juga menerima `riwayat_video` yang berisi `views`, `likes`, `comments`, dan `shares`. Jika rasio dan riwayat kosong, model menggunakan rasio global dari data training. Isi ketiga rasio sekaligus jika ingin memasukkannya secara manual.

Respons enriched tetap memuat `features_used`, `factors`, `caption_safety`, `llm_context`, `model_version`, dan `input_hash`. Model 20261205-1441 juga menghasilkan label `potensi_relatif` dan rentang empiris dari galat data uji. Artefak baru menyediakan `grouped_permutation_importance` pada `GET /feature-importance`. Field persentase dan faktor lokal tetap tersedia dan kosong bila artefak model tidak menyediakan metrik tersebut.

`POST /predict-high-views` dipakai oleh AI Studio untuk mengurutkan beberapa kandidat ide menggunakan skor classifier. Kirim `riwayat_video` dari terbaru ke terlama. Model memakai median tayangan dari maksimal lima video dengan views positif. Ketiga rasio interaksi dapat dikirim manual, sementara daftar video tetap diperlukan untuk menghitung median. Jika histori tidak tersedia, pipeline memakai acuan data pelatihan. Definisi kelas versi ini menggunakan 536 tayangan, persentil ke-75 data latih. `GET /high-views-model-info` menampilkan versi model, fitur, ambang keputusan, dan metrik evaluasi.

Untuk deployment, jalankan API sebagai layanan terpisah dan gunakan URL layanan sebagai `AI_PREDICTION_BASE_URL` di environment server NobNob. Dockerfile menjalankan kedua model di port 7860. Untuk pengaturan tanpa Docker, sertakan kedua model `.pkl` dan berkas metadata masing-masing bersama aplikasi. Variabel `MODEL_PATH` dan `META_PATH` memilih artefak regresi, sedangkan `HIGH_MODEL_PATH` dan `HIGH_META_PATH` memilih artefak klasifikasi.

## Otorisasi API

Endpoint prediksi dan informasi model memerlukan header `Authorization: Bearer <key>`. Key kosong atau salah pada request menghasilkan 401. Jika environment server belum berisi key, endpoint tersebut menghasilkan 503. `/health` tetap publik dan menunjukkan status pemuatan model regresi.

Buat key acak 32 byte sekali dan isi `AI_PREDICTION_API_KEY` dengan nilai yang sama di Environment Variables project Vercel model dan project web NobNob. Deploy ulang model dan web setelah variabel tersedia. Simpan key di environment server.

## Pengujian

```sh
uv run --no-project --python 3.13 --with-requirements requirements.txt --with pytest --with httpx python -m pytest
```

## Deploy ke Vercel

1. Impor repo ini sebagai proyek Vercel terpisah dari web NobNob. Gunakan root repo sebagai Root Directory. Vercel mendeteksi `app.py` sebagai entry point FastAPI dan membaca versi Python dari `.python-version`.
2. Sertakan kode layanan, dependensi, serta kedua artefak model dan metadata masing-masing pada deployment.
3. Isi `AI_PREDICTION_API_KEY` untuk environment Vercel yang dipakai dan deploy ulang. Pada proyek web NobNob, isi `AI_PREDICTION_BASE_URL` dengan origin deployment ini dan pasang key yang sama.
4. Cek `/health` hingga `model_loaded` bernilai `true`. Dari `/docs`, jalankan `GET /high-views-model-info` dengan otorisasi dan pastikan `version` bernilai `20261208-1621`. Uji pula `POST /predict-high-views` dengan histori dan pastikan `history.historical_median_views_used` bernilai `true`.

Deployment tersedia di [Swagger Prediction API](https://nobnob-prediction-api.vercel.app/docs).
