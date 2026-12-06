# NobNob Prediction API

Layanan FastAPI untuk prediksi tayangan TikTok yang dipakai NobNob. Model regresi memperkirakan jumlah tayangan. Model klasifikasi memperkirakan probabilitas sebuah video masuk kelas views tinggi.

Model yang disertakan adalah regresi `20261205-1441` dan klasifikasi `20261206-0430`. Notebook di repo mendokumentasikan pelatihan regresi versi sebelumnya.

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

`POST /predict-high-views` menerima durasi, jam, hari, dan caption opsional. Opsi histori sama dengan endpoint enriched. Respons memuat probabilitas, kelas prediksi, dan definisi views tinggi dari data training. `GET /high-views-model-info` menampilkan ambang keputusan dan metrik evaluasi klasifikasi.

Untuk deployment, jalankan API sebagai layanan terpisah dan gunakan URL layanan sebagai `AI_PREDICTION_BASE_URL` di environment server NobNob. Dockerfile menjalankan kedua model di port 7860. Untuk pengaturan tanpa Docker, sertakan kedua model `.pkl` dan berkas metadata masing-masing bersama aplikasi. Variabel `MODEL_PATH` dan `META_PATH` memilih artefak regresi, sedangkan `HIGH_MODEL_PATH` dan `HIGH_META_PATH` memilih artefak klasifikasi.

## Otorisasi API

Endpoint prediksi dan informasi model memerlukan header `Authorization: Bearer <key>`. Key kosong atau salah pada request menghasilkan 401. Jika environment server belum berisi key, endpoint tersebut menghasilkan 503. `/health` tetap publik dan menunjukkan status pemuatan model regresi.

Buat key acak 32 byte sekali dan isi `AI_PREDICTION_API_KEY` dengan nilai yang sama di Environment Variables project Vercel model dan project web NobNob. Deploy ulang model dan web setelah variabel tersedia. Simpan key di environment server.

## Pengujian

```sh
uv run --no-project --python 3.13 --with-requirements requirements.txt --with pytest --with httpx python -m pytest
```
