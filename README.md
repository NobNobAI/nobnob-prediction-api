# NobNob Prediction API

Layanan FastAPI untuk model prediksi tayangan TikTok yang dipakai NobNob. Repo ini menyimpan API, model terlatih, metadata, pemeriksaan caption, dan notebook pelatihan.

## Menjalankan secara lokal

Pasang uv, lalu jalankan perintah berikut dari root repo ini. uv menyiapkan Python dan dependensi dari requirements.txt.

~~~powershell
uv run --no-project --python 3.13 --with-requirements requirements.txt uvicorn app:app --host 127.0.0.1 --port 8000
~~~

Periksa layanan pada http://127.0.0.1:8000/health. Gunakan http://127.0.0.1:8000/docs untuk mencoba model melalui Swagger UI.

## Menghubungkan NobNob

Isi variabel berikut di .env.local pada repo web NobNob. Jalankan npm run dev di repo web pada terminal terpisah.

~~~dotenv
AI_PREDICTION_BASE_URL=http://127.0.0.1:8000
~~~

Adapter NobNob memanggil POST /predict-views-enriched. Aplikasi web mengambil histori akun dan mengubah estimasi tayangan menjadi label performa. API model tetap mengembalikan hasil inferensi sesuai kontrak yang dipakai adapter.

Untuk deployment, jalankan API model sebagai layanan terpisah dan gunakan URL layanan tersebut sebagai AI_PREDICTION_BASE_URL pada environment server NobNob. Sertakan model_prediksi_views.pkl dan model_metadata.json bersama aplikasi. Jika port 8000 masih dipakai proses model lama, hentikan proses lama sebelum menjalankan layanan ini pada port tersebut.
