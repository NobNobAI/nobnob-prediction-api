FROM python:3.13-slim
WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py app_sidequest.py high_views.py prediction_inputs.py safety.py ./
COPY model_prediksi_views.pkl model_metadata.json model_potensi_views_tinggi.pkl model_potensi_metadata.json ./

EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
