# MarketPulse Cabai

Aplikasi Streamlit untuk prediksi harga cabai rawit merah menggunakan XGBoost Regressor.

## File penting
- `app.py` — aplikasi Streamlit
- `cabairawitmerah.csv` — dataset harga cabai rawit merah
- `xgb_cabai_model.joblib` — model XGBoost yang sudah dilatih
- `feature_columns.json` — fitur yang digunakan model
- `metrics.json` — ringkasan evaluasi model
- `requirements.txt` — dependensi deploy

## Menjalankan lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Link deployment
https://marketpulse-cabai.streamlit.app/
