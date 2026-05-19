import json
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error, r2_score

DATA_PATH = "cabairawitmerah.csv"
MODEL_PATH = "xgb_cabai_model.joblib"
FEATURE_PATH = "feature_columns.json"
METRICS_PATH = "metrics.json"

features = ["tahun", "bulan", "hari", "hari_dalam_minggu", "harga_lag1", "harga_lag7", "rolling_mean_7"]

df = pd.read_csv(DATA_PATH)
df["tanggal"] = pd.to_datetime(df["tanggal"])
df = df.sort_values("tanggal").reset_index(drop=True)
df["tahun"] = df["tanggal"].dt.year
df["bulan"] = df["tanggal"].dt.month
df["hari"] = df["tanggal"].dt.day
df["hari_dalam_minggu"] = df["tanggal"].dt.weekday
df["harga_lag1"] = df["harga_rp"].shift(1)
df["harga_lag7"] = df["harga_rp"].shift(7)
df["rolling_mean_7"] = df["harga_rp"].shift(1).rolling(7).mean()
df_model = df.dropna().reset_index(drop=True)

X = df_model[features]
y = df_model["harga_rp"]
split_index = int(len(df_model) * 0.8)
X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

model = XGBRegressor(n_estimators=80, max_depth=3, learning_rate=0.1, random_state=42, objective="reg:squarederror", n_jobs=1)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

metrics = {
    "MAE": float(mean_absolute_error(y_test, y_pred)),
    "RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
    "MAPE": float(mean_absolute_percentage_error(y_test, y_pred) * 100),
    "R2 Score": float(r2_score(y_test, y_pred)),
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
}

joblib.dump(model, MODEL_PATH)
with open(FEATURE_PATH, "w", encoding="utf-8") as f:
    json.dump(features, f, indent=2)
with open(METRICS_PATH, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

print("Model dan metrik berhasil disimpan.")
print(metrics)
