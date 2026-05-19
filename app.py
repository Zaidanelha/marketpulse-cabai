import json
from pathlib import Path
from datetime import timedelta

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error, r2_score
from xgboost import XGBRegressor

# =========================================================
# CONFIG
# =========================================================
st.set_page_config(
    page_title="MarketPulse Cabai",
    page_icon="🌶️",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_TITLE = "MarketPulse Cabai"
DATA_PATH = Path("cabairawitmerah.csv")
MODEL_PATH = Path("xgb_cabai_model.joblib")
FEATURE_PATH = Path("feature_columns.json")

DEFAULT_FEATURES = [
    "tahun", "bulan", "hari", "hari_dalam_minggu",
    "harga_lag1", "harga_lag7", "rolling_mean_7"
]

# =========================================================
# STYLE
# =========================================================
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800;900&display=swap');
        html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
        .stApp { background: linear-gradient(135deg, #fff7ed 0%, #fff1f2 45%, #f8fafc 100%); }
        section[data-testid="stSidebar"] { background: #101827; }
        section[data-testid="stSidebar"] * { color: #f8fafc !important; }
        .hero {
            background: linear-gradient(135deg, #7f1d1d 0%, #dc2626 48%, #f97316 100%);
            color: white;
            padding: 34px 38px;
            border-radius: 28px;
            box-shadow: 0 22px 50px rgba(127, 29, 29, .24);
            margin-bottom: 22px;
        }
        .hero h1 { font-size: 48px; line-height: 1.06; margin: 0 0 12px 0; font-weight: 900; letter-spacing: -1.2px; }
        .hero p { font-size: 18px; margin: 0; opacity: .96; max-width: 980px; }
        .pill {
            display: inline-block; padding: 8px 14px; border-radius: 999px;
            background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.22);
            font-weight: 700; font-size: 13px; margin-bottom: 18px;
        }
        .card {
            background: rgba(255,255,255,.92); border: 1px solid rgba(248,113,113,.18);
            border-radius: 22px; padding: 22px; box-shadow: 0 14px 34px rgba(15,23,42,.08);
            height: 100%;
        }
        .card-label { color: #64748b; font-weight: 800; font-size: 13px; text-transform: uppercase; letter-spacing: .3px; }
        .card-value { color: #7f1d1d; font-weight: 900; font-size: 30px; margin-top: 8px; }
        .card-note { color: #475569; font-size: 14px; margin-top: 8px; }
        .section-title { font-size: 26px; font-weight: 900; color: #0f172a; margin: 8px 0 6px; }
        .muted { color: #64748b; font-size: 15px; }
        .result-box {
            background: linear-gradient(135deg, #fff7ed 0%, #ffffff 100%);
            border: 2px solid #fed7aa; border-radius: 26px; padding: 28px;
            text-align: center; box-shadow: 0 14px 36px rgba(234, 88, 12, .12);
        }
        .result-label { color: #64748b; font-weight: 800; font-size: 15px; }
        .result-price { color: #b91c1c; font-size: 52px; font-weight: 950; letter-spacing: -1px; margin: 8px 0; }
        .status {
            display: inline-block; padding: 10px 16px; border-radius: 999px; font-size: 16px; font-weight: 800;
            margin-top: 12px;
        }
        .status-up { color: #991b1b; background: #fee2e2; border: 1px solid #fecaca; }
        .status-down { color: #065f46; background: #d1fae5; border: 1px solid #a7f3d0; }
        .status-stable { color: #92400e; background: #fef3c7; border: 1px solid #fde68a; }
        .info-box {
            background: #ffffff; border-left: 5px solid #ef4444; border-radius: 16px;
            padding: 18px 20px; box-shadow: 0 10px 28px rgba(15,23,42,.06);
        }
        div[data-testid="stMetric"] {
            background: rgba(255,255,255,.92); border: 1px solid rgba(248,113,113,.18);
            border-radius: 20px; padding: 18px; box-shadow: 0 12px 28px rgba(15,23,42,.06);
        }
        .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1180px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# HELPER FUNCTIONS
# =========================================================
def rupiah(value):
    try:
        value = float(value)
    except Exception:
        return "Rp -"
    return "Rp " + f"{value:,.0f}".replace(",", ".")

@st.cache_data
def load_raw_data():
    df = pd.read_csv(DATA_PATH)
    df["tanggal"] = pd.to_datetime(df["tanggal"])
    df = df.sort_values("tanggal").reset_index(drop=True)
    return df

def make_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["tahun"] = out["tanggal"].dt.year
    out["bulan"] = out["tanggal"].dt.month
    out["hari"] = out["tanggal"].dt.day
    out["hari_dalam_minggu"] = out["tanggal"].dt.weekday
    out["harga_lag1"] = out["harga_rp"].shift(1)
    out["harga_lag7"] = out["harga_rp"].shift(7)
    out["rolling_mean_7"] = out["harga_rp"].shift(1).rolling(7).mean()
    return out.dropna().reset_index(drop=True)

def get_feature_columns():
    if FEATURE_PATH.exists():
        try:
            return json.loads(FEATURE_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return DEFAULT_FEATURES

@st.cache_resource
def load_model_and_eval():
    df = load_raw_data()
    df_model = make_features(df)
    features = get_feature_columns()

    X = df_model[features]
    y = df_model["harga_rp"]
    split_idx = int(len(df_model) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    if MODEL_PATH.exists():
        model = joblib.load(MODEL_PATH)
    else:
        model = XGBRegressor(
            n_estimators=80,
            max_depth=3,
            learning_rate=0.1,
            random_state=42,
            objective="reg:squarederror",
            n_jobs=1,
        )
        model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    eval_df = pd.DataFrame({
        "tanggal": df_model.loc[y_test.index, "tanggal"].values,
        "harga_aktual": y_test.values,
        "harga_prediksi": y_pred,
    }).reset_index(drop=True)

    metrics = {
        "MAE": float(mean_absolute_error(y_test, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "MAPE": float(mean_absolute_percentage_error(y_test, y_pred) * 100),
        "R2 Score": float(r2_score(y_test, y_pred)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }
    return model, features, metrics, eval_df

def prediction_status(pred, lag1):
    diff = pred - lag1
    pct = (diff / lag1 * 100) if lag1 else 0
    if pct > 3:
        return "Berpotensi Naik", "status-up", diff, pct
    if pct < -3:
        return "Berpotensi Turun", "status-down", diff, pct
    return "Relatif Stabil", "status-stable", diff, pct

# =========================================================
# LOAD DATA
# =========================================================
try:
    df = load_raw_data()
    model, features, metrics, eval_df = load_model_and_eval()
except Exception as e:
    st.error("Aplikasi gagal memuat data/model. Pastikan file cabairawitmerah.csv dan xgb_cabai_model.joblib ada di repository.")
    st.exception(e)
    st.stop()

latest = df.iloc[-1]
harga_latest = int(latest["harga_rp"])
latest_date = latest["tanggal"].date()
harga_lag7_default = int(df.iloc[-7]["harga_rp"])
rolling_default = int(df.tail(7)["harga_rp"].mean())

# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("## 🌶️ MarketPulse Cabai")
    st.markdown("Prediksi harga cabai rawit merah berbasis data historis dan model **XGBoost Regressor**.")
    st.divider()
    st.markdown("### Cara menggunakan")
    st.markdown(
        """
        1. Buka tab **Prediksi**.  
        2. Pilih tanggal prediksi.  
        3. Isi harga H-1, H-7, dan rata-rata 7 hari.  
        4. Klik **Prediksi Harga**.  
        5. Baca estimasi harga, status perubahan, dan insight.
        """
    )
    st.divider()
    st.markdown("### Kegunaan")
    st.markdown(
        """
        - Membantu memperkirakan harga cabai.  
        - Mendukung pemantauan fluktuasi pasar.  
        - Menjadi alat bantu awal untuk keputusan stok dan pembelian.  
        - Memvisualisasikan pola harga historis.
        """
    )
    st.divider()
    st.caption("Catatan: hasil prediksi adalah estimasi berbasis pola historis, bukan harga pasar pasti.")

# =========================================================
# HERO
# =========================================================
st.markdown(
    f"""
    <div class="hero">
        <div class="pill">Dashboard Data Mining • Streamlit Cloud • XGBoost Regressor</div>
        <h1>🌶️ {APP_TITLE}</h1>
        <p>Aplikasi prediksi harga cabai rawit merah yang menampilkan estimasi harga, tren historis, distribusi harga, insight kegunaan, dan evaluasi performa model.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Statistic cards
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f"<div class='card'><div class='card-label'>Harga Terakhir</div><div class='card-value'>{rupiah(harga_latest)}</div><div class='card-note'>Data terakhir: {latest_date.strftime('%d %B %Y')}</div></div>", unsafe_allow_html=True)
with c2:
    st.markdown(f"<div class='card'><div class='card-label'>Rata-rata Harga</div><div class='card-value'>{rupiah(df['harga_rp'].mean())}</div><div class='card-note'>Berdasarkan seluruh dataset</div></div>", unsafe_allow_html=True)
with c3:
    st.markdown(f"<div class='card'><div class='card-label'>Harga Terendah</div><div class='card-value'>{rupiah(df['harga_rp'].min())}</div><div class='card-note'>Nilai minimum historis</div></div>", unsafe_allow_html=True)
with c4:
    st.markdown(f"<div class='card'><div class='card-label'>Harga Tertinggi</div><div class='card-value'>{rupiah(df['harga_rp'].max())}</div><div class='card-note'>Nilai maksimum historis</div></div>", unsafe_allow_html=True)

st.write("")

tab_pred, tab_tren, tab_use, tab_eval = st.tabs(["🔮 Prediksi", "📊 Tren & Data", "💡 Kegunaan", "🧪 Evaluasi Model"])

# =========================================================
# TAB PREDICTION
# =========================================================
with tab_pred:
    st.markdown("<div class='section-title'>Prediksi Harga Cabai Rawit Merah</div>", unsafe_allow_html=True)
    st.markdown("<p class='muted'>Masukkan data historis singkat agar model dapat memperkirakan harga cabai rawit merah per kilogram.</p>", unsafe_allow_html=True)

    left, right = st.columns([1.05, .95])
    with left:
        with st.container():
            pred_date = st.date_input("Tanggal prediksi", value=latest_date + timedelta(days=1))
            harga_lag1 = st.number_input("Harga 1 hari sebelumnya / H-1 (Rp)", min_value=0, max_value=200000, value=harga_latest, step=500)
            harga_lag7 = st.number_input("Harga 7 hari sebelumnya / H-7 (Rp)", min_value=0, max_value=200000, value=harga_lag7_default, step=500)
            rolling_mean_7 = st.number_input("Rata-rata harga 7 hari terakhir (Rp)", min_value=0, max_value=200000, value=rolling_default, step=500)
            pred_button = st.button("Prediksi Harga", type="primary", use_container_width=True)

    input_data = pd.DataFrame([{
        "tahun": pred_date.year,
        "bulan": pred_date.month,
        "hari": pred_date.day,
        "hari_dalam_minggu": pred_date.weekday(),
        "harga_lag1": harga_lag1,
        "harga_lag7": harga_lag7,
        "rolling_mean_7": rolling_mean_7,
    }])[features]

    prediction = float(model.predict(input_data)[0])
    status, status_class, diff, pct = prediction_status(prediction, harga_lag1)
    margin = prediction * (metrics.get("MAPE", 8) / 100)
    low_range, high_range = max(0, prediction - margin), prediction + margin

    with right:
        st.markdown(
            f"""
            <div class='result-box'>
                <div class='result-label'>Perkiraan Harga Cabai Rawit Merah</div>
                <div class='result-price'>{rupiah(prediction)}</div>
                <div class='muted'>per kg</div>
                <div class='status {status_class}'>{status}</div>
                <div class='card-note'>Perubahan dari H-1: {rupiah(diff)} ({pct:.2f}%)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    insight_col1, insight_col2 = st.columns([1.2, .8])
    with insight_col1:
        st.markdown(
            f"""
            <div class='info-box'>
                <b>Insight prediksi:</b><br>
                Dengan input yang diberikan, model memperkirakan harga berada di sekitar <b>{rupiah(prediction)}</b> per kg.
                Berdasarkan tingkat error historis model (MAPE {metrics['MAPE']:.2f}%), rentang estimasi wajar berada pada kisaran
                <b>{rupiah(low_range)} sampai {rupiah(high_range)}</b>.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with insight_col2:
        st.dataframe(input_data.rename(columns={
            "tahun":"Tahun", "bulan":"Bulan", "hari":"Hari", "hari_dalam_minggu":"Hari Minggu",
            "harga_lag1":"Harga H-1", "harga_lag7":"Harga H-7", "rolling_mean_7":"Rata-rata 7 Hari"
        }), hide_index=True, use_container_width=True)

# =========================================================
# TAB DATA
# =========================================================
with tab_tren:
    st.markdown("<div class='section-title'>Tren dan Eksplorasi Data</div>", unsafe_allow_html=True)
    st.markdown("<p class='muted'>Bagian ini dapat digunakan sebagai bukti EDA pada laporan: tren harga harian, distribusi harga, dan rata-rata bulanan.</p>", unsafe_allow_html=True)

    df_plot = df.copy()
    df_plot["rata_rata_7_hari"] = df_plot["harga_rp"].rolling(7).mean()
    fig_trend = go.Figure()
    fig_trend.add_trace(go.Scatter(x=df_plot["tanggal"], y=df_plot["harga_rp"], mode="lines", name="Harga Harian", line=dict(color="#dc2626", width=2)))
    fig_trend.add_trace(go.Scatter(x=df_plot["tanggal"], y=df_plot["rata_rata_7_hari"], mode="lines", name="Rata-rata 7 Hari", line=dict(color="#f97316", width=3)))
    fig_trend.update_layout(title="Tren Harga Harian Cabai Rawit Merah", xaxis_title="Tanggal", yaxis_title="Harga (Rp)", hovermode="x unified", height=470, template="plotly_white")
    st.plotly_chart(fig_trend, use_container_width=True)

    g1, g2 = st.columns(2)
    with g1:
        fig_hist = px.histogram(df, x="harga_rp", nbins=24, title="Distribusi Harga Cabai Rawit Merah", labels={"harga_rp":"Harga (Rp)", "count":"Frekuensi"}, color_discrete_sequence=["#f97316"])
        fig_hist.update_layout(height=430, template="plotly_white", yaxis_title="Frekuensi")
        st.plotly_chart(fig_hist, use_container_width=True)
    with g2:
        monthly = df.set_index("tanggal")["harga_rp"].resample("MS").mean().reset_index()
        fig_month = px.bar(monthly, x="tanggal", y="harga_rp", title="Rata-rata Harga Bulanan", labels={"tanggal":"Bulan", "harga_rp":"Rata-rata Harga"}, color_discrete_sequence=["#dc2626"])
        fig_month.update_layout(height=430, template="plotly_white")
        st.plotly_chart(fig_month, use_container_width=True)

    st.markdown("#### Preview Dataset")
    st.dataframe(df.tail(12).sort_values("tanggal", ascending=False), use_container_width=True, hide_index=True)

# =========================================================
# TAB KEGUNAAN
# =========================================================
with tab_use:
    st.markdown("<div class='section-title'>Kegunaan Aplikasi</div>", unsafe_allow_html=True)
    a, b, c = st.columns(3)
    with a:
        st.markdown("<div class='card'><div class='card-label'>Untuk Pemerintah/Dinas</div><div class='card-note'>Membantu pemantauan awal potensi kenaikan harga sehingga kebijakan stok, distribusi, dan stabilisasi harga dapat direncanakan lebih cepat.</div></div>", unsafe_allow_html=True)
    with b:
        st.markdown("<div class='card'><div class='card-label'>Untuk Pedagang</div><div class='card-note'>Memberikan gambaran estimasi harga agar pedagang dapat memperkirakan pembelian, stok, dan strategi penjualan.</div></div>", unsafe_allow_html=True)
    with c:
        st.markdown("<div class='card'><div class='card-label'>Untuk Masyarakat</div><div class='card-note'>Membantu masyarakat memahami pola fluktuasi harga cabai rawit merah sebelum melakukan pembelian.</div></div>", unsafe_allow_html=True)

    st.write("")
    st.markdown(
        """
        <div class='info-box'>
        <b>Batasan aplikasi:</b> prediksi dibuat berdasarkan data historis harga, sehingga hasilnya bersifat estimasi.
        Harga asli di pasar tetap dapat berubah karena faktor eksternal seperti cuaca ekstrem, gangguan distribusi, pasokan panen, permintaan musiman, dan hari besar.
        </div>
        """,
        unsafe_allow_html=True,
    )

# =========================================================
# TAB EVALUATION
# =========================================================
with tab_eval:
    st.markdown("<div class='section-title'>Evaluasi Performa Model</div>", unsafe_allow_html=True)
    st.markdown("<p class='muted'>Metrik ini dihitung otomatis dari data testing, sehingga tidak bergantung pada file metrics.json dan tidak akan muncul 0 apabila data/model tersedia.</p>", unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("MAE", rupiah(metrics["MAE"]), help="Rata-rata selisih absolut prediksi dan harga aktual")
    m2.metric("RMSE", rupiah(metrics["RMSE"]), help="Akar rata-rata kuadrat error")
    m3.metric("MAPE", f"{metrics['MAPE']:.2f}%", help="Persentase rata-rata kesalahan prediksi")
    m4.metric("R² Score", f"{metrics['R2 Score']:.3f}", help="Kemampuan model menjelaskan variasi data")

    fig_eval = go.Figure()
    fig_eval.add_trace(go.Scatter(x=eval_df["tanggal"], y=eval_df["harga_aktual"], mode="lines", name="Harga Aktual", line=dict(color="#dc2626", width=3)))
    fig_eval.add_trace(go.Scatter(x=eval_df["tanggal"], y=eval_df["harga_prediksi"], mode="lines", name="Harga Prediksi", line=dict(color="#2563eb", width=3, dash="dash")))
    fig_eval.update_layout(title="Perbandingan Harga Aktual dan Hasil Prediksi", xaxis_title="Tanggal", yaxis_title="Harga (Rp)", hovermode="x unified", height=500, template="plotly_white")
    st.plotly_chart(fig_eval, use_container_width=True)

    st.markdown(
        f"""
        <div class='info-box'>
        <b>Interpretasi:</b> Nilai MAPE sebesar <b>{metrics['MAPE']:.2f}%</b> menunjukkan rata-rata kesalahan prediksi berada pada kisaran tersebut.
        Nilai R² sebesar <b>{metrics['R2 Score']:.3f}</b> menunjukkan model cukup baik dalam menjelaskan variasi harga pada data pengujian.
        </div>
        """,
        unsafe_allow_html=True,
    )
